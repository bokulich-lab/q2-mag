# ----------------------------------------------------------------------------
# Copyright (c) 2026, QIIME 2 development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE, distributed with this software.
# ----------------------------------------------------------------------------
import glob
import os.path
import shutil
import tempfile
import pandas as pd
import pysam
from uuid import uuid4

from q2_types.per_sample_sequences import (
    BAMDirFmt,
    ContigSequencesDirFmt,
    MultiFASTADirectoryFormat,
)
from q2_mag.metabat2.metabat2 import _generate_contig_map
from q2_mag.utils import (
    _align_samples_before_binning,
    _get_binning_workflow,
    _process_common_input_params,
    run_command,
)
from q2_mag.vamb.utils import _process_vamb_arg


def _run_vamb(
    binner: str,
    samp_name: str,
    samp_props: dict[str],
    loc: str,
    common_args: list[str],
    binsplit_separator: str,
    taxonomy: pd.DataFrame,
):
    bins_dp = os.path.join(loc, samp_name)
    bins_prefix = os.path.join(bins_dp, "bin")
    os.makedirs(bins_dp)

    # VAMB expects a directory of BAM files and not a single file
    bamdir = os.path.join(loc, f"{samp_name}_bams")
    os.makedirs(bamdir)
    for bam_fp in samp_props["map"]:
        os.symlink(bam_fp, os.path.join(bamdir, os.path.basename(bam_fp)))

    cmd = [
        "vamb",
        "bin",
        binner,
        "--fasta",
        samp_props["contigs"],
        "--bamdir",
        bamdir,
        "--outdir",
        bins_prefix,
        "-o",
        binsplit_separator,
    ]
    cmd.extend(common_args)

    if taxonomy is not None:
        taxonomy_fp = os.path.join(loc, "taxonomy.tsv")
        taxonomy.to_csv(taxonomy_fp, sep="\t", index=False)
        cmd.extend(["--taxonomy", taxonomy_fp])

    run_command(cmd, verbose=True)
    return bins_dp


def _process_sample(
    samp_name, samp_props, binner, binsplit_separator, common_args, result_loc, taxonomy
):

    with tempfile.TemporaryDirectory() as tmp:
        output_dp = _run_vamb(
            binner,
            samp_name,
            samp_props,
            tmp,
            common_args,
            binsplit_separator,
            taxonomy,
        )
        bins_dp = os.path.join(output_dp, "bin", "bins")

        all_bins = glob.glob(os.path.join(bins_dp, "*.fna"))

        # rename using UUID v4
        bin_dest_dir = os.path.join(str(result_loc), samp_name)
        os.makedirs(bin_dest_dir, exist_ok=True)

        for old_bin in all_bins:
            sample_id = samp_name
            if binsplit_separator:
                sample_id = os.path.basename(old_bin).split(binsplit_separator, 1)[0]

            bin_dest_dir = os.path.join(str(result_loc), sample_id)
            os.makedirs(bin_dest_dir, exist_ok=True)
            shutil.move(old_bin, os.path.join(bin_dest_dir, f"{uuid4()}.fa"))
    return


def _assert_reference_integrity(
    sample_set: dict[str, dict[str, list[str]]], contig_key: str, map_key: str
) -> None:
    """Verify that each sample's FASTA and BAM references are identical.

    Parameters
    ----------
    sample_set : dict[str, dict[str, list[str]]]
        Mapping of sample identifiers to their associated file paths.
    contig_key : str
        Key for a sample's contig FASTA path.
    map_key : str
        Key for a sample's alignment-map path.

    Raises
    ------
    ValueError
        If a sample's references differ in count, name, order, or length.
    """
    failed_samples = {}

    for samp, props in sample_set.items():
        with (
            pysam.FastaFile(props[contig_key]) as fasta,
            pysam.AlignmentFile(props[map_key][0], "r") as bam,
        ):
            fasta_records = tuple(zip(fasta.references, fasta.lengths))
            bam_records = tuple(zip(bam.references, bam.lengths))

            if fasta_records != bam_records:
                failed_samples[samp] = (len(fasta_records), len(bam_records))

    if failed_samples:
        failed_sample_details = ", ".join(
            (
                "\n  "
                f"Sample {sample}: {fasta_count} contigs, {bam_count} BAM references"
            )
            for sample, (fasta_count, bam_count) in failed_samples.items()
        )

        raise ValueError(
            "Alignment maps do not match the corresponding contigs in at least one "
            "sample. The following samples had a mismatch in count, name, order, and "
            f"or length: {failed_sample_details}."
        )

    return None


def _assert_taxids(taxid_map: dict, taxonomy: pd.DataFrame) -> list[str]:
    """Asserts that all taxonomy IDs in the provided ``taxid_map`` are also found in
    ``taxonomy``. Returns a list of the taxonomy IDs found in both objects.

    Args:
        taxid_map (dict): Mapping between NCBI taxonomy IDs and contig IDs. 0 represents
            unclassified contigs.
        taxonomy (pd.DataFrame): Table mapping NCBI taxonomy IDs to full taxonomy
            strings.

    Raises:
        AssertionError: if 1+ taxonomy IDs are missing in ``taxonomy``.

    Returns:
        list[str]: List of taxonomy IDs found in both objects.
    """
    taxids = set(taxid_map.keys())
    feature_ids = set(taxonomy.index)
    missing_taxids = taxids - feature_ids

    if missing_taxids:
        raise AssertionError(
            "At least one taxonomy ID is missing in taxonomy. "
            f"The following taxonomy IDs are missing: {','.join(missing_taxids)}"
        )

    return list(taxids)


def _assert_contigs(taxonomy: pd.DataFrame, sample_set: dict, contig_key: str) -> None:
    """Asserts that all contig IDs in the provided ``sample_set`` are also found in
    ``taxonomy``.

    Args:
        taxonomy (pd.DataFrame): Table mapping contig IDs to full taxonomy strings.
        sample_set (dict): Mapping between sample IDs to composition and abundance
            files.
        contig_key : str
            Key for a sample's contig FASTA path.

    Raises:
        AssertionError: if 1+ contig IDs are missing in ``taxonomy``.
    """
    failed_samples = {}

    taxonomy_contig_ids = set(taxonomy["contigs"])

    for samp, props in sample_set.items():
        with pysam.FastaFile(props[contig_key]) as fasta:
            contigs_in_sample = set(fasta.references)

        missing_contig_ids = contigs_in_sample - taxonomy_contig_ids

        if missing_contig_ids:
            failed_samples[samp] = missing_contig_ids

    if failed_samples:
        failed_sample_details = ", ".join(
            ("\n  " f"Sample {sample}: {", ".join(contigs)}")
            for sample, contigs in failed_samples.items()
        )

        raise ValueError(
            "At least one contig ID, in 1+ samples, is missing from the taxonomical "
            "classification provided. The following samples have contig IDs not "
            f"present in the taxonomy: {failed_sample_details}."
        )

    return None


def _convert_taxonomy(taxid_map: dict, taxonomy: pd.DataFrame) -> pd.DataFrame:
    """Convert the provided taxonomy annotations into the format expected by TaxVAMB.

    Args:
        taxid_map (dict): Mapping between NCBI taxonomy IDs and contig IDs. 0 represents
            unclassified contigs.
        taxonomy (pd.DataFrame): Table mapping NCBI taxonomy IDs to full taxonomy
            strings.

    Returns:
        pd.DataFrame: Table mapping contigs to their predictions.

    Examples:
        The following is an example of a valid taxonomy file:

            contigs	predictions
            S18C13	Bacteria;Bacillota;Clostridia;Eubacteriales
            S18C25	Bacteria;Pseudomonadota
            S18C67	Bacteria;Bacillota;Bacilli;Bacillales;Staphylococcaceae
    """
    taxids = _assert_taxids(taxid_map=taxid_map, taxonomy=taxonomy)

    s = pd.Series({k: taxid_map[k] for k in taxids}).explode()

    return pd.DataFrame(
        {"contigs": s.values, "predictions": s.index.map(taxonomy["Taxon"])}
    )


def _bin_contigs_vamb(
    contigs: ContigSequencesDirFmt,
    alignment_maps: BAMDirFmt,
    binning_workflow: str,
    taxid_map: dict = None,
    taxonomy: pd.DataFrame = None,
    min_contig_len: int = 2000,
    minfasta: int = 100000,
    no_predictor: bool = False,
    threads: int = 8,
    seed: int | None = None,
) -> (MultiFASTADirectoryFormat, dict):
    sample_set, separator = _align_samples_before_binning(
        contigs, alignment_maps, binning_workflow
    )
    _assert_reference_integrity(sample_set, "contigs", "map")

    if taxid_map is not None and taxonomy is None:
        raise ValueError(
            "Received `taxid_map`, but no `taxonomy` input. Both `taxid_map` and "
            "`taxonomy` are required when running TaxVAMB."
        )
    elif taxonomy is not None and taxid_map is None:
        raise ValueError(
            "Received `taxonomy`, but no `taxid_map` input. Both `taxid_map` and "
            "`taxonomy` are required when running TaxVAMB."
        )
    elif (taxid_map is None) and (taxonomy is None) and (no_predictor is True):
        raise ValueError(
            "`--p-no-predictor` flag is set, but no taxonomic information was provided."
        )

    ignore_args = [
        "alignment_maps",
        "binning_workflow",
        "contigs",
        "ignore_args",
        "sample_set",
        "separator",
        "taxid_map",
        "taxonomy",
    ]
    if (taxid_map is None) and (taxonomy is None):
        ignore_args.append("no_predictor")

    kwargs = {k: v for k, v in locals().items() if k not in ignore_args}

    common_args = _process_common_input_params(
        processing_func=_process_vamb_arg, params=kwargs
    )

    if (taxid_map is not None) and (taxonomy is not None):
        taxonomy = _convert_taxonomy(taxid_map=taxid_map, taxonomy=taxonomy)

    binner = "default"
    if taxonomy is not None:
        binner = "taxvamb"
        _assert_contigs(taxonomy, sample_set, "contigs")

    bins = MultiFASTADirectoryFormat()
    for samp, props in sample_set.items():
        _process_sample(
            samp, props, binner, separator, common_args, str(bins), taxonomy
        )

    if not glob.glob(os.path.join(str(bins), "*/*.fa")):
        raise ValueError(
            "No MAGs were formed during binning, please check your inputs."
        )

    contig_map = _generate_contig_map(bins)

    return bins, contig_map


def bin_contigs_vamb(
    ctx,
    contigs,
    alignment_maps,
    taxid_map=None,
    taxonomy=None,
    min_contig_len=2000,
    minfasta=100000,
    no_predictor=False,
    threads=8,
    seed=None,
):
    kwargs = {
        key: value
        for key, value in locals().items()
        if key not in {"ctx", "contigs", "alignment_maps", "taxid_map", "taxonomy"}
    }

    binning_workflow = _get_binning_workflow(contigs, alignment_maps)
    bin_contigs = ctx.get_action("mag", "_bin_contigs_vamb")

    mags, contig_map = bin_contigs(
        contigs=contigs,
        alignment_maps=alignment_maps,
        taxid_map=taxid_map,
        taxonomy=taxonomy,
        binning_workflow=binning_workflow,
        **kwargs,
    )

    binned_ids = {
        contig for contig_ids in contig_map.view(dict).values() for contig in contig_ids
    }

    filter_contigs = ctx.get_action("assembly", "filter_contigs")
    (unbinned_contigs,) = filter_contigs(
        contigs, on="contig", ids=sorted(binned_ids), exclude_ids=True
    )

    return mags, contig_map, unbinned_contigs
