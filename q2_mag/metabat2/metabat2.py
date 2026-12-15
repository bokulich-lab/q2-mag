# ----------------------------------------------------------------------------
# Copyright (c) 2026, QIIME 2 development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE, distributed with this software.
# ----------------------------------------------------------------------------
import glob
import os.path
import re
import shutil
import tempfile
from uuid import uuid4

from q2_types.feature_data import DNAIterator
from q2_types.per_sample_sequences import (
    BAMDirFmt,
    ContigSequencesDirFmt,
    MultiFASTADirectoryFormat,
)
import skbio

from q2_mag.utils import (
    _align_samples_before_binning,
    _get_binning_workflow,
    _process_common_input_params,
    run_command,
)
from q2_mag.metabat2.utils import _process_metabat2_arg


def _estimate_depth(samp_name, samp_props, loc):
    depth_fp = os.path.join(str(loc), f"{samp_name}_depth.txt")
    run_command(
        [
            "jgi_summarize_bam_contig_depths",
            "--outputDepth",
            depth_fp,
            *samp_props["map"],
        ],
        verbose=True,
    )
    return depth_fp


def _run_metabat2(samp_name, samp_props, loc, depth_fp, common_args):
    bins_dp = os.path.join(loc, samp_name)
    bins_prefix = os.path.join(bins_dp, "bin")
    os.makedirs(bins_dp)
    cmd = [
        "metabat2",
        "-i",
        samp_props["contigs"],
        "-a",
        depth_fp,
        "-o",
        bins_prefix,
        "--unbinned",
    ]
    cmd.extend(common_args)
    run_command(cmd, verbose=True)
    return bins_dp


def _write_split_bins(
    bin_fp: str,
    separator: str,
    result_loc: str,
) -> None:
    """Writes a separate FASTA file for each sample found in the provided bin.

    Uses the sample ID in each contig's FASTA header to group the contigs. Write each
    group to ``<result_loc>/<sample_id>/<uuid>.fa`` and preserve the original contig
    IDs.

    Args:
        bin_fp: Path to the FASTA file containing the contigs in one bin.
        separator: Character separating the sample ID and contig ID in each header.
        result_loc: Root directory for the sample-specific bin files.

    Returns:
        None. The split bins are written to disk.
    """
    records_by_sample = {}
    for record in skbio.read(bin_fp, format="fasta", verify=False):
        sample_id = record.metadata["id"].split(separator, 1)[0]
        records_by_sample.setdefault(sample_id, []).append(record)

    for sample_id, records in records_by_sample.items():
        dest_dir = os.path.join(str(result_loc), sample_id)
        os.makedirs(dest_dir, exist_ok=True)
        new_bin = os.path.join(dest_dir, f"{uuid4()}.fa")
        skbio.write((record for record in records), format="fasta", into=new_bin)


def _process_sample(
    samp_name,
    samp_props,
    binning_workflow,
    separator,
    common_args,
    result_loc,
    unbinned_loc,
):
    with tempfile.TemporaryDirectory() as tmp:
        # calculate depth
        depth_fp = _estimate_depth(samp_name, samp_props, tmp)

        # run metabat2
        bins_dp = _run_metabat2(samp_name, samp_props, tmp, depth_fp, common_args)

        all_outputs = glob.glob(os.path.join(bins_dp, "*.fa"))
        all_bins = [x for x in all_outputs if re.search(r"bin\.[0-9]+\.fa$", x)]
        unbinned_fp = os.path.join(bins_dp, "bin.unbinned.fa")

        # rename using UUID v4
        bin_dest_dir = os.path.join(str(result_loc), samp_name)
        for old_bin in all_bins:
            if binning_workflow == "multi-sample":
                _write_split_bins(old_bin, separator, result_loc)
                continue

            os.makedirs(bin_dest_dir, exist_ok=True)
            new_bin = os.path.join(bin_dest_dir, f"{uuid4()}.fa")
            shutil.move(old_bin, new_bin)

        # move unbinned contigs
        unbinned_dest = os.path.join(str(unbinned_loc), f"{samp_name}_contigs.fa")
        if os.path.isfile(unbinned_fp):
            shutil.move(unbinned_fp, unbinned_dest)


def _generate_contig_map(bins: MultiFASTADirectoryFormat) -> dict:
    contig_map = {}
    for bin_fp, _ in bins.sequences.iter_views(DNAIterator):
        # bin_fp will look like /path/to/some/where/uuid4-bin-name.fa
        bin_id = os.path.splitext(os.path.basename(bin_fp))[0]
        seqs = skbio.read(
            os.path.join(str(bins), str(bin_fp)), format="fasta", verify=False
        )
        contigs = [x.metadata["id"] for x in seqs]
        contig_map[bin_id] = contigs
    return contig_map


def _bin_contigs_metabat(
    contigs: ContigSequencesDirFmt,
    alignment_maps: BAMDirFmt,
    binning_workflow: str,
    min_contig: int = None,
    max_p: int = None,
    min_s: int = None,
    max_edges: int = None,
    p_tnf: int = None,
    no_add: bool = None,
    min_cv: int = None,
    min_cv_sum: int = None,
    min_cls_size: int = 100000,
    num_threads: int = None,
    seed: int = None,
    debug: bool = None,
    verbose: bool = None,
) -> (MultiFASTADirectoryFormat, dict, ContigSequencesDirFmt):
    kwargs = {
        k: v
        for k, v in locals().items()
        if k not in ["contigs", "alignment_maps", "binning_workflow"]
    }

    sample_set, separator = _align_samples_before_binning(
        contigs, alignment_maps, binning_workflow
    )

    common_args = _process_common_input_params(
        processing_func=_process_metabat2_arg,
        params=kwargs,
    )

    bins = MultiFASTADirectoryFormat()
    unbinned = ContigSequencesDirFmt()
    for samp, props in sample_set.items():
        _process_sample(
            samp,
            props,
            binning_workflow,
            separator,
            common_args,
            str(bins),
            str(unbinned),
        )

    if not glob.glob(os.path.join(str(bins), "*/*.fa")):
        raise ValueError(
            "No MAGs were formed during binning, please check your inputs."
        )

    contig_map = _generate_contig_map(bins)

    return bins, contig_map, unbinned


def bin_contigs_metabat(
    ctx,
    contigs,
    alignment_maps,
    min_contig=None,
    max_p=None,
    min_s=None,
    max_edges=None,
    p_tnf=None,
    no_add=None,
    min_cv=None,
    min_cv_sum=None,
    min_cls_size=100000,
    num_threads=None,
    seed=None,
    debug=None,
    verbose=None,
):
    kwargs = {
        k: v
        for k, v in locals().items()
        if k not in ["ctx", "contigs", "alignment_maps"]
    }

    binning_workflow = _get_binning_workflow(contigs, alignment_maps)
    bin_contigs = ctx.get_action("mag", "_bin_contigs_metabat")

    mags, contig_map, unbinned_contigs = bin_contigs(
        contigs,
        alignment_maps,
        binning_workflow,
        **kwargs,
    )

    return mags, contig_map, unbinned_contigs
