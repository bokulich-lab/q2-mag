# ----------------------------------------------------------------------------
# Copyright (c) 2026, QIIME 2 development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE, distributed with this software.
# ----------------------------------------------------------------------------
import os
import subprocess
from itertools import chain
from typing import List, Union

import pandas as pd
import skbio
from q2_assembly._action_params import ALLOWED_SEPARATORS
from q2_types.feature_data import DNASequencesDirectoryFormat, FeatureData
from q2_types.feature_data_mag import Contig, MAGSequencesDirFmt
from q2_types.per_sample_sequences import (
    AlignmentMap,
    BAMDirFmt,
    ContigSequencesDirFmt,
    Contigs,
    MultiMAGSequencesDirFmt,
)
from q2_types.sample_data import SampleData
from rachis.core.type import Properties

EXTERNAL_CMD_WARNING = (
    "Running external command line application(s). "
    "This may print messages to stdout and/or stderr.\n"
    "The command(s) being run are below. These commands "
    "cannot be manually re-run as they will depend on "
    "temporary files that no longer exist."
)


def run_command(cmd, env=None, verbose=True, pipe=False, **kwargs):
    if verbose:
        print(EXTERNAL_CMD_WARNING)
        print("\nCommand:", end=" ")
        print(" ".join(cmd), end="\n\n")

    if pipe:
        result = subprocess.run(
            cmd, env=env, check=True, capture_output=True, text=True
        )
        return result

    if env:
        subprocess.run(cmd, env=env, check=True, **kwargs)
    else:
        subprocess.run(cmd, check=True, **kwargs)


def _construct_param(arg_name):
    """Converts argument name into a command line parameter."""
    return f'--{arg_name.replace("_", "-")}'


def _process_common_input_params(processing_func, params: dict) -> List[str]:
    """Converts provided arguments and their values.

    Conversion is entirely dependent on the passed 'processing_func'
    that processes individual arguments. The output is a list of
    parameters with their values that can be directly passed to the
    respective command.

    Arguments without any value are skipped.
    Any other argument is processed using the 'processing_func' and
    appended to the final list.

    Args:
        processing_func: Function to be used for formatting a single argument.
        params (dict): Dictionary of parameter: value pairs to be processed.

    Returns:
        processed_args (list): List of processed arguments and their values.

    """
    processed_args = []
    for arg_key, arg_val in params.items():
        # This if condition excludes arguments which are falsy
        # (False, None, "", []), except for integers and floats.
        if type(arg_val) == int or type(arg_val) == float or arg_val:  # noqa: E721
            processed_args.extend(processing_func(arg_key, arg_val))

    return processed_args


def colorify(string: str):
    return "%s%s%s" % ("\033[1;32m", string, "\033[0m")


def _get_separator(
    header_id: str,
    sample_id: str,
) -> str:
    """Extract the separator separating the sample ID from the rest of the header. The
    separator is a single character following the sample ID:

        <sample_id><separator><contig_id>

    Args:
        header_id (str): Full header ID.
        sample_id (str): Sample ID. Must be a subset of the full header ID.

    Raises:
        ValueError: If the provided header does not start with ``sample_id``, if no
            separator follows the sample ID or if the extracted character is not a valid
            separator.

    Returns:
        str: The separator character following the sample ID.
    """
    if not header_id.startswith(sample_id):
        raise ValueError(
            f"Contig header, {header_id!r}, must start with sample ID, {sample_id!r}."
        )

    if len(header_id) <= len(sample_id):
        raise ValueError(f"No separator found in contig header, {header_id!r}.")

    separator = header_id[len(sample_id)]

    if separator not in ALLOWED_SEPARATORS:
        raise AssertionError(
            f"{separator!r} is not a valid separator. Must be one of: "
            f"{", ".join(ALLOWED_SEPARATORS)}"
        )

    return separator


def _get_sample_ids(
    contigs: ContigSequencesDirFmt, expected_samples: list[str]
) -> tuple[set[str], str]:
    """Returns a 2-sized tuple where the first item is a set of sample IDs found within
    the provided contigs, and the second item is the character separating the sample ID
    and the contig ID. Exactly 1 FASTA file is expected in the contigs. FASTA headers
    are expected to use the following format:

        <sample_id><separator><contig_id>

    Args:
        contigs (ContigSequencesDirFmt): Set of contigs in which the sample IDs are to
            be found
        expected_samples (list[str]): List of sample IDs expected in the contig headers

    Raises:
        ValueError: If the provided set of contigs contain more than FASTA file.

    Returns:
        tuple[set[str], str]: Set of sample IDs together with the separator found
    """
    samples_found = set()
    separator = ""

    fasta_paths = contigs.sample_dict().values()
    if len(fasta_paths) != 1:
        raise ValueError(
            f"Expected exactly one FASTA file, but found {len(fasta_paths)}."
        )

    (fasta_fp,) = fasta_paths

    headers = (
        contig.metadata["id"]
        for contig in skbio.io.read(fasta_fp, format="fasta", verify=False)
    )
    first_header = next(headers, None)
    if first_header is None:
        return (samples_found, separator)

    samples_descending = sorted(expected_samples, key=len, reverse=True)

    for sample_id in samples_descending:
        if first_header.startswith(sample_id):
            separator = _get_separator(first_header, sample_id)
            break

    if not separator:
        raise ValueError(
            f"The first contig header, {first_header!r}, does not match any of the "
            f"expected samples: {', '.join(map(repr, expected_samples))}."
        )

    for header in chain((first_header,), headers):
        samples_found.add(header.split(separator, 1)[0])

    return (samples_found, separator)


def _get_binning_workflow(contigs, alignment_maps) -> str:
    """Select a binning workflow and validate the alignment map type."""
    if contigs.type <= SampleData[Contigs]:
        return "single-sample"

    if contigs.type <= FeatureData[Contig % Properties("coassembled")]:
        contig_property = "coassembled"
        contig_description = "co-assembled"
        workflow = "co-assembly"
    elif contigs.type <= FeatureData[Contig % Properties("pooled")]:
        contig_property = "pooled"
        contig_description = "pooled"
        workflow = "multi-sample"
    else:
        raise NotImplementedError()

    expected_maps_type = SampleData[
        AlignmentMap % Properties("contigs", "sorted", contig_property)
    ]
    if not alignment_maps.type <= expected_maps_type:
        raise ValueError(
            f"You provided {contig_description} contigs but alignment maps of the type "
            f"{alignment_maps.type}. Expected maps of the type {expected_maps_type}"
        )

    return workflow


def _align_samples_before_binning(
    contigs: ContigSequencesDirFmt,
    alignment_maps: BAMDirFmt,
    binning_workflow: str,
) -> tuple[dict[str, dict[str, str | list[str]]], str]:
    """Pair FASTA paths with BAM path lists and return the sample ID separator."""
    if binning_workflow not in ("single-sample", "multi-sample", "co-assembly"):
        raise ValueError(
            "Binning workflow must be one of single-sample, multi-sample, or "
            f"co-assembly. You provided: {binning_workflow}."
        )

    contigs_by_sample = contigs.sample_dict()
    maps_by_sample = alignment_maps.file_dict()
    fasta_samples = contigs_by_sample.keys()
    bam_samples = maps_by_sample.keys()
    separator = ""

    if binning_workflow == "multi-sample":
        fasta_samples, separator = _get_sample_ids(contigs, list(bam_samples))

    if binning_workflow != "co-assembly" and fasta_samples != bam_samples:
        raise Exception(
            "Contigs and alignment maps should belong to the same sample set. "
            f'You provided contigs for samples: {", ".join(fasta_samples)} '
            f'but maps for samples: {", ".join(bam_samples)}. Please check '
            "your inputs and try again."
        )

    if binning_workflow == "single-sample":
        return (
            {
                sample: {"contigs": contig_path, "map": [maps_by_sample[sample]]}
                for sample, contig_path in contigs_by_sample.items()
            },
            separator,
        )

    return (
        {
            "pooled": {
                "contigs": next(iter(contigs_by_sample.values())),
                "map": list(maps_by_sample.values()),
            }
        },
        separator,
    )


def get_feature_lengths(
    features: Union[
        MAGSequencesDirFmt,
        MultiMAGSequencesDirFmt,
        ContigSequencesDirFmt,
        DNASequencesDirectoryFormat,
    ],
) -> pd.DataFrame:
    """Calculate lengths of features in a feature data object."""
    ids, lengths = [], []
    per_sequence = False

    # for FeatureData[Sequence]
    if isinstance(features, DNASequencesDirectoryFormat):
        sample_dict = {"": {"": os.path.join(str(features), "dna-sequences.fasta")}}
        per_sequence = True

        # For SampleData[Contigs]
    elif isinstance(features, ContigSequencesDirFmt):
        sample_dict = {"": features.sample_dict()}
        per_sequence = True

    # For SampleData[MAGs]
    elif isinstance(features, MultiMAGSequencesDirFmt):
        sample_dict = features.sample_dict()

    # For FeatureData[MAG]
    else:
        sample_dict = {"": features.feature_dict()}

    for _, file_dict in sample_dict.items():
        for _id, fp in file_dict.items():
            sequences = skbio.io.read(fp, format="fasta", verify=False)

            if per_sequence:
                for seq in sequences:
                    ids.append(seq.metadata["id"])
                    lengths.append(len(seq))
            else:
                ids.append(_id)
                lengths.append(sum(len(seq) for seq in sequences))

    df = pd.DataFrame({"id": ids, "length": lengths})
    df.set_index("id", inplace=True)
    return df
