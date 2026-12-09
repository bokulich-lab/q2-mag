# ----------------------------------------------------------------------------
# Copyright (c) 2026, QIIME 2 development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE, distributed with this software.
# ----------------------------------------------------------------------------
import io
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from q2_types.feature_data import DNASequencesDirectoryFormat
from q2_types.per_sample_sequences import (
    BAMDirFmt,
    ContigSequencesDirFmt,
    MultiMAGSequencesDirFmt,
)
from qiime2 import Artifact
from qiime2.plugin.testing import TestPluginBase

from q2_types.feature_data_mag import MAGSequencesDirFmt
from ..utils import (
    EXTERNAL_CMD_WARNING,
    _align_samples_before_binning,
    _construct_param,
    _get_binning_workflow,
    _get_sample_ids,
    _get_separator,
    _process_common_input_params,
    get_feature_lengths,
    run_command,
)


def fake_processing_func(key, val):
    if isinstance(val, bool):
        return [_construct_param(key)]
    else:
        return [_construct_param(key), str(val)]


def fake_processing_func_no_falsy_filtering(key, val):
    """
    NOTE: There is a need for a function that does this since
    `_process_common_input_params` already filter falsy values.
    If a second filter is applied then some parameters are omitted.
    """
    if isinstance(val, bool):
        return [_construct_param(key)]
    else:
        return [_construct_param(key), str(val)]


class TestUtils(TestPluginBase):
    package = "q2_mag.tests"

    def setUp(self):
        super().setUp()
        self.exp_contigs = pd.DataFrame(
            {
                "id": [
                    "NZ_00000000.1_contig1",
                    "NZ_00000000.1_contig2",
                    "NZ_CP007255.1_contig1",
                    "NZ_CP007255.1_contig2",
                    "NZ_CP007255.1_contig3",
                ],
                "length": [29, 37, 12, 32, 26],
            }
        )
        self.exp_mags = pd.DataFrame(
            {
                "id": [
                    "24dee6fe-9b84-45bb-8145-de7b092533a1",
                    "ca7012fc-ba65-40c3-84f5-05aa478a7585",
                    "d65a71fa-4279-4588-b937-0747ed5d604d",
                ],
                "length": [66, 70, 363],
            }
        )
        self.exp_sequence = pd.DataFrame(
            {
                "id": [
                    "NZ_00000000.1_contig1",
                    "NZ_00000000.1_contig2",
                ],
                "length": [29, 37],
            }
        )

    @patch("sys.stdout", new_callable=io.StringIO)
    @patch("subprocess.run")
    def test_run_command_verbose(self, p1, p2):
        fake_cmd = ["samtools", "view", "/some/where/sample1_alignment.bam"]

        run_command(fake_cmd)

        exp_stdout = (
            f"{EXTERNAL_CMD_WARNING}\n\n"
            "Command: samtools view /some/where/sample1_alignment.bam\n\n"
        )
        self.assertEqual(p2.getvalue(), exp_stdout)
        p1.assert_called_once_with(fake_cmd, check=True)

    @patch("sys.stdout", new_callable=io.StringIO)
    @patch("subprocess.run")
    def test_run_command_with_env(self, p1, p2):
        fake_cmd = ["metabat2", "-i", "/some/where/sample1_contigs.fasta"]
        fake_env = {"OMP_NUM_THREADS": "2"}
        fake_loc = "/new/location"

        run_command(fake_cmd, env=fake_env, verbose=False, cwd=fake_loc)

        self.assertEqual(p2.getvalue(), "")
        p1.assert_called_once_with(fake_cmd, env=fake_env, check=True, cwd=fake_loc)

    @patch("subprocess.run")
    def test_run_command_pipe(self, p1):
        fake_cmd = ["samtools", "view", "-H", "/some/where/sample1_alignment.bam"]

        obs = run_command(fake_cmd, verbose=False, pipe=True)

        self.assertIs(obs, p1.return_value)
        p1.assert_called_once_with(
            fake_cmd, env=None, check=True, capture_output=True, text=True
        )

    def test_construct_param_simple(self):
        obs = _construct_param("test")
        exp = "--test"
        self.assertEqual(obs, exp)

    def test_construct_param_complex(self):
        obs = _construct_param("test_param")
        exp = "--test-param"
        self.assertEqual(obs, exp)

    def test_process_common_inputs_bools(self):
        kwargs = {"arg1": False, "arg2": True}
        obs = _process_common_input_params(fake_processing_func, kwargs)
        exp = ["--arg2"]
        self.assertListEqual(obs, exp)

    def test_process_common_inputs_nones(self):
        kwargs = {"arg1": "some-value", "arg2": None}
        obs = _process_common_input_params(fake_processing_func, kwargs)
        exp = ["--arg1", "some-value"]
        self.assertListEqual(obs, exp)

    def test_process_common_inputs_with_values(self):
        kwargs = {"arg1": "value1", "arg2": "value2"}
        obs = _process_common_input_params(fake_processing_func, kwargs)
        exp = ["--arg1", "value1", "--arg2", "value2"]
        self.assertListEqual(obs, exp)

    def test_process_common_inputs_mix(self):
        kwargs = {"arg1": None, "arg2": "some-value", "arg3": False, "arg4": True}
        obs = _process_common_input_params(fake_processing_func, kwargs)
        exp = ["--arg2", "some-value", "--arg4"]
        self.assertListEqual(obs, exp)

    def test_process_common_inputs_mix_with_falsy_values(self):
        data = {
            "a": 0,
            "b": 1,
            "c": 0.0,
            "d": 3.14,
            "e": "",
            "f": "Hello",
            "g": None,
            "h": 42,
            "i": 0.0,
            "j": [],
            "k": "World",
            "l": False,
            "m": True,
        }
        observed = _process_common_input_params(
            fake_processing_func_no_falsy_filtering, data
        )
        expected = [
            "--a",
            "0",
            "--b",
            "1",
            "--c",
            "0.0",
            "--d",
            "3.14",
            "--f",
            "Hello",
            "--h",
            "42",
            "--i",
            "0.0",
            "--k",
            "World",
            "--m",
        ]
        self.assertSetEqual(set(observed), set(expected))

    def test_get_binning_workflow_single_sample(self):
        contigs = Artifact.import_data(
            "SampleData[Contigs]", self.get_data_path("contigs")
        )
        maps = Artifact.import_data(
            "SampleData[AlignmentMap % Properties('contigs', 'sorted')]",
            self.get_data_path("pooled-maps/colon-separator"),
        )

        obs = _get_binning_workflow(contigs, maps)

        self.assertEqual(obs, "single-sample")

    def test_get_binning_workflow_coassembly(self):
        contigs = Artifact.import_data(
            "FeatureData[Contig % Properties('coassembled')]",
            self.get_data_path("coassembled-contigs"),
        )
        maps = Artifact.import_data(
            "SampleData[AlignmentMap % Properties('contigs', 'sorted', 'coassembled')]",
            self.get_data_path("coassembled-maps"),
        )

        obs = _get_binning_workflow(contigs, maps)

        self.assertEqual(obs, "co-assembly")

    def test_get_binning_workflow_multi_sample(self):
        contigs = Artifact.import_data(
            "FeatureData[Contig % Properties('pooled')]",
            self.get_data_path("pooled-contigs/colon-separator"),
        )
        maps = Artifact.import_data(
            "SampleData[AlignmentMap % Properties('contigs', 'sorted', 'pooled')]",
            self.get_data_path("pooled-maps/colon-separator"),
        )

        obs = _get_binning_workflow(contigs, maps)

        self.assertEqual(obs, "multi-sample")

    def test_get_binning_workflow_coassembly_invalid_maps(self):
        contigs = Artifact.import_data(
            "FeatureData[Contig % Properties('coassembled')]",
            self.get_data_path("coassembled-contigs"),
        )
        maps = Artifact.import_data(
            "SampleData[AlignmentMap % Properties('sorted')]",
            self.get_data_path("coassembled-maps"),
        )

        with self.assertRaisesRegex(
            ValueError, "provided co-assembled contigs.*Expected maps of the type"
        ):
            _get_binning_workflow(contigs, maps)

    def test_get_binning_workflow_multi_sample_invalid_maps(self):
        contigs = Artifact.import_data(
            "FeatureData[Contig % Properties('pooled')]",
            self.get_data_path("pooled-contigs/colon-separator"),
        )
        maps = Artifact.import_data(
            "SampleData[AlignmentMap % Properties('sorted')]",
            self.get_data_path("pooled-maps/colon-separator"),
        )

        with self.assertRaisesRegex(
            ValueError, "provided pooled contigs.*Expected maps of the type"
        ):
            _get_binning_workflow(contigs, maps)

    def test_get_binning_workflow_unsupported_contigs(self):
        contigs = Artifact.import_data(
            "FeatureData[Sequence]",
            self.get_data_path("sequences/dna-sequences.fasta"),
        )

        with self.assertRaises(NotImplementedError):
            _get_binning_workflow(contigs, None)

    def test_align_samples_before_binning_pairs_by_id(self):
        with (
            TemporaryDirectory() as contigs_path,
            TemporaryDirectory() as maps_path,
        ):
            expected = {}
            for sample, bam_name in (
                ("c1_l2", "c1_l2.bam"),
                ("c1_l20", "c1_l20_alignment.bam"),
            ):
                contig = Path(contigs_path) / f"{sample}_contigs.fa"
                bam = Path(maps_path) / bam_name
                contig.touch()
                bam.touch()
                expected[sample] = {"contigs": str(contig), "map": [str(bam)]}

            contigs = ContigSequencesDirFmt(contigs_path, mode="r")
            maps = BAMDirFmt(maps_path, mode="r")

            obs, separator = _align_samples_before_binning(
                contigs, maps, "single-sample"
            )

            self.assertDictEqual(obs, expected)
            self.assertEqual(separator, "")

    def test_align_samples_before_binning_mismatched_ids(self):
        contigs = ContigSequencesDirFmt(self.get_data_path("contigs"), mode="r")
        for bam_samples in (("sample1",), ("sample1", "sample3")):
            with self.subTest(bam_samples=bam_samples), TemporaryDirectory() as path:
                for sample in bam_samples:
                    (Path(path) / f"{sample}_alignment.bam").touch()
                maps = BAMDirFmt(path, mode="r")

                with self.assertRaisesRegex(
                    Exception,
                    "Contigs and alignment maps should belong to the same sample "
                    "set. You provided contigs for samples: sample1, sample2 but "
                    f"maps for samples: {', '.join(bam_samples)}\\. Please check "
                    "your inputs and try again.",
                ):
                    _align_samples_before_binning(contigs, maps, "single-sample")

    def test_get_separator(self):
        for separator in (":", ";", "_", "|", ".", "C"):
            with self.subTest(separator=separator):
                obs = _get_separator(f"sample1{separator}contig1", "sample1")
                self.assertEqual(obs, separator)

    def test_get_separator_invalid(self):
        with self.assertRaisesRegex(AssertionError, "'!' is not a valid separator"):
            _get_separator("sample1!contig1", "sample1")

    def test_get_separator_header_has_wrong_sample_id(self):
        with self.assertRaisesRegex(
            ValueError,
            r"Contig header, 'sample2:contig1', must start with sample ID, 'sample1'\.",
        ):
            _get_separator("sample2:contig1", "sample1")

    def test_get_separator_header_too_short(self):
        with self.assertRaisesRegex(
            ValueError, "No separator found in contig header, 'sample1'"
        ):
            _get_separator("sample1", "sample1")

    def test_get_sample_ids_pooled(self):
        for directory, separator in (
            ("colon-separator", ":"),
            ("semicolon-separator", ";"),
        ):
            with self.subTest(separator=separator):
                contigs = ContigSequencesDirFmt(
                    self.get_data_path(f"pooled-contigs/{directory}"), mode="r"
                )

                obs, obs_separator = _get_sample_ids(contigs, ["sample1", "sample2"])

                self.assertSetEqual(obs, {"sample1", "sample2"})
                self.assertEqual(obs_separator, separator)

    def test_get_sample_ids_with_underscores(self):
        contigs = ContigSequencesDirFmt(
            self.get_data_path("pooled-contigs/sample-id-underscores"), mode="r"
        )

        obs, separator = _get_sample_ids(contigs, ["sample_1", "sample_10"])

        self.assertSetEqual(obs, {"sample_1", "sample_10"})
        self.assertEqual(separator, ":")

    def test_get_sample_ids_coassembled(self):
        contigs = ContigSequencesDirFmt(
            self.get_data_path("coassembled-contigs"), mode="r"
        )

        obs, separator = _get_sample_ids(contigs, ["pooled"])

        self.assertSetEqual(obs, {"pooled"})
        self.assertEqual(separator, ":")

    def test_get_sample_ids_empty_contigs(self):
        with TemporaryDirectory() as contigs_path:
            (Path(contigs_path) / "sample1_contigs.fasta").touch()
            contigs = ContigSequencesDirFmt(contigs_path, mode="r")

            obs, obs_separator = _get_sample_ids(contigs, ["sample1"])

        self.assertSetEqual(obs, set())
        self.assertEqual(obs_separator, "")

    def test_get_sample_ids_multiple_fasta_files(self):
        contigs = ContigSequencesDirFmt(self.get_data_path("contigs"), mode="r")

        with self.assertRaisesRegex(
            ValueError, r"Expected exactly one FASTA file, but found 2\."
        ):
            _get_sample_ids(contigs, ["sample1", "sample2"])

    def test_get_sample_ids_unmatched_first_header(self):
        contigs = ContigSequencesDirFmt(
            self.get_data_path("pooled-contigs/colon-separator"), mode="r"
        )

        with self.assertRaisesRegex(
            ValueError,
            r"The first contig header, 'sample1:contig1', does not match any of the "
            r"expected samples: 'sample3', 'sample4'.",
        ):
            _get_sample_ids(contigs, ["sample3", "sample4"])

    def test_align_samples_before_binning_multi_sample(self):
        for directory, separator in (
            ("colon-separator", ":"),
            ("semicolon-separator", ";"),
        ):
            with self.subTest(separator=separator):
                contigs_path = self.get_data_path(f"pooled-contigs/{directory}")
                maps_path = self.get_data_path(f"pooled-maps/{directory}")
                contigs = ContigSequencesDirFmt(contigs_path, mode="r")
                maps = BAMDirFmt(maps_path, mode="r")

                obs, obs_separator = _align_samples_before_binning(
                    contigs, maps, "multi-sample"
                )

                self.assertDictEqual(
                    obs,
                    {
                        "pooled": {
                            "contigs": str(Path(contigs_path) / "pooled_contigs.fa"),
                            "map": [
                                str(Path(maps_path) / "sample1.bam"),
                                str(Path(maps_path) / "sample2.bam"),
                            ],
                        }
                    },
                )
                self.assertEqual(obs_separator, separator)

    def test_align_samples_before_binning_coassembly(self):
        contigs_path = self.get_data_path("coassembled-contigs")
        maps_path = self.get_data_path("coassembled-maps")
        contigs = ContigSequencesDirFmt(contigs_path, mode="r")
        maps = BAMDirFmt(maps_path, mode="r")

        obs, separator = _align_samples_before_binning(contigs, maps, "co-assembly")

        self.assertDictEqual(
            obs,
            {
                "pooled": {
                    "contigs": str(Path(contigs_path) / "pooled.fasta"),
                    "map": [
                        str(Path(maps_path) / "sample1.bam"),
                        str(Path(maps_path) / "sample2.bam"),
                    ],
                }
            },
        )
        self.assertEqual(separator, "")

    def test_align_samples_before_binning_multi_sample_mismatched_ids(self):
        contigs = ContigSequencesDirFmt(
            self.get_data_path("pooled-contigs/colon-separator"), mode="r"
        )
        bam = self.get_data_path("pooled-maps/colon-separator/sample1.bam")
        with TemporaryDirectory() as path:
            for sample in ("sample1", "sample2", "sample3"):
                shutil.copy(bam, Path(path) / f"{sample}.bam")
            maps = BAMDirFmt(path, mode="r")

            with self.assertRaisesRegex(
                Exception,
                "Contigs and alignment maps should belong to the same sample set",
            ):
                _align_samples_before_binning(contigs, maps, "multi-sample")

    def test_align_samples_before_binning_invalid_workflow(self):
        contigs = ContigSequencesDirFmt(
            self.get_data_path("coassembled-contigs"), mode="r"
        )
        maps = BAMDirFmt(self.get_data_path("coassembled-maps"), mode="r")

        with self.assertRaisesRegex(
            ValueError,
            "Binning workflow must be one of single-sample, multi-sample, or "
            "co-assembly. You provided: invalid.",
        ):
            _align_samples_before_binning(contigs, maps, "invalid")

    def test_get_feature_lengths_mag(self):
        self.get_feature_lengths_test_helper(
            MAGSequencesDirFmt, "mags-derep", self.exp_mags.copy()
        )

    def test_get_feature_lengths_mags(self):
        self.get_feature_lengths_test_helper(
            MultiMAGSequencesDirFmt, "sample_data_mags", self.exp_mags.copy()
        )

    def test_get_feature_lengths_contigs(self):
        self.get_feature_lengths_test_helper(
            ContigSequencesDirFmt, "contigs", self.exp_contigs
        )

    def test_get_feature_lengths_sequence(self):
        self.get_feature_lengths_test_helper(
            DNASequencesDirectoryFormat, "sequences", self.exp_sequence
        )

    def get_feature_lengths_test_helper(self, dir_format, file_name, exp):
        mags = dir_format(self.get_data_path(file_name), mode="r")
        obs = get_feature_lengths(mags)
        exp.set_index("id", inplace=True)
        pd.testing.assert_frame_equal(obs, exp)
