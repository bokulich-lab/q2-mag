# ----------------------------------------------------------------------------
# Copyright (c) 2026, QIIME 2 development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE, distributed with this software.
# ----------------------------------------------------------------------------
import glob
import os
import shutil
import tempfile
import pandas as pd
import unittest
from pathlib import Path
from unittest.mock import ANY, MagicMock, call, patch, sentinel

from q2_types.per_sample_sequences import (
    BAMDirFmt,
    ContigSequencesDirFmt,
    MultiFASTADirectoryFormat,
)
from rachis.plugin.testing import TestPluginBase
from rachis.sdk import Artifact, Context

from q2_mag.vamb.vamb import (
    _assert_contigs,
    _assert_reference_integrity,
    _assert_taxids,
    _bin_contigs_vamb,
    _convert_taxonomy,
    _process_sample,
    _run_vamb,
    bin_contigs_vamb,
)


class TestVAMB(TestPluginBase):
    package = "q2_mag.vamb.tests"

    def test_assert_reference_integrity_ok(self):
        contigs_path = self.get_data_path("contigs")
        maps_path = self.get_data_path("maps")

        sample_set = {
            "samp1": {
                "contigs": str(Path(contigs_path) / "samp1_contigs.fa"),
                "map": [str(Path(maps_path) / "samp1_alignment.bam")],
            },
            "samp2": {
                "contigs": str(Path(contigs_path) / "samp2_contigs.fa"),
                "map": [str(Path(maps_path) / "samp2_alignment.bam")],
            },
        }

        _assert_reference_integrity(sample_set, "contigs", "map")

    def test_assert_reference_integrity_mismatch(self):
        contigs_path = self.get_data_path("contigs")
        maps_path = self.get_data_path("maps")

        sample_set = {
            "samp1": {
                "contigs": str(Path(contigs_path) / "samp1_contigs.fa"),
                "map": [str(Path(maps_path) / "samp2_alignment.bam")],
            },
            "samp2": {
                "contigs": str(Path(contigs_path) / "samp2_contigs.fa"),
                "map": [str(Path(maps_path) / "samp1_alignment.bam")],
            },
        }

        with self.assertRaisesRegex(
            Exception,
            "Alignment maps do not match the corresponding contigs in at least one "
            "sample. The following samples had a mismatch in count, name, order, and "
            "or length:",
        ):
            _assert_reference_integrity(sample_set, "contigs", "map")

    def test_assert_contigs_ok(self):
        contigs_path = self.get_data_path("contigs")
        sample_set = {
            "samp1": {
                "contigs": str(Path(contigs_path) / "samp1_contigs.fa"),
            },
        }

        taxonomy_fp = self.get_data_path("/taxonomy/samp1_contigs_taxonomy.tsv")
        taxonomy_df = pd.read_csv(taxonomy_fp, sep="\t")

        _assert_contigs(taxonomy_df, sample_set, "contigs")

    def test_assert_contigs_non_matching(self):
        contigs_path = self.get_data_path("contigs")
        sample_set = {
            "samp1": {
                "contigs": str(Path(contigs_path) / "samp1_contigs.fa"),
            },
        }

        taxonomy_fp = self.get_data_path("/taxonomy/taxonomy.tsv")
        taxonomy_df = pd.read_csv(taxonomy_fp, sep="\t")

        with self.assertRaisesRegex(
            ValueError,
            r"At least one contig ID, in 1\+ samples, is missing from the taxonomical "
            r"classification provided. The following samples have contig IDs not "
            r"present in the taxonomy:",
        ):
            _assert_contigs(taxonomy_df, sample_set, "contigs")

    @patch("subprocess.run")
    def test_run_vamb_ok(self, p1):
        fake_props = {"map": ["/some/where/map.bam"], "contigs": "/a/b/co.fa"}
        fake_args = ["--verbose", "--minfasta", "1000", "-m", "2000"]

        with tempfile.TemporaryDirectory() as fake_loc:
            obs_fp = _run_vamb(
                "default", "samp1", fake_props, fake_loc, fake_args, "", None
            )
            exp_fp = os.path.join(fake_loc, "samp1")

            self.assertEqual(exp_fp, obs_fp)

            exp_cmd = [
                "vamb",
                "bin",
                "default",
                "--fasta",
                fake_props["contigs"],
                "--bamdir",
                ANY,
                "--outdir",
                os.path.join(fake_loc, "samp1", "bin"),
                "-o",
                "",
            ]
            exp_cmd.extend(fake_args)
            p1.assert_called_once_with(exp_cmd, check=True)

    @patch("subprocess.run")
    def test_run_taxvamb_ok(self, p1):
        fake_props = {"map": ["/some/where/map.bam"], "contigs": "/a/b/co.fa"}
        fake_args = ["--verbose", "--minfasta", "1000", "-m", "2000"]
        taxonomy_fp = self.get_data_path("/taxonomy/taxonomy.tsv")
        taxonomy_df = pd.read_csv(taxonomy_fp, sep="\t")

        with tempfile.TemporaryDirectory() as fake_loc:
            obs_fp = _run_vamb(
                "default", "samp1", fake_props, fake_loc, fake_args, "", taxonomy_df
            )
            exp_fp = os.path.join(fake_loc, "samp1")

            self.assertEqual(exp_fp, obs_fp)

            exp_cmd = [
                "vamb",
                "bin",
                "default",
                "--fasta",
                fake_props["contigs"],
                "--bamdir",
                ANY,
                "--outdir",
                os.path.join(fake_loc, "samp1", "bin"),
                "-o",
                "",
            ]
            exp_cmd.extend(fake_args)
            exp_cmd.extend(["--taxonomy", os.path.join(fake_loc, "taxonomy.tsv")])
            p1.assert_called_once_with(exp_cmd, check=True)

    @patch("tempfile.TemporaryDirectory")
    @patch("q2_mag.vamb.vamb.uuid4")
    @patch("q2_mag.vamb.vamb._run_vamb")
    def test_process_sample(self, p1, p2, p3):
        fake_props = {
            "map": "some/where/samp1_alignment.bam",
            "contigs": "some/where/samp1_contigs.fasta",
        }
        fake_args = ["--verbose", "--minfasta", "1000", "-m", "2000"]

        p2.side_effect = [
            "522775d4-b1c6-4ee3-8b47-cd990f17eb8b",
            "684db670-6304-4f33-a0ea-7f570532e178",
            "37356c23-b8db-4bbe-b4c9-d35e1cef615b",
            "51c19113-31f0-4e4c-bbb3-b9df26b949f3",
        ]
        fake_temp_dir = tempfile.mkdtemp()
        p3.return_value.__enter__.return_value = fake_temp_dir

        with tempfile.TemporaryDirectory() as fake_loc:
            p1.return_value = os.path.join(fake_loc, "samp1")

            # copy two expected bins to the new location
            samp1_bins_fp = self.get_data_path("bins-no-uuid/samp1")
            shutil.copytree(
                samp1_bins_fp,
                os.path.join(fake_loc, "samp1", "bin", "bins"),
                dirs_exist_ok=True,
            )

            _process_sample(
                "samp1", fake_props, "default", "", fake_args, fake_loc, None
            )

            # find the newly formed bins
            obs_bins = set(
                [
                    x.split("/")[-1]
                    for x in glob.glob(os.path.join(fake_loc, "samp1", "*.fa"))
                ]
            )
            exp_bins = {
                "522775d4-b1c6-4ee3-8b47-cd990f17eb8b.fa",
                "684db670-6304-4f33-a0ea-7f570532e178.fa",
            }
            self.assertSetEqual(exp_bins, obs_bins)

            p1.assert_called_once_with(
                "default", "samp1", fake_props, ANY, fake_args, "", None
            )

    @patch("q2_mag.vamb.vamb.MultiFASTADirectoryFormat")
    @patch("q2_mag.vamb.vamb._process_sample")
    def test_bin_contigs_vamb(self, p1, p2):
        input_contigs = self.get_data_path("contigs")
        input_maps = self.get_data_path("maps")
        contigs = ContigSequencesDirFmt(input_contigs, mode="r")
        maps = BAMDirFmt(input_maps, mode="r")

        args = ["-m", "2000", "--minfasta", "1000", "-p", "8"]

        mock_bins = MultiFASTADirectoryFormat(self.get_data_path("bins"), "r")
        p2.return_value = mock_bins

        obs_bins, obs_map = _bin_contigs_vamb(
            contigs, maps, "single-sample", minfasta=1000
        )

        self.assertIsInstance(obs_bins, MultiFASTADirectoryFormat)
        p1.assert_has_calls(
            [
                call(
                    "samp1",
                    {
                        "contigs": self.get_data_path("/contigs/samp1_contigs.fa"),
                        "map": [self.get_data_path("/maps/samp1_alignment.bam")],
                    },
                    "default",
                    "",
                    args,
                    str(mock_bins),
                    None,
                ),
                call(
                    "samp2",
                    {
                        "contigs": self.get_data_path("/contigs/samp2_contigs.fa"),
                        "map": [self.get_data_path("/maps/samp2_alignment.bam")],
                    },
                    "default",
                    "",
                    args,
                    str(mock_bins),
                    None,
                ),
            ]
        )

        # find the newly formed bins
        obs_bins = sorted(
            [
                sorted(
                    [
                        "/".join(x.split("/")[-2:])
                        for x in glob.glob(
                            os.path.join(str(obs_bins), f"samp{y}", "*.fa")
                        )
                    ]
                )
                for y in (1, 2)
            ]
        )
        exp_bins = [
            [
                "samp1/522775d4-b1c6-4ee3-8b47-cd990f17eb8b.fa",
                "samp1/684db670-6304-4f33-a0ea-7f570532e178.fa",
            ],
            [
                "samp2/37356c23-b8db-4bbe-b4c9-d35e1cef615b.fa",
                "samp2/51c19113-31f0-4e4c-bbb3-b9df26b949f3.fa",
            ],
        ]
        self.assertListEqual(exp_bins, obs_bins)

    @patch("q2_mag.vamb.vamb._run_vamb")
    def test_bin_contigs_vamb_coassembly(self, p1):
        self.package = "q2_mag.tests"
        contigs = ContigSequencesDirFmt()
        fasta = contigs.path / "pooled.fasta"
        shutil.copy(self.get_data_path("coassembled-contigs/pooled.fasta"), fasta)
        maps = BAMDirFmt(self.get_data_path("coassembled-maps"), mode="r")

        with tempfile.TemporaryDirectory() as output:
            bins_path = Path(output) / "bin" / "bins"
            bins_path.mkdir(parents=True)
            shutil.copy(fasta, bins_path / "bin.1.fna")
            p1.return_value = output

            obs_bins, obs_map = _bin_contigs_vamb(contigs, maps, "co-assembly")

        p1.assert_called_once_with(
            "default",
            "pooled",
            {
                "contigs": str(fasta),
                "map": [str(maps.path / f"sample{i}.bam") for i in (1, 2)],
            },
            ANY,
            ["-m", "2000", "--minfasta", "100000", "-p", "8"],
            "",
            None,
        )
        fasta_files = list(obs_bins.path.glob("*/*.fa"))
        self.assertEqual(len(fasta_files), 1)
        self.assertEqual(fasta_files[0].parent.name, "pooled")
        self.assertDictEqual(
            obs_map, {fasta_files[0].stem: ["pooled:contig1", "pooled:contig2"]}
        )

    @patch("q2_mag.vamb.vamb._run_vamb")
    def test_bin_contigs_vamb_multi_sample(self, p1):
        self.package = "q2_mag.tests"
        contigs = ContigSequencesDirFmt()
        fasta = contigs.path / "pooled_contigs.fa"
        shutil.copy(
            self.get_data_path("pooled-contigs/semicolon-separator/pooled_contigs.fa"),
            fasta,
        )
        maps = BAMDirFmt(
            self.get_data_path("pooled-maps/semicolon-separator"), mode="r"
        )

        with tempfile.TemporaryDirectory() as output:
            bins_path = Path(output) / "bin" / "bins"
            bins_path.mkdir(parents=True)
            records = fasta.read_text().split(">")[1:]
            for sample, record in zip(("sample1", "sample2"), records):
                (bins_path / f"{sample};1.fna").write_text(f">{record}")
            p1.return_value = output

            obs_bins, obs_map = _bin_contigs_vamb(contigs, maps, "multi-sample")

        p1.assert_called_once_with(
            "default",
            "pooled",
            {
                "contigs": str(fasta),
                "map": [str(maps.path / f"sample{i}.bam") for i in (1, 2)],
            },
            ANY,
            ["-m", "2000", "--minfasta", "100000", "-p", "8"],
            ";",
            None,
        )
        fasta_files = list(obs_bins.path.glob("*/*.fa"))
        self.assertCountEqual(
            [fp.parent.name for fp in fasta_files], ["sample1", "sample2"]
        )
        self.assertDictEqual(
            obs_map, {fp.stem: [f"{fp.parent.name};contig1"] for fp in fasta_files}
        )

    @patch("q2_mag.vamb.vamb._convert_taxonomy")
    @patch("q2_mag.vamb.vamb._assert_contigs")
    @patch("q2_mag.vamb.vamb.MultiFASTADirectoryFormat")
    @patch("q2_mag.vamb.vamb._process_sample")
    def test_bin_contigs_vamb_with_taxonomy(self, p1, p2, p3, p4):
        input_contigs = self.get_data_path("contigs")
        input_maps = self.get_data_path("maps")
        contigs = ContigSequencesDirFmt(input_contigs, mode="r")
        maps = BAMDirFmt(input_maps, mode="r")

        taxonomy_fp = self.get_data_path("/taxonomy/taxonomy.tsv")
        taxonomy_df = pd.read_csv(taxonomy_fp, sep="\t")
        args = ["-m", "2000", "--minfasta", "1000", "--no_predictor", "-p", "8"]

        mock_bins = MultiFASTADirectoryFormat(self.get_data_path("bins"), "r")
        p2.return_value = mock_bins

        p4.return_value = taxonomy_df
        obs_bins, obs_map = _bin_contigs_vamb(
            contigs,
            maps,
            "single-sample",
            taxid_map=sentinel.taxid_map,
            taxonomy=sentinel.taxonomy,
            minfasta=1000,
            no_predictor=True,
        )

        self.assertIsInstance(obs_bins, MultiFASTADirectoryFormat)
        sample_set = {
            "samp1": {
                "contigs": self.get_data_path("/contigs/samp1_contigs.fa"),
                "map": [self.get_data_path("/maps/samp1_alignment.bam")],
            },
            "samp2": {
                "contigs": self.get_data_path("/contigs/samp2_contigs.fa"),
                "map": [self.get_data_path("/maps/samp2_alignment.bam")],
            },
        }
        p4.assert_called_once_with(
            taxid_map=sentinel.taxid_map, taxonomy=sentinel.taxonomy
        )
        p3.assert_called_once_with(taxonomy_df, sample_set, "contigs")
        p1.assert_has_calls(
            [
                call(
                    "samp1",
                    sample_set["samp1"],
                    "taxvamb",
                    "",
                    args,
                    str(mock_bins),
                    taxonomy_df,
                ),
                call(
                    "samp2",
                    sample_set["samp2"],
                    "taxvamb",
                    "",
                    args,
                    str(mock_bins),
                    taxonomy_df,
                ),
            ]
        )

    @patch("q2_mag.vamb.vamb.MultiFASTADirectoryFormat")
    @patch("q2_mag.vamb.vamb._process_sample")
    def test_bin_contigs_vamb_no_mags(self, p1, p2):
        input_contigs = self.get_data_path("contigs")
        input_maps = self.get_data_path("maps")
        contigs = ContigSequencesDirFmt(input_contigs, mode="r")
        maps = BAMDirFmt(input_maps, mode="r")

        mock_bins = MultiFASTADirectoryFormat()
        p2.return_value = mock_bins

        with self.assertRaisesRegex(ValueError, "No MAGs were formed"):
            _bin_contigs_vamb(contigs, maps, "single-sample")

    @patch("q2_mag.vamb.vamb._bin_contigs_vamb")
    @patch("rachis.sdk.Context.get_action")
    def test_bin_contigs_vamb_pipeline(self, p1, p2):
        input_contigs = ContigSequencesDirFmt()
        shutil.copy(self.get_data_path("contigs/samp1_contigs.fa"), input_contigs.path)
        contigs = Artifact.import_data("SampleData[Contigs]", input_contigs)
        maps = Artifact.import_data(
            "SampleData[AlignmentMap % Properties('sorted')]",
            self.get_data_path("maps"),
        )
        taxid_map = Artifact.import_data(
            "FeatureMap[TaxonomyToContigs]",
            self.get_data_path("taxid-to-contigids-maps/feature_map.json"),
        )
        taxonomy = Artifact.import_data(
            "FeatureData[Taxonomy]",
            self.get_data_path("taxid-to-full-string-maps/taxonomy.tsv"),
        )

        contig_map = MagicMock()
        contig_map.view.return_value = {
            "mag1": ["contigB", "contigA"],
            "mag2": ["contigC"],
        }
        p3 = MagicMock(return_value=("unbinned_contigs",))
        p1.side_effect = [p2, p3]
        p2.return_value = ("bins", contig_map)

        obs_bins = bin_contigs_vamb(
            ctx=Context(),
            contigs=contigs,
            alignment_maps=maps,
            taxid_map=taxid_map,
            taxonomy=taxonomy,
            min_contig_len=1000,
            minfasta=2000,
            threads=2,
            seed=12345,
        )

        p1.assert_has_calls(
            [call("mag", "_bin_contigs_vamb"), call("assembly", "filter_contigs")]
        )
        p2.assert_called_once_with(
            contigs=contigs,
            alignment_maps=maps,
            taxid_map=taxid_map,
            taxonomy=taxonomy,
            binning_workflow="single-sample",
            min_contig_len=1000,
            minfasta=2000,
            no_predictor=False,
            threads=2,
            seed=12345,
        )
        p3.assert_called_once_with(
            contigs,
            on="contig",
            ids=["contigA", "contigB", "contigC"],
            exclude_ids=True,
        )
        self.assertTupleEqual(("bins", contig_map, "unbinned_contigs"), obs_bins)

    def test_bin_contigs_vamb_taxid_map_without_taxonomy(self):
        contigs = ContigSequencesDirFmt(self.get_data_path("contigs"), mode="r")
        maps = BAMDirFmt(self.get_data_path("maps"), mode="r")
        taxid_to_contigs_fp = self.get_data_path(
            "/taxid-to-contigids-maps/feature_map.json"
        )
        taxid_to_contigs_df = pd.read_json(
            taxid_to_contigs_fp, lines=True, dtype={"name": str}
        )
        taxid_to_contigs_dict = taxid_to_contigs_df.set_index("name")[
            "members"
        ].to_dict()

        with self.assertRaisesRegex(
            ValueError, "Received `taxid_map`, but no `taxonomy` input"
        ):
            _bin_contigs_vamb(
                contigs,
                maps,
                "single-sample",
                taxid_map=taxid_to_contigs_dict,
            )

    def test_bin_contigs_vamb_taxonomy_without_taxid_map(self):
        contigs = ContigSequencesDirFmt(self.get_data_path("contigs"), mode="r")
        maps = BAMDirFmt(self.get_data_path("maps"), mode="r")
        taxid_to_full_string_fp = self.get_data_path(
            "/taxid-to-full-string-maps/taxonomy.tsv"
        )
        taxid_to_full_string_df = pd.read_csv(
            taxid_to_full_string_fp, sep="\t", index_col="Feature ID"
        )
        taxid_to_full_string_df.index = taxid_to_full_string_df.index.astype(str)

        with self.assertRaisesRegex(
            ValueError, "Received `taxonomy`, but no `taxid_map` input"
        ):
            _bin_contigs_vamb(
                contigs,
                maps,
                "single-sample",
                taxonomy=taxid_to_full_string_df,
            )

    def test_bin_contigs_vamb_no_predictor_without_taxonomic_info(self):
        contigs = ContigSequencesDirFmt(self.get_data_path("contigs"), mode="r")
        maps = BAMDirFmt(self.get_data_path("maps"), mode="r")
        with self.assertRaisesRegex(
            ValueError, "`--p-no-predictor` flag is set, but no taxonomic information"
        ):
            _bin_contigs_vamb(contigs, maps, "single-sample", no_predictor=True)

    def test_assert_taxids_ok(self):
        taxid_to_contigs_fp = self.get_data_path(
            "/taxid-to-contigids-maps/feature_map.json"
        )
        taxid_to_full_string_fp = self.get_data_path(
            "/taxid-to-full-string-maps/taxonomy.tsv"
        )
        taxid_to_contigs_df = pd.read_json(
            taxid_to_contigs_fp, lines=True, dtype={"name": str}
        )
        taxid_to_contigs_dict = taxid_to_contigs_df.set_index("name")[
            "members"
        ].to_dict()
        taxid_to_full_string_df = pd.read_csv(
            taxid_to_full_string_fp, sep="\t", index_col="Feature ID"
        )
        taxid_to_full_string_df.index = taxid_to_full_string_df.index.astype(str)

        _assert_taxids(
            taxid_map=taxid_to_contigs_dict, taxonomy=taxid_to_full_string_df
        )

    def test_assert_taxids_missing_taxid(self):
        taxid_to_contigs_fp = self.get_data_path(
            "/taxid-to-contigids-maps/feature_map.json"
        )
        taxid_to_full_string_fp = self.get_data_path(
            "/taxid-to-full-string-maps/taxonomy.tsv"
        )
        taxid_to_contigs_df = pd.read_json(
            taxid_to_contigs_fp, lines=True, dtype={"name": str}
        )
        taxid_to_contigs_dict = taxid_to_contigs_df.set_index("name")[
            "members"
        ].to_dict()
        taxid_to_full_string_df = pd.read_csv(
            taxid_to_full_string_fp, sep="\t", index_col="Feature ID"
        )
        taxid_to_full_string_df.index = taxid_to_full_string_df.index.astype(str)

        taxid_to_full_string_df = taxid_to_full_string_df.drop(index="1485")

        with self.assertRaisesRegex(
            AssertionError,
            "The following taxonomy IDs are missing: 1485",
        ):
            _assert_taxids(
                taxid_map=taxid_to_contigs_dict, taxonomy=taxid_to_full_string_df
            )

    def test_convert_taxonomy(self):
        taxid_to_contigs_fp = self.get_data_path(
            "/taxid-to-contigids-maps/feature_map.json"
        )
        taxid_to_full_string_fp = self.get_data_path(
            "/taxid-to-full-string-maps/taxonomy.tsv"
        )
        taxid_to_contigs_df = pd.read_json(
            taxid_to_contigs_fp, lines=True, dtype={"name": str}
        )
        taxid_to_contigs_dict = taxid_to_contigs_df.set_index("name")[
            "members"
        ].to_dict()
        taxid_to_full_string_df = pd.read_csv(
            taxid_to_full_string_fp, sep="\t", index_col="Feature ID"
        )
        taxid_to_full_string_df.index = taxid_to_full_string_df.index.astype(str)

        obs = (
            _convert_taxonomy(
                taxid_map=taxid_to_contigs_dict,
                taxonomy=taxid_to_full_string_df,
            )
            .sort_values("contigs")
            .reset_index(drop=True)
        )

        exp_taxonomy_fp = self.get_data_path("/taxonomy/taxonomy.tsv")
        exp = (
            pd.read_csv(exp_taxonomy_fp, sep="\t")
            .sort_values("contigs")
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(obs, exp, check_dtype=False)


if __name__ == "__main__":
    unittest.main()
