# ----------------------------------------------------------------------------
# Copyright (c) 2026, QIIME 2 development team.
#
# Distributed under the terms of the Modified BSD License.
#
# The full license is in the file LICENSE, distributed with this software.
# ----------------------------------------------------------------------------
import glob

import shutil

import os
import tempfile
import unittest
from pathlib import Path
from q2_types.per_sample_sequences import ContigSequencesDirFmt, BAMDirFmt
from q2_types.per_sample_sequences import MultiFASTADirectoryFormat
from unittest.mock import patch, ANY, call

from qiime2 import Artifact
from qiime2.plugin.testing import TestPluginBase
from q2_types.feature_data_mag import MAGSequencesDirFmt

from q2_mag.metabat2.metabat2 import (
    _estimate_depth,
    _run_metabat2,
    _process_sample,
    _bin_contigs_metabat,
    _generate_contig_map,
)


class TestMetabat2(TestPluginBase):
    package = "q2_mag.metabat2.tests"

    @patch("subprocess.run")
    def test_estimate_depth_ok(self, p1):
        fake_props = {"map": ["/some/where/map.bam"], "fake_key": "abc"}

        obs_fp = _estimate_depth("samp1", fake_props, "/new/location")
        exp_fp = "/new/location/samp1_depth.txt"

        self.assertEqual(exp_fp, obs_fp)
        p1.assert_called_once_with(
            [
                "jgi_summarize_bam_contig_depths",
                "--outputDepth",
                exp_fp,
                *fake_props["map"],
            ],
            check=True,
        )

    @patch("subprocess.run")
    def test_estimate_depth_multiple_maps(self, p1):
        fake_props = {
            "map": [
                self.get_data_path("maps/samp1_alignment.bam"),
                self.get_data_path("maps/samp2_alignment.bam"),
            ]
        }

        obs_fp = _estimate_depth("samp1", fake_props, "/new/location")

        p1.assert_called_once_with(
            [
                "jgi_summarize_bam_contig_depths",
                "--outputDepth",
                obs_fp,
                *fake_props["map"],
            ],
            check=True,
        )

    @patch("subprocess.run")
    def test_run_metabat2_ok(self, p1):
        fake_props = {"map": ["/some/where/map.bam"], "contigs": "/a/b/co.fa"}
        fake_args = ["--verbose", "--pTNF", "85", "--minContig", "2500"]

        with tempfile.TemporaryDirectory() as fake_loc:
            obs_fp = _run_metabat2(
                "samp1", fake_props, fake_loc, "/some/depth/file.txt", fake_args
            )
            exp_fp = os.path.join(fake_loc, "samp1")

            self.assertEqual(exp_fp, obs_fp)

            exp_cmd = [
                "metabat2",
                "-i",
                fake_props["contigs"],
                "-a",
                "/some/depth/file.txt",
                "-o",
                os.path.join(fake_loc, "samp1", "bin"),
                "--unbinned",
            ]
            exp_cmd.extend(fake_args)
            p1.assert_called_once_with(exp_cmd, check=True)

    @patch("tempfile.TemporaryDirectory")
    @patch("q2_mag.metabat2.metabat2.uuid4")
    @patch("q2_mag.metabat2.metabat2._estimate_depth")
    @patch("q2_mag.metabat2.metabat2._run_metabat2")
    def test_process_sample(self, p1, p2, p3, p4):
        fake_props = {
            "map": ["some/where/samp1_alignment.bam"],
            "contigs": "some/where/samp1_contigs.fasta",
        }
        fake_args = ["--verbose", "--minContig", "1500", "--minClsSize", "10000"]
        fake_unbinned = ContigSequencesDirFmt()

        p2.return_value = "some/where/samp1_depth.txt"
        p3.side_effect = [
            "522775d4-b1c6-4ee3-8b47-cd990f17eb8b",
            "684db670-6304-4f33-a0ea-7f570532e178",
            "37356c23-b8db-4bbe-b4c9-d35e1cef615b",
            "51c19113-31f0-4e4c-bbb3-b9df26b949f3",
        ]
        fake_temp_dir = tempfile.mkdtemp()
        p4.return_value.__enter__.return_value = fake_temp_dir

        with tempfile.TemporaryDirectory() as fake_loc:
            p1.return_value = os.path.join(fake_loc, "bins", "samp1")

            # copy two expected bins to the new location
            samp1_bins_fp = self.get_data_path("bins-no-uuid/samp1")
            shutil.copytree(
                samp1_bins_fp,
                os.path.join(fake_loc, "bins", "samp1"),
                dirs_exist_ok=True,
            )

            # copy expected unbinned contigs to the new location
            samp1_unbinned_fp = self.get_data_path("contigs/samp1_contigs.fa")
            os.makedirs(os.path.join(fake_loc, "samp1"))
            shutil.copy(
                samp1_unbinned_fp,
                os.path.join(fake_temp_dir, "bins", "samp1", "bin.unbinned.fa"),
            )

            _process_sample(
                "samp1",
                fake_props,
                "single-sample",
                "",
                fake_args,
                fake_loc,
                fake_unbinned,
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

            # find the unbinned contigs
            obs_unbinned = set(
                [
                    x.split("/")[-1]
                    for x in glob.glob(os.path.join(fake_unbinned.path, "*.fa"))
                ]
            )
            exp_unbinned = {
                "samp1_contigs.fa",
            }
            self.assertSetEqual(exp_unbinned, obs_unbinned)

            p2.assert_called_once_with("samp1", fake_props, ANY)
            p1.assert_called_once_with(
                "samp1", fake_props, ANY, "some/where/samp1_depth.txt", fake_args
            )

    @patch("q2_mag.metabat2.metabat2.ContigSequencesDirFmt")
    @patch("q2_mag.metabat2.metabat2.MultiFASTADirectoryFormat")
    @patch("q2_mag.metabat2.metabat2._process_sample")
    def test_bin_contigs_metabat(self, p1, p2, p3):
        input_contigs = self.get_data_path("contigs")
        input_maps = self.get_data_path("maps")
        contigs = ContigSequencesDirFmt(input_contigs, mode="r")
        maps = BAMDirFmt(input_maps, mode="r")

        exp_args = ["--minContig", "1500", "--minClsSize", "10000", "--verbose"]

        mock_bins = MultiFASTADirectoryFormat(self.get_data_path("bins"), "r")
        p2.return_value = mock_bins

        mock_unbinned = ContigSequencesDirFmt(
            self.get_data_path("contigs/samp1_contigs.fa"), "r"
        )
        p3.return_value = mock_unbinned

        obs_bins, obs_map, obs_unbinned = _bin_contigs_metabat(
            contigs,
            maps,
            "single-sample",
            min_contig=1500,
            min_cls_size=10000,
            verbose=True,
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
                    "single-sample",
                    "",
                    exp_args,
                    str(mock_bins),
                    str(mock_unbinned),
                ),
                call(
                    "samp2",
                    {
                        "contigs": self.get_data_path("/contigs/samp2_contigs.fa"),
                        "map": [self.get_data_path("/maps/samp2_alignment.bam")],
                    },
                    "single-sample",
                    "",
                    exp_args,
                    str(mock_bins),
                    str(mock_unbinned),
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

    @patch("q2_mag.metabat2.metabat2.MultiFASTADirectoryFormat")
    @patch("q2_mag.metabat2.metabat2._process_sample")
    def test_bin_contigs_metabat_no_mags(self, p1, p2):
        input_contigs = self.get_data_path("contigs")
        input_maps = self.get_data_path("maps")
        contigs = ContigSequencesDirFmt(input_contigs, mode="r")
        maps = BAMDirFmt(input_maps, mode="r")

        mock_bins = MultiFASTADirectoryFormat()
        p2.return_value = mock_bins

        with self.assertRaisesRegex(ValueError, "No MAGs were formed"):
            _bin_contigs_metabat(contigs, maps, "single-sample")

    @patch("q2_mag.metabat2.metabat2._run_metabat2")
    @patch("q2_mag.metabat2.metabat2._estimate_depth")
    def test_bin_contigs_metabat_multi_sample_output(self, p1, p2):
        self.package = "q2_mag.tests"
        contigs_dir = Path(self.get_data_path("pooled-contigs/semicolon-separator"))
        source = contigs_dir / "pooled_contigs.fa"
        contigs = Artifact.import_data(
            "FeatureData[Contig % Properties('pooled')]", contigs_dir
        )
        maps = Artifact.import_data(
            "SampleData[AlignmentMap % Properties('contigs', 'sorted', 'pooled')]",
            self.get_data_path("pooled-maps/semicolon-separator"),
        )
        p1.return_value = "depth.txt"

        with tempfile.TemporaryDirectory() as fake_loc:
            shutil.copy(source, Path(fake_loc) / "bin.1.fa")
            (Path(fake_loc) / "bin.unbinned.fa").touch()
            p2.return_value = fake_loc
            obs = self.plugin.pipelines["bin_contigs_metabat"](
                contigs=contigs, alignment_maps=maps, min_cls_size=10000
            )

        exp_props = {
            "contigs": contigs.view(ContigSequencesDirFmt).sample_dict()["pooled"],
            "map": list(maps.view(BAMDirFmt).file_dict().values()),
        }
        p1.assert_called_once_with("pooled", exp_props, ANY)
        p2.assert_called_once_with(
            "pooled", exp_props, ANY, "depth.txt", ["--minClsSize", "10000"]
        )
        self.assertEqual(str(obs.mags.type), "SampleData[MAGs % Properties('pooled')]")
        mags = obs.mags.view(MultiFASTADirectoryFormat)
        fasta_files = sorted(mags.path.glob("*/*.fa"))
        self.assertListEqual(
            [fp.parent.name for fp in fasta_files], ["sample1", "sample2"]
        )
        self.assertEqual(
            "".join(fp.read_text() for fp in fasta_files), source.read_text()
        )
        self.assertDictEqual(
            obs.contig_map.view(dict),
            {fp.stem: [f"{fp.parent.name};contig1"] for fp in fasta_files},
        )
        self.assertEqual(
            str(obs.unbinned_contigs.type),
            "FeatureData[Contig % Properties('pooled', 'unbinned')]",
        )
        obs_unbinned = obs.unbinned_contigs.view(ContigSequencesDirFmt)
        self.assertEqual((obs_unbinned.path / "pooled_contigs.fa").read_text(), "")

    @patch("q2_mag.metabat2.metabat2._run_metabat2")
    @patch("q2_mag.metabat2.metabat2._estimate_depth")
    def test_bin_contigs_metabat_coassembly_output(self, p1, p2):
        self.package = "q2_mag.tests"
        contigs_dir = Path(self.get_data_path("coassembled-contigs"))
        source = contigs_dir / "pooled.fasta"
        contigs = Artifact.import_data(
            "FeatureData[Contig % Properties('coassembled')]", contigs_dir
        )
        maps = Artifact.import_data(
            "SampleData[AlignmentMap % Properties('contigs', 'sorted', 'coassembled')]",
            self.get_data_path("coassembled-maps"),
        )
        p1.return_value = "depth.txt"

        binned, unbinned = source.read_text().split(">pooled:contig2")
        unbinned = f">pooled:contig2{unbinned}"
        with tempfile.TemporaryDirectory() as fake_loc:
            (Path(fake_loc) / "bin.1.fa").write_text(binned)
            (Path(fake_loc) / "bin.unbinned.fa").write_text(unbinned)
            p2.return_value = fake_loc
            obs = self.plugin.pipelines["bin_contigs_metabat"](
                contigs=contigs, alignment_maps=maps
            )

        exp_props = {
            "contigs": contigs.view(ContigSequencesDirFmt).sample_dict()["pooled"],
            "map": list(maps.view(BAMDirFmt).file_dict().values()),
        }
        p1.assert_called_once_with("pooled", exp_props, ANY)
        p2.assert_called_once_with(
            "pooled", exp_props, ANY, "depth.txt", ["--minClsSize", "100000"]
        )
        self.assertEqual(
            str(obs.mags.type), "FeatureData[MAG % Properties('coassembled')]"
        )
        mags = obs.mags.view(MAGSequencesDirFmt)
        fasta_files = list(mags.path.glob("*.fa"))
        self.assertEqual(len(fasta_files), 1)
        self.assertEqual(fasta_files[0].read_text(), binned)
        self.assertDictEqual(
            obs.contig_map.view(dict), {fasta_files[0].stem: ["pooled:contig1"]}
        )
        self.assertEqual(
            str(obs.unbinned_contigs.type),
            "FeatureData[Contig % Properties('coassembled', 'unbinned')]",
        )
        obs_unbinned = obs.unbinned_contigs.view(ContigSequencesDirFmt)
        self.assertEqual(
            (obs_unbinned.path / "pooled_contigs.fa").read_text(), unbinned
        )

    def test_generate_contig_map(self):
        contigs = MultiFASTADirectoryFormat(self.get_data_path("bins-small"), "r")
        obs = _generate_contig_map(contigs)
        exp = {
            "684db670-6304-4f33-a0ea-7f570532e178": ["NODE_2", "NODE_6", "NODE_7"],
            "522775d4-b1c6-4ee3-8b47-cd990f17eb8b": ["NODE_8", "NODE_11"],
            "51c19113-31f0-4e4c-bbb3-b9df26b949f3": ["NODE_12", "NODE_13", "NODE_14"],
            "37356c23-b8db-4bbe-b4c9-d35e1cef615b": [
                "NODE_2",
                "NODE_6",
                "NODE_7",
                "NODE_15",
            ],
        }
        self.assertDictEqual(exp, obs)


if __name__ == "__main__":
    unittest.main()
