"""Regression coverage for CARMA superposition input selection."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from clustermd.structural.carma import _process_single_cluster


class CarmaSuperpositionTest(unittest.TestCase):
    def test_exports_full_and_optional_core_with_matching_topology(self):
        full_frames = "10 20 30 40"
        for threshold, fit_rms, sort_fails, writes_fit, expected_core in [
            (2.0, "0 2 2.5 1", False, True, "10 20 40"),
            (0.5, "0 2 2.5 1", False, True, "10"),
            (3.0, "0 2 2.5 1", False, True, full_frames),
            (0.0, "0 2 2.5 1", False, True, None),
            (2.0, None, False, True, None),
            (2.0, "0 1", False, True, None),
            (2.0, "2.5 3 4 5", False, True, None),
            (2.0, "0 2 2.5 1", True, True, None),
            (2.0, "0 2 2.5 1", False, False, "10 20 40"),
            (2.0, "0 2 2.5 1", True, False, None),
        ]:
            with self.subTest(threshold=threshold, fit_rms=fit_rms,
                              sort_fails=sort_fails, writes_fit=writes_fit):
                with TemporaryDirectory() as output_dir:
                    output = Path(output_dir)
                    original_dcd = output / "input.dcd"
                    original_psf = output / "input.psf"
                    original_dcd.write_text(full_frames)
                    original_psf.write_text("original atoms")

                    def run_carma(args, run_dir):
                        work = Path(run_dir)
                        if "-sort" in args:
                            source = Path(args[-1])
                            if sort_fails and source != original_dcd:
                                return "", "", 1
                            reordered = work / "carma.reordered.dcd"
                            self.assertNotEqual(source, reordered)
                            frames = source.read_text().split()
                            if source != original_dcd:
                                ordinals = (work / "temp_frames.dat").read_text().split()
                                frames = [frames[int(ordinal) - 1] for ordinal in ordinals]
                            reordered.write_text(" ".join(frames))
                        elif "-cov" in args and "-w" in args:
                            (work / "carma.selected_atoms.psf").write_text("selected atoms")
                        elif "-fit" in args:
                            if writes_fit:
                                (work / "carma.fitted.dcd").write_text(Path(args[-2]).read_text())
                            if fit_rms is not None:
                                values = enumerate(fit_rms.split(), start=1)
                                (work / "carma.fit-rms.dat").write_text(
                                    "".join(f"{ordinal} {value}\n" for ordinal, value in values)
                                )
                        elif "-super" in args:
                            expected_atoms = "selected atoms" if writes_fit else "original atoms"
                            self.assertEqual(expected_atoms, Path(args[-1]).read_text())
                            (work / "carma.superposition.pdb").write_text(Path(args[-2]).read_text())
                        elif "-pdb" in args:
                            source = Path(args[-2])
                            if source == original_dcd:
                                (work / "representative.pdb").write_text("frame 10")
                            else:
                                self.assertEqual(source.name, "cluster_0000_core.dcd")
                                (work / f"{source.name}.0000001.pdb").write_text(source.read_text())
                        return "", "", 0

                    retained_counts = {}
                    with patch("clustermd.structural.carma.execute_carma_sandbox", run_carma):
                        success = _process_single_cluster(
                            0, 0, 1, np.zeros(4, dtype=int), np.array([10, 20, 30, 40]),
                            None, str(original_dcd), str(original_psf), output_dir, [],
                            SimpleNamespace(rmsd_threshold=threshold),
                            dict(sort=0.0, rmsd=0.0, super=0.0),
                            {}, {}, retained_counts, None,
                            representative=SimpleNamespace(frame_index=10, cluster_local_index=0),
                        )

                    self.assertTrue(success)
                    self.assertEqual(full_frames, (output / "cluster_0000.dcd").read_text())
                    self.assertEqual("frame 10", (output / "cluster_0000_representative.pdb").read_text())
                    core = output / "cluster_0000_core.dcd"
                    if expected_core is None:
                        self.assertFalse(core.exists())
                    else:
                        self.assertEqual(expected_core, core.read_text())
                    full_pdb = output / "cluster_0000_superposition.pdb"
                    self.assertEqual(full_frames, full_pdb.read_text())
                    topology = output / "cluster_0000.psf"
                    self.assertEqual("selected atoms" if writes_fit else "original atoms",
                                     topology.read_text())
                    core_pdb = output / "cluster_0000_core_superposition.pdb"
                    if expected_core is None:
                        self.assertFalse(core_pdb.exists())
                    else:
                        self.assertEqual(expected_core, core_pdb.read_text())
                    self.assertEqual(len((expected_core or full_frames).split()), retained_counts[0])
