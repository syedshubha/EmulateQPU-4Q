"""Bind mounted XY sweeps and independently normalized native voltage data."""

import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from emulateqpu.fullwave import drive_transfer as drive, reduction
from emulateqpu.fullwave.assembly import prepare_assembly
from emulateqpu.fullwave.assembly_mesh import MATERIAL_IDS
from emulateqpu.fullwave.design import PALACE_TAG
from emulateqpu.io import atomic_json, file_hash, read_json


def _native_voltage(path, frequencies, source_ids, branches, transfers, incident):
    header = ["f (GHz)"]
    data = [frequencies]
    for position, source in enumerate(source_ids):
        header.append(f"V_inc[{source}][{source}] (V)")
        data.append(incident[:, position])
        for index, branch in enumerate(branches):
            voltage = transfers[:, index, position]*incident[:, position]
            header.extend((f"Re{{V[{branch}][{source}]}} (V)", f"Im{{V[{branch}][{source}]}} (V)"))
            data.extend((voltage.real, voltage.imag))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(zip(*data, strict=True))


class NativeDriveTransfer(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_native_columns_use_actual_incident_peak_voltage(self):
        sources = [8, 3]
        junctions = [101, 103]
        frequencies = [4.9, 5.1]
        incident = np.array([[3., 7.], [14., 4.]])
        expected = np.array([
            [[.2+.1j, .07-.02j], [-.1-.01j, -.2+.03j]],
            [[.3+.1j, .01-.03j], [-.02-.01j, -.4+.01j]],
        ])
        path = self.root / "port-V.csv"
        _native_voltage(path, frequencies, sources, junctions, expected, incident)
        actual, observed = drive._voltage_matrix(self.root, frequencies, sources, junctions)
        np.testing.assert_allclose(actual, expected, rtol=1e-13)
        np.testing.assert_array_equal(observed, incident)

        with self.assertRaisesRegex(ValueError, "frozen point sweep"):
            drive._voltage_matrix(self.root, [4.9, 5.2], sources, junctions)
        with self.assertRaisesRegex(ValueError, "incident voltage inventory"):
            drive._voltage_matrix(self.root, frequencies, [8], junctions)
        incident[1, 1] = 0.
        _native_voltage(path, frequencies, sources, junctions, expected, incident)
        with self.assertRaisesRegex(ValueError, "positive real peak"):
            drive._voltage_matrix(self.root, frequencies, sources, junctions)

    def _base_case(self, revision):
        def mesh(path, *, planar, nonplanar, refinement, **_):
            path.write_text(f"Synthetic {refinement} mesh\n", encoding="utf-8")
            groups = {name: i for i, name in enumerate(("enclosure", *planar, *nonplanar), 1)}
            return groups, MATERIAL_IDS, {"coarse": 1000, "fine": 2000}[refinement]

        source = self.root / f"mount-{revision}"
        with patch("emulateqpu.fullwave.assembly_mesh.mesh_assembly", side_effect=mesh):
            prepare_assembly(source, refinement=revision, readout_topology="shared")
        return source

    def _mock_bound_solve(self, case, factor=1., *, release=None, incident_scale=1., source_bound=True):
        manifest = read_json(case / "field-inputs.json")
        design = read_json(case / "design.json")
        frequencies = manifest["drive_transfer"]["frequencies_GHz"]
        records = design["junctions"]
        junctions = [record["port"] for record in records]
        sources = [record["port"] for record in design["ports"] if record["kind"] == "drive"]
        native = case / f"{drive.STAGE}-output"
        native.mkdir()
        atomic_json(native / "palace.json", {
            "GitTag": release[0] if release else PALACE_TAG,
            "Problem": {"MPISize": 2, "MeshElements": manifest["tetrahedra"]},
            "ElapsedTime": {"Counts": {"Adaptation": 0}},
        })
        (native / "stdout.log").write_text("Synthetic successful Palace solve\n", encoding="utf-8")
        (native / "stderr.log").write_text("", encoding="utf-8")
        transfer = np.full((len(frequencies), len(junctions), len(sources)), .007-.002j)
        for i, q in enumerate(("q0", "q1", "q2", "q3")):
            q_index = next(j for j, record in enumerate(records) if record["mode"] == q)
            transfer[:, q_index, i] = .3 + .2j
        transfer[:, 0, 1] *= factor
        incident = incident_scale*np.arange(3., 7.)[None, :]*np.ones((len(frequencies), 1))
        _native_voltage(native / "port-V.csv", frequencies, sources, junctions, transfer, incident)
        config_sha = manifest["files_sha256"][f"{drive.STAGE}.json"]
        plan = {"mpi_ranks": 2, "config_sha256": config_sha}
        if release and source_bound:
            plan.update(supplied_build_manifest={"source_commit": release[1], "executable_sha256": "a"*64},
                        executable_identity={"executable_sha256": "a"*64})
        atomic_json(native / "execution.json", {"status": "COMPLETE", "plan": plan})
        version = {"palace_release": release} if release else {}
        atomic_json(native / "fullwave-execution.json", {
            "schema": reduction.LOCAL_RUN_SCHEMA, "stage": drive.STAGE, "status": "COMPLETE",
            "config_sha256": config_sha, "mesh_sha256": manifest["files_sha256"]["mesh.msh"],
            "execution_sha256": file_hash(native / "execution.json"),
            "field_sha256": reduction._field_provenance(native, drive.TABLES, solved_mesh=False, synthetic=False, **version),
            "mesh_preprocessing": reduction._mesh_preprocessing(native, manifest["tetrahedra"]),
        })
        return transfer

    @unittest.skipUnless(importlib.util.find_spec("shapely"), "Physical profile required")
    def test_frozen_prepare_reduce_and_compare_with_one_sample(self):
        coarse, fine = [self.root / f"xy-{level}" for level in ("coarse", "fine")]
        for level, output in (("coarse", coarse), ("fine", fine)):
            base = self._base_case(level)
            raw_manifest = read_json(base / "field-inputs.json")
            manifest = drive.prepare_drive_case(base, output, [5.1])
            self.assertEqual(raw_manifest, read_json(base / "field-inputs.json"))
            self.assertEqual(manifest["files_sha256"]["mesh.msh"], raw_manifest["files_sha256"]["mesh.msh"])
            config = read_json(output / "driven-xy.json")
            template = read_json(base / "driven-train.json")
            actual = config["Boundaries"]["LumpedPort"]
            self.assertEqual([row["Excitation"] for row in actual if "Excitation" in row], [1, 2, 3, 4])
            for row, original in zip(actual, template["Boundaries"]["LumpedPort"], strict=True):
                self.assertEqual({key: value for key, value in row.items() if key != "Excitation"},
                                 {key: value for key, value in original.items() if key != "Excitation"})
        tx = self._mock_bound_solve(coarse, factor=1.0)
        self._mock_bound_solve(fine, factor=-1.0)
        reduced = drive.reduce_drive_case(coarse, self.root / "coarse-report")
        self.assertEqual(reduced["frequencies_GHz"], [5.1])
        self.assertEqual(reduced["incident_peak_voltage_V"], [[3., 4., 5., 6.]])
        relative = tx[0, 0, 1]/tx[0, 0, 0]
        observed = reduced["victim_relative_to_own_xy_line"]
        self.assertAlmostEqual(observed["real"][0][0][1], relative.real)
        self.assertAlmostEqual(observed["imag"][0][0][1], relative.imag)
        self.assertAlmostEqual(observed["magnitude_dB"][0][0][1], 20*np.log10(abs(relative)))
        screen = drive.compare_drive_cases(coarse, fine, self.root / "comparison")
        self.assertFalse(screen["passed"])
        self.assertFalse(screen["junction_transfer_mesh_agreement"]["entry_passed"][0][0][1])
        self.assertFalse(screen["victim_relative_mesh_agreement"]["entry_passed"][0][0][1])
        self.assertTrue(screen["victim_relative_mesh_agreement"]["entry_passed"][0][1][1])
        with self.assertRaisesRegex(ValueError, "distinct ascending"):
            drive.compare_drive_cases(coarse, coarse, self.root / "same")

        native = fine / "driven-xy-output"
        voltage = native / "port-V.csv"
        with voltage.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "stale, incomplete or lacks a bound launch"):
            drive.reduce_drive_case(fine, self.root / "stale")

    @unittest.skipUnless(importlib.util.find_spec("shapely"), "Physical profile required")
    def test_frozen_stage_rejects_changed_drive_source_even_with_rehashed_config(self):
        case = self.root / "xy"
        drive.prepare_drive_case(self._base_case("coarse"), case, [5.1])
        stage = case / "driven-xy.json"
        config = read_json(stage)
        config["Boundaries"]["LumpedPort"][7]["Excitation"] = 8
        atomic_json(stage, config)
        manifest = read_json(case / "field-inputs.json")
        manifest["files_sha256"][stage.name] = file_hash(stage)
        atomic_json(case / "field-inputs.json", manifest)
        with self.assertRaisesRegex(ValueError, "frozen port and frequency"):
            reduction.solve_local(case, drive.STAGE, executable="unused")

    @unittest.skipUnless(importlib.util.find_spec("shapely"), "Physical profile required")
    def test_palace_020_normalization_and_source_binding(self):
        coarse, fine, unbound = [self.root / name for name in ("coarse", "fine", "unbound")]
        for name, output in (("coarse", coarse), ("fine", fine), ("fine", unbound)):
            base = self.root / f"mount-{name}"
            drive.prepare_drive_case(base if base.exists() else self._base_case(name), output, [5.1])
        expected = self._mock_bound_solve(coarse)
        newest = reduction.MOUNTED_XY_PALACE_020
        self._mock_bound_solve(fine, release=newest, incident_scale=np.sqrt(2.))
        report = drive.reduce_drive_case(fine, self.root / "new")
        self.assertEqual(report["provenance"]["palace_release"], "v0.20.0")
        transfer = report["junction_voltage_per_incident_xy_voltage"]
        np.testing.assert_allclose(transfer["real"], expected.real)
        np.testing.assert_allclose(transfer["imag"], expected.imag)
        with self.assertRaisesRegex(ValueError, "same Palace release"):
            drive.compare_drive_cases(coarse, fine, self.root / "compare")
        self._mock_bound_solve(unbound, release=newest, source_bound=False)
        with self.assertRaisesRegex(ValueError, "pinned Palace build"):
            drive.reduce_drive_case(unbound, self.root / "unverified")


if __name__ == "__main__":
    unittest.main()
