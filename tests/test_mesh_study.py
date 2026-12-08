"""Exercise mesh study contracts with synthetic matrices and launch receipts."""
import csv
import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from emulateqpu.fullwave import design, mesh_axes, mesh_order, mesh_study
from emulateqpu.io import atomic_json, file_hash, read_json


class ExtrapolationFitTests(unittest.TestCase):
    def test_recovers_order_and_signed_remaining_shift_with_unequal_ratios(self):
        targets = (.0058, .0042, .0038)
        samples = [4.8 - 250 * target ** 1.7 for target in targets]
        fit = mesh_axes._power_law_fit(targets, samples)
        self.assertEqual(fit["status"], "FIT")
        self.assertAlmostEqual(fit["order"], 1.7)
        self.assertAlmostEqual(fit["limit"], 4.8)
        self.assertAlmostEqual(fit["fine_to_limit"], 4.8 - samples[-1])
        self.assertAlmostEqual(fit["fine_to_limit_relative"], (4.8 - samples[-1]) / samples[-1])

    def test_distinguishes_unchanged_oscillatory_and_uncontracted_observations(self):
        targets = (.085, .060, .042)
        unchanged = mesh_axes._power_law_fit(targets, [4.0, 4.0, 4.0])
        self.assertEqual(unchanged["status"], "UNCHANGED")
        self.assertIsNone(unchanged["order"])
        self.assertEqual(unchanged["fine_to_limit"], 0.0)
        for samples, status in (([4.0, 4.1, 4.08], "NONMONOTONIC"),
                                ([4.0, 4.1, 4.3], "NO_POSITIVE_ORDER")):
            with self.subTest(samples=samples):
                fit = mesh_axes._power_law_fit(targets, samples)
                self.assertEqual(fit["status"], status)
                self.assertIsNone(fit["limit"])

    def test_fixed_mesh_order_fit_reports_signed_correction_and_alternative_model(self):
        geometric = mesh_order._fit_in_order([20., 16., 14.])
        self.assertEqual(geometric["status"], "FIT")
        self.assertEqual(geometric["increments_MHz"], [-4., -2.])
        self.assertEqual(geometric["ratio"], .5)
        self.assertEqual(geometric["geometric"], {"limit_MHz": 12., "P4_to_limit_MHz": -2.})

        samples = [4800. - 400. / order**2 for order in (2, 3, 4)]
        algebraic = mesh_order._fit_in_order(samples)["algebraic"]
        self.assertEqual(algebraic["status"], "FIT")
        self.assertAlmostEqual(algebraic["exponent"], 2.)
        self.assertAlmostEqual(algebraic["limit_MHz"], 4800.)
        self.assertAlmostEqual(algebraic["P4_to_limit_MHz"], 25.)

        slow = mesh_order._fit_in_order([100., 110., 118.])
        self.assertEqual(slow["status"], "FIT")
        self.assertEqual(slow["algebraic"]["status"], "NO_POSITIVE_ORDER")
        self.assertIsNone(slow["algebraic"]["limit_MHz"])

    def test_fixed_mesh_order_fit_rejects_unresolved_or_noncontracting_changes(self):
        resolution = mesh_order.P_FIT_RESOLUTION_MHZ
        for samples, status in (([1., 2., 2. + resolution / 2], "UNRESOLVED"),
                                ([1., 2., 1.5], "NONMONOTONIC"),
                                ([1., 2., 3. - resolution / 2], "UNRESOLVED_CONTRACTION"),
                                ([1., 2., 4.], "NONCONTRACTING")):
            with self.subTest(status=status):
                fit = mesh_order._fit_in_order(samples)
                self.assertEqual(fit["status"], status)
                self.assertIsNone(fit["geometric"])
                self.assertIsNone(fit["algebraic"])


@unittest.skipUnless(importlib.util.find_spec("shapely"), "Physical profile required")
class MeshStudyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.study = self.root / "study"
        self.binary = self.root / "palace"
        self.binary.write_text("Synthetic Palace executable identity", encoding="utf-8")

    @staticmethod
    def _mesh(record, sheets, path, level):
        path.write_text(level, encoding="utf-8")
        bridges = [bridge["label"] for bridge in record.get("ground_bridges", [])]
        groups = {name: number for number, name in enumerate(["enclosure", *sheets, *bridges], 1)}
        return groups, {"air": 501, "substrate": 514}, 1000 * (list(design.ALL_LADDER_MESHES).index(level) + 1)

    def _prepare(self, *, order=2, full_assembly=False, legacy=False):
        with patch.object(design, "_mesh_design", side_effect=self._mesh):
            return mesh_study.prepare_study(self.study, order=order, full_assembly=full_assembly, legacy=legacy)

    def _launch_plan(self, case, *, tag=design.PALACE_TAG, ranks=2):
        config = case / "electrostatic.json"
        executable_hash = file_hash(self.binary)
        return {"schema": "emulateqpu.palace_plan.v1", "config": str(config), "config_sha256": file_hash(config),
                "command": [str(self.binary), str(config)], "device": "CPU", "mpi_ranks": ranks, "threads_per_rank": 1,
                "executable_identity": {"kind": "direct_binary_or_unknown", "executable": str(self.binary),
                                        "executable_sha256": executable_hash, "sibling_binary_candidates": []},
                "supplied_build_manifest": {"executable_sha256": executable_hash, "source_commit": design.PALACE_COMMIT}
                if tag == design.PALACE_TAG else {}}

    def _write_launch(self, level, *, root=None, scale=1., tag=design.PALACE_TAG, ranks=2, log="", solved_delta=0,
                      adapt=0):
        case = (root or self.study) / level
        raw = case / design.LADDER_OUTPUT_DIRECTORY
        raw.mkdir()
        plan = self._launch_plan(case, tag=tag, ranks=ranks)
        count = read_json(case / "field-inputs.json")["tetrahedra"]
        terminal_count = len(design.electrostatic_terminals(read_json(case / "design.json")))
        atomic_json(raw / "palace.json", {"GitTag": tag, "Problem": {"MPISize": ranks, "MeshElements": count + solved_delta},
                                          "ElapsedTime": {"Counts": {"Adaptation": adapt}},
                                          "LinearSolver": {"TotalSolves": terminal_count}})
        atomic_json(raw / "launch_plan.json", plan)
        receipt = {"schema": "emulateqpu.palace_execution.v1", "returncode": 0, "status": "COMPLETE", "resource_stop": None,
                   "plan": plan, "command": plan["command"], "elapsed_s": 1., "observed_peak_rss_bytes": 1024}
        atomic_json(raw / "execution.json", receipt)
        (raw / "stdout.log").write_text(log, encoding="utf-8")
        (raw / "stderr.log").write_text("", encoding="utf-8")
        c = scale * (35e-15 * np.eye(terminal_count) - 5e-15 * np.eye(terminal_count, k=1)
                     - 5e-15 * np.eye(terminal_count, k=-1))
        with (raw / "terminal-C.csv").open("w", encoding="utf-8", newline="") as table:
            writer = csv.writer(table)
            writer.writerow(["i", *(f"C[i][{i}] (F)" for i in range(1, terminal_count + 1))])
            writer.writerows([[i, *values] for i, values in enumerate(c, 1)])
        return receipt

    def test_diagnostic_finds_unconverged_interval_and_checks_effective_mesh_count(self):
        self._prepare(order=1)
        first, second, third = design.LADDER_MESHES
        self._write_launch(first, tag="b676277", scale=1.2, solved_delta=30,
                           log="Added 30 elements in 1 iterations of local bisection for under-resolved interior boundaries\n")
        self._write_launch(second, tag="b676277", scale=1.01)
        self._write_launch(third, tag="b676277")
        report = mesh_study.analyze_study(self.study, self.root / "report", diagnostic_unbound=True)
        self.assertEqual(report["status"], "DIAGNOSTIC_NOT_CONVERGED")
        self.assertFalse(report["electrostatic_mesh_qualified"])
        self.assertEqual(report["levels"][0]["solved_tetrahedra"], 1030)
        self.assertFalse(report["intervals"][0]["passed"])
        self.assertTrue(report["intervals"][1]["passed"])
        self.assertEqual(len(report["intervals"][0]["differential_EC_nearest_neighbors"]), 6)
        self.assertAlmostEqual(report["intervals"][1]["metrics"]["terminal_C_relative_frobenius"], .01)
        mode = report["intervals"][0]["fixed_EJ_local_f01"]["q1"]
        self.assertAlmostEqual(mode["delta_MHz"], 1000 * (mode["fine_GHz"] - mode["coarse_GHz"]))
        self.assertGreater(mode["delta_MHz"], 0.0)

    def test_unverified_inconsistent_or_partial_records_cannot_pass(self):
        self._prepare()
        first, second, third = design.LADDER_MESHES
        self._write_launch(first)
        self._write_launch(second, ranks=1)
        self._write_launch(third, adapt=1)
        report = mesh_study.analyze_study(self.study, self.root / "unverified")
        self.assertEqual(report["status"], "INCOMPLETE")
        self.assertEqual([row["status"] for row in report["levels"]], ["UNVERIFIED"] * 3)
        report = mesh_study.analyze_study(self.study, self.root / "inconsistent", diagnostic_unbound=True)
        self.assertEqual(report["status"], "INCONSISTENT_EXECUTION")
        self.assertEqual(report["levels"][2]["status"], "INVALID")

    def test_resource_stopped_level_is_incomplete(self):
        self._prepare()
        first = next(iter(design.LADDER_MESHES))
        receipt = self._write_launch(first)
        receipt.update(status="FAILED", resource_stop="WALL_TIME_LIMIT", returncode=-15)
        atomic_json(self.study / first / design.LADDER_OUTPUT_DIRECTORY / "execution.json", receipt)
        report = mesh_study.analyze_study(self.study, self.root / "report")
        self.assertEqual(report["status"], "INCOMPLETE")
        self.assertEqual(report["levels"][0]["status"], "INCOMPLETE")
        self.assertEqual(report["levels"][0]["reason"], "WALL_TIME_LIMIT")

    def test_source_bound_p2_and_tampered_native_receipts(self):
        self._prepare(full_assembly=True)
        for level in design.LADDER_MESHES:
            case = self.study / level
            config = read_json(case / "electrostatic.json")
            self.assertEqual(config["Solver"]["PartialAssemblyOrder"], 3)
            with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(case)),
                  patch.object(mesh_study, "launch_palace", side_effect=lambda *_: self._write_launch(level))):
                mesh_study.run_level(self.study, level, executable=self.binary)
        report = mesh_study.analyze_study(self.study, self.root / "qualifies")
        self.assertEqual(report["status"], "CONVERGED")
        self.assertTrue(report["electrostatic_mesh_qualified"])
        output = self.study / level / design.LADDER_OUTPUT_DIRECTORY / "terminal-C.csv"
        output.write_text("Tampered", encoding="utf-8")
        report = mesh_study.analyze_study(self.study, self.root / "tampered", diagnostic_unbound=True)
        self.assertEqual(report["status"], "INCOMPLETE")
        self.assertEqual(report["levels"][-1]["status"], "INVALID")
        self.assertFalse(report["electrostatic_mesh_qualified"])

    def test_mesh_or_threshold_tampering_invalidates_study_before_analysis(self):
        self._prepare()
        case = self.study / next(iter(design.LADDER_MESHES))
        (case / "mesh.msh").write_text("Changed mesh", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Palace input integrity"):
            mesh_study.analyze_study(self.study, self.root / "report")

    def test_legacy_ladder_retains_its_original_mesh_cap(self):
        self._prepare(legacy=True)
        study, _ = mesh_study._study(self.study)
        self.assertEqual([level["mesh_settings"]["maximum_tetrahedra"] for level in study["levels"]],
                         [200_000] * len(design.LADDER_MESHES))

    def test_refined_ladder_keeps_thresholds_and_checks_both_intervals(self):
        with patch.object(design, "_mesh_design", side_effect=self._mesh):
            study = mesh_study.prepare_study(self.study, legacy=True, ladder="refined")
        names = list(design.REFINED_LADDER_MESHES)
        self.assertEqual([level["level"] for level in study["levels"]], names)
        self.assertEqual(study["thresholds"], mesh_study.THRESHOLDS)
        self.assertEqual([level["mesh_settings"]["conductor_edge_mm"] for level in study["levels"]],
                         [0.008, 0.0058, 0.0042])
        status = mesh_study.analyze_study(self.study, self.root / "pending")
        self.assertEqual(status["ladder"], "refined")
        self.assertEqual(status["status"], "INCOMPLETE")
        for name, scale in zip(names, (1.03, 1.02, 1.0)):
            self._write_launch(name, scale=scale, tag="b676277")
        report = mesh_study.analyze_study(self.study, self.root / "report", diagnostic_unbound=True)
        self.assertEqual(report["status"], "DIAGNOSTIC_CONVERGED")
        self.assertEqual([(interval["coarse"], interval["fine"]) for interval in report["intervals"]],
                         list(zip(names, names[1:])))
        self.assertFalse(report["electrostatic_mesh_qualified"])

    def test_axis_diagnostic_reuses_reference_runs_and_reports_interaction(self):
        axis_root = self.root / "axis"
        with patch.object(design, "_mesh_design", side_effect=self._mesh):
            mesh_study.prepare_study(self.study, legacy=True, ladder="refined", full_assembly=True)
            plan = mesh_axes.prepare_axes(self.study, axis_root)
        bulk, edge = (row["mesh_settings"] for row in plan["levels"])
        self.assertEqual((bulk["conductor_edge_mm"], bulk["bulk_mm"]), (.0058, .23))
        self.assertEqual((edge["conductor_edge_mm"], edge["bulk_mm"]), (.0042, .285))
        for level, scale in ((mesh_axes.MEDIUM, 1.), (mesh_axes.FINE, .85)):
            with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(self.study / level)),
                  patch.object(mesh_study, "launch_palace", side_effect=lambda *_: self._write_launch(level, scale=scale))):
                mesh_study.run_level(self.study, level, executable=self.binary)
        self.assertEqual(mesh_axes.analyze_axes(axis_root, self.root / "pending")["status"], "INCOMPLETE")
        for level, scale in ((mesh_axes.BULK, .91), (mesh_axes.EDGE, .96)):
            with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(axis_root / level)),
                  patch.object(mesh_study, "launch_palace",
                               side_effect=lambda *_: self._write_launch(level, root=axis_root, scale=scale))):
                mesh_axes.run_axis(axis_root, level, executable=self.binary)
        report = mesh_axes.analyze_axes(axis_root, self.root / "axis-report")
        self.assertEqual(report["status"], "COMPLETE")
        self.assertFalse(report["electrostatic_mesh_qualified"])
        comparisons = report["comparisons"]
        self.assertAlmostEqual(comparisons["bulk_at_medium_edge"]["metrics"]["terminal_C_relative_frobenius"], .09/.91)
        self.assertAlmostEqual(comparisons["edge_at_medium_bulk"]["metrics"]["terminal_C_relative_frobenius"], .04/.96)
        self.assertAlmostEqual(report["interaction_relative_frobenius"]["terminal_C"], .02/.85)

    def test_island_box_keeps_far_bulk_and_edge_targets_fixed(self):
        axis_root = self.root / "boxes"
        with patch.object(design, "_mesh_design", side_effect=self._mesh):
            source = mesh_study.prepare_study(self.study, legacy=True, ladder="refined", full_assembly=True)
            plan = mesh_axes.prepare_axes(self.study, axis_root, island_box=True)
        medium = next(row for row in source["levels"] if row["level"] == mesh_axes.MEDIUM)
        self.assertEqual(plan["diagnostic"], "island_box")
        for row, target in zip(plan["levels"], (.085, .060), strict=True):
            fixed = {key: value for key, value in row["mesh_settings"].items() if key != "island_box"}
            self.assertEqual(fixed, medium["mesh_settings"])
            self.assertEqual(row["mesh_settings"]["island_box"]["target_mm"], target)
            self.assertEqual(row["config_sha256"], medium["config_sha256"])

        for level, scale in ((mesh_axes.MEDIUM, 1.), (mesh_axes.FINE, .85),
                             (mesh_axes.BOX, .89), (mesh_axes.BOX_FINE, .88)):
            is_box = level in design.ISLAND_BOX_MESHES
            root = axis_root if is_box else self.study
            runner = mesh_axes.run_axis if is_box else mesh_study.run_level
            with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(root / level)),
                  patch.object(mesh_study, "launch_palace",
                               side_effect=lambda *_: self._write_launch(level, root=root, scale=scale))):
                runner(root, level, executable=self.binary)
        report = mesh_axes.analyze_axes(axis_root, self.root / "box-report")
        self.assertEqual(report["status"], "COMPLETE")
        self.assertFalse(report["electrostatic_mesh_qualified"])
        self.assertNotIn("interaction_relative_frobenius", report)
        local = report["comparisons"]["island_box_refinement"]
        self.assertTrue(local["passed"])
        self.assertAlmostEqual(local["metrics"]["terminal_C_relative_frobenius"], .01/.88)

    def test_extrapolation_reuses_source_bound_runs_and_holds_other_settings_fixed(self):
        def mesh(record, sheets, path, level):
            groups, materials, count = self._mesh(record, sheets, path, level)
            return groups, materials, 5500 if level == mesh_axes.BULK else count

        def run(root, level, runner, scale):
            with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(root / level)),
                  patch.object(mesh_study, "launch_palace",
                               side_effect=lambda *_: self._write_launch(level, root=root, scale=scale))):
                runner(root, level, executable=self.binary)

        with patch.object(design, "_mesh_design", side_effect=mesh):
            mesh_study.prepare_study(self.study, legacy=True, ladder="refined", full_assembly=True)
        run(self.study, mesh_axes.FINE, mesh_study.run_level, 1.006)

        configurations = (("axes", (5.8, 4.2, 3.8), (1.03, 1.006, 1.003)),
                          ("island_box", (85, 60, 42), (1.03, 1.013, 1.006)))
        for diagnostic, targets_um, scales in configurations:
            with self.subTest(diagnostic=diagnostic):
                axis_root, extension = self.root / diagnostic, self.root / f"{diagnostic}-extended"
                is_box = diagnostic == "island_box"
                first, second, third = mesh_axes.EXTRAPOLATION_LEVELS[diagnostic]
                with patch.object(design, "_mesh_design", side_effect=mesh):
                    mesh_axes.prepare_axes(self.study, axis_root, island_box=is_box)
                    plan = mesh_axes.extend_axes(axis_root, extension)
                axis_plan_path = axis_root / mesh_axes.PLAN_FILE
                self.assertEqual(plan["axis_study_sha256"], file_hash(axis_plan_path))
                first_settings, second_settings, third_settings = (row["mesh_settings"] for row in plan["levels"])
                axis = "island_box" if is_box else "conductor_edge_mm"
                common_settings = {key: value for key, value in first_settings.items() if key != axis}
                self.assertEqual(common_settings, {key: value for key, value in second_settings.items() if key != axis})
                self.assertEqual(common_settings, {key: value for key, value in third_settings.items() if key != axis})
                if is_box:
                    self.assertEqual({key: value for key, value in first_settings[axis].items() if key != "target_mm"},
                                     {key: value for key, value in third_settings[axis].items() if key != "target_mm"})
                    run(axis_root, second, mesh_axes.run_axis, scales[1])
                run(axis_root, first, mesh_axes.run_axis, scales[0])
                pending = mesh_axes.analyze_axes(extension, self.root / f"{diagnostic}-pending")
                self.assertEqual(pending["status"], "INCOMPLETE")
                self.assertIn("coarse_to_medium", pending["comparisons"])
                self.assertNotIn("extrapolation", pending)

                run(extension, third, mesh_axes.run_axis, scales[2])
                complete = mesh_axes.analyze_axes(extension, self.root / f"{diagnostic}-complete")
                self.assertEqual(complete["status"], "COMPLETE")
                self.assertFalse(complete["electrostatic_mesh_qualified"])
                extrapolation = complete["extrapolation"]
                self.assertEqual(extrapolation["levels"], [first, second, third])
                np.testing.assert_allclose(np.asarray(extrapolation["targets_mm"]) * 1000, targets_um)
                q1_fit = extrapolation["fixed_EJ_local_f01_GHz"]["q1"]
                self.assertEqual(q1_fit["status"], "FIT")
                self.assertGreater(q1_fit["fine_to_limit"], 0.0)
                coupling_fits = extrapolation["differential_EC_nearest_neighbors_MHz"]
                self.assertEqual(len(coupling_fits), 6)
                self.assertEqual(coupling_fits[0]["modes"], ["q0", "c01"])
                zz = extrapolation["fixed_idle_static_ZZ_MHz"]
                self.assertEqual(list(zz), ["q0-q1", "q1-q2", "q2-q3"])
                self.assertEqual(len(zz["q0-q1"]["samples"]), 3)
                self.assertEqual(extrapolation["static_ZZ_model"]["tensor_dimension"], 3**7)
                self.assertEqual(plan["axis_study_sha256"], file_hash(axis_plan_path))

    def _prepare_order_reference(self):
        axis, extension = self.root / "boxes", self.root / "boxes-extended"
        with patch.object(design, "_mesh_design", side_effect=self._mesh):
            mesh_study.prepare_study(self.study, legacy=True, ladder="refined", full_assembly=True)
            mesh_axes.prepare_axes(self.study, axis, island_box=True)
            source = mesh_axes.extend_axes(axis, extension)
        level = source["levels"][-1]["level"]
        p2_case = extension / level
        with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(p2_case)),
              patch.object(mesh_study, "launch_palace", side_effect=lambda *_: self._write_launch(level, root=extension))):
            mesh_axes.run_axis(extension, level, executable=self.binary)
        return extension, level

    def test_p3_diagnostic_reuses_the_p2_mesh_and_records_resource_stops(self):
        extension, level = self._prepare_order_reference()
        root = self.root / "p3"
        plan = mesh_order.prepare_order(extension, root)
        p3_case = root / level
        p2_config = read_json(extension / level / "electrostatic.json")
        expected = {**p2_config, "Solver": {**p2_config["Solver"], "Order": 3}}
        self.assertEqual(read_json(p3_case / "electrostatic.json"), expected)
        self.assertEqual(plan["P2"]["mesh_sha256"], plan["P3"]["mesh_sha256"])
        self.assertEqual(file_hash(extension / level / "mesh.msh"), file_hash(p3_case / "mesh.msh"))
        pending = mesh_order.analyze_order(root, self.root / "p3-pending")
        self.assertEqual(pending["status"], "INCOMPLETE")
        self.assertNotIn("comparison", pending)

        with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(p3_case, tag="unpinned")),
              self.assertRaisesRegex(ValueError, "direct source-pinned")):
            mesh_order.run_order(root, executable=self.binary)
        self.assertFalse((p3_case / "mesh-study-run").exists())
        with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(p3_case)),
              patch.object(mesh_study, "launch_palace", side_effect=lambda *_: self._write_launch(level, root=root, scale=.99))):
            mesh_order.run_order(root, executable=self.binary)
        complete = mesh_order.analyze_order(root, self.root / "p3-complete")
        self.assertEqual(complete["status"], "COMPLETE")
        self.assertFalse(complete["electrostatic_mesh_qualified"])
        self.assertAlmostEqual(complete["comparison"]["metrics"]["terminal_C_relative_frobenius"], .01 / .99)
        self.assertTrue(read_json(p3_case / "mesh-study-run" / "before.json")["diagnostic"])

        stopped = self.root / "p3-stopped"
        mesh_order.prepare_order(extension, stopped)

        def stop(*_):
            receipt = self._write_launch(level, root=stopped)
            receipt.update(status="FAILED", resource_stop="MEMORY_LIMIT", returncode=-15)
            atomic_json(stopped / level / design.LADDER_OUTPUT_DIRECTORY / "execution.json", receipt)
            return receipt

        with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(stopped / level)),
              patch.object(mesh_study, "launch_palace", side_effect=stop)):
            self.assertEqual(mesh_order.run_order(stopped, executable=self.binary)["status"], "INCOMPLETE")
        incomplete = mesh_order.analyze_order(stopped, self.root / "p3-incomplete")
        self.assertEqual(incomplete["status"], "INCOMPLETE")
        self.assertEqual(incomplete["runs"]["P3"]["reason"], "MEMORY_LIMIT")
        self.assertNotIn("comparison", incomplete)

    def test_p4_diagnostic_requires_matched_receipts_and_reports_fixed_mesh_fits(self):
        extension, level = self._prepare_order_reference()
        p3, p4 = self.root / "p3", self.root / "p4"
        mesh_order.prepare_order(extension, p3)
        plan = mesh_order.prepare_order(extension, p4, order=4, capacitance_only=True)
        p4_case = p4 / level
        expected = read_json(extension / level / "electrostatic.json")
        expected["Solver"]["Order"] = 4
        expected["Solver"]["Linear"]["EstimatorTol"] = 2.
        self.assertEqual(read_json(p4_case / "electrostatic.json"), expected)
        self.assertEqual(plan["P2"]["mesh_sha256"], file_hash(p4_case / "mesh.msh"))

        with self.assertRaisesRegex(ValueError, "requires the registered P3 study"):
            mesh_order.analyze_order(p4, self.root / "missing-p3")
        pending = mesh_order.analyze_order(p4, self.root / "p4-pending", p3=p3)
        self.assertEqual(pending["status"], "INCOMPLETE")
        self.assertNotIn("fixed_mesh_extrapolation", pending)

        for root, scale, ranks in ((p3, .99, 2), (p4, .985, 4)):
            with (patch.object(mesh_study, "plan_palace", return_value=self._launch_plan(root / level, ranks=ranks)),
                  patch.object(mesh_study, "launch_palace",
                               side_effect=lambda *_: self._write_launch(level, root=root, scale=scale, ranks=ranks))):
                mesh_order.run_order(root, executable=self.binary, mpi_ranks=ranks)
        receipt = read_json(p4_case / "mesh-study-run" / "before.json")
        self.assertTrue(receipt["diagnostic"])
        self.assertEqual(receipt["study_sha256"], file_hash(p4 / mesh_order.PLAN_FILE))
        self.assertEqual(receipt["config_sha256"], plan["P4"]["config_sha256"])

        complete = mesh_order.analyze_order(p4, self.root / "p4-complete", p3=p3)
        self.assertEqual(complete["status"], "COMPLETE")
        self.assertFalse(complete["electrostatic_mesh_qualified"])
        self.assertTrue(complete["capacitance_only"])
        self.assertEqual(complete["solver_orders"], {"P2": 2, "P3": 3, "P4": 4})
        self.assertEqual(complete["p3_plan_sha256"], file_hash(p3 / mesh_order.PLAN_FILE))
        self.assertEqual(complete["runs"]["P4"]["run_identity"]["mpi_ranks"], 4)
        interval = complete["comparisons"]["P3_to_P4"]
        self.assertAlmostEqual(interval["metrics"]["terminal_C_relative_frobenius"], .005 / .985)
        self.assertGreater(complete["minimum_C_coarse_minus_fine_eigenvalue_fF"]["P3_to_P4"], 0.)
        fit = complete["fixed_mesh_extrapolation"]["fixed_EJ_local_f01_MHz"]["q1"]
        self.assertEqual(fit["status"], "FIT")
        self.assertAlmostEqual(fit["samples_MHz"][-1], 1000 * interval["fixed_EJ_local_f01"]["q1"]["fine_GHz"])
        self.assertGreater(fit["geometric"]["P4_to_limit_MHz"], 0.)

        (p4_case / design.LADDER_OUTPUT_DIRECTORY / "terminal-C.csv").write_text("Tampered", encoding="utf-8")
        tampered = mesh_order.analyze_order(p4, self.root / "p4-tampered", p3=p3)
        self.assertEqual(tampered["status"], "INCOMPLETE")
        self.assertEqual(tampered["runs"]["P4"]["status"], "INVALID")
        self.assertNotIn("fixed_mesh_extrapolation", tampered)

    def test_shared_ladder_cli_preserves_one_design_across_levels(self):
        frequencies = [6.40, 6.62, 6.84, 7.08]
        shared_design, _ = design.four_qubit_design(readout_topology="shared", drive_gap_um=40,
                                                    readout_frequencies_GHz=frequencies)
        with patch.object(design, "_mesh_design", side_effect=self._mesh), redirect_stdout(io.StringIO()):
            self.assertEqual(mesh_study.main(["prepare", str(self.study), "--readout-topology", "shared",
                                              "--drive-gap-um", "40", "--readout-frequencies-ghz",
                                              *map(str, frequencies)]), 0)
        for level in design.LADDER_MESHES:
            case = self.study / level
            self.assertEqual(read_json(case / "design.json"), shared_design)
            static = read_json(case / "electrostatic.json")["Boundaries"]
            self.assertEqual(len(static["Terminal"]), 23)
            surfaces = read_json(case / "field-inputs.json")["physical_surface_ids"]
            self.assertTrue(all(surfaces[bridge["label"]] in static["Ground"]["Attributes"]
                                for bridge in shared_design["ground_bridges"]))
        self.assertEqual(len(mesh_study._study(self.study)[0]["levels"]), 3)

    def test_legacy_and_shared_ladder_conflict_before_writing(self):
        with self.assertRaises(ValueError):
            mesh_study.prepare_study(self.study, legacy=True, readout_topology="shared")
        self.assertFalse(self.study.exists())
