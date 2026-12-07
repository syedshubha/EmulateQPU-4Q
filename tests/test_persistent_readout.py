"""End-to-end persistent resonator programs and operation-boundary checkpoints."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from emulateqpu.api import resume_request, run_request
from emulateqpu.contracts import example_request, validate_request
from emulateqpu.planner import plan_request


def _measurement(key, duration, *, amplitude=.16):
    drives = [] if amplitude is None else [{"resonator": "r_q0", "frequency_GHz": 6.5,
                                            "amplitude_sqrt_photons_per_ns": amplitude}]
    return {"op": "measure", "key": key, "qubits": ["q0"],
            "instrument": {"model": "persistent_dispersive", "duration_ns": duration,
                           "drive_duration_ns": duration, "drives": drives}}


def _request():
    request = example_request()
    cell = request["device"]["cell"]
    cell.update(mode_labels=["q0"], mode_roles=["data"], EC_matrix_GHz=[[.24]], EJ_idle_GHz=[16.],
                idle_flux_Phi0=[0.], lines={})
    request["device"]["topology"] = []
    request["model"].update(dimensions=[3], encoding={"kind": "dressed", "labels": ["0", "1"]})
    request["initial"]["labels"] = ["0"]
    request.pop("schedule")
    request["measurement"] = None
    request["program"] = {
        "readout_memory": {
            "poles": [{"name": "r_q0", "frequency_GHz": 6.5, "energy_decay_per_ns": .1,
                       "input_decay_per_ns": .1, "levels": 9, "dispersive_shifts_MHz": {"q0": [0., -3., -6.]}}],
        },
        "operations": [_measurement("pump", 6.), {"op": "wait", "duration_ns": 8.},
                       {"op": "observe", "label": "before-probe"}, _measurement("probe", 4.)],
    }
    return request


def _joint_density(output):
    with np.load(output / "readout_states.npz", allow_pickle=False) as arrays:
        return arrays["b0_V"] @ arrays["b0_W"] @ arrays["b0_V"].conj().T


class PersistentReadoutTests(unittest.TestCase):
    def test_ringdown_and_probe_preserve_memory_across_checkpoint(self):
        request = _request()
        plan = plan_request(request)
        self.assertEqual(plan["estimates"]["readout_joint_dimension"], 27)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            whole = run_request(request, root / "whole")
            partial = run_request(request, root / "partial", stop_after_stages=1)
            resumed = resume_request(root / "partial", root / "resumed")
            self.assertEqual(whole["status"], "PASS")
            self.assertEqual(partial["status"], "CHECKPOINTED")
            self.assertEqual(resumed["status"], "PASS")
            np.testing.assert_allclose(_joint_density(root / "resumed"), _joint_density(root / "whole"), atol=2e-10)
        before = whole["observations"][0]["branches"][0]["readout_photons"]["r_q0"]["mean_photons"]
        steady = 4*.16**2/.1
        expected = steady*(-np.expm1(-.1*6/2))**2*np.exp(-.1*8)
        self.assertAlmostEqual(before, expected, places=7)
        after = whole["readout"]["branch_photons"][0]["r_q0"]["mean_photons"]
        isolated_probe = steady*(-np.expm1(-.1*4/2))**2
        self.assertGreater(after, 1.3*isolated_probe)

    def test_vacuum_and_photons_drive_distinct_level_transitions(self):
        driven = _request()
        driven["program"]["readout_memory"]["transitions"] = [
            {"qubit": "q0", "from_level": 0, "to_level": 2, "resonator": "r_q0",
             "rates_per_ns": [.0]+[.2*n for n in range(1, 9)]},
        ]
        readout = _measurement("drive", 12., amplitude=.22)
        driven["program"]["operations"] = [readout, {"op": "measure", "key": "levels", "qubits": ["q0"],
                                                        "instrument": {"model": "ideal_projective", "resolution": "all_levels"}}]
        vacuum = deepcopy(driven)
        vacuum["program"]["operations"][0]["instrument"]["drives"] = []
        with TemporaryDirectory() as directory:
            root = Path(directory)
            measured = run_request(driven, root / "driven")
            control = run_request(vacuum, root / "vacuum")
        self.assertEqual(measured["status"], "PASS")
        self.assertEqual(control["status"], "PASS")
        level_two = next(i for i, rec in enumerate(measured["summary"]["measurement_records"]) if rec["levels"] == "2")
        self.assertGreater(measured["summary"]["branch_probabilities"][level_two], .03)
        self.assertLess(control["summary"]["branch_probabilities"][level_two], 1e-12)

    def test_incompatible_instrument_and_joint_basis_rejected_early(self):
        request = _request()
        request["program"]["readout_memory"]["poles"] *= 2
        with self.assertRaises(ValueError):
            plan_request(request)
        request = _request()
        second = deepcopy(request["program"]["readout_memory"]["poles"][0])
        second.update(name="r_aux", levels=12)
        request["program"]["readout_memory"]["poles"].append(second)
        with self.assertRaisesRegex(ValueError, "dimension"):
            plan_request(request)
        request = _request()
        request["program"]["operations"][0]["instrument"]["outcome"] = "classified"
        with self.assertRaisesRegex(ValueError, "unconditional"):
            validate_request(request)


if __name__ == "__main__":
    unittest.main()
