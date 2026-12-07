from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from emulateqpu import run_request
from emulateqpu.readout_calibration import fit_ringdown, wang_qa_calibration, wang_qa_paired_request, wang_qa_pole


class ReadoutCalibrationTests(unittest.TestCase):
    def test_fit_ignores_drive_on_and_predicts_held_out_ringdown(self):
        times = np.arange(0.0, 3220.0, 20.0)
        values = 8*np.exp(-.0012*(times - 120.0)) - .07
        values[times <= 120.0] = 99.0
        report = fit_ringdown(times, values, 120.0)
        self.assertAlmostEqual(report["energy_decay_per_ns"], .0012, places=11)
        self.assertAlmostEqual(report["photon_measurement_offset"], -.07, places=8)
        self.assertLess(report["holdout_rmse_photons"], 1e-8)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            fit_ringdown(times[::-1], values, 120.0)

    def test_wang_qa_replays_the_measured_photon_trace(self):
        report = wang_qa_calibration()
        self.assertEqual(report["fit"]["train_count"], 58)
        self.assertEqual(report["fit"]["holdout_count"], 20)
        self.assertAlmostEqual(report["fit"]["linewidth_kHz"], 104.823, delta=.01)
        self.assertAlmostEqual(report["published_table_I"]["linewidth_kHz"], 105.)
        self.assertLess(report["fit"]["holdout_rmse_photons"], 1.)
        self.assertAlmostEqual(report["free_decay_retained_fraction"]["300"], .82071, places=4)
        self.assertAlmostEqual(report["square_drive_fit"]["effective_force_per_ns_per_instrument_amplitude"],
                               .133440, delta=1e-6)
        self.assertLess(report["square_drive_fit"]["holdout_rmse_peak_photons"], 1.1)
        self.assertIn("photon_resolved_transition_rates", report["unconstrained"])

    def test_pole_uses_explicit_unmeasured_input_and_qutrit_parameters(self):
        pole = wang_qa_pole("q0", 8, input_fraction=.5, higher_level_shifts_MHz=[-.4])
        self.assertEqual(pole["frequency_GHz"], 6.470366)
        self.assertEqual(pole["dispersive_shifts_MHz"], {"q0": [0., -.249, -.4]})
        self.assertAlmostEqual(pole["input_decay_per_ns"], .5*pole["energy_decay_per_ns"])
        with self.assertRaisesRegex(ValueError, "input-port fraction"):
            wang_qa_pole("q0", 8, input_fraction=1.5, higher_level_shifts_MHz=[-.4])

    def test_paired_reference_uses_measured_decay_in_production_request(self):
        request = wang_qa_paired_request(input_fraction=.5, level_2_shift_MHz=-.4)
        with TemporaryDirectory() as tmp:
            result = run_request(request, Path(tmp) / "paired-run")
        photons = [observation["branches"][0]["readout_photons"]["r_q0"]["mean_photons"]
                   for observation in result["observations"]]
        self.assertAlmostEqual(photons[0], .323159, delta=1e-5)
        self.assertAlmostEqual(photons[1] / photons[0], .820709, delta=1e-5)
        self.assertAlmostEqual(photons[2], .881660, delta=1e-5)
        self.assertIsNone(request["calibration"])
