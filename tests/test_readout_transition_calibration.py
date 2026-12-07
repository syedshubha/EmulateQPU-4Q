"""Checks for the measured-rate fit and its use in joint resonator evolution."""
import unittest

import numpy as np
from scipy.optimize import brentq
from scipy.stats import poisson
from threadpoolctl import threadpool_limits

from emulateqpu._engine.model import _local, build_model
from emulateqpu._engine.readout_memory import ReadoutMemory, validate_config
from emulateqpu.chain import linear_chain_cell
from emulateqpu.readout_transition_calibration import connolly_reference_transitions, connolly_transition_calibration


class PublicReadoutTransitionCalibration(unittest.TestCase):
    def test_fitted_rates_hold_out_measurements_and_bound_the_power_range(self):
        report = connolly_transition_calibration()
        up02, up13 = report['fit']
        self.assertAlmostEqual(up02['rate_per_ns_per_photon'], 1.8406529955e-9, delta=1e-18)
        self.assertAlmostEqual(up13['rate_per_ns_per_photon'], 5.6737243241e-9, delta=1e-18)
        self.assertLess(up02['holdout_relative_rmse'], .14)
        self.assertLess(up13['holdout_relative_rmse'], .06)
        for row in (up02, up13):
            self.assertEqual(row['holdout_count'], 6)
            self.assertGreater(row['high_power_median_observed_to_predicted'], 1.5)
        rows = connolly_reference_transitions('q1', 'readout_1', 31)['transitions']
        self.assertEqual([(r['from_level'], r['to_level']) for r in rows], [(0, 2), (1, 3)])
        for row, fit in zip(rows, report['fit'], strict=True):
            self.assertEqual(row['qubit'], 'q1')
            self.assertEqual(row['resonator'], 'readout_1')
            self.assertEqual(row['photons_lost'], 1)
            np.testing.assert_allclose(row['rates_per_ns'], np.arange(31)*fit['rate_per_ns_per_photon'])
        with self.assertRaisesRegex(ValueError, 'Fock levels'):
            connolly_reference_transitions('q1', 'readout_1', 32)

    def test_fitted_leakage_rate_during_ringdown_matches_independent_survival(self):
        photon_levels = 31
        reference = connolly_reference_transitions('q0', 'pole', photon_levels)
        point = reference['reference']['operating_point']
        ec = point['charging_energy_GHz']
        ej = brentq(lambda e: _local(ec, e, 4, 24)[0][1]-point['qubit_f01_GHz'], 1., 10.)
        cell = linear_chain_cell(2, coupling_GHz=0.)
        cell.update(mode_labels=['q0'], mode_roles=['data'], EC_matrix_GHz=[[ec]], EJ_idle_GHz=[ej],
                    idle_flux_Phi0=[0.], lines={})
        model = build_model(cell, (4,))
        kappa = 2*np.pi*1e-3*point['resonator_linewidth_MHz']
        spec = validate_config(model.cell, (4,), {
            **reference, 'poles': [{'name': 'pole', 'frequency_GHz': point['resonator_frequency_GHz'],
                                    'levels': photon_levels, 'energy_decay_per_ns': kappa}]})
        solver = ReadoutMemory(model, spec, noise=None)
        # A phase-averaged coherent state has Poisson diagonal weights. Both
        # the qudit and pole Hamiltonians are diagonal during this idle test.
        n = np.arange(photon_levels)
        photon_probability = poisson.pmf(n, 10.)
        photon_probability /= photon_probability.sum()
        rho = np.zeros((solver.dimension, solver.dimension), complex)
        rho[n, n] = photon_probability
        duration = 150.
        with threadpool_limits(1):
            rho, evidence = solver.evolve(rho, {'duration_ns': duration}, 0.)
        slope = reference['reference']['fit'][0]['rate_per_ns_per_photon']
        # Before the first MIST jump, independent competing hazards remove
        # each photon via ordinary ringdown or trigger absorbing 0 → 2 loss.
        per_photon = slope/(slope+kappa)*(-np.expm1(-(slope+kappa)*duration))
        leakage = photon_probability @ -np.expm1(n*np.log1p(-per_photon))
        self.assertGreater(leakage, 1e-6)
        self.assertAlmostEqual(solver.reduced_density(rho)[2, 2].real, leakage, delta=1e-11)
        self.assertAlmostEqual(evidence['measurement_transition_events']['q0:0->2@pole:loss1'], leakage, delta=1e-11)
        self.assertEqual(evidence['measurement_transition_events']['q0:1->3@pole:loss1'], 0.)


if __name__ == '__main__':
    unittest.main()
