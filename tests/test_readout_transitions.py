"""Analytic checks for photon-conditioned qudit population changes."""
from copy import deepcopy
import unittest

import numpy as np
from scipy.integrate import solve_ivp

from emulateqpu._engine.model import build_model
from emulateqpu._engine.readout_transitions import parse_transitions, transition_operators
from emulateqpu.chain import linear_chain_cell


def _model(cap=None):
    cell = linear_chain_cell(2, coupling_GHz=0.)
    return build_model(cell, (3, 2, 3), cap=cap, encoding_labels=['00'], encoding_kind='bare')


class ReadoutTransitions(unittest.TestCase):
    def setUp(self):
        self.model = _model()
        self.row = {'qubit': 'q0', 'from_level': 0, 'to_level': 2, 'resonator': 'left',
                    'rates_per_ns': [0., .3, .6], 'photons_lost': 1}
        self.photon_states = np.array(list(np.ndindex(3, 2)))
        self.qdims = {'q0': 3, 'q1': 3}
        self.pdims = {'left': 3, 'right': 2}

    def operators(self, rows, model=None):
        parsed = parse_transitions(rows, self.qdims, self.pdims)
        return {name: (jump, excluded) for name, jump, excluded in transition_operators(
            parsed, self.model if model is None else model, ['left', 'right'], self.photon_states)}

    def index(self, q0, c0, q1, left, right):
        return np.ravel_multi_index((q0, c0, q1, left, right), (3, 2, 3, 3, 2))

    def test_leakage_jump_removes_one_photon_and_preserves_spectators(self):
        operator, excluded = self.operators([self.row])['q0:0->2@left:loss1']
        self.assertFalse(np.any(excluded))
        src = self.index(0, 1, 2, 2, 1)
        dst = self.index(2, 1, 2, 1, 1)
        self.assertEqual(operator[:, src].nnz, 1)
        self.assertAlmostEqual(operator[dst, src]**2, .6)
        for mode in range(3):
            self.assertEqual(operator[:, self.index(mode, 1, 2, 0, 1)].nnz, 0)

    def test_population_dynamics_with_competing_channels(self):
        # Both jumps use a fixed one-photon sector, so the two nonzero rates
        # reduce to an independently solvable two-state continuous-time chain.
        down = {**self.row, 'from_level': 2, 'to_level': 0, 'photons_lost': 0,
                'rates_per_ns': [0., .2, .4]}
        up = {**self.row, 'photons_lost': 0}
        jumps = [jump for jump, _ in self.operators([up, down]).values()]
        src = self.index(0, 0, 0, 1, 0)
        dst = self.index(2, 0, 0, 1, 0)
        vacuum = self.index(0, 0, 0, 0, 0)
        states = [src, dst, vacuum]
        reduced_jumps = [J[states][:, states].toarray() for J in jumps]
        total_loss = sum(J.T @ J for J in reduced_jumps)

        def rhs(_, vector):
            rho = vector.reshape(3, 3)
            return (sum(J @ rho @ J.T for J in reduced_jumps)
                    -.5*(total_loss @ rho + rho @ total_loss)).ravel()

        duration = 4.
        initial = np.diag([.75, 0., .25])
        end = solve_ivp(rhs, (0., duration), initial.ravel(), atol=1e-12, rtol=1e-10).y[:, -1].reshape(3, 3)
        expected_leakage = .75*.3/.5*(-np.expm1(-.5*duration))
        np.testing.assert_allclose(end, np.diag([.75-expected_leakage, expected_leakage, .25]), atol=4e-11)

    def test_checks_signed_rates_coverage_and_retained_levels(self):
        cases = (
            ({'rates_per_ns': [.01, .3, .6]}, 'vanish'),
            ({'rates_per_ns': [0., -.3, .6]}, 'out of range'),
            ({'rates_per_ns': [0., .3]}, 'cover every'),
            ({'rates_per_ns': [0., .3, .6], 'photons_lost': 2}, 'vanish'),
            ({'to_level': 3}, 'retained levels'),
            ({'qubit': 'c01'}, 'data qubit'),
            ({'resonator': 'unmodeled'}, 'declared resonator'),
        )
        for fields, message in cases:
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, message):
                self.operators([{**self.row, **fields}])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.operators([self.row, deepcopy(self.row)])
        with self.assertRaisesRegex(ValueError, 'Excitation cap excludes all'):
            self.operators([self.row], _model(cap=1))

    def test_partial_projection_retains_reachable_transitions_and_reports_excluded_rates(self):
        model = _model(cap=2)
        jump, excluded = self.operators([self.row], model)['q0:0->2@left:loss1']
        states = model.basis.states
        dimension = len(self.photon_states)
        good = int(np.flatnonzero(np.all(states == [0, 0, 0], axis=1))[0])*dimension
        bad = int(np.flatnonzero(np.all(states == [0, 1, 0], axis=1))[0])*dimension
        photon_two = np.ravel_multi_index((2, 0), (3, 2))
        self.assertAlmostEqual(float((jump.T @ jump)[good+photon_two, good+photon_two]), .6)
        self.assertEqual(jump[:, bad+photon_two].nnz, 0)
        self.assertAlmostEqual(excluded[bad+photon_two], .6)
        self.assertEqual(excluded[good+photon_two], 0.)
        self.assertEqual(excluded[bad], 0.)

    def test_rate_table_can_cover_a_larger_supported_fock_range(self):
        row = {**self.row, 'rates_per_ns': [0., .3, .6, .9]}
        reference, _ = next(iter(self.operators([self.row]).values()))
        result, _ = next(iter(self.operators([row]).values()))
        self.assertEqual((reference-result).nnz, 0)


if __name__ == '__main__':
    unittest.main()
