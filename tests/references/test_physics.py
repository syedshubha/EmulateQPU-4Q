"""Independent spectral and time-domain references for finite superconducting models."""

import unittest

import numpy as np
import qutip
import scqubits
from scipy.integrate import solve_ivp

from emulateqpu.chain import linear_chain_cell
from emulateqpu._engine.evolve import propagate_states
from emulateqpu._engine.model import _local, build_model, static_zz_MHz


def reference_chain(cell, dims):
    """Independently project bare cosine transmons and assemble QuTiP tensors."""
    ec = np.asarray(cell["EC_matrix_GHz"])
    ncut = cell["ncut"]
    cosine = np.diag(np.full(2 * ncut, 0.5), 1) + np.diag(np.full(2 * ncut, 0.5), -1)
    charges = np.arange(-ncut, ncut + 1)
    identities = [qutip.qeye(dim) for dim in dims]

    def embed(matrix, i):
        factors = identities.copy()
        factors[i] = qutip.Qobj(matrix)
        return qutip.tensor(factors)

    h0, n_ops, cos_ops = 0, [], []
    for i, (ej, dim) in enumerate(zip(cell["EJ_idle_GHz"], dims)):
        transmon = scqubits.Transmon(EJ=ej, EC=ec[i, i], ng=0, ncut=ncut)
        energies, vectors = transmon.eigensys(evals_count=dim)
        # Fix the same physical gauge, positive adjacent charge matrix elements.
        for k in range(1, dim):
            if np.vdot(vectors[:, k - 1], charges * vectors[:, k]) < 0:
                vectors[:, k] *= -1
        h0 += embed(np.diag(energies - energies[0]), i)
        n_ops.append(embed(vectors.conj().T @ (charges[:, None] * vectors), i))
        cos_ops.append(embed(vectors.conj().T @ cosine @ vectors, i))
    for i in range(len(dims)):
        for j in range(i):
            h0 += 8 * ec[i, j] * n_ops[i] * n_ops[j]
    return h0, cos_ops


def flux_reference(cell, dims, initial, times, current, transfers):
    h0, cos_ops = reference_chain(cell, dims)
    vacuum = qutip.basis(list(dims), [0] * len(dims))

    def delta_ej(i, scale):
        idle = cell["idle_flux_Phi0"][i]
        ej_idle = cell["EJ_idle_GHz"][i]
        return lambda t: -ej_idle * (np.cos(np.pi * (idle + scale * current(t))) / np.cos(np.pi * idle) - 1)

    hamiltonian = [2 * np.pi * h0]
    for i, scale in transfers.items():
        cosine = cos_ops[i]
        shifted = cosine - qutip.expect(cosine, vacuum) * qutip.qeye(list(dims))
        hamiltonian.append([2 * np.pi * shifted, delta_ej(i, scale)])
    result = qutip.sesolve(qutip.QobjEvo(hamiltonian), qutip.Qobj(initial, dims=[list(dims), [1]]),
                           times, options={"method": "vern9", "rtol": 1e-11, "atol": 1e-13,
                                           "max_step": 0.01, "normalize_output": False})
    return np.stack([state.full()[:, 0] for state in result.states])


class PhysicsReferenceTests(unittest.TestCase):
    def test_cosine_transmon_energies_match_scqubits(self):
        for charging, junction in ((0.24, 14.0), (0.30, 9.0), (0.20, 20.0)):
            with self.subTest(EC=charging, EJ=junction):
                levels = 5
                cutoff = 24
                reference = scqubits.Transmon(EJ=junction, EC=charging, ng=0, ncut=cutoff)
                energies = reference.eigenvals(evals_count=levels)
                actual, _, _ = _local(charging, junction, levels, cutoff)
                np.testing.assert_allclose(actual, energies - energies[0], atol=2e-10, rtol=0)

    def test_carrier_resolved_states_match_qutip(self):
        model = build_model(linear_chain_cell(2, coupling_GHz=0.001), (3, 3, 3))
        initial = (model.encoding[:, 0] + model.encoding[:, 2]) / np.sqrt(2)
        amplitude, carrier, phase = 0.04, 4.72, 0.30
        duration, offset = 0.42, 0.17
        drive = dict(mode="q0", amplitude_GHz=amplitude, frequency_GHz=carrier,
                     phase_rad=phase, start_ns=0.0, duration_ns=duration, envelope="square")
        schedule = dict(duration_ns=duration, drives=[drive], flux=[])
        actual = propagate_states(model, schedule, initial[:, None], samples=9, keep_states=True,
                                  carrier_time_offset_ns=offset, rtol=1e-11, atol=1e-13)

        # The application supplies H/h and charge in its retained basis. QuTiP
        # integrates the independent lab-frame coefficient with angular units.
        def microwave(t):
            return amplitude * np.cos(2 * np.pi * carrier * (t + offset) + phase)

        h0 = qutip.Qobj(2 * np.pi * model.H.toarray())
        charge = qutip.Qobj(2 * np.pi * model.charge_ops[0].toarray())
        hamiltonian = qutip.QobjEvo([h0, [charge, microwave]])
        result = qutip.sesolve(hamiltonian, qutip.Qobj(initial), actual["times_ns"], options={
            "method": "vern9",
            "rtol": 1e-11,
            "atol": 1e-13,
            "max_step": 1 / (20 * carrier),
            "normalize_output": False,
        })
        expected = np.stack([state.full()[:, 0] for state in result.states])
        np.testing.assert_allclose(actual["states"][:, :, 0], expected, atol=3e-9, rtol=0)

    def test_static_zz_across_flux_bias_matches_independent_cosine_chain(self):
        dims = (4, 5, 4)
        cell = linear_chain_cell(2, coupling_GHz=0.006)
        cell["EC_matrix_GHz"][0][2] = cell["EC_matrix_GHz"][2][0] = -0.001
        ej_max = cell["EJ_idle_GHz"][1] / np.cos(np.pi * cell["idle_flux_Phi0"][1])
        product_rows = [np.ravel_multi_index((q0, 0, q1), dims)
                        for q0, q1 in np.ndindex((2, 2))]
        zz = []
        for bias in (0.0, 0.12, 0.22, 0.34):
            with self.subTest(bias_Phi0=bias):
                cell["idle_flux_Phi0"][1] = bias
                cell["EJ_idle_GHz"][1] = ej_max * np.cos(np.pi * bias)
                model = build_model(cell, dims)
                h0, _ = reference_chain(cell, dims)
                energies, vectors = h0.eigenstates()
                overlaps = np.abs(np.column_stack([v.full()[product_rows, 0] for v in vectors])) ** 2
                labels = np.argmax(overlaps, axis=1)
                self.assertEqual(len(set(labels)), 4)
                self.assertGreater(np.min(overlaps[np.arange(4), labels]), 0.8)
                e00, e01, e10, e11 = energies[labels]
                expected = (e11 - e01 - e10 + e00) * 1000
                actual = static_zz_MHz(model)["q0-q1"]
                self.assertAlmostEqual(actual, expected, delta=5e-8)
                zz.append(actual)
        self.assertGreater(np.ptp(zz), 0.01)  # MHz, confirm this fixture resolves a flux dependence

    def test_flux_only_trajectories_match_independent_line_and_qutip(self):
        dims = (3, 5, 3)
        cell = linear_chain_cell(2, coupling_GHz=0.006)
        tau, gain = 0.15, 0.91
        cell["lines"]["c01"].update(tau_ns=tau, gain=gain)
        model = build_model(cell, dims)
        initial = (model.encoding[:, 0] + 1j * model.encoding[:, 2]) / np.sqrt(2)
        duration, start, pulse_duration = 6.8, 0.7, 4.2
        command_duration = pulse_duration - 5 * tau
        rise = 0.2 * command_duration
        amplitude = 0.13
        knots, sample_values = np.array([0.0, 0.8, 1.6, 2.4]), np.array([0.0, 0.09, -0.05, 0.0])

        def raised_cosine(t):
            local_time = t - start
            edge = min(local_time, command_duration - local_time)
            return amplitude * np.sin(np.pi * np.clip(edge / rise, 0.0, 1.0) / 2) ** 2

        def sampled(t):
            return np.interp(t - start, knots, sample_values, left=0.0, right=0.0)

        cases = (
            (dict(shape="raised_cosine", duration_ns=pulse_duration, amplitude_Phi0=amplitude), raised_cosine),
            (dict(shape="sampled", dt_ns=0.8, samples_Phi0=sample_values.tolist()), sampled),
        )
        for pulse, command in cases:
            with self.subTest(shape=pulse["shape"]):
                line = solve_ivp(lambda t, x: (gain * command(t) - x) / tau,
                                 (0.0, duration), [0.0], dense_output=True,
                                 max_step=0.01, rtol=1e-11, atol=1e-13)
                self.assertTrue(line.success)

                flux = [dict(pulse, coupler="c01", start_ns=start)]
                actual = propagate_states(model, dict(duration_ns=duration, flux=flux),
                                          initial[:, None], samples=35, keep_states=True)
                expected = flux_reference(cell, dims, initial, actual["times_ns"],
                                          lambda t: line.sol(t)[0], {1: 1.0})
                np.testing.assert_allclose(actual["states"][:, :, 0], expected, atol=3e-8, rtol=0)
                # The comparison exercises actual population changes beyond the idle dressed space.
                dressed_population = np.sum(np.abs(expected @ model.encoding.conj()) ** 2, axis=1)
                self.assertGreater(1 - min(dressed_population), 1e-5)

    def test_sampled_current_routes_to_multiple_couplers_with_signed_flux(self):
        dims = (3, 3, 3, 3, 3)
        cell = linear_chain_cell(3, coupling_GHz=0.003)
        cell["idle_flux_Phi0"][3] = 0.05
        tau, dt, duration = 0.15, 0.5, 2.8
        transfers = {"c01": 0.08, "c12": -0.36}
        cell["flux_lines"] = {"flux_c01": dict(tau_ns=tau, settling_time_constants=5.0,
                                              rise_fraction=0.2, transfer_Phi0_per_mA=transfers)}
        model = build_model(cell, dims)
        initial = model.encoding[:, 0]
        values = [0.0, 0.4, 0.4, 0.0]
        pulse = dict(line="flux_c01", shape="sampled", dt_ns=dt, samples_mA=values)
        actual = propagate_states(model, dict(duration_ns=duration, flux=[pulse]),
                                  initial[:, None], samples=15, keep_states=True)

        def command(t):
            return np.interp(t, dt * np.arange(len(values)), values, left=0.0, right=0.0)

        line = solve_ivp(lambda t, x: (command(t) - x) / tau, (0, duration), [0.0],
                         dense_output=True, max_step=0.01, rtol=1e-11, atol=1e-13)
        self.assertTrue(line.success)
        self.assertLess(cell["idle_flux_Phi0"][3] + transfers["c12"] * line.sol(1.0)[0], 0.0)
        expected = flux_reference(cell, dims, initial, actual["times_ns"], lambda t: line.sol(t)[0],
                                  {1: transfers["c01"], 3: transfers["c12"]})
        np.testing.assert_allclose(actual["states"][:, :, 0], expected, atol=3e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
