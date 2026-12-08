from unittest import TestCase
from unittest.mock import patch

from threadpoolctl import threadpool_limits

from emulateqpu._engine.model import build_model
from emulateqpu.backend_calibration import import_backend_calibration
from emulateqpu.chain import linear_chain_cell
from emulateqpu.contracts import bind_calibration, calibration_binding
from emulateqpu.gate_calibration import gate_template_from_cell
from emulateqpu.gate_demo import gate_demo_request


class BackendFrequencyFit(TestCase):
    def setUp(self):
        source = gate_demo_request()['device']['cell']
        cell = linear_chain_cell(2)
        for field in ('EJ_idle_GHz', 'idle_flux_Phi0'):
            cell[field] = source[field][:3]
        cell['EC_matrix_GHz'] = [row[:3] for row in source['EC_matrix_GHz'][:3]]
        self.template = gate_template_from_cell(cell, dimensions=[4]*3)
        self.snapshot = {'qubits': {'0': {'frequency_hz': 4.9e9}, '1': {'frequency_hz': 5.25e9}}}

    def test_retained_energies_match_import_with_and_without_coupler_exemption(self):
        for cap, exempt in ((None, []), (2, ['c01'])):
            with self.subTest(cap=cap), threadpool_limits(1):
                self.template['model'].update(excitation_cap=cap, cap_exempt=exempt)
                result = import_backend_calibration(self.template, self.snapshot, {'q1': 1, 'q0': 0})
                cell = result['device']['cell']
                model = build_model(cell, [4]*3, cap, cap_exempt=exempt)
                f0, f1 = model.encoded_energies[[2, 1]]-model.encoded_energies[0]
                self.assertAlmostEqual(f0, 4.9, delta=1e-6)
                self.assertAlmostEqual(f1, 5.25, delta=1e-6)
                fit = cell['provenance']['junction_refit']
                self.assertEqual(fit['dimension'], model.basis.dimension)
                self.assertEqual(fit['cap_exempt'], exempt)
                self.assertAlmostEqual(fit['after_GHz']['q0'], f0, places=12)
                self.assertEqual(cell['EJ_idle_GHz'][1], self.template['device']['cell']['EJ_idle_GHz'][1])

    def test_budget_checked_before_eigensolve_and_lifetime_only_preserves_binding(self):
        self.template['resources']['memory_mb'] = 1.
        with patch('emulateqpu._engine.model.build_model', side_effect=AssertionError('unexpected solve')):
            with self.assertRaisesRegex(ValueError, 'budget'):
                import_backend_calibration(self.template, self.snapshot, {'q0': 0})
            source = bind_calibration(self.template, source='existing coherent fit', achieved_metrics={})
            request = import_backend_calibration(source, {'qubits': {'0': {'t1_s': 20.e-6}}}, {'q0': 0})
        self.assertEqual(calibration_binding(source), calibration_binding(request))
        self.assertEqual(source['calibration'], request['calibration'])
        self.assertEqual(request['noise']['modes']['q0']['T1_ns'], 20000.)
        self.assertEqual(request['backend_calibration']['mapping'], {'q0': 0})

    def test_ecr_properties_preserve_direction_and_reported_units(self):
        qubits = {'0': {'t1_s': 20e-6}, '1': {'t1_s': 21e-6}}
        edge = {'gate': 'ecr', 'qubits': [1, 0], 'parameters': [
            {'name': 'gate_length', 'unit': 'µs', 'value': .42},
            {'name': 'gate_error', 'unit': '', 'value': .008}]}
        data = {'qubits': qubits, 'gates': [edge, {**edge, 'qubits': [1, 2]}]}
        mapping = {'q0': 0, 'q1': 1}
        result = import_backend_calibration(self.template, data, mapping)
        self.assertEqual(result['backend_calibration']['ecr_gates'], [
            {'qubits': ['q1', 'q0'], 'physical_qubits': [1, 0], 'duration_ns': 420., 'reported_gate_error': .008}])
        self.assertEqual(calibration_binding(result), calibration_binding(self.template))
        data['gates'].append(edge)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            import_backend_calibration(self.template, data, mapping)
