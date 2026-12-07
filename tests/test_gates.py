import math
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from emulateqpu.contracts import calibration_binding, validate_request
from emulateqpu._engine import measurement
from emulateqpu._engine.fixtures import demo_cell
from emulateqpu._engine.model import build_model, static_zz_MHz
from emulateqpu.gate_calibration import calibrate_gate, gate_template_from_cell, gate_template_from_request
from emulateqpu.gate_demo import gate_demo_request, low_zz_cz_request, low_zz_demo_request
from emulateqpu.gate_inputs import parse_iqm, parse_qasm
from emulateqpu.gates import compile_gates, demo_calibrations
from emulateqpu.planner import plan_request


class GateTests(unittest.TestCase):
    def setUp(self):
        self.template = gate_demo_request()
        self.library = demo_calibrations()
        self.labels = self.library['data_labels']

    def test_qasm_h_and_cx_target_bell_state(self):
        source = 'OPENQASM 2.0; include "qelib1.inc"; qreg a[2]; h a[0]; cx a[0],a[1];'
        request = compile_gates(self.template, self.library, parse_qasm(source, self.labels))
        target = request['metrics']['target_unitary']
        unitary = np.array(target['real']) + 1j * np.array(target['imag'])
        np.testing.assert_allclose(np.abs(unitary[:, 0]) ** 2, np.eye(16)[[0, 12]].sum(axis=0) / 2, atol=1e-14)
        self.assertAlmostEqual(abs(unitary[0, 0] - unitary[12, 0]), 0.)
        self.assertEqual(calibration_binding(request), request['calibration']['binding_sha256'])
        self.assertEqual(request['initial']['labels'], self.template['model']['encoding']['labels'])
        validate_request(request)

    def test_qasm_measurement_assignment_and_subset(self):
        source = 'OPENQASM 3.0; qubit[2] a; bit[2] c; x a[1]; c[0] = measure a[1];'
        request = compile_gates(self.template, self.library, parse_qasm(source, self.labels))
        self.assertIsNone(request['metrics'])
        self.assertEqual(request['initial']['labels'], ['0000'])
        self.assertEqual(request['program']['operations'][-1]['key'], 'bits:c[0]')
        self.assertEqual(request['program']['operations'][-1]['qubits'], ['q1'])
        self.assertEqual(request['program']['operations'][-1]['instrument']['basis'], 'dressed_computational')

    def test_partial_measurement_preserves_spectator_coherence_and_labels(self):
        labels = ['11', '00', '10', '01']
        model = build_model(demo_cell(), (3, 3, 3), encoding_labels=labels)
        dressed = (model.encoding[:, 0] + 1j*model.encoding[:, 2]) / math.sqrt(2)
        outcomes = measurement.ideal_outcomes(model, ['q0'], basis='dressed_computational')
        projected = dict(measurement.apply_ideal(measurement.pure_branch(dressed, 2), outcomes))
        self.assertEqual(list(projected), ['1', '0', 'leakage'])
        np.testing.assert_allclose(projected['1'].density(), np.outer(dressed, dressed.conj()), atol=1e-12)
        self.assertAlmostEqual(projected['0'].probability(), 0.)
        raw = np.eye(model.basis.dimension, dtype=complex)[:, -1]
        leakage = raw-model.encoding @ (model.encoding.conj().T @ raw)
        leakage /= np.linalg.norm(leakage)
        projected = dict(measurement.apply_ideal(measurement.pure_branch(leakage, 2), outcomes))
        self.assertAlmostEqual(projected['leakage'].probability(), 1.)
        reversed_outcomes = measurement.ideal_outcomes(model, ['q1', 'q0'], basis='dressed_computational')
        projected = dict(measurement.apply_ideal(measurement.pure_branch(model.encoding[:, 2], 2), reversed_outcomes))
        self.assertAlmostEqual(projected['01'].probability(), 1.)

    def test_long_qasm_uses_the_program_limit(self):
        source = 'OPENQASM 3; qubit q;' + 'sx q;'*70
        request = compile_gates(self.template, self.library, parse_qasm(source, self.labels))
        self.assertEqual(sum(op['op'] == 'evolve' for op in request['program']['operations']), 70)

    def test_bundled_cz_recharacterization_retains_waveform_and_binding(self):
        model = build_model(self.template['device']['cell'], (3,)*7, encoding_method='davidson')
        for source in (row for row in self.library['gates'] if row['gate'] == 'cz'):
            with (self.subTest(qubits=source['qubits']),
                  patch('emulateqpu.gate_calibration.build_model', return_value=model),
                  patch('emulateqpu.gate_calibration._block', return_value=np.eye(16)) as block):
                template = self.template if source['qubits'] == ['q1', 'q2'] else None
                result = calibrate_gate('cz', source['qubits'], template=template)
                row = result['gates'][0]
                self.assertEqual(row['schedule'], source['schedule'])
                self.assertEqual(row['pulse_sha256'], source['pulse_sha256'])
                self.assertEqual(row['metrics']['input_columns'], 16)
                self.assertEqual(result['binding_sha256'], self.library['binding_sha256'])
                self.assertEqual(block.call_count, 1)

    def test_generic_voltage_gate_uses_arbitrary_labels_and_target_binding(self):
        cell = demo_cell()
        names = dict(zip(cell['mode_labels'], ['left', 'coupling', 'right'], strict=True))
        cell['mode_labels'] = [names[label] for label in cell['mode_labels']]
        cell['lines'] = {names[label]: line for label, line in cell['lines'].items()}
        cell['drive_lines'] = {'left_xy': [-.22, .002, .001]}
        template = gate_template_from_cell(cell)
        template['model']['encoding']['labels'] = ['11', '10', '00', '01']
        library = calibrate_gate('sx', ['left'], template=template, drive_line='left_xy')
        row = library['gates'][0]
        drive = row['schedule']['drives'][0]
        self.assertEqual(drive['line'], 'left_xy')
        self.assertEqual(drive['phase_reference'], 'left')
        self.assertGreater(row['metrics']['average_gate_fidelity_unconditional'], .99)
        request = compile_gates(template, library, [{'gate': 'sx', 'qubits': ['left']}])
        self.assertEqual(request['initial']['labels'], template['model']['encoding']['labels'])

    def test_generic_cz_fits_declared_current_control(self):
        cell = self.template['device']['cell']
        fixture = {**cell, 'mode_labels': ['left', 'mediator', 'right'], 'mode_roles': cell['mode_roles'][:3],
                   'EC_matrix_GHz': np.asarray(cell['EC_matrix_GHz'])[:3, :3].tolist(),
                   'EJ_idle_GHz': cell['EJ_idle_GHz'][:3], 'idle_flux_Phi0': cell['idle_flux_Phi0'][:3],
                   'lines': {'mediator': cell['lines']['c01']}, 'parameter_origin': 'extracted_full_cell'}
        physical_line = {key: value for key, value in fixture['lines']['mediator'].items() if key != 'gain'}
        fixture['flux_lines'] = {'bias': {**physical_line, 'transfer_Phi0_per_mA': {'mediator': .25}}}
        template = gate_template_from_cell(fixture)
        library = calibrate_gate('cz', ['right', 'left'], template=template, flux_line='bias',
                                 duration=80., amplitude=.645)
        row = library['gates'][0]
        self.assertEqual(row['qubits'], ['left', 'right'])
        self.assertEqual(row['schedule']['flux'][0]['line'], 'bias')
        self.assertLess(abs(row['metrics']['conditional_phases']['']['error_from_pi_rad']), 1e-4)
        self.assertGreater(row['metrics']['average_gate_fidelity_unconditional'], .99)

    def test_selected_extraction_request_is_promoted_with_provenance_and_cap_check(self):
        source = self.template
        source['device'].update(parameter_origin='extracted', extraction_identity={'sha256': 'bound-test-source'})
        source['model'].update(excitation_cap=2, encoding={'kind': 'dressed', 'labels': ['0000', '1000']})
        source['initial']['labels'] = ['0000']
        with self.assertRaisesRegex(ValueError, 'Excitation cap 2 excludes dressed inputs'):
            gate_template_from_request(source)
        fitted = gate_template_from_request(source, excitation_cap=4)
        self.assertEqual(fitted['device'], source['device'])
        self.assertEqual(fitted['model']['dimensions'], source['model']['dimensions'])
        self.assertEqual(fitted['model']['excitation_cap'], 4)
        self.assertEqual(len(fitted['initial']['labels']), 16)
        self.assertEqual(fitted['model']['encoding']['labels'], fitted['initial']['labels'])
        self.assertEqual(source['model']['excitation_cap'], 2)

    def test_reduced_zz_baseline_has_a_distinct_binding(self):
        template = low_zz_demo_request()
        self.assertNotEqual(calibration_binding(template), self.library['binding_sha256'])
        dimensions = template['model']['dimensions']
        self.assertEqual(dimensions, [4]*7)
        self.assertEqual(plan_request(template)['dimension'], 4**7)
        with threadpool_limits(limits=1):
            model = build_model(template['device']['cell'], dimensions)
        zz = static_zz_MHz(model)
        np.testing.assert_allclose([1000*zz[f'q{k}-q{k+1}'] for k in range(3)], [-.662, -.615, -.588], atol=.001)

    def test_quiet_cz_library_replays_only_its_active_basis(self):
        template = low_zz_cz_request()
        library = demo_calibrations(low_zz_cz=True)
        source, = library['gates']
        circuit = [{'gate': 'cz', 'qubits': ['q0', 'q1']}]
        with self.assertRaisesRegex(ValueError, 'does not match'):
            compile_gates(low_zz_demo_request(), library, circuit)
        replay = compile_gates(template, library, circuit)
        self.assertEqual(plan_request(replay)['dimension'], 9072)
        self.assertEqual(calibration_binding(replay), library['binding_sha256'])
        self.assertEqual(replay['initial']['labels'], template['model']['encoding']['labels'])
        with patch('emulateqpu.gate_calibration._block', return_value=np.eye(16)) as block:
            result = calibrate_gate('cz', ['q0', 'q1'], template=template)
        self.assertEqual(result['gates'][0]['pulse_sha256'], source['pulse_sha256'])
        self.assertEqual(block.call_count, 1)

    def test_quiet_cap8_candidate_binds_its_basis_and_preserves_evidence_scope(self):
        template = low_zz_cz_request(excitation_cap=8)
        candidate = demo_calibrations(low_zz_cz=True, excitation_cap=8)
        gate, = candidate['gates']
        circuit = [{'gate': 'cz', 'qubits': ['q0', 'q1']}]
        with self.assertRaisesRegex(ValueError, 'does not match'):
            compile_gates(low_zz_cz_request(), candidate, circuit)
        replay = compile_gates(template, candidate, circuit)
        plan = plan_request(replay)
        self.assertEqual((plan['dimension'], plan['state_columns']), (21096, 16))
        self.assertEqual(calibration_binding(replay), candidate['binding_sha256'])
        self.assertEqual(gate['schedule']['duration_ns'], 145.51)
        exact = gate['metrics']['full_space_endpoint_replay']
        projected = gate['metrics']['projected_all_input_replay']
        self.assertEqual((exact['input_columns'], projected['input_columns']), (8, 16))
        self.assertEqual(exact['spectator_states'], ['00', '11'])
        self.assertLess(abs(exact['conditional_phases']['11']['error_from_pi_rad']), .002)
        self.assertGreater(abs(exact['cap7_conditional_phases']['11']['error_from_pi_rad']), .01)
        with patch('emulateqpu.gate_calibration._block', return_value=np.eye(16)):
            fresh = calibrate_gate('cz', ['q0', 'q1'], template=template)
        self.assertEqual(fresh['gates'][0]['pulse_sha256'], gate['pulse_sha256'])

    def test_unsupported_qasm_and_wrong_model(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported OpenQASM'):
            parse_qasm('OPENQASM 3; include "custom.inc"; qubit q;', self.labels)
        with self.assertRaisesRegex(ValueError, 'Rotation requires'):
            parse_qasm('OPENQASM 3; qubit a; rz(print(1)) a;', self.labels)
        self.template['device']['cell']['EJ_idle_GHz'][0] += .1
        with self.assertRaisesRegex(ValueError, 'does not match'):
            compile_gates(self.template, self.library, [{'gate': 'x', 'qubits': ['q0']}])

    def test_iqm_prx_angles_and_clock_offset(self):
        instructions = parse_iqm({'instructions': [
            {'name': 'prx', 'locus': ['QB1'], 'args': {'angle': math.pi / 2., 'phase': 0.}},
            {'name': 'prx', 'qubits': ['QB1'], 'args': {'angle_t': .25, 'phase_t': .25}},
        ]}, self.labels, mapping={'QB1': 'q0'})
        request = compile_gates(self.template, self.library, instructions)
        target = request['metrics']['target_unitary']
        unitary = np.array(target['real']) + 1j * np.array(target['imag'])
        sx = (np.eye(2) - 1j * np.array([[0., 1.], [1., 0.]])) / math.sqrt(2.)
        sy = (np.eye(2) - 1j * np.array([[0., -1j], [1j, 0.]])) / math.sqrt(2.)
        np.testing.assert_allclose(unitary, np.kron(sy @ sx, np.eye(8)), atol=1e-14)
        first, second = request['program']['operations'][:2]
        pulse1, pulse2 = first['schedule']['drives'][0], second['schedule']['drives'][0]
        sx0 = next(g for g in self.library['gates'] if g['gate'] == 'sx' and g['qubits'] == ['q0'])
        beta = sx0['output_phases_rad'][0] + math.pi / 2.
        duration = first['schedule']['duration_ns']
        expected = pulse1['phase_rad'] - 2 * math.pi * pulse1['frequency_GHz'] * duration - beta
        self.assertAlmostEqual(math.remainder(pulse2['phase_rad'] - expected, 2 * math.pi), 0.)

    def test_missing_nonadjacent_cz_and_edited_calibration(self):
        with self.assertRaisesRegex(ValueError, 'No calibration'):
            compile_gates(self.template, self.library, [{'gate': 'cz', 'qubits': ['q0', 'q3']}])
        request = compile_gates(self.template, self.library, [{'gate': 'x', 'qubits': ['q0']}])
        request['program']['operations'][0]['schedule']['drives'][0]['phase_rad'] += .01
        with self.assertRaisesRegex(ValueError, 'Calibrated waveform changed'):
            validate_request(request)
        self.library['gates'][0]['output_phases_rad'][0] += .01
        with self.assertRaisesRegex(ValueError, 'calibration waveform or output frame changed'):
            compile_gates(self.template, self.library, [{'gate': 'x', 'qubits': ['q0']}])
