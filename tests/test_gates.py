import math
import unittest

import numpy as np

from emulateqpu.contracts import calibration_binding, validate_request
from emulateqpu.gate_demo import gate_demo_request
from emulateqpu.gate_inputs import parse_iqm, parse_qasm
from emulateqpu.gates import compile_gates, demo_calibrations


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
