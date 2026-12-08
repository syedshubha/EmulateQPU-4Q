"""Directed ECR targets, interchange and oscillator-frame placement."""
from copy import deepcopy
import math
import unittest

import numpy as np

from emulateqpu._engine.evolve import propagate_states
from emulateqpu._engine.fixtures import demo_cell
from emulateqpu._engine.model import build_model
from emulateqpu._engine.program import run_program
from emulateqpu.gate_calibration import gate_template_from_cell
from emulateqpu.gate_inputs import parse_qasm
from emulateqpu.gates import calibrated_pulse_digest, compile_gates, gate_target
from emulateqpu.contracts import calibration_binding
from emulateqpu.tenants import compile_tenants


class DirectedECR(unittest.TestCase):
    def setUp(self):
        self.template = gate_template_from_cell(demo_cell())
        control, target = 'q0', 'q1'
        cr_tone = {'mode': control, 'phase_reference': target, 'frequency_GHz': 4.9,
                   'amplitude_GHz': .01, 'phase_rad': .12, 'duration_ns': .2, 'envelope': 'square'}
        echo = {**cr_tone, 'phase_reference': control, 'frequency_GHz': 5.2, 'start_ns': .2}
        self.schedule = {'duration_ns': .6, 'drives': [cr_tone, echo, {**cr_tone, 'start_ns': .4, 'phase_rad': .12+math.pi}]}
        self.row = {'gate': 'ecr', 'qubits': [control, target], 'output_phases_rad': [0., 0.],
                    'schedule': self.schedule, 'metrics': {'source': 'synthetic compiler regression'}}
        self.row['pulse_sha256'] = calibrated_pulse_digest(self.row)
        self.library = {'schema': 'emulateqpu.gate-library.v1', 'binding_sha256': calibration_binding(self.template),
                        'data_labels': [control, target], 'idle_frequencies_GHz': [5.2, 4.9], 'gates': [self.row]}

    def test_target_matches_ibm_matrix_with_spectator_and_permuted_labels(self):
        # IBM's published ECR matrix in little-endian (target,control) bit order.
        little_endian = np.array([[0, 1, 0, 1j], [1, 0, -1j, 0], [0, 1j, 0, 1], [-1j, 0, 1, 0]])/np.sqrt(2)
        labels = ['101', '000', '100', '011', '110', '001', '111', '010']
        for control, target in ((2, 0), (0, 2)):
            U = gate_target(labels, 'ecr', (control, target))
            for i, output in enumerate(labels):
                for j, initial in enumerate(labels):
                    row = int(output[target]+output[control], 2)
                    col = int(initial[target]+initial[control], 2)
                    self.assertAlmostEqual(U[i,j], little_endian[row,col] if output[1] == initial[1] else 0.)
            np.testing.assert_allclose(U@U, np.eye(len(labels)), atol=1e-15)

    def test_qasm_export_definitions_use_only_the_bound_direction(self):
        body = 'gate ecr c,t { s c; sx t; cx c,t; x c; }'
        for header in ('OPENQASM 2.0; include "qelib1.inc"; '+body+' qreg a[2];',
                       'OPENQASM 3.0; include "stdgates.inc"; '+body+' qubit[2] a;'):
            source = header+' ecr a[0],a[1];'
            instructions = parse_qasm(source, ['q0','q1'])
            self.assertEqual(instructions, [{'gate': 'ecr', 'qubits': ['q0','q1']}])
            request = compile_gates(self.template, self.library, instructions)
            self.assertEqual(len(request['program']['operations']), 1)
            self.assertEqual(len(request['program']['operations'][0]['schedule']['drives']), 3)
            with self.assertRaisesRegex(ValueError, 'No calibration for ecr q1, q0'):
                compile_gates(self.template, self.library, parse_qasm(header+' ecr a[1],a[0];', ['q0','q1']))
            with self.assertRaisesRegex(ValueError, 'Custom ECR definition'):
                parse_qasm(source.replace('cx c,t;', 'cx t,c;'), ['q0','q1'])
        reversed_row = deepcopy(self.row)
        reversed_row['qubits'].reverse()
        self.library['gates'].append(reversed_row)
        with self.assertRaisesRegex(ValueError, 'waveform or output frame changed'):
            compile_gates(self.template, self.library, instructions)
        # Each directed calibration has independent identity and schedule placement.
        reversed_row['schedule']['drives'][0]['amplitude_GHz'] = .012
        reversed_row['pulse_sha256'] = calibrated_pulse_digest(reversed_row)
        reverse = compile_gates(self.template, self.library, [{'gate': 'ecr', 'qubits': ['q1','q0']}])
        self.assertEqual(reverse['program']['operations'][0]['schedule']['drives'][0]['amplitude_GHz'], .012)

    def test_cr_and_echo_advance_their_own_phase_references(self):
        instructions = [{'gate': 'rz', 'qubits': ['q0'], 'angle_rad': -.2},
                        {'gate': 'rz', 'qubits': ['q1'], 'angle_rad': .3}, {'gate': 'ecr', 'qubits': ['q0','q1']}]
        req = compile_gates(self.template, self.library, instructions)
        shifted = req['program']['operations'][0]['schedule']
        expected = deepcopy(self.schedule)
        for d, shift in zip(expected['drives'], [.3, -.2, .3]):
            d['phase_rad'] = math.remainder(d['phase_rad']+shift, 2*math.pi)
        self.assertEqual(shifted, expected)
        model = build_model(self.template['device']['cell'], (3,)*3)
        initial = model.encoding[:, :2]
        ops = [{'op': 'virtual_z', 'qubit': row['qubits'][0], 'angle_rad': row['angle_rad']} for row in instructions[:2]]
        ops.append({'op': 'evolve', 'schedule': self.schedule})
        result = run_program(model, {'operations': ops}, process_inputs=initial)
        ref = propagate_states(model, expected, initial)
        np.testing.assert_allclose(result['branches'][0].V, ref['final'], atol=2e-12)
        self.row['output_phases_rad'] = [.65, -.41]
        self.row['pulse_sha256'] = calibrated_pulse_digest(self.row)
        composed = compile_gates(self.template, self.library, [instructions[-1], *instructions])
        _, second = [op['schedule'] for op in composed['program']['operations'] if op['op'] == 'evolve']
        for base, actual in zip(self.schedule['drives'], second['drives'], strict=True):
            # The previous gate's output frame and each following Rz enter exactly once.
            beta = (.65+.2) if base['phase_reference'] == 'q0' else (-.41-.3)
            shift = 2*math.pi*.6*base['frequency_GHz'] + beta
            self.assertAlmostEqual(actual['phase_rad'], math.remainder(base['phase_rad']-shift, 2*math.pi))
        self.row['schedule']['drives'][0]['mode'] = 'c01'
        self.row['pulse_sha256'] = calibrated_pulse_digest(self.row)
        with self.assertRaisesRegex(ValueError, 'two operands'):
            compile_gates(self.template, self.library, instructions)

    def test_logical_cx_uses_the_directed_ecr_library(self):
        for name, qubit in [('sx', 'q1'), ('x', 'q0')]:
            pulse = {'gate': name, 'qubits': [qubit], 'output_phases_rad': [0., 0.], 'metrics': {},
                     'schedule': {'duration_ns': .2, 'drives': [{'mode': qubit, 'amplitude_GHz': .01, 'frequency_GHz': 5.}]}}
            pulse['pulse_sha256'] = calibrated_pulse_digest(pulse)
            self.library['gates'].append(pulse)
        result = compile_gates(self.template, self.library, [{'gate': 'cx', 'qubits': ['q0','q1']}])
        target = result['metrics']['target_unitary']
        matrix = np.asarray(target['real'])+1j*np.asarray(target['imag'])
        cx = np.eye(4)[[0,1,3,2]]
        np.testing.assert_allclose(matrix/matrix[0,0], cx, atol=1e-14)
        used = result['calibration']['achieved_metrics']['constituent_gates']
        self.assertEqual(set(used), {'ecr q0,q1', 'sx q1', 'x q0'})

    def test_ecr_controls_and_bound_tenant_terminals(self):
        ops = [{'gate': 'ecr', 'qubits': ['q0', 'q1']}]
        tenants = {'circuit': {'qubits': ['q0', 'q1'], 'instructions': ops}}
        for extra in ({'flux': [{'mode': 'c01'}]}, {'flux_line_state': {}}):
            self.row['schedule'] = {**self.schedule, **extra}
            self.row['pulse_sha256'] = calibrated_pulse_digest(self.row)
            with self.assertRaisesRegex(ValueError, 'microwave pulse schedule'):
                compile_gates(self.template, self.library, ops)
        self.row['schedule'] = self.schedule
        cell = self.template['device']['cell']
        cell['drive_lines'] = {'drive_q0': [1., 0., .01]}
        tone = self.schedule['drives'][0]
        del tone['mode'], tone['amplitude_GHz']
        tone.update(line='drive_q0', amplitude_uV=.04)
        self.row['pulse_sha256'] = calibrated_pulse_digest(self.row)
        self.library['binding_sha256'] = calibration_binding(self.template)
        compile_gates(self.template, self.library, ops)
        with self.assertRaisesRegex(ValueError, 'bound XY terminal'):
            compile_tenants(self.template, self.library, tenants)
        cell.setdefault('provenance', {})['terminal_to_charge'] = deepcopy(cell['drive_lines'])
        self.library['binding_sha256'] = calibration_binding(self.template)
        run = compile_tenants(self.template, self.library, tenants)
        self.assertEqual(run['program']['operations'][0]['schedule']['drives'][0]['line'], 'drive_q0')
