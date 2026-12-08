from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from emulateqpu import run_request
from emulateqpu.chain import linear_chain_cell
from emulateqpu.contracts import calibration_binding, validate_request
from emulateqpu.gate_calibration import calibrate_layer, gate_template_from_cell
from emulateqpu.gates import GATE_LIBRARY_SCHEMA, calibrated_pulse_digest


class SimultaneousCalibration(unittest.TestCase):
    def setUp(self):
        cell = linear_chain_cell(2)
        self.template = gate_template_from_cell(cell, dimensions=[3, 2, 3])
        self.layer = [{'gate': 'x', 'qubits': ['q0']}, {'gate': 'sx', 'qubits': ['q1']}]
        self.library = {'schema': GATE_LIBRARY_SCHEMA, 'binding_sha256': calibration_binding(self.template),
                        'data_labels': ['q0', 'q1'], 'idle_frequencies_GHz': [5., 5.1], 'gates': []}
        for instruction, t, freq in zip(self.layer, (.35, .45), (5., 5.1), strict=True):
            schedule = {'duration_ns': t, 'drives': [{'mode': instruction['qubits'][0], 'envelope': 'square',
                                                      'frequency_GHz': freq, 'amplitude_GHz': .11}]}
            row = {**instruction, 'schedule': schedule, 'output_phases_rad': [0., 0.], 'metrics': {}}
            row['pulse_sha256'] = calibrated_pulse_digest(row)
            self.library['gates'].append(row)

    def test_joint_fit_replays_full_process_and_each_physical_pulse_length(self):
        request = calibrate_layer(self.template, self.library, self.layer, max_evaluations=12)
        metrics = request['calibration']['achieved_metrics']
        self.assertGreater(metrics['average_gate_fidelity_unconditional'], metrics['seed_layer_fidelity'])
        self.assertEqual(metrics['input_columns'], 4)
        self.assertLessEqual(metrics['evaluations'], 12)
        schedule = request['program']['operations'][0]['schedule']
        self.assertEqual(schedule['duration_ns'], .45)
        self.assertEqual([p['duration_ns'] for p in schedule['drives']], [.35, .45])
        with TemporaryDirectory() as tmp:
            result = run_request(request, Path(tmp)/'layer')
        self.assertAlmostEqual(metrics['average_gate_fidelity_unconditional'],
                               result['summary']['metrics']['unconditional_gate_fidelity'], places=11)
        self.assertAlmostEqual(metrics['mean_leakage'], result['summary']['mean_dressed_computational_leakage'], places=11)
        edited = deepcopy(request)
        edited['program']['operations'][-1]['angle_rad'] += .1
        with self.assertRaisesRegex(ValueError, 'waveform changed'):
            validate_request(edited)

    def test_rejects_overlap_and_changed_library(self):
        with self.assertRaisesRegex(ValueError, 'distinct data'):
            calibrate_layer(self.template, self.library, [self.layer[0]]*2)
        self.library['gates'][0]['schedule']['duration_ns'] += .1
        with self.assertRaisesRegex(ValueError, 'waveform or output frame changed'):
            calibrate_layer(self.template, self.library, self.layer)
