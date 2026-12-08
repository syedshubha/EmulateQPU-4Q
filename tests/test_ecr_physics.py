"""Independent four-column, full-carrier replay of the fixed-frequency reference."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from emulateqpu import run_request
from emulateqpu.api import load_model, load_result
from emulateqpu.ecr import calibrate_ecr, ecr_calibrations, ecr_template
from emulateqpu.gates import compile_gates


class PhysicalECR(TestCase):
    def test_actual_waveforms_replay_the_saved_dressed_process(self):
        template = ecr_template()
        library = ecr_calibrations()
        row = next(g for g in library['gates'] if g['gate'] == 'ecr')
        req = compile_gates(template, library, [{'gate': 'ecr', 'qubits': ['q0', 'q1']}])
        scheduled = req['program']['operations'][0]['schedule']
        self.assertEqual(scheduled['duration_ns'], 200.)
        drives = scheduled['drives']
        first, second = [d for d in drives if d['mode'] == 'q0' and d['phase_reference'] == 'q1']
        self.assertEqual((first['start_ns'], second['start_ns']), (0., 120.))
        self.assertAlmostEqual(first['amplitude_GHz'], -second['amplitude_GHz'])
        echo, = [d for d in drives if d['mode'] == d['phase_reference'] == 'q0']
        self.assertEqual((echo['start_ns'], echo['duration_ns']), (80., 40.))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'ecr'
            actual = run_request(req, root)
            self.assertEqual(actual['status'], 'PASS')
            model = load_model(root)
            _, branches = load_result(root)
            branch, = branches
            matrix = model.encoding.conj().T @ branch.V
        reported = row['metrics']
        saved = reported['dressed_process_lab_frame']
        target = np.asarray(saved['real'])+1j*np.asarray(saved['imag'])
        np.testing.assert_allclose(matrix, target, rtol=0., atol=3e-7)
        fidelity = actual['summary']['metrics']['unconditional_gate_fidelity']
        self.assertGreater(fidelity, .99)
        self.assertAlmostEqual(fidelity, reported['average_gate_fidelity_unconditional'], delta=1e-7)
        self.assertAlmostEqual(actual['summary']['mean_dressed_computational_leakage'], reported['mean_leakage'], delta=1e-7)

    def test_no_exchange_and_undersized_budget(self):
        template = ecr_template()
        uncoupled = deepcopy(template)
        for a, b in ((0, 1), (1, 0)):
            uncoupled['device']['cell']['EC_matrix_GHz'][a][b] = 0.
        with self.assertRaisesRegex(ValueError, 'coupled fixed-frequency'):
            calibrate_ecr(uncoupled, ['q0', 'q1'])
        template['resources']['memory_mb'] = 1.
        with self.assertRaisesRegex(ValueError, 'budget'):
            calibrate_ecr(template, ['q0', 'q1'])
