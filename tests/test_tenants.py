from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from emulateqpu import run_request
from emulateqpu._engine.evolve import propagate_states
from emulateqpu._engine.model import build_model
from emulateqpu.backend_calibration import import_backend_calibration
from emulateqpu.contracts import calibration_binding, example_request
from emulateqpu.gate_calibration import gate_template_from_cell
from emulateqpu.gates import compile_gates, calibrated_pulse_digest
from emulateqpu.planner import plan_request
from emulateqpu.tenants import compile_tenants


def setup_small():
    cell = example_request()['device']['cell']
    template = gate_template_from_cell(cell)
    entries = []
    for q in ('q0', 'q1'):
        row = {'gate': 'sx', 'qubits': [q], 'metrics': {}, 'output_phases_rad': [.2, .3],
               'schedule': {'duration_ns': .6, 'drives': [{'mode': q, 'frequency_GHz': 4.9,
                             'envelope': 'drag', 'duration_ns': .6, 'amplitude_GHz': .16,
                             'drag_coefficient_ns': .06}]}}
        row['pulse_sha256'] = calibrated_pulse_digest(row)
        entries.append(row)
    library = {'schema': 'emulateqpu.gate-library.v1', 'binding_sha256': calibration_binding(template),
               'data_labels': ['q0', 'q1'], 'idle_frequencies_GHz': [4.9, 5.1], 'gates': entries}
    return template, library


class TenantTest(unittest.TestCase):
    def test_interleaved_measurement_frames_and_registers(self):
        template, library = setup_small()
        read = {'gate': 'measure', 'qubits': ['q0'], 'destination': 'm'}
        tenants = {'left': {'qubits': ['q0'], 'instructions': [
            {'gate': 'delay', 'duration_ns': .2}, read, {'gate': 'sx', 'qubits': ['q0']}, read]},
                   'right': {'qubits': ['q1'], 'instructions': [
                       {'gate': 'sx', 'qubits': ['q1']}, {**read, 'qubits': ['q1']}]}}
        tenants['left']['reference_states'] = {'q0': {'theta_rad': 0., 'phase_rad': 0.}}
        request = compile_tenants(template, library, tenants)
        ops = request['program']['operations']
        self.assertEqual([op['key'] for op in ops if op['op'] == 'measure'],
                         ['left/bits:m', 'right/bits:m', 'left/bits:m#2'])
        self.assertTrue(any(len(op.get('schedule', {}).get('drives', [])) == 2 for op in ops))
        from emulateqpu._engine.measurement import ideal_outcomes
        measurement = next(op for op in ops if op.get('key') == 'right/bits:m')
        model = build_model(template['device']['cell'], [3]*3)
        q0_leaked = np.flatnonzero(np.all(model.basis.states == [2, 0, 0], axis=1))[0]
        outcomes = ideal_outcomes(model, measurement['qubits'], measurement['instrument']['basis'])
        self.assertEqual([label for label, kind, mask in outcomes if kind == 'mask' and mask[q0_leaked]], ['0'])
        for shots in (None, 4):
            with self.subTest(shots=shots), TemporaryDirectory() as temp:
                if shots:
                    request['shots'] = shots
                result = run_request(request, Path(temp)/'run')
                report = result['summary']['tenant_states']['left']['qubits']['q0']
                self.assertAlmostEqual(report['fidelity_to_reference'], report['p0'])
                self.assertIsNone(report['phase_error_rad'])
                groups = result['summary']['tenant_measurements']
                self.assertEqual(set(groups), set(tenants))
                self.assertEqual(set(groups['right']['records'][0]), {'bits:m'})
                if shots:
                    self.assertEqual(len(groups['right']['records']), shots)
                    self.assertEqual(sum(groups['left']['counts']['bits:m#2'].values()), shots)
                else:
                    self.assertAlmostEqual(sum(groups['right']['probabilities']), 1.)
        bad = deepcopy(tenants)
        bad['left']['instructions'][0]['qubits'] = ['q1']
        with self.assertRaisesRegex(ValueError, 'outside'):
            compile_tenants(template, library, bad)

    def test_reduced_coherence_includes_leaked_spectator(self):
        from emulateqpu._engine.measurement import pure_branch
        from emulateqpu.tenant_observables import local_coherences, tenant_states

        template, _ = setup_small()
        model = build_model(template['device']['cell'], [3]*3, cap=4)
        psi = np.zeros(model.basis.dimension, dtype=complex)
        phi = .65
        for level, amplitude in enumerate([1., np.exp(1j*phi)]):
            row, = np.flatnonzero(np.all(model.basis.states == [level, 0, 2], axis=1))
            psi[row] = amplitude/np.sqrt(2)
        registers = {'a': {'qubits': ['q0'], 'reference_states': {'q0': {'theta_rad': np.pi/2, 'phase_rad': .15}}},
                     'b': {'qubits': ['q1']}}
        z = local_coherences(model, pure_branch(psi, 2), registers)
        report = tenant_states(registers, {'q0': [.5,.5,0.], 'q1': [0.,0.,1.]}, z, 1.)
        first = report['a']['qubits']['q0']
        self.assertAlmostEqual(first['phase_error_rad'], .5)
        self.assertAlmostEqual(first['fidelity_to_reference'], np.cos(.25)**2)
        self.assertEqual(first['leakage_probability'], 0.)
        self.assertEqual(report['b']['qubits']['q1']['leakage_probability'], 1.)

    def test_mid_circuit_selects_one_initial_input(self):
        template, library = setup_small()
        read = {'gate': 'measure', 'qubits': ['q0'], 'destination': 'm'}
        request = compile_gates(template, library, [read, read, {'gate': 'sx', 'qubits': ['q1']}])
        self.assertEqual(request['initial']['labels'], ['00'])
        self.assertIsNone(request['metrics'])
        self.assertEqual([op['key'] for op in request['program']['operations'] if op['op'] == 'measure'],
                         ['bits:m', 'bits:m#2'])

    def test_sliced_flux_and_microwave_preserve_full_state(self):
        template, library = setup_small()
        model = build_model(template['device']['cell'], [3]*3)
        schedule = deepcopy(library['gates'][0]['schedule'])
        schedule['flux'] = [{'coupler': 'c01', 'amplitude_Phi0': .025, 'duration_ns': .6}]
        model.cell['lines']['c01']['tau_ns'] = .02
        initial = model.encoding[:, :2]
        ref = propagate_states(model, schedule, initial)['final']
        first = {**schedule, 'duration_ns': .3, 'pulse_window': True}
        second = deepcopy(first)
        for p in second['flux'] + second['drives']:
            p['start_ns'] = -.3
        part = propagate_states(model, first, initial)['final']
        actual = propagate_states(model, second, part, carrier_time_offset_ns=.3)['final']
        np.testing.assert_allclose(actual, ref, atol=1e-8)

    def test_measurement_within_another_tenants_flux_pulse(self):
        template, library = setup_small()
        line = template['device']['cell']['lines']['c01']
        line.update(tau_ns=.02, poles=[{'tau_ns': .05, 'weight': .75}, {'tau_ns': 10., 'weight': .25}])
        library['binding_sha256'] = calibration_binding(template)
        row = library['gates'][1]
        row['schedule']['flux'] = [{'coupler': 'c01', 'amplitude_Phi0': .025, 'duration_ns': .6}]
        row['pulse_sha256'] = calibrated_pulse_digest(row)
        pulse = {'qubits': ['q1'], 'instructions': [{'gate': 'sx', 'qubits': ['q1']}]}
        other = {'qubits': ['q0'], 'instructions': [{'gate': 'delay', 'duration_ns': .3},
                 {'gate': 'measure', 'qubits': ['q0'], 'destination': 'm'}]}
        whole = compile_tenants(template, library, {'right': pulse})
        split = compile_tenants(template, library, {'right': pulse, 'left': other})
        split['shots'] = 2
        with TemporaryDirectory() as temp:
            ref = run_request(whole, Path(temp)/'whole')['branch_metadata'][0]['flux_line_state']
            result = run_request(split, Path(temp)/'split')['sampling']
            self.assertGreater(ref['values_Phi0'][1], 0.)
            for state in result['final_flux_line_states']:
                np.testing.assert_allclose(state['values_Phi0'], ref['values_Phi0'], atol=1e-13)
            self.assertEqual(sum(result['counts']['left/bits:m'].values()), 2)

    def test_rotating_frame_survives_interleaved_windows(self):
        template, library = setup_small()
        for row in library['gates']:
            row['schedule'].update(frame='rotating_wave', cache_propagator=True)
            row['pulse_sha256'] = calibrated_pulse_digest(row)
        pulse = {'qubits': ['q1'], 'instructions': [{'gate': 'sx', 'qubits': ['q1']}]}
        read = {'qubits': ['q0'], 'instructions': [{'gate': 'delay', 'duration_ns': .3},
                {'gate': 'measure', 'qubits': ['q0'], 'destination': 'm'}]}
        split = compile_tenants(template, library, {'right': pulse, 'left': read})
        driven = [op['schedule'] for op in split['program']['operations'] if op['op'] == 'evolve']
        self.assertEqual(len(driven), 2)
        self.assertTrue(all(s['frame'] == 'rotating_wave' and s['pulse_window'] for s in driven))
        with TemporaryDirectory() as temp:
            from contextlib import redirect_stdout
            from io import StringIO
            from emulateqpu.cli import main
            from emulateqpu.io import atomic_json, read_json
            root = Path(temp)
            for name, payload in [('template',template),('library',library),('circuits',{'tenants':{'right':pulse,'left':read}})]:
                atomic_json(root/(name+'.json'), payload)
            with redirect_stdout(StringIO()):
                self.assertEqual(main(['gates','compile',str(root/'circuits.json'),'--format','tenants',
                    '--template',str(root/'template.json'),'--calibrations',str(root/'library.json'),
                    '--output',str(root/'compiled.json')]), 0)
            self.assertEqual(read_json(root/'compiled.json'), split)
            self.assertEqual(run_request(split, root/'run')['status'], 'PASS')
        library['gates'][0]['schedule'].pop('frame')
        library['gates'][0]['schedule'].pop('cache_propagator')
        library['gates'][0]['pulse_sha256'] = calibrated_pulse_digest(library['gates'][0])
        with self.assertRaisesRegex(ValueError, 'same simulation frame'):
            compile_tenants(template, library, {'right': pulse, 'left': {'qubits': ['q0'],
                               'instructions': [{'gate': 'sx', 'qubits': ['q0']}]}})

    def test_wait_budget_and_snapshot(self):
        template, _ = setup_small()
        template.pop('schedule')
        template['program'] = {'operations': [{'op': 'wait', 'duration_ns': 100000.}]}
        plan_request(template)
        template['program']['operations'][0]['duration_ns'] = 300000.
        with self.assertRaisesRegex(ValueError, 'wait is out of range'):
            plan_request(template)
        template['program']['operations'][0]['duration_ns'] = 1.
        snapshot = {'qubits': [[{'name': 'T1', 'unit': 'us', 'value': 20.},
                                 {'name': 'frequency', 'unit': 'GHz', 'value': 5.1}]]}
        result = import_backend_calibration(template, snapshot, {'q0': 0})
        self.assertEqual(result['noise']['modes']['q0']['T1_ns'], 20000.)
        cell = result['device']['cell']
        self.assertAlmostEqual(cell['provenance']['junction_refit']['after_GHz']['q0'], 5.1, places=6)
        self.assertEqual(cell['EJ_idle_GHz'][1:], template['device']['cell']['EJ_idle_GHz'][1:])
