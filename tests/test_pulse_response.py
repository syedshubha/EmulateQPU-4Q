"""Line response, rotating-wave accuracy and restart from recorded control state."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from emulateqpu.api import run_request
from emulateqpu.chain import linear_chain_cell
from emulateqpu.contracts import example_request
from emulateqpu.fullwave.drive_transfer import DRIVE_TRANSFER_SCHEMA, bind_drive_transfer
from emulateqpu._engine.evolve import VOLTAGE_TO_GHZ_PER_UV, propagate_states
from emulateqpu._engine.model import build_model
from emulateqpu._engine.program import run_program
from emulateqpu.planner import plan_request
from emulateqpu.execution import plan_study


class PulseResponse(unittest.TestCase):
    def setUp(self):
        self.cell = linear_chain_cell(2, coupling_GHz=0.)
        self.threads = threadpool_limits(1)
        self.addCleanup(self.threads.restore_original_limits)

    def test_bound_carrier_transfer_matches_cartesian_quadratures(self):
        cell = self.cell
        cell['provenance']['design_sha256'] = '1'*64
        report = dict(schema=DRIVE_TRANSFER_SCHEMA, design_sha256='1'*64, frequencies_GHz=[4., 6.],
                      xy_ports=[{'label': 'xy'}], junction_branches=[{'label': 'jj0'}, {'label': 'jj1'}],
                      junction_voltage_per_incident_xy_voltage=dict(
                          real=[[[.3], [0.]], [[.1], [0.]]], imag=[[[0.], [.3]], [[0.], [.1]]]))
        report['provenance'] = dict.fromkeys(('field_inputs_sha256', 'mesh_sha256', 'config_sha256', 'receipt_sha256'), 'a'*64)
        report['provenance']['native_output_sha256'] = {'port-V.csv': 'b'*64}
        projection = {'q0': {'jj0': 1.}, 'q1': {'jj1': -1.}, 'c01': {}}
        bound = bind_drive_transfer(cell, report, modal_projection=projection, phasor_sign=1,
                                    projection_reference='unit test oriented branches')
        self.assertNotIn('drive_lines', cell)
        model = build_model(bound, (3, 3, 3))
        d = dict(frequency_GHz=5., envelope='drag', phase_rad=.47, sigma_ns=1., drag_coefficient_ns=.1)
        schedule = dict(duration_ns=3., drives=[dict(d, line='xy', amplitude_uV=.2)])
        coeff = VOLTAGE_TO_GHZ_PER_UV*.2*.2
        explicit = dict(duration_ns=3., drives=[dict(d, mode='q0', amplitude_GHz=coeff),
                        dict(d, mode='q1', amplitude_GHz=coeff, phase_rad=d['phase_rad']-np.pi/2)])
        initial = model.encoding[:, :2]
        options = dict(carrier_time_offset_ns=.35)
        np.testing.assert_allclose(propagate_states(model, schedule, initial, **options)['final'],
                                   propagate_states(model, explicit, initial, **options)['final'], atol=1e-11)
        schedule['drives'][0]['frequency_GHz'] = 6.1
        with self.assertRaisesRegex(ValueError, 'outside'):
            propagate_states(model, schedule, initial)

    def test_rotating_phase_envelope_and_cache(self):
        model = build_model(self.cell, (3, 3, 3))
        initial = model.encoding[:, :1]
        drive = dict(mode='q0', amplitude_GHz=.01, frequency_GHz=model.analysis['local_f01_GHz'][0],
                     phase_rad=.7, envelope='square')
        for envelope, error in [('square', .002), ('cosine', .0002)]:
            schedule = dict(duration_ns=6., drives=[dict(drive, envelope=envelope)])
            lab = propagate_states(model, schedule, initial, carrier_time_offset_ns=.071)
            rotating = dict(schedule, frame='rotating_wave', cache_propagator=True)
            result = propagate_states(model, rotating, initial, carrier_time_offset_ns=.071)
            self.assertLess(np.linalg.norm(lab['final']-result['final']), error)
            if envelope == 'square':
                split = dict(rotating, duration_ns=3.)
                first = propagate_states(model, split, initial, carrier_time_offset_ns=.071)
                second = propagate_states(model, split, first['final'], carrier_time_offset_ns=3.071)
                self.assertEqual(second['propagator_cache_hits'], 1)
                np.testing.assert_allclose(second['final'], result['final'], atol=1e-12)
                changed = deepcopy(split)
                changed['drives'][0]['phase_rad'] += .3
                self.assertEqual(propagate_states(model, changed, initial)['propagator_cache_hits'], 0)

    def test_flux_decay_across_windows_and_jobs(self):
        cell = self.cell
        cell['flux_lines'] = {'bias': {'transfer_Phi0_per_mA': {'c01': -.75}, 'tau_ns': .15,
            'settling_time_constants': 5., 'rise_fraction': .2,
            'poles': [{'weight': .6, 'tau_ns': .3}, {'weight': .4, 'tau_ns': 80.}]}}
        model = build_model(cell, (3, 3, 3))
        pulse = {'line': 'bias', 'shape': 'sampled', 'dt_ns': 1., 'samples_mA': [0., .09, .04, 0.]}
        initial = model.encoding[:, [0, 1]]
        def evolve(schedule):
            return dict(op='evolve', schedule=schedule)
        continuous = run_program(model, {'operations': [evolve(dict(duration_ns=11., flux=[pulse]))]}, process_inputs=initial)
        first = run_program(model, {'operations': [evolve(dict(duration_ns=4., flux=[pulse]))]}, process_inputs=initial)
        state = first['branches'][0].flux_line_state
        split = run_program(model, {'operations': [dict(op='wait', duration_ns=7.)], 'flux_line_state': state},
                            process_inputs=first['branches'][0].V)
        self.assertLess(state['values_Phi0'][1], 0)
        np.testing.assert_allclose(split['branches'][0].flux_line_state['values_Phi0'],
                                   np.asarray(state['values_Phi0'])*np.exp(-7./np.array([.3,80.])), atol=1e-14)
        np.testing.assert_allclose(split['branches'][0].V, continuous['branches'][0].V, atol=2e-9)
        windows = {'operations':[evolve(dict(duration_ns=1.5, flux=[pulse], pulse_window=True)),
                    evolve(dict(duration_ns=9.5, flux=[dict(pulse,start_ns=-1.5)], pulse_window=True))]}
        actual = run_program(model, windows, process_inputs=initial)['branches'][0]
        np.testing.assert_allclose(actual.V, continuous['branches'][0].V, atol=2e-9)
        np.testing.assert_allclose(actual.flux_line_state['values_Phi0'],
                                   continuous['branches'][0].flux_line_state['values_Phi0'], atol=1e-14)

    def test_public_checkpoint_restores_slow_poles_and_thread_budget(self):
        request = example_request()
        label = next(iter(request['device']['cell']['lines']))
        request['device']['cell']['lines'][label]['poles'] = [{'tau_ns': .5, 'weight': .7}, {'tau_ns': 200., 'weight': .3}]
        request.pop('schedule')
        request['measurement'] = None
        request['program'] = dict(operations=[dict(op='evolve', schedule=dict(duration_ns=10., flux=[
            dict(coupler=label, amplitude_Phi0=.03)])), dict(op='wait', duration_ns=2.)])
        request['resources']['numerical_threads'] = 2
        self.assertEqual(plan_request(request)['numerical_threads'], 2)
        self.assertEqual(plan_study(request)['numerical_threads_per_worker'], 2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full = run_request(request, root/'full')
            partial = run_request(request, root/'partial', stop_after_stages=1)
            resumed = run_request(request, root/'resumed', resume_from=root/'partial')
            self.assertEqual(full['status'], 'PASS')
            self.assertEqual(full['branch_metadata'], resumed['branch_metadata'])
            carried = partial['branch_metadata'][0]['flux_line_state']
            next_request = deepcopy(request)
            next_request['program'] = {'flux_line_state': carried, 'operations': [dict(op='wait',duration_ns=2.)]}
            next_job = run_request(next_request, root/'next')
            self.assertEqual(next_job['branch_metadata'][0]['flux_line_state'], full['branch_metadata'][0]['flux_line_state'])
