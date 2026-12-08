from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from emulateqpu import run_request
from emulateqpu._engine.evolve import envelope_IQ
from emulateqpu.cli import main
from emulateqpu.gates import compile_gates
from emulateqpu.io import atomic_json, read_json
from emulateqpu.tenants import compile_tenants
from test_tenants import setup_small


def _qnd(q='q0', duration=.2):
    return dict(gate='measure', qubits=[q], destination='m', instrument={
        'model':'dispersive_qnd_heterodyne', 'duration_ns':duration,
        'classifier':{'0':{'angle_rad':.3, 'threshold':.15}}})


class CompiledReadoutTests(unittest.TestCase):
    def test_acquisition_advances_local_clock_and_frames(self):
        template, library = setup_small()
        sx = dict(gate='sx', qubits=['q0'])
        measured = compile_gates(template, library, [sx, _qnd(), sx], initial_bits='00')
        delayed = compile_gates(template, library, [sx, dict(gate='delay',duration_ns=.2), sx], initial_bits='00')
        m_ops = measured['program']['operations']
        d_ops = delayed['program']['operations']
        self.assertEqual(m_ops[1]['instrument'], _qnd()['instrument'])
        self.assertEqual(m_ops[2:], d_ops[2:])

    def test_public_tenant_compiler_retains_peer_drag_and_routes_receiver_iq(self):
        template, library = setup_small()
        sx = dict(gate='sx', qubits=['q1'])
        delay = dict(gate='delay', duration_ns=.15)
        tenants = {'sensor':{'qubits':['q0'], 'instructions':[delay, _qnd()]},
                   'logic':{'qubits':['q1'], 'instructions':[sx, _qnd('q1')]}}
        template['initial']['labels'] = ['00']
        template['metrics'] = None
        with TemporaryDirectory() as d:
            root = Path(d)
            for name, value in (('circuits',{'tenants':tenants}),('device',template),('lib',library)):
                atomic_json(root/(name+'.json'),value)
            with redirect_stdout(StringIO()):
                self.assertEqual(main(['gates','compile',str(root/'circuits.json'),'--format','tenants','--shots','8',
                                       '--template',str(root/'device.json'),'--calibrations',str(root/'lib.json'),
                                       '--output',str(root/'request.json')]),0)
            r = read_json(root/'request.json')
            own = compile_gates(template, library, [sx], initial_bits='00')
            original = own['program']['operations'][0]['schedule']['drives'][0]
            operations = r['program']['operations']
            event = operations[1]
            self.assertEqual(event['key'], 'sensor/bits:m')
            pulse, = event['concurrent']['drives']
            self.assertAlmostEqual(pulse['start_ns'], -.15)
            self.assertEqual(pulse['phase_rad'], original['phase_rad'])
            # Compare normalized envelopes at matching absolute times including the quadrature.
            for t in (.001,.05,.15,.199):
                a = dict(original, start_ns=0., sigma_ns=.15)
                b = dict(pulse, sigma_ns=.15)
                np.testing.assert_allclose(envelope_IQ(a, t+.15), envelope_IQ(b, t), atol=1e-14)
            result = run_request(r, root/'result')
            self.assertEqual(result['status'], 'PASS')
            self.assertAlmostEqual(result['duration_ns'], .8)
            for group in result['summary']['tenant_measurements'].values():
                for record, points in zip(group['records'], group['iq'], strict=True):
                    z = complex(points['bits:m']['real'][0],points['bits:m']['imag'][0])
                    self.assertEqual(record, {'bits:m':str(int((np.exp(-.3j)*z).real>.15))})

    def test_window_can_contain_peer_microwave_gate_boundaries(self):
        template, library = setup_small()
        sx = dict(gate='sx', qubits=['q1'])
        request = compile_tenants(template, library, {
            'a':{'qubits':['q0'], 'instructions':[_qnd(duration=1.4)]},
            'b':{'qubits':['q1'], 'instructions':[sx, sx]}})
        event = request['program']['operations'][0]
        pulses = event['concurrent']['drives']
        self.assertEqual([pulse['start_ns'] for pulse in pulses], [0., .6])
        expected = compile_gates(template, library, [sx,sx], initial_bits='00')['program']['operations']
        self.assertEqual([pulse['phase_rad'] for pulse in pulses],
                         [op['schedule']['drives'][0]['phase_rad'] for op in expected if op['op']=='evolve'])

    def test_overlapping_receivers_and_embedded_peer_projector_are_rejected(self):
        template, library = setup_small()
        circuits = {'a':{'qubits':['q0'], 'instructions':[_qnd()]},'b':{'qubits':['q1'],'instructions':[_qnd('q1')]}}
        with self.assertRaisesRegex(ValueError, 'Overlapping timed'):
            compile_tenants(template, library, circuits)
        circuits['b']['instructions'] = [dict(gate='delay',duration_ns=.1), dict(gate='measure',qubits=['q1'],destination='m')]
        with self.assertRaisesRegex(ValueError, 'inside a timed'):
            compile_tenants(template, library, circuits)

    def test_compiled_trajectory_retains_program_resonators(self):
        template, library = setup_small()
        del template['schedule']
        template['shots'] = 2
        template['initial']['labels'] = ['00']
        template['metrics'] = None
        spec = dict(representation='fock_trajectory',
                    poles=[dict(name='r0', levels=2, energy_decay_per_ns=.12, frequency_GHz=6.)])
        template['program'] = {'readout_memory':spec, 'operations':[{'op':'wait','duration_ns':0.}]}
        op = _qnd()
        op['instrument'] = dict(model='persistent_dispersive', duration_ns=.5, outcome='classified',
                                receiver={'port':'r0'}, drives=[dict(resonator='r0',frequency_GHz=6.,
                                                                    amplitude_sqrt_photons_per_ns=.12)])
        r = compile_tenants(template, library, {'sensor':dict(qubits=['q0'],instructions=[op]),
                           'peer':dict(qubits=['q1'],instructions=[dict(gate='sx',qubits=['q1'])])})
        self.assertEqual(r['program']['readout_memory'], spec)
        with TemporaryDirectory() as d:
            result = run_request(r, Path(d)/'s')
        self.assertEqual(result['status'], 'PASS')
        self.assertTrue(all(x['r0']['mean_photons']>0. for x in result['sampling']['final_readout_photons']))
        self.assertTrue(all('bits:m' in x for x in result['summary']['tenant_measurements']['sensor']['iq']))
