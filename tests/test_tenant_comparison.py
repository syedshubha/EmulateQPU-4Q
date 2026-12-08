from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from emulateqpu import run_request
from emulateqpu.cli import main
from emulateqpu.contracts import example_request
from emulateqpu.execution import run_study
from emulateqpu.io import atomic_json
from emulateqpu.tenant_comparison import compare_tenant_results


def circuit(phase, *, shots=None):
    req = example_request('small-pulse')
    req.pop('schedule')
    req['measurement'] = None
    req['observables'] = ['populations']
    req['program'] = {'tenant_registers': {
        'left': {'qubits': ['q0'], 'keys': [], 'reference_states': {'q0': {'theta_rad': math.pi/2, 'phase_rad': 0.}}},
        'right': {'qubits': ['q1'], 'keys': []}},
        'operations': [{'op': 'evolve', 'schedule': {'duration_ns': .5, 'drives': [
            {'mode': 'q0', 'amplitude_GHz': .1, 'frequency_GHz': 4.8, 'phase_rad': phase, 'envelope': 'square'}]}}]}
    if shots:
        req['shots'] = shots
    return req


class TenantComparison(TestCase):
    def test_completed_api_results_and_cli_without_propagation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root/'a', root/'b'
            x, y = [run_request(circuit(v), p) for p, v in ((a, .7), (b, -1.3))]
            with patch('emulateqpu.api._run_request', side_effect=AssertionError('unexpected run')):
                with redirect_stdout(StringIO()) as stdout:
                    self.assertEqual(main(['compare-tenant-results', str(a), str(b/'result.json')]), 0)
                report = json.loads(stdout.getvalue())
            change = report['tenants']['left']['q0']
            before, after = [r['summary']['tenant_states']['left']['qubits']['q0'] for r in (x, y)]
            self.assertAlmostEqual(change['leakage_change'], after['leakage_probability']-before['leakage_probability'])
            self.assertAlmostEqual(change['coherence_phase_change_rad'],
                                   math.remainder(after['phase_rad']-before['phase_rad'], 2*math.pi))
            self.assertAlmostEqual(change['fidelity_to_reference_change'],
                                   after['fidelity_to_reference']-before['fidelity_to_reference'])
            self.assertIsNone(report['tenants']['right']['q1']['fidelity_to_reference_change'])
            # In a synthetic archived pair, test the branch cut in the measured
            # phase and the undefined phase of an explicitly diagonal marginal.
            for record, path, phase in ((x, a, math.pi-.05), (y, b, -math.pi+.05)):
                q = record['summary']['tenant_states']['right']['qubits']['q1']
                q.update(p0=.5, p1=.5, leakage_probability=0., phase_rad=phase,
                         rho10_real=.5*math.cos(phase), rho10_imag=.5*math.sin(phase))
                atomic_json(path/'result.json', record)
            self.assertAlmostEqual(compare_tenant_results(a, b)['tenants']['right']['q1']['coherence_phase_change_rad'], .1)
            q.update(rho10_real=0., rho10_imag=0., phase_rad=None)
            atomic_json(b/'result.json', y)
            self.assertIsNone(compare_tenant_results(a, b)['tenants']['right']['q1']['coherence_phase_change_rad'])

    def test_checked_inputs_and_drift(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            req = circuit(.4, shots=2)
            req['drift'] = {'model': 'band_limited_1_over_f', 'scope': 'shot', 'frequency_band_Hz': [.1, 4],
                            'interval_s': .03, 'rms': {'drive_phase_rad': {'q0': .02}}}
            run_request(req, root/'baseline')
            copy = deepcopy(req)
            copy['program']['operations'][0]['schedule']['drives'][0]['amplitude_GHz'] *= 1.05
            result = run_request(copy, root/'comparison')
            self.assertEqual(compare_tenant_results(root/'baseline',root/'comparison')['shots'], 2)
            result['sampling']['drift'][0]['offsets']['drive_phase_rad']['q0'] += .03
            atomic_json(root/'comparison/result.json', result)
            with self.assertRaisesRegex(ValueError, 'drift histories'):
                compare_tenant_results(root/'baseline',root/'comparison')
            for name, message in [('seed','seeds'), ('clock','clocks'), ('reference','references')]:
                changed = deepcopy(req)
                if name == 'seed':
                    changed['seed'] += 1
                elif name == 'clock':
                    changed['program']['operations'][0]['schedule']['duration_ns'] += .1
                else:
                    changed['program']['tenant_registers']['left']['reference_states']['q0']['phase_rad'] = .1
                run_request(changed, root/name)
                with self.assertRaisesRegex(ValueError, message):
                    compare_tenant_results(root/'baseline',root/name)
            result['status'] = 'FAIL'
            atomic_json(root/'comparison/result.json', result)
            with self.assertRaisesRegex(ValueError, 'passing'):
                compare_tenant_results(root/'baseline',root/'comparison')

    def test_single_task_study_root_and_verified_artifacts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'study'
            report = run_study(circuit(0.), root)
            self.assertTrue(report['complete'])
            saved = root/'collection.json'
            saved.unlink()
            changes = compare_tenant_results(root, root)['tenants']['left']['q0']
            self.assertTrue(all(v == 0 for v in changes.values()))
            self.assertFalse(saved.exists())
            attempt = next(root.glob('tasks/*/attempt_*/output'))
            (attempt/'request.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'integrity'):
                compare_tenant_results(attempt, attempt)
