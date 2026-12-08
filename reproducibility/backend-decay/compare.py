"""Replay archived idle-decay measurements against independent calibrated transmons."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from emulateqpu import run_request
from emulateqpu.backend_calibration import import_backend_calibration
from emulateqpu.contracts import example_request
from emulateqpu.io import atomic_json, file_hash, read_json


def compare(archive, output, trajectories):
    metadata = read_json(archive/'job'/'metadata.json')
    rows = metadata['records']
    references = {row['prepared']: row['name'] for row in rows if row['kind'] == 'reference'}
    delays = sorted((row['tau_us'], row['name']) for row in rows if row['kind'] == 'T1')
    if set(references) != {0, 1} or not delays:
        raise ValueError('Expected one prepared-zero and one prepared-one reference and labelled T1 waits')
    snapshot = read_json(archive/'calibration_snapshot.json')
    output.mkdir(parents=True, exist_ok=False)
    request = example_request()
    cell = request['device']['cell']
    cell.update(mode_labels=['q0'], mode_roles=['data'], EC_matrix_GHz=[[.25]], EJ_idle_GHz=[14.],
                idle_flux_Phi0=[0.], lines={}, provenance={'kind': 'single isolated transmon for decay replay'},
                assumptions={})
    request['device'].update(topology=[], geometry=None)
    request['model'].update(dimensions=[3], excitation_cap=None, encoding={'kind': 'dressed', 'labels': ['0','1']})
    request.update(initial={'kind': 'encoding', 'labels': ['1']}, measurement=None, schedule={'duration_ns': 0.})
    request['observables'] = ['populations']
    request['resources']['max_output_mb'] = 256
    inputs = ['calibration_snapshot.json', 'job/metadata.json', 'job/shots.npz']
    report = {'backend': metadata['backend'], 'inputs_sha256': {k: file_hash(archive/k) for k in inputs},
              'noise_trajectories_per_delay': trajectories, 'qubits': {},
              'comparison': 'Predicted raw P(1) uses the measured zero and one reference endpoints. Delayed shots are held out.'}
    with np.load(archive/'job'/'shots.npz', allow_pickle=False) as shots:
        for bit, qubit in enumerate(metadata['qubits']):
            def raw(key):
                values = shots[key]
                if values.ndim != 1 or len(values) != metadata['shots_per_circuit']:
                    raise ValueError('Raw shot count differs from metadata')
                return float(np.mean((values >> bit) & 1))

            zero, one = (raw(references[level]) for level in (0, 1))
            if one <= zero:
                raise ValueError('Prepared-one and prepared-zero references are unresolved')
            fitted = import_backend_calibration(request, snapshot, {'q0': qubit})
            fitted['noise']['trajectories'] = trajectories
            t1 = fitted['noise']['modes']['q0']['T1_ns']
            curve = []
            for index, (delay, key) in enumerate(delays):
                trial = deepcopy(fitted)
                trial['schedule'] = {'duration_ns': delay*1000.}
                trial['seed'] = 1729+index
                result = run_request(trial, output/f'q{qubit}-delay-{index}')
                if result['status'] != 'PASS' or not result['complete']:
                    raise RuntimeError(f'Incomplete numerical replay for qubit {qubit} at {delay} us')
                survival = result['summary']['bare_level_populations']['q0'][1]
                raw_pred = zero+(one-zero)*survival
                observed = raw(key)
                curve.append({'delay_us': delay, 'shots': len(shots[key]), 'observed_raw_p1': observed,
                              'observed_retention': (observed-zero)/(one-zero),
                              'simulated_retention': survival, 'expected_retention': float(np.exp(-delay*1000/t1)),
                              'predicted_raw_p1': raw_pred, 'residual_raw_p1': observed-raw_pred})
            report['qubits'][str(qubit)] = {'T1_us': t1*.001, 'raw_p1_prepared_zero': zero,
                                            'raw_p1_prepared_one': one, 'curve': curve}
    atomic_json(output/'comparison.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--trajectories', type=int, default=256)
    args = parser.parse_args()
    compare(args.archive, args.output, args.trajectories)
