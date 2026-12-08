"""Replay a single-frequency, closed-circuit gate-demo comparison on one CPU thread."""
import argparse
import json
import os
import platform

if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[variable] = '1'


import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from emulateqpu.gate_demo import gate_demo_request
from emulateqpu._engine.model import build_model
from emulateqpu._engine.evolve import propagate_states


def compare(microsecond_reference=False):
    config = gate_demo_request()
    cell = config['device']['cell']
    labels = config['model']['encoding']['labels']
    options = {'rtol': 1e-8, 'atol': 1e-10}
    pulse = {'mode': 'q0', 'amplitude_GHz': .005, 'frequency_GHz': 4.81, 'envelope': 'square'}
    model = build_model(cell, (3,)*7, encoding_labels=labels)
    records = []
    windows = ((10., 1, True), (50., 1, True), (50., 16, True), (1000., 16, False))
    if microsecond_reference:
        windows = ((10., 1, False), (1000., 16, True))
    for duration, columns, reference in windows:
        initial = model.encoding[:, :columns]
        schedule = {'duration_ns': duration, 'drives': [pulse]}
        results = {}
        if reference:
            lab = propagate_states(model, schedule, initial, **options)
            results['lab_seconds'] = lab['elapsed_s']
        rotating = propagate_states(model, {**schedule, 'frame': 'rotating_wave', 'cache_propagator': True},
                                    initial, **options)
        results.update(duration_ns=duration, inputs=columns, rotating_seconds=rotating['elapsed_s'],
                       cache_hits=rotating['propagator_cache_hits'], gram_error=rotating['norm_error'])
        if reference:
            exact, approximate = lab['final'], rotating['final']
            products = np.sum(exact.conj()*approximate, axis=0)
            norms = np.sum(abs(exact)**2, axis=0)*np.sum(abs(approximate)**2, axis=0)
            losses = np.maximum(0., 1.-abs(products)**2/norms)
            errors = np.linalg.norm(exact-approximate, axis=0)
            results['per_input'] = {
                label: {'state_l2_error': float(error), 'normalized_overlap_loss': float(loss)}
                for label, error, loss in zip(labels[:columns], errors, losses, strict=True)}
            results['max_state_l2_error'] = float(errors.max())
            results['max_state_l2_error_input'] = labels[int(errors.argmax())]
            results['max_normalized_overlap_loss'] = float(losses.max())
            results['max_normalized_overlap_loss_input'] = labels[int(losses.argmax())]
        records.append(results)
    return dict(model=model.identity(), retained_states=model.basis.dimension, pulse=pulse, solver=options,
                numerical_threads=1, machine=platform.machine(), platform=platform.platform(),
                numpy_version=np.__version__, scipy_version=scipy.__version__, records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--microsecond-reference', action='store_true',
                        help='Warm the rotating solver, then compare all 16 inputs against 1 µs in the lab frame.')
    args = parser.parse_args()
    with threadpool_limits(1):
        print(json.dumps(compare(args.microsecond_reference), indent=2))
