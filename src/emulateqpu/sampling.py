"""Finite shots from one physical input, with one conditional history per shot."""
from collections import Counter
from contextlib import nullcontext
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from ._engine.energy import EnergyTerms
from ._engine.model import build_model
from ._engine.program import compile_program, encoding_labels, run_program
from ._resources import WallTimeLimitError
from .io import digest, file_hash


def run_sampled_request(request, out, nominal_model, plan, deadline):
    from .api import _program, source_identity

    started = monotonic()
    counts = {}
    records, iq, observations, realizations, readout = [], [], [], [], []
    dimension = nominal_model.basis.dimension
    diagonal_sum = np.zeros(dimension)
    survival_sum = 0.
    maximum_balance_error = maximum_evolution_error = 0.
    line_states = []
    joint_counts = Counter()
    registers = request.get('program', {}).get('tenant_registers')
    coherences = Counter()
    readout_steps = 0
    maximum_readout_step = 0.
    boundary_populations = {}
    model = nominal_model
    model_cell = request['device']['cell']
    per_shot_drift = request.get('drift', {}).get('scope') == 'shot'
    payloads = ['request.json', 'plan.json', 'model.json', 'model.npz']
    if 'states' in request['observables']:
        payloads.append('shot_states.npz')
        archive = ZipFile(out/'shot_states.npz', 'x', compression=ZIP_DEFLATED, allowZip64=True)
    else:
        archive = nullcontext(None)

    with archive as states:
        for index in range(request['shots']):
            if monotonic() >= deadline:
                raise WallTimeLimitError(f'Finite-shot wall budget reached before shot {index}')
            r = request
            if per_shot_drift:
                from .drift import realize_drift
                r, realization = realize_drift(request, index=index)
                if r['device']['cell'] != model_cell:
                    model_cell = r['device']['cell']
                    spec = r['model']
                    model = build_model(r['device']['cell'], tuple(spec['dimensions']), spec['excitation_cap'],
                                        cap_exempt=tuple(spec.get('cap_exempt', [])), encoding_method='auto',
                                        encoding_labels=spec['encoding']['labels'], encoding_kind=spec['encoding']['kind'])
                realizations.append({**realization, 'model_sha256': digest(model.identity())})
            if not index or per_shot_drift:
                program = _program(r)
                compiled = compile_program(model, program, sampled=True)
                energies = EnergyTerms(model)
                column = encoding_labels(model).index(r['initial']['labels'][0])
                readout_spec = program.get('readout_memory', {})
                trajectory_backend = None
                if readout_spec.get('representation') == 'fock_trajectory':
                    from ._engine.readout_memory import build_readout_memory
                    trajectory_backend = build_readout_memory(model, readout_spec, r.get('noise'))
            result = run_program(model, program, energies=energies, process_inputs=model.encoding[:, [column]],
                                 compiled=compiled, shot_index=index, noise=r.get('noise'), noise_seed=r.get('seed', 0),
                                 trajectory_backend=trajectory_backend)
            branch, = result['branches']
            if registers:
                from .tenant_observables import local_coherences
                coherences.update(local_coherences(model, branch, registers))
            # Internal unconditional and continuous-only keys drive program timing.
            # Only digitized outcomes are included in public count registers.
            record = {key: value for key, value in branch.record.items() if value not in ('unrecorded', 'record')}
            records.append(record)
            if record:
                joint_counts[tuple(record.items())] += 1
            if branch.flux_line_state is not None:
                line_states.append(branch.flux_line_state)
            points = {}
            for key, value in record.items():
                counts.setdefault(key, Counter())[value] += 1
            for event in result['trace']:
                for evidence in event.get('instrument', []):
                    if 'record' in evidence:
                        points[event['measurement_key']] = evidence['record']
                for evolution in event.get('evolution', []):
                    if evolution.get('engine') == 'finite Fock heterodyne trajectory':
                        readout_steps += evolution['steps']
                        maximum_readout_step = max(maximum_readout_step, evolution['max_step_used_ns'])
                        for pole, population in evolution['max_sampled_top_level_probability'].items():
                            boundary_populations[pole] = max(boundary_populations.get(pole, 0.), population)
                    error = evolution.get('norm_error', 0.)
                    if not np.isfinite(error):
                        raise RuntimeError(f'Nonfinite propagation norm error in shot {index}')
                    maximum_evolution_error = max(maximum_evolution_error, error)
            iq.append(points)
            if result['observations']:
                observations.append(result['observations'])
            if 'readout_photons' in result:
                readout.append(result['readout_photons'][0])
            if not np.isfinite(result['probability_balance_error']):
                raise RuntimeError(f'Nonfinite probability balance in shot {index}')
            maximum_balance_error = max(maximum_balance_error, result['probability_balance_error'])
            diagonal_sum += branch.diagonal()
            projection = model.encoding.conj().T @ branch.V
            survival_sum += np.trace(branch.W @ (projection.conj().T @ projection)).real
            if states is not None:
                for name in ('V', 'W', 'frame'):
                    with states.open(f'shot_{index}_{name}.npy', 'w', force_zip64=True) as handle:
                        np.lib.format.write_array(handle, getattr(branch, name), allow_pickle=False)
            if monotonic() >= deadline:
                raise WallTimeLimitError(f'Finite-shot wall budget reached after shot {index+1}')

    shots = request['shots']
    labels = model.cell['mode_labels']
    diagonal = diagonal_sum/shots
    marginals = {label: np.bincount(model.basis.states[:, i], weights=diagonal, minlength=model.basis.dims[i]).tolist()
                 for i, label in enumerate(labels)}
    higher = np.any(model.basis.states[:, model.data_modes] >= 2, axis=1)
    full = request['model']['encoding']['kind'] == 'dressed' and model.encoding.shape[1] == 2**len(model.data_modes)
    sampling = dict(shots=shots, seed=request.get('seed', 0), counts=counts, records=records, iq=iq)
    sampling['joint_counts'] = [{'record': dict(row), 'count': n} for row, n in joint_counts.items()]
    if line_states:
        sampling['final_flux_line_states'] = line_states
    if 'shot_states.npz' in payloads:
        sampling['state_payload'] = 'shot_states.npz'
    if realizations:
        sampling['drift'] = realizations
    if readout:
        sampling['final_readout_photons'] = readout
    if readout_spec.get('representation') == 'fock_trajectory':
        sampling['readout_solver'] = dict(
            representation='fock_trajectory', integrator='midpoint Hamiltonian split and normalized Itô diffusion',
            requested_step_ns=readout_spec.get('step_ns', .02), largest_step_used_ns=maximum_readout_step,
            total_steps=readout_steps, max_sampled_top_level_probability=boundary_populations,
            scope='Norm checks reflect trajectory normalization. Timestep, photon cutoff and sampling convergence require independent checks.')
    sampling['rng_policy'] = 'NumPy SeedSequence streams indexed by request seed, shot, stage, and instrument or bath.'
    if observations:
        sampling['observations'] = observations
    tenant_summary = {}
    if registers:
        from .tenant_observables import tenant_states
        summed_populations = {q: np.asarray(values)*shots for q, values in marginals.items()}
        tenant_summary['tenant_states'] = tenant_states(registers, summed_populations, coherences, shots)
    return dict(schema='emulateqpu.result.v1', status='PASS' if max(maximum_evolution_error, maximum_balance_error)<1e-7 else 'FAIL',
                complete=True, request_sha256=plan['request_sha256'], source_identity=source_identity(),
                model_identity=nominal_model.identity(), backend='chain-scipy-finite-shots',
                scientific_qualification=dict(numerical_convergence=False, physical_validation=False),
                duration_ns=result['duration_ns'], scheduled_duration_ns=result['scheduled_duration_ns'],
                summary=dict(**tenant_summary, bare_level_populations=marginals, selected_encoding_survival=survival_sum/shots,
                             mean_bare_data_higher_level_population=float(diagonal[higher].sum()),
                             mean_dressed_computational_leakage=1-survival_sum/shots if full else None),
                checks=dict(maximum_probability_balance_error=maximum_balance_error,
                            maximum_propagation_norm_error=maximum_evolution_error,
                            probability_balance_tolerance=1e-7, propagation_norm_tolerance=1e-7),
                timing=dict(wall_time_s=monotonic()-started), sampling=sampling,
                payload_sha256={name:file_hash(out/name) for name in payloads})
