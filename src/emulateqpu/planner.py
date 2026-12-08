"""Conservative resource estimates before basis, operators or states are allocated."""
from __future__ import annotations
import json
import math
from typing import Any

from .contracts import CarrierWork, ExperimentPlan, aggregate_limit_bytes, resource_limits, validate_request
from .io import digest


def basis_dimension(dimensions, cap=None, exempt=()):
    """Exact coefficient sum using integer arithmetic, without enumerating states."""
    if cap is None: return math.prod(dimensions)
    if type(cap) is not int or cap < 0: raise ValueError('Nonnegative integer cap required')
    exempt=set(exempt); cap=min(cap,sum(d-1 for i,d in enumerate(dimensions) if i not in exempt))
    counts=[1]+[0]*cap; factor=1
    for i,d in enumerate(dimensions):
        if i in exempt: factor*=d; continue
        updated=[0]*(cap+1)
        for k,n in enumerate(counts):
            if n:
                for j in range(min(d,cap-k+1)): updated[k+j]+=n
        counts=updated
    return sum(counts)*factor


def _carrier_work(operations: list[dict[str, Any]], *, local_caps: bool = True) -> CarrierWork:
    """Estimate DOP853 work for one propagated block per driven stage."""
    import numpy as np
    from scipy.integrate import DOP853

    from ._engine.evolve import CARRIER_STEPS_PER_CYCLE, integration_boundaries

    work: CarrierWork = {
        'stages': [],
        'unconditional_rhs_evaluations_floor': 0,
        'conditional_rhs_evaluations_floor_if_all_run': 0,
    }
    for index, operation in enumerate(operations):
        kind = operation['op']
        if kind == 'evolve':
            schedule = operation['schedule']
        elif kind == 'measure':
            schedule = operation.get('concurrent')
        else:
            continue
        if schedule is None or not (schedule.get('drives') or schedule.get('flux')):
            continue
        if schedule.get('frame') == 'rotating_wave':
            continue
        duration = float(schedule['duration_ns'])
        carrier = max((float(pulse['frequency_GHz']) for pulse in schedule.get('drives', [])), default=0.)
        # The carrier-resolved chain engine caps steps at 1/(16*f). A floor
        # avoids an off-by-one overestimate when a product is near an integer.
        steps_per_ns = carrier * CARRIER_STEPS_PER_CYCLE
        edges = integration_boundaries(schedule)
        if local_caps and schedule.get('drives'):
            windows = _drive_windows(schedule)
            steps = 0
            for lo, hi in zip(edges[:-1], edges[1:]):
                active = [f for start, end, f in windows if start < hi and end > lo]
                local_carrier = max(active, default=0.)
                if active or schedule.get('flux'):
                    steps += max(1, math.floor((hi-lo)*local_carrier*CARRIER_STEPS_PER_CYCLE))
            steps = max(1, steps)
        else:
            segmented_steps = int(np.maximum(1, np.floor(np.diff(edges) * steps_per_ns)).sum())
            steps = max(segmented_steps, math.floor(duration * steps_per_ns))
        max_step = min(duration, 1 / steps_per_ns) if carrier > 0 else duration
        rhs = steps * DOP853.n_stages
        conditional = operation.get('condition') is not None
        work['stages'].append({
            'operation_index': index, 'operation': kind, 'conditional': conditional,
            'duration_ns': duration, 'max_carrier_GHz': carrier, 'max_step_ns': max_step,
            'accepted_steps_floor': steps, 'rhs_evaluations_floor': rhs,
        })
        if conditional:
            work['conditional_rhs_evaluations_floor_if_all_run'] += rhs
        else:
            work['unconditional_rhs_evaluations_floor'] += rhs
    return work


def _drive_operator_count(cell, schedule):
    distinct = set()
    for pulse in schedule.get('drives', ()):
        if 'line' in pulse:
            name = pulse['line']
            frequency = pulse['frequency_GHz'] if isinstance(cell['drive_lines'][name], dict) else None
            distinct.add((name, frequency))
    return sum(2 if frequency is not None else 1 for _, frequency in distinct)


def _drive_windows(schedule, cell=None):
    duration = schedule['duration_ns']
    windows = []
    for pulse in schedule.get('drives', []):
        if not pulse.get('amplitude_GHz', pulse.get('amplitude_uV')):
            continue
        if cell is not None and 'line' in pulse:
            from .line_response import drive_coefficients
            if not any(drive_coefficients(cell, pulse['line'], pulse['frequency_GHz'])):
                continue
        start = pulse.get('start_ns', 0.)
        windows.append((start, start+pulse.get('duration_ns', duration-start), pulse['frequency_GHz']))
    return windows


def _has_long_idle_edge(schedule, cell):
    from ._engine.evolve import MIN_IDLE_EDGE_NS

    if schedule is None or schedule.get('flux') or not schedule.get('drives'):
        return False
    last_end = 0.
    for start, end, _ in sorted(_drive_windows(schedule, cell)):
        if start-last_end >= MIN_IDLE_EDGE_NS:
            return True
        last_end = max(last_end, end)
    return schedule['duration_ns']-last_end >= MIN_IDLE_EDGE_NS


def plan_request(request: dict[str, Any], profile: dict[str, Any] | None = None,
                 workers: int = 1) -> ExperimentPlan:
    return _plan_validated_request(validate_request(request), profile=profile, workers=workers)


def _plan_validated_request(r: dict[str, Any], profile: dict[str, Any] | None = None,
                            workers: int = 1) -> ExperimentPlan:
    if type(workers) is not int or workers < 1:
        raise ValueError('Positive worker count required')
    budget, _ = resource_limits(r['resources'])
    aggregate_limit = aggregate_limit_bytes(profile)
    carrier_work = None
    if r['engine']=='cavity':
        from .cavity import plan_request as cp
        estimates = cp(r['cavity'])
        D = estimates['dimension']
        peak = estimates['estimated_memory_bytes']
        columns = 1
        branches = 1
        dims = estimates['local_dimensions']
        counts = {'data': 2, 'coupler': 1, 'cavity': 1}
    else:
        c=r['device']['cell']; m=r['model']; dims=m['dimensions']; labels=c['mode_labels']
        if math.prod(dims)>2**63-1: raise ValueError('Full-tensor basis codes exceed the supported signed 64-bit representation')
        exempt=[labels.index(q) for q in m.get('cap_exempt',[])]
        if len(exempt)!=len(set(exempt)) or any(c['mode_roles'][i]!='coupler' for i in exempt):
            raise ValueError('Cap exemptions must be unique coupler labels')
        D=basis_dimension(dims,m['excitation_cap'],exempt)
        counts={k:c['mode_roles'].count(k) for k in ('data','coupler')};counts['cavity']=0
        columns=len(r['initial']['labels']); enc_columns=len(m['encoding']['labels'])
        for b in m['encoding']['labels']:
            if m['excitation_cap'] is not None and sum(int(bit) for bit in b)>m['excitation_cap']:
                raise ValueError('Excitation cap excludes declared encoding '+b)
        operations=r['program']['operations'] if 'program' in r else [{'op':'evolve','schedule':r['schedule']}]
        if r.get('measurement') is not None: operations=[*operations,{'op':'measure',**r['measurement']}]
        readout = r.get('program', {}).get('readout_memory')
        coherent_readout = False
        trajectory_readout = readout is not None and readout.get('representation') == 'fock_trajectory'
        readout_columns = enc_columns
        photon_dimension = 1
        if readout is not None:
            from ._engine.readout_memory import COHERENT_DRESSED, MAX_JOINT_DIMENSION, spectator_sectors

            coherent_readout = readout.get('representation') == COHERENT_DRESSED
            if coherent_readout and 'spectator_gates' in readout:
                positions, sectors = spectator_sectors(c, m['encoding']['labels'], readout['spectator_gates']['qubits'],
                                                        m['excitation_cap'])
                readout_columns = len(set(sectors)) * 3 ** len(positions)
            elif not coherent_readout:
                photon_dimension = math.prod(pole['levels'] for pole in readout['poles'])
                joint_dimension = D*photon_dimension
                if not trajectory_readout and joint_dimension > MAX_JOINT_DIMENSION:
                    raise ValueError(f'Joint circuit and readout basis dimension {joint_dimension} exceeds {MAX_JOINT_DIMENSION}')
            counts['cavity'] = len(readout['poles'])
        branches=1; qnd_response_workspace=0
        for op in operations:
            if op.get('op')=='measure':
                inst=op.get('instrument',{})
                nq=len(op.get('qubits',[]))
                if inst.get('model')=='dispersive_qnd_heterodyne':
                    channels=inst.get('channels', [{'reads':q,'chi_MHz':{q:1.}} for q in op['qubits']])
                    affected=set(op['qubits'])
                    for ch in channels:
                        affected.update(ch.get('chi_MHz',{ch['reads']:1.}))
                        affected.update(ch.get('level_shifts_MHz',{}))
                    if affected-set(labels): raise ValueError('Unknown QND response mode label')
                    response_labels=math.prod(dims[labels.index(q)] for q in affected)
                    order=inst.get('response_order',32)
                    field_poles=[(ch['drive_frequency_GHz'],ch['field_pole']) for ch in channels if 'field_pole' in ch]
                    if field_poles:
                        from ._engine.measurement import readout_quadrature_chunks
                        from ._engine.program import measurement_interval_ns
                        duration=measurement_interval_ns(op)
                        drive=inst.get('drive_duration_ns',min(200.,duration))
                        quadrature=order*sum(readout_quadrature_chunks(duration,drive,order,field_poles))
                    else:
                        quadrature=order
                    response_bytes=256*response_labels**2+64*response_labels*len(channels)*quadrature
                    qnd_response_workspace+=response_bytes
                if 'shots' in r:
                    continue
                if inst.get('model','ideal_projective')=='ideal_projective':
                    branches*=math.prod(dims[labels.index(q)] for q in op['qubits']) if inst.get('resolution')=='all_levels' else 2**nq+1
                elif inst.get('model')=='dispersive_qnd_heterodyne' and inst.get('outcome','classified')=='classified':
                    branches*=2**nq
        maximum=r['resources'].get('max_branches',64)
        if branches>maximum: raise ValueError('Estimated branches exceed declared max_branches')
        if columns>r['resources'].get('max_columns',100000): raise ValueError('Input columns exceed declared limit')
        ec=c['EC_matrix_GHz']; pairs=sum(dims[i]*dims[j] for i in range(len(dims)) for j in range(i+1,len(dims)) if ec[i][j]!=0)
        nnz_bound=D*(1+pairs+2*sum(dims))
        operator=32*nnz_bound + 16*D*len(dims)
        state=16*D*columns
        encoding=16*D*enc_columns
        from emulateqpu._engine.model import DENSE_ENCODING_LIMIT
        dense_encoding=64*D*D if D<=DENSE_ENCODING_LIMIT and m['encoding']['kind']=='dressed' else 16*D*128
        noise = r.get('noise')
        trajectories = noise.get('trajectories', 1) if noise is not None and readout is None else 1
        factors=columns*trajectories;maximum_factors=factors
        for op in operations:
            if 'shots' not in r and op.get('op')=='measure' and op.get('instrument',{}).get('model')=='dispersive_qnd_heterodyne': factors*=D
            if op.get('op')=='reset':
                reset_kind=op.get('model')
                if reset_kind not in ('local_replacement','fixed_state_replacement'): raise ValueError('Unsupported reset model')
                if reset_kind=='local_replacement':
                    chosen=op.get('modes')
                    if not isinstance(chosen,list) or not chosen or len(set(chosen))!=len(chosen) or set(chosen)-set(labels): raise ValueError('Reset needs unique mode labels')
                    reset_dimension=math.prod(dims[labels.index(q)] for q in chosen)
                else: reset_dimension=D
                replacement=op.get('state');rank=1
                # Both accepted JSON forms can describe a mixed replacement:
                # a direct matrix, or its explicit real/imag representation.
                real=replacement.get('real') if isinstance(replacement,dict) else replacement
                if isinstance(real,list) and real and isinstance(real[0],list): rank=reset_dimension
                factors*=reset_dimension*rank
            maximum_factors=max(maximum_factors,factors)
        factor_bytes=16*D*maximum_factors+16*maximum_factors**2
        branch_state=branches*max(factor_bytes*4,state*4)
        readout_workspace=0
        if coherent_readout:
            coherent_payload=16*(readout_columns**2 + readout_columns*counts['cavity'])
            coherent_factors=maximum_factors*readout_columns
            coherent_branch=16*(D*coherent_factors + coherent_factors**2)
            # Materialization holds the temporary Kraus blocks and stacked
            # branch together. Checkpoints carry only the base plus kernel.
            readout_workspace=32*coherent_payload+3*branches*coherent_branch
            if 'spectator_gates' in readout:
                control_count=max((len((op.get('schedule', op.get('concurrent')) or {}).get('drives', ()))
                                   for op in operations), default=0)
                # Include the augmented eigenvectors, candidate storage for
                # their sparse assignment, and the projected controls.
                readout_workspace+=192*D*readout_columns+16*branches*control_count*readout_columns**2
        elif trajectory_readout:
            # Joint Hamiltonian, circuit controls, sparse loss operators, and exponential workspace.
            nnz_joint = photon_dimension*nnz_bound + joint_dimension*(8+2*counts['cavity']**2)
            jump_count = len(readout.get('transitions', [])) + len((r.get('noise') or {}).get('modes', {}))*3
            readout_workspace = 160*nnz_joint + joint_dimension*(512+64*jump_count)
            branch_state = max(branch_state, 4*16*(joint_dimension+photon_dimension**2))
        elif readout is not None:
            density_bytes=16*joint_dimension**2
            branch_state=max(branch_state, branches*4*density_bytes)
            readout_workspace=32*density_bytes
        schedules = [op.get('schedule', op.get('concurrent')) for op in operations if op.get('op') in ('evolve', 'measure')]
        can_idle = (any(op.get('op') == 'wait' or op.get('condition') is not None for op in operations)
                    or any(s is None or not (s.get('drives') or s.get('flux')) for s in schedules)
                    or (noise is None and any(_has_long_idle_edge(s, c) for s in schedules)))
        from ._engine.evolve import IDLE_KRYLOV_RANKS, LOW_ENERGY_IDLE_RANK
        from ._engine.noise import DENSE_NOISY_IDLE_LIMIT, LOW_ENERGY_NOISY_IDLE_RANK

        idle_spectral = 0
        idle_sparse = 0
        if can_idle and (readout is None or coherent_readout):
            if noise is None and D <= DENSE_ENCODING_LIMIT:
                idle_spectral = 32*D*D
            elif noise is not None and D <= DENSE_NOISY_IDLE_LIMIT:
                idle_spectral = 56*D*D
            else:
                # Include the cached Ritz vectors, Lanczos/Arnoldi basis,
                # residual products and factorization scratch in the peak.
                bytes_per_value, rank = ((8, LOW_ENERGY_IDLE_RANK) if noise is None
                                         else (16, LOW_ENERGY_NOISY_IDLE_RANK))
                idle_spectral = 6*bytes_per_value*D*min(rank, D)
                if noise is None:
                    # The small-tail correction builds one parity at a time
                    # while retaining the Ritz modes already built on the other.
                    largest_parity = (D+1)//2 if m['excitation_cap'] is None else D
                    krylov_rank = min(IDLE_KRYLOV_RANKS[-1], largest_parity)
                    cached_ritz = 8*D*min(rank, largest_parity)
                    krylov_peak = 16*(D+2*largest_parity)*krylov_rank+128*krylov_rank**2
                    idle_spectral = max(idle_spectral, cached_ritz+krylov_peak)
                    if m['encoding']['kind'] == 'dressed':
                        # Idle-specific refined eigenvectors and their merged basis.
                        idle_spectral += 24*D*enc_columns
                # The sparse idle sampler buffers at most nine times at once.
                idle_sparse = 16*D*columns*min(9, r['solver']['samples'])
        solver_history = 16*D*maximum_factors*branches*r['solver']['samples']
        noisy_operators = 0
        if noise is not None:
            lifetime_terms = sum(2*dims[labels.index(label)]+1 for label in noise.get('modes', {}))
            flux_terms = sum(2*dims[labels.index(label)]**2 for label in noise.get('flux_noise_Phi0_sqrt_ns', {}))
            noisy_operators = 32*D*(1+lifetime_terms+flux_terms)
            from ._engine.noise import DRESSED_NOISE_MODEL

            if noise.get('model', DRESSED_NOISE_MODEL) == DRESSED_NOISE_MODEL and noise.get('modes'):
                # Dense eigensystem, dipole transforms, jump and loss buffers.
                noisy_operators += D*D*(128+16*lifetime_terms)
                if readout is not None and not coherent_readout:
                    noisy_operators += 32*D*D*photon_dimension*(1+lifetime_terms)
        line_operators = 0
        if readout is None or coherent_readout:
            n_lines = max((_drive_operator_count(c, s) for s in schedules if s is not None), default=0)
            line_operators = 16*D*(sum(dims)+1)*n_lines
        rotating = [s for s in schedules if s and s.get('frame') == 'rotating_wave']
        if rotating and (noise is not None or readout is not None):
            raise ValueError('Rotating-wave propagation requires a closed circuit without readout memory')
        rotating_workspace = 0
        if rotating:
            controls = max(_drive_operator_count(c, s)+len({d['mode'] for d in s['drives'] if 'mode' in d})
                           for s in rotating)
            # A raising matrix has at most D^2/4 entries (even-to-odd pairs).
            # Count two sets during cache replacement, their adjoints, the dressed
            # bases, dense basis transformation scratch, and sparse exponential work.
            rotating_workspace = 5*operator + (88+12*controls)*D*D
            if any(s.get('cache_propagator') for s in rotating):
                # Previous spectrum and complex Hermitian LAPACK input/output buffers.
                rotating_workspace += 64*D*D
            if D > DENSE_ENCODING_LIMIT:
                # Large idle Krylov/Ritz caches can persist across a rotating stage.
                rotating_workspace += idle_spectral
        # Encoding and rotating-wave diagonalizations occupy different stages.
        workspace=(24*state+max(dense_encoding,idle_spectral,rotating_workspace)+branch_state+qnd_response_workspace
                   +solver_history+noisy_operators+readout_workspace+idle_sparse+line_operators)
        checkpoint_count=len(operations)+sum(op.get('condition') is not None for op in operations)
        request_json_bytes=len(json.dumps(r,allow_nan=False).encode())
        model_export=operator+encoding+8*D*(len(dims)+3)+24*sum(d*d for d in dims)
        checkpoint_payload=checkpoint_count*branch_state
        # Request/program/source metadata is repeated in each checkpoint. A
        # separate per-stage allowance covers growing traces and record logs;
        # this remains an estimate, not a filesystem quota guarantee.
        metadata_allowance=(checkpoint_count+3)*request_json_bytes+checkpoint_count*65536
        tenant_registers = r.get('program', {}).get('tenant_registers', {})
        if tenant_registers:
            metadata_allowance += branches*(1024 + 4*len(json.dumps(tenant_registers)))
        output=16*D*columns*r['solver']['samples']+branch_state+model_export+checkpoint_payload+metadata_allowance
        if coherent_readout:
            output+=branches*coherent_branch+(checkpoint_count+1)*coherent_payload
        if 'shots' in r:
            # Sequential shots retain compact records plus optional state payloads on disk.
            # No operation checkpoints or exact branch tree are stored in this mode.
            checkpoint_count = checkpoint_payload = 0
            event_size = sum(512 + 256*len(op.get('qubits', ())) + 16*len(json.dumps(op.get('key', '')))
                             for op in operations if op['op'] == 'measure')
            if tenant_registers:
                # Also retain the local marginals, IQ, and shot-aligned empty rows.
                event_size = 2*event_size + 256*len(tenant_registers)
            if r.get('drift', {}).get('scope') == 'shot':
                event_size += 8192 + 4*request_json_bytes
            region_size = len(json.dumps(r.get('program', {}).get('regions', {})))
            event_size += sum(8192 + 256*len(dims)**2 + 128*enc_columns + 8*region_size
                              + 4*len(json.dumps(op.get('label', '')))
                              for op in operations if op['op'] == 'observe')
            if readout:
                event_size += 512 + 8*len(json.dumps(readout))
            from ._engine.flux_memory import inventory
            event_size += 64*len(inventory(c))
            metadata_allowance = 65536 + 8*request_json_bytes + r['shots']*(event_size+1024)
            shot_state_bytes = (factor_bytes if readout is None else
                                16*(D*readout_columns + readout_columns**2) if coherent_readout else 16*(2*D**2))
            if trajectory_readout:
                shot_state_bytes = 16*(joint_dimension + photon_dimension**2)
            output = model_export + metadata_allowance
            if 'states' in r['observables']:
                output += r['shots']*(shot_state_bytes+2048)
        peak=128*1024**2+operator+encoding+state+workspace+(metadata_allowance*4 if 'shots' in r else output)
        if r.get('drift', {}).get('scope') == 'shot':
            # The nominal export stays live while the next realization is built.
            peak += 2*(operator+encoding+noisy_operators+qnd_response_workspace+readout_workspace)

        estimates={'state_block_bytes':state,'encoding_bytes':encoding,'operators_bytes':operator,
                   'solver_workspace_bytes':workspace,'qnd_response_workspace_bytes':qnd_response_workspace,'output_bytes':output,
                   'dense_density_bytes':16*D*D,'dense_process_bytes':16*D**4,
                   'model_export_bytes':model_export,'checkpoint_count_upper_bound':checkpoint_count,
                   'checkpoint_payload_bytes':checkpoint_payload,'metadata_output_allowance_bytes':metadata_allowance,
                   'branch_factor_columns_upper_bound':maximum_factors,'operator_nnz_upper_estimate':nnz_bound,
                   'idle_spectral_workspace_bytes':idle_spectral,'idle_sparse_workspace_bytes':idle_sparse,
                   'propagated_samples_workspace_bytes':solver_history,
                   'compiled_drive_operator_bytes':line_operators,'rotating_workspace_bytes':rotating_workspace,
                   'trajectory_replicates':trajectories,'bath_operators_bytes':noisy_operators,'saved_samples':r['solver']['samples']}
        if 'shots' in r:
            estimates['shots'] = r['shots']
            estimates['shot_state_bytes'] = shot_state_bytes
        if coherent_readout:
            estimates.update(readout_dressed_states=readout_columns, readout_workspace_bytes=readout_workspace)
        elif readout is not None:
            estimates.update(readout_joint_dimension=joint_dimension, readout_photon_dimension=photon_dimension,
                             readout_workspace_bytes=readout_workspace)
        if output>r['resources'].get('max_output_mb',1024)*1024**2: raise ValueError('Output estimate exceeds budget')
        carrier_work = _carrier_work(operations, local_caps=noise is None and (readout is None or coherent_readout))
    per=int(peak);aggregate=workers*per
    if per>budget: raise ValueError(f'Preallocation rejection: estimated {per} bytes exceeds {budget} byte worker budget')
    if aggregate_limit is not None and aggregate > aggregate_limit:
        raise ValueError('Aggregate worker memory exceeds profile budget')
    return {'schema':'emulateqpu.plan.v1','request_sha256':digest(r),'engine':r['engine'],
            'dimension':int(D),'local_dimensions':dims,'mode_counts':counts,
            'state_columns':columns,'branches_upper_bound':branches,'workers':workers,'numerical_threads':r['resources']['numerical_threads'],
            'estimated_peak_memory_bytes':per,'per_worker_memory_bytes':per,'aggregate_memory_bytes':aggregate,
            'wall_time_s':r['resources']['wall_time_s'],'memory_budget_bytes':budget,'estimates':estimates,
            'carrier_work':carrier_work,
            'qualification':'Conservative implementation estimates; no measured speed or physical accuracy claim'}
