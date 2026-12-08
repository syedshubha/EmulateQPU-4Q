"""Single-carrier excitation-number rotating-wave propagation in the retained basis."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply


def _dressed_basis(model):
    from .evolve import _idle_spectral_blocks

    cache = getattr(model, '_rotating_basis', None)
    if cache is not None:
        return cache
    # Assign each exact eigenstate to its largest total-excitation sector.
    # This preserves the coupled idle spectrum and its correlated vacuum.
    count = model.basis.states.sum(axis=1)
    vectors = np.zeros(model.H.shape)
    energies = np.empty(len(count))
    excitation = np.empty(len(count), dtype=int)
    for rows, values, block in _idle_spectral_blocks(model):
        vectors[np.ix_(rows, rows)] = block
        energies[rows] = values
        sectors = np.unique(count[rows])
        weights = np.stack([np.sum(block[count[rows] == n]**2, axis=0) for n in sectors])
        excitation[rows] = sectors[weights.argmax(axis=0)]
    model._rotating_basis = vectors, energies, excitation
    return model._rotating_basis


def _raising_blocks(model, operators, vectors, excitation):
    # Cache one set of projected controls. Use content keys because a line's
    # coefficients can change with carrier frequency and model bindings.
    from .model import array_digest

    signature = {key: array_digest({'v': op.data, 'i': op.indices, 'p': op.indptr})
                 for key, op in operators.items()}
    previous = getattr(model, '_rotating_controls', None)
    if previous is not None and previous[0] == signature:
        return previous[1]
    raising = {}
    for key, op in operators.items():
        product = op @ vectors
        projected = np.zeros(model.H.shape)
        for n in np.unique(excitation):
            left = np.flatnonzero(excitation == n+1)
            right = np.flatnonzero(excitation == n)
            if len(left):
                projected[np.ix_(left, right)] = vectors[:, left].T @ product[:, right]
        raising[key] = csr_matrix(projected)
    model._rotating_controls = signature, raising
    return raising


def propagate_rotating(model, schedule, initial, times, t0, pulses, operators, rtol, atol):
    from .evolve import envelope_IQ, integration_boundaries

    frequency = schedule['drives'][0]['frequency_GHz']
    vectors, energies, excitation = _dressed_basis(model)
    base = diags(energies-frequency*excitation)
    raising = _raising_blocks(model, operators, vectors, excitation)
    lowering = {key: op.getH().tocsr() for key, op in raising.items()}
    edges = integration_boundaries(schedule)
    factor = -2j*np.pi
    clock_phase = lambda t: np.exp(factor*(frequency*(t+t0) % 1.)*excitation)[:, None]
    state = clock_phase(0.).conj()*(vectors.T @ initial)
    history = np.empty((len(times), *initial.shape), complex)
    history[0] = initial
    nfev = hits = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        active = [p for p in pulses if p[1]['start_ns'] < hi and p[1]['start_ns']+p[1]['duration_ns'] > lo]
        sample = np.flatnonzero((times > lo) & (times <= hi))
        endpoints = np.union1d(times[sample], [hi])

        def weights(t):
            values = {}
            for key, drive, amplitude, _ in active:
                i, q = envelope_IQ(drive, t)
                weight = .5*amplitude*(i+1j*q)*np.exp(-1j*drive['phase_rad'])
                values[key] = values.get(key, 0.)+weight
            return values

        if all(d['envelope'] == 'square' for _, d, _, _ in active):
            values = weights((hi+lo)/2)
            hamiltonian = base.astype(complex)
            for key, weight in values.items():
                hamiltonian += weight*raising[key] + weight.conjugate()*lowering[key]
            if schedule.get('cache_propagator'):
                # Cache only one spectral representation. Its key includes every
                # nonzero matrix element and the row structure of the generator.
                from .model import array_digest
                hamiltonian = hamiltonian.tocsr()
                key = array_digest({'data': hamiltonian.data, 'indices': hamiltonian.indices, 'indptr': hamiltonian.indptr})
                previous = getattr(model, '_rotating_propagator', None)
                if previous is None or previous[0] != key:
                    values, modes = eigh(hamiltonian.toarray(), check_finite=False)
                    model._rotating_propagator = key, values, modes
                else:
                    hits += 1
                    _, values, modes = previous
                coordinates = modes.conj().T @ state
                for j, t in enumerate(endpoints):
                    state = modes @ (np.exp(factor*(t-lo)*values)[:, None]*coordinates)
                    if j < len(sample):
                        history[sample[j]] = vectors @ (clock_phase(t)*state)
            else:
                generator = factor*hamiltonian
                trace = generator.diagonal().sum()
                left = lo
                for j, t in enumerate(endpoints):
                    step = t-left
                    state = expm_multiply(step*generator, state, traceA=step*trace)
                    if j < len(sample):
                        history[sample[j]] = vectors @ (clock_phase(t)*state)
                    left = t
        else:
            shape = state.shape
            def rhs(t, flat):
                x = flat.reshape(shape)
                y = (base@x).astype(complex)
                for key, weight in weights(t).items():
                    y += weight*(raising[key]@x) + weight.conjugate()*(lowering[key]@x)
                return (factor*y).ravel()
            sol = solve_ivp(rhs, (lo, hi), state.ravel(), method='DOP853', t_eval=endpoints, rtol=rtol, atol=atol)
            if not sol.success:
                raise RuntimeError(sol.message)
            nfev += sol.nfev
            for j, index in enumerate(sample):
                history[index] = vectors @ (clock_phase(times[index])*sol.y[:, j].reshape(shape))
            state = sol.y[:, -1].reshape(shape)
    return history, nfev, hits
