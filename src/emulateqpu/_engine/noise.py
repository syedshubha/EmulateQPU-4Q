"""Explicit dressed and local Markov baths for the finite chain's quantum trajectories."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import pi, sin
from warnings import catch_warnings, simplefilter

import numpy as np
from scipy.integrate import DOP853
from scipy.linalg import LinAlgWarning, cho_factor, cho_solve, eig, eigh, eigvalsh, get_lapack_funcs, lu_factor, lu_solve
from scipy.optimize import brentq
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigs, expm_multiply

from .model import _real
from .propagate import _real_spmm

NOISE_MODEL = 'local_markov_trajectories'
DRESSED_NOISE_MODEL = 'dressed_markov_trajectories'
DENSE_NOISY_IDLE_LIMIT = 2400
DENSE_NOISY_IDLE_BLOCK_LIMIT = 1200
LOW_ENERGY_NOISY_IDLE_RANK = 64  # per parity block
MIN_NOISY_SPECTRAL_DURATION_NS = 5.


def validate_noise(cell, spec):
    """Validate labels and rate semantics without allocating a retained basis."""
    if spec is None:
        return
    if not isinstance(spec, dict) or set(spec)-{'model', 'trajectories', 'modes', 'flux_noise_Phi0_sqrt_ns'}:
        raise ValueError('Unknown chain noise fields')
    if spec.get('model', DRESSED_NOISE_MODEL) not in (NOISE_MODEL, DRESSED_NOISE_MODEL):
        raise ValueError('Unknown chain noise model')
    count = spec.get('trajectories', 1)
    if type(count) is not int or not 1 <= count <= 1024:
        raise ValueError('Noise trajectories must be an integer from 1 to 1024')
    modes = spec.get('modes', {})
    flux = spec.get('flux_noise_Phi0_sqrt_ns', {})
    labels = cell['mode_labels']
    couplers = {label for label, role in zip(labels, cell['mode_roles']) if role == 'coupler'}
    if not isinstance(modes, dict) or set(modes)-set(labels):
        raise ValueError('Noise modes must name declared circuit modes')
    if not isinstance(flux, dict) or set(flux)-couplers:
        raise ValueError('Flux noise must name declared tunable couplers')
    if not modes and not flux:
        raise ValueError('Declare at least one mode bath or flux-noise amplitude')
    for label, amplitude in flux.items():
        _real(amplitude, f'{label} white flux noise amplitude', 0., 1.)
    for label, fields in modes.items():
        allowed = {'T1_ns', 'T2_ns', 'thermal_excited_population', 'two_level_defects'}
        if not isinstance(fields, dict) or not fields or set(fields)-allowed:
            raise ValueError(f'Invalid noise parameters for {label}')
        t1 = _real(fields['T1_ns'], f'{label} T1', 1e-9) if 'T1_ns' in fields else None
        if 'T2_ns' in fields:
            t2 = _real(fields['T2_ns'], f'{label} T2', 1e-9)
            if t1 is not None and t2 > 2.*t1:
                raise ValueError(f'{label} T2 must be at most 2*T1')
        if 'thermal_excited_population' in fields:
            population = _real(fields['thermal_excited_population'], f'{label} thermal population', 0., .5)
            if population == .5 or t1 is None:
                raise ValueError('Thermal population must be below 0.5 and requires T1_ns')
        defects = fields.get('two_level_defects', [])
        if not isinstance(defects, list) or len(defects) > 32:
            raise ValueError(f'{label} permits at most 32 declared two-level defects')
        for defect in defects:
            if not isinstance(defect, dict) or set(defect) != {'frequency_GHz', 'coupling_MHz', 'linewidth_MHz'}:
                raise ValueError('A two-level defect needs frequency_GHz, coupling_MHz and linewidth_MHz')
            _real(defect['frequency_GHz'], 'defect frequency', 1e-9, 1000.)
            linewidth = _real(defect['linewidth_MHz'], 'defect linewidth', 1e-9, 1e6)
            _real(defect['coupling_MHz'], 'weak defect coupling', 1e-9, linewidth/4.)
        if t1 is None and 'T2_ns' not in fields and not defects:
            raise ValueError(f'{label} noise requires a lifetime, coherence time or two-level defect')


@dataclass
class Jump:
    name: str
    operator: csr_matrix
    flux_mode: int | None = None


@dataclass
class Bath:
    channels: list[Jump]
    static_loss: csr_matrix
    flux_losses: tuple[tuple[int, csr_matrix], ...]
    idle_cache: tuple | None = field(default=None, init=False, repr=False)


def _transition(model, mode, src_level, dst_level, rate):
    """Projected |dst><src| with identity on unresolved spectator levels."""
    basis = model.basis
    src = np.flatnonzero(basis.states[:, mode] == src_level)
    dst = basis.lookup(basis.codes[src]+(dst_level-src_level)*basis.strides[mode])
    keep = dst >= 0
    n = basis.dimension
    return csr_matrix((np.full(keep.sum(), np.sqrt(rate)), (dst[keep], src[keep])), shape=(n, n))


def _defect_rate(frequency, defects):
    """Weak-coupling, Lorentzian relaxation from eliminated lossy defects."""
    total = 0.
    for defect in defects:
        detuning = 2.*pi*(frequency-defect['frequency_GHz'])
        g = 2.*pi*defect['coupling_MHz']/1000.
        width = 2.*pi*defect['linewidth_MHz']/1000.
        total += g*g*width/(detuning**2+.25*width*width)
    return total


class _DressedSpectrum:
    """Resolve the stationary Hamiltonian within each exact parity sector."""

    def __init__(self, model):
        self.blocks = []
        for parity in (0, 1):
            rows = np.flatnonzero(model.basis.parity == parity)
            H = model.H[rows][:, rows]
            energies, vectors = eigh(H.toarray(), driver='evd')
            self.blocks.append((rows, energies, vectors))
        scale = max(1., *(abs(energies).max(initial=0.) for _, energies, _ in self.blocks))
        self.tolerance = 64. * np.finfo(float).eps * scale

    def lifetime_jumps(self, model, mode, k, rate, population, defects):
        # A Hermitian level dipole couples the two opposite parity sectors.
        # Project its positive-frequency part before returning to local coordinates.
        lowering = _transition(model, mode, k, k-1, 1.)
        dipole = lowering + lowering.T
        shape = dipole.shape
        down = np.zeros(shape)
        up = np.zeros(shape) if population and rate else None
        reference = model.local[mode][0][1] - model.local[mode][0][0]
        for dst, src in ((0, 1), (1, 0)):
            rows, low, left = self.blocks[dst]
            cols, high, right = self.blocks[src]
            gaps = high[None, :] - low[:, None]
            # Mask degeneracies rather than choosing an arbitrary direction
            # inside an unresolved energy eigenspace.
            dipoles = (left.T @ (dipole[rows][:, cols] @ right)) * (gaps > self.tolerance)
            odds = (population/(1.-population))**(np.maximum(gaps, 0.)/reference) if population else 0.
            base = k*rate/(1.+odds)
            down[np.ix_(rows, cols)] = left @ (dipoles*np.sqrt(base + _defect_rate(gaps, defects))) @ right.T
            if up is not None:
                up[np.ix_(cols, rows)] = (left @ (dipoles*np.sqrt(base*odds)) @ right.T).T
        yield 'relax', down
        if up is not None:
            yield 'heat', up

    def dephasing(self, levels, pure_rate):
        operator = np.zeros((len(levels), len(levels)))
        for rows, energies, vectors in self.blocks:
            degenerate = np.abs(energies[:, None] - energies[None, :]) <= self.tolerance
            number = vectors.T @ (levels[rows, None]*vectors)
            operator[np.ix_(rows, rows)] = vectors @ (number*degenerate) @ vectors.T
        return csr_matrix(np.sqrt(2.*pure_rate)*operator)


def build_bath(model, spec, *, reuse=False):
    """Build projected jump operators; all decay rates use inverse ns."""
    from .model import digest

    validate_noise(model.cell, spec)
    if reuse:
        key = digest(spec)
        cached = getattr(model, '_markov_bath', None)
        if cached is not None and cached[0] == key:
            return cached[1]
        model._markov_bath = None
        del cached
    channels = []
    dimension = model.basis.dimension
    loss = csr_matrix((dimension, dimension))
    flux_losses = []
    dressed = (spec.get('model', DRESSED_NOISE_MODEL) == DRESSED_NOISE_MODEL and spec.get('modes'))
    spectrum = _DressedSpectrum(model) if dressed else None
    for mode, label in enumerate(model.cell['mode_labels']):
        levels = model.basis.states[:, mode]
        params = spec.get('modes', {}).get(label, {})
        gaps = np.diff(model.local[mode][0])
        rate = 1./params['T1_ns'] if 'T1_ns' in params else 0.
        population = params.get('thermal_excited_population', 0.)
        ratio = population/(1.-population)
        defects = params.get('two_level_defects', [])
        for k, gap in enumerate(gaps, start=1):
            if not (rate or defects):
                continue
            if spectrum is not None:
                for name, matrix in spectrum.lifetime_jumps(model, mode, k, rate, population, defects):
                    src, dst = (k, k-1) if name == 'relax' else (k-1, k)
                    channels.append(Jump(f'{label}:dressed_{name}:{src}->{dst}', csr_matrix(matrix)))
                    loss += csr_matrix(matrix.T @ matrix)
                continue
            odds = ratio**(gap/gaps[0])
            down = k*rate/(1.+odds)+_defect_rate(gap, defects)
            up = k*rate*odds/(1.+odds)
            for name, origin, target, strength in (('relax', k, k-1, down), ('heat', k-1, k, up)):
                if strength:
                    op = _transition(model, mode, origin, target, strength)
                    channels.append(Jump(f'{label}:{name}:{origin}->{target}', op))
                    loss += op.T@op
        if 'T2_ns' in params:
            pure_rate = max(0., 1./params['T2_ns']-.5*rate)
            if pure_rate:
                op = (spectrum.dephasing(levels, pure_rate) if spectrum is not None
                      else diags(np.sqrt(2.*pure_rate)*levels, format='csr'))
                channels.append(Jump(f'{label}:dephase', op))
                loss += op.T@op
        sigma = spec.get('flux_noise_Phi0_sqrt_ns', {}).get(label, 0.)
        if sigma:
            # d(H/h)/dPhi = pi EJmax sin(pi Phi) [cos - cos_00 I]. A real
            # identity shift in a Hermitian jump leaves its dissipator unchanged.
            scale = 2.*pi*pi*sigma*model.EJmax(mode)
            centered = model.cos_ops[mode]-diags(np.full(dimension, model.local[mode][2][0, 0]), format='csr')
            op = centered*scale
            channels.append(Jump(f'{label}:white_flux', op, mode))
            flux_losses.append((mode, op.T@op))
    bath = Bath(channels, loss, tuple(flux_losses))
    if reuse:
        model._markov_bath = (key, bath)
    return bath


def _norm_squared(vector):
    return float(np.vdot(vector, vector).real)


def _reference_energies(H, state):
    norms = np.sum(np.abs(state)**2, axis=0)
    expectations = np.real(np.sum(state.conj()*_real_spmm(H, state), axis=0))
    return expectations/np.where(norms > 0., norms, 1.)


def evolve_trajectories(bath, V, Y, times, edges, controls, H, flux_operators, charge_ops, *,
                        columns, rng, rtol, atol, max_step):
    """Run exact-time norm-threshold jumps for each retained process factor.

    A factor's columns share every jump and normalization. Sampling the joint
    input-reference state preserves linear process action in the ensemble.
    """
    counts = {channel.name: 0 for channel in bath.channels}
    evaluations = 0
    trace_error = 0.
    active = 0
    Y[0] = V

    for start in range(0, V.shape[1], columns):
        selection = slice(start, start+columns)
        X = V[:, selection]
        mass = _norm_squared(X)
        if mass == 0.:
            continue
        active += 1
        shape = X.shape
        energies = _reference_energies(H, X)
        frame_start = 0.
        frame_phase = np.ones(columns, complex)
        y = np.ascontiguousarray(X.ravel()/np.sqrt(mass))
        threshold = rng.random()

        def rhs(t, vector):
            flux, shifts, drives = controls(t)
            state = vector.reshape(shape)
            Z = _real_spmm(H, state)-state*energies
            for i, amount in shifts.items():
                Z -= amount*_real_spmm(flux_operators[i], state)
            for i, amount in drives.items():
                Z += amount*_real_spmm(charge_ops[i], state)
            decay = _real_spmm(bath.static_loss, state)
            for i, loss in bath.flux_losses:
                decay += sin(pi*flux[i])**2*_real_spmm(loss, state)
            return (-2j*pi*Z-.5*decay).ravel()

        sample = 1
        t = 0.
        for end in edges[1:]:
            while t < end:
                solver = DOP853(rhs, t, y, end, rtol=rtol, atol=atol, max_step=max_step)
                jumped_here = False
                while solver.status == 'running':
                    message = solver.step()
                    if solver.status == 'failed':
                        raise RuntimeError(message)
                    t = solver.t
                    y = solver.y
                    jumped_here = _norm_squared(y) <= threshold
                    if jumped_here or (sample < len(times) and times[sample] <= t):
                        interpolate = solver.dense_output()
                        if jumped_here:
                            t = brentq(lambda u: _norm_squared(interpolate(u))-threshold, solver.t_old, t,
                                       xtol=4.*np.finfo(float).eps)
                            y = interpolate(t)
                        while sample < len(times) and times[sample] <= t:
                            at_sample = interpolate(times[sample]).reshape(shape)
                            phase = frame_phase*np.exp(-2j*pi*(times[sample]-frame_start)*energies)
                            Y[sample, :, selection] = at_sample*phase*np.sqrt(mass/_norm_squared(at_sample))
                            trace_error = max(trace_error, abs(_norm_squared(Y[sample, :, selection])-mass))
                            sample += 1
                    if jumped_here:
                        break
                evaluations += int(solver.nfev)
                if jumped_here:
                    flux, _, _ = controls(t)
                    jumped, name = _draw_collapse(bath.channels, y.reshape(shape), flux, rng)
                    y = jumped.ravel()
                    # Recenter after a jump while retaining phase coherence across input columns.
                    frame_phase *= np.exp(-2j*pi*(t-frame_start)*energies)
                    frame_start = t
                    energies = _reference_energies(H, y.reshape(shape))
                    counts[name] += 1
                    threshold = rng.random()
    return evaluations, trace_error, counts, active


def _draw_collapse(channels, state, flux, rng):
    # Retain only scalar weights until a channel has been drawn. The channel's
    # real flux multiplier then cancels in normalization, up to global phase.
    weights = []
    for channel in channels:
        scale = sin(pi*flux[channel.flux_mode]) if channel.flux_mode is not None else 1.
        weights.append(scale*scale*_norm_squared(_real_spmm(channel.operator, state)))
    total = sum(weights)
    if total <= 0.:
        raise RuntimeError('Quantum-jump event has zero collapse probability')
    channel = channels[int(rng.choice(len(weights), p=np.asarray(weights)/total))]
    jumped = _real_spmm(channel.operator, state)
    return jumped/np.sqrt(_norm_squared(jumped)), channel.name


@dataclass
class _IdleBlock:
    rows: np.ndarray
    generator: csr_matrix
    center: float
    trace: complex
    spectrum: np.ndarray | None
    vectors: np.ndarray | None = None
    factor: tuple | None = None
    low_energy: tuple | bool | None = None

    @classmethod
    def build(cls, rows, generator):
        block = generator[rows][:, rows].tocsr()
        center = float(np.mean(block.diagonal().imag))
        block = block - (1j*center)*eye(len(rows), format='csr')
        trace = block.diagonal().sum()
        left, right = block.nonzero()
        if not np.any(left != right):
            return cls(rows, block, center, trace, block.diagonal())
        if generator.shape[0] <= DENSE_NOISY_IDLE_LIMIT and len(rows) <= DENSE_NOISY_IDLE_BLOCK_LIMIT:
            if not np.any(block.data.real):
                spectrum, vectors = eigh(block.imag.toarray(), driver='evd')
                return cls(rows, block, center, trace, 1j*spectrum, vectors)
            try:
                spectrum, vectors = eig(block.toarray())
                with catch_warnings():
                    simplefilter('error', LinAlgWarning)
                    factor = lu_factor(vectors, check_finite=False)
                # A non-Hermitian generator may be defective or nearly so.
                # Check both the eigenpair residual and the inverse condition
                # estimate before using any spectral coefficients.
                gecon = get_lapack_funcs('gecon', (vectors,))
                rcond, info = gecon(factor[0], np.linalg.norm(vectors, 1))
                scale = max(1., float(np.max(np.asarray(abs(block).sum(axis=1)).ravel())))
                residual = np.linalg.norm(block@vectors-vectors*spectrum)/np.linalg.norm(vectors)
                if (info == 0 and rcond >= 1e-5 and residual <= 1e-12*scale
                        and np.max(spectrum.real) <= 1e-12*scale):
                    return cls(rows, block, center, trace, spectrum, vectors, factor)
            except (np.linalg.LinAlgError, LinAlgWarning):
                pass  # The sparse action needs no eigenbasis.
        return cls(rows, block, center, trace, None)

    def prepare(self, state):
        if self.spectrum is None:
            def evaluate(duration):
                value = expm_multiply(duration*self.generator, state, traceA=duration*self.trace)
                return np.exp(1j*self.center*duration)*value

            return evaluate

        if self.factor is not None:
            coefficients = lu_solve(self.factor, state, check_finite=False)
        elif self.vectors is not None:
            coefficients = self.vectors.T@state
        else:
            coefficients = state
        spectrum = self.spectrum+1j*self.center

        def evaluate(duration):
            value = np.exp(duration*spectrum)[:, None]*coefficients
            return value if self.vectors is None else self.vectors@value

        return evaluate

    def prepare_certified(self, state, duration, rtol, atol):
        """Prepare a bounded no-jump action in the lowest complex-energy modes."""
        if self.spectrum is not None or duration < MIN_NOISY_SPECTRAL_DURATION_NS:
            return None
        if self.low_energy is None:
            self.low_energy = self._find_low_energy()
        if self.low_energy is False:
            return None
        spectrum, vectors, factor, residuals = self.low_energy
        coefficients = cho_solve(factor, vectors.conj().T@state, check_finite=False)
        deviation = np.linalg.norm(state-vectors@coefficients)
        growth = np.exp(duration*max(0., float(spectrum.real.max())))
        defect = duration*growth*np.linalg.norm(residuals@abs(coefficients))
        # The exact no-jump generator is dissipative, so its propagator is
        # contractive. Bound the approximation by Duhamel's formula.
        error = deviation+defect
        if not error <= rtol*np.linalg.norm(state)+np.sqrt(state.size)*atol:
            return None

        def evaluate(time):
            phases = np.exp(time*(spectrum+1j*self.center))[:, None]
            return vectors@(phases*coefficients)

        return evaluate, error

    def _find_low_energy(self):
        rank = min(LOW_ENERGY_NOISY_IDLE_RANK, len(self.rows)-2)
        if rank < 1:
            return False
        seed = np.random.default_rng(512+int(self.rows[0])).standard_normal(len(self.rows))
        try:
            energies, vectors = eigs(1j*self.generator, k=rank, which='SR', tol=2e-15, v0=seed)
        except ArpackNoConvergence as error:
            energies, vectors = error.eigenvalues, error.eigenvectors
        except ArpackError:
            return False
        if not len(energies):
            return False
        spectrum = -1j*energies
        gram = vectors.conj().T@vectors
        if eigvalsh(gram, subset_by_index=(0, 0))[0] < 1e-6:
            return False  # An ill-conditioned right basis cannot certify a stable expansion.
        factor = cho_factor(gram, check_finite=False)
        residuals = np.linalg.norm(self.generator@vectors-vectors*spectrum, axis=0)
        return spectrum, vectors, factor, residuals


def _idle_blocks(bath, H, parity, flux):
    signature = tuple(sorted(flux.items()))
    if bath.idle_cache is not None and bath.idle_cache[0] is H and bath.idle_cache[1] == signature:
        return bath.idle_cache[2]
    loss = bath.static_loss
    for i, operator in bath.flux_losses:
        loss = loss + sin(pi*flux[i])**2*operator
    generator = (-2j*pi*H-.5*loss).tocsr()
    left, right = generator.nonzero()
    if np.any(parity[left] != parity[right]):
        groups = [np.arange(H.shape[0])]
    else:
        groups = [np.flatnonzero(parity == value) for value in (0, 1)]
    blocks = tuple(_IdleBlock.build(rows, generator) for rows in groups if rows.size)
    bath.idle_cache = (H, signature, blocks)
    return blocks


class _IdleSegment:
    """One fixed-generator survival segment, reusable for identical trajectories."""

    def __init__(self, blocks, state, duration=0., rtol=0., atol=0.):
        self.state = state
        self.parts = []
        errors = []
        self.reduced = False
        for block in blocks:
            local = state[block.rows]
            if not np.any(local):
                continue
            certified = block.prepare_certified(local, duration, rtol, atol)
            if certified is None:
                action = block.prepare(local)
            else:
                action, error = certified
                errors.append(error)
                self.reduced = True
            self.parts.append((block.rows, action))
        self.error = np.linalg.norm(errors)
        self.endpoint = None

    def evaluate(self, duration):
        if duration == 0.:
            return self.state
        value = np.zeros_like(self.state)
        for rows, action in self.parts:
            value[rows] = action(duration)
        return value

    def final(self, duration):
        if self.endpoint is None:
            self.endpoint = self.evaluate(duration)
        return self.endpoint


def evolve_idle_trajectories(bath, V, Y, times, H, parity, flux, *, columns, rng, rtol, atol):
    """Sample MCWF events from the survival norm of a fixed generator.

    A survival threshold and normalized output state belong to each joint
    process factor. The same event is applied to all its labelled input
    columns. Observation sample times never consume random draws.
    """
    blocks = _idle_blocks(bath, H, parity, flux)
    counts = {channel.name: 0 for channel in bath.channels}
    trace_error = 0.
    active = 0
    used_reduction = False
    Y[0] = V
    latest_input = latest_segment = None
    for start in range(0, V.shape[1], columns):
        selection = slice(start, start+columns)
        initial = V[:, selection]
        mass = _norm_squared(initial)
        if mass == 0.:
            continue
        active += 1
        if latest_input is None or not np.array_equal(initial, latest_input):
            latest_input = initial
            latest_segment = _IdleSegment(blocks, initial/np.sqrt(mass), times[-1], rtol, atol)
        segment = latest_segment
        clock = 0.
        sample = 1
        threshold = rng.random()
        while sample < len(times):
            duration = times[-1]-clock
            final = segment.final(duration)
            if segment.reduced:
                lower_norm = max(0., np.linalg.norm(final)-segment.error)
                target_error = rtol+np.sqrt(final.size)*atol
                # A certified no-event interval needs no root. A possible
                # jump or large post-normalization error uses the full space.
                if lower_norm**2 <= threshold or 2*segment.error > lower_norm*target_error:
                    segment = _IdleSegment(blocks, segment.state)
                    final = segment.final(duration)
            used_reduction |= segment.reduced
            if _norm_squared(final) <= threshold:
                offset = brentq(lambda t: _norm_squared(segment.evaluate(t))-threshold,
                                0., duration, xtol=4.*np.finfo(float).eps)
                end = clock+offset
            else:
                offset = None
                end = times[-1]
            while sample < len(times) and times[sample] <= end:
                value = final if sample == len(times)-1 else segment.evaluate(times[sample]-clock)
                normalized = value*np.sqrt(mass/_norm_squared(value))
                Y[sample, :, selection] = normalized
                trace_error = max(trace_error, abs(_norm_squared(normalized)-mass))
                sample += 1
            if offset is None:
                break
            jumped, name = _draw_collapse(bath.channels, segment.evaluate(offset), flux, rng)
            counts[name] += 1
            clock = end
            segment = _IdleSegment(blocks, jumped, times[-1]-clock, rtol, atol)
            threshold = rng.random()
    if used_reduction:
        methods = 'residual-certified low-energy modes with full-space fallback'
    else:
        methods = 'sparse exponential fallback' if any(block.spectrum is None for block in blocks) else 'cached spectrum'
    return trace_error, counts, active, 'fixed-generator quantum-jump trajectories ('+methods+')'
