"""Final local transmon observables without constructing the joint density matrix."""
import math

import numpy as np

from ._engine.model import _real


def validate_references(spec):
    references = spec.get('reference_states', {})
    if not isinstance(references, dict) or set(references)-set(spec['qubits']):
        raise ValueError('Reference states must name owned qubits')
    for ref in references.values():
        if not isinstance(ref, dict) or set(ref) != {'theta_rad', 'phase_rad'}:
            raise ValueError('A pure reference state requires theta_rad and phase_rad')
        _real(ref['theta_rad'], 'reference polar angle', 0., math.pi)
        _real(ref['phase_rad'], 'reference phase')


def local_coherences(model, branch, registers):
    """Partial trace <1|rho_q|0>, including spectator levels above one."""
    result = {}
    for spec in registers.values():
        for q in spec['qubits']:
            mode = model.cell['mode_labels'].index(q)
            ones = np.flatnonzero(model.basis.states[:, mode] == 1)
            zeros = model.basis.lookup(model.basis.codes[ones] - model.basis.strides[mode])
            result[q] = np.vdot(branch.V[zeros], branch.V[ones] @ branch.W)
    return result


def tenant_states(registers, populations, coherence_sums, input_weight):
    results = {}
    for name, spec in registers.items():
        qubits = {}
        for q in spec['qubits']:
            p = np.asarray(populations[q])/input_weight
            z = coherence_sums.get(q, 0j)/input_weight
            phase = float(np.angle(z)) if abs(z) > 1e-12 else None
            values = {'leakage_probability': float(p[2:].sum()), 'p0': float(p[0]), 'p1': float(p[1]),
                      'rho10_real': float(z.real), 'rho10_imag': float(z.imag), 'phase_rad': phase}
            reference = spec.get('reference_states', {}).get(q)
            if reference is not None:
                theta, phi = reference['theta_rad'], reference['phase_rad']
                a, b = math.cos(theta/2), math.sin(theta/2)
                values['fidelity_to_reference'] = float(a*a*p[0] + b*b*p[1] + 2*a*b*(z*np.exp(-1j*phi)).real)
                values['phase_error_rad'] = (math.remainder(phase-phi, 2*math.pi)
                                             if phase is not None and abs(a*b) > 1e-12 else None)
            qubits[q] = values
        results[name] = {'basis': 'local transmon levels in the laboratory frame', 'qubits': qubits}
    return results
