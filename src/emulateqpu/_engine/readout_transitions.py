"""Photon-number-conditioned dissipative transitions in a retained basis.

Each row supplies a partial Markov rate Γ(n) in inverse ns at a fixed
operating point, indexed by integer cavity photon number. A transition
takes |i,n> to |j,n-k> at rate Γ(n). This is an effective bath channel.
Its rate is additional to any separately modeled dark relaxation.
"""
from dataclasses import dataclass
from math import prod

import numpy as np
from scipy.sparse import csr_matrix

from .model import _real


@dataclass(frozen=True)
class ReadoutTransition:
    qubit: str
    from_level: int
    to_level: int
    resonator: str
    rates_per_ns: tuple[float, ...]
    photons_lost: int

    @property
    def name(self):
        return f'{self.qubit}:{self.from_level}->{self.to_level}@{self.resonator}:loss{self.photons_lost}'


def parse_transitions(rows, qubit_dims, pole_levels):
    """Validate a declared rate table against its supported qubit and pole levels."""
    if not isinstance(rows, list):
        raise ValueError('Readout transitions must be a list of rate tables')
    parsed = []
    names = set()
    required = {'qubit', 'from_level', 'to_level', 'resonator', 'rates_per_ns'}
    for row in rows:
        if not isinstance(row, dict) or required-set(row) or set(row)-required-{'photons_lost'}:
            raise ValueError('Each readout transition requires qubit, from_level, to_level, resonator and rates_per_ns')
        qubit, resonator = row['qubit'], row['resonator']
        if not isinstance(qubit, str) or qubit not in qubit_dims:
            raise ValueError('Readout transition must name a data qubit')
        if not isinstance(resonator, str) or resonator not in pole_levels:
            raise ValueError('Readout transition must name a declared resonator')
        src, dst = row['from_level'], row['to_level']
        if (type(src) is not int or type(dst) is not int or src == dst
                or not 0 <= src < qubit_dims[qubit] or not 0 <= dst < qubit_dims[qubit]):
            raise ValueError(f'Readout transition must connect two distinct retained levels of {qubit}')
        rates = row['rates_per_ns']
        if not isinstance(rates, list) or len(rates) < pole_levels[resonator]:
            raise ValueError(f'Readout transition rates must cover every retained photon level of {resonator}')
        rates = tuple(_real(rate, 'Readout transition rate per ns', 0.) for rate in rates)
        loss = row.get('photons_lost', 0)
        if type(loss) is not int or not 0 <= loss < len(rates):
            raise ValueError('photons_lost must be a nonnegative integer in the supplied photon rate range')
        if any(rate > 0. for rate in rates[:max(1, loss)]):
            raise ValueError('Readout transition rates must vanish at vacuum and below photons_lost')
        transition = ReadoutTransition(qubit, src, dst, resonator, rates, loss)
        if transition.name in names:
            raise ValueError(f'Duplicate readout transition {transition.name}')
        names.add(transition.name)
        parsed.append(transition)
    return tuple(parsed)


def transition_operators(parsed, model, pole_labels, photon_states):
    """Build projected jumps and their excluded-rate vectors in joint basis order."""
    if not parsed:
        return []
    basis = model.basis
    labels = model.cell['mode_labels']
    photon_dims = tuple(int(value)+1 for value in photon_states[-1])
    photon_dim = len(photon_states)
    joint_dim = basis.dimension*photon_dim
    operators = []
    for transition in parsed:
        q = labels.index(transition.qubit)
        r = pole_labels.index(transition.resonator)
        photon_rates = np.asarray(transition.rates_per_ns)[photon_states[:, r]]
        source_p = np.flatnonzero(photon_rates > 0.)
        if source_p.size == 0:
            continue
        source_q = np.flatnonzero(basis.states[:, q] == transition.from_level)
        displacement = (transition.to_level-transition.from_level)*basis.strides[q]
        target_q = basis.lookup(basis.codes[source_q]+displacement)
        kept = target_q >= 0
        if not np.any(kept):
            raise ValueError(f'Excitation cap excludes all of readout transition {transition.name}')
        stride = prod(photon_dims[r+1:])
        target_p = source_p-transition.photons_lost*stride
        row = (target_q[kept, None]*photon_dim+target_p).ravel()
        col = (source_q[kept, None]*photon_dim+source_p).ravel()
        value = np.tile(np.sqrt(photon_rates[source_p]), int(kept.sum()))
        operator = csr_matrix((value, (row, col)), shape=(joint_dim, joint_dim))
        excluded = np.zeros((basis.dimension, photon_dim))
        excluded[source_q[~kept, None], source_p] = photon_rates[source_p]
        operators.append((transition.name, operator, excluded.ravel()))
    return operators
