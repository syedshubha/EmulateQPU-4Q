"""Assumed four-transmon fixture for coherent gate calibration and replay."""
from __future__ import annotations

import numpy as np

from .chain import linear_chain_cell
from .contracts import example_request


def gate_demo_request():
    """Return an explicit full-basis, dressed-input gate calibration template."""
    request = example_request('four-qubit')
    cell = linear_chain_cell(4, name='assumed_gate_capable_four_qubit_chain')
    ec = np.diag([.235, .250, .249, .245, .256, .242, .259])
    nearest = [.010967869969676308, .01078571351288127, .010569556365332305,
               .011103557294484341, .010926227866322687, .010459787094298388]
    direct = [.0013149579105130177, .0012695010455163842, .0012472216444650043]
    for i, coupling in enumerate(nearest):
        ec[i, i + 1] = ec[i + 1, i] = coupling
    for i, coupling in zip((0, 2, 4), direct):
        ec[i, i + 2] = ec[i + 2, i] = coupling
    labels = cell['mode_labels']
    direct_edges = [[labels[i], labels[i + 2]] for i in (0, 2, 4)]
    cell.update(
        EC_matrix_GHz=ec.tolist(),
        EJ_idle_GHz=[13.605664266019176, 21.849672352080287, 15.36186859527312,
                     23.142267930915484, 13.105125201744984, 24.31788818708994,
                     15.639169607750961],
        idle_flux_Phi0=[0., .1, 0., .1, 0., .1, 0.],
        provenance={
            'kind': 'Assumed charge-basis gate demonstration',
            'geometry_extracted': False,
            'bare_f01_targets_GHz': [4.81, 6.35, 5.27, 6.48, 4.91, 6.61, 5.42],
            'bare_qubit_coupler_exchange_targets_MHz': 125.,
            'direct_exchange_recipe': 'Second-order cancellation of idle mediated exchange, including counterrotating terms',
            'edges': cell['provenance']['edges'] + direct_edges,
        },
        assumptions={'physical_validation': False, 'scope': 'Coherent finite circuit with three levels per mode'},
    )
    for line in cell['lines'].values():
        line.update(tau_ns=.08, rise_fraction=.25)
    encoding = [f'{i:04b}' for i in range(16)]
    request['name'] = 'gate-demo'
    request['device'].update(cell=cell, topology=cell['provenance']['edges'])
    request['model'].update(excitation_cap=None, encoding={'kind': 'dressed', 'labels': encoding})
    request['initial']['labels'] = encoding
    request['schedule'] = {'duration_ns': 0.}
    request['measurement'] = None
    request['solver'].update(rtol=1e-8, atol=1e-10, samples=2)
    request['resources'].update(memory_mb=1024, wall_time_s=600)
    request['purpose'] = 'Assumed four-qubit gate demo and coherent calibration template'
    return request


def low_zz_demo_request():
    """Separate assumed baseline with higher idle couplers and tuned direct charging terms."""
    request = gate_demo_request()
    request['name'] = 'low-zz-gate-demo'
    request['purpose'] = 'Assumed four-qubit circuit for a reduced idle-ZZ baseline'
    request['model']['dimensions'] = [4]*len(request['model']['dimensions'])
    request['resources']['max_output_mb'] = 256
    cell = request['device']['cell']
    cell['name'] = 'assumed_four_qubit_low_idle_zz'
    cell['assumptions']['scope'] = 'Coherent finite circuit with four levels per mode'
    cell['EJ_idle_GHz'][1::2] = [44.24731013244466, 46.354377611300364, 48.18526839744076]
    direct = [.0006652754171303285, .0006697566527538904, .0006625110090396744]
    ec = cell['EC_matrix_GHz']
    for i, coupling in zip((0, 2, 4), direct):
        ec[i][i+2] = ec[i+2][i] = coupling
    cell['provenance'].update(
        kind='Assumed charge-basis low idle-ZZ baseline',
        bare_f01_targets_GHz=[4.81, 9.15, 5.27, 9.28, 4.91, 9.41, 5.42],
        direct_exchange_recipe='Numerically minimize the squared adjacent dressed ZZ on the three-level idle circuit',
    )
    cell['provenance'].pop('bare_qubit_coupler_exchange_targets_MHz')
    return request


def low_zz_cz_request(*, excitation_cap=6):
    """Use the retained circuit for a characterized quiet q0–q1 CZ."""
    if type(excitation_cap) is not int or excitation_cap < 4:
        raise ValueError('The quiet CZ template needs an excitation cap of at least four')
    request = low_zz_demo_request()
    request['name'] = 'low-zz-cz-q0-q1' if excitation_cap == 6 else f'low-zz-cz-q0-q1-cap{excitation_cap}'
    request['purpose'] = 'Assumed quiet four-qubit circuit for replaying the q0–q1 CZ'
    request['model'].update(dimensions=[4, 12, 4, 4, 4, 4, 4], excitation_cap=excitation_cap, cap_exempt=['c01'])
    cap_word = 'six' if excitation_cap == 6 else str(excitation_cap)
    request['device']['cell']['assumptions']['scope'] = (
        f'Coherent finite circuit with 12 levels on c01, four per other mode, and a c01-exempt excitation cap of {cap_word}')
    request['solver'].update(rtol=1e-7, atol=1e-8)
    request['resources']['wall_time_s'] = 1800
    if excitation_cap > 6:
        request['resources'].update(max_output_mb=512, wall_time_s=3600)
    return request
