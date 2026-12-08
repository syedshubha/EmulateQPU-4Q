"""Rectangular data lattice with one lumped tunable coupler per edge."""
from __future__ import annotations

from pathlib import Path
from scipy.constants import elementary_charge, h, hbar

from .._engine.model import validate_cell
from ..io import atomic_json
from .design import SUBSTRATE_PERMITTIVITY, _configs, _mesh_design, _write_field_inputs

LATTICE_SCHEMA = 'emulateqpu.fullwave.lattice.v1'
# All ports on this closed layout are inductive junctions, with zero resistive loading.
LATTICE_EIGEN_TABLES = ('eig.csv', 'port-EPR.csv', 'domain-E.csv')


def lattice_sites(rows, columns):
    if any(type(n) is not int or n < 2 for n in (rows, columns)):
        raise ValueError('Use at least two data rows and columns')
    sites, links = {}, []
    for i in range(rows):
        for j in range(columns):
            q = f'q{i*columns+j}'
            sites[q] = (j*1.16, i*1.16)
    for index, (q, (x, y)) in enumerate(list(sites.items())):
        for step, dx, dy in ((1, .58, 0.), (columns, 0., .58)):
            if (dx and index % columns == columns-1) or (dy and index//columns == rows-1):
                continue
            peer = f'q{index+step}'
            c = f'c{index}_{index+step}'
            sites[c] = (x+dx, y+dy)
            links.extend([[q, c], [c, peer]])
    return sites, links


def lattice_cell(rows, columns):
    import numpy as np

    sites, edges = lattice_sites(rows, columns)
    labels = list(sites)
    roles = ['data' if q.startswith('q') else 'coupler' for q in labels]
    ec = np.diag([.25 if role == 'data' else .30 for role in roles])
    for a, b in edges:
        i, j = labels.index(a), labels.index(b)
        ec[i, j] = ec[j, i] = .004
    return validate_cell({
        'schema': 'emulateqpu.chain.cell.v1', 'name': f'assumed_{rows}x{columns}_lattice',
        'mode_labels': labels, 'mode_roles': roles, 'EC_matrix_GHz': ec.tolist(),
        'EJ_idle_GHz': [(14. + .3*(i%5)) if role == 'data' else 20.+.2*(i%3) for i, role in enumerate(roles)],
        'idle_flux_Phi0': [0. if role == 'data' else .15 for role in roles], 'ncut': 24,
        'lines': {q: {'tau_ns': .15, 'gain': 1., 'settling_time_constants': 5., 'rise_fraction': .2}
                  for q, role in zip(labels, roles) if role == 'coupler'},
        'provenance': {'intended_mode_edges': edges, 'lattice_shape': [rows, columns], 'geometry_extracted': False},
        'parameter_origin': 'assumed_circuit'})


def lattice_design(rows=2, columns=2):
    from shapely.geometry import box

    sites, edges = lattice_sites(rows, columns)
    cell = lattice_cell(rows, columns)
    sheets, islands, junctions, markers = {}, [], [], []
    for i, (name, (x, y)) in enumerate(sites.items()):
        left, right = name+'_a', name+'_b'
        islands.extend([left, right])
        sheets[left] = box(x-.275, y-.275, x-.01, y+.275)
        sheets[right] = box(x+.01, y-.275, x+.275, y+.275)
        marker = 'port_jj_'+name
        markers.append(marker)
        sheets[marker] = box(x-.01, y-.012, x+.01, y+.012)
        ej = cell['EJ_idle_GHz'][i]
        junctions.append({'label': name, 'port': 101+i, 'direction': '+X', 'EJ_GHz': ej,
                          'bias_Phi0': cell['idle_flux_Phi0'][i],
                          'inductance_H': (hbar/(2*elementary_charge))**2/(h*ej*1e9), 'capacitance_F': 0.})
    layers = {'top_metal': {'layer': 1, 'datatype': 0, 'fabrication': True, 'sheets': islands},
              'junction_marker': {'layer': 102, 'datatype': 0, 'fabrication': False,
                                  'sheets': markers, 'labels': dict(zip(markers, sites))}}
    design = {'schema': LATTICE_SCHEMA, 'units': 'mm', 'lattice_shape': [rows, columns],
              'design_id': f'lattice-{rows}x{columns}', 'gds_top_cell': f'LATTICE_{rows}X{columns}',
              'data_qubit_count': rows*columns, 'topology': edges, 'mode_order': list(sites),
              'enclosure_mm': [-.7, -.7, -.35, 1.16*(columns-1)+.7, 1.16*(rows-1)+.7, .7],
              'substrate_permittivity': SUBSTRATE_PERMITTIVITY, 'ports': [], 'junctions': junctions,
              'island_order': islands, 'conductors': islands, 'sheets_wkt': {k: p.wkt for k,p in sheets.items()},
              'layout_layers': layers, 'assumptions': {'scope': 'Island electrostatics and unloaded junction eigenmodes',
                                                       'junctions': 'Lumped single-junction equivalent at idle bias'}}
    return design, sheets


def prepare_lattice(output, rows=2, columns=2, refinement='coarse', order=2):
    if type(order) is not int or order not in (1, 2):
        raise ValueError('Use field element order 1 or 2')
    design, sheets = lattice_design(rows, columns)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'design.json', design)
    groups, materials, cells = _mesh_design(design, sheets, output/'mesh.msh', refinement)
    all_configs = _configs(design, groups, materials, len(design['mode_order']), [], [])
    configs = {k: all_configs[k] for k in ('electrostatic', 'eigenmode')}
    for config in configs.values():
        config['Solver']['Order'] = order
    return _write_field_inputs(output, design, configs, groups, materials, cells, refinement,
                               extra_outputs={'eigenmode': list(LATTICE_EIGEN_TABLES)})
