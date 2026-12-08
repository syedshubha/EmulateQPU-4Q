from importlib.util import find_spec
import unittest

from emulateqpu.fullwave.lattice import lattice_cell
from emulateqpu.gate_calibration import gate_template_from_cell


class LatticeTest(unittest.TestCase):
    def test_square_has_one_coupler_per_edge_even_with_dense_charging_matrix(self):
        cell = lattice_cell(2, 2)
        for i, row in enumerate(cell['EC_matrix_GHz']):
            for j in range(i):
                if row[j] == 0.:
                    row[j] = cell['EC_matrix_GHz'][j][i] = .0001
        request = gate_template_from_cell(cell, excitation_cap=4)
        edges = request['device']['topology']
        self.assertEqual(len(edges), 8)
        self.assertEqual({q for pair in edges if 'c0_2' in pair for q in pair}, {'c0_2', 'q0', 'q2'})
        self.assertEqual(request['model']['encoding']['labels'][-1], '1111')

    @unittest.skipUnless(find_spec('shapely'), 'optional field geometry')
    def test_islands_are_disjoint_and_gate_and_field_mode_order_agree(self):
        from emulateqpu.fullwave.lattice import lattice_design
        from emulateqpu.fullwave.design import electrostatic_terminals
        from emulateqpu.fullwave.layout import _validate_layers

        record, polygons = lattice_design(2, 3)
        cell = lattice_cell(2, 3)
        self.assertEqual(record['mode_order'], cell['mode_labels'])
        self.assertEqual(len(record['junctions']), 13)
        terminals = [t['label'] for t in electrostatic_terminals(record)]
        self.assertEqual(len(terminals), 26)
        self.assertTrue(all(polygons[a].disjoint(polygons[b]) for i,a in enumerate(terminals) for b in terminals[:i]))
        _validate_layers(record['layout_layers'], record['sheets_wkt'])

    def test_unloaded_extra_eigenvalue_requires_only_requested_field_exports(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from emulateqpu.fullwave.design import PALACE_TAG
        from emulateqpu.fullwave.lattice import LATTICE_EIGEN_TABLES
        from emulateqpu.fullwave.reduction import _native_stage_evidence
        from emulateqpu.io import atomic_json

        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            data = case/'eigenmode-output'
            fields = data/'gridfunction'/'eigenmode'
            fields.mkdir(parents=True)
            atomic_json(case/'eigenmode.json', {'Solver': {'Eigenmode': {'Save': 1}}})
            atomic_json(data/'palace.json', {'GitTag': PALACE_TAG, 'Problem': {'MPISize': 1, 'MeshElements': 10}})
            (data/'eig.csv').write_text('m\n1\n2\n')
            for name in LATTICE_EIGEN_TABLES[1:]:
                (data/name).write_text('m\n1\n2\n')
            for name in ('mesh.000000', 'E_real_000001.gf.000000', 'E_imag_000001.gf.000000'):
                (fields/name).write_text('field fixture')
            manifest = {'files_sha256': {'electrostatic.json': 'x', 'eigenmode.json': 'y'}}
            evidence = _native_stage_evidence(case, manifest, 'eigenmode', data, {'mpi_ranks': 1})
            self.assertIn('gridfunction/eigenmode/E_imag_000001.gf.000000', evidence)
            (fields/'E_imag_000001.gf.000000').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                _native_stage_evidence(case, manifest, 'eigenmode', data, {'mpi_ranks': 1})
