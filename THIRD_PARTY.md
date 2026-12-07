# Third-party dependencies

The Python distribution installs dependencies through their upstream
distributions. The native build uses a separately installed Palace-compatible
MFEM and nlohmann/json and the matching Palace source headers.

| Component | License | Role |
| --- | --- | --- |
| NumPy and SciPy | BSD-3-Clause | Arrays, numerical integration, and linear algebra |
| jsonschema | MIT | JSON contracts |
| threadpoolctl and psutil | BSD-3-Clause | Numerical threads and process resources |
| Shapely | BSD-3-Clause | Conductor polygons |
| Gmsh | GPL-2.0-or-later with upstream linking exception | CAD and meshing |
| Gdstk | BSL-1.0 | GDSII layout export |
| Palace | Apache-2.0 | Native field solver |
| MFEM | BSD-3-Clause | Finite-element field recovery |
| nlohmann/json | MIT | Native overlap result serialization |
| QuTiP and scqubits | BSD-3-Clause | Independent numerical tests |

Installed dependencies may carry additional upstream terms and notices. Palace,
MFEM, the MPI runtime, and solver outputs are obtained or generated separately.

The bundled `examples/wang_2026_qa_fig2b.json` and
`examples/wang_2026_qa_fig8e.json` are the unmodified `data/fig2_IDSphotons.json`
and `data/figS1_ACSS_photons.json` from Zihao Wang, Benjamin D’Anjou, Philippe
Gigon, Alexandre Blais, and Machiel S. Blok, data for *Probing Excited-State
Dynamics of Transmon Ionization*, under CC BY 4.0. [Data deposit](https://doi.org/10.5281/zenodo.18736316)
· [Publication](https://doi.org/10.1103/8tdv-hgmb)

`examples/connolly_2025_fig2e_markers.json` is a vector-marker transcription
from Fig. 2(e) of Thomas Connolly and coauthors, *Full characterization of
measurement-induced transitions of a superconducting qubit*, under CC BY 4.0.
The transcription selects the measured markers and records their coordinates
for the rate fit. [Source and license](https://arxiv.org/html/2506.05306v1)
