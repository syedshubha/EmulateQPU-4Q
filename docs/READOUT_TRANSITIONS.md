# Photon-conditioned readout transitions

A persistent resonator model can include a list of partial transition rates.
Each row names a retained data-qubit transition and one resonator. The rate
table is indexed by **integer Fock occupation**, in inverse ns. Set the
vacuum rate to zero. A separate circuit bath can describe dark relaxation.
The optional `photons_lost` defaults to zero and represents photons removed
from the modeled resonator by the jump. Rates below that photon count must
vanish. This supports excitations, relaxations and leakage among retained
qubit levels.

```json
{
  "qubit": "q0",
  "resonator": "r_q0",
  "from_level": 0,
  "to_level": 2,
  "photons_lost": 1,
  "rates_per_ns": [0.0, 1.8e-9, 3.6e-9, 5.4e-9]
}
```

The jump amplitude from `|i,n>` to `|j,n-k>` is the square root of the
declared rate. Independent rows add independent Lindblad channels. A joint
qubit-photon density permits the still-occupied pole to trigger a transition
during a later idle or measurement. The circuit truncation projects each
jump onto the retained basis. The excluded-rate diagnostic measures the
integrated exposure to omitted destinations along the simulated history.
Strongly driven ionization can involve multiphoton avoided crossings and
transmon levels far above the retained basis. Such regimes require their
own dynamics and validation. [Dumas et al., Physical Review X 14, 041023](https://doi.org/10.1103/PhysRevX.14.041023)

## Public high-frequency transmon reference

Connolly et al. measured leakage versus AC Stark shift for a transmon at
758 MHz, with a 9.227 GHz readout resonator and a probe at 9.280 GHz.
The device's measured linewidth `κ/(2π)` is 1.80 MHz. The reported
Stark shift conversion uses a dispersive shift magnitude of 0.90 MHz
per mean photon. Figure 2(e) reports `0→2` and `1→3` rates with
the drive off the resonator peak. [Connolly et al., arXiv v1](https://arxiv.org/abs/2506.05306v1)

The bundled vector transcription records the centers of the white-filled
colored circular data markers in the left panel of Figure 2(e), on page 3
of the pinned PDF. It omits the legend markers, lines, and markers whose
centers lie outside the axes. Two major ticks per axis define the
logarithmic conversion. The source figure is CC BY 4.0. Its marker positions
and the source's published units constrain this fit; original shots and
measurement uncertainty are unavailable here.

We fit a zero-vacuum linear law `Γ(n)=a n` through 30 mean photons. This
implies `⟨Γ(n)⟩=a⟨n⟩` for any photon-number distribution, so the fit
uses the measured mean without assigning each shot a Fock occupation.
Every fifth observation starting from the third, in increasing power order,
is held out before fitting. The first measured point is at 8.56 mean
photons. The model extends linearly below that point to the vacuum control.

| Transition | Fitted coefficient per ns per photon | Held-out relative RMS error | Median measured/predicted rate above 75 photons |
| --- | ---: | ---: | ---: |
| `0→2` | `1.84e-9` | 13.30% | 1.76 |
| `1→3` | `5.67e-9` | 5.50% | 2.67 |

The high-power measurement shows where the linear law underpredicts.
In this reference model each jump removes one photon, consistent with the
reported inelastic scattering mechanism. The rates apply to the measured
reference probe and bias. Applying them to free ring-down amounts to an
extrapolation of the driven-probe rate law. Geometry, higher-level dispersive
shifts, receiver efficiency, and transfer to another device need separate
evidence.
[Figure 2(e) and transition model](https://arxiv.org/html/2506.05306v1#S1.F2)

```python
from emulateqpu.readout_transition_calibration import connolly_reference_transitions

reference = connolly_reference_transitions("q0", "r_q0", photon_levels=31)
```

The returned object supplies `transitions` and `reference` for a
`readout_memory` specification. Supply the reference pole and circuit
configuration explicitly. This pair of transitions needs four retained
qubit levels. The helper exports a table through photon number 30 at most.
Choose drive strength and Fock cutoff so that occupation remains well
within the retained range. A solver test checks the resulting
leakage against an independent probability formula for a
phase-averaged coherent field with ten initial photons undergoing ring-down.
