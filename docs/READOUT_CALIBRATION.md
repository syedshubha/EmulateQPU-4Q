# Public readout calibration

The public reference uses the \(Q_A\) transmon and its readout resonator in
Wang et al. Fig. 2(b) reports mean resonator occupation inferred through qubit
AC-Stark spectroscopy during and after a 2.2 µs stimulation pulse. The
published spectroscopy for this same device provides its ground-state
resonator frequency of 6.470366 GHz and the excited-minus-ground shift
of −0.249 MHz. [Wang et al., Phys. Rev. X 16, 021033 (2026)](https://doi.org/10.1103/8tdv-hgmb)

```sh
uv run --locked python -m emulateqpu.readout_calibration --output readout-reference.json
```

The command checks the source file SHA-256 hashes, uses the experimental
photon observations in the archived figure data, and discards drive-on samples
for the ringdown fit.
It fits \(n(t)=A\exp[-\kappa(t-t_\mathrm{off})]+B\) on 58 time points and
scores 20 interleaved points held out before fitting. The free offset
absorbs the residual photon-estimation background. The single recorded
trace provides a time holdout within one drive setting.

| Quantity | Result |
| --- | --- |
| Fitted \(\kappa/2\pi\) | 104.823 kHz |
| Published \(\kappa/2\pi\) | 105 kHz |
| Energy decay time \(1/\kappa\) | 1.518 µs |
| Holdout photon RMSE | 0.965 photons |
| Fraction remaining after 300 ns | 0.821 |
| Fraction remaining after 1 µs | 0.518 |

The decay constant in the dynamics uses \(\kappa=0.000658621\) per ns.
Field amplitude decays as \(e^{-\kappa t/2}\), and photon number decays
as \(e^{-\kappa t}\). The fraction applies to free ringdown from any initial
occupation in the linear-pole model. The measured pulse reached about
156 photons. Applying the fitted linewidth in a low-occupation calculation
uses the linear decay parameter with the chosen Fock truncation.

The drive calibration uses the ground-state measurements in Fig. 8(e) for
instrument amplitudes 0–0.06. It fits peak photons proportional to squared
instrument amplitude at the 2.2 µs calibration pulse length and scores two
held-out amplitudes. The 1.05-photon holdout RMSE accompanies the fitted
effective drive coefficient of 0.13344 per ns per instrument amplitude.
The model uses the product of incident amplitude and the square root of
input-port damping. That product sets the resonator response to the drive.

## Replay two readout windows

Generate the low-occupation Q_A reference calculation with explicit
input-port and higher-level assumptions.

```sh
uv run --locked python -m emulateqpu.readout_calibration \
  --request-output paired-readout.json --input-fraction 0.5 --level-2-shift-MHz -0.4
uv run --locked emulateqpu run paired-readout.json --output paired-readout-run
```

The request fits its low-level transmon Hamiltonian to the published 0–1
and 1–2 spectroscopic transitions. It drives two identical unconditional
1000 ns readout windows with a 300 ns idle between them. The mean occupation
falls from 0.3232 photons after the first window to 0.2652 at the start of the
second window, a retention fraction of 0.8207. The coherent drive raises it
to 0.8817 photons at the end of the second window. These are simulator outputs
using measured parameters from the reference device. The three occupations are
in the `observations` field of the task result.

`emulateqpu.readout_calibration.wang_qa_pole` constructs a persistent-readout
pole from these values. Pass a target qubit label, resonator Fock cutoff,
assumed input-port loss fraction, and the higher-level dispersive shifts for
that calculation. Receiver efficiency, qubit-level shifts above
\(\lvert1\rangle\), photon-resolved transition rates, and multiport drive
calibration require further measurements. Attach this pole to an experiment
when benchmarking the reference behavior. The bundled four-qubit layouts
require their own spectroscopic and pulse measurements for device calibration.

The bundled JSON files are verbatim copies of `data/fig2_IDSphotons.json`
and `data/figS1_ACSS_photons.json` in the CC BY 4.0 data deposit by Zihao
Wang, Benjamin D’Anjou, Philippe Gigon, Alexandre Blais, and Machiel S. Blok.
The figure's published `photon_fit` remains in the archived file for
provenance. The ringdown replay uses `photon_exp` and `t`.
[Source dataset](https://doi.org/10.5281/zenodo.18736316)

Use `--reference connolly` to replay the photon-dependent transition fit for a
second public transmon device. [Transition reference](READOUT_TRANSITIONS.md)
