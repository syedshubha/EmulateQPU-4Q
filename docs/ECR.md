# Fixed-frequency ECR reference

The ECR fixture models two fixed-frequency transmons connected by a direct
capacitance. The charging-energy matrix has 0.25 GHz on both diagonal
entries and 0.001 GHz off diagonal. Josephson energies are 14.55 and 13.75 GHz.
The nominal calculation retains four local levels per transmon and charge
states from −24 to +24. These assumed parameters describe an Eagle-style
gate mechanism. A connection to an individual chip requires its own measured
parameters and waveforms. [Malekakhlagh, Magesan and McKay](https://doi.org/10.1103/PhysRevA.102.042605)

## Pulse and frame conventions

For ordered operands `[control, target]`, the desired gate in control-first
tensor order is `(X ⊗ I − Y ⊗ X)/√2`. The emulator orders the first data
label as the most significant bit. Permuting to Qiskit's bit order gives IBM's
ECR matrix. [IBM ECRGate documentation](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.ECRGate)

Two opposite-sign 80 ns microwave lobes drive the control at the dressed
target frequency. A tone on the target accompanies each lobe to suppress
its unconditional rotation. The intervening 40 ns control-frequency pulse
implements the physical X echo. All pulses have flat tops and smooth ramps.
The carrier phase uses the absolute program clock. Both tones of a CR lobe
refer to the target's software phase frame. The echo refers to the control
frame.

The fitter estimates CR contrast from the dressed target-transition dipoles
in both control sectors. The mean of those dipoles sets the cancellation
tone. It then varies the CR amplitude, echo amplitude, common CR phase,
cancellation gain and relative phase of the second lobe. At each trial it
propagates all four dressed computational inputs, retains higher levels and
fits terminal Z phases. Single-carrier rotating-wave segments make the
search economical. A fresh laboratory-frame propagation measures the
reported fidelity, leakage and complex dressed process for the emitted
waveform. `metrics.optimizer_converged` and `metrics.rotating_wave_evaluations`
record how the fit terminated.

## Replay and fit

```sh
emulateqpu gates demo --gate ecr --output pair-ecr.json
emulateqpu run pair-ecr.json --output pair-ecr-run
```

`emulateqpu.ecr.ecr_template()` and `ecr_calibrations()` return the matching
template and library. The library contains ECR(q0, q1) and independently
characterized X and SX pulses for each qubit. To recalibrate a custom pair,
call `calibrate_ecr(template, [control, target])` on a complete two-qubit
dressed encoding. Optional `lobe_ns`, `echo_ns` and `max_evaluations`
control the fit. The result is a directional one-gate library bound to the
specific device and basis. Reversing the operands requires its own fit.

## Fixed-waveform checks

All values below use the same physical waveform and the output phases fitted
on the four-level reference. Fidelity is unconditional Haar-average process
fidelity. Mean leakage averages loss from the dressed computational space
over the four inputs.

| Local levels | Charge cutoff | Full-carrier fidelity | Mean leakage | Worst-input leakage |
| --- | --- | ---: | ---: | ---: |
| 4 | 24 | 0.9943425290 | 0.0026078025 | 0.0030092261 |
| 5 | 24 | 0.9943429927 | 0.0026081000 | 0.0030098084 |
| 6 | 24 | 0.9943435552 | 0.0026075591 | 0.0030088317 |
| 5 | 32 | 0.9943429927 | 0.0026081000 | 0.0030098084 |

At four levels the rotating-wave fidelity was 0.9943450651. The fit converged
after 132 full-input rotating-wave evaluations. The fresh full-carrier solve
gave a maximum process Gram error of 8.75 × 10⁻⁹. Going from four to five
local levels changed the global-phase-aligned dressed process by 8.26 × 10⁻⁵
in Frobenius norm divided by the square root of the four computational
inputs. The per-input leakages, complex process matrix, frames and expanded
basis checks are stored with the [reference pulses](../src/emulateqpu/examples/fixed_frequency_ecr.json).

## Check a public Eagle calibration snapshot

The 26 February 2025 Sherbrooke snapshot in Qiskit IBM Runtime 0.52.1
reports a 533.333 ns ECR on physical qubits 41 → 40 and a 56.889 ns X on the
control. With `mapping.json` set to `{"q0":41,"q1":40}`, the commands below
fit the imported dressed transition frequencies and replay a coherent ECR
of the reported total duration. They use the reported X duration for the
echo and divide the remaining time equally between the two lobes.
[IBM properties snapshot](https://github.com/Qiskit/qiskit-ibm-runtime/blob/0.52.1/qiskit_ibm_runtime/fake_provider/backends/sherbrooke/props_sherbrooke.json)

```sh
emulateqpu gates template --eagle-ecr --output template.json
emulateqpu import-calibration template.json props_sherbrooke.json mapping.json --output sherbrooke.json
emulateqpu gates calibrate --gate ecr --template sherbrooke.json --qubits q0 q1 \
  --lobe-ns 238.22222222222217 --echo-ns 56.888888888888886 --output ecr-library.json
```

The four-level model gave unconditional coherent fidelity 0.99561414 and
mean leakage 1.60e−7. The archive reports a gate error of 0.00798695.
The calculation uses assumed capacitances and fits its own microwave
waveform. Its coherent error and IBM's reported gate error have different
definitions. Matching the duration and frequencies alone cannot establish
the fidelity of the physical gate.
