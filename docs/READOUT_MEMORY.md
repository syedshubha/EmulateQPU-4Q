# Persistent resonator readout

A chain program can retain the joint density matrix of its circuit and readout
resonators. The resonators start in vacuum at program initialization. Every
readout window, wait, feedback delay, and concurrent circuit pulse then acts on
the joint state. An operation checkpoint carries that state, including
qubit–resonator correlations and the absolute clock.

For a pole with energy decay rate $\kappa$, the model uses the loss operator
$\sqrt{\kappa}a$. In its nominal resonance frame, each qubit level contributes
the declared dispersive shift to $a^\dagger a$. An incident tone contributes a
drive proportional to $\sqrt{\kappa_{\rm in}}\beta$, where $|\beta|^2$ is
incident photons per ns. With the drive off, a linear pole's photon number
decays as $n(t)=n(0)e^{-\kappa t}$. A residual field shifts the qubits and
continues to drive any declared photon-dependent transitions.

## Declare a persistent readout program

Set `program.readout_memory` once for the program. The following example
illustrates the units with assumed parameters.

```json
{
  "poles": [{
    "name": "r_q0",
    "frequency_GHz": 6.5,
    "energy_decay_per_ns": 0.04,
    "input_decay_per_ns": 0.02,
    "levels": 8,
    "dispersive_shifts_MHz": {"q0": [0, -2.4, -4.8]}
  }],
  "transitions": [{
    "qubit": "q0",
    "from_level": 0,
    "to_level": 2,
    "resonator": "r_q0",
    "rates_per_ns": [0, 0.00001, 0.00002, 0.00003, 0.00004, 0.00005, 0.00006, 0.00007],
    "photons_lost": 0
  }]
}
```

Use `measure` with `instrument.model = "persistent_dispersive"` to deliver
incident tones. The instrument returns an unconditional `unrecorded` outcome.
A separate `ideal_projective` operation can read out final level populations
for a population experiment. A `wait` with the tone off lets the modes decay,
and an `observe` operation reports their populations at that clock time.

```json
{
  "op": "measure",
  "key": "pump",
  "qubits": ["q0"],
  "instrument": {
    "model": "persistent_dispersive",
    "duration_ns": 80,
    "drive_duration_ns": 60,
    "drives": [{
      "resonator": "r_q0",
      "frequency_GHz": 6.5,
      "amplitude_sqrt_photons_per_ns": 0.08,
      "phase_rad": 0
    }]
  }
}
```

The model preserves each tone's absolute phase over repeated windows. It can
carry up to four poles within a budget of 256 joint basis states. The product
of the circuit basis dimension and the retained pole dimensions must fit that
budget. Select one input state per request. The chain's ordinary T1, T2 and
other local jump operators contribute deterministically to the joint density
equation. Reported energy observables still use the reduced chain density.

## Interpret transitions and truncation

Each transition row defines a jump from one retained local qubit level to
another. The jump has squared magnitude equal to its rate at each photon
number. Vacuum has zero rate. `photons_lost` allows a jump to remove a
specified number of readout photons. For a reduced rate model without explicit
photon removal, use zero. A row's rates describe its own calibrated or assumed
operating range. Strong-drive ionization and more general non-Markovian
transition dynamics require additional physics.

The result records starting and ending photon populations, integrated photon
occupation, photons emitted into each vacuum bath, and expected transition
counts. `max_sampled_top_level_probability` reports population at each Fock
cutoff. `cap_excluded_transition_exposure` integrates the declared transition
rates on source states whose destinations the circuit excitation cap excludes.
Use those diagnostics when choosing a basis. The result saves the reduced
circuit in `states.npz` and the joint state in `readout_states.npz`.

This model uses independent vacuum baths for the retained resonator poles.
Its open-system evolution is unconditional. The existing heterodyne
instrument supplies receiver records in its separate endpoint model.
Receiver-conditioned dynamics and a common quantum feedline bath require an
extended instrument.

## Use extracted or measured parameters

With field-identified pole IDs, `fullwave from-extraction --readout-modes`
accepts an additional `--persistent-readout-levels` JSON file such as
`{"q0": 5}`. The builder binds the selected poles, all their data-mode
cross-Kerr shifts, signed terminal loading, and the qualification identity.
Edit the generated program to insert waits and further readout windows.
This path uses port-to-mode loading for the coherent drive. The existing
endpoint IQ path uses scattering data for its receiver baseline.

The public-data replay includes a measured transmon readout reference and
a separately measured transition-rate reference. These apply to the
published devices and their reported operating conditions.
[Public readout calibration](READOUT_CALIBRATION.md)
