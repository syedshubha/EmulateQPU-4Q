"""Fit and replay a public transmon photon-ringdown reference."""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .io import atomic_json, digest

WANG_QA_SOURCE = {
    "publication": "https://doi.org/10.1103/8tdv-hgmb",
    "dataset": "https://doi.org/10.5281/zenodo.18736316",
    "member": "data/fig2_IDSphotons.json",
    "sha256": "7207b5279df6eeee81bf2692b42ae0d96d340799f29bacab55ccea1714411fb7",
    "license": "CC-BY-4.0",
    "device": "Wang et al. Q_A transmon and its readout resonator",
}
WANG_QA_PUBLISHED = {
    "readout_frequency_GHz": 6.470366,
    "readout_shift_1_minus_0_MHz": -0.249,
    "linewidth_kHz": 105.0,
    "qubit_f01_GHz": 4.8817,
    "qubit_f12_GHz": 4.7778,
}
WANG_QA_GAIN_SOURCE = {
    **WANG_QA_SOURCE,
    "member": "data/figS1_ACSS_photons.json",
    "sha256": "7f96c6d5ec15e594b252620ada00005f4793d11d081c42ab1cfecd274228b7af",
}
_WANG_FIG2B_FILE = "wang_2026_qa_fig2b.json"
_WANG_FIG8E_FILE = "wang_2026_qa_fig8e.json"
_WANG_FIG2B_DRIVE_OFF_NS = 2200.0


def fit_ringdown(time_ns, photons, drive_off_ns):
    """Fit A exp(-κ(t-t_off)) + B to post-drive samples with an interleaved holdout."""
    time = np.asarray(time_ns, dtype=float)
    values = np.asarray(photons, dtype=float)
    if (time.ndim != 1 or time.shape != values.shape or not np.isfinite(time).all()
            or not np.isfinite(values).all() or np.any(np.diff(time) <= 0)
            or not np.isfinite(drive_off_ns)):
        raise ValueError("Ringdown needs finite scalar observations and strictly increasing times")
    drive_off = float(drive_off_ns)
    after = time > drive_off
    elapsed, values = time[after] - drive_off, values[after]
    if len(elapsed) < 9:
        raise ValueError("Ringdown fit needs at least nine post-drive samples")
    train = np.arange(len(elapsed)) % 4 != 1
    tail = values[train]
    baseline_guess = float(np.median(tail[-max(1, len(tail)//5):]))
    amplitude_guess = float(tail[0] - baseline_guess)
    if amplitude_guess <= 0:
        raise ValueError("Ringdown samples must show a positive decay envelope")

    # Scale time by the fitting window so the optimizer works in a unit interval.
    window_ns = float(elapsed[-1])
    scaled = elapsed / window_ns

    def predict(parameters):
        amplitude, scaled_decay, offset = parameters
        return amplitude * np.exp(-scaled_decay * scaled) + offset

    optimization = least_squares(
        lambda parameters: (predict(parameters) - values)[train],
        [amplitude_guess, 1.0, baseline_guess],
        bounds=([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf]),
        x_scale="jac",
    )
    amplitude, scaled_decay, offset = map(float, optimization.x)
    if not optimization.success or scaled_decay <= 0 or amplitude <= 0:
        raise ValueError("Failed to fit a positive photon ringdown rate")
    errors = predict(optimization.x) - values
    kappa = scaled_decay / window_ns
    return {
        "energy_decay_per_ns": kappa,
        "linewidth_kHz": kappa * 1e6 / (2*np.pi),
        "photon_e_fold_ns": 1.0 / kappa,
        "photons_at_drive_off_above_offset": amplitude,
        "photon_measurement_offset": offset,
        "drive_off_ns": drive_off,
        "first_sample_ns": float(elapsed[0] + drive_off),
        "last_sample_ns": window_ns + drive_off,
        "train_count": int(train.sum()),
        "holdout_count": int((~train).sum()),
        "train_rmse_photons": float(np.sqrt(np.mean(errors[train]**2))),
        "holdout_rmse_photons": float(np.sqrt(np.mean(errors[~train]**2))),
    }


def _wang_samples(filename, source):
    raw = files("emulateqpu").joinpath("examples", filename).read_bytes()
    if sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError(f"Bundled Wang data {filename} failed its SHA-256 check")
    return json.loads(raw)


def _wang_qa_drive_fit(kappa):
    """Fit the low-amplitude Q_A ground-state transfer in instrument units."""
    measurements = _wang_samples(_WANG_FIG8E_FILE, WANG_QA_GAIN_SOURCE)
    # The publisher's plotting code places these observations on a 0.01-spaced grid.
    # Restrict the quadratic fit to amplitudes up to 0.06, where Kerr is weaker.
    photons = np.asarray(measurements[0][:7], dtype=float)
    amplitude = np.arange(7) * .01
    train = np.arange(7) % 3 != 2
    power = amplitude**2
    coefficient = float(np.dot(photons[train], power[train]) / np.dot(power[train], power[train]))
    errors = coefficient*power - photons
    time_factor = -np.expm1(-kappa*_WANG_FIG2B_DRIVE_OFF_NS/2)
    force_scale = float(np.sqrt(coefficient)*kappa/(2*time_factor))
    return {
        "source": dict(WANG_QA_GAIN_SOURCE),
        "initial_transmon_level": 0,
        "fit_domain_instrument_amplitude_au": [0., .06],
        "calibration_square_pulse_ns": _WANG_FIG2B_DRIVE_OFF_NS,
        "peak_photons_per_instrument_amplitude_squared": coefficient,
        "effective_force_per_ns_per_instrument_amplitude": force_scale,
        "train_count": int(train.sum()),
        "holdout_count": int((~train).sum()),
        "holdout_rmse_peak_photons": float(np.sqrt(np.mean(errors[~train]**2))),
    }


def wang_qa_calibration():
    """Replay the Q_A linewidth and drive fits with same-device spectroscopy."""
    measured = _wang_samples(_WANG_FIG2B_FILE, WANG_QA_SOURCE)
    fit = fit_ringdown(np.asarray(measured["t"])*1000, measured["photon_exp"], _WANG_FIG2B_DRIVE_OFF_NS)
    kappa = fit["energy_decay_per_ns"]
    return {
        "schema": "emulateqpu.readout-reference.v1",
        "scope": "Measured public reference device",
        "source": dict(WANG_QA_SOURCE),
        "published_table_I": dict(WANG_QA_PUBLISHED),
        "fit": fit,
        "square_drive_fit": _wang_qa_drive_fit(kappa),
        "free_decay_retained_fraction": {str(delay): float(np.exp(-kappa*delay)) for delay in (300, 1000)},
        "unconstrained": ["input_port_decay_fraction", "higher_level_dispersive_shifts", "receiver_efficiency",
                          "photon_resolved_transition_rates"],
    }


def wang_qa_pole(qubit, levels, *, input_fraction, higher_level_shifts_MHz):
    """Translate the fitted linewidth and published shifts into a solver pole."""
    if not isinstance(qubit, str) or not qubit or type(levels) is not int or not 2 <= levels <= 32:
        raise ValueError("Provide a qubit label and 2 to 32 retained resonator Fock levels")
    if (isinstance(input_fraction, bool)
            or not isinstance(input_fraction, (int, float)) or not 0 < input_fraction <= 1):
        raise ValueError("Declare the assumed input-port fraction in (0, 1]")
    extra = np.asarray(higher_level_shifts_MHz, dtype=float)
    if extra.ndim != 1 or not np.isfinite(extra).all():
        raise ValueError("Declare higher-level dispersive shifts explicitly in MHz")
    kappa = wang_qa_calibration()["fit"]["energy_decay_per_ns"]
    return {
        "name": f"r_{qubit}",
        "levels": levels,
        "frequency_GHz": WANG_QA_PUBLISHED["readout_frequency_GHz"],
        "energy_decay_per_ns": kappa,
        "input_decay_per_ns": kappa*input_fraction,
        "dispersive_shifts_MHz": {qubit: [0.0, WANG_QA_PUBLISHED["readout_shift_1_minus_0_MHz"], *extra.tolist()]},
    }


def wang_qa_paired_request(*, input_fraction, level_2_shift_MHz):
    """Build a low-occupation two-window experiment on a public reference model."""
    from ._engine.model import _local
    from .contracts import example_request, validate_request

    report = wang_qa_calibration()
    published = report["published_table_I"]
    qubit = "q0"
    ncut = 32
    target_frequencies = np.array([published["qubit_f01_GHz"], published["qubit_f12_GHz"]])
    spectrum_fit = least_squares(
        lambda energies: np.diff(_local(*energies, 3, ncut)[0]) - target_frequencies,
        [.108, 29.7], bounds=([.02, 2.0], [1.0, 100.0]),
        gtol=1e-12, xtol=1e-12, ftol=1e-12,
    )
    if not spectrum_fit.success or np.max(np.abs(spectrum_fit.fun)) > 1e-7:
        raise ValueError("Could not fit the Q_A reference transmon spectrum")
    charging, josephson = map(float, spectrum_fit.x)
    pole = wang_qa_pole(qubit, 12, input_fraction=input_fraction, higher_level_shifts_MHz=[level_2_shift_MHz])
    instrument_amplitude = .005
    drive_force = report["square_drive_fit"]["effective_force_per_ns_per_instrument_amplitude"] * instrument_amplitude
    drive = {
        "resonator": pole["name"],
        "frequency_GHz": pole["frequency_GHz"],
        "amplitude_sqrt_photons_per_ns": float(drive_force / np.sqrt(pole["input_decay_per_ns"])),
    }
    window = {
        "model": "persistent_dispersive", "outcome": "unconditional",
        "duration_ns": 1000., "drive_duration_ns": 1000., "drives": [drive],
    }
    reference = {
        "scope": "Wang Q_A low-occupation public reference calculation",
        "calibration_report_sha256": digest(report),
        "ringdown_source": report["source"],
        "square_drive_source": report["square_drive_fit"]["source"],
        "assumptions": {
            "input_port_decay_fraction": float(input_fraction),
            "dispersive_shift_level_2_MHz": float(level_2_shift_MHz),
            "coherent_instrument_amplitude_au": instrument_amplitude,
        },
    }
    request = example_request()
    request.pop("schedule")
    request["name"] = "wang-qa-paired-readout"
    request["device"].update(parameter_origin="supplied_fit", topology=[], cell={
        "schema": "emulateqpu.chain.cell.v1", "name": "Wang Q_A low-level transmon model",
        "mode_labels": [qubit], "mode_roles": ["data"], "EC_matrix_GHz": [[charging]],
        "EJ_idle_GHz": [josephson], "idle_flux_Phi0": [0.], "ncut": ncut,
        "lines": {}, "parameter_origin": "supplied_fit",
        "provenance": {"source": WANG_QA_SOURCE["publication"], "table_I_fit_GHz": target_frequencies.tolist()},
    })
    request["model"].update(dimensions=[3], encoding={"kind": "bare", "labels": ["0"]})
    request["initial"]["labels"] = ["0"]
    request["measurement"] = None
    request["purpose"] = "Demonstrate residual readout photons in a low-occupation public chip reference model"
    request["program"] = {
        "readout_memory": {"poles": [pole], "reference": reference},
        "operations": [
            {"op": "measure", "key": "first", "qubits": [qubit], "instrument": window},
            {"op": "observe", "label": "first_window_end"},
            {"op": "wait", "duration_ns": 300.},
            {"op": "observe", "label": "second_window_start"},
            {"op": "measure", "key": "second", "qubits": [qubit], "instrument": deepcopy(window)},
            {"op": "observe", "label": "second_window_end"},
        ],
    }
    return validate_request(request)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", choices=("wang-qa", "connolly"), default="wang-qa",
                        help="Reference device whose public data is replayed")
    parser.add_argument("--output", type=Path, help="Save the fit report to a fresh JSON path")
    parser.add_argument("--request-output", type=Path, help="Save a runnable paired-readout request")
    parser.add_argument("--input-fraction", type=float, help="Assumed fraction of pole damping through its input port")
    parser.add_argument("--level-2-shift-MHz", type=float, help="Assumed resonator shift at transmon level 2")
    args = parser.parse_args(argv)
    try:
        outputs = [path for path in (args.output, args.request_output) if path is not None]
        if any(path.exists() or path.is_symlink() for path in outputs) or len(set(p.resolve() for p in outputs)) != len(outputs):
            raise ValueError("Provide distinct fresh output paths")
        if args.reference == "connolly":
            from .readout_transition_calibration import connolly_transition_calibration

            if args.request_output is not None or args.input_fraction is not None or args.level_2_shift_MHz is not None:
                raise ValueError("Paired readout request generation uses the Wang Q_A reference")
            report = connolly_transition_calibration()
            if args.output is not None:
                atomic_json(args.output, report)
            else:
                print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.request_output is not None:
            if args.input_fraction is None or args.level_2_shift_MHz is None:
                raise ValueError("A paired request needs both --input-fraction and --level-2-shift-MHz")
            request = wang_qa_paired_request(input_fraction=args.input_fraction, level_2_shift_MHz=args.level_2_shift_MHz)
            atomic_json(args.request_output, request)
        elif args.input_fraction is not None or args.level_2_shift_MHz is not None:
            raise ValueError("Model assumptions require --request-output")
        if args.output is not None:
            atomic_json(args.output, wang_qa_calibration())
        elif args.request_output is None:
            print(json.dumps(wang_qa_calibration(), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
