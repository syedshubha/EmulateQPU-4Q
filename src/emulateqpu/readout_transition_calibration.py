"""Fit a photon-conditioned leakage law to a public transmon reference."""

from hashlib import sha256
from importlib.resources import files
import json

import numpy as np

CONNOLLY_SOURCE = {
    'publication': 'https://doi.org/10.48550/arXiv.2506.05306',
    'version': 'https://arxiv.org/pdf/2506.05306v1',
    'pdf_sha256': '77021ced6f9fe60579168952dcbb0b1c5ef6a202741a9634b72f8eecabc6332f',
    'figure': 'Figure 2(e), left panel, PDF page 3',
    'license': 'CC-BY-4.0',
    'attribution': 'Thomas Connolly and coauthors, Full characterization of measurement-induced transitions of a superconducting qubit',
}
CONNOLLY_OPERATING_POINT = {
    'qubit_f01_GHz': .758,
    'charging_energy_GHz': .036,
    'resonator_frequency_GHz': 9.227,
    'probe_frequency_GHz': 9.280,
    'resonator_linewidth_MHz': 1.80,
    'dispersive_shift_magnitude_MHz': .90,
}
MAX_FIT_MEAN_PHOTONS = 30
_MARKER_SHA256 = 'd26edd87c363845a8ad6712a56615cf6342e87ffadd2b3bbbaf2ffe072b66029'


def _log_axis_values(coordinates, ticks):
    (x0, v0), (x1, v1) = ticks
    return v0*np.exp(np.log(v1/v0)*(coordinates-x0)/(x1-x0))


def connolly_transition_calibration():
    """Fit the low-power rate law and replay its interleaved held-out observations."""
    raw = files('emulateqpu').joinpath('examples', 'connolly_2025_fig2e_markers.json').read_bytes()
    if sha256(raw).hexdigest() != _MARKER_SHA256:
        raise ValueError('Bundled Connolly Fig. 2(e) vector markers failed their SHA-256 check')
    markers = json.loads(raw)
    point = CONNOLLY_OPERATING_POINT
    results = []
    for transition, coords in sorted(markers['observed_rate_markers_pdf_pt'].items()):
        coordinates = np.asarray(coords)
        stark_shift = 1000*point['qubit_f01_GHz']*_log_axis_values(coordinates[:, 0], markers['x_ticks_pdf_pt'])
        photons = stark_shift/point['dispersive_shift_magnitude_MHz']
        rates = 1e-6*_log_axis_values(coordinates[:, 1], markers['y_ticks_pdf_pt'])
        low_power = photons <= MAX_FIT_MEAN_PHOTONS
        holdout = low_power & (np.arange(len(photons)) % 5 == 2)
        train = low_power & ~holdout
        log_slopes = np.log(rates[train]/photons[train])
        slope = float(np.exp(log_slopes.mean()))
        predicted = slope*photons
        relative = (predicted[holdout]-rates[holdout])/rates[holdout]
        src, dst = map(int, transition.split('->'))
        results.append({
            'from_level': src,
            'to_level': dst,
            'rate_per_ns_per_photon': slope,
            'fit_log_slope_standard_error': float(log_slopes.std(ddof=1)/np.sqrt(train.sum())),
            'train_count': int(train.sum()),
            'holdout_count': int(holdout.sum()),
            'holdout_relative_rmse': float(np.sqrt(np.mean(relative**2))),
            'measured_mean_photons_in_fit_band': [float(photons[low_power][0]), float(photons[low_power][-1])],
            'high_power_median_observed_to_predicted': float(np.median(rates[photons >= 75]/predicted[photons >= 75])),
        })
    return {
        'schema': 'emulateqpu.readout-reference.v1',
        'scope': 'Measured public reference device',
        'source': {**CONNOLLY_SOURCE, 'vector_markers_sha256': _MARKER_SHA256},
        'operating_point': dict(point),
        'maximum_usable_mean_photons': MAX_FIT_MEAN_PHOTONS,
        'fit_kind': 'Zero-vacuum linear photon rate fitted to transcribed PDF vector data markers',
        'fit': results,
        'unconstrained': ['same rate law on other devices', 'rates at higher drive power', 'higher-level cavity shifts',
                          'input-port coupling fraction', 'receiver efficiency'],
    }


def connolly_reference_transitions(qubit, resonator, photon_levels):
    """Export partial rates for explicitly labeled simulations of this reference."""
    if any(not isinstance(label, str) or not label for label in (qubit, resonator)):
        raise ValueError('Provide explicit qubit and resonator labels')
    if type(photon_levels) is not int or not 2 <= photon_levels <= MAX_FIT_MEAN_PHOTONS+1:
        raise ValueError(f'Reference rates require 2 to {MAX_FIT_MEAN_PHOTONS+1} Fock levels')
    report = connolly_transition_calibration()
    transitions = [{
        'qubit': qubit, 'resonator': resonator,
        'from_level': row['from_level'], 'to_level': row['to_level'],
        'photons_lost': 1,
        'rates_per_ns': [row['rate_per_ns_per_photon']*n for n in range(photon_levels)],
    } for row in report['fit']]
    return {'transitions': transitions, 'reference': report}
