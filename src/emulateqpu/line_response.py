"""Carrier-resolved voltage transfer in the positive-frequency cosine convention."""

from __future__ import annotations

import numpy as np


def validate_transfer(table, modes):
    """Normalize a Cartesian complex table with axes (frequency, circuit mode)."""
    if set(table) != {'frequencies_GHz', 'real', 'imag'}:
        raise ValueError('Drive transfer table needs frequencies_GHz, real and imag')
    grid = np.asarray(table['frequencies_GHz'])
    if (grid.ndim != 1 or not len(grid) or grid.dtype.kind not in 'ifu'
            or not np.isfinite(grid).all() or np.any(grid <= 0) or np.any(np.diff(grid.astype(float)) <= 0)):
        raise ValueError('Drive transfer frequencies must be positive and strictly increasing')
    normalized = {'frequencies_GHz': grid.astype(float).tolist()}
    for part in ('real', 'imag'):
        values = np.asarray(table[part])
        if (values.dtype.kind not in 'ifu' or values.shape != (len(grid), modes)
                or not np.isfinite(values).all()):
            raise ValueError('Drive transfer requires one finite real and imaginary part per frequency and mode')
        normalized[part] = values.astype(float).tolist()
    return normalized


def drive_coefficients(cell, line, frequency_GHz):
    """Interpolate real and imaginary components at the carrier. Refuse extrapolation."""
    transfer = cell['drive_lines'][line]
    if isinstance(transfer, list):
        return np.asarray(transfer)
    grid = transfer['frequencies_GHz']
    frequency = float(frequency_GHz)
    k = int(np.searchsorted(grid, frequency))
    if k < len(grid) and grid[k] == frequency:
        return np.asarray(transfer['real'][k]) + 1j*np.asarray(transfer['imag'][k])
    if k == 0 or k == len(grid):
        raise ValueError(f'Carrier for {line} falls outside its measured transfer band')
    fraction = (frequency-grid[k-1])/(grid[k]-grid[k-1])
    def blend(part):
        return (1-fraction)*np.asarray(transfer[part][k-1]) + fraction*np.asarray(transfer[part][k])
    return blend('real') + 1j*blend('imag')
