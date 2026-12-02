"""Recover T1 and T2 from (noisy) measurement data, as in hardware calibration."""

import numpy as np
from scipy.optimize import curve_fit


def _exp_decay(t, a, tau, c):
    return a * np.exp(-t / tau) + c


def _damped_cosine(t, a, tau, omega, phi, c):
    return a * np.exp(-t / tau) * np.cos(omega * t + phi) + c


def fit_t1(times, p1):
    """Fit P1(t) = a * exp(-t/T1) + c. Returns (T1, uncertainty)."""
    guess = (p1[0] - p1[-1], times[-1] / 3, p1[-1])
    params, cov = curve_fit(_exp_decay, times, p1, p0=guess, maxfev=10_000)
    return params[1], np.sqrt(cov[1, 1])


def fit_ramsey(times, p1, detuning_guess):
    """Fit a decaying oscillation. Returns (T2, uncertainty, fitted frequency)."""
    guess = (0.5, times[-1] / 3, detuning_guess, 0.0, 0.5)
    params, cov = curve_fit(_damped_cosine, times, p1, p0=guess, maxfev=20_000)
    return abs(params[1]), np.sqrt(cov[1, 1]), abs(params[2])
