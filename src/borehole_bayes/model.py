"""Line-source model of borehole temperature recovery.

Circulation for a time tc removes heat at a constant rate per unit length. By superposition,
a time dt after circulation stops, at radius a,

    T(dt) = Tf - A [ E1(a^2 / 4 D (tc + dt)) - E1(a^2 / 4 D dt) ],   A = q / (4 pi k).

For dt >> a^2 / D the diffusivity D cancels: T ~ Tf - A ln((tc + dt) / dt), the Horner form.
"""
import numpy as np
from scipy.special import exp1


def recovery_temperature(dt, tf, amplitude, diffusivity, tc, radius):
    """Temperature (same units as tf) at times dt > 0 after circulation stops."""
    dt = np.asarray(dt, float)
    s = radius**2 / (4 * diffusivity)
    return tf - amplitude * (exp1(s / (tc + dt)) - exp1(s / dt))


def horner_estimate(dt, temperature, tc):
    """Least-squares Horner extrapolation; returns (formation temperature, amplitude)."""
    slope, intercept = np.polyfit(np.log((tc + np.asarray(dt)) / dt), temperature, 1)
    return intercept, -slope


def log_posterior(theta, dt, temperature, tc, radius, sigma,
                  tf_range=(0.0, 500.0), log_d_prior=(np.log(4e-3), 0.4)):
    """theta = (Tf, ln A, ln D); times in hours, lengths in metres, D in m^2/h.

    Priors: uniform on Tf, flat on ln A in (-3, 7), normal on ln D. The default centre,
    4e-3 m^2/h (about 1.1e-6 m^2/s), is typical of rock.
    """
    tf, log_a, log_d = theta
    if not tf_range[0] < tf < tf_range[1] or not -3 < log_a < 7 or abs(log_d) > 30:
        return -np.inf
    r = temperature - recovery_temperature(dt, tf, np.exp(log_a), np.exp(log_d), tc, radius)
    return -0.5 * np.sum((r / sigma) ** 2) - 0.5 * ((log_d - log_d_prior[0]) / log_d_prior[1]) ** 2
