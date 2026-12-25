import sys
from pathlib import Path

import numpy as np
import pytest

import borehole_bayes as bb

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from observation_window import A, D, RADIUS, TC, TF, experiment  # noqa: E402


def test_late_time_limit_is_horner():
    dt = 1e6
    t = bb.recovery_temperature(dt, TF, A, D, 1e6, RADIUS)
    assert t == pytest.approx(TF - A * np.log(2), rel=1e-6)


def test_diffusivity_is_not_identifiable_late():
    dt = np.array([1e5, 2e5])
    a = bb.recovery_temperature(dt, TF, A, D, TC, RADIUS)
    b = bb.recovery_temperature(dt, TF, A, 2 * D, TC, RADIUS)
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_recovery_is_monotonic_towards_formation_temperature():
    t = bb.recovery_temperature(np.linspace(1, 2000, 500), TF, A, D, TC, RADIUS)
    assert np.all(np.diff(t) > 0) and t[-1] < TF


def test_horner_exact_on_horner_data():
    dt = np.linspace(5, 50, 10)
    tf, amp = bb.horner_estimate(dt, 200 - 10 * np.log((8 + dt) / dt), 8)
    assert (tf, amp) == pytest.approx((200, 10))


def test_sampler_on_known_gaussian():
    cov = np.array([[1, 0.8], [0.8, 2]])
    prec = np.linalg.inv(cov)
    draws, acc = bb.sample(lambda x: -0.5 * x @ prec @ x, [0, 0], [1, 1], n_keep=15000, n_warm=3000)
    np.testing.assert_allclose(np.cov(draws.reshape(-1, 2).T), cov, rtol=0.1)
    assert 0.15 < acc < 0.5 and bb.split_rhat(draws).max() < 1.02


def test_ess_of_independent_and_correlated_draws():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4, 5000, 1))
    assert bb.effective_sample_size(z)[0] == pytest.approx(20000, rel=0.15)
    x = z.copy()
    for i in range(1, 5000):
        x[:, i] = 0.9 * x[:, i - 1] + z[:, i]
    assert bb.effective_sample_size(x)[0] == pytest.approx(20000 * 0.1 / 1.9, rel=0.25)


def test_posterior_covers_truth_and_narrows_with_window():
    widths = []
    for hours in (6, 72):
        _, _, draws, _ = experiment(hours)
        assert bb.split_rhat(draws).max() < 1.05
        lo, hi = np.quantile(draws[..., 0], [0.005, 0.995])
        assert lo < TF < hi
        widths.append(hi - lo)
    assert widths[1] < widths[0]


def test_out_of_range_has_zero_probability():
    assert bb.log_posterior([-5, 0, 0], np.ones(1), np.ones(1), 1, 1, 1) == -np.inf
