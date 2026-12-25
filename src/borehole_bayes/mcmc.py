"""Adaptive Metropolis sampling with convergence diagnostics."""
import numpy as np


def sample(log_prob, start, scale, n_keep=5000, n_warm=5000, n_chains=4, seed=0):
    """Return draws with shape (chains, n_keep, parameters) and mean acceptance rate.

    The proposal covariance adapts during warm-up only, so kept draws come from a fixed kernel.
    """
    start, scale = np.asarray(start, float), np.asarray(scale, float)
    d = start.size
    out, accepted = np.empty((n_chains, n_keep, d)), 0
    for c, ss in enumerate(np.random.SeedSequence(seed).spawn(n_chains)):
        rng = np.random.default_rng(ss)
        for _ in range(1000):
            x = start + scale * rng.normal(size=d)
            lp = log_prob(x)
            if np.isfinite(lp):
                break
        else:
            raise ValueError("no starting point with finite probability")
        chol, log_s = np.diag(scale), np.log(2.38 / np.sqrt(d))
        history = np.empty((n_warm, d))
        for i in range(n_warm + n_keep):
            prop = x + np.exp(log_s) * chol @ rng.normal(size=d)
            lq = log_prob(prop)
            ok = np.log(rng.random()) < lq - lp
            if ok:
                x, lp = prop, lq
            if i < n_warm:
                history[i] = x
                log_s += (float(ok) - 0.3) / np.sqrt(i + 1)
                if i >= 500 and i % 250 == 0:
                    cov = np.cov(history[i // 2:i].T) + 1e-10 * np.diag(scale**2)
                    chol = np.linalg.cholesky(cov)
            else:
                out[c, i - n_warm] = x
                accepted += ok
    return out, accepted / (n_chains * n_keep)


def split_rhat(draws):
    """Split R-hat for each parameter; values near 1 indicate agreement between chains."""
    c, n, d = draws.shape
    h = draws[:, : n // 2 * 2].reshape(2 * c, n // 2, d)
    w = h.var(axis=1, ddof=1).mean(axis=0)
    b = h.mean(axis=1).var(axis=0, ddof=1)
    m = n // 2
    return np.sqrt(((m - 1) / m * w + b) / w)


def effective_sample_size(draws):
    """Effective sample size using Geyer's initial positive sequence."""
    c, n, d = draws.shape
    x = draws - draws.mean(axis=1, keepdims=True)
    f = np.fft.rfft(x, 2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n].mean(axis=0) / n
    w = draws.var(axis=1, ddof=1).mean(axis=0)
    var = (n - 1) / n * w + draws.mean(axis=1).var(axis=0, ddof=1)
    rho = 1 - (w - acov) / var
    ess = np.empty(d)
    for j in range(d):
        pairs = rho[: n // 2 * 2, j].reshape(-1, 2).sum(axis=1)
        stop = np.argmax(pairs < 0) if (pairs < 0).any() else pairs.size
        ess[j] = c * n / max(2 * pairs[:stop].sum() - 1, 1 / np.log10(c * n))
    return ess
