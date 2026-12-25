"""How long must recovery be observed before formation temperature is known? Synthetic data."""
import numpy as np

import borehole_bayes as bb

TF, A, D, TC, RADIUS, SIGMA = 240.0, 25.0, 4e-3, 12.0, 0.15, 0.5


def experiment(hours, seed=0, **kw):
    dt = np.linspace(1.0, hours, 24)
    data = bb.recovery_temperature(dt, TF, A, D, TC, RADIUS)
    data = data + np.random.default_rng(seed).normal(0, SIGMA, dt.size)
    draws, acc = bb.sample(lambda th: bb.log_posterior(th, dt, data, TC, RADIUS, SIGMA),
                           [data.max() + 10, np.log(20), np.log(4e-3)], [5, 0.2, 0.2], **kw)
    return dt, data, draws, acc


if __name__ == "__main__":
    print(f"true formation temperature {TF:.0f} C")
    print("window (h)  Horner   posterior mean  95% interval       corr(lnA,lnD)  max R-hat  min ESS")
    for hours in (6, 12, 24, 72):
        dt, data, draws, _ = experiment(hours)
        flat = draws.reshape(-1, 3)
        lo, hi = np.quantile(flat[:, 0], [0.025, 0.975])
        print(f"{hours:9d}  {bb.horner_estimate(dt, data, TC)[0]:7.1f}  {flat[:, 0].mean():13.1f}  "
              f"[{lo:6.1f}, {hi:6.1f}]  {np.corrcoef(flat[:, 1], flat[:, 2])[0, 1]:12.2f}  "
              f"{bb.split_rhat(draws).max():9.3f}  {bb.effective_sample_size(draws).min():7.0f}")
