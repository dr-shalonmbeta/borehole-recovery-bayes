# borehole-recovery-bayes

Estimates undisturbed formation temperature from readings taken while a well warms up after drilling, and shows how the answer depends on how long you watch.

## What it does

- Line-source recovery model with a finite circulation time
- Classical Horner extrapolation for comparison
- Adaptive Metropolis sampling with split R-hat and effective sample size
- Exposes the trade-off between heat extraction and diffusivity, which the data constrain poorly

## Example result

Synthetic data, true temperature 240 C, noise 0.5 C:

| Window (h) | Horner | Posterior mean | 95% interval |
|---|---|---|---|
| 6 | 228.5 | 241.5 | 237.7 to 245.6 |
| 12 | 232.6 | 240.2 | 238.6 to 241.9 |
| 24 | 235.3 | 239.9 | 239.0 to 240.7 |
| 72 | 237.5 | 239.8 | 239.4 to 240.3 |

Horner extrapolation reads low at early times. These intervals contain the true value because the synthetic data come from the same line-source model that is fitted.

When the well has a finite radius and holds a column of water, the same method gives intervals that are too narrow and centred too low, and the fit can still look good. See [When a good fit gives the wrong temperature](https://doi.org/10.6084/m9.figshare.35493043).

## Limits

Purely conductive recovery, known noise level, and a constant heat-extraction rate during circulation. The intervals do not account for error in the model itself. Wells with internal flow need a different model.

## Install and run

```bash
python -m pip install -e ".[dev]"
pytest
python examples/observation_window.py
```

## Licence

MIT
