# mini-frame

[![GitHub Actions](https://github.com/jdavidrcamacho/mini-frame/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/jdavidrcamacho/mini-frame/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`mini-frame` implements multi-output Gaussian-process models for jointly
analysing stellar radial velocities and activity indicators. The `BIGgp`
implementation follows the latent-process construction of
[Rajpaul et al. (2015)](https://academic.oup.com/mnras/article/452/3/2269/1079217),
while `SMALLgp` supports the extension involving the latent process and its
first two derivatives described by
[Jones et al. (2017)](https://arxiv.org/abs/1711.01318).

The project is research software. Validate priors, units, kernel choices, and
inference settings for your particular data before drawing scientific
conclusions.

---
## Installation

mini-frame requires Python 3.11–3.14. Once the release is available on PyPI,
install it with:

```bash
python -m pip install miniframe
```

To install the optional dependencies used by the examples, run
`python -m pip install "miniframe[examples]"`.

For development from a checkout, use [Poetry](https://python-poetry.org/):

```bash
poetry install
```

Plotting and sampling tools are optional:

```bash
poetry install --extras examples
```

For a regular package installation after building a wheel:

```bash
poetry build
python -m pip install dist/miniframe-*.whl
```

---
## Quick start

```python
import numpy as np

from miniframe import kernels
from miniframe.BIGgp import BIGgp

t = np.linspace(0.0, 10.0, 20)
rv = np.zeros_like(t)
rhk = np.zeros_like(t)
bis = np.zeros_like(t)
error = np.full_like(t, 0.1)

gp = BIGgp(
    kernels.QuasiPeriodic,
    [None, None, None],
    t,
    rv,
    error,
    rhk,
    error,
    bis,
    error,
)

# ell_e, ell_p, period, white noise, Vc, Vr, Lc, Bc, Br
parameters = [20.0, 1.0, 5.0, 0.01, 1.0, 0.2, 0.5, 0.8, 0.1]
covariance = gp.compute_matrix(parameters)
```

The observable order is always **RV, R′HK, BIS**, matching the covariance
block order in the Rajpaul model. Kernel white noise is interpreted as a
standard deviation and is therefore squared internally. Measurement errors
passed to a GP object are also standard deviations.

---
## Development

The Makefile provides the same entry points used by CI:

```bash
make fix-static       # apply safe lint fixes and formatting
make check-static     # formatting, lint, typing, and module docstrings
make run-tests        # unit tests with coverage
make run-examples     # headless examples; writes clearly named PNG files
make check-package    # build and validate wheel/sdist metadata
make check-all        # all checks except the long sampling example
```

The plotting examples use the bundled SOAP 2.0 dataset and save their figures
under `examples/output/`. That generated directory is ignored by Git. The MCMC
example is kept separate because it is intentionally expensive.

---
## Model notes

Both included kernels are stationary and use the lag `r = t1 - t2`. Their
analytic derivatives are tested against finite differences through fourth
order. White observation noise is added only to undifferentiated
auto-covariances; differentiating discrete white noise would not define a
valid smooth latent-process covariance.

Bug reports and contributions belong in the
[GitHub project](https://github.com/jdavidrcamacho/mini-frame).

---
## AI disclaimer

This project uses AI-assisted development tools. AI agents have operated
autonomously on multi-step tasks, while a human reviewed their output and
diffs, resolved conflicts, and approved merges. Final decisions and
responsibility remain with the human maintainers.
