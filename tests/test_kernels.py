"""Regression tests for analytic covariance derivatives."""

import numpy as np
import pytest

from miniframe import kernels


@pytest.mark.parametrize(
    ("base", "derivatives"),
    [
        (
            kernels.SquaredExponential(1.7, 0.3),
            (
                kernels.dSE_dt1(1.7, 0.3),
                kernels.dSE_dt2(1.7, 0.3),
                kernels.ddSE_dt2dt1(1.7, 0.3),
                kernels.dddSE_dt2ddt1(1.7, 0.3),
                kernels.dddSE_ddt2dt1(1.7, 0.3),
                kernels.ddddSE_ddt2ddt1(1.7, 0.3),
            ),
        ),
        (
            kernels.QuasiPeriodic(1.7, 0.9, 2.4, 0.3),
            (
                kernels.dQP_dt1(1.7, 0.9, 2.4, 0.3),
                kernels.dQP_dt2(1.7, 0.9, 2.4, 0.3),
                kernels.ddQP_dt2dt1(1.7, 0.9, 2.4, 0.3),
                kernels.dddQP_dt2ddt1(1.7, 0.9, 2.4, 0.3),
                kernels.dddQP_ddt2dt1(1.7, 0.9, 2.4, 0.3),
                kernels.ddddQP_ddt2ddt1(1.7, 0.9, 2.4, 0.3),
            ),
        ),
    ],
)
def test_stationary_kernel_derivative_signs(base, derivatives):
    """Analytic derivatives agree with finite differences through order four."""
    r = np.array([-0.71, -0.2, 0.31, 0.83])
    step = 2e-4

    def difference(function, values):
        return (function(values + step) - function(values - step)) / (2 * step)

    d1, d2, dd, ddd1, ddd2, dddd = derivatives
    np.testing.assert_allclose(d1(r), difference(base, r), rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(d2(r), -d1(r), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dd(r), difference(d2, r), rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(ddd1(r), difference(dd, r), rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(ddd2(r), -ddd1(r), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dddd(r), difference(ddd2, r), rtol=2e-4, atol=2e-4)


def test_white_noise_is_not_differentiated():
    """Independent observation noise must not appear in GP derivatives."""
    lag = np.zeros((3, 3))
    smooth = kernels.ddQP_dt2dt1(1.7, 0.9, 2.4, 0.0)(lag)
    noisy = kernels.ddQP_dt2dt1(1.7, 0.9, 2.4, 4.0)(lag)
    np.testing.assert_allclose(noisy, smooth)


def test_white_noise_is_not_added_to_vector_evaluation():
    """Kernel vectors are cross-covariances, so they contain no diagonal noise."""
    lag = np.zeros(3)
    np.testing.assert_allclose(kernels.SquaredExponential(1.2, 2.0)(lag), 1.0)
