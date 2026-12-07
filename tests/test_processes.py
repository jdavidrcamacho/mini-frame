"""Tests for the assembled multi-output Gaussian processes."""

import numpy as np

from miniframe import kernels
from miniframe.BIGgp import BIGgp
from miniframe.SMALLgp import SMALLgp


def test_biggp_observations_follow_covariance_block_order():
    """The likelihood vector uses the paper's RV, R'HK, BIS block order."""
    t = np.arange(3.0)
    rv = np.array([1.0, 2.0, 3.0])
    rhk = np.array([4.0, 5.0, 6.0])
    bis = np.array([7.0, 8.0, 9.0])
    error = np.full(3, 0.1)
    gp = BIGgp(
        kernels.SquaredExponential,
        [None, None, None],
        t,
        rv,
        error,
        rhk,
        error,
        bis,
        error,
    )
    np.testing.assert_array_equal(gp.y, np.concatenate((rv, rhk, bis)))


def test_smallgp_single_model_retains_kernel_covariance():
    """A one-output SMALLgp must not collapse to measurement noise only."""
    t = np.array([0.0, 0.3, 0.8])
    y = np.zeros(3)
    error = np.full(3, 0.1)
    gp = SMALLgp(kernels.SquaredExponential, None, [None], t, y, error)
    covariance = gp.compute_matrix([1.2, 0.0, 1.0, 0.0, 0.0], ())
    assert covariance[0, 1] > 0.0
    np.testing.assert_allclose(covariance, covariance.T)


def test_biggp_covariance_is_symmetric_positive_definite():
    """Cross-covariance blocks form a valid joint covariance matrix."""
    t = np.linspace(0.0, 2.0, 5)
    zero = np.zeros_like(t)
    error = np.full_like(t, 0.05)
    gp = BIGgp(
        kernels.QuasiPeriodic,
        [None, None, None],
        t,
        zero,
        error,
        zero,
        error,
        zero,
        error,
    )
    parameters = [3.0, 1.2, 2.5, 0.01, 1.0, 0.3, 0.5, 0.8, 0.2]
    covariance = gp.compute_matrix(parameters)
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(covariance).min() > 0.0
