from miniframe.kernels import SquaredExponential


def test_SE():
    assert SquaredExponential(1.0, 0.0)(0.0) == 1.0
