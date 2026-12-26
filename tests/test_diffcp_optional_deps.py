"""Test that DIFFCP works with torch-only or jax-only (not requiring both)."""

import sys
from contextlib import contextmanager
from unittest import mock

import cvxpy as cp
import numpy as np
import pytest


@contextmanager
def _not_installed(package):
    """Import cvxpylayers again, as if ``package`` were not installed."""
    # Load the compiled dependencies first, they can't be loaded twice.
    import cvxpylayers.interfaces.diffcp_if  # noqa: F401

    with mock.patch.dict(sys.modules, {package: None}):
        for name in list(sys.modules):
            if name.startswith(f"{package}."):
                sys.modules[name] = None
            elif name.partition(".")[0] == "cvxpylayers":
                del sys.modules[name]
        yield


def _min_norm_problem():
    """Minimize ||x||^2 subject to Ax = b."""
    x = cp.Variable(2)
    A = cp.Parameter((1, 2))
    b = cp.Parameter(1)
    return cp.Problem(cp.Minimize(cp.sum_squares(x)), [A @ x == b]), [A, b], [x]


def test_diffcp_torch_without_jax():
    """Test that PyTorch CvxpyLayer with DIFFCP works without JAX installed."""
    torch = pytest.importorskip("torch")

    with _not_installed("jax"):
        from cvxpylayers.torch import CvxpyLayer

        problem, parameters, variables = _min_norm_problem()
        layer = CvxpyLayer(problem, parameters, variables, solver="DIFFCP")

        A = torch.tensor([[1.0, 1.0]], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
        (x,) = layer(A, b)
        x.sum().backward()

    np.testing.assert_allclose(x.detach().numpy(), [1.0, 1.0], atol=1e-3)
    np.testing.assert_allclose(A.grad.numpy(), [[-1.0, -1.0]], atol=1e-3)
    np.testing.assert_allclose(b.grad.numpy(), [1.0], atol=1e-3)


def test_diffcp_jax_without_torch():
    """Test that JAX CvxpyLayer with DIFFCP works without PyTorch installed."""
    jax = pytest.importorskip("jax")

    with _not_installed("torch"):
        from cvxpylayers.jax import CvxpyLayer

        problem, parameters, variables = _min_norm_problem()
        layer = CvxpyLayer(problem, parameters, variables, solver="DIFFCP")

        A = jax.numpy.array([[1.0, 1.0]])
        b = jax.numpy.array([2.0])
        (x,) = layer(A, b)
        dA, db = jax.grad(lambda A, b: layer(A, b)[0].sum(), argnums=(0, 1))(A, b)

    np.testing.assert_allclose(x, [1.0, 1.0], atol=1e-3)
    np.testing.assert_allclose(dA, [[-1.0, -1.0]], atol=1e-3)
    np.testing.assert_allclose(db, [1.0], atol=1e-3)
