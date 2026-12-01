"""Unit tests for the eigenvalue and eigenvector solver."""

import numpy as np
import pytest
from mcp_math_tools.tools.eigenvalues import solve_eigenvalues


def test_eigenvalues_diagonal_matrix():
    """Test eigenvalues of a simple 2x2 diagonal matrix."""
    matrix = [[2.0, 0.0], [0.0, 3.0]]
    result = solve_eigenvalues(matrix)
    eigenvalues = sorted(
        result["eigenvalues"],
        key=lambda x: (x.real if isinstance(x, complex) else x, x.imag if isinstance(x, complex) else 0.0),
    )
    assert np.allclose(eigenvalues, [2.0, 3.0], atol=1e-7)


def test_eigenvalues_and_eigenvector_relationship():
    """Test eigenvalues and verify Av = lambda * v on a symmetric 2x2 matrix."""
    matrix = [[1.0, 2.0], [2.0, 1.0]]
    result = solve_eigenvalues(matrix)
    eigenvalues = sorted(
        result["eigenvalues"],
        key=lambda x: (x.real if isinstance(x, complex) else x, x.imag if isinstance(x, complex) else 0.0),
    )
    # Characteristic equation: (1 - lambda)^2 - 4 = 0 => lambda = 3 or lambda = -1
    assert np.allclose(eigenvalues, [-1.0, 3.0], atol=1e-7)

    # Verify A @ v ≈ lambda * v for each eigenvector
    a_mat = np.array(matrix, dtype=float)
    eig_vals = np.array(result["eigenvalues"])
    eig_vecs = np.array(result["eigenvectors"])

    for i in range(len(eig_vals)):
        val = eig_vals[i]
        vec = eig_vecs[:, i]
        assert np.allclose(a_mat @ vec, val * vec, atol=1e-7)


def test_eigenvalues_invalid_non_square_matrix():
    """Test that a non-square matrix raises ValueError."""
    non_square = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    with pytest.raises(ValueError, match="must be square"):
        solve_eigenvalues(non_square)


def test_eigenvalues_empty_matrix():
    """Test that an empty matrix raises ValueError."""
    with pytest.raises(ValueError):
        solve_eigenvalues([])
    with pytest.raises(ValueError):
        solve_eigenvalues([[]])


def test_eigenvalues_invalid_elements():
    """Test that invalid non-numeric matrix elements raise ValueError."""
    invalid_matrix = [["a", "b"], ["c", "d"]]
    with pytest.raises(ValueError, match="Invalid matrix elements"):
        solve_eigenvalues(invalid_matrix)
