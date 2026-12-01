"""Unit tests for the matrix multiplication solver."""

import numpy as np
import pytest
from mcp_math_tools.tools.matrix import multiply_matrices


def test_matrix_multiplication_2x2():
    """Test standard 2x2 matrix multiplication."""
    matrix_a = [[1.0, 2.0], [3.0, 4.0]]
    matrix_b = [[5.0, 6.0], [7.0, 8.0]]
    expected = [[19.0, 22.0], [43.0, 50.0]]

    result = multiply_matrices(matrix_a, matrix_b)
    assert np.allclose(result["result"], expected, atol=1e-7)
    assert result["shape"] == [2, 2]


def test_matrix_multiplication_rectangular():
    """Test multiplication of rectangular matrices (2x3 @ 3x2 -> 2x2)."""
    matrix_a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    matrix_b = [[7.0, 8.0], [9.0, 1.0], [2.0, 3.0]]
    expected = [[31.0, 19.0], [85.0, 55.0]]

    result = multiply_matrices(matrix_a, matrix_b)
    assert np.allclose(result["result"], expected, atol=1e-7)
    assert result["shape"] == [2, 2]


def test_matrix_multiplication_incompatible_dimensions():
    """Test that incompatible matrix dimensions raise ValueError."""
    matrix_a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]  # 2x3
    matrix_b = [[1.0, 2.0], [3.0, 4.0]]            # 2x2
    with pytest.raises(ValueError, match="Incompatible matrix dimensions"):
        multiply_matrices(matrix_a, matrix_b)


def test_matrix_multiplication_invalid_non_2d():
    """Test that non-2D matrices raise ValueError."""
    matrix_a = [1.0, 2.0, 3.0]  # 1D
    matrix_b = [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError, match="must be 2-dimensional"):
        multiply_matrices(matrix_a, matrix_b)


def test_matrix_multiplication_empty_matrix():
    """Test that an empty matrix raises ValueError."""
    with pytest.raises(ValueError, match="cannot have empty dimensions|must be 2-dimensional"):
        multiply_matrices([], [[1.0, 2.0], [3.0, 4.0]])
