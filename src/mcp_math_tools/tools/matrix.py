"""Matrix multiplication solver tool."""

from typing import Any
import numpy as np


def multiply_matrices(
    matrix_a: list[list[float]] | np.ndarray,
    matrix_b: list[list[float]] | np.ndarray,
) -> dict[str, Any]:
    """Multiply two matrices A and B (A @ B).

    Args:
        matrix_a: First matrix of shape (m, n).
        matrix_b: Second matrix of shape (n, p).

    Returns:
        Dictionary containing the resulting matrix and its shape.

    Raises:
        ValueError: If matrices are invalid, not 2-dimensional, or dimensionally incompatible.
    """
    try:
        mat_a = np.array(matrix_a, dtype=float)
        mat_b = np.array(matrix_b, dtype=float)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid matrix elements: {e}") from e

    if mat_a.ndim != 2 or mat_b.ndim != 2:
        raise ValueError(
            f"Both matrices must be 2-dimensional (got {mat_a.ndim}D and {mat_b.ndim}D)."
        )

    if (
        mat_a.shape[0] == 0
        or mat_a.shape[1] == 0
        or mat_b.shape[0] == 0
        or mat_b.shape[1] == 0
    ):
        raise ValueError("Matrices cannot have empty dimensions.")

    if mat_a.shape[1] != mat_b.shape[0]:
        raise ValueError(
            f"Incompatible matrix dimensions for multiplication: "
            f"matrix A shape {mat_a.shape} cannot multiply matrix B shape {mat_b.shape}. "
            f"Columns of A ({mat_a.shape[1]}) must match rows of B ({mat_b.shape[0]})."
        )

    result = mat_a @ mat_b

    return {
        "result": result.tolist(),
        "shape": list(result.shape),
    }
