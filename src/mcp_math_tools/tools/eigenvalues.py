"""Eigenvalue and eigenvector solver tool."""

from typing import Any
import numpy as np


def solve_eigenvalues(matrix: list[list[float]] | np.ndarray) -> dict[str, Any]:
    """Calculate the eigenvalues and eigenvectors of a square matrix.

    Args:
        matrix: A square 2D matrix (nested list or NumPy array).

    Returns:
        Dictionary containing eigenvalues and eigenvectors.

    Raises:
        ValueError: If the matrix is empty, not 2-dimensional, or not square.
    """
    try:
        mat = np.array(matrix, dtype=float)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid matrix elements: {e}") from e

    if mat.ndim != 2:
        raise ValueError(f"Matrix must be 2-dimensional, got {mat.ndim} dimensions.")

    rows, cols = mat.shape
    if rows == 0 or cols == 0:
        raise ValueError("Matrix cannot be empty.")
    if rows != cols:
        raise ValueError(f"Matrix must be square, got shape ({rows}, {cols}).")

    eigenvalues, eigenvectors = np.linalg.eig(mat)

    if np.all(np.isreal(eigenvalues)):
        eigenvalues = eigenvalues.real
    if np.all(np.isreal(eigenvectors)):
        eigenvectors = eigenvectors.real

    return {
        "eigenvalues": eigenvalues.tolist(),
        "eigenvectors": eigenvectors.tolist(),
    }
