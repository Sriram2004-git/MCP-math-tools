"""MCP Server implementation for mathematical tools."""

from mcp.server.mcpserver import MCPServer
from mcp_math_tools.tools.quadratic import solve_quadratic as _solve_quadratic
from mcp_math_tools.tools.eigenvalues import solve_eigenvalues as _solve_eigenvalues
from mcp_math_tools.tools.matrix import multiply_matrices as _multiply_matrices

mcp = MCPServer("mcp-math-tools")


@mcp.tool()
def solve_quadratic(a: float, b: float, c: float) -> dict:
    """Solve a quadratic equation ax^2 + bx + c = 0.

    Args:
        a: Coefficient of x^2 (must not be zero).
        b: Coefficient of x.
        c: Constant term.

    Returns:
        Dictionary with roots, discriminant, and root_type.
    """
    return _solve_quadratic(a, b, c)


@mcp.tool()
def solve_eigenvalues(matrix: list[list[float]]) -> dict:
    """Calculate the eigenvalues and eigenvectors of a square matrix.

    Args:
        matrix: A square 2D matrix as a nested list of floats.

    Returns:
        Dictionary with eigenvalues and eigenvectors.
    """
    return _solve_eigenvalues(matrix)


@mcp.tool()
def multiply_matrices(
    matrix_a: list[list[float]],
    matrix_b: list[list[float]],
) -> dict:
    """Multiply two matrices A and B (result = A @ B).

    Args:
        matrix_a: First matrix as a nested list (shape m x n).
        matrix_b: Second matrix as a nested list (shape n x p).

    Returns:
        Dictionary with the result matrix and its shape.
    """
    return _multiply_matrices(matrix_a, matrix_b)

def main():
    """Entry point for the MCP math tools server."""
    mcp.run()


if __name__ == "__main__":
    main()