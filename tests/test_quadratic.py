"""Unit tests for the quadratic equation solver."""

import math
import pytest
from mcp_math_tools.tools.quadratic import solve_quadratic


def test_quadratic_two_distinct_real_roots():
    """Test x^2 - 5x + 6 = 0 gives roots 2 and 3."""
    result = solve_quadratic(1, -5, 6)
    assert result["root_type"] == "two_distinct_real_roots"
    assert result["discriminant"] == 1
    roots = sorted(result["roots"])
    assert len(roots) == 2
    assert math.isclose(roots[0], 2.0, rel_tol=1e-7)
    assert math.isclose(roots[1], 3.0, rel_tol=1e-7)


def test_quadratic_repeated_real_root():
    """Test x^2 - 4x + 4 = 0 gives repeated root 2."""
    result = solve_quadratic(1, -4, 4)
    assert result["root_type"] == "one_repeated_real_root"
    assert result["discriminant"] == 0
    assert len(result["roots"]) == 1
    assert math.isclose(result["roots"][0], 2.0, rel_tol=1e-7)


def test_quadratic_complex_roots():
    """Test x^2 + 1 = 0 gives complex roots +1j and -1j."""
    result = solve_quadratic(1, 0, 1)
    assert result["root_type"] == "complex_roots"
    assert result["discriminant"] == -4
    assert len(result["roots"]) == 2
    roots = result["roots"]
    real_parts = [r.real for r in roots]
    imag_parts = sorted([r.imag for r in roots])
    assert all(math.isclose(rp, 0.0, abs_tol=1e-7) for rp in real_parts)
    assert math.isclose(imag_parts[0], -1.0, abs_tol=1e-7)
    assert math.isclose(imag_parts[1], 1.0, abs_tol=1e-7)


def test_quadratic_invalid_zero_a():
    """Test that a=0 raises ValueError."""
    with pytest.raises(ValueError, match="cannot be zero"):
        solve_quadratic(0, 2, 3)
