"""Quadratic equation solver tool."""

import cmath
from typing import Any


def solve_quadratic(a: float, b: float, c: float) -> dict[str, Any]:
    """Solve a quadratic equation of the form ax^2 + bx + c = 0.

    Args:
        a: Coefficient of x^2 (must not be zero).
        b: Coefficient of x.
        c: Constant term.

    Returns:
        Dictionary containing roots, discriminant, and root_type.

    Raises:
        ValueError: If coefficient 'a' is zero.
    """
    if a == 0:
        raise ValueError("Coefficient 'a' cannot be zero for a quadratic equation.")

    discriminant = b**2 - 4 * a * c

    if discriminant > 0:
        sqrt_d = discriminant**0.5
        r1 = (-b + sqrt_d) / (2 * a)
        r2 = (-b - sqrt_d) / (2 * a)
        roots = [r1, r2]
        root_type = "two_distinct_real_roots"
    elif discriminant == 0:
        r = -b / (2 * a)
        roots = [r]
        root_type = "one_repeated_real_root"
    else:
        sqrt_d = cmath.sqrt(discriminant)
        r1 = (-b + sqrt_d) / (2 * a)
        r2 = (-b - sqrt_d) / (2 * a)
        roots = [r1, r2]
        root_type = "complex_roots"

    return {
        "roots": roots,
        "discriminant": discriminant,
        "root_type": root_type,
    }
