# This code was developed with the assistance of generative AI.
"""Generate area, stress, and displacement constraints for the selected truss.

Source: https://arxiv.org/abs/1306.1454
Najian Asl et al. (2016): Secs. 3.1, 3.5, 3.6.1; Table 9.
"""

import math

def create_constraints(truss_name, truss):
    """Return all four expanded constraint lists for the selected problem."""
    number_of_elements = len(truss["connectivity"])
    dimensions = len(truss["coordinates"][0])
    number_of_dofs = len(truss["coordinates"]) * dimensions
    displacement = [[None, None] for dof in range(number_of_dofs)]

    if truss_name in ["test_1", "test_2", "test_3", "test_4"]:
        # Project test limits.
        tensile_limit = 20.0
        compressive_limits = [10.0] * number_of_elements
        minimum_area, maximum_area = 0.1, 5.0
        displacement_limit = None
        if truss_name == "test_3":
            displacement[2] = [-0.1, 0.1]  # Only Node 2's horizontal DOF.
    elif truss_name == "10-bar":
        # Sec. 3.1: +/-25 ksi stress and +/-2 in displacement.
        tensile_limit = 25.0
        compressive_limits = [25.0] * number_of_elements
        minimum_area, maximum_area = 0.1, 35.0  # Upper bound is project-specific.
        displacement_limit = 2.0
    elif truss_name == "25-bar":
        # Table 9: fixed stress limits, without an explicit buckling law.
        tensile_limit = 40.0
        group_limits = [35.092, 11.590, 17.305, 35.092, 35.092, 6.759, 6.959, 11.082]
        compressive_limits = [0.0] * number_of_elements
        for group, limit in zip(truss["element_groups"], group_limits):
            for paper_element in group:
                compressive_limits[paper_element - 1] = limit
        minimum_area, maximum_area = 0.01, 3.4  # Upper bound is project-specific.
        displacement_limit = 0.35
    elif truss_name == "200-bar":  # Sec. 3.6.1 stress limits; project area search bounds.
        tensile_limit = 10.0
        compressive_limits = [10.0] * number_of_elements
        # Project search bounds; Sec. 3.6.1 does not specify area bounds.
        minimum_area, maximum_area = 0.1, 100.0
        displacement_limit = None

    else:
        raise ValueError("Unknown truss constraint configuration.")

    if displacement_limit is not None:
        for paper_node in range(1, len(truss["coordinates"]) + 1):
            if paper_node not in truss["fixed_nodes"]:
                for direction in range(dimensions):
                    dof = dimensions * (paper_node - 1) + direction
                    displacement[dof] = [-displacement_limit, displacement_limit]

    constraints = {
        "tensile_stress_constraints.txt": [[0.0, tensile_limit] for element in range(number_of_elements)],
        "compressive_stress_constraints.txt": [[-limit, 0.0] for limit in compressive_limits],
        "displacement_constraints.txt": displacement,
        "area_constraints.txt": [[minimum_area, maximum_area] for group in truss["element_groups"]],
    }
    validate_constraints(constraints, truss)
    displacement_limits(displacement)
    return constraints


def validate_constraints(constraints, truss):
    """Check expanded lengths, finite bounds, ordering, and stress signs."""
    number_of_elements = len(truss["connectivity"])
    number_of_dofs = len(truss["coordinates"]) * len(truss["coordinates"][0])
    expected_lengths = {
        "tensile_stress_constraints.txt": number_of_elements,
        "compressive_stress_constraints.txt": number_of_elements,
        "displacement_constraints.txt": number_of_dofs,
        "area_constraints.txt": len(truss["element_groups"]),
    }
    for name, expected in expected_lengths.items():
        values = constraints[name]
        if len(values) != expected:
            raise ValueError(f"{name} must have {expected} bound pairs.")
        for pair in values:
            if len(pair) != 2 or any(value is not None and not math.isfinite(value) for value in pair):
                raise ValueError(f"{name} must contain pairs of finite bounds or None.")
            low, high = pair
            if low is not None and high is not None and low > high:
                raise ValueError(f"Minimum exceeds maximum in {name}.")
            if name == "tensile_stress_constraints.txt":
                if low is None or high is None or low < 0 or high < 0:
                    raise ValueError("Tensile stress bounds must be nonnegative and defined.")
            elif name == "compressive_stress_constraints.txt":
                if low is None or high is None or low > 0 or high > 0:
                    raise ValueError("Compressive stress bounds must be nonpositive and defined.")
            elif name == "area_constraints.txt":
                if low is None or low <= 0 or (high is not None and high <= 0):
                    raise ValueError("Area bounds must be positive; an unspecified upper bound may be None.")


def displacement_limits(bounds):
    """Positive symmetric allowable per DOF; NaN denotes no optimization limit."""
    limits = []
    for low, high in bounds:
        if low is None and high is None:
            limits.append(float("nan"))
        elif low is None or high is None or high <= 0 or low != -high:
            raise ValueError("Displacement constraints must be unbounded or symmetric [-limit, limit] with limit > 0.")
        else:
            limits.append(high)
    return limits
