"""Generate explicit optimization bounds; do not change or evaluate the FEM.

Select BENCHMARK in main.py. Stress is in ksi, displacement in
inches, and area in in^2. Bounds are repeated for every element, global DOF,
or independent area as appropriate. Importing this module writes no files.

Source: Kim and Byun (2020), Mathematics 8(7), 1087, Sections 3.1, 3.2 and 3.4,
Table 6. https://www.mdpi.com/2227-7390/8/7/1087
"""

import math

def create_constraints(truss_name, truss):
    """Return all four expanded constraint lists for one verified benchmark."""
    number_of_elements = len(truss["connectivity"])
    dimensions = len(truss["coordinates"][0])
    number_of_dofs = len(truss["coordinates"]) * dimensions
    displacement = [[None, None] for dof in range(number_of_dofs)]

    if truss_name in ["test_1", "test_2", "test_3", "test_4"]:
        tensile_limit = 25.0 if truss_name == "test_3" else 20.0
        compressive_limits = [25.0 if truss_name == "test_3" else 10.0] * number_of_elements
        minimum_area, maximum_area = 0.1, 5.0
        displacement_limit = None
        if truss_name == "test_3":
            displacement[5] = [-0.1, 0.1]  # Only Node 3's vertical DOF.
    elif truss_name == "10-bar":
        # Section 3.1: +/-25 ksi; +/-2 in in x,y at all free nodes.
        tensile_limit = 25.0
        compressive_limits = [25.0] * number_of_elements
        minimum_area, maximum_area = 0.1, 35.0
        displacement_limit = 2.0
    elif truss_name == "25-bar":
        # Table 6 gives FIXED compressive allowables for the eight groups.
        # These are not a newly computed, area-dependent Euler buckling law.
        tensile_limit = 40.0
        group_limits = [35.092, 11.590, 17.305, 35.092, 35.092, 6.759, 6.959, 11.082]
        compressive_limits = [0.0] * number_of_elements
        for group, limit in zip(truss["element_groups"], group_limits):
            for paper_element in group:
                compressive_limits[paper_element - 1] = limit
        minimum_area, maximum_area = 0.01, 3.4
        displacement_limit = 0.35
    else:  # 200-bar, three-load-case formulation in Section 3.4.
        tensile_limit = 10.0
        compressive_limits = [10.0] * number_of_elements
        minimum_area, maximum_area = 0.1, 100.0
        displacement_limit = None
        # The project specifies a 100 in^2 upper search bound. This is not
        # an upper bound claimed by the original three-case reference.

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


