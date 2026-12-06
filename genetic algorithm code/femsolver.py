"""Finite-element solver for 2D and 3D trusses, with optional thermal loading.

Input and output files contain raw Python lists.  Node numbering is zero-based.
The spatial dimension is inferred from the nodal-coordinate file: each node
contributes the global degrees of freedom [ux, uy] in 2D and [ux, uy, uz] in 3D.

Thermal expansion is activated only when both optional element-wise input files
are present: thermal_expansion_coeff.txt and temperature_change.txt.  Each then
contributes an equivalent nodal load to the global right-hand side, and the
recovered axial force uses the mechanical extension alone.
"""

from ast import literal_eval
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent

INPUT_NAMES = {
    "coordinates": ("nodal_coordinates.txt", "nodal coordinates.txt"),
    "connectivity": ("connectivity_array.txt", "connectivity array.txt"),
    "stiffnesses": ("element_stiffnesses.txt", "element stiffnesses.txt"),
    "forces": ("external_nodal_forces.txt", "external nodal forces.txt"),
    "bcs": ("displacement_BCs.txt", "displacement BCs.txt"),
}
THERMAL_INPUT_NAMES = {
    "alpha": ("thermal_expansion_coeff.txt", "thermal expansion coeff.txt"),
    "temperature": ("temperature_change.txt", "temperature change.txt"),
}
OUTPUT_NAMES = {
    "displacements": ("nodal_displacements.txt", "nodal displacements.txt"),
    "reactions": ("reaction_forces.txt", "reaction forces.txt"),
    "internal": ("internal_forces.txt", "internal forces.txt"),
}


def find_file(names):
    for name in names:
        path = BASE_DIR / name
        if path.exists():
            return path
    return BASE_DIR / names[0]


def find_existing_file(names):
    for name in names:
        path = BASE_DIR / name
        if path.exists():
            return path
    return None


def read_input_list(names):
    path = find_file(names)
    try:
        value = literal_eval(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Required input file was not found: {names[0]}") from error
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"Input file is not a valid Python list: {path.name}") from error
    if not isinstance(value, list):
        raise ValueError(f"Input file must contain a Python list: {path.name}")
    return value


def define_model():
    coordinates = np.asarray(read_input_list(INPUT_NAMES["coordinates"]), dtype=float)
    connectivity = np.asarray(read_input_list(INPUT_NAMES["connectivity"]), dtype=int)
    stiffnesses = np.asarray(read_input_list(INPUT_NAMES["stiffnesses"]), dtype=float)
    loads = np.asarray(read_input_list(INPUT_NAMES["forces"]), dtype=float)
    bcs = read_input_list(INPUT_NAMES["bcs"])

    if coordinates.ndim != 2 or len(coordinates) == 0:
        raise ValueError("Nodal coordinates must have shape (number of nodes, number of dimensions).")
    ndim = coordinates.shape[1]
    if ndim not in (2, 3):
        raise ValueError("Only 2D and 3D trusses are supported.")
    if connectivity.ndim != 2 or connectivity.shape[1] != 2:
        raise ValueError("Connectivity must have shape (number of elements, 2).")
    if len(stiffnesses) != len(connectivity):
        raise ValueError("There must be one element stiffness per connectivity pair.")
    if loads.shape != coordinates.shape or len(bcs) != len(coordinates):
        raise ValueError("Forces and displacement BCs must contain one entry per node and dimension.")
    if len(connectivity) and (connectivity.min() < 0 or connectivity.max() >= len(coordinates)):
        raise ValueError("Connectivity contains a node number outside the model.")
    if np.any(~np.isfinite(coordinates)) or np.any(~np.isfinite(stiffnesses)):
        raise ValueError("Coordinates and element stiffnesses must be finite.")
    if np.any(stiffnesses <= 0.0) or np.any(~np.isfinite(loads)):
        raise ValueError("Element stiffnesses must be positive and forces finite.")

    alpha, temperature_change = read_thermal_inputs(len(connectivity))

    prescribed = []
    if any(not isinstance(entry, list) or len(entry) != ndim for entry in bcs):
        raise ValueError("Each displacement BC must list one value per dimension.")
    for entry in bcs:
        values = []
        for value in entry:
            if value is None:
                values.append(None)
            else:
                value = float(value)
                if not np.isfinite(value):
                    raise ValueError("Prescribed displacements must be finite or None.")
                values.append(value)
        prescribed.append(values)
    return (coordinates, connectivity, stiffnesses, loads.reshape(-1), prescribed,
            ndim, alpha, temperature_change)


def read_thermal_inputs(number_of_elements):
    """Return (alpha, temperature change) per element, or (None, None) if unused."""
    alpha_path = find_existing_file(THERMAL_INPUT_NAMES["alpha"])
    temperature_path = find_existing_file(THERMAL_INPUT_NAMES["temperature"])
    if (alpha_path is None) != (temperature_path is None):
        raise ValueError(
            "Both thermal input files are required: "
            f"{THERMAL_INPUT_NAMES['alpha'][0]} and {THERMAL_INPUT_NAMES['temperature'][0]}."
        )
    if alpha_path is None:
        return None, None
    alpha = np.asarray(read_input_list(THERMAL_INPUT_NAMES["alpha"]), dtype=float)
    temperature_change = np.asarray(read_input_list(THERMAL_INPUT_NAMES["temperature"]), dtype=float)
    if alpha.shape != (number_of_elements,) or temperature_change.shape != (number_of_elements,):
        raise ValueError("Thermal inputs must contain one value per element.")
    if np.any(~np.isfinite(alpha)) or np.any(~np.isfinite(temperature_change)):
        raise ValueError("Thermal expansion coefficients and temperature changes must be finite.")
    return alpha, temperature_change


def element_geometry(x1, x2):
    delta = np.asarray(x2, dtype=float) - np.asarray(x1, dtype=float)
    length = np.linalg.norm(delta)
    if length <= 0.0:
        raise ValueError("Truss element has zero length.")
    return length, delta / length


def element_operator(x1, x2):
    length, direction = element_geometry(x1, x2)
    projection = np.concatenate((-direction, direction))
    return length, direction, projection


def element_stiffness(x1, x2, axial_stiffness):
    _, _, projection = element_operator(x1, x2)
    return axial_stiffness * np.outer(projection, projection)


def element_thermal_force(x1, x2, axial_stiffness, alpha, temperature_change):
    """Equivalent nodal load of a free thermal extension: k L alpha dT B^T."""
    length, _, projection = element_operator(x1, x2)
    return axial_stiffness * length * alpha * temperature_change * projection


def node_dofs(node, ndim):
    first = node * ndim
    return np.arange(first, first + ndim, dtype=int)


def element_dofs(nodes, ndim):
    i, j = nodes
    return np.concatenate((node_dofs(i, ndim), node_dofs(j, ndim)))


def assemble_global_stiffness(coordinates, connectivity, stiffnesses, ndim):
    total_dofs = ndim * len(coordinates)
    global_stiffness = np.zeros((total_dofs, total_dofs))
    for nodes, axial_stiffness in zip(connectivity, stiffnesses):
        dofs = element_dofs(nodes, ndim)
        local_stiffness = element_stiffness(
            coordinates[nodes[0]], coordinates[nodes[1]], axial_stiffness
        )
        global_stiffness[np.ix_(dofs, dofs)] += local_stiffness
    return global_stiffness


def assemble_thermal_forces(coordinates, connectivity, stiffnesses, alpha, temperature_change, ndim):
    thermal_forces = np.zeros(ndim * len(coordinates))
    if alpha is None:
        return thermal_forces
    for element, (nodes, axial_stiffness) in enumerate(zip(connectivity, stiffnesses)):
        thermal_forces[element_dofs(nodes, ndim)] += element_thermal_force(
            coordinates[nodes[0]], coordinates[nodes[1]], axial_stiffness,
            alpha[element], temperature_change[element],
        )
    return thermal_forces


def solve_system(global_stiffness, force_vector, prescribed, ndim):
    constrained = []
    prescribed_values = []
    for node, entry in enumerate(prescribed):
        for direction, value in enumerate(entry):
            if value is not None:
                constrained.append(ndim * node + direction)
                prescribed_values.append(value)
    constrained = np.asarray(constrained, dtype=int)
    prescribed_values = np.asarray(prescribed_values, dtype=float)
    all_dofs = np.arange(len(force_vector))
    free = np.setdiff1d(all_dofs, constrained)
    displacement = np.zeros(len(force_vector), dtype=float)
    displacement[constrained] = prescribed_values
    try:
        displacement[free] = np.linalg.solve(
            global_stiffness[np.ix_(free, free)],
            force_vector[free] - global_stiffness[np.ix_(free, constrained)] @ prescribed_values,
        )
    except np.linalg.LinAlgError as error:
        raise np.linalg.LinAlgError("Free stiffness matrix is singular; check the BCs and mesh.") from error
    residual = global_stiffness @ displacement - force_vector
    reactions = np.zeros_like(force_vector)
    reactions[constrained] = residual[constrained]
    return displacement, reactions, free


def recover_internal_forces(coordinates, connectivity, stiffnesses, displacement, ndim,
                            alpha=None, temperature_change=None):
    """Axial force from the mechanical extension: N = k (B d - L alpha dT)."""
    internal = []
    for element, (nodes, axial_stiffness) in enumerate(zip(connectivity, stiffnesses)):
        length, _, projection = element_operator(coordinates[nodes[0]], coordinates[nodes[1]])
        axial_extension = projection @ displacement[element_dofs(nodes, ndim)]
        thermal_extension = 0.0
        if alpha is not None:
            thermal_extension = length * alpha[element] * temperature_change[element]
        internal.append(axial_stiffness * (axial_extension - thermal_extension))
    return np.asarray(internal)


def write_output_list(names, values):
    output = values.tolist() if isinstance(values, np.ndarray) else values
    (BASE_DIR / names[0]).write_text(repr(output) + "\n", encoding="utf-8")


def main():
    (coordinates, connectivity, stiffnesses, loads, prescribed,
     ndim, alpha, temperature_change) = define_model()
    global_stiffness = assemble_global_stiffness(coordinates, connectivity, stiffnesses, ndim)
    forces = loads + assemble_thermal_forces(
        coordinates, connectivity, stiffnesses, alpha, temperature_change, ndim
    )
    displacement, reactions, free = solve_system(global_stiffness, forces, prescribed, ndim)
    internal = recover_internal_forces(
        coordinates, connectivity, stiffnesses, displacement, ndim, alpha, temperature_change
    )
    residual = global_stiffness @ displacement - forces
    if not np.allclose(residual[free], 0.0, atol=1.0e-9):
        raise RuntimeError("Free-DOF equilibrium residual is not near zero.")
    write_output_list(OUTPUT_NAMES["displacements"], displacement.reshape((-1, ndim)))
    write_output_list(OUTPUT_NAMES["reactions"], reactions.reshape((-1, ndim)))
    write_output_list(OUTPUT_NAMES["internal"], internal)


if __name__ == "__main__":
    main()
