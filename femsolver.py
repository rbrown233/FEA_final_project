"""Finite-element solver for planar trusses.

Input and output files contain raw Python lists.  Node numbering is zero-based,
and each node contributes the global degrees of freedom [ux, uy].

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

    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or len(coordinates) == 0:
        raise ValueError("Nodal coordinates must have shape (number of nodes, 2).")
    if connectivity.ndim != 2 or connectivity.shape[1] != 2:
        raise ValueError("Connectivity must have shape (number of elements, 2).")
    if len(stiffnesses) != len(connectivity):
        raise ValueError("There must be one element stiffness per connectivity pair.")
    if loads.shape != coordinates.shape or len(bcs) != len(coordinates):
        raise ValueError("Forces and displacement BCs must contain one pair per node.")
    if len(connectivity) and (connectivity.min() < 0 or connectivity.max() >= len(coordinates)):
        raise ValueError("Connectivity contains a node number outside the model.")
    if np.any(~np.isfinite(coordinates)) or np.any(~np.isfinite(stiffnesses)):
        raise ValueError("Coordinates and element stiffnesses must be finite.")
    if np.any(stiffnesses <= 0.0) or np.any(~np.isfinite(loads)):
        raise ValueError("Element stiffnesses must be positive and forces finite.")

    prescribed = []
    if any(not isinstance(pair, list) or len(pair) != 2 for pair in bcs):
        raise ValueError("Each displacement BC must be a [ux, uy] pair.")
    for pair in bcs:
        values = []
        for value in pair:
            if value is None:
                values.append(None)
            else:
                value = float(value)
                if not np.isfinite(value):
                    raise ValueError("Prescribed displacements must be finite or None.")
                values.append(value)
        prescribed.append(values)
    return coordinates, connectivity, stiffnesses, loads.reshape(-1), prescribed


def element_geometry(x1, x2):
    delta = np.asarray(x2, dtype=float) - np.asarray(x1, dtype=float)
    length = np.linalg.norm(delta)
    if length <= 0.0:
        raise ValueError("Truss element has zero length.")
    return length, delta[0] / length, delta[1] / length


def element_stiffness(x1, x2, axial_stiffness):
    _, c, s = element_geometry(x1, x2)
    return axial_stiffness * np.array(
        [[c * c, c * s, -c * c, -c * s],
         [c * s, s * s, -c * s, -s * s],
         [-c * c, -c * s, c * c, c * s],
         [-c * s, -s * s, c * s, s * s]],
        dtype=float,
    )


def element_dofs(nodes):
    i, j = nodes
    return np.array([2 * i, 2 * i + 1, 2 * j, 2 * j + 1], dtype=int)


def assemble_global_stiffness(coordinates, connectivity, stiffnesses):
    global_stiffness = np.zeros((2 * len(coordinates), 2 * len(coordinates)))
    for nodes, axial_stiffness in zip(connectivity, stiffnesses):
        dofs = element_dofs(nodes)
        local_stiffness = element_stiffness(
            coordinates[nodes[0]], coordinates[nodes[1]], axial_stiffness
        )
        for local_row, global_row in enumerate(dofs):
            for local_column, global_column in enumerate(dofs):
                global_stiffness[global_row, global_column] += local_stiffness[local_row, local_column]
    return global_stiffness


def solve_system(global_stiffness, force_vector, prescribed):
    constrained = []
    prescribed_values = []
    for node, pair in enumerate(prescribed):
        for direction, value in enumerate(pair):
            if value is not None:
                constrained.append(2 * node + direction)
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


def recover_internal_forces(coordinates, connectivity, stiffnesses, displacement):
    internal = []
    for nodes, axial_stiffness in zip(connectivity, stiffnesses):
        _, c, s = element_geometry(coordinates[nodes[0]], coordinates[nodes[1]])
        internal.append(axial_stiffness * np.dot(
            np.array([-c, -s, c, s]), displacement[element_dofs(nodes)]
        ))
    return np.asarray(internal)


def write_output_list(names, values):
    output = values.tolist() if isinstance(values, np.ndarray) else values
    (BASE_DIR / names[0]).write_text(repr(output) + "\n", encoding="utf-8")


def main():
    coordinates, connectivity, stiffnesses, loads, prescribed = define_model()
    global_stiffness = assemble_global_stiffness(coordinates, connectivity, stiffnesses)
    displacement, reactions, free = solve_system(global_stiffness, loads, prescribed)
    internal = recover_internal_forces(coordinates, connectivity, stiffnesses, displacement)
    residual = global_stiffness @ displacement - loads
    if not np.allclose(residual[free], 0.0, atol=1.0e-9):
        raise RuntimeError("Free-DOF equilibrium residual is not near zero.")
    write_output_list(OUTPUT_NAMES["displacements"], displacement.reshape((-1, 2)))
    write_output_list(OUTPUT_NAMES["reactions"], reactions.reshape((-1, 2)))
    write_output_list(OUTPUT_NAMES["internal"], internal)


if __name__ == "__main__":
    main()