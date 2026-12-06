"""Mechanical finite-element analysis for 2D and 3D trusses.

Read raw Python lists from input/ and write raw result lists to output/.
Node numbering is zero-based. Each node has [ux, uy] in 2D or [ux, uy, uz]
in 3D. Element stiffness inputs are EA/L in kip/in.
"""

from ast import literal_eval
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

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
    "stresses": ("member_stresses_ksi.txt",),
}


def find_file(names, directory):
    for name in names:
        path = Path(directory) / name
        if path.exists():
            return path
    return Path(directory) / names[0]


def read_input_list(names, directory=INPUT_DIR):
    path = find_file(names, directory)
    try:
        value = literal_eval(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Required input file was not found: {names[0]}") from error
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"Input file is not a valid Python list: {path.name}") from error
    if not isinstance(value, list):
        raise ValueError(f"Input file must contain a Python list: {path.name}")
    return value


def define_model(directory=INPUT_DIR):
    coordinates = np.asarray(read_input_list(INPUT_NAMES["coordinates"], directory), dtype=float)
    connectivity = np.asarray(read_input_list(INPUT_NAMES["connectivity"], directory), dtype=int)
    stiffnesses = np.asarray(read_input_list(INPUT_NAMES["stiffnesses"], directory), dtype=float)
    loads = np.asarray(read_input_list(INPUT_NAMES["forces"], directory), dtype=float)
    bcs = read_input_list(INPUT_NAMES["bcs"], directory)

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
    return coordinates, connectivity, stiffnesses, loads.reshape(-1), prescribed, ndim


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


def recover_internal_forces(coordinates, connectivity, stiffnesses, displacement, ndim):
    """Axial force N = (EA/L) times the projected nodal displacement difference."""
    internal = []
    for nodes, axial_stiffness in zip(connectivity, stiffnesses):
        _, _, projection = element_operator(coordinates[nodes[0]], coordinates[nodes[1]])
        axial_extension = projection @ displacement[element_dofs(nodes, ndim)]
        internal.append(axial_stiffness * axial_extension)
    return np.asarray(internal)


def write_output_list(names, values, directory):
    output = values.tolist() if isinstance(values, np.ndarray) else values
    (Path(directory) / names[0]).write_text(repr(output) + "\n", encoding="utf-8")


def analyze_load_cases(coordinates, connectivity, stiffnesses, areas, loads, prescribed, evaluation_count=None):
    """Analyze one design under several loads, assembling its stiffness only once."""
    ndim = coordinates.shape[1]
    if areas.shape != (len(connectivity),) or np.any(~np.isfinite(areas)) or np.any(areas <= 0):
        raise ValueError("There must be one finite positive area per member.")
    global_stiffness = assemble_global_stiffness(coordinates, connectivity, stiffnesses, ndim)
    if not np.all(np.isfinite(global_stiffness)):
        raise ValueError("Element stiffnesses produced a nonfinite global matrix.")
    results = []
    for force_vector in loads:
        force_vector = np.asarray(force_vector, dtype=float).reshape(-1)
        if evaluation_count is not None:
            evaluation_count[0] += 1  # Mutable counter also records an attempted solve that fails.
        displacement, reactions, free = solve_system(global_stiffness, force_vector, prescribed, ndim)
        internal = recover_internal_forces(coordinates, connectivity, stiffnesses, displacement, ndim)
        stresses = internal / areas
        residual = global_stiffness @ displacement - force_vector
        if not all(np.all(np.isfinite(value)) for value in [displacement, reactions, internal, stresses]):
            raise RuntimeError("FEM produced nonfinite results.")
        if not np.allclose(residual[free], 0.0, atol=1e-9):
            raise RuntimeError("Free-DOF equilibrium residual is not near zero.")
        results.append({"coordinates": coordinates, "connectivity": connectivity,
                        "forces": force_vector.reshape((-1, ndim)), "boundary_conditions": prescribed,
                        "areas": areas, "stiffnesses": stiffnesses,
                        "displacements": displacement.reshape((-1, ndim)),
                        "reactions": reactions.reshape((-1, ndim)), "internal_forces": internal,
                        "stresses": stresses})
    return results


def save_results(results, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, key in [("displacements", "displacements"), ("reactions", "reactions"),
                      ("internal", "internal_forces"), ("stresses", "stresses")]:
        write_output_list(OUTPUT_NAMES[name], results[key], directory)


def run_analysis(input_directory=INPUT_DIR, output_directory=OUTPUT_DIR):
    """Preserve standalone file-based FEM analysis for the selected input load."""
    coordinates, connectivity, stiffnesses, loads, prescribed, ndim = define_model(input_directory)
    areas = np.asarray(read_input_list(("cross_sectional_areas.txt",), input_directory), dtype=float)
    results = analyze_load_cases(coordinates, connectivity, stiffnesses, areas, [loads], prescribed)[0]
    save_results(results, output_directory)
    return results


def main():
    run_analysis()
    print("Analysis complete. Results saved in output/.")


if __name__ == "__main__":
    main()
