"""Run AFTER main.py; compare outputs and report strict constraint exceedances."""
from ast import literal_eval
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent

def read(path):
    return np.asarray(literal_eval(path.read_text()), dtype=float)

def main():
    areas = read(BASE / "cross_sectional_areas.txt")
    displacement = read(BASE / "nodal_displacements.txt")
    forces = read(BASE / "internal_forces.txt")
    reactions = read(BASE / "reaction_forces.txt")
    assert displacement.shape == (6, 2)
    assert forces.shape == areas.shape == (10,)
    assert reactions.shape == (6, 2)
    stress = forces / areas
    (BASE / "member_stresses_ksi.txt").write_text(repr(stress.tolist()) + "\n")
    print("Node       ux (in)         uy (in)")
    for node, (ux, uy) in enumerate(displacement, 1):
        print(f"{node:4d} {ux: .10f} {uy: .10f}")
    print("Member   stress (ksi)")
    for member, value in enumerate(stress, 1):
        print(f"{member:4d} {value: .10f}")
    print("Maximum absolute displacement component:", np.max(np.abs(displacement)), "in")
    print("Maximum absolute stress:", np.max(np.abs(stress)), "ksi")
    print("Strict displacement exceedance:", max(0., np.max(np.abs(displacement)) - 2.), "in")
    print("Strict stress exceedance:", max(0., np.max(np.abs(stress)) - 25.), "ksi")
    for filename, actual in [("nodal_displacements.txt", displacement),
                             ("internal_forces.txt", forces),
                             ("reaction_forces.txt", reactions)]:
        expected = read(BASE / "reference_results" / filename)
        matches = np.allclose(actual, expected, rtol=1e-8, atol=1e-8)
        print(filename, "MATCH" if matches else "MISMATCH",
              "max absolute difference:", np.max(np.abs(actual - expected)))
        if not matches:
            raise AssertionError(f"Output differs from Case 1 reference: {filename}")
    print("Reference comparison passed. Strict constraint feasibility is reported separately.")

if __name__ == "__main__":
    main()
