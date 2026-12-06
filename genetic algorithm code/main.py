"""Select a benchmark, then run: python main.py."""

# USER SETTINGS
TRUSS = "10-bar"                 # "10-bar", "25-bar", "72-bar", "200-bar".
LOAD_CASE = 1                   # Selects the 10-bar variant; otherwise the displayed case.
POPULATION_SIZE = 100
GENERATIONS = 300
TOURNAMENT_SIZE = 3
CROSSOVER_PROBABILITY = 0.90
MUTATION_STRENGTH_MAX = 0.05
MUTATION_STRENGTH_MIN = 0.001
ELITE_COUNT = 2
PENALTY_COEFFICIENT = 17488.335850189425  # Retains the previous active 72-bar coefficient.
RANDOM_SEED = 42
SHOW_PLOTS = True

from pathlib import Path
import shutil
import time
import numpy as np
import configure_truss
import configure_loads
import configure_constraints
import femsolver
import genetic_algorithm
import plot_optimization_results

BASE_DIR = Path(__file__).resolve().parent


def configure_problem(truss_name, load_case, directory):
    truss = configure_truss.select_truss(truss_name)
    inputs = configure_truss.create_inputs(truss)
    cases = configure_loads.optimization_load_cases(truss_name, load_case)
    constraints = configure_constraints.create_constraints(truss_name, load_case)
    coordinates = np.asarray(inputs["nodal_coordinates.txt"], dtype=float)
    connectivity = np.asarray(inputs["connectivity_array.txt"], dtype=int)
    lower = np.array([low for low, high in constraints["area_constraints.txt"]])
    upper = np.array([np.inf if high is None else high for low, high in constraints["area_constraints.txt"]])
    loads = [np.asarray(forces, dtype=float).ravel() for case, forces in cases]
    tensile = np.array([high for low, high in constraints["tensile_stress_constraints.txt"]])
    compression = np.array([-low for low, high in constraints["compressive_stress_constraints.txt"]])
    sampling_upper = upper.copy()
    if np.any(~np.isfinite(upper)):
        # Uniform sampling needs a finite interval. This load/allowable scale
        # is only an initialization range, never an added physical upper bound.
        area_scale = max(np.abs(force).sum() for force in loads)/min(tensile.min(), compression.min())
        area_scale = max(float(area_scale), float(lower.max()))
        sampling_upper[~np.isfinite(upper)] = lower[~np.isfinite(upper)] + area_scale
        print(f"Unbounded areas: uniform initial sampling up to minimum + {area_scale:g} in^2; no upper clipping.")
    inputs.update(constraints)
    inputs["load_cases.txt"] = [[case, forces] for case, forces in cases]
    inputs["external_nodal_forces.txt"] = configure_loads.select_loads(truss_name, load_case)
    configure_truss.write_inputs(inputs, directory)
    return {"truss": truss_name, "selected_case": load_case, "case_numbers": [case for case, forces in cases],
            "coordinates": coordinates, "connectivity": connectivity,
            "grouping": np.asarray(inputs["grouping_matrix.txt"], dtype=float),
            "prescribed": inputs["displacement_BCs.txt"], "loads": loads,
            "modulus": truss["youngs_modulus"], "density": truss["density"],
            "lengths": np.array([femsolver.element_geometry(coordinates[i], coordinates[j])[0] for i, j in connectivity]),
            "lower": lower, "upper": upper, "sampling_upper": sampling_upper,
            "tensile_allowable": tensile, "compressive_allowable": compression,
            "displacement_bounds": constraints["displacement_constraints.txt"]}


def clear_previous_results(input_dir, output_dir, plots_dir):
    """Remove this workflow's previous design so failed runs cannot show stale results."""
    names = ["optimization_history.txt", "optimized_independent_areas.txt", "optimized_cross_sectional_areas.txt",
             "optimized_element_stresses.txt", "optimized_nodal_displacements.txt", "optimization_summary.txt"]
    names += [filenames[0] for filenames in femsolver.OUTPUT_NAMES.values()]
    for name in names:
        (output_dir/name).unlink(missing_ok=True)
    for case in [1, 2, 3]:
        folder = output_dir/f"load_case_{case}"
        if folder.exists():
            shutil.rmtree(folder)
    for name in ["optimization_convergence.png", "optimized_truss.png", "optimized_areas.png"]:
        (plots_dir/name).unlink(missing_ok=True)
    for name in ["cross_sectional_areas.txt", "element_stiffnesses.txt"]:
        (input_dir/name).unlink(missing_ok=True)


def maximum_utilizations(final, data):
    tension, compression, displacement = 0.0, 0.0, None
    for response in final["responses"]:
        stresses = response["stresses"]
        tension = max(tension, float(np.maximum(0, stresses/data["tensile_allowable"]).max()))
        compression = max(compression, float(np.maximum(0, -stresses/data["compressive_allowable"]).max()))
        for value, (low, high) in zip(response["displacements"].ravel(), data["displacement_bounds"]):
            for bound, excess in [(low, None if low is None else low-value),
                                  (high, None if high is None else value-high)]:
                if bound is not None:
                    utilization = 1+excess/abs(bound) if bound != 0 else (1+excess if excess > 0 else 0)
                    displacement = max(displacement or 0.0, float(utilization))
    return tension, compression, displacement


def save_results(data, result, final, summary, input_dir, output_dir):
    verified = final is not None and final["feasible"]
    x = result["best"][0] if verified else None
    files = {"optimization_history.txt": [genetic_algorithm.HISTORY_COLUMNS]+result["history"],
             "optimized_independent_areas.txt": x.tolist() if verified else [],
             "optimized_cross_sectional_areas.txt": final["areas"].tolist() if verified else [],
             "optimized_element_stresses.txt": [], "optimized_nodal_displacements.txt": [],
             "optimization_summary.txt": [[key, value] for key, value in summary.items()]}
    if verified:
        # Exactly the same decoded areas/stiffnesses are used by every final load case.
        configure_truss.write_inputs({"cross_sectional_areas.txt": final["areas"].tolist(),
                                      "element_stiffnesses.txt": final["stiffnesses"].tolist()}, input_dir)
        for case, response in zip(data["case_numbers"], final["responses"]):
            files["optimized_element_stresses.txt"].append([case, response["stresses"].tolist()])
            files["optimized_nodal_displacements.txt"].append([case, response["displacements"].tolist()])
            if len(data["case_numbers"]) > 1:
                femsolver.save_results(response, output_dir/f"load_case_{case}")
            if case == data["selected_case"]:
                femsolver.save_results(response, output_dir)
    configure_truss.write_inputs(files, output_dir)


def print_summary(data, result, final, summary):
    print(f"\n{data['truss']}; required load cases: {data['case_numbers']}")
    print(f"Elements: {summary['elements']}; independent areas: {summary['independent_areas']}")
    print(f"Final status: {summary['status']}; penalty coefficient: {PENALTY_COEFFICIENT:.10g}")
    if final is not None and final["feasible"]:
        print(f"Optimized independent areas (in^2): {result['best'][0].tolist()}")
        print(f"Weight: {final['weight']:.8g} lb; fitness: {final['fitness']:.8g}; total violation: {final['violation']:.6g}")
        displacement = summary["max_displacement_utilization"]
        displacement_text = f"{displacement:.6g}" if displacement is not None else "N/A (no displacement limits)"
        print(f"Maximum utilization: tension {summary['max_tensile_utilization']:.6g}; compression {summary['max_compressive_utilization']:.6g}; displacement {displacement_text}")
        if summary["published_reference_weight_lb"] is not None:
            print(f"Published feasible reference: {summary['published_reference_weight_lb']:.6g} lb; difference: {summary['reference_difference_percent']:.3f}%")
        else:
            print("Published reference: not configured for this exact formulation.")
    print(f"Generations: {GENERATIONS}; candidate evaluations: {summary['candidate_evaluations']}; FEM load-case evaluations: {summary['fem_evaluations']}")
    print(f"Runtime before plotting: {summary['runtime_seconds']:.3f} s. Saved input/, output/ and plots/.")


def main(directory=BASE_DIR):
    start = time.perf_counter()
    directory = Path(directory)
    input_dir, output_dir, plots_dir = directory/"input", directory/"output", directory/"plots"
    for folder in [input_dir, output_dir, plots_dir]:
        folder.mkdir(parents=True, exist_ok=True)
    data = configure_problem(TRUSS, LOAD_CASE, input_dir)
    clear_previous_results(input_dir, output_dir, plots_dir)
    result = genetic_algorithm.genetic_algorithm(data, POPULATION_SIZE, GENERATIONS, TOURNAMENT_SIZE,
             CROSSOVER_PROBABILITY, MUTATION_STRENGTH_MAX, MUTATION_STRENGTH_MIN, ELITE_COUNT,
             PENALTY_COEFFICIENT, RANDOM_SEED)
    final = None
    if result["best"] is not None:
        # Fresh final FEM: A = G @ x and stiffness = E*A/L, under all required cases.
        final = genetic_algorithm.evaluate_fitness(result["best"][0], data, PENALTY_COEFFICIENT)
        result["candidate_evaluations"] += 1
        result["fem_evaluations"] += final["fem_evaluations"]
    verified = final is not None and final["feasible"]
    reference = plot_optimization_results.published_reference(data)
    summary = {"truss": TRUSS, "load_cases": data["case_numbers"], "selected_case": LOAD_CASE,
               "elements": len(data["connectivity"]), "independent_areas": len(data["lower"]),
               "status": "verified feasible" if verified else "NO verified feasible design found",
               "weight_lb": final["weight"] if verified else None,
               "fitness": final["fitness"] if verified else None,
               "total_violation": final["violation"] if verified else None,
               "published_reference_weight_lb": reference,
               "reference_difference_percent": 100*(final["weight"]-reference)/reference if verified and reference else None,
               "penalty_coefficient": PENALTY_COEFFICIENT, "population_size": POPULATION_SIZE,
               "generations": GENERATIONS, "random_seed": RANDOM_SEED,
               "candidate_evaluations": result["candidate_evaluations"], "fem_evaluations": result["fem_evaluations"],
               "runtime_seconds": time.perf_counter()-start}
    if verified:
        tension, compression, displacement = maximum_utilizations(final, data)
        summary.update(max_tensile_utilization=tension, max_compressive_utilization=compression,
                       max_displacement_utilization=displacement)
    save_results(data, result, final, summary, input_dir, output_dir)
    print_summary(data, result, final, summary)
    plot_optimization_results.plot_results(data, result, final, plots_dir, show=SHOW_PLOTS)
    return summary


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(f"Configuration error: {error}") from error
