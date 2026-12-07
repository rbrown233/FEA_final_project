"""Select a benchmark, then run: python main.py."""

# USER SETTINGS
BENCHMARK = "25_bar"
# Available: "test_1", "test_2", "test_3", "test_4",
#            "10_bar_case_1", "10_bar_case_2", "25_bar", "200_bar".
POPULATION_SIZE = 100
MAX_GENERATIONS = 1000
MIN_GENERATIONS = 200
STAGNATION_LIMIT = 50
STAGNATION_TOLERANCE = 0.0001  # Relative improvement of 0.01%.
TOURNAMENT_SIZE = 3
CROSSOVER_PROBABILITY = 0.90
MUTATION_STRENGTH_MAX = 0.05
MUTATION_STRENGTH_MIN = 0.001
ELITE_COUNT = 2
PENALTY_MULTIPLIER = 1.0  # Dimensionless; scales the initial population's median weight.
RANDOM_SEED = 100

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


def configure_problem(benchmark, directory):
    options = {"10_bar_case_1": ("10-bar", 1), "10_bar_case_2": ("10-bar", 2),
               "25_bar": ("25-bar", 1), "200_bar": ("200-bar", 1),
               "test_1": ("test_1", 1), "test_2": ("test_2", 1),
               "test_3": ("test_3", 1), "test_4": ("test_4", 1)}
    if benchmark not in options:
        raise ValueError(f"BENCHMARK must be one of {list(options)}.")
    truss_name, load_case = options[benchmark]
    truss = configure_truss.select_truss(truss_name)
    inputs = configure_truss.create_inputs(truss)
    loading = configure_loads.create_inputs(truss_name, load_case)
    cases = loading["load_cases.txt"]
    constraints = configure_constraints.create_constraints(truss_name, truss)
    coordinates = np.asarray(inputs["nodal_coordinates.txt"], dtype=float)
    connectivity = np.asarray(inputs["connectivity_array.txt"], dtype=int)
    lower = np.array([low for low, high in constraints["area_constraints.txt"]])
    upper = np.array([high for low, high in constraints["area_constraints.txt"]])
    loads = [np.asarray(forces, dtype=float).ravel() for case, forces in cases]
    tensile = np.array([high for low, high in constraints["tensile_stress_constraints.txt"]])
    compression = np.array([-low for low, high in constraints["compressive_stress_constraints.txt"]])
    inputs.update(constraints)
    inputs.update(loading)
    configure_truss.write_inputs(inputs, directory)
    return {"benchmark": benchmark, "truss": truss_name, "selected_case": load_case,
            "case_numbers": [case for case, forces in cases],
            "coordinates": coordinates, "connectivity": connectivity,
            "grouping": np.asarray(inputs["grouping_matrix.txt"], dtype=float),
            "prescribed": inputs["displacement_BCs.txt"], "loads": loads,
            "modulus": truss["youngs_modulus"], "density": truss["density"],
            "lengths": np.array([femsolver.element_geometry(coordinates[i], coordinates[j])[0] for i, j in connectivity]),
            "lower": lower, "upper": upper,
            "tensile_allowable": tensile, "compressive_allowable": compression,
            "displacement_bounds": constraints["displacement_constraints.txt"]}


def clear_previous_results(input_dir, output_dir, plots_dir):
    """Keep numerical files for the current run and flat, case-named PNGs."""
    for folder in [input_dir, output_dir]:
        for path in folder.iterdir():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    for name in [f"{BENCHMARK}_optimization_convergence.png", f"{BENCHMARK}_optimized_truss.png"]:
        (plots_dir/name).unlink(missing_ok=True)


def maximum_utilizations(final, data):
    tension, compression = 0.0, 0.0
    for response in final["responses"]:
        stresses = response["stresses"]
        tension = max(tension, float(np.maximum(0, stresses/data["tensile_allowable"]).max()))
        compression = max(compression, float(np.maximum(0, -stresses/data["compressive_allowable"]).max()))
    ratios = genetic_algorithm.displacement_utilization(data, final)
    displacement = float(np.nanmax(ratios)) if np.any(~np.isnan(ratios)) else None
    return tension, compression, displacement


def save_results(data, result, final, summary, input_dir, output_dir):
    verified = final is not None and final["feasible"]
    x = result["best_areas"] if verified else None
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
    print(f"\nBenchmark: {data['benchmark']}; required load cases: {data['case_numbers']}")
    print(f"Elements: {summary['elements']}; independent areas: {summary['independent_areas']}")
    print(f"Final status: {summary['status']}")
    print(f"STOPPED: {summary['termination_reason']}")
    print(f"Why: {summary['termination_details']}")
    print(f"Penalty multiplier: {summary['penalty_multiplier']:.10g}; initial population median weight: {summary['initial_population_median_weight']:.10g} lb")
    print(f"Constant penalty coefficient: {summary['penalty_coefficient']:.10g} lb")
    if final is not None and final["feasible"]:
        print(f"Optimized independent areas (in^2): {result['best_areas'].tolist()}")
        print(f"Weight: {final['weight']:.8g} lb; fitness: {final['fitness']:.8g}; total violation: {final['violation']:.6g}")
        displacement = summary["max_displacement_utilization"]
        displacement_text = f"{displacement:.6g}" if displacement is not None else "N/A (no displacement limits)"
        print(f"Maximum utilization: tension {summary['max_tensile_utilization']:.6g}; compression {summary['max_compressive_utilization']:.6g}; displacement {displacement_text}")
    print(f"Completed generations: {summary['generations']}")
    print(f"Candidate evaluations: {summary['candidate_evaluations']}; FEM load-case evaluations: {summary['fem_evaluations']}")
    print(f"Runtime before plotting: {summary['runtime_seconds']:.3f} s.")
    print(f"Saved input/, output/ and plots/{data['benchmark']}_*.png.")


def main(directory=BASE_DIR):
    start = time.perf_counter()
    directory = Path(directory)
    input_dir = directory/"input"
    output_dir, plots_dir = directory/"output", directory/"plots"
    for folder in [input_dir, output_dir, plots_dir]:
        folder.mkdir(parents=True, exist_ok=True)
    clear_previous_results(input_dir, output_dir, plots_dir)
    data = configure_problem(BENCHMARK, input_dir)
    result = genetic_algorithm.genetic_algorithm(data, POPULATION_SIZE, MAX_GENERATIONS, TOURNAMENT_SIZE,
             CROSSOVER_PROBABILITY, MUTATION_STRENGTH_MAX, MUTATION_STRENGTH_MIN, ELITE_COUNT,
             PENALTY_MULTIPLIER, RANDOM_SEED, MIN_GENERATIONS, STAGNATION_LIMIT, STAGNATION_TOLERANCE)
    final = None
    if result["best_areas"] is not None:
        # Fresh final FEM: A = G @ x and stiffness = E*A/L, under all required cases.
        final = genetic_algorithm.evaluate_fitness(result["best_areas"], data, result["penalty_coefficient"])
        result["candidate_evaluations"] += 1
        result["fem_evaluations"] += final["fem_evaluations"]
    verified = final is not None and final["feasible"]
    summary = {"benchmark": BENCHMARK, "truss": data["truss"],
               "load_cases": data["case_numbers"], "selected_case": data["selected_case"],
               "elements": len(data["connectivity"]), "independent_areas": len(data["lower"]),
               "status": "verified feasible" if verified else "NO verified feasible design found",
               "weight_lb": final["weight"] if verified else None,
               "fitness": final["fitness"] if verified else None,
               "total_violation": final["violation"] if verified else None,
               "penalty_multiplier": result["penalty_multiplier"],
               "initial_population_median_weight": result["initial_population_median_weight"],
               "penalty_coefficient": result["penalty_coefficient"], "population_size": POPULATION_SIZE,
               "generations": result["generations"], "termination_reason": result["termination_reason"],
               "termination_details": result["termination_details"], "stagnation_count": result["stagnation_count"],
               "max_generations": MAX_GENERATIONS, "min_generations": MIN_GENERATIONS,
               "stagnation_limit": STAGNATION_LIMIT, "stagnation_tolerance": STAGNATION_TOLERANCE,
               "random_seed": RANDOM_SEED,
               "candidate_evaluations": result["candidate_evaluations"], "fem_evaluations": result["fem_evaluations"],
               "runtime_seconds": time.perf_counter()-start}
    if verified:
        tension, compression, displacement = maximum_utilizations(final, data)
        summary.update(max_tensile_utilization=tension, max_compressive_utilization=compression,
                       max_displacement_utilization=displacement)
    save_results(data, result, final, summary, input_dir, output_dir)
    plot_optimization_results.plot_results(data, result, final, plots_dir)
    print_summary(data, result, final, summary)
    return summary


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(f"Configuration error: {error}") from error
