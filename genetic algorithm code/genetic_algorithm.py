"""Real-valued sizing optimization. All user settings are passed from main.py."""

import numpy as np
import femsolver

FEASIBILITY_TOLERANCE = 1e-8  # Tolerance on the sum of dimensionless violations.
HISTORY_COLUMNS = ["generation", "minimum_fitness", "best_feasible_weight_lb",
                   "minimum_total_violation", "feasible_percentage", "mean_total_violation"]


def constraint_violation(stresses, displacements, data):
    tension = np.maximum(0.0, stresses/data["tensile_allowable"] - 1)
    compression = np.maximum(0.0, -stresses/data["compressive_allowable"] - 1)
    total = float(tension.sum() + compression.sum())
    for value, (low, high) in zip(displacements.ravel(), data["displacement_bounds"]):
        if low is not None:
            total += max(0.0, (low-value)/(abs(low) if low != 0 else 1.0))
        if high is not None:
            total += max(0.0, (value-high)/(abs(high) if high != 0 else 1.0))
    # A zero displacement bound uses a positive reference scale of 1 inch.
    return float(total)


def displacement_utilization(data, final):
    """Maximum component/load-case ratio per node; NaN means no applicable limit."""
    ratios = np.full(len(data["coordinates"]), np.nan)
    dimensions = data["coordinates"].shape[1]
    for response in final["responses"]:
        for dof, (value, bounds) in enumerate(zip(response["displacements"].ravel(), data["displacement_bounds"])):
            bound = bounds[0] if value < 0 else bounds[1]
            if bound is None:
                continue
            ratio = abs(value)/abs(bound) if bound != 0 else (0.0 if value == 0 else np.inf)
            node = dof//dimensions
            ratios[node] = max(0.0 if np.isnan(ratios[node]) else ratios[node], float(ratio))
    return ratios


def structural_weight(areas, data):
    """Weight in pounds from decoded member areas, lengths and weight density."""
    return float(np.sum(data["density"] * areas * data["lengths"]))


def evaluate_fitness(chromosome, data, penalty_coefficient):
    """Analyze one design in memory under every required load case."""
    score = {"fitness": float("inf"), "weight": float("inf"), "violation": float("inf"),
             "feasible": False, "responses": [], "fem_evaluations": 0, "error": None}
    attempted = [0]
    try:
        x = np.asarray(chromosome, dtype=float)
        if x.shape != data["lower"].shape or not np.all(np.isfinite(x)):
            raise ValueError("Invalid chromosome dimensions or values.")
        if np.any(x < data["lower"]) or np.any(x > data["upper"]):
            raise ValueError("Chromosome is outside its area bounds.")
        areas = data["grouping"] @ x
        stiffnesses = data["modulus"] * areas / data["lengths"]  # EA/L, kip/in.
        weight = structural_weight(areas, data)
        responses = femsolver.analyze_load_cases(data["coordinates"], data["connectivity"],
                    stiffnesses, areas, data["loads"], data["prescribed"], attempted)
        violation = sum(constraint_violation(response["stresses"], response["displacements"], data)
                        for response in responses)
        violation = 0.0 if violation <= FEASIBILITY_TOLERANCE else violation
        fitness = weight + penalty_coefficient * violation
        if not all(np.isfinite(value) for value in [weight, violation, fitness]):
            raise ValueError("Nonfinite fitness or constraint results.")
        score.update(fitness=float(fitness), weight=weight, violation=violation,
                     feasible=(violation == 0), responses=responses,
                     areas=areas, stiffnesses=stiffnesses)
    except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError, OverflowError) as error:
        score["error"] = str(error)
    score["fem_evaluations"] = attempted[0]
    return score


def initialize_population(data, population_size, rng):
    """Uniform sampling inside the benchmark's allowable area bounds."""
    return data["lower"] + rng.random((population_size, len(data["lower"]))) * (data["upper"]-data["lower"])


def tournament_selection(population, scores, tournament_size, rng):
    participants = rng.choice(len(population), tournament_size, replace=False)
    winner = min(participants, key=lambda i: scores[i]["fitness"])
    return population[winner].copy()


def crossover(first, second, probability, rng):
    if rng.random() >= probability:
        return first.copy(), second.copy()
    alpha = rng.random(len(first))
    return alpha*first+(1-alpha)*second, (1-alpha)*first+alpha*second


def mutate(chromosome, data, probability, beta, rng):
    child = chromosome.copy()
    for j in range(len(child)):
        if rng.random() < probability:
            scale = data["upper"][j]-data["lower"][j]
            child[j] += rng.normal(0.0, beta*scale)
    return np.clip(child, data["lower"], data["upper"])


def next_generation(population, scores, data, elite_count, tournament_size,
                    crossover_probability, mutation_probability, beta, rng):
    ranked = sorted(range(len(population)), key=lambda i: scores[i]["fitness"])
    children = [population[i].copy() for i in ranked[:elite_count]]
    new_scores = [scores[i] for i in ranked[:elite_count]]
    while len(children) < len(population):
        first = tournament_selection(population, scores, tournament_size, rng)
        second = tournament_selection(population, scores, tournament_size, rng)
        for child in crossover(first, second, crossover_probability, rng):
            if len(children) == len(population):
                break
            children.append(mutate(child, data, mutation_probability, beta, rng))
            new_scores.append(None)
    return np.asarray(children), new_scores


def genetic_algorithm(data, population_size, max_generations, tournament_size, crossover_probability,
                      mutation_strength_max, mutation_strength_min, elite_count, penalty_multiplier, random_seed,
                      min_generations, stagnation_limit, stagnation_tolerance):
    if type(population_size) is not int or population_size < 1 or type(max_generations) is not int or max_generations < 0:
        raise ValueError("Population size must be positive and generations nonnegative integers.")
    if type(min_generations) is not int or not 0 <= min_generations <= max_generations:
        raise ValueError("Minimum generations must be between zero and maximum generations.")
    if type(stagnation_limit) is not int or stagnation_limit < 1:
        raise ValueError("Stagnation limit must be a positive integer.")
    if not np.isfinite(stagnation_tolerance) or stagnation_tolerance <= 0:
        raise ValueError("Stagnation tolerance must be finite and positive.")
    if type(tournament_size) is not int or not 1 <= tournament_size <= population_size:
        raise ValueError("Tournament size must be between 1 and population size.")
    if type(elite_count) is not int or not 0 <= elite_count <= population_size:
        raise ValueError("Elite count must be between 0 and population size.")
    if not np.isfinite(penalty_multiplier) or penalty_multiplier <= 0:
        raise ValueError("Penalty multiplier must be finite and positive.")
    if not np.isfinite(crossover_probability) or not 0 <= crossover_probability <= 1:
        raise ValueError("Crossover probability must be between 0 and 1.")
    if not all(np.isfinite(value) for value in [mutation_strength_min, mutation_strength_max]) or not 0 <= mutation_strength_min <= mutation_strength_max:
        raise ValueError("Mutation strengths must satisfy 0 <= minimum <= maximum.")
    rng = np.random.default_rng(random_seed)
    mutation_probability = 1.0/len(data["lower"])
    population = initialize_population(data, population_size, rng)
    # Include every initial individual; calculating weight requires no FEM solve.
    initial_weights = [structural_weight(data["grouping"] @ x, data) for x in population]
    initial_median_weight = float(np.median(initial_weights))
    penalty_coefficient = float(penalty_multiplier * initial_median_weight)
    if not np.isfinite(penalty_coefficient) or penalty_coefficient <= 0:
        raise ValueError("The scaled penalty coefficient must be finite and positive.")
    scores = [None]*population_size
    history = []
    best_areas, best_weight = None, None
    candidate_count, fem_count = 0, 0
    reference_weight, stagnation_count = None, 0
    termination_reason = "Maximum generations reached"
    for generation in range(max_generations+1):
        for i, chromosome in enumerate(population):
            if scores[i] is not None:
                continue  # Reuse elite fitness and FEM results.
            score = evaluate_fitness(chromosome, data, penalty_coefficient)
            scores[i] = score
            candidate_count += 1
            fem_count += score["fem_evaluations"]
            if score["feasible"] and (best_weight is None or score["weight"] < best_weight):
                best_areas = chromosome.copy()
                best_weight = score["weight"]
        valid = [score for score in scores if np.isfinite(score["fitness"])]
        minimum = min(score["fitness"] for score in valid) if valid else None
        violation = min(score["violation"] for score in valid) if valid else None
        mean_violation = float(np.mean([score["violation"] for score in valid])) if valid else None
        percentage = 100.0*sum(score["feasible"] for score in scores)/population_size
        history.append([generation, minimum, best_weight, violation, percentage, mean_violation])
        if best_weight is not None:
            if reference_weight is None:
                reference_weight = best_weight  # Start counting after the first feasible generation.
            else:
                relative_improvement = (reference_weight-best_weight)/reference_weight
                if relative_improvement >= stagnation_tolerance:
                    reference_weight = best_weight
                    stagnation_count = 0
                else:
                    stagnation_count += 1
        stagnant = generation >= min_generations and stagnation_count >= stagnation_limit
        if generation % 10 == 0 or generation == max_generations or stagnant:
            print(f"Generation {generation}/{max_generations}: best feasible weight = {best_weight}, feasible = {percentage:.0f}%")
        if generation == max_generations:
            break
        if stagnant:
            termination_reason = "Stagnation"
            break
        beta = mutation_strength_max-(mutation_strength_max-mutation_strength_min)*(generation+1)/max_generations
        population, scores = next_generation(population, scores, data, elite_count, tournament_size,
                              crossover_probability, mutation_probability, beta, rng)
    if termination_reason == "Stagnation":
        termination_details = (f"No significant improvement in best feasible weight for {stagnation_count} consecutive generations "
                               f"(required improvement: {100*stagnation_tolerance:g}%; stagnation limit: {stagnation_limit}; "
                               f"minimum generations: {min_generations}).")
    else:
        termination_details = f"Completed the maximum of {max_generations} generations."
    return {"best_areas": best_areas, "best_weight": best_weight, "history": history, "candidate_evaluations": candidate_count,
            "fem_evaluations": fem_count, "generations": generation,
            "termination_reason": termination_reason, "termination_details": termination_details,
            "stagnation_count": stagnation_count, "penalty_multiplier": float(penalty_multiplier),
            "initial_population_median_weight": initial_median_weight,
            "penalty_coefficient": penalty_coefficient}
