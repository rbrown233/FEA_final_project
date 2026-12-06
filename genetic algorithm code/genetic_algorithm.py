"""Real-valued sizing optimization. All user settings are passed from main.py."""

import numpy as np
import femsolver

FEASIBILITY_TOLERANCE = 1e-8  # Tolerance on the sum of dimensionless violations.
HISTORY_COLUMNS = ["generation", "minimum_fitness", "average_fitness",
                   "best_feasible_weight_lb", "average_total_violation", "feasible_percentage"]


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
        weight = float(np.sum(data["density"] * areas * data["lengths"]))  # lb, once per design.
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
    """Uniform sampling; sampling_upper is finite even for unbounded variables."""
    return data["lower"] + rng.random((population_size, len(data["lower"]))) * (data["sampling_upper"]-data["lower"])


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
            scale = data["sampling_upper"][j]-data["lower"][j]
            if not np.isfinite(data["upper"][j]):
                scale = max(scale, child[j]-data["lower"][j])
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


def genetic_algorithm(data, population_size, generations, tournament_size, crossover_probability,
                      mutation_strength_max, mutation_strength_min, elite_count, penalty_coefficient, random_seed):
    if type(population_size) is not int or population_size < 1 or type(generations) is not int or generations < 0:
        raise ValueError("Population size must be positive and generations nonnegative integers.")
    if type(tournament_size) is not int or not 1 <= tournament_size <= population_size:
        raise ValueError("Tournament size must be between 1 and population size.")
    if type(elite_count) is not int or not 0 <= elite_count <= population_size:
        raise ValueError("Elite count must be between 0 and population size.")
    if not np.isfinite(penalty_coefficient) or penalty_coefficient <= 0:
        raise ValueError("Penalty coefficient must be finite and positive.")
    if not np.isfinite(crossover_probability) or not 0 <= crossover_probability <= 1:
        raise ValueError("Crossover probability must be between 0 and 1.")
    if not all(np.isfinite(value) for value in [mutation_strength_min, mutation_strength_max]) or not 0 <= mutation_strength_min <= mutation_strength_max:
        raise ValueError("Mutation strengths must satisfy 0 <= minimum <= maximum.")
    rng = np.random.default_rng(random_seed)
    mutation_probability = 1.0/len(data["lower"])
    population = initialize_population(data, population_size, rng)
    scores = [None]*population_size
    history, best = [], None
    candidate_count, fem_count = 0, 0
    for generation in range(generations+1):
        for i, chromosome in enumerate(population):
            if scores[i] is not None:
                continue  # Reuse elite fitness and FEM results.
            score = evaluate_fitness(chromosome, data, penalty_coefficient)
            scores[i] = score
            candidate_count += 1
            fem_count += score["fem_evaluations"]
            if score["feasible"] and (best is None or score["weight"] < best[1]["weight"]):
                best = (chromosome.copy(), score)
        valid = [score for score in scores if np.isfinite(score["fitness"])]
        minimum = min(score["fitness"] for score in valid) if valid else None
        average = float(np.mean([score["fitness"] for score in valid])) if valid else None
        violation = float(np.mean([score["violation"] for score in valid])) if valid else None
        best_weight = best[1]["weight"] if best is not None else None
        percentage = 100.0*sum(score["feasible"] for score in scores)/population_size
        history.append([generation, minimum, average, best_weight, violation, percentage])
        if generation % 10 == 0 or generation == generations:
            print(f"Generation {generation}/{generations}: best feasible weight = {best_weight}, feasible = {percentage:.0f}%")
        if generation < generations:
            beta = mutation_strength_max-(mutation_strength_max-mutation_strength_min)*(generation+1)/generations
            population, scores = next_generation(population, scores, data, elite_count, tournament_size,
                                  crossover_probability, mutation_probability, beta, rng)
    return {"best": best, "history": history, "candidate_evaluations": candidate_count,
            "fem_evaluations": fem_count}
