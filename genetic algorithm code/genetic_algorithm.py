# This code was developed with the assistance of generative AI.
"""Optimize the independent member areas using a real-valued genetic algorithm with FEM-based penalized fitness.

Source: https://doi.org/10.1007/978-3-662-44874-8
Eiben and Smith (2015), 2nd ed.; section numbers cited below.
"""

import numpy as np
import femsolver

FEASIBILITY_TOLERANCE = 1e-8
HISTORY_COLUMNS = ["generation", "minimum_fitness", "best_feasible_weight_lb",
                   "minimum_total_violation", "feasible_percentage", "mean_total_violation"]


def decode_chromosome(chromosome, data):
    """Sections 3.2.1 and 4.4.

    Map independent area variables to member areas using the project grouping matrix.
    """
    return data["grouping"] @ chromosome


def structural_weight(element_areas, data):
    """Section 3.2.2.

    Calculate structural weight from member areas, lengths, and weight density.
    """
    return float(np.sum(data["density"] * element_areas * data["lengths"]))


def constraint_violation(stresses, displacements, data):
    """Sections 8.2 and 8.2.2.

    Sum the positive normalized stress and displacement violations for one load case.
    """
    g_tension = stresses/data["tensile_allowable"] - 1
    g_compression = stresses/data["compressive_allowable"] - 1  # Negative limit.
    limits = data["displacement_limits"]
    constrained = np.isfinite(limits)
    g_displacement = np.abs(displacements.ravel()[constrained])/limits[constrained] - 1
    return float(np.maximum(0, g_tension).sum()
                 + np.maximum(0, g_compression).sum()
                 + np.maximum(0, g_displacement).sum())


def evaluate_fitness(chromosome, data, penalty_weight, weight=None):
    """Sections 3.2.2, 8.2.2, and 13.2.1.

    Evaluate all load cases and add the project’s fixed weighted penalty to structural weight.
    """
    score = {"fitness": float("inf"), "weight": float("inf"),
             "violation": float("inf"), "penalty": float("inf"),
             "feasible": False, "responses": [], "fem_evaluations": 0, "error": None}
    attempted = [0]
    try:
        chromosome = np.asarray(chromosome, dtype=float)
        if chromosome.shape != data["lower"].shape or not np.all(np.isfinite(chromosome)):
            raise ValueError("Invalid chromosome dimensions or values.")
        if np.any(chromosome < data["lower"]) or np.any(chromosome > data["upper"]):
            raise ValueError("Chromosome is outside its area bounds.")
        element_areas = decode_chromosome(chromosome, data)
        stiffnesses = data["modulus"] * element_areas / data["lengths"]
        if weight is None:
            weight = structural_weight(element_areas, data)
        responses = femsolver.analyze_load_cases(
            data["coordinates"], data["connectivity"], stiffnesses, element_areas,
            data["loads"], data["prescribed"], attempted)
        violation = sum(constraint_violation(response["stresses"], response["displacements"], data)
                        for response in responses)
        penalty = penalty_weight * violation  # P, in pounds.
        fitness = weight + penalty  # W'. Do not erase small violations from the penalty.
        if not all(np.isfinite(value) for value in [weight, violation, penalty, fitness]):
            raise ValueError("Nonfinite fitness or constraint results.")
        score.update(fitness=float(fitness), weight=weight, violation=violation, penalty=penalty,
                     feasible=(violation <= FEASIBILITY_TOLERANCE), responses=responses,
                     areas=element_areas, stiffnesses=stiffnesses)
    except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError, OverflowError) as error:
        score["error"] = str(error)
    score["fem_evaluations"] = attempted[0]
    return score


def displacement_utilization(data, final):
    """Calculate each node’s maximum displacement utilization across all load cases.
    """
    limits = data["displacement_limits"]
    constrained = np.isfinite(limits)
    ratios = np.full(limits.shape, np.nan)
    for response in final["responses"]:
        values = np.abs(response["displacements"].ravel()[constrained])/limits[constrained]
        ratios[constrained] = np.fmax(ratios[constrained], values)
    node_ratios = []
    for components in ratios.reshape(data["coordinates"].shape):
        node_ratios.append(np.nanmax(components) if np.any(np.isfinite(components)) else np.nan)
    return np.array(node_ratios)


def initialize_population(data, population_size, rng):
    """Sections 3.2.3 and 3.2.7.

    Generate a population of chromosomes sampled uniformly within the area bounds.
    """
    return data["lower"] + rng.random((population_size, len(data["lower"]))) * (data["upper"]-data["lower"])


def tournament_selection(population, scores, number_of_parents, tournament_size, rng):
    """Section 5.2.4.

    Build the mating pool by copying the lowest-fitness chromosome from each independent tournament.
    """
    mating_pool = np.empty((number_of_parents, population.shape[1]))
    for row in range(number_of_parents):
        participants = rng.choice(len(population), tournament_size, replace=False)
        winner = min(participants, key=lambda index: scores[index]["fitness"])
        mating_pool[row] = population[winner]
    return mating_pool


def crossover(mating_pool, number_of_offspring, probability, rng):
    """Section 4.4.3.

    Create paired offspring using the project’s shared vector of gene-wise arithmetic weights.
    """
    offspring = np.empty_like(mating_pool)
    for row in range(0, len(mating_pool), 2):
        first, second = mating_pool[row], mating_pool[row+1]
        if rng.random() < probability:
            alpha = rng.random(mating_pool.shape[1])
            offspring[row] = alpha*first + (1-alpha)*second
            offspring[row+1] = (1-alpha)*first + alpha*second
        else:
            offspring[row:row+2] = mating_pool[row:row+2]
    return offspring[:number_of_offspring]


def mutate(offspring, data, probability, mutation_strength, rng):
    """Section 4.4.1.

    Apply Gaussian mutations using project range-scaled step sizes and clip genes to the area bounds.
    """
    mutated_offspring = offspring.copy()
    mutation_step_size = mutation_strength * (data["upper"]-data["lower"])
    for row in range(len(mutated_offspring)):
        for gene in range(mutated_offspring.shape[1]):
            if rng.random() < probability:
                mutated_offspring[row, gene] += rng.normal(0, mutation_step_size[gene])
    return np.clip(mutated_offspring, data["lower"], data["upper"])


def next_generation(population, scores, data, elite_count, tournament_size,
                    crossover_probability, mutation_probability, mutation_strength, penalty_weight, rng):
    """Sections 5.3.1 and 5.3.2.

    Combine unchanged elites with newly generated and evaluated offspring to form the next population.
    """
    ranked = sorted(range(len(population)), key=lambda index: scores[index]["fitness"])
    elite_population = population[ranked[:elite_count]].copy()  # [E].
    elite_scores = [scores[index] for index in ranked[:elite_count]]
    number_of_offspring = len(population)-elite_count
    number_of_parents = number_of_offspring + number_of_offspring % 2
    mating_pool = tournament_selection(population, scores, number_of_parents, tournament_size, rng)
    offspring = crossover(mating_pool, number_of_offspring, crossover_probability, rng)
    mutated_offspring = mutate(offspring, data, mutation_probability, mutation_strength, rng)
    offspring_scores = [evaluate_fitness(chromosome, data, penalty_weight) for chromosome in mutated_offspring]
    population = np.vstack((elite_population, mutated_offspring))
    return population, elite_scores + offspring_scores, sum(score["fem_evaluations"] for score in offspring_scores)


def genetic_algorithm(data, population_size, max_generations, tournament_size, crossover_probability,
                      mutation_strength_max, mutation_strength_min, elite_count, penalty_multiplier, random_seed,
                      min_generations, stagnation_limit, stagnation_tolerance):
    """Sections 3.1 and 3.2.8.

    Run the genetic algorithm while tracking the lightest feasible design until the generation or stagnation limit is reached.
    """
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
    if (not np.all(np.isfinite(data["lower"])) or not np.all(np.isfinite(data["upper"]))
            or np.any(data["lower"] <= 0) or np.any(data["upper"] < data["lower"])):
        raise ValueError("Area search bounds must be finite, positive, and ordered.")
    rng = np.random.default_rng(random_seed)
    mutation_probability = 1.0/len(data["lower"])
    population = initialize_population(data, population_size, rng)
    initial_weights = [structural_weight(decode_chromosome(chromosome, data), data) for chromosome in population]
    # Project choice: median-based penalty scaling stays fixed for the run.
    reference_weight = float(np.median(initial_weights))
    penalty_weight = float(penalty_multiplier * reference_weight)
    if not np.isfinite(penalty_weight) or penalty_weight <= 0:
        raise ValueError("Penalty weight must be finite and positive.")
    # Reuse each initial weight; FEM is evaluated once per initial chromosome.
    scores = [evaluate_fitness(chromosome, data, penalty_weight, weight)
              for chromosome, weight in zip(population, initial_weights)]
    candidate_count = population_size
    fem_count = sum(score["fem_evaluations"] for score in scores)
    history = []
    best_areas, best_weight = None, None
    stagnation_reference_weight, stagnation_count = None, 0
    termination_reason = "Maximum generations reached"
    # Section 3.2.8.
    # Track the best feasible weight and apply the project stagnation criterion.
    for generation in range(max_generations+1):
        for chromosome, score in zip(population, scores):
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
            if stagnation_reference_weight is None:
                stagnation_reference_weight = best_weight
                stagnation_count = 0
            else:
                relative_improvement = (stagnation_reference_weight-best_weight)/stagnation_reference_weight
                if relative_improvement >= stagnation_tolerance:
                    stagnation_reference_weight = best_weight
                    stagnation_count = 0
                else:
                    stagnation_count += 1
        stagnant = (best_weight is not None and generation >= min_generations
                    and stagnation_count >= stagnation_limit)
        if generation % 10 == 0 or generation == max_generations or stagnant:
            print(f"Generation {generation}/{max_generations}: best feasible weight = {best_weight}, feasible = {percentage:.0f}%")
        if generation >= max_generations:
            break
        if stagnant:
            termination_reason = "Stagnation"
            break
        # Sections 8.2.1 and 8.3.2.
        # Decrease mutation strength linearly using the parent generation index.
        mutation_strength = mutation_strength_max - (mutation_strength_max-mutation_strength_min)*generation/max_generations
        population, scores, new_fem_count = next_generation(
            population, scores, data, elite_count, tournament_size, crossover_probability,
            mutation_probability, mutation_strength, penalty_weight, rng)
        candidate_count += population_size-elite_count
        fem_count += new_fem_count
    if termination_reason == "Stagnation":
        termination_details = (f"No significant improvement in best feasible weight for {stagnation_count} consecutive generations "
                               f"(required improvement: {100*stagnation_tolerance:g}%; stagnation limit: {stagnation_limit}; "
                               f"minimum generations: {min_generations}).")
    else:
        termination_details = f"Completed the maximum of {max_generations} generations."
    return {"best_areas": best_areas, "best_weight": best_weight, "history": history,
            "candidate_evaluations": candidate_count, "fem_evaluations": fem_count, "generations": generation,
            "termination_reason": termination_reason, "termination_details": termination_details,
            "stagnation_count": stagnation_count, "penalty_multiplier": float(penalty_multiplier),
            "reference_weight": reference_weight, "penalty_weight": penalty_weight}
