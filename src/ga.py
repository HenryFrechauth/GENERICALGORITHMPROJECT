import random
import numpy as np

# =========================================
# PARAMETERS
# =========================================

POPULATION_SIZE = 100
CHROMOSOME_LENGTH = 11
GENERATIONS = 200

CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.01

ELITISM = True

SELECTION_METHOD = "tournament"

# =========================================
# FITNESS FUNCTION
# =========================================

def fitness_function(x):

    return 1 + ((np.exp(x) * np.sin(np.pi * x)) - 1) / x

# =========================================
# CREATE CHROMOSOME
# =========================================

def create_chromosome():

    chromosome = ""

    for _ in range(CHROMOSOME_LENGTH):
        chromosome += random.choice(["0", "1"])

    return chromosome

# =========================================
# DECODE CHROMOSOME
# =========================================

def decode_chromosome(chromosome):

    integer_value = int(chromosome, 2)

    x = 1.5 + (
        integer_value / (2**CHROMOSOME_LENGTH - 1)
    ) * (3.5 - 1.5)

    return x

# =========================================
# CREATE POPULATION
# =========================================

def create_population():

    population = []

    for _ in range(POPULATION_SIZE):
        population.append(create_chromosome())

    return population

# =========================================
# EVALUATE POPULATION
# =========================================

def evaluate_population(population):

    fitness_values = []

    for chromosome in population:

        x = decode_chromosome(chromosome)

        fitness = fitness_function(x)

        fitness_values.append(fitness)

    return fitness_values

# =========================================
# TOURNAMENT SELECTION
# =========================================

def tournament_selection(population, fitness_values, k=3):

    contestants = random.sample(
        list(zip(population, fitness_values)),
        k
    )

    contestants.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return contestants[0][0]

# =========================================
# ROULETTE SELECTION
# =========================================

def roulette_selection(population, fitness_values):

    min_fitness = min(fitness_values)

    if min_fitness < 0:

        adjusted_fitness = [
            fitness - min_fitness + 1
            for fitness in fitness_values
        ]

    else:

        adjusted_fitness = fitness_values

    total_fitness = sum(adjusted_fitness)

    probabilities = [
        fitness / total_fitness
        for fitness in adjusted_fitness
    ]

    selected = np.random.choice(
        population,
        p=probabilities
    )

    return selected

# =========================================
# RANK SELECTION
# =========================================

def rank_selection(population, fitness_values):

    ranked = sorted(
        zip(population, fitness_values),
        key=lambda item: item[1]
    )

    chromosomes = [
        chromosome
        for chromosome, fitness in ranked
    ]

    ranks = np.arange(
        1,
        len(population) + 1
    )

    probabilities = ranks / np.sum(ranks)

    selected = np.random.choice(
        chromosomes,
        p=probabilities
    )

    return selected

# =========================================
# STOCHASTIC UNIVERSAL SAMPLING (SUS)
# =========================================

def sus_selection(population, fitness_values):

    min_fitness = min(fitness_values)

    if min_fitness < 0:

        adjusted_fitness = [
            fitness - min_fitness + 1
            for fitness in fitness_values
        ]

    else:

        adjusted_fitness = fitness_values

    total_fitness = sum(adjusted_fitness)

    probabilities = [
        fitness / total_fitness
        for fitness in adjusted_fitness
    ]

    cumulative = np.cumsum(probabilities)

    pointer = random.random()

    for chromosome, value in zip(
        population,
        cumulative
    ):

        if pointer <= value:
            return chromosome

    return population[-1]

# =========================================
# SELECTION WRAPPER
# =========================================

def select_parent(population, fitness_values):

    if SELECTION_METHOD == "tournament":

        return tournament_selection(
            population,
            fitness_values
        )

    elif SELECTION_METHOD == "roulette":

        return roulette_selection(
            population,
            fitness_values
        )

    elif SELECTION_METHOD == "rank":

        return rank_selection(
            population,
            fitness_values
        )

    elif SELECTION_METHOD == "sus":

        return sus_selection(
            population,
            fitness_values
        )

    else:

        return tournament_selection(
            population,
            fitness_values
        )

# =========================================
# CROSSOVER
# =========================================

def crossover(parent1, parent2):

    if random.random() < CROSSOVER_RATE:

        point = random.randint(
            1,
            CHROMOSOME_LENGTH - 1
        )

        child1 = (
            parent1[:point] +
            parent2[point:]
        )

        child2 = (
            parent2[:point] +
            parent1[point:]
        )

        return child1, child2

    return parent1, parent2

# =========================================
# MUTATION
# =========================================

def mutate(chromosome):

    new_chromosome = ""

    for bit in chromosome:

        if random.random() < MUTATION_RATE:

            if bit == "0":
                new_chromosome += "1"
            else:
                new_chromosome += "0"

        else:

            new_chromosome += bit

    return new_chromosome

# =========================================
# MAIN GENETIC ALGORITHM
# =========================================

def genetic_algorithm():

    population = create_population()

    best_history = []
    average_history = []

    best_solution = None
    best_fitness = -999999

    for generation in range(GENERATIONS):

        fitness_values = evaluate_population(
            population
        )

        generation_best_index = np.argmax(
            fitness_values
        )

        generation_best_chromosome = population[
            generation_best_index
        ]

        generation_best_fitness = fitness_values[
            generation_best_index
        ]

        if generation_best_fitness > best_fitness:

            best_fitness = generation_best_fitness

            best_solution = generation_best_chromosome

        best_history.append(
            best_fitness
        )

        average_history.append(
            np.mean(fitness_values)
        )

        new_population = []

        if ELITISM:

            new_population.append(
                best_solution
            )

        while len(new_population) < POPULATION_SIZE:

            parent1 = select_parent(
                population,
                fitness_values
            )

            parent2 = select_parent(
                population,
                fitness_values
            )

            child1, child2 = crossover(
                parent1,
                parent2
            )

            child1 = mutate(child1)
            child2 = mutate(child2)

            new_population.append(
                child1
            )

            if len(new_population) < POPULATION_SIZE:

                new_population.append(
                    child2
                )

        population = new_population

    best_x = decode_chromosome(
        best_solution
    )

    return (
        best_x,
        best_fitness,
        best_history,
        average_history
    )