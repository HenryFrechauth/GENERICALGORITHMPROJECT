import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import src.ga as ga

import numpy as np
import matplotlib.pyplot as plt

population_sizes = [20, 50, 100, 200]

average_results = []

for size in population_sizes:

    ga.POPULATION_SIZE = size

    fitness_values = []

    for _ in range(30):

        best_x, best_fitness, _, _ = ga.genetic_algorithm()

        fitness_values.append(best_fitness)

    average_fitness = np.mean(fitness_values)

    average_results.append(average_fitness)

plt.plot(population_sizes, average_results, marker='o')

plt.xlabel("Population Size")
plt.ylabel("Average Fitness")
plt.title("Population Size Experiment")

plt.grid()

plt.show()

# =========================================
# MUTATION RATE EXPERIMENT
# =========================================

mutation_rates = [0.001, 0.01, 0.05]

average_results = []

for mutation in mutation_rates:

    ga.MUTATION_RATE = mutation

    fitness_values = []

    for _ in range(30):

        best_x, best_fitness, _, _ = ga.genetic_algorithm()

        fitness_values.append(best_fitness)

    average_fitness = np.mean(fitness_values)

    average_results.append(average_fitness)

    print("Mutation Rate:", mutation)
    print("Average Fitness:", average_fitness)
    print()

    plt.figure(figsize=(8,5))

plt.plot(mutation_rates, average_results, marker='o')

plt.xlabel("Mutation Rate")
plt.ylabel("Average Fitness")
plt.title("Mutation Rate vs Average Fitness")

plt.grid()

plt.show()

# =========================================
# CROSSOVER RATE EXPERIMENT
# =========================================

crossover_rates = [0.6, 0.8, 0.9]

average_results = []

for crossover in crossover_rates:

    ga.CROSSOVER_RATE = crossover

    fitness_values = []

    for _ in range(30):

        best_x, best_fitness, _, _ = ga.genetic_algorithm()

        fitness_values.append(best_fitness)

    average_fitness = np.mean(fitness_values)

    average_results.append(average_fitness)

    print("Crossover Rate:", crossover)
    print("Average Fitness:", average_fitness)
    print()

    plt.figure(figsize=(8,5))

plt.plot(crossover_rates, average_results, marker='o')

plt.xlabel("Crossover Rate")
plt.ylabel("Average Fitness")
plt.title("Crossover Rate vs Average Fitness")

plt.grid()

plt.show()

# =========================================
# POPULATION SIZE EXPERIMENT
# =========================================

population_sizes = [20, 50, 100, 200]

average_results = []

for size in population_sizes:

    ga.POPULATION_SIZE = size

    fitness_values = []

    for _ in range(30):

        best_x, best_fitness, _, _ = ga.genetic_algorithm()

        fitness_values.append(best_fitness)

    average_fitness = np.mean(fitness_values)

    average_results.append(average_fitness)

    print("Population Size:", size)
    print("Average Fitness:", average_fitness)
    print()

    plt.figure(figsize=(8,5))

plt.plot(population_sizes, average_results, marker='o')

plt.xlabel("Population Size")
plt.ylabel("Average Fitness")
plt.title("Population Size vs Average Fitness")

plt.grid()

plt.show()