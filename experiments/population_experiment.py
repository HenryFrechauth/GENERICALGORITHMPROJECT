import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            '..'
        )
    )
)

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

    print("Population Size:", size)
    print("Average Fitness:", average_fitness)
    print()

plt.figure(figsize=(8,5))

plt.plot(
    population_sizes,
    average_results,
    marker='o'
)

plt.xlabel("Population Size")
plt.ylabel("Average Fitness")

plt.title("Population Size Experiment")

plt.grid()


plt.show()
plt.close()