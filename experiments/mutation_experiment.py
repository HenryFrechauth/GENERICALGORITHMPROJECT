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

plt.plot(
    mutation_rates,
    average_results,
    marker='o'
)

plt.xlabel("Mutation Rate")
plt.ylabel("Average Fitness")

plt.title("Mutation Rate Experiment")

plt.grid()


plt.show()
plt.close()