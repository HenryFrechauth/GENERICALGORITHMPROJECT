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

plt.plot(
    crossover_rates,
    average_results,
    marker='o'
)

plt.xlabel("Crossover Rate")
plt.ylabel("Average Fitness")

plt.title("Crossover Rate Experiment")

plt.grid()


plt.show()
plt.close()