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

# Crossover rates to test
crossover_rates = [0.6, 0.8, 0.9]

average_results = []
std_results = []

print("\nCROSSOVER RATE EXPERIMENT")
print("-" * 50)

for crossover in crossover_rates:

    ga.CROSSOVER_RATE = crossover

    fitness_values = []

    # Run GA 30 times
    for _ in range(30):

        best_x, best_fitness, _, _ = ga.genetic_algorithm()

        fitness_values.append(best_fitness)

    average_fitness = np.mean(fitness_values)
    std_fitness = np.std(fitness_values)

    average_results.append(average_fitness)
    std_results.append(std_fitness)

    print(f"Crossover Rate: {crossover}")
    print(f"Average Fitness: {average_fitness:.6f}")
    print(f"Standard Deviation: {std_fitness:.6f}")
    print()

# Table format for report
print("\nTABLE RESULTS")
print("-" * 50)
print("Crossover Rate\tAverage Fitness\tStd Dev")

for crossover, avg, std in zip(
    crossover_rates,
    average_results,
    std_results
):
    print(f"{crossover}\t\t{avg:.6f}\t\t{std:.6f}")

# Graph
plt.figure(figsize=(8, 5))

plt.plot(
    crossover_rates,
    average_results,
    marker='o'
)

plt.xlabel("Crossover Rate")
plt.ylabel("Average Fitness")
plt.title("Crossover Rate Optimization")
plt.grid(True)

plt.ticklabel_format(
    style='plain',
    axis='y'
)

plt.show()