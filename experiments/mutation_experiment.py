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

# Mutation rates to test
mutation_rates = [0.001, 0.01, 0.05]

average_results = []
std_results = []

print("\nMUTATION RATE EXPERIMENT")
print("-" * 50)

for mutation in mutation_rates:

    ga.MUTATION_RATE = mutation

    fitness_values = []

    # Run GA 30 times
    for _ in range(30):

        best_x, best_fitness, _, _ = ga.genetic_algorithm()

        fitness_values.append(best_fitness)

    average_fitness = np.mean(fitness_values)
    std_fitness = np.std(fitness_values)

    average_results.append(average_fitness)
    std_results.append(std_fitness)

    print(f"Mutation Rate: {mutation}")
    print(f"Average Fitness: {average_fitness:.6f}")
    print(f"Standard Deviation: {std_fitness:.6f}")
    print()

# Table format for report
print("\nTABLE RESULTS")
print("-" * 50)
print("Mutation Rate\tAverage Fitness\tStd Dev")

for mutation, avg, std in zip(
    mutation_rates,
    average_results,
    std_results
):
    print(f"{mutation}\t\t{avg:.6f}\t\t{std:.6f}")

# Graph
plt.figure(figsize=(8, 5))

plt.plot(
    mutation_rates,
    average_results,
    marker='o'
)

plt.xlabel("Mutation Rate")
plt.ylabel("Average Fitness")
plt.title("Mutation Rate Optimization")
plt.grid(True)

# Prevent scientific notation
plt.ticklabel_format(
    style='plain',
    axis='y'
)

plt.show()