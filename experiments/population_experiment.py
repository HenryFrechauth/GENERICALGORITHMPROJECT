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

# Population sizes to test
population_sizes = [20, 50, 100, 200]

average_results = []
std_results = []

print("\nPOPULATION SIZE EXPERIMENT")
print("-" * 50)

for size in population_sizes:

    ga.POPULATION_SIZE = size

    fitness_values = []

    # Run GA 30 times
    for _ in range(30):

        best_x, best_fitness, _, _ = ga.genetic_algorithm()

        fitness_values.append(best_fitness)

    average_fitness = np.mean(fitness_values)
    std_fitness = np.std(fitness_values)

    average_results.append(average_fitness)
    std_results.append(std_fitness)

    print(f"Population Size: {size}")
    print(f"Average Fitness: {average_fitness:.6f}")
    print(f"Standard Deviation: {std_fitness:.6f}")
    print()

# Table format for report
print("\nTABLE RESULTS")
print("-" * 50)
print("Population Size\tAverage Fitness\tStd Dev")

for size, avg, std in zip(
    population_sizes,
    average_results,
    std_results
):
    print(f"{size}\t\t{avg:.6f}\t\t{std:.6f}")

# Graph
plt.figure(figsize=(8, 5))

plt.plot(
    population_sizes,
    average_results,
    marker='o'
)

plt.xlabel("Population Size")
plt.ylabel("Average Fitness")
plt.title("Population Size Optimization")
plt.grid(True)

plt.ticklabel_format(
    style='plain',
    axis='y'
)

plt.show()