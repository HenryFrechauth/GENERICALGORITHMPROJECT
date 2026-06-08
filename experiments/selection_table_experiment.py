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

methods = [
    "tournament",
    "roulette",
    "rank",
    "sus"
]

print("\nSELECTION METHOD COMPARISON")
print("-" * 60)

results_table = []

for method in methods:

    ga.SELECTION_METHOD = method

    fitness_results = []

    for _ in range(30):

        _, best_fitness, _, _ = ga.genetic_algorithm()

        fitness_results.append(best_fitness)

    avg = np.mean(fitness_results)
    std = np.std(fitness_results)

    results_table.append((method, avg, std))

    print(f"Method: {method}")
    print(f"Average Fitness: {avg:.6f}")
    print(f"Standard Deviation: {std:.6f}")
    print()

print("\nTABLE RESULTS")
print("-" * 60)
print("Method\t\tAverage Fitness\tStd Dev")

for method, avg, std in results_table:
    print(f"{method}\t\t{avg:.6f}\t\t{std:.6f}")