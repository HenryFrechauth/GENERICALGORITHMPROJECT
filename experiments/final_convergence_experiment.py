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

import matplotlib.pyplot as plt

ga.POPULATION_SIZE = 100
ga.MUTATION_RATE = 0.01
ga.CROSSOVER_RATE = 0.8
ga.SELECTION_METHOD = "tournament"

best_x, best_fitness, best_history, average_history = ga.genetic_algorithm()

print("Best x:", best_x)
print("Best fitness:", best_fitness)

plt.figure(figsize=(10,5))

plt.plot(
    best_history,
    label="Best Fitness"
)

plt.plot(
    average_history,
    label="Average Fitness"
)

plt.xlabel("Generation")

plt.ylabel("Fitness")

plt.title("Final GA Convergence Graph")

plt.legend()

plt.grid()

plt.show()

plt.close()