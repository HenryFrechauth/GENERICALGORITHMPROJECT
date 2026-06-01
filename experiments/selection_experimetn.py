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

methods = [
    "tournament",
    "roulette"
]

plt.figure(figsize=(10,5))

for method in methods:

    ga.SELECTION_METHOD = method

    histories = []

    # run 30 experiments
    for _ in range(30):

        _, _, best_history, _ = ga.genetic_algorithm()

        histories.append(best_history)

    # average convergence curve
    average_history = np.mean(histories, axis=0)

    plt.plot(
        average_history,
        label=method
    )

plt.xlabel("Generation")
plt.ylabel("Best Fitness")

plt.title("Selection Method Convergence Comparison")

plt.legend()
plt.grid()

plt.show()
plt.close()