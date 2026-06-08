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

best_x, best_fitness, best_history, average_history = ga.genetic_algorithm()

print("Best x:", best_x)
print("Best fitness:", best_fitness)

plt.figure(figsize=(10,5))

plt.plot(best_history, label="Best Fitness")
plt.plot(average_history, label="Average Fitness")

plt.xlabel("Generation")
plt.ylabel("Fitness Value")

plt.title("GA Convergence")

plt.legend()
plt.grid()

plt.ylim(5.0, 5.6)


plt.show()
plt.close()