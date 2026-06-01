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

    
    for _ in range(30):

        
        best_x, best_fitness, best_history, average_history = ga.genetic_algorithm()

       
        histories.append(best_history)

    
    average_curve = np.mean(
        histories,
        axis=0
    )

   
    plt.plot(
        average_curve,
        label=method
    )


plt.xlabel("Generation")

plt.ylabel("Best Fitness")

plt.title("Selection Convergence Comparison")

plt.legend()

plt.grid()


plt.show()

plt.close()