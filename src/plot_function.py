import numpy as np
import matplotlib.pyplot as plt

# our function

def f(x):
    return 1 + ((np.exp(x) * np.sin(np.pi * x)) - 1) / x

# create many x values
x = np.linspace(1.5, 3.5, 1000)

# compute y values
y = f(x)

# draw graph
plt.plot(x, y)
plt.title("Function Graph")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid()
plt.show()