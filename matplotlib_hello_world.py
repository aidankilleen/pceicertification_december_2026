# matplotlib_hello_world.py

import matplotlib.pyplot as plt

x = [1, 2, 3, 4, 5, 6, 7]
y = [2, 4, 6, 8, 10, 27, 4]

plt.plot(x, y)

plt.title("My Data")
plt.xlabel("X Axis")
plt.ylabel("Y Axis")

plt.show()