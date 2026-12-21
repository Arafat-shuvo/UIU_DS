"""NumPy arrays, vectorization, broadcasting, linear algebra, random numbers."""
import numpy as np
rng = np.random.default_rng(42)
X = rng.normal(10, 2, size=(100, 4))
print(X.shape, X.mean(0), X.std(0))
Z = (X - X.mean(0)) / X.std(0)
print("Standardized means:", Z.mean(0))
print("Broadcast shape:", (X - np.array([1., 2., 3., 4.])).shape)
print("Values above 12:", X[X > 12].size)
A = np.array([[3., 1.], [1., 2.]])
b = np.array([9., 8.])
solution = np.linalg.solve(A, b)
print("Solution:", solution, "check:", A @ solution)
print("Sample:", rng.choice(1000, size=10, replace=False))
