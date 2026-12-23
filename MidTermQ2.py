import numpy as np

# 1. Create an array containing the numbers: 10, 20, 30, 40, 50
arr = np.array([10, 20, 30, 40, 50])

# 2. Calculate the mean
mean_value = np.mean(arr)

# 3. Calculate the maximum and minimum values
max_value = np.max(arr)
min_value = np.min(arr)

# 4. Calculate the sum of all elements
sum_value = np.sum(arr)

# Print results
print("Array:", arr)
print("Mean:", mean_value)
print("Max:", max_value)
print("Min:", min_value)
print("Sum:", sum_value)