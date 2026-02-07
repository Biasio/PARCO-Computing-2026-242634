# main.py
import pandas as pd  # Like #include <pandas.h>

def calculate_gflops(ops, time):
    return ops / time / 1e9

# This if-statement checks if this file is the "main" entry point
if __name__ == "__main__":
    print("Starting Benchmark...")
    result = calculate_gflops(1000000, 0.5)
    print(f"Result: {result} GFLOPS")
