import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

def generate_distinct_graphs(csv_file):
    try:
        print(f"Reading data from: {csv_file}")
        # Load Data
        df = pd.read_csv(csv_file)
        
        # --- PREPROCESSING ---
        # Calculate Total Workers (MPI * OMP)
        df['Total_Workers'] = df['MPI_Ranks'] * df['OMP_Threads']
        
        # Sort values to ensure lines connect correctly in plots
        df = df.sort_values(by=['Total_Workers', 'MPI_Ranks'])

        # --- BASELINE IDENTIFICATION ---
        # Find the configuration with the minimum number of total workers to act as baseline
        # usually 1 rank, but in your data it might start at 2.
        baseline_idx = df['Total_Workers'].idxmin()
        baseline_row = df.loc[baseline_idx]
        
        base_time = baseline_row['Wtime_Avg'] # <--- USING WALL TIME
        base_workers = baseline_row['Total_Workers']
        
        print(f"Baseline found: {int(base_workers)} Workers, Time: {base_time:.6f}s")

        # --- METRIC CALCULATIONS (Weak Scaling) ---
        # Scaling Factor: How many times bigger is the problem/resource count?
        df['Scaling_Factor'] = df['Total_Workers'] / base_workers

        # Scaled Speedup (Weak): N * (T_base / T_N)
        # If perfect scaling, T_base == T_N, so Speedup == N (Scaling Factor)
        df['Speedup_Weak'] = df['Scaling_Factor'] * (base_time / df['Wtime_Avg'])

        # Efficiency: Speedup / Scaling_Factor
        # Simplifies to T_base / T_N
        df['Efficiency'] = df['Speedup_Weak'] / df['Scaling_Factor']

        # --- GENERATING 4 DISTINCT GRAPHS ---

        # 1. MPI Only Speedup
        plt.figure(figsize=(10, 6))
        mpi_only = df[df['OMP_Threads'] == 1]
        plt.plot(mpi_only['MPI_Ranks'], mpi_only['Speedup_Weak'], marker='o', label='Measured (Wtime)')
        plt.plot(mpi_only['MPI_Ranks'], mpi_only['Scaling_Factor'], linestyle='--', color='gray', label='Ideal Linear')
        plt.title('1) Weak Scaling Speedup - MPI Only')
        plt.xlabel('MPI Ranks')
        plt.ylabel('Scaled Speedup')
        plt.grid(True)
        plt.legend()
        plt.savefig('1_speedup_mpi_only.png')
        plt.close()
        print("Generated: 1_speedup_mpi_only.png")

        # 2. MPI+X Speedup
        plt.figure(figsize=(10, 6))
        for omp_threads in sorted(df['OMP_Threads'].unique()):
            subset = df[df['OMP_Threads'] == omp_threads]
            plt.plot(subset['Total_Workers'], subset['Speedup_Weak'], marker='o', label=f'{omp_threads} Threads/Rank')
        
        plt.plot(df['Total_Workers'], df['Scaling_Factor'], linestyle='--', color='gray', label='Ideal Linear')
        plt.title('2) Weak Scaling Speedup - MPI+OpenMP')
        plt.xlabel('Total Workers (MPI * Threads)')
        plt.ylabel('Scaled Speedup')
        plt.grid(True)
        plt.legend()
        plt.savefig('2_speedup_mpi_omp.png')
        plt.close()
        print("Generated: 2_speedup_mpi_omp.png")

        # 3. MPI Only Efficiency
        plt.figure(figsize=(10, 6))
        plt.plot(mpi_only['MPI_Ranks'], mpi_only['Efficiency'], marker='o', color='green', label='Measured (Wtime)')
        plt.axhline(1.0, linestyle='--', color='gray', label='Ideal (1.0)')
        plt.title('3) Weak Scaling Efficiency - MPI Only')
        plt.xlabel('MPI Ranks')
        plt.ylabel('Efficiency')
        plt.ylim(0, 1.2)
        plt.grid(True)
        plt.legend()
        plt.savefig('3_efficiency_mpi_only.png')
        plt.close()
        print("Generated: 3_efficiency_mpi_only.png")

        # 4. MPI+X Efficiency
        plt.figure(figsize=(10, 6))
        for omp_threads in sorted(df['OMP_Threads'].unique()):
            subset = df[df['OMP_Threads'] == omp_threads]
            plt.plot(subset['Total_Workers'], subset['Efficiency'], marker='o', label=f'{omp_threads} Threads/Rank')

        plt.axhline(1.0, linestyle='--', color='gray', label='Ideal (1.0)')
        plt.title('4) Weak Scaling Efficiency - MPI+OpenMP')
        plt.xlabel('Total Workers (MPI * Threads)')
        plt.ylabel('Efficiency')
        plt.ylim(0, 1.2)
        plt.grid(True)
        plt.legend()
        plt.savefig('4_efficiency_mpi_omp.png')
        plt.close()
        print("Generated: 4_efficiency_mpi_omp.png")

    except Exception as e:
        print(f"Error processing CSV: {e}")

if __name__ == "__main__":
    # Use argument if provided, else default
    file_path = sys.argv[1] if len(sys.argv) > 1 else 'weak_scaling.csv'
    
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
    else:
        generate_distinct_graphs(file_path)
