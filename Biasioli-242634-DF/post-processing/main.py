import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

def generate_crisp_pngs(csv_file):
    try:
        print(f"Reading data from: {csv_file}")
        # Load Data
        df = pd.read_csv(csv_file)
        
        # --- PREPROCESSING ---
        # Master (1) + Workers * Threads
        df['Total_Workers'] = 1 + ((df['MPI_Ranks'] - 1) * df['OMP_Threads'])
        df = df.sort_values(by=['Total_Workers', 'MPI_Ranks'])

        # --- BASELINE ---
        baseline_idx = df['Total_Workers'].idxmin()
        baseline_row = df.loc[baseline_idx]
        base_time = baseline_row['Wtime_Avg'] 
        base_workers = baseline_row['Total_Workers']
        
        print(f"Baseline: {int(base_workers)} Workers, Time: {base_time:.6f}s")

        # --- METRICS ---
        df['Scaling_Factor'] = df['Total_Workers'] / base_workers
        df['Speedup_Weak'] = df['Scaling_Factor'] * (base_time / df['Wtime_Avg'])
        df['Efficiency'] = df['Speedup_Weak'] / df['Scaling_Factor']

        # --- HIGH QUALITY STYLE SETTINGS ---
        # 600 DPI is "Print Quality" (Crisp)
        plt.rcParams.update({
            'figure.dpi': 600,           # High resolution
            'font.family': 'serif',      # Serif looks better in LaTeX papers
            'font.size': 12,
            'axes.labelsize': 13,
            'axes.titlesize': 15,
            'legend.fontsize': 11,
            'lines.linewidth': 2,
            'lines.markersize': 8,
            'grid.alpha': 0.5
        })

        # --- GENERATE 4 GRAPHS ---

        # 1. MPI Only Speedup
        plt.figure(figsize=(8, 6))
        mpi_only = df[df['OMP_Threads'] == 1]
        plt.plot(mpi_only['MPI_Ranks'], mpi_only['Speedup_Weak'], marker='o', label='Measured (Wtime)')
        plt.plot(mpi_only['MPI_Ranks'], mpi_only['Scaling_Factor'], linestyle='--', color='gray', label='Ideal Linear (NOTE: baseline 2 processes, so slope is 0.5)')
        plt.title('Weak Scaling Speedup - MPI Only')
        plt.xlabel('MPI Ranks')
        plt.ylabel('Scaled Speedup')
        plt.grid(True, linestyle='--')
        plt.legend()
        plt.tight_layout()
        plt.savefig('1_speedup_mpi_only.png', dpi=600)
        plt.close()
        print("Generated: 1_speedup_mpi_only.png")

        # 2. MPI+X Speedup
        plt.figure(figsize=(8, 6))
        for omp_threads in sorted(df['OMP_Threads'].unique()):
            subset = df[df['OMP_Threads'] == omp_threads]
            plt.plot(subset['Total_Workers'], subset['Speedup_Weak'], marker='o', label=f'{omp_threads} Threads per Worker')
        
        plt.plot(df['Total_Workers'], df['Scaling_Factor'], linestyle='--', color='gray', label='Ideal Linear (NOTE: baseline 2 processes, so slope is 0.5)')
        plt.title('Weak Scaling Speedup - MPI+OpenMP')
        plt.xlabel('Number of cpus = 1+((MPI_count-1) * OMP_count)')
        plt.ylabel('Scaled Speedup')
        plt.grid(True, linestyle='--')
        plt.legend()
        plt.tight_layout()
        plt.savefig('2_speedup_mpi_omp.png', dpi=600)
        plt.close()
        print("Generated: 2_speedup_mpi_omp.png")

        # 3. MPI Only Efficiency
        plt.figure(figsize=(8, 6))
        plt.plot(mpi_only['MPI_Ranks'], mpi_only['Efficiency'], marker='s', color='#2ca02c', label='Measured (Wtime)')
        plt.axhline(1.0, linestyle='--', color='gray')
        plt.title('Weak Scaling Efficiency - MPI Only')
        plt.xlabel('MPI Ranks')
        plt.ylabel('Efficiency')
        plt.ylim(0, 1.2)
        plt.grid(True, linestyle='--')
        plt.legend()
        plt.tight_layout()
        plt.savefig('3_efficiency_mpi_only.png', dpi=600)
        plt.close()
        print("Generated: 3_efficiency_mpi_only.png")

        # 4. MPI+X Efficiency
        plt.figure(figsize=(8, 6))
        for omp_threads in sorted(df['OMP_Threads'].unique()):
            subset = df[df['OMP_Threads'] == omp_threads]
            plt.plot(subset['Total_Workers'], subset['Efficiency'], marker='o', label=f'{omp_threads} Threads per Worker')

        plt.axhline(1.0, linestyle='--', color='gray')
        plt.title('Weak Scaling Efficiency - MPI+OpenMP')
        plt.xlabel('Number of cpus = 1+((MPI_count-1) * OMP_count)')
        plt.ylabel('Efficiency')
        plt.ylim(0, 1.2)
        plt.grid(True, linestyle='--')
        plt.legend()
        plt.tight_layout()
        plt.savefig('4_efficiency_mpi_omp.png', dpi=600)
        plt.close()
        print("Generated: 4_efficiency_mpi_omp.png")

    except Exception as e:
        print(f"Error processing CSV: {e}")

if __name__ == "__main__":
    file_path = sys.argv[1] if len(sys.argv) > 1 else '../Data/weak_scaling.csv'
    
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
    else:
        generate_crisp_pngs(file_path)
