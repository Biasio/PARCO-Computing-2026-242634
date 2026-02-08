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
        # Formula: 1 Master + (Workers * Threads)
        df['Total_Workers'] = 1 + ((df['MPI_Ranks'] - 1) * df['OMP_Threads'])
        df = df.sort_values(by=['Total_Workers', 'MPI_Ranks'])

        # --- BASELINE SELECTION ---
        # Strictly look for MPI=2 (1 Master, 1 Worker) and OMP=1
        baseline_df = df[(df['MPI_Ranks'] == 2) & (df['OMP_Threads'] == 1)]
        
        if baseline_df.empty:
            print("Error: Could not find baseline entry (MPI_Ranks=2, OMP_Threads=1).")
            # Fallback
            baseline_idx = df['Total_Workers'].idxmin()
            baseline_row = df.loc[baseline_idx]
        else:
            baseline_row = baseline_df.iloc[0]

        base_time = baseline_row['Wtime_Avg'] 
        base_workers = baseline_row['Total_Workers'] # Should be 2
        
        print(f"Baseline: {int(base_workers)} Workers, Time: {base_time:.6f}s")

        # --- METRICS CALCULATIONS (PERCENTAGE) ---
        
        # 1. Simple Speedup % = (Base Time / Current Time) * 100
        # If time is constant (perfect weak scaling), this stays at 100%.
        df['Speedup_Percent'] = (base_time / df['Wtime_Avg']) * 100

        # 2. Efficiency = Speedup % / Total_Workers
        # As requested: Speedup divided by the worker count formula
        df['Efficiency'] = df['Speedup_Percent'] / df['Total_Workers']

        # --- HIGH QUALITY STYLE SETTINGS ---
        plt.rcParams.update({
            'figure.dpi': 600,
            'font.family': 'serif',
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
        
        plt.plot(mpi_only['MPI_Ranks'], mpi_only['Speedup_Percent'], marker='o', label='Measured Speedup %')
        
        # Reference line at 100% (Ideal for simple weak scaling)
        plt.axhline(100, linestyle='--', color='gray', label='Ideal (100%)')
        
        plt.title('Weak Scaling Speedup (%) - MPI Only')
        plt.xlabel('MPI Ranks')
        plt.ylabel('Speedup (%)')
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
            plt.plot(subset['Total_Workers'], subset['Speedup_Percent'], marker='o', label=f'{omp_threads} Threads per Worker')
        
        # Reference line at 100%
        plt.axhline(100, linestyle='--', color='gray', label='Ideal (100%)')
        
        plt.title('Weak Scaling Speedup (%) - MPI+OpenMP')
        plt.xlabel('Number of cpus = 1+((MPI_count-1) * OMP_count)')
        plt.ylabel('Speedup (%)')
        plt.grid(True, linestyle='--')
        plt.legend()
        plt.tight_layout()
        plt.savefig('2_speedup_mpi_omp.png', dpi=600)
        plt.close()
        print("Generated: 2_speedup_mpi_omp.png")

        # 3. MPI Only Efficiency
        plt.figure(figsize=(8, 6))
        plt.plot(mpi_only['MPI_Ranks'], mpi_only['Efficiency'], marker='s', color='#2ca02c', label='Efficiency')
        
        plt.title('Weak Scaling Efficiency - MPI Only')
        plt.xlabel('MPI Ranks')
        plt.ylabel('Efficiency (Speedup% / Workers)')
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

        plt.title('Weak Scaling Efficiency - MPI+OpenMP')
        plt.xlabel('Number of cpus = 1+((MPI_count-1) * OMP_count)')
        plt.ylabel('Efficiency (Speedup% / Workers)')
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
