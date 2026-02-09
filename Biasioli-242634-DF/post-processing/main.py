import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# ==========================================
# 1. EMBEDDED CONFIGURATION
# ==========================================

# --- ROOFLINE MODEL CONFIGURATION ---
ROOFLINE_CONFIG = {
    "L1_Bandwidth": 2000,     # GB/s
    "DRAM_Bandwidth": 200,    # GB/s
    "Peak_GFLOPS": 1000,      # GigaFLOPS
    "Title": "Roofline Model: Experimental Results"
}

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def get_worker_count(df):
    """
    Applies the Master-Worker formula: 
    Total Workers = 1 + ((MPI_Ranks - 1) * OMP_Threads)
    """
    # Handle cases where OMP_Threads might be 0 or NaN, default to 1
    threads = df['OMP_Threads'].replace(0, 1) 
    return 1 + ((df['MPI_Ranks'] - 1) * threads)

def setup_plot_style():
    """Applies crisp, high-quality styling."""
    plt.rcParams.update({
        'figure.dpi': 300,
        'font.family': 'serif',
        'font.size': 12,
        'axes.labelsize': 13,
        'axes.titlesize': 15,
        'legend.fontsize': 11,
        'lines.linewidth': 2,
        'lines.markersize': 8,
        'grid.alpha': 0.5,
        'savefig.bbox': 'tight'
    })

# ==========================================
# 3. PLOTTING LOGIC
# ==========================================

def plot_roofline(scaling_dfs):
    print("Generating: Roofline Model...")
    P_peak = ROOFLINE_CONFIG["Peak_GFLOPS"]
    BW_dram = ROOFLINE_CONFIG["DRAM_Bandwidth"]
    
    # Create x-axis (Operational Intensity)
    x = np.logspace(-2, 2, 100)
    
    # Calculate Roofline: min(Peak, BW * Intensity)
    y_dram = np.minimum(P_peak, BW_dram * x)
    
    plt.figure(figsize=(8, 6))
    
    # Plot Roofs
    plt.loglog(x, y_dram, 'k-', linewidth=2, label='DRAM Bandwidth')
    plt.axhline(P_peak, color='r', linestyle='--', label=f'Peak ({P_peak} GFLOPS)')
    
    # Annotate Bandwidth slant
    plt.text(0.015, BW_dram * 0.015 * 1.2, f'{BW_dram} GB/s', rotation=45, fontsize=10)
    
    # Plot Experimental Data from CSVs
    if scaling_dfs:
        all_data = pd.concat(scaling_dfs)
        # Filter valid positive data
        valid_data = all_data[(all_data['AI'] > 0) & (all_data['GFLOPS_Normalized'] > 0)]

        plt.scatter(valid_data['AI'], valid_data['GFLOPS_Normalized'], 
                    c='blue', marker='o', edgecolors='black', s=50, label='Measured Points')

    plt.title(ROOFLINE_CONFIG["Title"])
    plt.xlabel('Operational Intensity (FLOPs/Byte)')
    plt.ylabel('Performance (GFLOPS)')
    plt.grid(True, which="both", linestyle='--', alpha=0.4)
    plt.legend()
    plt.savefig('5_roofline_model.png')
    plt.close()

def plot_profiling_data(csv_file):
    print(f"Reading profiling data from: {csv_file}")
    df = pd.read_csv(csv_file)
    
    # Calculate workers and select the run with Maximum Workers
    df['Total_Workers'] = get_worker_count(df)
    max_workers = df['Total_Workers'].max()
    
    subset = df[df['Total_Workers'] == max_workers]
    
    # If multiple matrices, pick the largest
    if not subset.empty:
        max_rows = subset['Global_Rows'].max()
        subset = subset[subset['Global_Rows'] == max_rows]
        
        # Pick specific MPI/OMP config if duplicates exist (first one)
        mpi_ranks = subset['MPI_Ranks'].iloc[0]
        omp_threads = subset['OMP_Threads'].iloc[0]
        subset = subset[(subset['MPI_Ranks'] == mpi_ranks) & (subset['OMP_Threads'] == omp_threads)]
        
        print(f"Profiling Plot: Selected Run -> MPI: {mpi_ranks}, OMP: {omp_threads}, Rows: {max_rows}")

        ranks = subset['Rank_ID']
        comp_time = subset['T_Comp_Rank']
        master_comm_time = subset['T_Comm_Master'].iloc[0]
        mem_load = subset['Mem_Load_on_Total']

        # --- Graph 1: Load Balance ---
        plt.figure(figsize=(10, 6))
        plt.bar(ranks, comp_time, color='#1f77b4', edgecolor='black', label='Worker Compute Time')
        plt.axhline(master_comm_time, color='red', linestyle='--', linewidth=2, 
                    label=f'Master Comm Time ({master_comm_time:.4f}s)')
        
        plt.xlabel('Worker Rank ID')
        plt.ylabel('Time (s)')
        plt.title(f'Load Balance: Compute vs Master Comm\n(MPI={mpi_ranks}, OMP={omp_threads})')
        plt.legend()
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.savefig('6_profiling_load_balance.png')
        plt.close()

        # --- Graph 2: Memory Load ---
        plt.figure(figsize=(10, 6))
        plt.bar(ranks, mem_load, color='#2ca02c', edgecolor='black', alpha=0.8)
        plt.xlabel('Worker Rank ID')
        plt.ylabel('Memory Load (% of Rank 0)')
        plt.title(f'Memory Load Distribution per Worker\n(MPI={mpi_ranks}, OMP={omp_threads})')
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.savefig('7_profiling_memory_load.png')
        plt.close()

def plot_scaling_graphs(df, scaling_type="weak"):
    """
    Generates Speedup and Efficiency graphs on the SAME plot for all configurations.
    
    Formulas (Applied to BOTH Weak and Strong):
      - Speedup = Baseline_Time / Current_Time
      - Efficiency = Speedup / Total_Workers
      - Baseline = MPI 2, OMP 1
    """
    print(f"Processing {scaling_type.capitalize()} Scaling...")
    
    df['Total_Workers'] = get_worker_count(df)
    df = df.sort_values(by=['Total_Workers'])
    
    # --- BASELINE SELECTION (MPI=2, OMP=1) ---
    baseline_df = df[(df['MPI_Ranks'] == 2) & (df['OMP_Threads'] == 1)]
    
    if baseline_df.empty:
        print(f"Warning: No baseline (MPI=2, OMP=1) found for {scaling_type}. Using min workers.")
        baseline_row = df.loc[df['Total_Workers'].idxmin()]
    else:
        baseline_row = baseline_df.iloc[0]

    base_time = baseline_row['Wtime_Avg']
    
    # --- CALCULATIONS ---
    # Speedup (Time Ratio)
    df['Speedup_Calc'] = base_time / df['Wtime_Avg']
    
    # Efficiency (Speedup / Workers)
    df['Efficiency_Calc'] = df['Speedup_Calc'] / df['Total_Workers']

    # --- PLOT 1: SPEEDUP (Combined) ---
    plt.figure(figsize=(8, 6))
    
    threads_list = sorted(df['OMP_Threads'].unique())
    
    for omp_threads in threads_list:
        subset = df[df['OMP_Threads'] == omp_threads]
        label = f'MPI Only' if omp_threads <= 1 else f'MPI + {omp_threads} OMP'
        plt.plot(subset['Total_Workers'], subset['Speedup_Calc'], marker='o', label=label)
    
    # Ideal Line (Linear for Strong, Constant 1.0 for Weak usually, but plotting linear reference)
    if scaling_type == "strong":
        max_workers = df['Total_Workers'].max()
        plt.plot([1, max_workers], [1, max_workers], 'k--', alpha=0.5, label='Ideal Linear')
    
    plt.title(f'{scaling_type.capitalize()} Scaling: Speedup')
    plt.xlabel('Total Workers (1 + (MPI-1)*OMP)')
    plt.ylabel(f'Speedup (T_base / T_curr)')
    plt.grid(True, linestyle='--')
    plt.legend()
    plt.savefig(f'{scaling_type}_1_speedup.png')
    plt.close()

    # --- PLOT 2: EFFICIENCY (Combined) ---
    plt.figure(figsize=(8, 6))
    
    for omp_threads in threads_list:
        subset = df[df['OMP_Threads'] == omp_threads]
        label = f'MPI Only' if omp_threads <= 1 else f'MPI + {omp_threads} OMP'
        plt.plot(subset['Total_Workers'], subset['Efficiency_Calc'], marker='s', label=label)
        
    plt.axhline(1.0, color='gray', linestyle='--', label='Ideal (1.0)')

    plt.title(f'{scaling_type.capitalize()} Scaling: Efficiency')
    plt.xlabel('Total Workers (1 + (MPI-1)*OMP)')
    plt.ylabel('Efficiency (Speedup / Workers)')
    plt.grid(True, linestyle='--')
    plt.legend()
    plt.savefig(f'{scaling_type}_2_efficiency.png')
    plt.close()

# ==========================================
# 4. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    setup_plot_style()
    data_dir = '../Data'
    
    scaling_dfs = []
    
    # 1. Weak Scaling
    f_weak = os.path.join(data_dir, "weak_scaling.csv")
    if os.path.exists(f_weak):
        try:
            df_w = pd.read_csv(f_weak)
            plot_scaling_graphs(df_w, scaling_type="weak")
            scaling_dfs.append(df_w)
        except Exception as e:
            print(f"Error processing {f_weak}: {e}")

    # 2. Strong Scaling
    f_strong = os.path.join(data_dir, "strong_scaling.csv")
    if os.path.exists(f_strong):
        try:
            df_s = pd.read_csv(f_strong)
            plot_scaling_graphs(df_s, scaling_type="strong")
            scaling_dfs.append(df_s)
        except Exception as e:
            print(f"Error processing {f_strong}: {e}")

    # 3. Roofline
    if scaling_dfs:
        plot_roofline(scaling_dfs)
    
    # 4. Profiling
    f_prof = os.path.join(data_dir, "profiling.csv")
    if os.path.exists(f_prof):
        try:
            plot_profiling_data(f_prof)
        except Exception as e:
            print(f"Error processing {f_prof}: {e}")
