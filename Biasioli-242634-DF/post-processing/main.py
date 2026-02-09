import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# ==========================================
# 1. EMBEDDED CONFIGURATION
# ==========================================

# --- ROOFLINE MODEL CONFIGURATION (Machine Specific) ---
# Update these values for the specific node/machine you are running on.
ROOFLINE_CONFIG = {
    "L1_Bandwidth": 2000,     # GB/s (Example)
    "DRAM_Bandwidth": 200,    # GB/s (Example)
    "Peak_GFLOPS": 1000,      # GigaFLOPS (Example)
    "Title": "Roofline Model: Experimental Results"
}

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def get_worker_count(df):
    """
    Applies the Master-Worker formula: 
    Total Workers (Computing Units) = 1 Master + (Workers * Threads)
    Since Rank 0 is Master (non-computing), actual parallelism = 1 + ((MPI_Ranks - 1) * OMP_Threads)
    """
    # Handle cases where OMP_Threads might be 0 (serial runs)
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
    # Combining data from all provided scaling DataFrames
    all_data = pd.concat(scaling_dfs)
    
    # Filter out invalid data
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
    
    # The profiling CSV contains ALL runs. We need to select ONE run to visualize.
    # Strategy: Select the run with the Maximum Total Workers to show the most complex load scenario.
    df['Total_Workers'] = get_worker_count(df)
    max_workers = df['Total_Workers'].max()
    
    # Select the specific run (taking the first one if duplicates exist)
    subset = df[df['Total_Workers'] == max_workers]
    
    # If there are multiple matrices, pick the one with the most rows
    max_rows = subset['Global_Rows'].max()
    subset = subset[subset['Global_Rows'] == max_rows]
    
    # If we still have multiple (e.g., repeated runs), just take the first set of Ranks
    # We expect rows for Rank 1 to N (Rank 0 is Master and usually not in this specific breakdown if filtered by loop in C)
    # However, your C code loop for fprintf starts at w=1, so Rank 0 is naturally excluded from the per-worker rows.
    
    # Extract unique run identifier (MPI+Threads) to ensure we don't mix different runs
    mpi_ranks = subset['MPI_Ranks'].iloc[0]
    omp_threads = subset['OMP_Threads'].iloc[0]
    subset = subset[(subset['MPI_Ranks'] == mpi_ranks) & (subset['OMP_Threads'] == omp_threads)]
    
    print(f"Profiling Plot: Selected Run -> MPI: {mpi_ranks}, OMP: {omp_threads}, Rows: {max_rows}")

    ranks = subset['Rank_ID']
    comp_time = subset['T_Comp_Rank']
    # Master communication time is repeated in every row for that run
    master_comm_time = subset['T_Comm_Master'].iloc[0]
    mem_load = subset['Mem_Load_on_Total'] # Percentage

    # --- Graph 1: Load Balance (Compute Time per Worker) ---
    plt.figure(figsize=(10, 6))
    
    plt.bar(ranks, comp_time, color='#1f77b4', edgecolor='black', label='Worker Compute Time')
    
    # Overlay Master's Communication Time as a reference line
    plt.axhline(master_comm_time, color='red', linestyle='--', linewidth=2, 
                label=f'Master Comm Time ({master_comm_time:.4f}s)')
    
    plt.xlabel('Worker Rank ID')
    plt.ylabel('Time (s)')
    plt.title(f'Load Balance: Compute vs Master Comm\n(MPI={mpi_ranks}, OMP={omp_threads})')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.savefig('6_profiling_load_balance.png')
    plt.close()

    # --- Graph 2: Memory Load Distribution ---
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
    Generates 2 graphs (Speedup, Efficiency) for either 'weak' or 'strong' scaling.
    """
    print(f"Processing {scaling_type.capitalize()} Scaling...")
    
    df['Total_Workers'] = get_worker_count(df)
    df = df.sort_values(by=['Total_Workers'])
    
    # Baseline Selection: MPI=2 (1 Master, 1 Worker), OMP=1 (or 0)
    # This is the smallest possible parallel run in your setup.
    baseline_df = df[(df['MPI_Ranks'] == 2) & (df['OMP_Threads'].isin([0, 1]))]
    
    if baseline_df.empty:
        print(f"Warning: No baseline (MPI=2, OMP=1) found for {scaling_type} scaling. Using min workers.")
        baseline_row = df.loc[df['Total_Workers'].idxmin()]
    else:
        baseline_row = baseline_df.iloc[0] # Take the first match

    base_time = baseline_row['T_Comp_Avg'] # Using Compute Time for Speedup calculations
    base_workers = baseline_row['Total_Workers'] # Should be 2 (1 worker + 1 master) -> effective 1 worker? 
    # Actually, your formula is 1 + (MPI-1)*OMP. If MPI=2, OMP=1 -> Workers=2.
    # Note: If Rank 0 doesn't compute, the "effective" workers is Workers - 1?
    # Your formula includes the Master in the count. We will stick to your requested formula.

    # --- METRIC CALCULATIONS ---
    if scaling_type == "strong":
        # Strong Scaling: Fixed Problem Size.
        # Speedup = T_base / T_current
        df['Speedup_Calc'] = base_time / df['T_Comp_Avg']
        
        # Efficiency = Speedup / (Current_Workers / Base_Workers)
        # We normalize by the increase in resources relative to baseline
        worker_ratio = df['Total_Workers'] / base_workers
        df['Efficiency_Calc'] = df['Speedup_Calc'] / worker_ratio
        
        ideal_label = 'Ideal (Linear)'
        
    else: # Weak Scaling
        # Weak Scaling: Problem size grows with workers.
        # Ideally Time stays constant.
        # Efficiency = T_base / T_current (Should be 1.0)
        df['Efficiency_Calc'] = base_time / df['T_Comp_Avg']
        
        # Scaled Speedup = Efficiency * (Current_Workers / Base_Workers)
        worker_ratio = df['Total_Workers'] / base_workers
        df['Speedup_Calc'] = df['Efficiency_Calc'] * worker_ratio
        
        ideal_label = 'Ideal (Linear Throughput)'

    # --- PLOT 1: SPEEDUP ---
    plt.figure(figsize=(8, 6))
    
    # Group by OMP threads to show different lines for MPI-only vs MPI+OMP
    threads_list = sorted(df['OMP_Threads'].unique())
    for omp_threads in threads_list:
        subset = df[df['OMP_Threads'] == omp_threads]
        label = f'MPI Only' if omp_threads <= 1 else f'MPI + {omp_threads} OMP'
        plt.plot(subset['Total_Workers'], subset['Speedup_Calc'], marker='o', label=label)
    
    # Ideal Line
    # Ideal starts at 1.0 (relative to baseline)
    max_workers = df['Total_Workers'].max()
    # Normalize x-axis for ideal line to match the relative growth
    x_vals = np.linspace(base_workers, max_workers, 10)
    y_vals = x_vals / base_workers # Linear growth relative to baseline size
    
    plt.plot(x_vals, y_vals, 'k--', alpha=0.5, label=ideal_label)

    plt.title(f'{scaling_type.capitalize()} Scaling: Speedup')
    plt.xlabel('Total Process Units (1 Master + Workers)')
    plt.ylabel('Speedup Factor (Relative to Baseline)')
    plt.grid(True, linestyle='--')
    plt.legend()
    plt.savefig(f'{scaling_type}_1_speedup.png')
    plt.close()

    # --- PLOT 2: EFFICIENCY ---
    plt.figure(figsize=(8, 6))
    
    for omp_threads in threads_list:
        subset = df[df['OMP_Threads'] == omp_threads]
        label = f'MPI Only' if omp_threads <= 1 else f'MPI + {omp_threads} OMP'
        plt.plot(subset['Total_Workers'], subset['Efficiency_Calc'], marker='s', label=label)
        
    plt.axhline(1.0, color='gray', linestyle='--', label='Ideal (1.0)')
    
    plt.title(f'{scaling_type.capitalize()} Scaling: Efficiency')
    plt.xlabel('Total Process Units (1 Master + Workers)')
    plt.ylabel('Efficiency')
    plt.ylim(0, 1.2)
    plt.grid(True, linestyle='--')
    plt.legend()
    plt.savefig(f'{scaling_type}_2_efficiency.png')
    plt.close()

# ==========================================
# 4. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    setup_plot_style()
    
    data_dir = '../Data' # Pointing to the dir defined in your PBS script
    
    scaling_dfs = []
    
    # 1. PROCESS WEAK SCALING
    f_weak = os.path.join(data_dir, "weak_scaling.csv")
    if os.path.exists(f_weak):
        try:
            df_w = pd.read_csv(f_weak)
            plot_scaling_graphs(df_w, scaling_type="weak")
            scaling_dfs.append(df_w)
        except Exception as e:
            print(f"Error processing {f_weak}: {e}")
    
    # 2. PROCESS STRONG SCALING
    f_strong = os.path.join(data_dir, "strong_scaling.csv")
    if os.path.exists(f_strong):
        try:
            df_s = pd.read_csv(f_strong)
            plot_scaling_graphs(df_s, scaling_type="strong")
            scaling_dfs.append(df_s)
        except Exception as e:
            print(f"Error processing {f_strong}: {e}")

    # 3. GENERATE ROOFLINE (Uses data from scaling CSVs)
    if scaling_dfs:
        plot_roofline(scaling_dfs)
    else:
        print("Skipping Roofline: No scaling data found.")

    # 4. PROCESS PROFILING
    f_prof = os.path.join(data_dir, "profiling.csv")
    if os.path.exists(f_prof):
        try:
            plot_profiling_data(f_prof)
        except Exception as e:
            print(f"Error processing {f_prof}: {e}")
    else:
        print(f"Skipping Profiling: '{f_prof}' not found.")
