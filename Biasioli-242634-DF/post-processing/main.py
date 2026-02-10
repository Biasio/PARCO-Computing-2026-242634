import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import itertools

# ==========================================
# 1. EMBEDDED CONFIGURATION
# ==========================================

ROOFLINE_CONFIG = {
    "L1_Bandwidth": 2000,     # GB/s
    "DRAM_Bandwidth": 200,    # GB/s
    "Peak_GFLOPS": 1000,      # GigaFLOPS
    "Title": "Roofline Model: Strong Scaling Results"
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

def clean_matrix_name(path):
    """
    Strips the directory path and .mtx extension from the matrix filename.
    Example: '../MATRICES/strong_scaling/Baumann.mtx' -> 'Baumann'
    """
    if not isinstance(path, str):
        return str(path)
    base = os.path.basename(path)
    name, ext = os.path.splitext(base)
    return name

def setup_plot_style():
    """Applies crisp, high-quality styling."""
    plt.rcParams.update({
        'figure.dpi': 300,
        'font.family': 'serif',
        'font.size': 12,
        'axes.labelsize': 13,
        'axes.titlesize': 15,
        'legend.fontsize': 10,
        'lines.linewidth': 2,
        'lines.markersize': 8,
        'grid.alpha': 0.5,
        'savefig.bbox': 'tight'
    })

# ==========================================
# 3. PLOTTING LOGIC
# ==========================================

def plot_roofline(df):
    """
    Plots the Roofline model using Strong Scaling data.
    """
    print("Generating: Roofline Model...")
    P_peak = ROOFLINE_CONFIG["Peak_GFLOPS"]
    BW_dram = ROOFLINE_CONFIG["DRAM_Bandwidth"]
    
    # Roofline boundaries
    x = np.logspace(-2, 2, 100)
    y_dram = np.minimum(P_peak, BW_dram * x)
    
    plt.figure(figsize=(8, 6))
    
    # Plot Roofs
    plt.loglog(x, y_dram, 'k-', linewidth=2, label='DRAM Bandwidth')
    plt.axhline(P_peak, color='r', linestyle='--', label=f'Peak ({P_peak} GFLOPS)')
    
    # Annotate Bandwidth
    plt.text(0.015, BW_dram * 0.015 * 1.2, f'{BW_dram} GB/s', rotation=45, fontsize=10)
    
    # Plot Data
    if 'GFLOPS_Normalized' in df.columns and 'AI' in df.columns:
        valid_data = df[(df['AI'] > 0) & (df['GFLOPS_Normalized'] > 0)]
        
        if 'Matrix_Name' in valid_data.columns:
            groups = valid_data.groupby('Matrix_Name')
            for name, group in groups:
                clean_name = clean_matrix_name(name)
                plt.scatter(group['AI'], group['GFLOPS_Normalized'], 
                            marker='o', edgecolors='black', s=50, label=clean_name)
        else:
            plt.scatter(valid_data['AI'], valid_data['GFLOPS_Normalized'], 
                        c='blue', marker='o', edgecolors='black', s=50, label='Measured Points')
    else:
        print("Warning: Missing columns for Roofline plot.")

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
    
    df['Total_Workers'] = get_worker_count(df)
    max_workers = df['Total_Workers'].max()
    
    subset = df[df['Total_Workers'] == max_workers]
    
    if not subset.empty:
        max_rows = subset['Global_Rows'].max()
        subset = subset[subset['Global_Rows'] == max_rows]
        
        mpi_ranks = subset['MPI_Ranks'].iloc[0]
        omp_threads = subset['OMP_Threads'].iloc[0]
        subset = subset[(subset['MPI_Ranks'] == mpi_ranks) & (subset['OMP_Threads'] == omp_threads)]
        
        print(f"Profiling Plot: Selected Run -> MPI: {mpi_ranks}, OMP: {omp_threads}, Rows: {max_rows}")

        ranks = subset['Rank_ID']
        comp_time = subset['T_Comp_Rank']
        master_comm_time = subset['T_Comm_Master'].iloc[0]
        mem_load = subset['Mem_Load_on_Total']

        # Graph 1: Load Balance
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

        # Graph 2: Memory Load
        plt.figure(figsize=(10, 6))
        plt.bar(ranks, mem_load, color='#2ca02c', edgecolor='black', alpha=0.8)
        plt.xlabel('Worker Rank ID')
        plt.ylabel('Memory Load (% of Rank 0)')
        plt.title(f'Memory Load Distribution per Worker\n(MPI={mpi_ranks}, OMP={omp_threads})')
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.savefig('7_profiling_memory_load.png')
        plt.close()

# --- SCALING FUNCTIONS ---

def plot_weak_scaling(df):
    """
    Standard Weak Scaling: 
    - Separate lines for different OMP thread counts.
    - One file for Speedup, one for Efficiency.
    """
    print("Processing Weak Scaling...")
    
    df['Total_Workers'] = get_worker_count(df)
    df = df.sort_values(by=['Total_Workers'])
    
    # Baseline: MPI=2, OMP=1
    baseline_df = df[(df['MPI_Ranks'] == 2) & (df['OMP_Threads'] == 1)]
    if baseline_df.empty:
        baseline_row = df.loc[df['Total_Workers'].idxmin()]
    else:
        baseline_row = baseline_df.iloc[0]

    base_time = baseline_row['Wtime_Avg']
    
    # Metrics
    df['Speedup_Calc'] = base_time / df['Wtime_Avg']
    df['Efficiency_Calc'] = df['Speedup_Calc'] / df['Total_Workers']

    threads_list = sorted(df['OMP_Threads'].unique())

    # Plot 1: Speedup
    plt.figure(figsize=(8, 6))
    for omp_threads in threads_list:
        subset = df[df['OMP_Threads'] == omp_threads]
        label = f'MPI Only' if omp_threads <= 1 else f'MPI + {omp_threads} OMP'
        plt.plot(subset['Total_Workers'], subset['Speedup_Calc'], marker='o', label=label)
    
    plt.title('Weak Scaling: Speedup')
    plt.xlabel('Total Workers (1 + (MPI-1)*OMP)')
    plt.ylabel('Speedup (T_base / T_curr)')
    plt.grid(True, linestyle='--')
    plt.legend()
    plt.savefig('weak_1_speedup.png')
    plt.close()

    # Plot 2: Efficiency
    plt.figure(figsize=(8, 6))
    for omp_threads in threads_list:
        subset = df[df['OMP_Threads'] == omp_threads]
        label = f'MPI Only' if omp_threads <= 1 else f'MPI + {omp_threads} OMP'
        plt.plot(subset['Total_Workers'], subset['Efficiency_Calc'], marker='s', label=label)
    
    plt.title('Weak Scaling: Efficiency')
    plt.xlabel('Total Workers (1 + (MPI-1)*OMP)')
    plt.ylabel('Efficiency (Speedup / Workers)')
    plt.grid(True, linestyle='--')
    plt.legend()
    plt.savefig('weak_2_efficiency.png')
    plt.close()

def plot_strong_scaling_combined(df):
    """
    Combined Strong Scaling:
    - One plot for Speedup, one for Efficiency, one for GFLOPS.
    - Contains separate curves for MPI and MPI+OMP sharing the same color per matrix.
    - MPI: Solid line (-), Circle marker (o)
    - MPI+OMP: Dashed line (--), Square marker (s)
    """
    print("Processing Strong Scaling (Combined)...")
    
    df['Total_Workers'] = get_worker_count(df)
    
    if 'Matrix_Name' not in df.columns:
        print("Error: 'Matrix_Name' column missing for Strong Scaling.")
        return

    matrices = df['Matrix_Name'].unique()
    
    # Get a distinct color cycle
    colors = plt.cm.tab10(np.linspace(0, 1, len(matrices)))
    
    # Prepare Plot Objects
    fig_speed, ax_speed = plt.subplots(figsize=(8, 6))
    fig_eff, ax_eff = plt.subplots(figsize=(8, 6))
    fig_gflops, ax_gflops = plt.subplots(figsize=(8, 6))

    for i, matrix in enumerate(matrices):
        clean_name = clean_matrix_name(matrix)
        color = colors[i]
        
        # Get subset for this matrix
        subset = df[df['Matrix_Name'] == matrix].copy()
        
        # Find Baseline specifically for THIS matrix (MPI=2, OMP=1)
        baseline_df = subset[(subset['MPI_Ranks'] == 2) & (subset['OMP_Threads'] == 1)]
        
        if baseline_df.empty:
            print(f"Warning: No baseline (MPI=2, OMP=1) for {clean_name}. Using min workers.")
            baseline_row = subset.loc[subset['Total_Workers'].idxmin()]
        else:
            baseline_row = baseline_df.iloc[0]

        base_time = baseline_row['Wtime_Avg']
        
        # Calculate Metrics
        subset['Speedup_Calc'] = base_time / subset['Wtime_Avg']
        subset['Efficiency_Calc'] = subset['Speedup_Calc'] / subset['Total_Workers']
        
        # --- SPLIT DATA: MPI ONLY vs MPI+OMP ---
        # MPI Only: OMP_Threads <= 1
        df_mpi = subset[subset['OMP_Threads'] <= 1].sort_values(by='Total_Workers')
        
        # MPI+OMP: OMP_Threads > 1
        df_omp = subset[subset['OMP_Threads'] > 1].sort_values(by='Total_Workers')
        
        # --- PLOT MPI ONLY (Solid Line) ---
        if not df_mpi.empty:
            label_mpi = f"{clean_name} (MPI)"
            ax_speed.plot(df_mpi['Total_Workers'], df_mpi['Speedup_Calc'], 
                          color=color, linestyle='-', marker='o', label=label_mpi)
            ax_eff.plot(df_mpi['Total_Workers'], df_mpi['Efficiency_Calc'], 
                        color=color, linestyle='-', marker='o', label=label_mpi)
            if 'GFLOPS_Normalized' in df_mpi.columns:
                ax_gflops.plot(df_mpi['Total_Workers'], df_mpi['GFLOPS_Normalized'], 
                               color=color, linestyle='-', marker='o', label=label_mpi)

        # --- PLOT MPI+OMP (Dashed Line) ---
        if not df_omp.empty:
            label_omp = f"{clean_name} (MPI+OMP)"
            # Use 'dashed' line style
            ax_speed.plot(df_omp['Total_Workers'], df_omp['Speedup_Calc'], 
                          color=color, linestyle='--', marker='s', label=label_omp)
            ax_eff.plot(df_omp['Total_Workers'], df_omp['Efficiency_Calc'], 
                        color=color, linestyle='--', marker='s', label=label_omp)
            if 'GFLOPS_Normalized' in df_omp.columns:
                ax_gflops.plot(df_omp['Total_Workers'], df_omp['GFLOPS_Normalized'], 
                               color=color, linestyle='--', marker='s', label=label_omp)

    # Finalize Speedup Plot
    ax_speed.set_title('Strong Scaling: Speedup')
    ax_speed.set_xlabel('Total Workers (1 + (MPI-1)*OMP)')
    ax_speed.set_ylabel('Speedup (Relative to MPI=2/OMP=1)')
    ax_speed.grid(True, linestyle='--')
    ax_speed.legend(fontsize=9, ncol=2) # Two columns if legend is large
    fig_speed.savefig('strong_1_speedup.png')
    plt.close(fig_speed)

    # Finalize Efficiency Plot
    ax_eff.set_title('Strong Scaling: Efficiency')
    ax_eff.set_xlabel('Total Workers (1 + (MPI-1)*OMP)')
    ax_eff.set_ylabel('Efficiency (Speedup / Workers)')
    ax_eff.grid(True, linestyle='--')
    ax_eff.legend(fontsize=9, ncol=2)
    fig_eff.savefig('strong_2_efficiency.png')
    plt.close(fig_eff)

    # Finalize GFLOPS Plot
    ax_gflops.set_title('Strong Scaling: Performance')
    ax_gflops.set_xlabel('Total Workers (1 + (MPI-1)*OMP)')
    ax_gflops.set_ylabel('Performance (GFLOPS)')
    ax_gflops.grid(True, linestyle='--')
    ax_gflops.legend(fontsize=9, ncol=2)
    fig_gflops.savefig('strong_3_gflops.png')
    plt.close(fig_gflops)
    
    return df

# ==========================================
# 4. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    setup_plot_style()
    data_dir = '../Data'
    
    # 1. Weak Scaling
    f_weak = os.path.join(data_dir, "weak_scaling.csv")
    if os.path.exists(f_weak):
        try:
            df_w = pd.read_csv(f_weak)
            plot_weak_scaling(df_w)
        except Exception as e:
            print(f"Error processing {f_weak}: {e}")

    # 2. Strong Scaling (Combined per Matrix)
    f_strong = os.path.join(data_dir, "strong_scaling.csv")
    df_s_all = None
    if os.path.exists(f_strong):
        try:
            df_s = pd.read_csv(f_strong)
            df_s_all = df_s.copy()
            plot_strong_scaling_combined(df_s)
        except Exception as e:
            print(f"Error processing {f_strong}: {e}")

    # 3. Roofline (Uses All Strong Scaling Data)
    if df_s_all is not None:
        plot_roofline(df_s_all)
    else:
        print("Skipping Roofline: No Strong Scaling data available.")
    
    # 4. Profiling
    f_prof = os.path.join(data_dir, "profiling.csv")
    if os.path.exists(f_prof):
        try:
            plot_profiling_data(f_prof)
        except Exception as e:
            print(f"Error processing {f_prof}: {e}")