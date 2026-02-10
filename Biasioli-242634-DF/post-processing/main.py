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
    "DRAM_Bandwidth": 85.6,    # GB/s
    "Peak_GFLOPS": 715.2,      # GigaFLOPS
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
    Includes additional network bandwidth reference lines.
    """
    print("Generating: Roofline Model...")
    P_peak = ROOFLINE_CONFIG["Peak_GFLOPS"]
    BW_dram = ROOFLINE_CONFIG["DRAM_Bandwidth"]
    
    # Network Bandwidths in GB/s (Gbps / 8)
    BW_Eth = 10.0 / 8.0   # 1.25 GB/s
    BW_IB = 40.0 / 8.0    # 5.0 GB/s
    BW_OPA = 56.0 / 8.0   # 7.0 GB/s
    
    # Roofline boundaries
    x = np.logspace(-2, 2, 100)
    
    # Calculate Y for each bandwidth (clamped by Peak GFLOPS)
    y_dram = np.minimum(P_peak, BW_dram * x)
    y_eth  = np.minimum(P_peak, BW_Eth * x)
    y_ib   = np.minimum(P_peak, BW_IB * x)
    y_opa  = np.minimum(P_peak, BW_OPA * x)
    
    plt.figure(figsize=(9, 7))
    
    # 1. Main DRAM Line (Solid)
    plt.loglog(x, y_dram, 'k-', linewidth=2, label=f'DRAM ({BW_dram} GB/s)')
    
    # 2. Network Lines (Dotted)
    plt.loglog(x, y_eth, color='gray', linestyle=':', linewidth=2, label=f'Ethernet 10Gb ({BW_Eth:.2f} GB/s)')
    plt.loglog(x, y_ib, color='purple', linestyle=':', linewidth=2, label=f'Infiniband 40Gb ({BW_IB:.1f} GB/s)')
    plt.loglog(x, y_opa, color='orange', linestyle=':', linewidth=2, label=f'Omnipath 56Gb ({BW_OPA:.1f} GB/s)')
    
    # 3. Peak Performance Ceiling
    plt.axhline(P_peak, color='r', linestyle='--', label=f'Peak ({P_peak} GFLOPS)')
    
    # Annotate Main Bandwidth
    plt.text(0.015, BW_dram * 0.015 * 1.2, f'{BW_dram} GB/s', rotation=45, fontsize=10)
    
    # Plot Data
    if 'GFLOPS_Normalized' in df.columns and 'AI' in df.columns:
        valid_data = df[(df['AI'] > 0) & (df['GFLOPS_Normalized'] > 0)]
        
        if 'Matrix_Name' in valid_data.columns:
            groups = valid_data.groupby('Matrix_Name')
            for name, group in groups:
                clean_name = clean_matrix_name(name)
                plt.scatter(group['AI'], group['GFLOPS_Normalized'], 
                            marker='o', edgecolors='black', s=60, label=clean_name)
        else:
            plt.scatter(valid_data['AI'], valid_data['GFLOPS_Normalized'], 
                        c='blue', marker='o', edgecolors='black', s=60, label='Measured Points')
    else:
        print("Warning: Missing columns for Roofline plot.")

    plt.title(ROOFLINE_CONFIG["Title"])
    plt.xlabel('Operational Intensity (FLOPs/Byte)')
    plt.ylabel('Performance (GFLOPS)')
    plt.grid(True, which="both", linestyle='--', alpha=0.4)
    plt.legend(loc='lower right', framealpha=0.9)
    plt.savefig('5_roofline_model.png')
    plt.close()

def plot_profiling_data(csv_file):
    print(f"Reading profiling data from: {csv_file}")
    df = pd.read_csv(csv_file)
    
    # Group by Matrix Name, MPI Ranks, and OMP Threads to generate plots for every run
    groups = df.groupby(['Matrix_Name', 'MPI_Ranks', 'OMP_Threads'])
    
    for (matrix_path, mpi, omp), group in groups:
        matrix_name = clean_matrix_name(matrix_path)
        print(f"Profiling Plot: {matrix_name} -> MPI: {mpi}, OMP: {omp}")
        
        # --- DATA PREPARATION ---
        # Sort by Rank_ID to ensure logical order
        group = group.sort_values(by='Rank_ID')
        
        rank_ids = group['Rank_ID'].astype(str).tolist()
        t_comp_values = group['T_Comp_Rank'].tolist()
        mem_values = group['Mem_Load'].tolist()
        
        # Master Comm Time is typically global per run, take the first one
        t_comm_master = group['T_Comm_Master'].iloc[0]
        
        # Total Memory Sum
        total_mem = sum(mem_values)

        # --- Graph 1: Time Distribution (Master Comm + Workers Comp) ---
        plt.figure(figsize=(12, 6))
        
        # Prepare Data for plotting: [Master Comm, Rank X Comp, Rank Y Comp, ...]
        labels_time = ['Master\nComm'] + [f'Rank {r}' for r in rank_ids]
        values_time = [t_comm_master] + t_comp_values
        colors_time = ['#d62728'] + ['#1f77b4'] * len(t_comp_values) # Red for Master, Blue for Workers
        
        bars = plt.bar(labels_time, values_time, color=colors_time, edgecolor='black', alpha=0.9)
        
        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., 1.01*height,
                     f'{height:.4f}', ha='center', va='bottom', fontsize=9, rotation=0)

        plt.xlabel('Process/Rank')
        plt.ylabel('Time (s)')
        plt.title(f'Time Breakdown: Master Comm vs Worker Compute\n{matrix_name} (MPI={mpi}, OMP={omp})')
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Save with unique filename
        plt.savefig(f'6_prof_time_{matrix_name}_M{mpi}_O{omp}.png')
        plt.close()

        # --- Graph 2: Memory Distribution (Total + Per Rank) ---
        plt.figure(figsize=(12, 6))
        
        # Prepare Data for plotting: [Total, Rank X, Rank Y, ...]
        labels_mem = ['Total\nMemory'] + [f'Rank {r}' for r in rank_ids]
        values_mem = [total_mem] + mem_values
        colors_mem = ['#ff7f0e'] + ['#2ca02c'] * len(mem_values) # Orange for Total, Green for Workers
        
        bars = plt.bar(labels_mem, values_mem, color=colors_mem, edgecolor='black', alpha=0.9)
        
        # Add value labels (formatted for readability)
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., 1.01*height,
                     f'{height:.2e}', ha='center', va='bottom', fontsize=9)
        
        plt.xlabel('Rank')
        plt.ylabel('Memory Load (Bytes)')
        plt.title(f'Memory Load: Total vs Per Rank\n{matrix_name} (MPI={mpi}, OMP={omp})')
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Save with unique filename
        plt.savefig(f'7_prof_mem_{matrix_name}_M{mpi}_O{omp}.png')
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

def plot_strong_scaling_separated(df):
    """
    Separated Strong Scaling:
    - 6 Plots Total:
      - Speedup (MPI Only)
      - Speedup (MPI + OMP)
      - Efficiency (MPI Only)
      - Efficiency (MPI + OMP)
      - GFLOPS (MPI Only)
      - GFLOPS (MPI + OMP)
    - Each plot contains curves for ALL matrices, distinguished by color.
    """
    print("Processing Strong Scaling (Separated)...")
    
    df['Total_Workers'] = get_worker_count(df)
    
    if 'Matrix_Name' not in df.columns:
        print("Error: 'Matrix_Name' column missing for Strong Scaling.")
        return

    matrices = df['Matrix_Name'].unique()
    
    # Distinct color cycle
    colors = plt.cm.tab10(np.linspace(0, 1, len(matrices)))
    
    # Prepare 6 Plot Objects
    fig_speed_mpi, ax_speed_mpi = plt.subplots(figsize=(8, 6))
    fig_speed_omp, ax_speed_omp = plt.subplots(figsize=(8, 6))
    
    fig_eff_mpi, ax_eff_mpi = plt.subplots(figsize=(8, 6))
    fig_eff_omp, ax_eff_omp = plt.subplots(figsize=(8, 6))
    
    fig_gflops_mpi, ax_gflops_mpi = plt.subplots(figsize=(8, 6))
    fig_gflops_omp, ax_gflops_omp = plt.subplots(figsize=(8, 6))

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
        
        # --- PLOT MPI ONLY ---
        if not df_mpi.empty:
            ax_speed_mpi.plot(df_mpi['Total_Workers'], df_mpi['Speedup_Calc'], 
                              color=color, marker='o', label=clean_name)
            ax_eff_mpi.plot(df_mpi['Total_Workers'], df_mpi['Efficiency_Calc'], 
                            color=color, marker='o', label=clean_name)
            if 'GFLOPS_Normalized' in df_mpi.columns:
                ax_gflops_mpi.plot(df_mpi['Total_Workers'], df_mpi['GFLOPS_Normalized'], 
                                   color=color, marker='o', label=clean_name)

        # --- PLOT MPI+OMP ---
        if not df_omp.empty:
            ax_speed_omp.plot(df_omp['Total_Workers'], df_omp['Speedup_Calc'], 
                              color=color, marker='s', label=clean_name)
            ax_eff_omp.plot(df_omp['Total_Workers'], df_omp['Efficiency_Calc'], 
                            color=color, marker='s', label=clean_name)
            if 'GFLOPS_Normalized' in df_omp.columns:
                ax_gflops_omp.plot(df_omp['Total_Workers'], df_omp['GFLOPS_Normalized'], 
                                   color=color, marker='s', label=clean_name)

    # --- FINALIZE MPI ONLY PLOTS ---
    ax_speed_mpi.set_title('Strong Scaling: Speedup (MPI Only)')
    ax_speed_mpi.set_xlabel('Total Workers (1 + (MPI-1)*OMP)')
    ax_speed_mpi.set_ylabel('Speedup (Relative to MPI=2/OMP=1)')
    ax_speed_mpi.grid(True, linestyle='--')
    ax_speed_mpi.legend(fontsize=9, ncol=2)
    fig_speed_mpi.savefig('strong_mpi_speedup.png')
    plt.close(fig_speed_mpi)

    ax_eff_mpi.set_title('Strong Scaling: Efficiency (MPI Only)')
    ax_eff_mpi.set_xlabel('Total Workers (1 + (MPI-1)*OMP)')
    ax_eff_mpi.set_ylabel('Efficiency (Speedup / Workers)')
    ax_eff_mpi.grid(True, linestyle='--')
    ax_eff_mpi.legend(fontsize=9, ncol=2)
    fig_eff_mpi.savefig('strong_mpi_efficiency.png')
    plt.close(fig_eff_mpi)

    ax_gflops_mpi.set_title('Strong Scaling: Performance (MPI Only)')
    ax_gflops_mpi.set_xlabel('Total Workers (1 + (MPI-1)*OMP)')
    ax_gflops_mpi.set_ylabel('Performance (GFLOPS)')
    ax_gflops_mpi.grid(True, linestyle='--')
    ax_gflops_mpi.legend(fontsize=9, ncol=2)
    fig_gflops_mpi.savefig('strong_mpi_gflops.png')
    plt.close(fig_gflops_mpi)

    # --- FINALIZE MPI+OMP PLOTS ---
    ax_speed_omp.set_title('Strong Scaling: Speedup (MPI + OpenMP)')
    ax_speed_omp.set_xlabel('Total Workers (1 + (MPI-1)*OMP)')
    ax_speed_omp.set_ylabel('Speedup (Relative to MPI=2/OMP=1)')
    ax_speed_omp.grid(True, linestyle='--')
    ax_speed_omp.legend(fontsize=9, ncol=2)
    fig_speed_omp.savefig('strong_omp_speedup.png')
    plt.close(fig_speed_omp)

    ax_eff_omp.set_title('Strong Scaling: Efficiency (MPI + OpenMP)')
    ax_eff_omp.set_xlabel('Total Workers (1 + (MPI-1)*OMP)')
    ax_eff_omp.set_ylabel('Efficiency (Speedup / Workers)')
    ax_eff_omp.grid(True, linestyle='--')
    ax_eff_omp.legend(fontsize=9, ncol=2)
    fig_eff_omp.savefig('strong_omp_efficiency.png')
    plt.close(fig_eff_omp)

    ax_gflops_omp.set_title('Strong Scaling: Performance (MPI + OpenMP)')
    ax_gflops_omp.set_xlabel('Total Workers (1 + (MPI-1)*OMP)')
    ax_gflops_omp.set_ylabel('Performance (GFLOPS)')
    ax_gflops_omp.grid(True, linestyle='--')
    ax_gflops_omp.legend(fontsize=9, ncol=2)
    fig_gflops_omp.savefig('strong_omp_gflops.png')
    plt.close(fig_gflops_omp)
    
    return df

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

    # 2. Strong Scaling (Separated Graphs)
    f_strong = os.path.join(data_dir, "strong_scaling.csv")
    df_s_all = None
    if os.path.exists(f_strong):
        try:
            df_s = pd.read_csv(f_strong)
            df_s_all = df_s.copy()
            plot_strong_scaling_separated(df_s)
        except Exception as e:
            print(f"Error processing {f_strong}: {e}")

    # 3. Roofline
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