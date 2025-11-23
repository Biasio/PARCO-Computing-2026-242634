# PARCO-Computing-2026-242634

## Folder ordering
In each you can find
- "Data" folder: contains the data obtained for the different tests used for the analysis.
- "Latex" folder: contains the source .tex files and the generated .pdf.
- "pbs" folder: contains the pbs used to submit the various test to the HPC, useful for	reproducibility
- "src" folder: contains all code and library necessary for compilation.

# Sparse Matrix-Vector Multiplication (SpMV) Benchmark

## Project Description
This project implements and benchmarks Sparse Matrix-Vector Multiplication (SpMV) using Compressed Sparse Row (CSR) format. It supports both serial and parallel (OpenMP) implementations with comprehensive performance analysis.

## D1 Repository Structure
```
src
├── main.c		# Main program with benchmarking logic
├── Functions.h		# Header file with data structures and function prototypes
├── Functions.c		# Implementation of core functions
├── mmio.h		# Matrix Market I/O library header
├── mmio.c		# Matrix Market I/O library implementation
└── Makefile 		# Makefile usage: make clean_obj and make clean, make main for normal measuring usage, 
			# 	make main_{parallel, serial} for running perf (removed csv part of code, 
			#	and the serial/parallel is mutual exclusive.
```

## Prerequisites

### System Requirements
- GCC compiler with OpenMP support
- Linux/Unix environment
- Matrix Market format sparse matrices

### Dependencies
- OpenMP (usually included with GCC)
- Standard C libraries: `stdio.h`, `stdlib.h`, `math.h`, `omp.h`

## Compilation Instructions

### Basic Compilation
```bash
gcc -o spmv_benchmark main.c Functions.c mmio.c -fopenmp -lm
```

### Compilation with Different Modes

**Serial Mode Only:**
```bash
gcc -DSERIAL_MODE=1 -DCSV_MODE=1 -o spmv_serial main.c Functions.c mmio.c -fopenmp -lm
```

**Parallel Mode Only:**
```bash
gcc -DPARALLEL_MODE=1 -DCSV_MODE=1 -o spmv_parallel main.c Functions.c mmio.c -fopenmp -lm
```

**Both Modes (Full Benchmark):**
```bash
gcc -DSERIAL_MODE=1 -DPARALLEL_MODE=1 -DCSV_MODE=1 -o spmv_full main.c Functions.c mmio.c -fopenmp -lm
```

**Debug Mode with Logging:**
```bash
gcc -DLOGGING=1 -o spmv_debug main.c Functions.c mmio.c -fopenmp -lm
```

## Usage

### Command Line Syntax
```bash
./program <path-to-mtx-file> <rand-vec-pattern> <max-num-of-threads>
```

### Parameters
- `<path-to-mtx-file>`: Path to Matrix Market format file (.mtx)
- `<rand-vec-pattern>`: Vector generation pattern
  - `0`: Random values (range: RAND_min to RAND_max)
  - `1`: All ones
  - `2`: All zeros
- `<max-num-of-threads>`: Maximum number of OpenMP threads to test

### Example Usage
```bash
# Test with random vector and up to 8 threads
./spmv_full matrix.mtx 0 8

# Test with all-ones vector and up to 16 threads  
./spmv_full large_matrix.mtx 1 16
```

## Output Format

When compiled with `CSV_MODE=1`, the program outputs results in CSV format:

### Serial Execution Output
```
,,,,
,,,,
,,SERIAL_EXECUTION,,
MTX_file,Vec_pattern 0=rand 1=all ones 2=all zeroes,Matrix banner,,
<matrix_file>,<pattern>,<matrix_type>,,
Rows number,Cols number,Non-Zero elements,SPARSITY in percentage,
<rows>,<cols>,<nnz>,<sparsity>%
,,,,
,Total wall time SERIAL [ms],<total_time>,,
,Average of execution times [ms],<avg_time>,90th percentile [ms],<percentile_90>
```

### Parallel Execution Output
```
,,,,
,,,,
,,PARALLEL_EXECUTION,,
MTX_file,Vec_pattern 0=rand 1=all ones 2=all zeroes,Matrix banner,Max threads count
<matrix_file>,<pattern>,<matrix_type>,<max_threads>
Rows number,Cols number,Non-Zero elements,SPARSITY in percentage,
<rows>,<cols>,<nnz>,<sparsity>%
,,,,
,SCHEDULER:, <scheduler_type>,,
,Thread count:, <thread_count>,,
,Total wall time PARALLEL [ms],<total_time>,,
,Average of execution times [ms],<avg_time>,90th percentile [ms],<percentile_90>
,Average speedup,<speedup>,,
,Average efficiency,<efficiency>,,
```

## Performance Metrics

The benchmark measures:
- **Execution Time**: Total wall time and average over 30 rounds
- **90th Percentile**: Statistical measure of performance consistency
- **Speedup**: Parallel performance improvement over serial baseline
- **Efficiency**: Parallel efficiency as percentage of ideal scaling

## Supported Matrix Types

The program supports Matrix Market format with:
- Real-valued matrices
- Integer matrices  
- Pattern matrices (values treated as 1.0)
- General (non-symmetric) sparse matrices

**Not supported**: Complex matrices, symmetric matrices

## Key Features

### Data Structures
- **CSR_MATRIX**: Compressed Sparse Row format
- **VECTOR**: Dense vector representation
- **COO_ENTRY**: Coordinate format for matrix reading

### Algorithms
- Serial SpMV implementation
- Parallel SpMV with OpenMP
- Multiple OpenMP schedulers: static, dynamic, guided, auto
- Automatic load balancing across threads

### Performance Analysis
- Statistical analysis with percentiles
- Speedup and efficiency calculations
- Multiple rounds for reliable measurements
- Cache warming before timing

## Reproducibility Notes

1. **Random Number Generation**: Uses system time for seeding
2. **Consistent Rounds**: 30 rounds per configuration for statistical significance
3. **Cache Warming**: One warm-up round excluded from timing
4. **Thread Scaling**: Tests thread counts in powers of 2 (1, 2, 4, 8, ...)

## Example Workflow

```bash
# Download a test matrix
wget https://sparse.tamu.edu/MM/Williams/cant.tar.gz
tar -xf cant.tar.gz

# Compile the benchmark
gcc -DSERIAL_MODE=1 -DPARALLEL_MODE=1 -DCSV_MODE=1 -o spmv_bench main.c Functions.c mmio.c -fopenmp -lm

# Run benchmark
./spmv_bench cant/cant.mtx 0 8
```

## Troubleshooting

- **Compilation Error**: Ensure OpenMP is supported (`gcc --version`)
- **Matrix Reading Error**: Verify Matrix Market file format
- **Performance Issues**: Check CPU affinity and system load
- **Memory Errors**: Ensure sufficient RAM for large matrices

This benchmark provides comprehensive performance analysis of SpMV operations with both serial and parallel implementations, suitable for research and optimization studies.
