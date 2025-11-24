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
Data
├── .csv		# perf and csv output from tests
└── .xlsx		# Excel file used for graph and post processing of data

Latex
└── .pdf                # Report paper generated in Latex

MATRICES
Latex
└── .mtx		# Here are stored the Matrices to be executed by the program, 
			# Only real, unsymmetric matrices are supported from SuiteSparse

pbs
└── .pbs		# Here is stored the pbs script for submitting job using qsub.
			# It functions also as bash script for program call, data logger 
			# and environment setup.

src
├── main.c		# Main program with some benchmarking logic inside
├── Functions.h		# Header file with data structures and function prototypes used
├── Functions.c		# Implementation of main.c functions
├── mmio.h		# Matrix Market I/O library header
├── mmio.c		# Matrix Market I/O library implementation
└── Makefile 		# Makefile usage: make clean_obj and make clean, make main for normal measuring usage, 
			# 	make main_{parallel, serial} for running perf (removed csv part of code, 
			#	and the serial/parallel is mutual exclusive for the two codes.
```

## Prerequisites

### System Requirements for reproducibility
- GCC compiler v9.1.0 (x86_64)
- GCC flags found in src/Makefile
- Xeon6154 CPU (HPC model ProLiant DL580 Gen10)
- Matrix Market format sparse matrices (see https://sparse.tamu.edu/)

### Dependencies
- OpenMP
- Standard C libraries: `stdio.h`, `stdlib.h`, `math.h`, `omp.h`, `time.h`
- `mmio` library (included in src)

#### Compilation with Different Modes

**Main build:**
```bash
make clean              # removes .o files and executable already built
make clean_obj		# removes .o files only
make main_serial        #(uses -DPARALLEL_MODE=0 -DSERIAL_MODE=1 -DCSV_MODE=0)
```

**Serial Mode Only for perf:**
```bash
make main_serial 	#(uses -DPARALLEL_MODE=0 -DSERIAL_MODE=1 -DCSV_MODE=0)
```

**Parallel Mode Only for perf:**
```bash
make main_parallel 	#(uses -DPARALLEL_MODE=1 -DSERIAL_MODE=0 -DCSV_MODE=0)
```

## Usage of executable

### Command Line Syntax
```bash
./main <path-to-mtx-file> <rand-vec-pattern> <max-num-of-threads>
```

#### Parameters
- `<path-to-mtx-file>`: Path to Matrix Market format file (.mtx)
- `<rand-vec-pattern>`: Vector generation pattern
	  - `0`: Random values (range: RAND_min to RAND_max)
	  - `1`: All ones
	  - `2`: All zeros
- `<max-num-of-threads>`: Maximum number of OpenMP threads to test, the test starts from 1 and doubling for each step test, until this value is reached.

### Example Usage
```bash
# Test with random vector and up to 8 threads
./main ../MATRICES 0 8

# Test with all-ones vector and up to 16 threads  
./main ../MATRICES 1 16

# Test with all-zeroes vector and up to 64 threads  
./main ../MATRICES 2 64
```

## CSV Output
When compiled with `CSV_MODE=1` (make main), the program outputs results in CSV format:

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
