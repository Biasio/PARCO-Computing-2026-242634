# PARCO-Computing-2026-242634

# Multiprocess Sparse Matrix-Vector Multiplication (SpMV) performance analysis (MPI+X implementation)

## Project Description
This project aims at implementing and benchmarking a Sparse Matrix-Vector Multiplication (SpMV) algorithm that can communicate through Open MPI protocol. It supports both serial and parallel (OpenMP) implementations with comprehensive performance analysis.

NOTE: In order to clone the .mtx files in this repository you MUST install git Large File Storage (https://git-lfs.com/)

## DF Repository Structure
```
Data
├── rank_*.log	# if LOGGING preprocessor variable is set to 1 each rank prints verbose output to these files
└── .csv		# csv file for storing measure data for later processing

Report
└── .pdf	# Report paper generated in Latex

MATRICES
Latex
└── .mtx	# Here are stored the Matrices to be executed by the program, 
			# Only real, unsymmetric matrices are supported from SuiteSparse

pbs
└── .pbs	# Pbs script for submitting job using qsub.
			# It functions also as bash script for program call, data logger 
			# and environment setup.

src
├── main.c			# Main program, responsible for MPI setup, and supervision of program stages' flow.
├
├── Functions.h		# Header file for Functions.c
├── Functions.c		# Declarations for functions that do not directly use MPI routines.
├
├── MPI_functions.h	# Header file for MPI_functions.c
├── MPI_functions.c	# Declarations for functions that directly use MPI routines.
├
├── mmio.h			# Matrix Market I/O library header
├── mmio.c			# Matrix Market I/O library functions declaration
├
└── Makefile 		# Makefile usage: 
						# make clean_obj: to clean .o files
						# make clean: to clean all .o and executables
						# make main: to compile
						# make all: executes make clean and then make main
```

## Prerequisites

### System Requirements for reproducibility
- GCC compiler v9.1.0 (x86_64)
- GCC flags found in src/Makefile
- Xeon6140M CPU (HPC model ProLiant DL580 Gen10). 18 cores/socket, 4 sockets, 2.3 GHz, 2666 MT/s DDR4, 768GB memory per socket
- Matrix Market format sparse matrices (see https://sparse.tamu.edu/)

### Dependencies
- OpenMP (`omp.h`)
- OpenMPI (`mpi.h`)
- Standard C libraries: `stdio.h`, stdint.h`, `stdlib.h`, `math.h`, `time.h`, `inttypes.h`, `inttypes.h`, `stdbool.h`, `stddef.h`
- `mmio` library (included in src) -> Note: It was modified in order to work with uint32_t indexes instead of int, enhancing mtx size supported by the program 

#### Compilation with Different Modes

3 Main preprocessor directives are available in makefile:
	1. LOGGING -> enables logging if set to 1 (defaults to 0)

	2. EXTENDED_LOGGING -> enables extended logging if set to 1, which includes printing all strcutures throughout the program
							NOTE: only works if also LOGGING is set to 1

	3. OPENMP -> if set to 1 enables parallel computation for the Spmv function, 
				 if 0 serial compuation is used instead.

NOTE: The program will always measure performance data, but for valid data, LOGGING must be disabled since it can interfere.

## Usage of executable

### Command Line Syntax
```bash
mpiexec -np <MPI-process-count> ./main <path-to-mtx-file> <num-of-threads>
```

#### Parameters
- `<MPI-process-count>`: Number of mpi processes (NOTE: this shouldn't exceed the number of matrix rows)
- `<path-to-mtx-file>`: Path to Matrix Market format file (.mtx)
- `<num-of-threads>`: Number of OpenMP threads to use, the test starts from 1 and doubling for each step test, until this value is reached.


## CSV Output
The program outputs results in CSV format to the file path in Data/data.csv by default.

## Performance Metrics

The benchmark measures and computes:
- **Arithmetic intensity** of the parallel section
- **Execution Time**: Total wall time and average over all rounds (30 by default)
- **90th Percentile**: Of the execution average
- **Speedup**: Parallel performance improvement over serial baseline
- **Efficiency**: Parallel efficiency as percentage (speedup over thread count times 100)
- **GFLOPS_performance** expressed in GFLOPS/s
- **Effective Bandwidth** expressed in GB/s

## Supported Matrix Types

The program supports Matrix Market format with:
- Real-valued matrices
- Integer matrices
- Pattern matrices (values treated as 1.0)
- General (non-symmetric) sparse matrices

**Not supported**: Complex matrices, and symmetric matrices

## Example Workflow

```bash
# Download a test matrix
wget https://sparse.tamu.ed/...
tar xvf *.tar.gz
mv <.mtx file> MATRICES/
qsub pbs/DF.pbs

```

## Troubleshooting
- **Matrix Reading Error**: Verify Matrix Market file format to not be complex, or binary; and for pattern not to be symmetric.
- **Performance Issues**: Check CPU affinity and system load
- **Memory Errors**: Ensure sufficient RAM for large matrices
