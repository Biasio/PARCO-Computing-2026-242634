CC=mpicc
BASE_CFLAGS=-O2 -Wall -Wextra -march=native -std=c99 -fopenmp

# Platform detection for libraries
UNAME := $(shell uname)
ifeq ($(UNAME), Linux)
    LDFLAGS=-lrt -lm
else
    LDFLAGS=-lm
endif

SRCS=$(wildcard *.c)


DEBUG_FLAGS= -DLOGGING=1 -DEXTENDED_LOGGING=0 -DOPENMP=1
DEBUG_VERBOSE_FLAGS= -DLOGGING=1 -DEXTENDED_LOGGING=1 -DOPENMP=1
SERIAL_FLAGS=-DLOGGING=0 -DEXTENDED_LOGGING=0 -DOPENMP=0
PARALLEL_FLAGS= -DLOGGING=0 -DEXTENDED_LOGGING=0 -DOPENMP=1

all: 
	@echo "Building main_debug..."
	@$(MAKE) clean_obj
	@$(MAKE) main_debug
	@echo "Building main_debug_verbose..."
	@$(MAKE) clean_obj
	@$(MAKE) main_debug_verbose
	@echo "Building main_serial..."
	@$(MAKE) clean_obj
	@$(MAKE) main_serial
	@echo "Building main_parallel..."
	@$(MAKE) clean_obj
	@$(MAKE) main_parallel
	@$(MAKE) clean_obj
	@echo "All builds completed!"

# Individual targets with their specific flags
main_debug: CFLAGS=$(BASE_CFLAGS) $(DEBUG_FLAGS)
main_debug_verbose: CFLAGS=$(BASE_CFLAGS) $(DEBUG_VERBOSE_FLAGS)
main_serial: CFLAGS=$(BASE_CFLAGS) $(SERIAL_FLAGS)
main_parallel: CFLAGS=$(BASE_CFLAGS) $(PARALLEL_FLAGS)

# Generic build rule for each program
main_debug main_debug_verbose main_serial main_parallel: %: $(SRCS:.c=.o)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

# Pattern rule for object files
%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# Clean everything
clean:
	rm -f *.o main_debug main_debug_verbose main_serial main_parallel

# Clean only object files
.PHONY: clean_obj
clean_obj:
	rm -f *.o