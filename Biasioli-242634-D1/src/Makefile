CC=gcc
CFLAGS=-O2 -Wall -Wextra -march=native -fopenmp -std=c99
LDFLAGS=-lrt -lm
SRCS=$(wildcard *.c)
OBJS=$(SRCS:.c=.o)
TARGET=main

# Target principale con tutte le modalità abilitate
main: CFLAGS += -DSERIAL_MODE=1 -DPARALLEL_MODE=1 -DCSV_MODE=1
main: $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS) $(CFLAGS)

# Target per performance seriali
perf_serial: CFLAGS += -DSERIAL_MODE=1 -DPARALLEL_MODE=0 -DCSV_MODE=0
perf_serial: $(OBJS)
	$(CC) $(OBJS) -o $@_serial $(LDFLAGS) $(CFLAGS)

# Target per performance parallele
perf_parallel: CFLAGS += -DSERIAL_MODE=0 -DPARALLEL_MODE=1 -DCSV_MODE=0
perf_parallel: $(OBJS)
	$(CC) $(OBJS) -o $@_parallel $(LDFLAGS) $(CFLAGS)

# Regola per compilare i file oggetto
%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# Target per compilare tutto
all: main perf_serial perf_parallel

.PHONY: all clean perf_serial perf_parallel

clean:
	rm -f $(OBJS) $(TARGET) $(TARGET)_parallel $(TARGET)_serial
