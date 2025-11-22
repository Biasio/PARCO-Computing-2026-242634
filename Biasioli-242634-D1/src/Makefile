CC=gcc
CFLAGS=-O2 -Wall -Wextra -march=native -fopenmp -std=c99
LDFLAGS=-lrt -lm
SRCS=$(wildcard *.c)
OBJS=$(SRCS:.c=.o)
TARGET=main

main: $(TARGET)


$(TARGET): CFLAGS := $(CFLAGS) -DSERIAL_MODE=1 -DPARALLEL_MODE=1 -DCSV=1
$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $(TARGET) $(LDFLAGS) $(CFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@


perf_serial: $(TARGET)_serial
$(TARGET)_serial: CFLAGS := $(CFLAGS) -DSERIAL_MODE=1 -DPARALLEL_MODE=0 -DCSV=0
$(TARGET)_serial: $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS) $(CFLAGS)


perf_parallel: $(TARGET)_parallel
$(TARGET)_parallel: CFLAGS := $(CFLAGS) -DSERIAL_MODE=0 -DPARALLEL_MODE=1 -DCSV=0
$(TARGET)_parallel: $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS) $(CFLAGS)

.PHONY: all clean perf_serial perf_parallel

clean:
	rm -f $(OBJS) $(TARGET) $(TARGET)_parallel $(TARGET)_serial
