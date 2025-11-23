CC=gcc
CFLAGS=-O2 -Wall -Wextra -march=native -fopenmp -std=c99
LDFLAGS=-lrt -lm
SRCS=$(wildcard *.c)
OBJS=$(SRCS:.c=.o)
TARGET=main


main: CFLAGS += -DSERIAL_MODE=1 -DPARALLEL_MODE=1 -DCSV_MODE=1
main: $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS) $(CFLAGS)


main_serial: CFLAGS += -DSERIAL_MODE=1 -DPARALLEL_MODE=0 -DCSV_MODE=0
main_serial: $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS) $(CFLAGS)


main_parallel: CFLAGS += -DSERIAL_MODE=0 -DPARALLEL_MODE=1 -DCSV_MODE=0
main_parallel: $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS) $(CFLAGS)


%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@


all: main perf_serial perf_parallel

.PHONY: all clean perf_serial perf_parallel

clean:
	rm -f $(OBJS) $(TARGET) $(TARGET)_parallel $(TARGET)_serial

clean_obj:
	rm -f $(OBJS)
