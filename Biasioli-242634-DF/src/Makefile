CC=mpicc
CFLAGS=-O2 -Wall -Wextra -march=native -fopenmp -std=c99
LDFLAGS=-lrt -lm
SRCS=$(wildcard *.c)
OBJS=$(SRCS:.c=.o)
TARGET=main


main: CFLAGS += -DCSV_MODE=1
main: $(OBJS)
	$(CC) $(LDFLAGS) $(CFLAGS) $(OBJS) -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

all: clean main

clean:
	rm -f $(OBJS) $(TARGET)

clean_obj:
	rm -f $(OBJS)
