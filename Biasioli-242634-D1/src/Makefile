CC=gcc
CFLAGS=-O2 -Wall -Wextra -march=native -fopenmp -std=c99
LDFLAGS=-lrt -lm
SRCS=$(wildcard *.c)
OBJS=$(SRCS:.c=.o)
TARGET=main

$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $(TARGET) $(LDFLAGS) $(CFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@


clean:
	rm -f $(OBJS) $(TARGET)
