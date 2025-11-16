CC=gcc
CFLAGS=-O2 -Wall -Wextra -march=native -fopenmp -std=c99 -lrt
SRCS=$(wildcard *.c)
OBJS=$(SRCS:.c=.o)
TARGET=main_parallel

$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $(TARGET) $(CFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@


clean:
	rm -f $(OBJS) $(TARGET)
