CC=gcc
CFLAGS=-O2 -Wall -Wextra -march=native -std=c99
LDFLAGS= -lm
SRCS=$(wildcard *.c)
OBJS=$(SRCS:.c=.o)
TARGET=matrix_gen

$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS) $(CFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

all: clean $(TARGET) clean_obj

clean:
	rm -f $(OBJS) $(TARGET)

clean_obj:
	rm -f $(OBJS)
