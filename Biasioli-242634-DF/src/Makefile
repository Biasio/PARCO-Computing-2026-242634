CC=mpicc
CFLAGS=-O2 -Wall -Wextra -march=native -fopenmp -std=c99

# Platform detection for libraries
UNAME := $(shell uname)
ifeq ($(UNAME), Linux)
    LDFLAGS=-lrt -lm
else
    LDFLAGS=-lm
endif

SRCS=$(wildcard *.c)
OBJS=$(SRCS:.c=.o)
TARGET=main

main: CFLAGS += -DLOGGING=1 -DEXTENDED_LOGGING=1 -DOPENMP=1

main: $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) $(LDFLAGS) -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

all: clean main

clean:
	rm -f $(OBJS) $(TARGET)

clean_obj:
	rm -f $(OBJS)
