CC=gcc
CFLAGS=-O2 -Wall -Wextra -march=native
SRCS=$(wildcard *.c)
OBJS=$(SRCS:.c=.o)
TARGET=main_serial

$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $(TARGET) $(CFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@


clean:
	rm -f $(OBJS) $(TARGET)
