CC = mpicc
CFLAGS = -O2 -Wall
LDLIBS = -lm
NP = 4
N = 1000

.PHONY: all run clean

all: matmul

matmul: matmul_mpi.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

run: matmul
	mpirun -np $(NP) ./matmul $(N)

clean:
	rm -f matmul
