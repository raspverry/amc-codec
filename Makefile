.PHONY: build test benchmark clean
UNAME := $(shell uname -s)
ifeq ($(UNAME),Darwin)
 SHARED = -dynamiclib
else
 SHARED = -shared -fPIC
endif
build:
	$(CC) -O3 $(SHARED) codec/context.c -o codec/context_native.so
	$(CC) -O3 $(SHARED) codec/context5.c -o codec/context5_native.so
	$(CC) -O3 $(SHARED) codec/context12.c -o codec/context12_native.so
	$(CC) -O3 $(SHARED) codec/palette5.c -o codec/palette5_native.so
	$(CC) -O3 $(SHARED) codec/rans.c -o codec/rans_native.so
test: build
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
benchmark: build
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/run.py --out out/benchmark
clean:
	rm -f codec/*_native.so
