CC ?= gcc
ifeq ($(shell uname -m),arm64)
ARCH = -mcpu=native
else
ARCH = -march=native
endif
CFLAGS ?= -O3 $(ARCH) -fPIC -fopenmp-simd -Wall -Wextra
ifeq ($(shell uname),Darwin)
LIB = kernel/libengine.dylib
else
LIB = kernel/libengine.so
endif

.PHONY: all kernel train test experiments report clean
all: kernel test experiments report

kernel: $(LIB)
$(LIB): kernel/engine.c
	$(CC) $(CFLAGS) -shared -o $@ $< -lm

train:
	python3 scripts/train.py

test: kernel
	python3 -m pytest -q

experiments: kernel
	python3 scripts/run_experiments.py

report:
	python3 scripts/report.py

clean:
	rm -f kernel/*.so kernel/*.dylib
