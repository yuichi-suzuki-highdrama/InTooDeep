NVCC ?= nvcc
ARCH ?= native
NVCCFLAGS ?= -O3 -std=c++20 --expt-relaxed-constexpr
LDLIBS = -lcublas -lcusolver
HEADERS = ../include/epca_format.h engram_bpe_lut.cuh epca_runtime.cuh epca_io.cuh

.PHONY: all check clean
all: epca_train test_epca

epca_train: epca_train.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@ $(LDLIBS)

test_epca: test_epca.cu epca_train.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@ $(LDLIBS)

check: all
	./epca_train --grad-check
	./test_epca

clean:
	$(RM) epca_train test_epca *.o
