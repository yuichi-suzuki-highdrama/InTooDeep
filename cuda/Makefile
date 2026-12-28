NVCC ?= nvcc
ARCH ?= native
NVCCFLAGS ?= -O3 -std=c++20 --expt-relaxed-constexpr
LDLIBS = -lcublas -lcusolver
HEADERS = ../include/epca_format.h engram_bpe_lut.cuh epca_runtime.cuh epca_io.cuh epca_host.cuh epca_split.cuh epca_v40.cuh

.PHONY: all check clean
all: epca_train epca_v5_train test_epca epca_cue_inventory

epca_cue_inventory: epca_cue_inventory.cu epca_host.cuh epca_split.cuh engram_bpe_lut.cuh ../include/epca_format.h
	$(CXX) -O3 -std=c++20 -x c++ $< -o $@

epca_train: epca_train.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@ $(LDLIBS)

epca_v5_train: epca_v5_train.cu epca_vmem_v5.cuh
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@ $(LDLIBS) -lcurand

test_epca: test_epca.cu epca_train.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@ $(LDLIBS)

check: all
	./test_epca --host-check
	./epca_train --grad-check
	./epca_v5_train --self-test
	./test_epca

clean:
	$(RM) epca_train epca_v5_train test_epca epca_cue_inventory *.o
