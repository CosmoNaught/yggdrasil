# ygg_stream: per-base bits and latency of the timed kernel (cpu/ygg.cpp, included unchanged).
#   make ygg_stream                      AVX-512 VNNI host, for timing (ARCH=sapphirerapids is the paper's build)
#   make ygg_stream_simde                any x86 host, same bits, NOT for timing (fetches SIMDe into build/ once)
CXX ?= g++
FLAGS = -O3 -std=c++17 -ffp-contract=off -Wall
ARCH ?= native
SIMDE ?= build/simde

ygg_stream: ygg_stream.cpp ../cpu/ygg.cpp
	$(CXX) $(FLAGS) -march=$(ARCH) -o $@ $<

ygg_stream_simde: ygg_stream.cpp ../cpu/ygg.cpp ../cpu/ygg_simde.h | $(SIMDE)
	$(CXX) $(FLAGS) -march=native -Wno-psabi -DYGG_SIMDE -I$(SIMDE) -o $@ $<

$(SIMDE):
	git clone --depth 1 https://github.com/simd-everywhere/simde.git $@

clean:
	rm -f ygg_stream ygg_stream_simde
.PHONY: clean
