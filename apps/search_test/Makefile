# Builds the PC side of the live test and its checks. Linux, and Windows with MSYS2 (UCRT64 or MINGW64).
CC ?= cc
PYTHON ?= python3
scan = ../cell_scan/main

ifneq ($(filter MINGW% MSYS% CYGWIN% UCRT% Windows%,$(shell uname -s 2>/dev/null || echo Windows)),)
lib = build/search.dll
exe = .exe
else
lib = build/search.so
pic = -fPIC
endif

$(lib): host.c main/search.c main/search.h main/fft.c $(scan)/pss.c $(scan)/sss.c $(scan)/cell_search.h
	mkdir -p build
	$(CC) -O3 -Wall -Wextra $(pic) -shared -I$(scan) $(filter %.c,$^) -lm -o $@

.PHONY: check check-decode clean
check: $(lib)
	$(CC) -O2 -Wall -Wextra -I$(scan) check.c $(scan)/synth.c $< -lm -o build/check$(exe)
	./build/check$(exe)
	$(CC) -O2 -Wall -Wextra -DLTE_REUSE_CAPTURE -I$(scan) check_snapshot.c main/search.c main/fft.c \
		$(scan)/pss.c $(scan)/sss.c $(scan)/synth.c -lm -o build/check_snapshot$(exe)
	./build/check_snapshot$(exe)
	@echo "search: ok"

check-decode:
	$(PYTHON) check_decode.py
	$(PYTHON) check_table.py

clean:
	rm -rf build
