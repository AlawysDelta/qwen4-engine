# make            -> build/qwen4   (Linux; on Windows use build.cmd)
CC      ?= gcc
CFLAGS  ?= -O3 -march=x86-64-v4
# no-strict-aliasing, wrapv and fp-contract=off: what the Microsoft compiler does, and the source relies on it
ALL      = -std=gnu17 -D_GNU_SOURCE -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -Wno-misleading-indentation -fno-strict-aliasing -fwrapv -ffp-contract=off -pthread $(CFLAGS)
OBJ      = $(patsubst src/%.c,build/%.o,$(wildcard src/*.c))

build/qwen4: $(OBJ)
	$(CC) $(ALL) -o $@ $^ -lm -ldl
build/%.o: src/%.c $(wildcard src/*.h) Makefile | build
	$(CC) $(ALL) -c -o $@ $<
build:
	mkdir -p build
clean:
	rm -f build/qwen4 build/*.o
.PHONY: clean
