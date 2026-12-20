# SPDX-License-Identifier: CC0-1.0
#
# Build, test, binary disassembly audit, static analysis, runtime sanitizer,
# 9-architecture QEMU cross-verification, and Windows x64 MinGW/Wine targets.

CC           ?= gcc
AR           ?= ar
PYTHON       ?= python3

BASE_WARN    := -Wpedantic -Wall -Wextra -Wconversion -Wsign-conversion -Wshadow -Wvla \
                -Wstrict-prototypes -Wmissing-prototypes -Wold-style-definition \
                -Wcast-qual -Wcast-align -Wundef -Wformat=2 \
                -fstrict-aliasing -Werror
ALIAS_WARN   := $(shell if $(CC) -Werror -Wstrict-aliasing=2 -x c -c /dev/null -o /dev/null 2>/dev/null; then echo -Wstrict-aliasing=2; fi)
WARN_FLAGS   := $(BASE_WARN) $(ALIAS_WARN)
CFI_FLAGS    := $(shell if $(CC) -Werror -fcf-protection=full -x c -c /dev/null -o /dev/null 2>/dev/null; then echo -fcf-protection=full; elif $(CC) -Werror -mbranch-protection=standard -x c -c /dev/null -o /dev/null 2>/dev/null; then echo -mbranch-protection=standard; fi)
ISA_FLAGS    ?=
CFLAGS       ?= -std=c99 $(WARN_FLAGS) -O3 -fPIC -fvisibility=hidden $(CFI_FLAGS) $(ISA_FLAGS) -Iinclude
LDFLAGS      ?=

SCHEMES := \
	falcon \
	sqisign \
	mayo \
	uov \
	qruov \
	snova \
	sdith \
	mqom \
	faest \
	bike \
	mceliece \
	mldsa \
	sntrup761

COMMON_SRCS := \
	common/safe_ctdiv.c \
	common/safe_posit.c \
	common/safe_zeroize.c

SCHEME_SRCS := $(foreach s,$(SCHEMES),$(s)/safe_$(s).c)
LIB_C_SRCS  := $(COMMON_SRCS) $(SCHEME_SRCS)
LIB_OBJS    := $(patsubst %.c,build/obj/%.o,$(LIB_C_SRCS))

TEST_SRCS   := tests/test_common.c $(foreach s,$(SCHEMES),$(s)/test_$(s).c)
BENCH_SRCS  := tests/bench_common.c $(foreach s,$(SCHEMES),$(s)/bench_$(s).c)

TEST_BINS   := build/bin/test_common $(foreach s,$(SCHEMES),build/bin/test_$(s))
HEADERS     := include/safe_pqc.h include/safe_posit.h $(foreach s,$(SCHEMES),$(s)/safe_$(s).h)

.PHONY: all test bench lint static-check test-sanitizers test-qemu test-mingw clean

all: libsafepqc.a $(TEST_BINS)

build/obj/%.o: %.c $(HEADERS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

build/libsafepqc.a: $(LIB_OBJS)
	@mkdir -p build
	rm -f $@
	$(AR) rcs $@ $(LIB_OBJS)

libsafepqc.a: build/libsafepqc.a
	cp build/libsafepqc.a $@

build/bin/test_common: tests/test_common.c build/libsafepqc.a $(HEADERS)
	@mkdir -p build/bin
	$(CC) $(CFLAGS) $(LDFLAGS) $< build/libsafepqc.a -o $@

define SCHEME_TEST_RULE
build/bin/test_$(1): $(1)/test_$(1).c build/libsafepqc.a $(HEADERS)
	@mkdir -p build/bin
	$$(CC) $$(CFLAGS) $$(LDFLAGS) $$< build/libsafepqc.a -o $$@
endef
$(foreach s,$(SCHEMES),$(eval $(call SCHEME_TEST_RULE,$(s))))

test: all
	@for bin in $(TEST_BINS); do \
		echo "[test] $$bin"; \
		"$$bin" || exit 1; \
	done
	CC="$(CC)" $(PYTHON) scripts/audit_binaries.py

bench:
	CC="$(CC)" $(PYTHON) scripts/run_bench.py $(if $(filter 1,$(QUICK)),--quick,)

LINT_SRCS   := $(LIB_C_SRCS) $(TEST_SRCS) $(BENCH_SRCS)
TIDY_CHECKS := -*,bugprone-*,cert-*,clang-analyzer-*,misc-*,performance-*,portability-*,security-*,-misc-include-cleaner,-misc-no-recursion,-bugprone-easily-swappable-parameters,-bugprone-narrowing-conversions,-bugprone-signed-bitwise,-bugprone-implicit-widening-of-multiplication-result,-bugprone-misplaced-widening-cast,-bugprone-integer-division,-bugprone-reserved-identifier,-bugprone-sizeof-expression,-cert-arr39-c,-cert-dcl37-c,-cert-dcl51-cpp,-cert-err33-c,-cert-msc30-c,-cert-msc32-c,-cert-msc50-cpp,-cert-msc51-cpp,-performance-no-int-to-ptr,-clang-analyzer-optin.performance.Padding,-portability-no-assembler,-readability-*

lint static-check:
	gcc -std=c99 $(BASE_WARN) -Wstrict-aliasing=2 -Iinclude -O2 -fanalyzer -fsyntax-only $(LINT_SRCS)
	clang-tidy --checks="$(TIDY_CHECKS)" --warnings-as-errors="*" $(LINT_SRCS) -- -std=c99 $(BASE_WARN) -Iinclude
	cppcheck -j4 --force --enable=all --inconclusive --std=c99 --error-exitcode=1 \
		--suppress=missingIncludeSystem --suppress=unusedFunction \
		--suppress=unmatchedSuppression --suppress=normalCheckLevelMaxBranches \
		--suppress=checkLevelNormal --suppress=checkersReport \
		--suppress=staticFunction --suppress=variableScope \
		--suppress=constVariablePointer --suppress=constParameterPointer --suppress=constVariable \
		--suppress=knownConditionTrueFalse --suppress=unusedStructMember \
		--suppress=funcArgNamesDifferent --suppress=badBitmaskCheck \
		-Iinclude common include tests $(SCHEMES)
	flawfinder --error-level=4 common include tests $(SCHEMES)

test-sanitizers:
	@mkdir -p build/san
	@echo "=== [1/4] GCC ASan + UBSan ==="
	@for c in $(COMMON_SRCS); do \
		gcc -std=c99 $(BASE_WARN) -Wstrict-aliasing=2 -Iinclude -O2 -g \
			-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
			-c "$$c" -o "build/san/gcc_asan_$$(basename $$c .c).o" || exit 1; \
	done
	@gcc -std=c99 $(BASE_WARN) -Wstrict-aliasing=2 -Iinclude -O2 -g \
		-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_common.c build/san/gcc_asan_*.o -o build/san/gcc_asan_test_common && ./build/san/gcc_asan_test_common
	@for s in $(SCHEMES); do \
		echo "[gcc-asan+ubsan] $$s"; \
		gcc -std=c99 $(BASE_WARN) -Wstrict-aliasing=2 -Iinclude -O2 -g \
			-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
			"$$s/safe_$$s.c" "$$s/test_$$s.c" build/san/gcc_asan_*.o \
			-o "build/san/gcc_asan_test_$$s" && "./build/san/gcc_asan_test_$$s" || exit 1; \
	done
	@echo "=== [2/4] Clang ASan + UBSan ==="
	@for c in $(COMMON_SRCS); do \
		clang -std=c99 $(BASE_WARN) -Iinclude -O2 -g \
			-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
			-c "$$c" -o "build/san/clang_asan_$$(basename $$c .c).o" || exit 1; \
	done
	@clang -std=c99 $(BASE_WARN) -Iinclude -O2 -g \
		-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_common.c build/san/clang_asan_*.o -o build/san/clang_asan_test_common && ./build/san/clang_asan_test_common
	@for s in $(SCHEMES); do \
		echo "[clang-asan+ubsan] $$s"; \
		clang -std=c99 $(BASE_WARN) -Iinclude -O2 -g \
			-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
			"$$s/safe_$$s.c" "$$s/test_$$s.c" build/san/clang_asan_*.o \
			-o "build/san/clang_asan_test_$$s" && "./build/san/clang_asan_test_$$s" || exit 1; \
	done
	@echo "=== [3/4] Clang MSan ==="
	@for c in $(COMMON_SRCS); do \
		clang -std=c99 $(BASE_WARN) -Iinclude -O2 -g \
			-fsanitize=memory -fno-sanitize-recover=all -fno-omit-frame-pointer \
			-c "$$c" -o "build/san/clang_msan_$$(basename $$c .c).o" || exit 1; \
	done
	@clang -std=c99 $(BASE_WARN) -Iinclude -O2 -g \
		-fsanitize=memory -fno-sanitize-recover=all -fno-omit-frame-pointer \
		tests/test_common.c build/san/clang_msan_*.o -o build/san/clang_msan_test_common && ./build/san/clang_msan_test_common
	@for s in $(SCHEMES); do \
		echo "[clang-msan] $$s"; \
		clang -std=c99 $(BASE_WARN) -Iinclude -O2 -g \
			-fsanitize=memory -fno-sanitize-recover=all -fno-omit-frame-pointer \
			"$$s/safe_$$s.c" "$$s/test_$$s.c" build/san/clang_msan_*.o \
			-o "build/san/clang_msan_test_$$s" && "./build/san/clang_msan_test_$$s" || exit 1; \
	done
	@echo "=== [4/4] Valgrind Memcheck ==="
	@for c in $(COMMON_SRCS); do \
		gcc -std=c99 $(BASE_WARN) -Wstrict-aliasing=2 -Iinclude -O2 -g \
			-c "$$c" -o "build/san/vg_$$(basename $$c .c).o" || exit 1; \
	done
	@gcc -std=c99 $(BASE_WARN) -Wstrict-aliasing=2 -Iinclude -O2 -g \
		tests/test_common.c build/san/vg_*.o -o build/san/vg_test_common
	@valgrind --tool=memcheck --leak-check=full --show-leak-kinds=all --track-origins=yes --error-exitcode=1 ./build/san/vg_test_common
	@for s in $(SCHEMES); do \
		echo "[valgrind] $$s"; \
		gcc -std=c99 $(BASE_WARN) -Wstrict-aliasing=2 -Iinclude -O2 -g \
			"$$s/safe_$$s.c" "$$s/test_$$s.c" build/san/vg_*.o \
			-o "build/san/vg_test_$$s" || exit 1; \
		valgrind --tool=memcheck --leak-check=full --show-leak-kinds=all --track-origins=yes --error-exitcode=1 "./build/san/vg_test_$$s" || exit 1; \
	done
	@rm -f build/san/* && rmdir build/san 2>/dev/null || true

test-qemu:
	@mkdir -p build/qemu
	@run_arch() { \
		arch_name="$$1"; cc_cmd="$$2"; qemu_cmd="$$3"; \
		echo "=== [QEMU] $$arch_name ==="; \
		mkdir -p "build/qemu/$$arch_name"; \
		for c in $(COMMON_SRCS); do \
			$$cc_cmd -c "$$c" -o "build/qemu/$$arch_name/$$(basename $$c .c).o" || exit 1; \
		done; \
		$$cc_cmd tests/test_common.c "build/qemu/$$arch_name/"*.o -o "build/qemu/$$arch_name/test_common" || exit 1; \
		$$qemu_cmd "build/qemu/$$arch_name/test_common" || exit 1; \
		for s in $(SCHEMES); do \
			$$cc_cmd "$$s/safe_$$s.c" "$$s/test_$$s.c" "build/qemu/$$arch_name/"*.o -o "build/qemu/$$arch_name/test_$$s" || exit 1; \
			$$qemu_cmd "build/qemu/$$arch_name/test_$$s" || exit 1; \
		done; \
		rm -f "build/qemu/$$arch_name/"* && rmdir "build/qemu/$$arch_name"; \
	}; \
	if command -v aarch64-linux-gnu-gcc >/dev/null 2>&1; then \
		run_arch aarch64 "aarch64-linux-gnu-gcc -std=c99 $(BASE_WARN) -Iinclude -O3 -march=armv8-a+crypto -static" "qemu-aarch64-static -cpu max"; \
	else \
		run_arch aarch64 "zig cc -target aarch64-linux-musl -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O3 -static" "qemu-aarch64-static -cpu max"; \
	fi; \
	run_arch riscv64     "zig cc -target riscv64-linux-musl -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O2 -static"     "qemu-riscv64-static"; \
	run_arch s390x       "zig cc -target s390x-linux-musl -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O2 -static"       "qemu-s390x-static"; \
	run_arch powerpc64le "zig cc -target powerpc64le-linux-musl -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O2 -static" "qemu-ppc64le-static"; \
	run_arch arm         "zig cc -target arm-linux-musleabihf -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O2 -static"   "qemu-arm-static"; \
	run_arch i386        "zig cc -target x86-linux-musl -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O2 -static"         "qemu-i386-static"; \
	run_arch mips64      "zig cc -target mips64-linux-muslabi64 -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O2 -static" "qemu-mips64-static"; \
	run_arch mips        "zig cc -target mips-linux-musleabi -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O2 -static"    "qemu-mips-static"; \
	run_arch loongarch64 "zig cc -target loongarch64-linux-musl -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O2 -static" "qemu-loongarch64-static"
	@rmdir build/qemu 2>/dev/null || true

test-mingw:
	@mkdir -p build/mingw
	@if command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then \
		MINGW_CC="x86_64-w64-mingw32-gcc -std=c99 $(BASE_WARN) -Iinclude -O3 -static"; \
	else \
		MINGW_CC="zig cc -target x86_64-windows-gnu -std=c99 $(BASE_WARN) -Wno-option-ignored -Iinclude -O3 -static"; \
	fi; \
	for c in $(COMMON_SRCS); do \
		$$MINGW_CC -c "$$c" -o "build/mingw/$$(basename $$c .c).o" || exit 1; \
	done; \
	$$MINGW_CC tests/test_common.c build/mingw/*.o -o build/mingw/test_common.exe || exit 1; \
	for s in $(SCHEMES); do \
		$$MINGW_CC "$$s/safe_$$s.c" "$$s/test_$$s.c" build/mingw/*.o -o "build/mingw/test_$$s.exe" || exit 1; \
	done
	@if command -v wine64 >/dev/null 2>&1; then \
		for exe in build/mingw/test_*.exe; do echo "[wine64] $$exe"; wine64 "$$exe" || exit 1; done; \
	elif command -v wine >/dev/null 2>&1; then \
		for exe in build/mingw/test_*.exe; do echo "[wine] $$exe"; wine "$$exe" || exit 1; done; \
	elif command -v docker >/dev/null 2>&1; then \
		docker run --rm -v "$(CURDIR)/build/mingw:/work:ro" alpine:3.22 sh -c \
			'apk add --no-cache wine >/dev/null && WINEDEBUG=-all; export WINEDEBUG; for exe in /work/test_*.exe; do echo "[wine64-docker] $$exe"; wine64 "$$exe" || exit 1; done'; \
	else \
		echo "ERROR: wine64/wine/docker not found to execute MinGW .exe test suites" >&2; exit 1; \
	fi
	@rm -f build/mingw/* && rmdir build/mingw 2>/dev/null || true

clean:
	rm -f libsafepqc.a libsafepqc.so *.o *.obj *.a *.so *.dylib *.dll *.exe *.out *.gcda *.gcno *.gcov coverage.info
	@if [ -d build ]; then \
		find build -type f -exec rm -f {} +; \
		find build -depth -type d -exec rmdir {} + 2>/dev/null || true; \
	fi
