CXX ?= c++
PYTHON ?= python3
CXXFLAGS ?= -O2
CHECK_FLAGS = -std=c++20 -Iinclude -Wall -Wextra -Werror -pedantic
SOURCES := $(wildcard tests/*_test.cpp)
HEADERS := $(wildcard include/cloudsllm/*.hpp)
TESTS := $(patsubst tests/%.cpp,build/%,$(SOURCES))

.PHONY: test test-python test-cpp sanitize
test: test-python test-cpp

test-python:
	$(PYTHON) -B -m unittest discover -s tests -v

build/%_test: tests/%_test.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CHECK_FLAGS) $(CXXFLAGS) $< -o $@

test-cpp: $(TESTS)
	@set -e; for test in $(TESTS); do echo "Running $$test"; "$$test"; done

sanitize:
	@mkdir -p build/sanitize
	@set -e; for src in $(SOURCES); do \
		bin=build/sanitize/$$(basename "$$src" .cpp); echo "Checking $$src"; \
		$(CXX) $(CHECK_FLAGS) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all "$$src" -o "$$bin"; \
		"$$bin"; \
	done
