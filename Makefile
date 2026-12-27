CXX      ?= c++
UNAME_S  := $(shell uname -s)
UNAME_M  := $(shell uname -m)

ARCH_FLAGS :=
ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    ARCH_FLAGS := -mcpu=native
  endif
else
  ifeq ($(UNAME_M),x86_64)
    ARCH_FLAGS := -march=native
  endif
endif

CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -pthread $(ARCH_FLAGS) -Wall -Wextra -Wno-unused-parameter

TARGET   := build/scroll_logismos
SRC      := src/scroll_logismos.cpp

.PHONY: all clean test

all: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

test: $(TARGET)
	python3 tests/smoke_test.py --bin $(TARGET)

clean:
	rm -rf build
