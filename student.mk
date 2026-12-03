# Editable build settings. Uncomment or add assignments below.
# Standard options: CC, CPPFLAGS, CFLAGS, LDFLAGS, LDLIBS.
# Use += to extend defaults, or = to replace them.
CFLAGS += -O3 -ffp-contract=off -fno-math-errno

ifeq ($(shell uname -m),x86_64)
CFLAGS += -march=sapphirerapids
endif
# CPPFLAGS += -DMY_OPTION=1
# LDFLAGS += -L/path/to/libraries
# LDLIBS += -lmy_library
# Command-line assignments take precedence, e.g. make CFLAGS="-O2 -Wall".
