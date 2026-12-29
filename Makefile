# mandelbrot-screensaver
#
#   make          release build
#   make check    tests and compiler checks
#   make benchmark
#   make run      build and launch
#   make install  install to $(PREFIX)/bin and create a user config if absent

PREFIX           ?= /usr/local
CARGO            ?= cargo
CARGO_TARGET_DIR ?= build/rust
RUNFLAGS          ?=
BIN               := $(CARGO_TARGET_DIR)/release/mandelbrot-screensaver

export CARGO_TARGET_DIR

.PHONY: all benchmark check clean run install

all:
	$(CARGO) build --release
	@echo $(BIN)

benchmark:
	$(CARGO) bench --bench render

check:
	$(CARGO) test --all-features
	$(CARGO) check

clean:
	$(CARGO) clean

run: all
	$(BIN) $(RUNFLAGS)

install: all
	install -Dm755 $(BIN) $(DESTDIR)$(PREFIX)/bin/mandelbrot-screensaver
	@if [ -z "$(DESTDIR)" ] && [ "$$(id -u)" -ne 0 ]; then \
		config_home=""; \
		case "$${XDG_CONFIG_HOME}" in \
			/*) config_home="$${XDG_CONFIG_HOME}" ;; \
			*) case "$${HOME}" in /*) config_home="$${HOME}/.config" ;; esac ;; \
		esac; \
		if [ -n "$$config_home" ]; then \
			config_file="$$config_home/mandelbrot-screensaver/config.toml"; \
			if [ ! -e "$$config_file" ] && [ ! -L "$$config_file" ]; then \
				install -Dm644 config.example.toml "$$config_file"; \
			fi; \
		fi; \
	fi
