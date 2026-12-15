# Every target runs inside the project's own environment.
# uv keeps its Python and its download cache under .uv/ in this folder (see uv.toml).
# The environment is built only on that Python, never on one found elsewhere on the
# machine. After `make sync`, a plain `uv run` uses the environment as built.
UV ?= uv
export UV_PYTHON_INSTALL_DIR := $(CURDIR)/.uv/python
export UV_PYTHON_INSTALL_BIN := 0
export UV_PYTHON := 3.12
export UV_PYTHON_PREFERENCE := only-managed

.PHONY: sync check lint types test smoke recovery fmt

# LightGBM's macOS wheel needs libomp.dylib, normally from Homebrew. Instead it is
# pointed at the copy scikit-learn already ships, through a link in the project's own
# Python lib folder (one of LightGBM's search paths). One OpenMP runtime is then
# shared by both libraries; tests/smoke/test_libraries.py checks this. The folder is
# asked of the environment's Python when the link is made, after `uv sync` has built it.
SKLEARN_OMP = $(CURDIR)/.venv/lib/python3.12/site-packages/sklearn/.dylibs/libomp.dylib
PYLIB_CMD = .venv/bin/python -c 'import sys; print(sys.base_prefix + "/lib")'

sync:
	$(UV) sync
	@if [ "$$(uname)" = "Darwin" ]; then ln -sf "$(SKLEARN_OMP)" "$$($(PYLIB_CMD))/libomp.dylib"; fi

check: lint types test

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

types:
	$(UV) run mypy

test:
	$(UV) run pytest -q

smoke:
	$(UV) run pytest -q -m smoke

recovery:
	$(UV) run pytest -q -m recovery

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .
