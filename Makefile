# NOTE: Used on linux, limited support outside of Linux
#
# A simple makefile to install the environments and run the tests.

.PHONY: help install install-vla install-vla-full install-train test check-robot check-jetson check-vla check-chain check-motion check format

help:
	@echo "Makefile Go2 VLA Navigation"
	@echo "* install          to install the robot env (deploy/.venv)"
	@echo "* install-vla      to install the VLA env (vla/.venv) with the edge model"
	@echo "* install-vla-full to also download the full 7B model (~16 GB)"
	@echo "* install-train    to install the Isaac Lab training env (.venv)"
	@echo "* test             to run the tests without hardware"
	@echo "* check-robot      to test the robot connection and front camera"
	@echo "* check-jetson     to test the Jetson and depth camera"
	@echo "* check-vla        to test the VLA edge model"
	@echo "* check-chain      to test camera, VLA and bridge in a dry run"
	@echo "* check-motion     to test velocity commands, moves the robot"
	@echo "* check            to check the test code for issues"
	@echo "* format           to format the test code with ruff"

PYTHON ?= deploy/.venv/bin/python
PYTEST ?= $(PYTHON) -m pytest
VLA_PYTHON ?= vla/.venv/bin/python
RUFF ?= $(PYTHON) -m ruff

install:
	./scripts/install_deploy.sh

install-vla:
	./scripts/install_vla.sh

install-vla-full:
	./scripts/install_vla.sh --full

install-train:
	./scripts/install_isaaclab.sh

test:
	$(PYTEST) -v test

check-robot:
	$(PYTEST) -v test -m robot --robot

check-jetson:
	$(PYTEST) -v test -m jetson --jetson

check-vla:
	$(VLA_PYTHON) -m pytest -v test/vla -m vla --vla

check-chain:
	$(PYTEST) -v test -m chain --chain

# -s is needed for the confirmation prompt
check-motion:
	$(PYTEST) -v -x -s test -m motion --motion

check:
	$(RUFF) format --check test
	$(RUFF) check test

format:
	$(RUFF) format test
	$(RUFF) check --fix test
