#################################################################################
# GLOBALS                                                                       #
#################################################################################

MODULE_NAME = aml
VENV_DIR = .venv

# Interpreter used only to create the virtual environment. Override if needed,
# e.g. `make create_environment SYSTEM_PYTHON=python3.12`.
SYSTEM_PYTHON ?= python3

PYTHON = $(VENV_DIR)/bin/python

# Optional dependency groups to install.
EXTRAS ?= dev

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Create the virtual environment
.PHONY: create_environment
create_environment: $(PYTHON)

$(PYTHON):
	$(SYSTEM_PYTHON) -m venv $(VENV_DIR)

## Install Python dependencies into the virtual environment
.PHONY: requirements
requirements: $(PYTHON)
	$(PYTHON) -m pip install -U pip
	$(PYTHON) -m pip install -e ".[$(EXTRAS)]"

## Delete all __pycache__ directories
.PHONY: clean
clean:
	find . -path ./$(VENV_DIR) -prune -o -type d -name __pycache__ -exec rm -rf {} +

## Lint using ruff
.PHONY: lint
lint:
	$(PYTHON) -m ruff format --check $(MODULE_NAME) tests notebooks
	$(PYTHON) -m ruff check $(MODULE_NAME) tests notebooks

## Format source code with ruff
.PHONY: format
format:
	$(PYTHON) -m ruff check --fix $(MODULE_NAME) tests notebooks
	$(PYTHON) -m ruff format $(MODULE_NAME) tests notebooks

## Run tests
.PHONY: test
test:
	$(PYTHON) -m pytest tests

## Sync and execute a paired notebook (NB=notebooks/<name>.py)
.PHONY: notebook
notebook:
	$(if $(NB),,$(error Set NB to a notebook or its paired script))
	$(PYTHON) -m jupytext --set-kernel python3 --sync --execute $(NB)

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

## Download the raw dataset into data/raw
.PHONY: data
data:
	$(PYTHON) -m $(MODULE_NAME).dataset

## Generate features
.PHONY: features
features:
	$(PYTHON) -m $(MODULE_NAME).features

## Train models
.PHONY: train
train:
	$(PYTHON) -m $(MODULE_NAME).modeling.train

## Run model inference
.PHONY: predict
predict:
	$(PYTHON) -m $(MODULE_NAME).modeling.predict

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

## Show available commands
.PHONY: help
help:
	@$(SYSTEM_PYTHON) -c "import re; [print(f'{t:<20}{d}') for d, t in re.findall(r'^## (.*)\n(?:\.PHONY: .*\n)?([\w-]+):', open('$(firstword $(MAKEFILE_LIST))').read(), re.M)]"
