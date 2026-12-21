#################################################################################
# GLOBALS                                                                       #
#################################################################################

MODULE_NAME = aml

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Create .venv (if missing) and install the locked dependencies
.PHONY: requirements
requirements:
	uv sync --locked

## Re-lock dependencies after editing pyproject.toml by hand
.PHONY: lock
lock:
	uv lock

## Delete all __pycache__ directories
.PHONY: clean
clean:
	uv run --no-project python -c "import pathlib, shutil; [shutil.rmtree(p) for p in list(pathlib.Path().rglob('__pycache__')) if '.venv' not in p.parts]"

## Lint using ruff
.PHONY: lint
lint:
	uv run ruff format --check $(MODULE_NAME) tests notebooks
	uv run ruff check $(MODULE_NAME) tests notebooks

## Format source code with ruff
.PHONY: format
format:
	uv run ruff check --fix $(MODULE_NAME) tests notebooks
	uv run ruff format $(MODULE_NAME) tests notebooks

## Run tests
.PHONY: test
test:
	uv run python -m pytest tests

## Sync and execute a paired notebook (NB=notebooks/<name>.py)
.PHONY: notebook
notebook:
	$(if $(NB),,$(error Set NB to a notebook or its paired script))
	uv run jupytext --set-kernel python3 --sync --execute $(NB)

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

## Prepare everything that the API and the dashboard need, from the download to the account state
.PHONY: setup
setup: data tables features train state

## Download the raw dataset into data/raw
.PHONY: data
data:
	uv run python -m $(MODULE_NAME).dataset

## Validate and clean the raw data into Parquet tables
.PHONY: tables
tables:
	uv run python -m $(MODULE_NAME).pipeline

## Compute the feature table
.PHONY: features
features:
	uv run python -m $(MODULE_NAME).features

## Train the model, set its threshold, and score the validation and test days
.PHONY: train
train:
	uv run python -m $(MODULE_NAME).modeling.train

## Save the account state for online scoring
.PHONY: state
state:
	uv run python -m $(MODULE_NAME).state

## Serve the scoring API with auto-reload
.PHONY: api
api:
	uv run uvicorn $(MODULE_NAME).api.main:app --reload --reload-dir $(MODULE_NAME)

## Serve the analyst dashboard
.PHONY: dashboard
dashboard:
	uv run streamlit run $(MODULE_NAME)/dashboard/app.py

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

## Show available commands
.PHONY: help
help:
	@uv run --no-project python -c "import re; [print(f'{t:<20}{d}') for d, t in re.findall(r'^## (.*)\n(?:\.PHONY: .*\n)?([\w-]+):', open('$(firstword $(MAKEFILE_LIST))').read(), re.M)]"
