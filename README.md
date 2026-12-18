# Big Data: AML Transaction Monitoring

Notebooks, experiments, and model training for AML transaction monitoring on IBM's synthetic AMLworld dataset.

## Prerequisites

You need the following installed on your system:

- uv (Python 3.12+)
- GNU Make
- Docker
- Git

## Getting Started

```sh
make requirements   # creates .venv and installs the locked dependencies
make data           # downloads the public HI-Small dataset into data/raw
```

Run `make` with no arguments to list all available commands.

## Common Commands

| Command                   | Description                                                       |
| ------------------------- | ----------------------------------------------------------------- |
| `make requirements`       | Create `.venv` (if missing) and install dependencies              |
| `make lock`               | Update `uv.lock` after editing `pyproject.toml`                   |
| `make lint`               | Check formatting and lint errors with ruff                        |
| `make format`             | Auto-fix lint errors and format code with ruff                    |
| `make test`               | Run tests with pytest                                             |
| `make notebook NB=...`    | Sync a paired notebook and execute it to refresh outputs          |
| `make clean`              | Delete `__pycache__` directories                                  |
| `make data`               | Download the raw dataset (`aml/dataset.py`)                       |
| `make state`              | Save the account state for online scoring (`aml/state.py`)        |
| `make train`              | Train the model with the tuned settings (`aml/modeling/train.py`) |
| `make api`                | Serve the scoring API with auto-reload (`aml/api/main.py`)        |
| `make dashboard`          | Serve the analyst dashboard (`aml/dashboard/app.py`)              |

## Working on the Project

### Pipeline scripts

The scripts in `aml/` are small CLIs built with [Typer](https://typer.tiangolo.com/). Input and output paths have defaults but can be overridden:

```sh
uv run python -m aml.modeling.train --help
uv run python -m aml.modeling.train --model-path models/experiment-1.pkl
```

Use `loguru.logger` for logging and `tqdm` for progress bars. `aml/config.py` sets them up to work together.

### Scoring API

`make api` serves the scoring API on <http://127.0.0.1:8000>, with interactive documentation at <http://127.0.0.1:8000/docs>. It depends on the model written by `notebooks/5.0-db-ml-pipeline` and the account state saved by `make state`, so run both first.

`Dockerfile.api` packages the API with the files it reads:

```sh
docker build -f Dockerfile.api -t aml-api .
docker run --rm -p 8000:8000 aml-api
```

You may configure it using variables in `.env` (see `.env.example`):

- `AML_FAST_SCORING`: `1` scores with the LightGBM booster on NumPy, `0` with the full scikit-learn pipeline.

### Dashboard

`make dashboard` serves the analyst dashboard, named Headwater, on <http://localhost:8501>. It reads the transactions, features, scores, and model card written by notebooks 3.0 to 5.0, so run those first. Its Payment check and Scoring API pages also need the API started by `make api`.

Decisions on alerts are kept in memory and shared by everyone who has the app open, so a restart clears them. The Decisions page exports them as a CSV file.

`Dockerfile.dashboard` packages the dashboard with the files it reads:

```sh
docker build -f Dockerfile.dashboard -t aml-dashboard .
docker run --rm -p 8501:8501 aml-dashboard
```

`compose.yaml` runs the dashboard together with the API:

```sh
docker compose up --build
```

You may configure it using variables in `.env` (see `.env.example`):

- `AML_API_URL`: the address of the scoring API that the dashboard calls.
- `AML_API_PUBLIC_URL`: the address of the API as analysts' browsers see it. Defaults to `AML_API_URL`.

### Notebooks

- Name notebooks `<number>-<initials>-<description>.ipynb`, e.g., `1.0-db-initial-data-exploration.ipynb`.
- Notebooks are self-contained experiments. They use third-party libraries only and never import the `aml` package, so each one shows all of its code. Copy a small helper from an earlier notebook rather than importing it.
- Notebooks communicate through files: a later notebook reads the raw dataset or the files that earlier notebooks wrote to `data/interim`, `data/processed`, or `models`.
- Check results with `assert` cells, e.g., expected row counts after loading.
- Notebooks run with `notebooks/` as the working directory, so they reach project folders through relative paths such as `../data/raw`.

Start Jupyter with `uv run jupyter lab` (or `jupyter lab` from the activated venv), or select `.venv` as the kernel in your editor.

Each notebook is a pair kept in sync by [Jupytext](https://jupytext.readthedocs.io/): a `.py` script in the `py:percent` format (cells start with `# %%`) and an `.ipynb` file with outputs. To work on a notebook:

1. Edit the `.py` file. Edits made in Jupyter work too: Jupyter Lab saves both files when Jupytext is installed.
2. Sync and execute it to refresh the `.ipynb` and its outputs: `make notebook NB=notebooks/1.0-db-eda.py`
3. Commit both files. `git diff` and GitHub hide the `.ipynb` JSON, so review the `.py` diff.

To start a new notebook, create the `.py` file and run `make notebook` on it to create the `.ipynb`.

### Paths and configuration

- In the `aml` package, use the paths from `aml.config` (`RAW_DATA_DIR`, `MODELS_DIR`, etc.) instead of hardcoding them. They resolve relative to the project root.
- Put secrets and machine-specific settings in `.env`. Importing `aml` loads it into `os.environ`.
- When you add a new variable, also add it with a placeholder value to `.env.example`.

### Data and models

- Contents of `data/` and `models/` are not committed to Git. Only the folder structure is.
- Treat `data/raw` as read-only. Write transformed data to `data/interim` or `data/processed`.

### Dependencies

Add packages with uv, which updates `pyproject.toml` and `uv.lock` and installs them into `.venv`:

- `dependencies` for anything the `aml` package itself needs at runtime (`uv add`).
- `[project.optional-dependencies]` for the parts of the `aml` package that the Docker images install (`uv add --optional <name>`):
  - `api` for the scoring API.
  - `dashboard` for the analyst dashboard.
- `[dependency-groups]` for development only (`uv add --group <name>`):
  - `data` for downloading the raw dataset.
  - `notebooks` for Jupyter and notebook-only libraries.
  - `check` for linting and testing.
  - `dev` for the `api` and `dashboard` extras and every group above. uv installs it by default.

### Before committing

```sh
make format
make lint
make test
```

## Project Organization

The layout follows [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) (v2).

```txt
├── aml                <- Source code for use in this project.
│   ├── api            <- REST API serving model predictions (FastAPI).
│   ├── dashboard      <- Analyst-facing dashboard (Streamlit).
│   ├── modeling
│   │   ├── __init__.py
│   │   ├── predict.py <- Code to run model inference with trained models.
│   │   └── train.py   <- Code to train models.
│   ├── __init__.py    <- Makes aml a Python module.
│   ├── config.py      <- Store useful variables and configuration.
│   ├── dataset.py     <- Scripts to download or generate data.
│   ├── features.py    <- Code to create features for modeling.
│   └── state.py       <- Code to save the account state for online scoring.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
├── docs               <- Project documentation.
├── models             <- Trained and serialized models, model predictions, or model summaries.
├── notebooks          <- Jupyter notebooks paired with py:percent scripts (see above).
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting.
├── tests              <- Unit tests for the project code.
├── .env.example       <- Template for the local .env file.
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`.
├── pyproject.toml     <- Project metadata, dependencies, and tool configuration.
└── README.md
```
