# Alert Triage for Anti-Money Laundering

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/p7-dashboard-queue-dark.png">
  <img alt="An analyst's queue in Headwater, with the riskiest alert open" src="reports/figures/p7-dashboard-queue.png">
</picture>

This repository contains an alert triage system for anti-money laundering: a data pipeline, a machine learning model, a scoring API, and a dashboard for the analysts. It is built on [AMLworld](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), a public dataset of simulated payments from IBM. The work was done for the Big Data course of the master's program in Data Analytics and Artificial Intelligence at Transport and Telecommunication Institute.

## Problem

Banks must investigate suspicious payments, but laundering is rare and every alert takes an analyst's time. Assuming a team of 40 analysts who can review 1,000 alerts a day, this project asks which payments they should review to find as much laundering as possible.

## How It Works

1. **Data pipeline.** DuckDB validates the raw files, converts all amounts to US dollars, and writes one Parquet folder per day. It has processed up to 180 million payments with less than 3 GB of memory.
2. **Features.** A single payment says little, so 15 of the 23 features describe the history of its two accounts, e.g., how often the sender has paid this receiver before and how long ago each account appeared.
3. **Model.** LightGBM learns from four days of payments, and the next day tunes its settings. A payment becomes an alert above a score that leaves 10% of the analysts' capacity free for busier days.
4. **Scoring API.** A FastAPI service scores each payment as it arrives and keeps the account histories up to date in memory. It also explains any score and accepts batches of payments for busy periods.
5. **Dashboard.** A Streamlit app gives each analyst a queue of up to 25 alerts, with what stands out, where the money moved, and why the model flagged each one. Managers can see what other team sizes would find.

## Getting Started

You need Git, GNU Make, and [uv](https://docs.astral.sh/uv/) (Python 3.12). The data take about 1 GB of disk space.

The data and the model are not part of the repository, so build them first:

```sh
make requirements   # install the dependencies
make setup          # download and clean the data, compute the features, and train the model
```

Then start the API and the dashboard in two terminals:

```sh
make api         # http://localhost:8000 (SwaggerAPI at /docs)
make dashboard   # http://localhost:8501
```

With Docker, one command starts both:

```sh
docker compose up --build
```

Settings such as the address of the API are explained in [`.env.example`](.env.example).

Run `make help` to view all available commands.

### Scoring a Payment

The following request asks for the score of a payment and the reasons behind it:

```sh
curl http://localhost:8000/explain -H "Content-Type: application/json" -d '{
  "timestamp": "2022-09-10T15:05:00",
  "from_bank": "0223", "from_account": "811EDA940",
  "to_bank": "0048308", "to_account": "811E3C9F0",
  "amount_paid": 53121.40, "payment_currency": "Saudi Riyal",
  "amount_received": 53121.40, "receiving_currency": "Saudi Riyal",
  "payment_format": "ACH"
}'
```

The `/score` and `/score/batch` endpoints also add the payments to the account histories.

## Notebooks

The analysis is in the notebooks. Later notebooks depend on previous ones, so they should be run in order.

| Notebook                                                              | Question                                                      |
| --------------------------------------------------------------------- | ------------------------------------------------------------- |
| [1.0 Exploration](notebooks/1.0-db-eda.ipynb)                         | What does laundering look like in the data?                   |
| [2.0 Data value chain](notebooks/2.0-db-data-value-chain.ipynb)       | How far does a simple risk table get?                         |
| [3.0 Data pipeline](notebooks/3.0-db-data-pipeline.ipynb)             | Can the data be prepared reliably and at a larger scale?      |
| [4.0 Feature engineering](notebooks/4.0-db-feature-engineering.ipynb) | Which features help to find laundering?                       |
| [5.0 ML pipeline](notebooks/5.0-db-ml-pipeline.ipynb)                 | How well does the tuned model work on new days?               |
| [6.0 Deployment](notebooks/6.0-db-deployment.ipynb)                   | Does the API give the same scores, and how fast is it?        |
| [7.0 Error analysis](notebooks/7.0-db-error-analysis.ipynb)           | What does the model miss, and whom does it flag wrongly?      |
| [8.0 Model comparison](notebooks/8.0-db-model-comparison.ipynb)       | Would XGBoost do better?                                      |
| [9.0 Feature removal](notebooks/9.0-db-feature-removal.ipynb)         | Does the model need the currencies and the drifting features? |

## Data

AMLworld was published by Altman et al. in [Realistic Synthetic Financial Transactions for Anti-Money Laundering Models](https://arxiv.org/abs/2306.16424) (NeurIPS 2023). This project uses its HI-Small variant, which has 5.08 million payments from September 2022.

## License

The repository is under the MIT License; the embedded fonts keep the SIL Open Font License; the dataset is shared by the authors under the [Community Data License Agreement - Sharing 1.0](https://cdla.dev/sharing-1-0/).
