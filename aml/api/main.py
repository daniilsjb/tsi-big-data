"""Scoring API of the alert triage system."""

from contextlib import asynccontextmanager
from datetime import timedelta
import os

from fastapi import FastAPI, HTTPException, Request

from aml.api.schemas import BatchIn, BatchOut, ExplanationOut, HealthOut, ScoreOut, TransactionIn
from aml.features import EPOCH
from aml.modeling.predict import RawTransaction, Scorer


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and the account histories once, when the service starts."""
    app.state.scorer = Scorer.load(fast=os.environ.get("AML_FAST_SCORING", "1") == "1")
    yield


app = FastAPI(
    title="AML alert triage",
    description="Scores transactions for money laundering as they arrive.",
    version="1.0.0",
    lifespan=lifespan,
)


def scorer(request: Request) -> Scorer:
    return request.app.state.scorer


def to_raw(transaction: TransactionIn) -> RawTransaction:
    return RawTransaction(**transaction.model_dump())


@app.get("/health")
def health(request: Request) -> HealthOut:
    """Report that the service is up, with its alert threshold, account count, and clock."""
    service = scorer(request)
    minute = service.state.minute
    clock = None if minute is None else EPOCH + timedelta(minutes=minute)

    return HealthOut(status="ok", threshold=service.threshold, accounts=len(service.state.accounts), clock=clock)


@app.post("/score")
def score(transaction: TransactionIn, request: Request) -> ScoreOut:
    """Score one transaction and add it to the account histories."""
    try:
        [(value, alert)] = scorer(request).score([to_raw(transaction)])
    except ValueError as error:  # Before the clock, or more than 24 hours after it
        raise HTTPException(status_code=409, detail=str(error)) from error

    return ScoreOut(score=value, alert=alert)


@app.post("/score/batch")
def score_batch(batch: BatchIn, request: Request) -> BatchOut:
    """Score transactions in time order and add them to the account histories."""
    service = scorer(request)

    try:
        results = service.score([to_raw(t) for t in batch.transactions])
    except ValueError as error:  # Out of time order, or more than 24 hours after the clock
        raise HTTPException(status_code=409, detail=str(error)) from error

    return BatchOut(
        threshold=service.threshold,
        results=[ScoreOut(score=value, alert=alert) for value, alert in results],
    )


@app.post("/explain")
def explain(transaction: TransactionIn, request: Request) -> ExplanationOut:
    """Score one transaction without recording it, with each feature's contribution."""
    service = scorer(request)

    try:
        value, alert, contributions = service.explain(to_raw(transaction))
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    return ExplanationOut(score=value, alert=alert, threshold=service.threshold, contributions=contributions)
