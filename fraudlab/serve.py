"""HTTP API around fraudlab.scorer.

    uvicorn fraudlab.serve:app --port 8000
    curl -X POST localhost:8000/score -H 'content-type: application/json' \\
         -d @examples/transaction.json
"""

from __future__ import annotations

import os

from fastapi import FastAPI
from pydantic import BaseModel, Field, create_model

from .scorer import MODEL_DIR, Scorer

_fields = {f"V{i}": (float, ...) for i in range(1, 29)}
_fields["Amount"] = (float, Field(..., ge=0))
_fields["Time"] = (float, Field(..., ge=0, description="seconds since the start of the recording"))
Transaction = create_model("Transaction", **_fields)


class Batch(BaseModel):
    transactions: list[Transaction]
    admin_cost: float | None = Field(None, gt=0, description="EUR per review; defaults to the training value")


app = FastAPI(title="fraudlab scorer", version="1.0.0")
_scorer: Scorer | None = None


def scorer() -> Scorer:
    global _scorer
    if _scorer is None:
        _scorer = Scorer(os.environ.get("FRAUDLAB_MODEL", MODEL_DIR))
    return _scorer


@app.get("/health")
def health():
    s = scorer()
    return {"status": "ok", "trees": s.meta["n_trees"], "admin_cost": s.meta["c_admin"]}


@app.post("/score")
def score(batch: Batch):
    rows = [t.model_dump() for t in batch.transactions]
    return {"results": scorer().score(rows, c_admin=batch.admin_cost)}
