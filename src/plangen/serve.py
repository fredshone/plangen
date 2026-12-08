"""HTTP API over a `Predictor` (CPU, demo scale).

    PLANGEN_BUNDLE=path/to/bundle uvicorn plangen.serve:create_app --factory

Endpoints:
    GET  /health    liveness
    GET  /version   plangen and bundle versions
    GET  /schema    label schema and plan vocabularies
    POST /sample    {"labels": [{...}, ...] | {...}, "n": 1, "seed": null,
                     "format": "ndjson" | "parquet" | "json"}

ndjson and parquet responses are streamed: rows are sampled in chunks under
inference_mode and written as they are ready. Environment variables:
PLANGEN_BUNDLE (bundle directory), PLANGEN_MAX_SAMPLES (rows * n cap, default
1,000,000), PLANGEN_CHUNK_SIZE (plans per chunk, default 20,000).
"""

import io
import os
from collections.abc import Iterator
from typing import Any, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from plangen import __version__
from plangen.predictor import Predictor


def labels_model(predictor: Predictor) -> type[BaseModel]:
    """Pydantic model of one row of labels, from the bundle's label schema."""
    fields: dict[str, Any] = {}
    for name, spec in predictor.label_schema.items():
        unknown = spec.get("unknown")
        if spec["type"] == "continuous":
            annotation: Any = float
            description = f"trained on [{spec['min']}, {spec['max']}]"
        else:
            annotation = Literal[tuple(spec["categories"] + (unknown or []))]
            description = f"{spec['type']}: one of {spec['categories']}"
        if unknown is None:
            fields[name] = (annotation, Field(..., description=description))
        else:
            # unknown: null, omitted, or one of the unknown values
            description += f"; unknown if null or omitted (or one of {unknown})"
            fields[name] = (annotation | None, Field(None, description=description))
    return create_model("Labels", __config__=ConfigDict(extra="ignore"), **fields)


def create_app(
    bundle: str | None = None,
    max_samples: int | None = None,
    chunk_size: int | None = None,
) -> FastAPI:
    bundle = bundle or os.environ.get("PLANGEN_BUNDLE")
    if not bundle:
        raise RuntimeError("set PLANGEN_BUNDLE (or pass bundle) to a bundle directory")
    max_samples = max_samples or int(os.environ.get("PLANGEN_MAX_SAMPLES", 1_000_000))
    chunk_size = chunk_size or int(os.environ.get("PLANGEN_CHUNK_SIZE", 20_000))
    predictor = Predictor.load(bundle)
    Labels: Any = labels_model(predictor)  # built at runtime from the schema

    class SampleRequest(BaseModel):
        labels: list[Labels] | Labels
        n: int = Field(1, ge=1, description="plans per row of labels")
        seed: int | None = None
        format: Literal["ndjson", "parquet", "json"] = "ndjson"

    app = FastAPI(title="plangen", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/version")
    def version() -> dict[str, Any]:
        keys = ("format_version", "plangen_version", "created", "global_step")
        return {
            "plangen": __version__,
            "bundle": {k: predictor.metadata.get(k) for k in keys},
        }

    @app.get("/schema")
    def schema() -> dict[str, Any]:
        return {"labels": predictor.label_schema, "plan": predictor.vocabularies}

    @app.post("/sample", response_model=None)
    def sample(request: SampleRequest) -> StreamingResponse | dict[str, Any]:
        rows = request.labels if isinstance(request.labels, list) else [request.labels]
        if not rows:
            raise HTTPException(422, "labels must not be empty")
        total = len(rows) * request.n
        if total > max_samples:
            raise HTTPException(
                413, f"rows * n = {total} exceeds the limit of {max_samples}"
            )
        labels = pd.DataFrame([row.model_dump() for row in rows])
        chunks = _sample_chunks(
            predictor,
            labels,
            request.n,
            request.seed,
            rows_per_chunk=max(1, chunk_size // request.n),
        )
        if request.format == "json":
            return {"plans": pd.concat(list(chunks)).to_dict(orient="records")}
        if request.format == "ndjson":
            return StreamingResponse(_ndjson(chunks), media_type="application/x-ndjson")
        return StreamingResponse(
            _parquet(chunks),
            media_type="application/vnd.apache.parquet",
            headers={"Content-Disposition": 'attachment; filename="plans.parquet"'},
        )

    return app


def _sample_chunks(
    predictor: Predictor,
    labels: pd.DataFrame,
    n: int,
    seed: int | None,
    rows_per_chunk: int,
) -> Iterator[pd.DataFrame]:
    """Plans for consecutive chunks of label rows, with global pid/row ids."""
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    for start in range(0, len(labels), rows_per_chunk):
        chunk = labels.iloc[start : start + rows_per_chunk]
        plans = predictor.sample(chunk, n=n, generator=generator)
        plans["pid"] += start * n
        plans["row"] += start
        yield plans


def _ndjson(chunks: Iterator[pd.DataFrame]) -> Iterator[bytes]:
    for chunk in chunks:
        if len(chunk):  # an empty frame serialises to a blank line
            yield chunk.to_json(orient="records", lines=True).encode()


class _StreamSink(io.RawIOBase):
    """Write-only file that hands back bytes as they are written, while
    reporting the cumulative position (parquet offsets need it)."""

    def __init__(self) -> None:
        self._pending: list[bytes] = []
        self._position = 0

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        chunk = bytes(data)
        self._pending.append(chunk)
        self._position += len(chunk)
        return len(chunk)

    def tell(self) -> int:
        return self._position

    def drain(self) -> bytes:
        data, self._pending = b"".join(self._pending), []
        return data


def _parquet(chunks: Iterator[pd.DataFrame]) -> Iterator[bytes]:
    """Stream chunks as one parquet file, with the schema of the first chunk.

    TODO: once the plan table format is fixed, give an explicit schema (e.g.
    dictionary-encoded categorical columns) so every chunk is cast to it.
    """
    sink = _StreamSink()
    writer: pq.ParquetWriter | None = None
    try:
        for chunk in chunks:
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(sink, table.schema)
            writer.write_table(table.cast(writer.schema))
            yield sink.drain()
    finally:
        if writer is not None:
            writer.close()
    yield sink.drain()
