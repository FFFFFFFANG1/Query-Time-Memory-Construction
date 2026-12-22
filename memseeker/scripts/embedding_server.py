#!/usr/bin/env python3
"""Small OpenAI-compatible embedding server backed by SentenceTransformers."""

from __future__ import annotations

import argparse
import threading
import time
from typing import List, Union

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer


class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: str = "bge-m3"
    encoding_format: str = "float"


def create_app(
    model_path: str,
    served_model_name: str,
    batch_size: int,
    dtype: str = "float16",
) -> FastAPI:
    app = FastAPI(title="BGE-M3 embedding server")
    model = SentenceTransformer(model_path, device="cuda")
    if dtype == "float16":
        model.half()
    encode_lock = threading.Lock()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": served_model_name}

    @app.get("/v1/models")
    def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": served_model_name, "object": "model", "owned_by": "local"}],
        }

    @app.post("/v1/embeddings")
    def embeddings(request: EmbeddingRequest) -> dict:
        if request.model != served_model_name:
            raise HTTPException(status_code=404, detail=f"Unknown model: {request.model}")
        texts = [request.input] if isinstance(request.input, str) else request.input
        if not texts:
            raise HTTPException(status_code=400, detail="input must not be empty")
        if not all(isinstance(text, str) for text in texts):
            raise HTTPException(status_code=400, detail="Only string inputs are supported")

        started = time.time()
        with encode_lock:
            vectors = model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        prompt_tokens = sum(max(1, len(text.split())) for text in texts)
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": index, "embedding": vector.tolist()}
                for index, vector in enumerate(vectors)
            ],
            "model": served_model_name,
            "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
            "processing_time": round(time.time() - started, 6),
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--served-model-name", default="bge-m3")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.model_path, args.served_model_name, args.batch_size, args.dtype),
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
