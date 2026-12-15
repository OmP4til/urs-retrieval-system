"""
Serve one embedding model over HTTP, so another computer can use its GPU.

Run it on the machine that has the model (for example ``Qwen/Qwen3-Embedding-8B``). The
URS Response app does not use it yet: ``scripts/diagnose_embedding_models.py`` calls it to
compare that model with the one the app uses today.

Needs, on that machine: a CUDA build of PyTorch, ``sentence-transformers``, ``fastapi``,
``uvicorn`` and ``numpy`` (the repository's ``requirements.txt`` has the last four). Run it
from the repository folder, because it imports ``utils.embedding_model``.

    set EMBEDDING_SERVER_TOKEN=<a long random string>
    python run_embedding_server.py --host 0.0.0.0 --port 8001

The token is required and is read from the environment, not the command line, where other
users could see it. Callers send it as ``Authorization: Bearer <token>``. The server
refuses to start without one, because it accepts text from the network.

Endpoints:

``GET  /health``  Model name, device and vector size. No token, no text.
``POST /embed``   ``{"texts": [...], "prompt": "", "dimensions": null}`` returns
                  ``{"model", "dimensions", "embeddings"}``. ``prompt`` is put in front of every
                  text exactly as given (Qwen3 wants "Instruct: ...\\nQuery:" before a query and
                  nothing before a document). ``dimensions`` keeps the first N numbers of each
                  vector and normalises it again, which these models are trained to allow.
                  Vectors are always unit length.

The text of a request is never logged.
"""

import argparse
import hmac
import logging
import os
import sys
from typing import Any, Callable, List, Optional

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("embedding_server")

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-8B"
MIN_TOKEN_LENGTH = 16
MAX_TEXTS = 256           # per request
MAX_CHARS = 20_000        # per text
MIN_DIMENSIONS = 32       # the smallest size the Qwen3 embedding models support


class EmbedRequest(BaseModel):
    texts: List[str] = Field(min_length=1, max_length=MAX_TEXTS)
    prompt: str = Field(default="", max_length=2_000)
    dimensions: Optional[int] = Field(default=None, ge=MIN_DIMENSIONS)
    batch_size: int = Field(default=16, ge=1, le=MAX_TEXTS)


class EmbedResponse(BaseModel):
    model: str
    dimensions: int
    embeddings: List[List[float]]


Encoder = Callable[[List[str], int], Any]


def unit_length(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def create_app(encode: Encoder, model_name: str, dimensions: int, device: str, token: str) -> FastAPI:
    """
    ``encode(texts, batch_size)`` returns one vector per text. The model is behind it, so tests
    can pass a fake and this module never imports torch.
    """
    if len(token) < MIN_TOKEN_LENGTH:
        raise ValueError(f"The token must be at least {MIN_TOKEN_LENGTH} characters.")
    app = FastAPI(title="Embedding server", docs_url=None, redoc_url=None, openapi_url=None)

    def require_token(authorization: Optional[str] = Header(default=None)) -> None:
        supplied = authorization[len("Bearer "):] if authorization and authorization.startswith("Bearer ") else ""
        # compare_digest takes the same time however many leading characters match.
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            raise HTTPException(status_code=401, detail="Missing or wrong token.")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": model_name, "device": device, "dimensions": dimensions}

    @app.post("/embed", response_model=EmbedResponse, dependencies=[Depends(require_token)])
    def embed(request: EmbedRequest) -> EmbedResponse:
        if request.dimensions is not None and request.dimensions > dimensions:
            raise HTTPException(status_code=422, detail=f"This model's vectors have {dimensions} numbers.")
        if any(len(text) > MAX_CHARS for text in request.texts):
            raise HTTPException(status_code=413, detail=f"A text is longer than {MAX_CHARS} characters.")
        vectors = np.asarray(encode([request.prompt + text for text in request.texts], request.batch_size),
                             dtype=np.float32)
        if request.dimensions is not None:
            vectors = unit_length(vectors[:, :request.dimensions])
        return EmbedResponse(model=model_name, dimensions=int(vectors.shape[1]),
                             embeddings=np.round(vectors, 6).tolist())

    return app


def load_model(name: str, device: str, dtype: str, max_tokens: int):
    """The shared, locked model (see utils/embedding_model.py) and what it runs on."""
    import torch

    from utils.embedding_model import get_embedding_model, load_sentence_transformer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda was asked for, but this PyTorch cannot see a GPU. "
                 "Install the CUDA build of PyTorch, or pass --device cpu.")
    if dtype == "auto":
        if device == "cuda":
            dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        else:
            dtype = "float32"
    logger.info("Loading %s on %s as %s", name, device, dtype)
    model = get_embedding_model(
        name, loader=lambda n: load_sentence_transformer(
            n, device=device, dtype=dtype, left_padding=True, max_seq_length=max_tokens))
    return model, device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face name or a local folder")
    parser.add_argument("--host", default="127.0.0.1",
                        help="127.0.0.1 is this computer only; use its LAN address or 0.0.0.0 for others")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=1024, help="longer texts are cut here")
    args = parser.parse_args()

    token = os.environ.get("EMBEDDING_SERVER_TOKEN", "")
    if len(token) < MIN_TOKEN_LENGTH:
        sys.exit(f"Set EMBEDDING_SERVER_TOKEN to a random string of at least {MIN_TOKEN_LENGTH} characters.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model, device = load_model(args.model, args.device, args.dtype, args.max_tokens)

    def encode(texts: List[str], batch_size: int) -> Any:
        return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)

    dimensions = int(model.get_sentence_embedding_dimension())
    app = create_app(encode, args.model, dimensions, device, token)

    import uvicorn
    logger.info("Ready: http://%s:%s  (%s, %d-number vectors)", args.host, args.port, args.model, dimensions)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
