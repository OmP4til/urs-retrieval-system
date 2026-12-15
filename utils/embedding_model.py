"""
One embedding model per process.

``intfloat/e5-large-v2`` is about 1.3 GB. The vector store and the semantic matcher
each used to construct their own copy, so a process that used both (a match worker)
held the model twice and paid the load time twice. Everything now
asks for it here, and gets the same object.

Two guarantees:

* **Loaded once.** However many threads ask at the same moment, the weights are read
  once; the rest wait for that load and receive the same model.
* **Safe to share.** A model object shared between callers is also shared between
  threads, and the fast tokenizers inside sentence-transformers fail with
  "Already borrowed" when two threads encode at once. Wrapping ``encode`` in a lock
  makes that impossible. Inference is serialised, which costs nothing in practice:
  these processes run one job at a time, and on a CPU two concurrent encodes would
  only fight over the same cores.

Importing this module is cheap. The heavy ``sentence_transformers`` import happens
inside the loader, on first use.
"""

import logging
import threading
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "intfloat/e5-large-v2"


class SharedEmbeddingModel:
    """A model that many callers and threads can use. Anything but ``encode`` passes straight through."""

    def __init__(self, model: Any, name: str):
        self._model = model
        self.name = name
        self._lock = threading.RLock()

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return self._model.encode(*args, **kwargs)

    def __getattr__(self, attribute: str) -> Any:
        # Only reached for names not defined above (e.g. get_sentence_embedding_dimension).
        return getattr(self._model, attribute)


def load_sentence_transformer(name: str, device: Optional[str] = None, dtype: Optional[str] = None,
                              left_padding: bool = False, max_seq_length: Optional[int] = None) -> Any:
    """
    Read the weights. With no options this is exactly ``SentenceTransformer(name)``.

    The options are for ``run_embedding_server.py``, which serves a large model from a GPU:
    ``device`` ("cuda" / "cpu"), ``dtype`` (a torch dtype name such as "bfloat16", to halve
    the memory of the weights), ``left_padding`` (the Qwen3 embedding models pool the last
    token, so their batches must be padded on the left) and ``max_seq_length`` (longer texts
    are cut). This is the only place allowed to construct the model.
    """
    from sentence_transformers import SentenceTransformer
    extra: Dict[str, Any] = {}
    if device:
        extra["device"] = device
    if dtype and dtype != "auto":
        extra["model_kwargs"] = {"torch_dtype": dtype}
    if left_padding:
        extra["tokenizer_kwargs"] = {"padding_side": "left"}
    model = SentenceTransformer(name, **extra)
    if max_seq_length:
        model.max_seq_length = max_seq_length
    return model


def _load_sentence_transformer(name: str) -> Any:
    return load_sentence_transformer(name)


_models: Dict[str, SharedEmbeddingModel] = {}
_registry_lock = threading.Lock()


def get_embedding_model(name: str = DEFAULT_MODEL_NAME,
                        loader: Optional[Callable[[str], Any]] = None) -> SharedEmbeddingModel:
    """
    The process's one model for ``name``, loading it on first use.

    ``loader`` exists for tests, which pass a fake instead of reading 1.3 GB of weights.
    """
    # Held for the whole load, not just the lookup: a second thread arriving mid-load
    # must wait for the first load to finish rather than start another.
    with _registry_lock:
        model = _models.get(name)
        if model is None:
            logger.info("Loading embedding model %s (once per process)", name)
            model = SharedEmbeddingModel((loader or _load_sentence_transformer)(name), name)
            _models[name] = model
        return model


def reset_embedding_models() -> None:
    """Forget every loaded model (tests only)."""
    with _registry_lock:
        _models.clear()
