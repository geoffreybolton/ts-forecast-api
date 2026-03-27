from __future__ import annotations
from pathlib import Path
from typing import Tuple, Any, Dict
import hashlib, json, os
import joblib

# Simple on-disk persistence for fitted models: one .joblib and one .meta.json
BASE_DIR = Path(__file__).resolve().parent / "saved_models"
BASE_DIR.mkdir(exist_ok=True)


def _safe_name(model_id: str, model_type: str) -> str:
    """
    Derive a filesystem-safe name from model_id and model_type.

    Uses a short SHA-256 hash to avoid path traversal and keep filenames
    stable without leaking the raw ID.
    """
    h = hashlib.sha256(f"{model_type}:{model_id}".encode("utf-8")).hexdigest()[
        :16]
    return f"{model_type}_{h}"


def _paths(model_id: str, model_type: str) -> Tuple[Path, Path]:
    """Return model and metadata paths under BASE_DIR for model id and type."""
    base = BASE_DIR / _safe_name(model_id, model_type)
    return base.with_suffix(".joblib"), base.with_suffix(".meta.json")


def save_model(fitted: Any, meta: Dict, model_id: str, model_type: str) -> str:
    """
    Persist a fitted model and its metadata to disk.

    Writes the model as a compressed .joblib file and the metadata as JSON.
    The model file is written to a temporary path and moved into place to
    avoid partial writes.
    """
    model_path, meta_path = _paths(model_id, model_type)
    tmp_path = model_path.with_suffix(".joblib.tmp")
    joblib.dump(fitted, tmp_path, compress=3)
    os.replace(tmp_path, model_path)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(
        f"[save_model] wrote {model_path.name} and {meta_path.name} in "
        f"{model_path.parent}")
    return str(model_path)


def load_model(model_id: str, model_type: str) -> Tuple[Any, Dict]:
    """
    Load a previously saved model and its metadata.

    Raises FileNotFoundError if no model exists for (model_id, model_type).
    Returns (fitted_model, meta_dict), where meta_dict may be empty if the
    metadata file is missing.
    """
    model_path, meta_path = _paths(model_id, model_type)
    if not model_path.exists():
        raise FileNotFoundError(
            f"No saved {model_type} model for id={model_id!r}")
    fitted = joblib.load(model_path)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return fitted, meta
