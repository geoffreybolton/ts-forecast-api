from pathlib import Path

import app.persistence as P


def test_persistence_roundtrip(tmp_path, monkeypatch):
    """
    Models and metadata can be saved and loaded via the persistence layer.

    Uses a temporary BASE_DIR for saved models, saves a dummy model and its
    metadata, then loads them back and verifies they round-trip correctly.
    """
    # Use a temporary base dir so tests don't touch the real filesystem
    base = tmp_path / "saved_models"
    base.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(P, "BASE_DIR", base, raising=False)

    fitted = {"model": "dummy", "v": 1}
    meta = {"kind": "arima", "n_obs": 10}
    model_id = "unit-test-id-123"
    model_type = "arima"

    path = P.save_model(fitted, meta, model_id, model_type)
    assert Path(path).exists()

    loaded_model, loaded_meta = P.load_model(model_id, model_type)
    assert loaded_model == fitted
    assert loaded_meta.get("kind") == "arima"
