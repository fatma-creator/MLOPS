"""Tests unitaires de model_pipeline.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_pipeline import (  # noqa: E402
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


@pytest.fixture
def sample_csv(tmp_path):
    """Crée un petit CSV de test (200 lignes, cible binaire 'income')."""
    rng = np.random.default_rng(0)
    n_rows = 200
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 70, n_rows),
            "hours": rng.integers(10, 60, n_rows),
            "sex": rng.choice(["M", "F"], n_rows),
            "income": rng.integers(0, 2, n_rows),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_prepare_data_shapes(sample_csv):
    X_train, X_test, y_train, y_test = prepare_data(sample_csv, "income")
    assert X_train.shape == (160, 3)
    assert X_test.shape == (40, 3)
    assert len(y_train) == 160
    assert len(y_test) == 40


def test_train_and_evaluate(sample_csv):
    X_train, X_test, y_train, y_test = prepare_data(sample_csv, "income")
    model = train_model(X_train, y_train)
    acc, f1 = evaluate_model(model, X_test, y_test)
    assert 0.0 <= acc <= 1.0
    assert 0.0 <= f1 <= 1.0


def test_save_and_load_model(sample_csv, tmp_path):
    X_train, X_test, y_train, _ = prepare_data(sample_csv, "income")
    model = train_model(X_train, y_train)
    path = str(tmp_path / "model.joblib")
    save_model(model, path)
    loaded = load_model(path)
    assert (model.predict(X_test) == loaded.predict(X_test)).all()
