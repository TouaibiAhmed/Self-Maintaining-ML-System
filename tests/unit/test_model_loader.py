import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from app.core.model_loader import EXPECTED_FEATURE_COLUMNS, ModelStore, ModelStoreRef
from app.training.train import TrainConfig, train


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("model")
    result = train(
        TrainConfig(
            artifacts_dir=root / "artifacts",
            production_pool_path=root / "production_pool.csv",
            reference_path=root / "reference.parquet",
        ),
        log_to_mlflow=False,
    )
    return result["artifact_path"]


def _features() -> dict[str, object]:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }


class _ConstantProbabilityModel:
    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, frame) -> np.ndarray:
        return np.tile([1.0 - self.probability, self.probability], (len(frame), 1))


def test_concurrent_model_swaps_never_expose_partial_store(model_dir: Path) -> None:
    first = ModelStore(model_dir, model_version="first")
    second = ModelStore(model_dir, model_version="second")
    first.active_model = _ConstantProbabilityModel(0.25)
    second.active_model = _ConstantProbabilityModel(0.75)
    model_ref = ModelStoreRef(first)
    start = Event()

    def predict_repeatedly() -> list[tuple[str, float]]:
        start.wait()
        observed: list[tuple[str, float]] = []
        for _ in range(100):
            active = model_ref.get()
            assert active is not None
            observed.append((active.model_version, active.predict(_features())[1]))
        return observed

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = [executor.submit(predict_repeatedly) for _ in range(8)]
        start.set()
        for index in range(100):
            model_ref.swap(second if index % 2 == 0 else first)
        observations = [item for future in results for item in future.result()]

    assert len(observations) == 800
    assert all(
        (version, probability) in {("first", 0.25), ("second", 0.75)}
        for version, probability in observations
    )


def test_model_loads_and_predicts(model_dir: Path) -> None:
    store = ModelStore(model_dir)

    predicted_class, probability = store.predict(_features())

    assert store.active_model is not None
    assert store.model_version == model_dir.name
    assert predicted_class in {0, 1}
    assert 0.0 <= probability <= 1.0


def test_wrong_schema_is_refused(model_dir: Path, tmp_path: Path) -> None:
    invalid_dir = tmp_path / "invalid"
    invalid_dir.mkdir()
    (invalid_dir / "model.joblib").write_bytes((model_dir / "model.joblib").read_bytes())
    schema = json.loads((model_dir / "feature_schema.json").read_text(encoding="utf-8"))
    schema["columns"] = EXPECTED_FEATURE_COLUMNS[:-1]
    (invalid_dir / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")

    with pytest.raises(ValueError, match="feature schema"):
        ModelStore(invalid_dir)


def _copy_artifact(model_dir: Path, target: Path, metrics: dict | None) -> Path:
    target.mkdir()
    for name in ("model.joblib", "feature_schema.json"):
        (target / name).write_bytes((model_dir / name).read_bytes())
    if metrics is not None:
        (target / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return target


def test_threshold_comes_from_artifact_metrics(model_dir: Path) -> None:
    store = ModelStore(model_dir)
    expected = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))["threshold"]

    assert store.threshold == expected


@pytest.mark.parametrize("threshold", [0.01, 0.99])
def test_predicted_class_uses_artifact_threshold(
    model_dir: Path, tmp_path: Path, threshold: float
) -> None:
    store = ModelStore(_copy_artifact(model_dir, tmp_path / "copy", {"threshold": threshold}))

    predicted_class, probability = store.predict(_features())

    assert predicted_class == int(probability >= threshold)
    assert predicted_class == (1 if threshold == 0.01 else 0)


def test_missing_metrics_is_refused(model_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="metrics"):
        ModelStore(_copy_artifact(model_dir, tmp_path / "copy", None))


@pytest.mark.parametrize(
    "metrics", [{}, {"threshold": "0.5"}, {"threshold": 0}, {"threshold": 1.5}]
)
def test_invalid_threshold_is_refused(model_dir: Path, tmp_path: Path, metrics: dict) -> None:
    with pytest.raises(ValueError, match="threshold"):
        ModelStore(_copy_artifact(model_dir, tmp_path / "copy", metrics))
