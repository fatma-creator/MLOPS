import mlflow
import pytest


@pytest.fixture(autouse=True)
def isolated_mlflow(tmp_path):
    """Les tests loguent dans une base temporaire, pas dans mlflow.db."""
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow_test.db")
    mlflow.set_experiment("tests")
    yield
