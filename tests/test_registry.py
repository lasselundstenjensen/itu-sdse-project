"""Tests for the model registry: registration (training) and selection, promotion and
export (deployment).

MLflow is faked: FakeClient keeps registered versions, stages, aliases and tags in
memory, so the promotion logic runs for real without a tracking store.
"""

from datetime import UTC, datetime
import json
from types import SimpleNamespace

from mlflow.exceptions import MlflowException
import pandas as pd
import pytest

from vial_classifier import config
from vial_classifier.modeling import registry

MODEL = config.MODEL_NAME


class FakeVersion:
    """A registered model version; dict(version) works like MLflow's ModelVersion."""

    def __init__(self, version, run_id, stage="None", status="READY"):
        self.name = MODEL
        self.version = str(version)
        self.run_id = run_id
        self.current_stage = stage
        self.status = status
        self.source = f"runs:/{run_id}/{config.MODEL_ARTIFACT_PATH}"

    def __iter__(self):
        yield from {"version": self.version, "current_stage": self.current_stage}.items()


class FakeClient:
    """In-memory stand-in for MlflowClient."""

    def __init__(self, *versions, aliases=None, run_start_times=None):
        self.versions = {v.version: v for v in versions}
        self.aliases = dict(aliases or {})
        self.run_start_times = dict(run_start_times or {})
        self.tags = {}
        self.transitions = []

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise MlflowException(f"Registered model alias {alias} not found.")
        return self.versions[self.aliases[alias]]

    def search_model_versions(self, filter_string):
        return list(self.versions.values())

    def get_model_version(self, name, version):
        return self.versions[str(version)]

    def transition_model_version_stage(self, name, version, stage, archive_existing_versions):
        self.transitions.append((str(version), stage))
        if archive_existing_versions:
            for other in self.versions.values():
                if other.current_stage == stage:
                    other.current_stage = "Archived"
        self.versions[str(version)].current_stage = stage

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = str(version)

    def set_model_version_tag(self, name, version, key, value):
        self.tags.setdefault(str(version), {})[key] = value

    def get_run(self, run_id):
        return SimpleNamespace(info=SimpleNamespace(start_time=self.run_start_times[run_id]))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(registry.time, "sleep", lambda seconds: None)


def use_client(monkeypatch, client):
    """Make registry functions that create their own MlflowClient get `client`."""
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)
    return client


# --- registration (training) ---------------------------------------------------------


def test_wait_until_ready_returns_once_the_version_is_ready(monkeypatch):
    model_version = FakeVersion(1, "run-1", status="PENDING_REGISTRATION")
    client = use_client(monkeypatch, FakeClient(model_version))
    statuses = iter(["PENDING_REGISTRATION", "READY"])

    def get_model_version(name, version):
        model_version.status = next(statuses)
        return model_version

    monkeypatch.setattr(client, "get_model_version", get_model_version)

    assert registry.wait_until_ready(MODEL, "1") is True


def test_wait_until_ready_retries_after_registry_errors(monkeypatch):
    client = use_client(monkeypatch, FakeClient(FakeVersion(1, "run-1")))
    answers = iter([MlflowException("not yet"), client.versions["1"]])

    def get_model_version(name, version):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(client, "get_model_version", get_model_version)

    assert registry.wait_until_ready(MODEL, "1") is True


def test_wait_until_ready_gives_up_after_max_attempts(monkeypatch):
    use_client(monkeypatch, FakeClient(FakeVersion(1, "run-1", status="PENDING_REGISTRATION")))

    assert registry.wait_until_ready(MODEL, "1", max_attempts=3) is False


def test_register_model_moves_the_run_to_staging_with_the_best_alias(monkeypatch):
    client = use_client(monkeypatch, FakeClient(FakeVersion(3, "old-run", stage="Staging")))
    registered = []

    def register_model(model_uri, name):
        registered.append((model_uri, name))
        client.versions["4"] = FakeVersion(4, "new-run")
        return client.versions["4"]

    monkeypatch.setattr(registry, "_setup_mlflow_tracking", lambda: None)
    monkeypatch.setattr(registry.mlflow, "register_model", register_model)
    monkeypatch.setattr(registry, "wait_until_ready", lambda name, version: True)

    version = registry.register_model("new-run")

    assert version == 4
    assert registered == [(f"runs:/new-run/{config.MODEL_ARTIFACT_PATH}", MODEL)]
    assert client.versions["4"].current_stage == "Staging"
    assert client.versions["3"].current_stage == "Archived"  # archive_existing_versions
    assert client.aliases["best"] == "4"
    assert client.tags["4"] == {"deployed_to": "staging", "task": "classification"}


# --- choosing the model to promote --------------------------------------------------------


def test_best_run_is_the_one_with_the_highest_test_f1(monkeypatch):
    searches = []
    runs = pd.DataFrame(
        {"run_id": ["best", "second"], "metrics.test_f1_score": [0.9, 0.8]},
    )
    monkeypatch.setattr(
        registry.mlflow,
        "get_experiment_by_name",
        lambda name: SimpleNamespace(experiment_id="7"),
    )
    monkeypatch.setattr(
        registry.mlflow, "search_runs", lambda **kwargs: searches.append(kwargs) or runs
    )

    best = registry.get_best_run()

    assert best["run_id"] == "best"
    assert searches == [
        {
            "experiment_ids": ["7"],
            "order_by": ["metrics.test_f1_score DESC"],
            "max_results": 1,
        }
    ]


def test_best_run_needs_the_experiment(monkeypatch):
    monkeypatch.setattr(registry.mlflow, "get_experiment_by_name", lambda name: None)

    with pytest.raises(RuntimeError, match="run training first"):
        registry.get_best_run()


def test_model_results_are_read_from_the_training_output(tmp_path):
    results = {"f1_score": 0.88, "classification_report": {"1.0": {"recall": 1.0}}}
    path = tmp_path / "model_results.json"
    path.write_text(json.dumps(results))

    assert registry.load_model_results(path) == results


def test_production_model_is_found_by_alias():
    client = FakeClient(FakeVersion(2, "run-2"), aliases={"Production": "2"})

    assert registry.get_production_model(client) == (f"models:/{MODEL}@Production", "2", "run-2")


def test_production_model_is_found_by_stage_without_an_alias():
    client = FakeClient(FakeVersion(1, "run-1"), FakeVersion(2, "run-2", stage="Production"))

    assert registry.get_production_model(client) == (f"models:/{MODEL}/2", "2", "run-2")


def test_no_production_model_gives_nones():
    client = FakeClient(FakeVersion(1, "run-1", stage="Staging"))

    assert registry.get_production_model(client) == (None, None, None)


def test_registry_failures_other_than_a_missing_alias_are_raised():
    class BrokenClient(FakeClient):
        def get_model_version_by_alias(self, name, alias):
            raise OSError("database is locked")

    with pytest.raises(OSError, match="locked"):
        registry.get_production_model(BrokenClient())


@pytest.fixture
def production_f1(monkeypatch):
    """Set the metrics of the Production run that select_run_to_promote reads."""

    def set_metrics(**metrics):
        monkeypatch.setattr(
            registry.mlflow,
            "get_run",
            lambda run_id: SimpleNamespace(data=SimpleNamespace(metrics=metrics)),
        )

    return set_metrics


def test_trained_model_is_promoted_when_nothing_is_in_production():
    best = {"run_id": "new", "metrics.test_f1_score": 0.5}

    assert registry.select_run_to_promote(best, prod_model_run_id=None) == "new"


@pytest.mark.parametrize(
    ("new_f1", "prod_f1", "winner"),
    [(0.9, 0.8, "new"), (0.88, 0.88, None), (0.7, 0.8, None)],
    ids=["better", "equal-keeps-production", "worse"],
)
def test_trained_model_is_promoted_only_if_strictly_better(production_f1, new_f1, prod_f1, winner):
    production_f1(test_f1_score=prod_f1)
    best = {"run_id": "new", "metrics.test_f1_score": new_f1}

    assert registry.select_run_to_promote(best, prod_model_run_id="prod") == winner


def test_older_runs_without_test_f1_are_compared_by_f1_score(production_f1):
    production_f1(f1_score=0.8)
    best = {"run_id": "new", "metrics.f1_score": 0.9}

    assert registry.select_run_to_promote(best, prod_model_run_id="prod") == "new"


# --- promotion ----------------------------------------------------------------------------


def test_wait_for_deployment_returns_once_the_stage_is_reached():
    client = FakeClient(FakeVersion(1, "run-1", stage="Staging"))

    assert registry.wait_for_deployment(client, MODEL, "1", "Staging") is True


def test_wait_for_deployment_raises_if_the_stage_is_never_reached():
    client = FakeClient(FakeVersion(1, "run-1", stage="None"))

    with pytest.raises(TimeoutError, match="did not reach Production"):
        registry.wait_for_deployment(client, MODEL, "1", "Production", max_attempts=3)


def test_promotion_moves_a_staged_version_to_production():
    client = FakeClient(
        FakeVersion(1, "old", stage="Production"),
        FakeVersion(2, "new", stage="Staging"),
        aliases={"Production": "1"},
    )

    version = registry.promote_model(client, "new")

    assert version == "2"
    assert client.transitions == [("2", "Production")]
    assert client.versions["2"].current_stage == "Production"
    assert client.versions["1"].current_stage == "Archived"
    assert client.aliases["Production"] == "2"
    assert client.tags["2"] == {"deployed_to": "production"}


def test_promotion_always_goes_through_staging():
    client = FakeClient(FakeVersion(5, "new", stage="Archived"))

    registry.promote_model(client, "new")

    assert client.transitions == [("5", "Staging"), ("5", "Production")]


def test_promotion_registers_a_run_that_was_not_registered(monkeypatch):
    client = FakeClient(FakeVersion(1, "other"))
    registered = []

    def register_model(model_uri, name):
        registered.append(model_uri)
        client.versions["2"] = FakeVersion(2, "unregistered")
        return client.versions["2"]

    monkeypatch.setattr(registry.mlflow, "register_model", register_model)

    assert registry.promote_model(client, "unregistered") == "2"
    assert registered == [f"runs:/unregistered/{config.MODEL_ARTIFACT_PATH}"]
    assert client.aliases["Production"] == "2"


# --- which model to export -------------------------------------------------------------------


def test_exported_model_is_the_production_alias():
    client = FakeClient(
        FakeVersion(1, "run-1"), FakeVersion(2, "run-2"), aliases={"Production": "1"}
    )

    uri, description = registry.resolve_model_uri(client)

    assert uri == client.versions["1"].source
    assert "Production alias" in description


def test_without_production_the_newest_version_is_exported():
    # Compared as numbers: version 10 is newer than version 9
    client = FakeClient(FakeVersion(9, "run-9"), FakeVersion(10, "run-10"))

    uri, description = registry.resolve_model_uri(client)

    assert uri == client.versions["10"].source
    assert "newest registered" in description


def test_without_registered_models_the_latest_run_is_exported(monkeypatch):
    monkeypatch.setattr(
        registry.mlflow, "search_runs", lambda **kwargs: pd.DataFrame({"run_id": ["latest"]})
    )

    uri, _ = registry.resolve_model_uri(FakeClient())

    assert uri == f"runs:/latest/{config.MODEL_ARTIFACT_PATH}"


def test_nothing_to_export_raises(monkeypatch):
    monkeypatch.setattr(registry.mlflow, "search_runs", lambda **kwargs: pd.DataFrame())

    with pytest.raises(RuntimeError, match="nothing to export"):
        registry.resolve_model_uri(FakeClient())


# --- export --------------------------------------------------------------------------------


@pytest.fixture
def downloads(monkeypatch):
    """Fake the artifact download: writes an MLmodel file and records the URI."""
    uris = []

    def download_artifacts(artifact_uri, dst_path):
        uris.append(artifact_uri)
        model_dir = registry.Path(dst_path) / config.MODEL_ARTIFACT_PATH
        model_dir.mkdir()
        (model_dir / "MLmodel").write_text(f"source: {artifact_uri}\n")
        return str(model_dir)

    monkeypatch.setattr(registry.mlflow.artifacts, "download_artifacts", download_artifacts)
    return uris


def test_export_replaces_the_model_and_writes_the_production_version(tmp_path, downloads):
    export_dir = tmp_path / "models" / "model"
    export_dir.mkdir(parents=True)
    (export_dir / "stale.txt").write_text("from an older export")
    start_ms = 1764522000000
    client = FakeClient(
        FakeVersion(3, "run-3"), aliases={"Production": "3"}, run_start_times={"run-3": start_ms}
    )

    version_info = registry.export_model(client, export_dir=export_dir)

    assert downloads == [client.versions["3"].source]
    assert (export_dir / "MLmodel").is_file()
    assert not (export_dir / "stale.txt").exists()
    expected = {
        "model_version": "3",
        "trained_at": datetime.fromtimestamp(start_ms / 1000, tz=UTC).isoformat(),
    }
    assert version_info == expected
    assert json.loads((export_dir / "version.json").read_text()) == expected
    assert [p.name for p in export_dir.parent.iterdir()] == ["model"]  # temp dir removed


def test_export_without_production_uses_the_fallback_version(tmp_path, downloads):
    export_dir = tmp_path / "model"
    client = FakeClient(FakeVersion(1, "run-1"))

    version_info = registry.export_model(client, export_dir=export_dir, fallback_version="1")

    assert version_info == {"model_version": "1", "trained_at": None}
    assert json.loads((export_dir / "version.json").read_text()) == version_info


# --- main: select, promote, export -----------------------------------------------------------


@pytest.fixture
def deployment_steps(monkeypatch):
    """Replace every step main() calls and record what it was called with."""
    from vial_classifier.modeling import train

    calls = {}
    client = FakeClient()
    monkeypatch.setattr(train, "setup_mlflow_tracking", lambda name: calls.update(setup=name))
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)
    monkeypatch.setattr(registry, "get_best_run", lambda: {"run_id": "new"})
    monkeypatch.setattr(registry, "load_model_results", dict)
    monkeypatch.setattr(registry, "get_production_model", lambda c: ("uri", "1", "prod-run"))
    monkeypatch.setattr(
        registry,
        "promote_model",
        lambda c, run_id: calls.update(promoted=run_id) or "2",
    )
    monkeypatch.setattr(
        registry,
        "export_model",
        lambda c, export_dir, fallback_version: calls.update(
            export_dir=export_dir, fallback_version=fallback_version
        ),
    )
    return calls


def test_main_promotes_a_better_model_and_exports_it(monkeypatch, deployment_steps, tmp_path):
    monkeypatch.setattr(registry, "select_run_to_promote", lambda best, prod_run: "new")

    registry.main(export_dir=tmp_path)

    assert deployment_steps == {
        "setup": config.EXPERIMENT_NAME,
        "promoted": "new",
        "export_dir": tmp_path,
        "fallback_version": "2",
    }


def test_main_keeps_production_without_promoting(monkeypatch, deployment_steps, tmp_path):
    # The notebook still called promote_model here and crashed on runs:/None/...
    monkeypatch.setattr(registry, "select_run_to_promote", lambda best, prod_run: None)

    registry.main(export_dir=tmp_path)

    assert "promoted" not in deployment_steps
    assert deployment_steps["fallback_version"] == "1"
