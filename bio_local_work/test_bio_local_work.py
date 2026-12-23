"""Contracts for the local TabBench-Bio evaluation workspace (no checkpoint or GPU needed)."""

from __future__ import annotations

import json
import multiprocessing
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bio_local_work import register as reg  # noqa: E402
from bio_local_work import run_tabldm_local as script  # noqa: E402


class _FakeEstimator:
    instances: list = []

    def __init__(
        self,
        model_path=None,
        *,
        device=None,
        enhance="binary,multiclass",
        enhance_options=None,
        n_estimators=None,
    ):
        self.model_path = model_path
        self.device = device
        self.kwargs = {
            "enhance": enhance,
            "enhance_options": enhance_options,
            "n_estimators": n_estimators,
        }
        self.classes_ = np.array([0, 1])
        self.fitted = False
        _FakeEstimator.instances.append(self)

    def fit(self, X, y):
        self.fitted = True
        return self

    def predict(self, X):
        return np.zeros(len(X))

    def predict_proba(self, X):
        p = np.zeros((len(X), 2))
        p[:, 0] = 1.0
        return p


@pytest.fixture
def fake_tabldm(monkeypatch, tmp_path):
    _FakeEstimator.instances = []
    cls_ckpt = tmp_path / "cls.ckpt"
    reg_ckpt = tmp_path / "reg.ckpt"
    cls_ckpt.write_bytes(b"stub")
    reg_ckpt.write_bytes(b"stub")
    src = tmp_path / "src"
    (src / "tabldm" / "v2").mkdir(parents=True)
    (src / "tabldm" / "__init__.py").write_text("")
    (src / "tabldm" / "v2" / "__init__.py").write_text("")
    monkeypatch.setenv(reg.ENV_SRC, str(src))
    monkeypatch.setenv(reg.ENV_CLS_CKPT, str(cls_ckpt))
    monkeypatch.setenv(reg.ENV_REG_CKPT, str(reg_ckpt))
    import types

    fake_v2 = types.ModuleType("tabldm.v2")
    fake_v2.TabLDMv2Classifier = _FakeEstimator
    fake_v2.TabLDMv2Regressor = _FakeEstimator
    fake_sklearn = types.ModuleType("tabldm.v2._sklearn")
    fake_enhance = types.ModuleType("tabldm.v2._sklearn.enhance")

    class _EnhanceConfig:
        @classmethod
        def from_params(cls, enhance, options):
            if enhance == "no_such_arm":
                raise ValueError("Unknown enhance arm(s) ['no_such_arm']")
            return cls()

    fake_enhance.EnhanceConfig = _EnhanceConfig
    fake_sklearn.enhance = fake_enhance
    fake_v2._sklearn = fake_sklearn
    monkeypatch.setitem(sys.modules, "tabldm", types.ModuleType("tabldm"))
    monkeypatch.setitem(sys.modules, "tabldm.v2", fake_v2)
    monkeypatch.setitem(sys.modules, "tabldm.v2._sklearn", fake_sklearn)
    monkeypatch.setitem(sys.modules, "tabldm.v2._sklearn.enhance", fake_enhance)
    yield _FakeEstimator
    for name in ("tabldm.v2._sklearn.enhance", "tabldm.v2._sklearn", "tabldm.v2", "tabldm"):
        sys.modules.pop(name, None)


def _settings(**overrides):
    base = {
        "python_bin": None,
        "tabldm_src": Path("/tmp/src"),
        "cls_ckpt": Path("/tmp/cls.ckpt"),
        "reg_ckpt": Path("/tmp/reg.ckpt"),
        "dataset_cache_dir": Path("/tmp/cache"),
        "params": {},
        "model_name": "tabldm_local",
        "save_root": Path("/tmp/out"),
        "save_name": None,
        "cell": "cap_10000_n100",
        "task": "overall",
        "datasets": None,
        "device": "cpu",
        "threads": 4,
        "n_gpus": 1,
        "baseline": None,
        "skip_prepare": True,
        "shard": None,
        "queue": None,
        "schedule": "auto",
        "worker": False,
        "dry_run": False,
    }
    base.update(overrides)
    return base


def test_model_name_is_tabldm_local():
    assert reg.DEFAULT_MODEL_NAME == "tabldm_local"
    assert script.MODEL_NAME == "tabldm_local"


def test_factory_passes_framework_owned_args_and_params(fake_tabldm):
    estimator = reg.create_tabldm_local(
        "classification",
        num_cpus=1,
        device="cpu",
        random_state=0,
        params={"enhance": False, "n_estimators": 3},
        time_limit=None,
    )
    model = estimator.fit(pd.DataFrame({"a": [1.0, 2.0]}), pd.Series([0, 1]))
    fake = fake_tabldm.instances[-1]
    assert fake.device == "cpu"
    assert fake.model_path.endswith("cls.ckpt")
    assert fake.kwargs["enhance"] is False
    assert fake.kwargs["n_estimators"] == 3
    assert model.classes_.tolist() == [0, 1]


def test_factory_defaults_when_params_empty(fake_tabldm):
    estimator = reg.create_tabldm_local(
        "regression",
        num_cpus=1,
        device="cpu",
        random_state=0,
        params={},
        time_limit=None,
    )
    estimator.fit(pd.DataFrame({"a": [1.0, 2.0]}), pd.Series([0.5, 1.5]))
    fake = fake_tabldm.instances[-1]
    assert fake.model_path.endswith("reg.ckpt")
    # No passthrough means the estimator class's own defaults are used.
    assert fake.kwargs == {
        "enhance": "binary,multiclass",
        "enhance_options": None,
        "n_estimators": None,
    }


def test_missing_checkpoint_raises(fake_tabldm, tmp_path, monkeypatch):
    monkeypatch.setenv(reg.ENV_CLS_CKPT, str(tmp_path / "missing.ckpt"))
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        reg.checkpoint_path("classification")


def test_validate_params_accepts_known_and_rejects_reserved(fake_tabldm):
    assert reg.validate_params({"n_estimators": 2}) == {"n_estimators": 2}
    assert reg.validate_params(None) == {}
    with pytest.raises(ValueError, match="must not set"):
        reg.validate_params({"model_path": "x"})
    with pytest.raises(ValueError, match="must not set"):
        reg.validate_params({"device": "cpu"})
    with pytest.raises(ValueError, match="Unknown estimator parameter"):
        reg.validate_params({"not_a_param": 1})
    with pytest.raises(ValueError, match="enhance"):
        reg.validate_params({"enhance": "no_such_arm"})


def test_register_model_adds_entries_and_hyperparameters(fake_tabldm):
    from tabbench_bio.model_registry import (
        EXECUTION_REGISTRY,
        MODEL_CATEGORY,
        MODEL_DISPLAY,
        MODEL_REGISTRY,
        canonical_model_key,
    )

    try:
        key = reg.register_model(params={"enhance": False, "n_estimators": 2}, device="gpu")
        assert key == "TABLDM_LOCAL"
        assert canonical_model_key("tabldm_local") == key
        assert key in EXECUTION_REGISTRY and key in MODEL_REGISTRY
        assert dict(MODEL_REGISTRY[key].hyperparameters) == {"enhance": False, "n_estimators": 2}
        assert MODEL_REGISTRY[key].device == "gpu"
        assert MODEL_DISPLAY[key] == "tabldm_local"
        assert MODEL_CATEGORY[key] == "Tabular Foundation"
    finally:
        for table in (EXECUTION_REGISTRY, MODEL_REGISTRY, MODEL_DISPLAY, MODEL_CATEGORY):
            table.pop("TABLDM_LOCAL", None)


def test_parse_cell_variants():
    assert script._parse_cell("cap_10000_n100") == (10000, 100)
    assert script._parse_cell("cap_25000") == (25000, None)
    assert script._parse_cell("cap_full_n20") == (None, 20)
    assert script._parse_cell("cap_full") == (None, None)
    with pytest.raises(SystemExit):
        script._parse_cell("cell_x")


def test_merge_params_combines_nested_enhance_options():
    base = {"enhance_options": {"binary": "conf_reuse"}, "n_estimators": 2}
    merged = script._merge_params(
        base, {"enhance_options": {"regression": "target_power_tail"}, "n_estimators": 4}
    )
    assert merged == {
        "enhance_options": {"binary": "conf_reuse", "regression": "target_power_tail"},
        "n_estimators": 4,
    }
    assert base["enhance_options"] == {"binary": "conf_reuse"}


def test_parse_pairs_json_decoding():
    assert script._parse_pairs(["enhance=false", "n=2", "s=hello"]) == {
        "enhance": False,
        "n": 2,
        "s": "hello",
    }
    with pytest.raises(SystemExit):
        script._parse_pairs(["no_separator"])


def test_settings_from_args_applies_overrides_and_baseline(monkeypatch):
    args = type(
        "Args",
        (),
        dict(
            python_bin=None,
            tabldm_src=None,
            cls_ckpt=None,
            reg_ckpt=None,
            dataset_cache_dir=None,
            params_json='{"enhance": false}',
            param=["n_estimators=4"],
            datasets="OpenML-1138,OpenML-1088",
            no_baseline=True,
            baseline=None,
            model_name=None,
            save_root=None,
            save_name="my_run",
            cell=None,
            task=None,
            device=None,
            threads=None,
            gpus=None,
            skip_prepare=False,
            shard=None,
            queue=None,
            schedule=None,
            worker=False,
            dry_run=True,
        ),
    )()
    monkeypatch.setattr(script, "PASSTHROUGH_PARAMS", {})
    settings = script._settings_from_args(args)
    assert settings["params"] == {"enhance": False, "n_estimators": 4}
    assert settings["datasets"] == ["OpenML-1138", "OpenML-1088"]
    assert settings["save_name"] == "my_run"
    assert settings["baseline"] is None
    assert script._output_dir(settings) == Path(script.SAVE_ROOT) / "my_run"


def test_settings_serialisation_round_trip():
    settings = _settings(params={"enhance": False}, datasets=["OpenML-1138"], save_name="r1")
    argv = script._settings_to_args(settings)
    assert "--params-json" in argv
    assert json.loads(argv[argv.index("--params-json") + 1]) == {"enhance": False}
    assert argv[argv.index("--datasets") + 1] == "OpenML-1138"
    assert argv[argv.index("--save-name") + 1] == "r1"


def test_cell_config_matches_baseline_and_merges(tmp_path, monkeypatch):
    from tabbench_bio.result_store import _merge_cell_config

    class _Spec:
        is_classification = True
        enabled = True

    class _RegSpec:
        is_classification = False
        enabled = True

    monkeypatch.setattr(
        "tabbench_bio.bio.datasets.get_spec",
        lambda name: _Spec() if name != "reg" else _RegSpec(),
    )
    monkeypatch.setattr("tabbench_bio.bio.datasets.is_bio_dataset", lambda name: False)

    baseline = tmp_path / "baseline.sqlite"
    connection = sqlite3.connect(baseline)
    connection.execute(
        "CREATE TABLE cells (cell TEXT PRIMARY KEY, config_json TEXT, config_hash TEXT)"
    )
    settings = _settings(cell="cap_2000_n20", save_root=tmp_path / "out", baseline=None)
    baseline_seed_config = script._cell_config(settings)
    baseline_config = {
        **baseline_seed_config,
        "models": ["DUMMY", "RF"],
        "datasets_classification": ["OpenML-1138"],
        "datasets_regression": ["reg"],
    }
    connection.execute(
        "INSERT INTO cells VALUES (?, ?, ?)",
        ("cap_2000_n20", json.dumps(baseline_config), "hash"),
    )
    connection.commit()
    connection.close()

    settings = _settings(cell="cap_2000_n20", save_root=tmp_path / "out", baseline=baseline)
    config = script._cell_config(settings)
    assert config["datasets_classification"] == ["OpenML-1138"]
    assert config["datasets_regression"] == ["reg"]
    assert config["models"] == ["tabldm_local"]
    assert config["bio_max_features"] == 2000
    assert config["train_subsample"] == 20
    assert config["cv_folds"] == 5
    merged = _merge_cell_config(baseline_config, config, "cap_2000_n20")
    assert "tabldm_local" in merged["models"]
    assert "RF" in merged["models"]

    classified = script._cell_config(
        _settings(cell="cap_2000_n20", task="classification", baseline=baseline)
    )
    assert classified["datasets_regression"] == []
    assert classified["datasets_classification"] == ["OpenML-1138"]

    explicit = script._cell_config(
        _settings(cell="cap_2000_n20", datasets=["OpenML-1138", "reg"], baseline=None)
    )
    assert explicit["datasets_classification"] == ["OpenML-1138"]
    assert explicit["datasets_regression"] == ["reg"]


def test_explicit_datasets_are_partitioned_by_task(monkeypatch):
    class _Spec:
        def __init__(self, cls):
            self.is_classification = cls

    def fake_spec(name):
        if name == "nope":
            raise KeyError(name)
        return _Spec(name.startswith("c"))

    monkeypatch.setattr("tabbench_bio.bio.datasets.get_spec", fake_spec)
    assert script._partition_datasets(["c1", "r1"], "overall") == (["c1"], ["r1"])
    assert script._partition_datasets(["c1"], "classification") == (["c1"], [])
    assert script._partition_datasets(["r1"], "regression") == ([], ["r1"])
    with pytest.raises(SystemExit, match="do not match"):
        script._partition_datasets(["r1"], "classification")
    with pytest.raises(SystemExit, match="Unknown dataset"):
        script._partition_datasets(["nope"], "overall")


def test_model_settings_drift_is_rejected(tmp_path):
    settings = _settings(save_root=tmp_path, save_name="run")
    output = prompt = script._output_dir(settings)
    script._check_model_settings(settings, output)
    assert prompt.is_dir()
    script._check_model_settings(settings, output)  # identical settings resume fine
    changed = _settings(save_root=tmp_path, save_name="run", params={"enhance": False})
    with pytest.raises(SystemExit, match="Model settings changed"):
        script._check_model_settings(changed, output)


def test_worker_environment_sets_paths_and_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    settings = _settings(device="gpu", threads=4, tabldm_src=Path("/tmp/src"))
    env = script._worker_environment(settings, 1, 2)
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert env["TABLDM_LOCAL_SRC"] == "/tmp/src"
    assert env["TABBENCH_MODEL_CPUS"] == "4"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env[script._REEXEC_ENV] == "1"

    cpu_env = script._worker_environment(_settings(device="cpu"), 0, 1)
    assert cpu_env["CUDA_VISIBLE_DEVICES"] == ""
    assert cpu_env["TABBENCH_FORCE_CPU"] == "1"


def test_unit_list_covers_every_seed_and_dataset():
    config = {
        "dataset_names_classification": ["OpenML-1138", "OpenML-1088"],
        "dataset_names_regression": ["CHEMBL206"],
        "cv_folds": 2,
        "n_repetitions": 1,
        "random_state": 0,
    }
    units = script._unit_list(config)
    assert {(u["seed_index"], u["dataset"]) for u in units} == {
        (0, "OpenML-1138"),
        (1, "OpenML-1138"),
        (0, "OpenML-1088"),
        (1, "OpenML-1088"),
        (0, "CHEMBL206"),
        (1, "CHEMBL206"),
    }
    assert len({u["id"] for u in units}) == len(units)
    assert all(u["id"].replace("-", "").replace("_", "").isalnum() for u in units)


def test_unit_plan_puts_heaviest_first_and_falls_back_to_roster_order():
    config = {
        "dataset_names_classification": ["light", "heavy", "medium"],
        "dataset_names_regression": [],
        "cv_folds": 1,
        "n_repetitions": 1,
        "random_state": 0,
    }
    units = script._plan_units(config, {"heavy": 120.0, "medium": 30.0})
    assert [u["dataset"] for u in units] == ["heavy", "medium", "light"]
    assert units[0]["cost"] == 120.0
    assert units[-1]["cost"] == 0.0  # unknown cost sorts last, never drops a unit

    unweighted = script._plan_units(config, {})
    assert [u["dataset"] for u in unweighted] == ["light", "heavy", "medium"]


def test_claims_are_exclusive_across_processes(tmp_path):
    queue = tmp_path / "queue"
    queue.mkdir()
    assert script._claim_unit(queue, "s00_OpenML-1138") is True
    # A second worker must not receive the same unit.
    assert script._claim_unit(queue, "s00_OpenML-1138") is False
    assert script._claim_unit(queue, "s00_OpenML-1088") is True
    assert sorted(p.name for p in (queue / "claims").iterdir()) == [
        "s00_OpenML-1088",
        "s00_OpenML-1138",
    ]


def test_claim_records_owner_pid(tmp_path):
    queue = tmp_path / "queue"
    queue.mkdir()
    script._claim_unit(queue, "unit_a")
    owner = (queue / "claims" / "unit_a").read_text(encoding="utf-8").split()
    assert owner[0] == str(os.getpid())


def test_unit_config_restricts_predictions_to_one_dataset():
    config = {
        "dataset_names_classification": ["a", "b"],
        "datasets_classification": ["a", "b"],
        "dataset_names_regression": ["r"],
        "datasets_regression": ["r"],
        "models": ["tabldm_local"],
        "output_dir": "/tmp/out/cap_1000",
    }
    unit = script._unit_config(config, "b")
    assert unit["dataset_names_classification"] == ["b"]
    assert unit["dataset_names_regression"] == []
    assert unit["datasets_classification"] == ["a", "b"]  # on-disk cell config untouched
    assert config["dataset_names_classification"] == ["a", "b"]

    regression = script._unit_config(config, "r")
    assert regression["dataset_names_regression"] == ["r"]
    assert regression["dataset_names_classification"] == []


def test_dataset_costs_reads_median_train_times(tmp_path):
    database = tmp_path / "results.sqlite"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE attempts ("
        "cell TEXT, dataset TEXT, model TEXT, status TEXT, record_json TEXT, record_zlib BLOB)"
    )
    rows = [
        ("cap_x", "heavy_0", "m", "pass", json.dumps({"train_time_s": 100.0})),
        ("cap_x", "heavy_0", "m", "pass", json.dumps({"train_time_s": 140.0})),
        ("cap_x", "light_0", "m", "pass", json.dumps({"train_time_s": 5.0})),
        ("cap_x", "heavy_0", "m", "fail", json.dumps({"train_time_s": 999.0})),
        ("cap_x", "other_0", "other_model", "pass", json.dumps({"train_time_s": 7.0})),
        ("cap_y", "heavy_0", "m", "pass", json.dumps({"train_time_s": 500.0})),
    ]
    connection.executemany("INSERT INTO attempts VALUES (?, ?, ?, ?, ?, NULL)", rows)
    connection.commit()
    connection.close()

    costs = script._dataset_costs_from_db(database, cell="cap_x", model_name="m")
    assert costs == {"heavy_0": 120.0, "light_0": 5.0}


def test_schedule_mode_defaults_to_dynamic_only_for_multiple_gpus():
    assert script._schedule_mode(_settings(schedule="auto", n_gpus=4, device="gpu")) == "dynamic"
    assert script._schedule_mode(_settings(schedule="auto", n_gpus=1, device="gpu")) == "single"
    assert script._schedule_mode(_settings(schedule="auto", n_gpus=4, device="cpu")) == "single"
    assert script._schedule_mode(_settings(schedule="static", n_gpus=4, device="gpu")) == "static"


def _drain_units(payload):
    """Worker-side helper: claim units until the queue refuses (module scope for pickling)."""
    queue_dir, units = payload
    taken = []
    for unit in units:
        if script._claim_unit(Path(queue_dir), unit):
            taken.append(unit)
    return taken


def test_claims_are_unique_under_concurrency(tmp_path):
    """Four processes racing on one queue must each get a disjoint slice of the units."""
    queue = tmp_path / "queue"
    queue.mkdir()
    units = [script._unit_id(seed, f"ds{i}") for seed in range(2) for i in range(15)]

    with multiprocessing.get_context("fork").Pool(4) as pool:
        chunks = pool.map(_drain_units, [(str(queue), units)] * 4)

    claimed = [unit for chunk in chunks for unit in chunk]
    assert sorted(claimed) == sorted(units)  # every unit exactly once, none lost
    assert len(claimed) == len(set(claimed))


def test_queue_worker_runs_each_unit_once_in_planned_order(tmp_path, monkeypatch):
    queue = tmp_path / "schedule"
    config = {
        "dataset_names_classification": ["heavy", "light"],
        "dataset_names_regression": ["reg"],
        "datasets_classification": ["heavy", "light"],
        "datasets_regression": ["reg"],
        "cv_folds": 2,
        "n_repetitions": 1,
        "random_state": 0,
    }
    units = script._plan_units(config, {"heavy": 90.0, "reg": 10.0})
    script._initialise_queue(queue, units)

    seen = []
    monkeypatch.setattr(script, "_prepare_runtime", lambda settings: None)
    monkeypatch.setattr(script, "_register_model", lambda settings: "TABLDM_LOCAL")
    monkeypatch.setattr(script, "_load_config", lambda path, settings: dict(config))
    monkeypatch.setattr(
        script,
        "_predict_stage",
        lambda cfg, *, num_shards, shard_index, seed_index=None: seen.append(
            (cfg["dataset_names_classification"], cfg["dataset_names_regression"], seed_index)
        ),
    )
    settings = _settings(queue=str(queue), worker=True, schedule="dynamic")
    assert script._run_worker(settings) == 0
    assert len(seen) == len(units)
    # Heaviest dataset first, and each unit is one dataset for one seed.
    assert seen[0] == (["heavy"], [], 0)
    assert {entry[2] for entry in seen} == {0, 1}
    # A second worker finding the queue fully claimed does nothing and succeeds.
    assert script._run_worker(settings) == 0
    assert len(seen) == len(units)


def test_queue_worker_reports_failure_but_keeps_draining(tmp_path, monkeypatch):
    queue = tmp_path / "schedule"
    config = {
        "dataset_names_classification": ["a", "b"],
        "dataset_names_regression": [],
        "cv_folds": 1,
        "n_repetitions": 1,
        "random_state": 0,
    }
    script._initialise_queue(queue, script._plan_units(config, {}))
    attempted = []

    def _explode(cfg, *, num_shards, shard_index, seed_index=None):
        attempted.append(cfg["dataset_names_classification"][0])
        raise RuntimeError("boom")

    monkeypatch.setattr(script, "_prepare_runtime", lambda settings: None)
    monkeypatch.setattr(script, "_register_model", lambda settings: "TABLDM_LOCAL")
    monkeypatch.setattr(script, "_load_config", lambda path, settings: dict(config))
    monkeypatch.setattr(script, "_predict_stage", _explode)
    assert script._run_worker(_settings(queue=str(queue), worker=True)) == 1
    assert attempted == ["a", "b"]  # one bad unit does not abandon the rest


def test_config_block_is_single_editable_surface():
    path = Path(__file__).resolve().parent / "run_tabldm_local.py"
    text = path.read_text(encoding="utf-8")
    for name in (
        "PYTHON_BIN",
        "TABLDM_SRC",
        "CLS_CKPT",
        "REG_CKPT",
        "DATASET_CACHE_DIR",
        "PASSTHROUGH_PARAMS",
        "MODEL_NAME",
        "SAVE_ROOT",
        "SAVE_NAME",
        "CELL",
        "TASK",
        "BASELINE_SQLITE",
    ):
        assert f"\n{name}" in text
    assert text.index("PASSTHROUGH_PARAMS") < text.index("def _bootstrap_environment")
