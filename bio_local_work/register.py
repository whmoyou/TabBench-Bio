"""Runtime registration of the local Xiaomi TabLDM v2 model as ``tabldm_local``.

Nothing in the shipped TabBench-Bio package is modified. The model is added to the
in-memory execution registry under the canonical key ``TABLDM_LOCAL``; the run
script writes the evaluation name ``tabldm_local`` into configs and results.

The adapter wraps ``tabldm.v2.TabLDMv2Classifier`` / ``TabLDMv2Regressor``. The
framework owns ``model_path`` and ``device``; every other estimator keyword is
passed through ``params`` unchanged, and an empty ``params`` dict leaves the
estimator's own defaults in place.

The local source tree and checkpoint paths are resolved from the environment
variables set by ``bio_local_work/run_tabldm_local.py``:

* ``TABLDM_LOCAL_SRC``: directory containing the ``tabldm`` package
* ``TABLDM_LOCAL_CLS_CKPT``: classification checkpoint file
* ``TABLDM_LOCAL_REG_CKPT``: regression checkpoint file
"""

from __future__ import annotations

import copy
import inspect
import os
import sys
from pathlib import Path

import numpy as np

DEFAULT_MODEL_NAME = "tabldm_local"
ENV_SRC = "TABLDM_LOCAL_SRC"
ENV_CLS_CKPT = "TABLDM_LOCAL_CLS_CKPT"
ENV_REG_CKPT = "TABLDM_LOCAL_REG_CKPT"
RESERVED_PARAMS = frozenset({"model_path", "device"})
ESTIMATOR_PATH = "bio_local_work.register:create_tabldm_local"


def _configured_path(env_name: str) -> Path | None:
    raw = os.environ.get(env_name)
    return Path(raw).expanduser() if raw else None


def ensure_tabldm_on_path() -> Path:
    """Put the configured TabLDM source root on ``sys.path`` and return it."""
    src = _configured_path(ENV_SRC)
    if src is None:
        raise RuntimeError(
            f"{ENV_SRC} is not set; launch through bio_local_work/run_tabldm_local.py "
            "or export the variable before importing the adapter."
        )
    if not src.is_dir():
        raise FileNotFoundError(f"TabLDM source directory not found: {src}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return src


def checkpoint_path(problem_type: str) -> str:
    """Resolve the local TabLDM v2 checkpoint for a task (weights are never downloaded)."""
    task = "regression" if problem_type == "regression" else "classification"
    env_name = ENV_REG_CKPT if task == "regression" else ENV_CLS_CKPT
    path = _configured_path(env_name)
    if path is None:
        raise RuntimeError(f"{env_name} is not set; launch through bio_local_work/run_tabldm_local.py")
    if not path.is_file():
        raise FileNotFoundError(f"TabLDM v2 {task} checkpoint not found: {path}")
    return str(path)


def estimator_classes():
    """Import and return ``(TabLDMv2Classifier, TabLDMv2Regressor)``."""
    ensure_tabldm_on_path()
    try:
        from tabldm.v2 import TabLDMv2Classifier, TabLDMv2Regressor
    except ImportError as exc:  # pragma: no cover - environment problem
        raise ImportError(
            "Cannot import `tabldm.v2`. Set TABLDM_LOCAL_SRC to the directory that "
            "contains the tabldm package."
        ) from exc
    return TabLDMv2Classifier, TabLDMv2Regressor


def verify_environment() -> None:
    """Fail fast when the v2 inference code or either checkpoint is missing."""
    estimator_classes()
    checkpoint_path("classification")
    checkpoint_path("regression")


def validate_params(params: dict | None) -> dict:
    """Validate passthrough keys against the TabLDM v2 estimator signature."""
    params = copy.deepcopy(dict(params or {}))
    estimator_cls, _ = estimator_classes()
    signature = inspect.signature(estimator_cls.__init__)
    known = set(signature.parameters) - {"self"}
    reserved = sorted(set(params) & RESERVED_PARAMS)
    if reserved:
        raise ValueError(
            f"PASSTHROUGH_PARAMS/--param must not set {reserved}; "
            "model_path and device are owned by the framework."
        )
    unknown = sorted(set(params) - known)
    if unknown:
        raise ValueError(f"Unknown estimator parameter(s): {unknown}. Known keys: {sorted(known)}")
    if "enhance" in params or "enhance_options" in params:
        from tabldm.v2._sklearn.enhance import EnhanceConfig

        default_enhance = signature.parameters["enhance"].default
        enhance = params.get("enhance", default_enhance)
        options = params.get("enhance_options")
        try:
            EnhanceConfig.from_params(enhance, options)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid enhance / enhance_options: {exc}") from exc
    return params


class _TabLDMv2Estimator:
    """Native TabLDM v2 estimator behind the TabBench-Bio adapter interface."""

    def __init__(self, task: str, *, fit_device: str, params: dict) -> None:
        assert task in ("classification", "regression"), f"Unsupported task: {task}"
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.params = copy.deepcopy(params)
        self.model = None
        self.classes_: np.ndarray | None = None

    def _build(self):
        classifier_cls, regressor_cls = estimator_classes()
        estimator_cls = regressor_cls if self.regression else classifier_cls
        options = {
            "model_path": checkpoint_path("regression" if self.regression else "classification"),
            "device": self.fit_device,
            **self.params,
        }
        return estimator_cls(**options)

    def fit(self, X, y):
        self.model = self._build()
        self.model.fit(X, y)
        if not self.regression:
            self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X):
        assert self.model is not None, "Estimator must be fitted before prediction"
        return self.model.predict(X)

    def predict_proba(self, X):
        assert not self.regression, "predict_proba is only available for classification"
        assert self.model is not None, "Estimator must be fitted before prediction"
        return self.model.predict_proba(X)


def create_tabldm_local(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _TabLDMv2Estimator:
    """Estimator factory registered for the ``tabldm_local`` evaluation name."""
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    del random_state, time_limit  # defaults stay with the estimator unless passed in params
    from tabbench_bio.models._tfm import torch_device

    fit_device = torch_device(device, num_cpus, "TabLDM")
    return _TabLDMv2Estimator(task, fit_device=fit_device, params=params)


def register_model(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    params: dict | None = None,
    device: str = "gpu",
) -> str:
    """Add the model to the in-memory TabBench-Bio registries; return the canonical key."""
    from tabbench_bio.model_registry import (
        EXECUTION_REGISTRY,
        MODEL_CATEGORY,
        MODEL_DISPLAY,
        MODEL_REGISTRY,
        ExecutionSpec,
        ModelSpec,
    )

    key = model_name.upper()
    validated = validate_params(params)
    hyperparameters = tuple(sorted((str(name), value) for name, value in validated.items()))
    environment = "tabldm_local"
    execution = ExecutionSpec(
        device=device,
        environment=environment,
        estimator=ESTIMATOR_PATH,
        hyperparameters=hyperparameters,
    )
    EXECUTION_REGISTRY[key] = execution
    MODEL_REGISTRY[key] = ModelSpec(
        display=model_name,
        category="Tabular Foundation",
        description=(
            "Local Xiaomi TabLDM v2 checkpoints evaluated with the TabBench-Bio protocol."
        ),
        source_url="https://github.com/xiaomi-research/xiaomi-tabldm",
        hidden=False,
        training_data_overlap=False,
        supported_tasks=("classification", "regression"),
        max_features=None,
        max_classes=None,
        device=device,
        environment=environment,
        estimator=ESTIMATOR_PATH,
        aliases=(),
        hyperparameters=hyperparameters,
        inner_validation=False,
        required_packages=(),
        hard_max_cells=None,
    )
    MODEL_DISPLAY[key] = model_name
    MODEL_CATEGORY[key] = "Tabular Foundation"
    return key
