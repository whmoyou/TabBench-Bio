r"""TabBench-Bio evaluation framework for the local TabLDM model (``tabldm_local``).

Everything that changes between runs lives in the single configuration block right below the
docstring: the Python environment, the TabLDM source tree and checkpoints, the dataset cache,
the estimator parameter passthrough dict, the evaluation registration name, the save root /
save name, and the benchmark cell. The rest of the file is the fixed framework: cell config
generation, split preparation, (optionally sharded) prediction, metrics, consolidation, and
the leaderboard.

The model is registered in memory as ``tabldm_local`` at run time (see
``bio_local_work/register.py``); no shipped TabBench-Bio file is modified, so this branch can
be merged with upstream ``main`` cleanly.

Usage (from the repository root):
    python -P bio_local_work/run_tabldm_local.py                 # run + leaderboard
    python -P bio_local_work/run_tabldm_local.py run
    python -P bio_local_work/run_tabldm_local.py leaderboard
    python -P bio_local_work/run_tabldm_local.py --dry-run
    python -P bio_local_work/run_tabldm_local.py --save-name my_run
    python -P bio_local_work/run_tabldm_local.py --param 'enhance=false'
    python -P bio_local_work/run_tabldm_local.py --datasets OpenML-1138,OpenML-1088
    python -P bio_local_work/run_tabldm_local.py --cell cap_2000_n100 --task classification

Parameter passthrough:
    ``PASSTHROUGH_PARAMS`` in the config block is handed to the TabLDM v2 estimator on every
    fit. Leave it empty to use the estimator's own defaults. ``--param KEY=VALUE`` (repeatable)
    and ``--params-json '{...}'`` override keys at run time; ``--param`` values are parsed as
    JSON when possible and kept as strings otherwise. Keys are validated against the estimator
    signature before any dataset is loaded.

Multi-GPU:
    One fit is single-GPU. The predictions stage shards the grid across workers, one per
    visible GPU, and how the shards are built is chosen by ``SCHEDULE``:

    * ``auto`` (default) — ``dynamic`` when more than one GPU is in play, else ``single``.
    * ``dynamic`` — a shared work queue of ``(seed, dataset)`` units. Each worker claims
      the next unclaimed unit (atomically, via an exclusive claim file) and runs it, so a
      GPU that finishes early picks up more work instead of idling. Units are ordered
      longest-first from measured timings, which keeps the heaviest datasets from being
      started last and stranded on one card at the end of the run.
    * ``static`` — the legacy fixed partition ``index % n_gpus == worker`` over the
      dataset roster. Kept for reproducing older runs; it cannot rebalance at run time.

    Every worker writes into the same result database, and finished units are skipped on
    re-run, so a killed job resumes.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

# =============================================================================================
# 可修改配置区: 所有运行相关的默认参数都集中在这里, 只改这一处即可
# =============================================================================================

# ---- 1) 运行环境 ----
# 目标 Python 解释器。设为空字符串或 None 表示不自动切换; 设置为环境中的 python 路径时,
# 脚本会在导入第三方库之前自动 exec 到该解释器。
PYTHON_BIN: str | None = "/mnt/ai-car-miks/wanghong17/opensource/benchmark_down/TabBench-Bio/.venvs/tabldm/bin/python"
REEXEC_IN_PYTHON_BIN = True
# 启动时写入的环境变量 (setdefault, 不会覆盖外部显式设置的值)。
ENV_VARS: dict[str, str] = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PYTHONUNBUFFERED": "1",
    "MPLBACKEND": "Agg",
}

# ---- 2) 模型代码与 checkpoint ----
# 包含 tabldm 包的源码根目录 (需要 tabldm/v2)。
TABLDM_SRC = Path("/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm")
CKPT_DIR = Path("/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm/results/ckpt")
CLS_CKPT = CKPT_DIR / "cls-18000.eval.ckpt"
REG_CKPT = CKPT_DIR / "reg-18000.eval.ckpt"

# ---- 3) 数据集缓存 ----
# TabBench-Bio 缓存根目录 (包含 bio/、datasets_processed/、releases/ 子目录)。
DATASET_CACHE_DIR = Path(
    "/mnt/ai-car-miks/wanghong17/opensource/benchmark_down/TabBench-Bio/datasets"
)

# ---- 4) 透传参数字典 ----
# 传给 TabLDM v2 estimator 的额外参数。留空 {} 表示完全使用 estimator 默认值。
# 例如: {"enhance": False, "n_estimators": 4, "recipe_mode": "matched"}
PASSTHROUGH_PARAMS: dict = {}

# ---- 5) 评测注册名称 ----
# 写入 configs / 结果数据库 / leaderboard 的名称。
MODEL_NAME = "tabldm_local"

# ---- 6) 保存路径与保存名 ----
# 结果写到 <SAVE_ROOT>/<SAVE_NAME>/, 其中 SAVE_NAME 为 None 时使用 MODEL_NAME。
SAVE_ROOT =  "/mnt/ai-car-miks/wanghong17/model_eval_result/tabbench-bio/test_first1222/outputs"
SAVE_NAME: str | None = None

# ---- 7) 评测设置 ----
# 参考 cell, 形如 cap_<cap>_n<n> / cap_<cap> / cap_full_n<n> / cap_full。
CELL = "cap_10000_n100"
# overall / classification / regression。
TASK = "overall"
# None = 使用基线 cell 的数据集列表 (未设置基线时使用当前注册表全部启用数据集);
# 也可以写 ["OpenML-1138", ...] 或命令行 --datasets a,b。
DATASETS: list[str] | None = None

# ---- 8) 本地运行资源 ----
DEVICE = "gpu"  # "gpu" / "cpu"
THREADS = 16  # TABBENCH_MODEL_CPUS / OMP_NUM_THREADS
# None = 使用当前可见 GPU 数 (至少 1); 设为 1 表示单进程。
N_GPUS: int | None = None
# 多卡任务分配方式: "auto" / "dynamic" / "static" / "single"。
#   auto    = 多卡时用共享队列动态领取, 单卡时单进程 (默认)
#   dynamic = 共享队列: 每张卡跑完一个 (seed, 数据集) 单元就领下一个, 不会出现尾声单卡空转
#   static  = 旧的 index % n_gpus 固定分片 (用于复现旧结果)
#   single  = 只用一张卡/一个进程
SCHEDULE = "auto"

# ---- 9) 榜单基线 ----
# 用于合并榜单的已有结果数据库; 设为 None 则只用本次运行的结果生成榜单。
BASELINE_SQLITE: Path | None = Path(
    "/mnt/ai-car-miks/wanghong17/opensource/benchmark_down/TabBench-Bio/benchmark3.0/results.sqlite"
)

# =============================================================================================
# 固定框架配置: 一般不需要修改
# =============================================================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
GRID_CONFIG = REPO_ROOT / "configs/grid_sweep_all.json"
_REEXEC_ENV = "_TABLDM_LOCAL_BIO_REEXEC"
_SHARD_RE = re.compile(r"^(full|[0-9]+)$")


def _bootstrap_environment() -> None:
    """Set env vars, source paths, and re-exec into ``PYTHON_BIN``."""
    for key, value in ENV_VARS.items():
        os.environ.setdefault(key, value)
    paths = [str(REPO_ROOT), str(SRC_ROOT), str(TABLDM_SRC)]
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    current = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    prepend = [p for p in paths if p not in current]
    if prepend:
        os.environ["PYTHONPATH"] = os.pathsep.join([*prepend, *current])
    os.environ.setdefault("TABLDM_LOCAL_SRC", str(TABLDM_SRC))
    os.environ.setdefault("TABLDM_LOCAL_CLS_CKPT", str(CLS_CKPT))
    os.environ.setdefault("TABLDM_LOCAL_REG_CKPT", str(REG_CKPT))

    if not REEXEC_IN_PYTHON_BIN or not PYTHON_BIN:
        return
    target = Path(PYTHON_BIN).expanduser()
    if not target.is_file():
        print(
            f"[env] configured PYTHON_BIN not found, keeping {sys.executable}: {target}",
            file=sys.stderr,
        )
        return
    if os.environ.get(_REEXEC_ENV) == "1":
        return
    target_prefix = target.absolute().parent.parent.resolve()
    if Path(sys.prefix).resolve() == target_prefix:
        return
    os.environ[_REEXEC_ENV] = "1"
    os.execv(str(target), [str(target), "-P", str(Path(__file__).resolve()), *sys.argv[1:]])  # noqa: S606


# ------------------------------------------------------------------------------------- helpers


def _parse_pairs(pairs: list[str] | None) -> dict:
    """Parse ``KEY=VALUE`` strings, decoding each value as JSON when possible."""
    options: dict = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition("=")
        key = key.strip()
        if not sep or not key:
            raise SystemExit(f"--param expects KEY=VALUE, got {pair!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        options[key] = value
    return options


def _merge_params(base: dict, overrides: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if key == "enhance_options" and isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _parse_names(value: str | None) -> list[str] | None:
    if value is None:
        return None
    names = [part.strip() for part in value.split(",") if part.strip()]
    if not names:
        raise SystemExit(f"--datasets expects a comma-separated list; got {value!r}.")
    return names


def _parse_cell(cell: str) -> tuple[int | None, int | None]:
    """Parse ``cap_10000_n100`` / ``cap_10000`` / ``cap_full`` / ``cap_full_n100``."""
    match = re.fullmatch(r"cap_(full|[0-9]+)(?:_n([0-9]+))?", cell)
    if not match:
        raise SystemExit(f"Invalid cell name: {cell!r} (expected cap_<int|full>[_n<int>]).")
    cap_text, sample_text = match.groups()
    cap = None if cap_text == "full" else int(cap_text)
    n_train = None if sample_text is None else int(sample_text)
    return cap, n_train


def _settings_from_args(args: argparse.Namespace) -> dict:
    params = copy.deepcopy(PASSTHROUGH_PARAMS)
    if args.params_json is not None:
        try:
            parsed_json = json.loads(args.params_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--params-json is not valid JSON: {exc}") from exc
        if not isinstance(parsed_json, dict):
            raise SystemExit("--params-json must be a JSON object.")
        params = _merge_params(params, parsed_json)
    params = _merge_params(params, _parse_pairs(args.param))
    datasets = _parse_names(args.datasets) if args.datasets is not None else DATASETS
    if args.no_baseline:
        baseline = None
    elif args.baseline is not None:
        baseline = Path(args.baseline) if args.baseline else None
    else:
        baseline = BASELINE_SQLITE
    return {
        "python_bin": args.python_bin or PYTHON_BIN,
        "tabldm_src": Path(args.tabldm_src) if args.tabldm_src else TABLDM_SRC,
        "cls_ckpt": Path(args.cls_ckpt) if args.cls_ckpt else CLS_CKPT,
        "reg_ckpt": Path(args.reg_ckpt) if args.reg_ckpt else REG_CKPT,
        "dataset_cache_dir": Path(args.dataset_cache_dir)
        if args.dataset_cache_dir
        else DATASET_CACHE_DIR,
        "params": params,
        "model_name": args.model_name or MODEL_NAME,
        "save_root": Path(args.save_root) if args.save_root else SAVE_ROOT,
        "save_name": args.save_name if args.save_name is not None else SAVE_NAME,
        "cell": args.cell or CELL,
        "task": args.task or TASK,
        "datasets": datasets,
        "device": args.device or DEVICE,
        "threads": args.threads if args.threads is not None else THREADS,
        "n_gpus": args.gpus if args.gpus is not None else N_GPUS,
        "baseline": baseline,
        "skip_prepare": bool(args.skip_prepare),
        "shard": args.shard,
        "queue": args.queue,
        "schedule": args.schedule,
        "worker": bool(args.worker),
        "dry_run": bool(args.dry_run),
    }


def _settings_to_args(settings: dict, *, extra: list[str] | None = None) -> list[str]:
    """Serialise settings into CLI arguments for spawned shard workers."""
    args = [
        "--python-bin",
        str(settings["python_bin"] or ""),
        "--tabldm-src",
        str(settings["tabldm_src"]),
        "--cls-ckpt",
        str(settings["cls_ckpt"]),
        "--reg-ckpt",
        str(settings["reg_ckpt"]),
        "--dataset-cache-dir",
        str(settings["dataset_cache_dir"]),
        "--model-name",
        settings["model_name"],
        "--save-root",
        str(settings["save_root"]),
        "--cell",
        settings["cell"],
        "--task",
        settings["task"],
        "--device",
        settings["device"],
        "--threads",
        str(settings["threads"]),
        "--gpus",
        str(settings["n_gpus"] or 1),
    ]
    if settings["save_name"] is not None:
        args.extend(["--save-name", settings["save_name"]])
    if settings["datasets"]:
        args.extend(["--datasets", ",".join(settings["datasets"])])
    if settings["skip_prepare"]:
        args.append("--skip-prepare")
    if settings["params"]:
        args.extend(["--params-json", json.dumps(settings["params"], sort_keys=True)])
    if settings.get("schedule"):
        args.extend(["--schedule", str(settings["schedule"])])
    if settings.get("queue"):
        args.extend(["--queue", str(settings["queue"])])
    args.extend(extra or [])
    return args


def _run_name(settings: dict) -> str:
    return settings["save_name"] or settings["model_name"]


def _output_dir(settings: dict) -> Path:
    return Path(settings["save_root"]) / _run_name(settings)


def _visible_gpu_count() -> int:
    try:
        import torch

        if torch.cuda.is_available():
            return max(1, torch.cuda.device_count())
    except Exception:
        pass
    return 1


def _gpu_tokens() -> list[str] | None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    tokens = [part.strip() for part in raw.split(",") if part.strip()]
    return tokens or None


def _prepare_runtime(settings: dict) -> None:
    """Apply env vars, model source paths, checkpoints and threads for this process."""
    os.environ["TABLDM_LOCAL_SRC"] = str(settings["tabldm_src"])
    os.environ["TABLDM_LOCAL_CLS_CKPT"] = str(settings["cls_ckpt"])
    os.environ["TABLDM_LOCAL_REG_CKPT"] = str(settings["reg_ckpt"])
    os.environ["TABBENCH_BIO_CACHE"] = str(Path(settings["dataset_cache_dir"]))
    for key in ("TABBENCH_MODEL_CPUS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(settings["threads"])
    src = str(settings["tabldm_src"])
    if src not in sys.path:
        sys.path.insert(0, src)


def _validate_settings(settings: dict, *, check_params: bool = True) -> None:
    from bio_local_work.register import validate_params

    if not Path(settings["tabldm_src"]).is_dir():
        raise SystemExit(f"TABLDM_SRC not found: {settings['tabldm_src']}")
    if not Path(settings["cls_ckpt"]).is_file():
        raise SystemExit(f"classification checkpoint not found: {settings['cls_ckpt']}")
    if not Path(settings["reg_ckpt"]).is_file():
        raise SystemExit(f"regression checkpoint not found: {settings['reg_ckpt']}")
    if not Path(settings["dataset_cache_dir"]).is_dir():
        raise SystemExit(f"dataset cache directory not found: {settings['dataset_cache_dir']}")
    baseline = settings["baseline"]
    if baseline is not None and not Path(baseline).is_file():
        raise SystemExit(f"baseline SQLite database not found: {baseline}")
    if settings["task"] not in ("overall", "classification", "regression"):
        raise SystemExit(f"Unknown task {settings['task']!r}")
    if settings["device"] not in ("gpu", "cpu"):
        raise SystemExit(f"Unknown device {settings['device']!r}")
    if int(settings["threads"]) < 1:
        raise SystemExit("--threads must be positive")
    _parse_cell(settings["cell"])
    if check_params and settings["params"]:
        try:
            validate_params(settings["params"])
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc


def _baseline_cell_datasets(settings: dict) -> tuple[list[str], list[str]] | None:
    """Read the dataset lists of the selected cell from the baseline database."""
    baseline = settings["baseline"]
    if baseline is None or not Path(baseline).is_file():
        return None
    uri = Path(baseline).resolve().as_uri() + "?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
        try:
            row = connection.execute(
                "SELECT config_json FROM cells WHERE cell = ?", (settings["cell"],)
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise SystemExit(f"Cannot read baseline database {baseline}: {exc}") from exc
    if row is None:
        return None
    config = json.loads(row[0])
    return list(config["datasets_classification"]), list(config["datasets_regression"])


def _partition_datasets(names: list[str], task: str) -> tuple[list[str], list[str]]:
    """Split explicit dataset IDs into the pipeline's classification/regression lists."""
    from tabbench_bio.bio.datasets import get_spec

    cls_names: list[str] = []
    reg_names: list[str] = []
    for name in names:
        try:
            spec = get_spec(name)
        except KeyError as exc:
            raise SystemExit(f"Unknown dataset {name!r}.") from exc
        if spec.is_classification:
            cls_names.append(name)
        else:
            reg_names.append(name)
    wrong = {
        "classification": reg_names,
        "regression": cls_names,
    }.get(task, [])
    if wrong:
        raise SystemExit(f"Dataset(s) do not match --task {task}: {wrong}")
    if task == "classification":
        reg_names = []
    elif task == "regression":
        cls_names = []
    return cls_names, reg_names


def _cell_config(settings: dict) -> dict:
    """Build the frozen benchmark config for one cell through the shipped pipeline API."""
    from tabbench_bio.config import config_for_cell

    grid = json.loads(GRID_CONFIG.read_text(encoding="utf-8"))
    cap, n_train = _parse_cell(settings["cell"])
    datasets = settings["datasets"]
    if datasets is not None:
        cls_names, reg_names = _partition_datasets(datasets, settings["task"])
    else:
        baseline_lists = _baseline_cell_datasets(settings)
        if baseline_lists is not None:
            cls_names, reg_names = baseline_lists
        else:
            cls_names, reg_names = None, None
        if settings["task"] == "classification":
            reg_names = []
        elif settings["task"] == "regression":
            cls_names = []
    from tabbench_bio.bio.datasets import get_spec, is_bio_dataset

    for name in [*(cls_names or []), *(reg_names or [])]:
        try:
            spec = get_spec(name)
        except KeyError as exc:
            raise SystemExit(
                f"Unknown dataset {name!r} for cell {settings['cell']}; "
                "pass --datasets with valid TabBench-Bio dataset IDs."
            ) from exc
        if is_bio_dataset(name) and not spec.enabled:
            print(f"[run] note: {name} is disabled in the current registry and will be skipped.")
    return config_for_cell(
        cap,
        n_train,
        datasets=cls_names,
        datasets_regression=reg_names,
        models=[settings["model_name"]],
        limits={},
        overrides={},
        n_rep=1,
        cv_folds=grid["cv_folds"],
        time_limit=grid["time_limit"],
        out_dir=str(_output_dir(settings) / settings["cell"]),
        cache_dir=str(settings["dataset_cache_dir"]),
        test_size=grid["test_size"],
        random_state=grid["random_state"],
        min_samples_per_class=grid["min_samples_per_class"],
    )


def _model_settings_record(settings: dict) -> dict:
    return {
        "model_name": settings["model_name"],
        "params": settings["params"],
        "tabldm_src": str(settings["tabldm_src"]),
        "cls_ckpt": str(settings["cls_ckpt"]),
        "reg_ckpt": str(settings["reg_ckpt"]),
        "cell": settings["cell"],
        "task": settings["task"],
    }


def _check_model_settings(settings: dict, output_dir: Path) -> Path:
    """Record model/checkpoint/param settings and refuse silent changes on resume."""
    path = output_dir / "model_settings.json"
    record = _model_settings_record(settings)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != record:
            raise SystemExit(
                f"Model settings changed for {output_dir}; use a new --save-name or --save-root.\n"
                f"Recorded: {json.dumps(existing, ensure_ascii=False)}\n"
                f"Current:  {json.dumps(record, ensure_ascii=False)}"
            )
        return path
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def _ensure_cell_config(settings: dict, config: dict) -> Path:
    cell_dir = _output_dir(settings) / settings["cell"]
    cell_dir.mkdir(parents=True, exist_ok=True)
    path = cell_dir / "config.json"
    if path.is_file():
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if {**frozen, "cache_dir": config["cache_dir"]} != config:
            raise SystemExit(
                f"Settings changed for cell {settings['cell']}; use a new --save-name or --save-root."
            )
        return path
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


def _register_model(settings: dict) -> str:
    from bio_local_work.register import register_model

    return register_model(
        model_name=settings["model_name"],
        params=settings["params"],
        device=settings["device"],
    )


def _load_config(config_path: Path, settings: dict) -> dict:
    from tabbench_bio.config import load_config

    config = load_config(str(config_path))
    config["cache_dir"] = str(settings["dataset_cache_dir"])
    return config


def _prepare_stage(config: dict) -> None:
    from tabbench_bio.predictions import prepare_splits

    prepare_splits(config)


def _predict_stage(
    config: dict,
    *,
    num_shards: int,
    shard_index: int,
    seed_index: int | None = None,
) -> None:
    from tabbench_bio.predictions import compute_predictions

    compute_predictions(
        config, seed_index=seed_index, num_shards=num_shards, shard_index=shard_index
    )


def _metrics_stage(config: dict, output_dir: Path) -> Path:
    from tabbench_bio.evaluation import compute_metrics_from_predictions
    from tabbench_bio.result_store import consolidate_results

    compute_metrics_from_predictions(config)
    result_root = output_dir
    return consolidate_results(result_root)


def _worker_environment(settings: dict, shard: int, num_shards: int) -> dict:
    env = dict(os.environ)
    env["TABLDM_LOCAL_SRC"] = str(settings["tabldm_src"])
    env["TABLDM_LOCAL_CLS_CKPT"] = str(settings["cls_ckpt"])
    env["TABLDM_LOCAL_REG_CKPT"] = str(settings["reg_ckpt"])
    env[_REEXEC_ENV] = "1"
    env["TABBENCH_BIO_CACHE"] = str(Path(settings["dataset_cache_dir"]))
    env["TABBENCH_MODEL_CPUS"] = str(settings["threads"])
    env["OMP_NUM_THREADS"] = str(settings["threads"])
    env["MKL_NUM_THREADS"] = str(settings["threads"])
    paths = [str(REPO_ROOT), str(SRC_ROOT), str(settings["tabldm_src"])]
    current = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join([*paths, *[p for p in current if p not in paths]])
    if settings["device"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["TABBENCH_FORCE_CPU"] = "1"
    else:
        tokens = _gpu_tokens()
        if tokens is not None and shard < len(tokens):
            env["CUDA_VISIBLE_DEVICES"] = tokens[shard]
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(shard)
        env.pop("TABBENCH_FORCE_CPU", None)
    env["TABLDM_LOCAL_SHARD"] = f"{shard}/{num_shards}"
    return env


def _run_worker(settings: dict) -> int:
    """Run one worker: a queue consumer, or one legacy static shard."""
    if settings.get("queue"):
        return _run_queue_worker(settings)

    from bio_local_work.register import register_model

    _prepare_runtime(settings)
    register_model(
        model_name=settings["model_name"],
        params=settings["params"],
        device=settings["device"],
    )
    config_path = _output_dir(settings) / settings["cell"] / "config.json"
    config = _load_config(config_path, settings)
    shard, num_shards = (int(part) for part in str(settings["shard"]).split("/", 1))
    _predict_stage(config, num_shards=num_shards, shard_index=shard)
    return 0


def _spawn_shards(settings: dict, output_dir: Path, num_shards: int) -> int:
    script = Path(__file__).resolve()
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    handles = []
    print(
        f"[run] spawning {num_shards} worker(s) for cell {settings['cell']} -> {output_dir}",
        flush=True,
    )
    for shard in range(num_shards):
        log_path = logs / f"worker_gpu{shard}.log"
        handle = open(log_path, "w", encoding="utf-8")
        handles.append(handle)
        cmd = [
            sys.executable,
            "-P",
            str(script),
            "run",
            "--worker",
            "--shard",
            f"{shard}/{num_shards}",
            *_settings_to_args(settings),
        ]
        proc = subprocess.Popen(
            cmd, env=_worker_environment(settings, shard, num_shards), stdout=handle, stderr=subprocess.STDOUT
        )
        procs.append(proc)
        print(f"[run] worker gpu {shard} pid={proc.pid} log={log_path}", flush=True)
    rc = 0
    for proc in procs:
        code = proc.wait()
        if code:
            rc = code
    for handle in handles:
        handle.close()
    print(f"[run] workers finished (rc={rc})", flush=True)
    return rc


# ------------------------------------------------------- shared work queue (multi-GPU)


def _unit_id(seed_index: int, dataset: str) -> str:
    """Filesystem-safe identifier for one ``(seed, dataset)`` unit."""
    return f"s{seed_index:02d}_{re.sub(r'[^A-Za-z0-9._-]+', '_', dataset)}"


def _unit_list(config: dict) -> list[dict]:
    """Every ``(seed, dataset)`` unit this cell's predictions stage has to run."""
    from tabbench_bio.seeds import get_seeds

    seeds = get_seeds(config)
    datasets = [
        *(config.get("dataset_names_classification") or []),
        *(config.get("dataset_names_regression") or []),
    ]
    return [
        {
            "id": _unit_id(seed_index, dataset),
            "seed_index": seed_index,
            "seed": seed,
            "dataset": dataset,
        }
        for dataset in datasets
        for seed_index, seed in enumerate(seeds)
    ]


def _unit_cost(dataset: str, costs: dict[str, float]) -> float:
    if dataset in costs:
        return float(costs[dataset])
    return float(costs.get(f"{dataset}_0", 0.0))


def _plan_units(config: dict, costs: dict[str, float]) -> list[dict]:
    """Order units longest-first so the heaviest work cannot end up last.

    Claiming from this order is the longest-processing-time heuristic: the big units
    start immediately, and the tail of the run is made of short units, so one card
    cannot be left grinding alone while the others idle. Units with no measured cost
    keep their roster order and go after the known-heavy ones.
    """
    units = _unit_list(config)
    for unit in units:
        unit["cost"] = _unit_cost(unit["dataset"], costs)
    known = sorted((unit for unit in units if unit["cost"] > 0.0), key=lambda u: -u["cost"])
    unknown = [unit for unit in units if unit["cost"] <= 0.0]
    return known + unknown


def _dataset_costs_from_db(
    path: Path, *, cell: str | None = None, model_name: str | None = None
) -> dict[str, float]:
    """Median recorded ``train_time_s`` per dataset from a result database."""
    from tabbench_bio.io_utils import unpack_attempt_record

    query = "SELECT dataset, record_json, record_zlib FROM attempts WHERE status = 'pass'"
    parameters: list[str] = []
    if cell is not None:
        query += " AND cell = ?"
        parameters.append(cell)
    if model_name is not None:
        query += " AND model = ?"
        parameters.append(model_name)
    samples: dict[str, list[float]] = {}
    try:
        connection = sqlite3.connect(
            Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=60
        )
    except sqlite3.Error:
        return {}
    try:
        for dataset, record_json, record_zlib in connection.execute(query, parameters):
            try:
                record = json.loads(
                    unpack_attempt_record(record_zlib) if record_zlib else record_json
                )
            except (TypeError, ValueError):
                continue
            seconds = record.get("train_time_s")
            if seconds is None:
                continue
            samples.setdefault(dataset, []).append(float(seconds))
    except sqlite3.Error:
        return {}
    finally:
        connection.close()
    return {dataset: statistics.median(values) for dataset, values in samples.items()}


def _unit_costs(settings: dict, output_dir: Path) -> dict[str, float]:
    """Per-dataset cost estimates: this run's own records first, then the baseline."""
    costs: dict[str, float] = {}
    cell = settings["cell"]
    model_name = settings["model_name"]
    candidates: list[tuple[Path, str | None]] = []
    results = Path(output_dir) / "results.sqlite"
    if results.is_file():
        candidates.append((results, model_name))
    writers = Path(output_dir) / "writers"
    if writers.is_dir():
        candidates.extend((path, model_name) for path in sorted(writers.glob("*.sqlite")))
    baseline = settings["baseline"]
    if baseline is not None and Path(baseline).is_file():
        # Other models' timings on the same cell rank dataset cost well enough for
        # ordering; only the relative weight matters here.
        candidates.append((Path(baseline), None))
    for path, model in candidates:
        for dataset, seconds in _dataset_costs_from_db(
            path, cell=cell, model_name=model
        ).items():
            costs.setdefault(dataset, seconds)
    return costs


def _unit_config(config: dict, dataset: str) -> dict:
    """A copy of the cell config with the predictions stage narrowed to one dataset.

    Only the resolved ``dataset_names_*`` keys are rewritten: the pipeline builds its
    roster from those, while the frozen ``config.json`` on disk keeps the full cell,
    so result-cell registration is unchanged.
    """
    unit_config = copy.deepcopy(config)
    classification = list(config.get("dataset_names_classification") or [])
    regression = list(config.get("dataset_names_regression") or [])
    if dataset in classification:
        unit_config["dataset_names_classification"] = [dataset]
        unit_config["dataset_names_regression"] = []
    elif dataset in regression:
        unit_config["dataset_names_classification"] = []
        unit_config["dataset_names_regression"] = [dataset]
    else:
        raise SystemExit(f"Dataset {dataset!r} is not in this cell's configured roster")
    return unit_config


def _schedule_mode(settings: dict) -> str:
    mode = str(settings.get("schedule") or SCHEDULE or "auto").lower()
    if mode not in ("auto", "dynamic", "static", "single"):
        raise SystemExit(f"Unknown schedule mode {mode!r} (auto/dynamic/static/single)")
    if mode == "auto":
        gpus = settings["n_gpus"]
        multi = settings["device"] == "gpu" and (gpus is None or int(gpus) > 1)
        return "dynamic" if multi else "single"
    return mode


def _queue_dir(output_dir: Path) -> Path:
    return Path(output_dir) / "schedule"


def _claim_unit(queue_dir: Path, unit_id: str) -> bool:
    """Atomically claim a unit; ``False`` means another worker got it first."""
    claims = Path(queue_dir) / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    try:
        handle = os.open(claims / unit_id, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()} {time.time():.0f}\n")
    return True


def _initialise_queue(queue_dir: Path, units: list[dict]) -> None:
    """Write this run's plan and drop claims left over from an earlier run."""
    queue_dir = Path(queue_dir)
    claims = queue_dir / "claims"
    if claims.is_dir():
        for path in claims.iterdir():
            path.unlink()
    claims.mkdir(parents=True, exist_ok=True)
    (queue_dir / "units.json").write_text(
        json.dumps(units, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _run_queue_worker(settings: dict) -> int:
    """Claim and run units until the queue is empty, then exit."""
    _prepare_runtime(settings)
    _register_model(settings)
    queue_dir = Path(settings["queue"])
    units = json.loads((queue_dir / "units.json").read_text(encoding="utf-8"))
    config = _load_config(_output_dir(settings) / settings["cell"] / "config.json", settings)
    failures = 0
    consecutive = 0
    for unit in units:
        if not _claim_unit(queue_dir, unit["id"]):
            continue
        try:
            _predict_stage(
                _unit_config(config, unit["dataset"]),
                num_shards=1,
                shard_index=0,
                seed_index=unit["seed_index"],
            )
            consecutive = 0
        except Exception:
            failures += 1
            consecutive += 1
            print(f"[run] unit {unit['id']} failed:\n{traceback.format_exc()}", flush=True)
            if consecutive >= 3:
                print("[run] three consecutive unit failures; stopping this worker", flush=True)
                return 1
    return 1 if failures else 0


def _spawn_queue_workers(
    settings: dict, output_dir: Path, n_workers: int, config: dict
) -> int:
    queue_dir = _queue_dir(output_dir)
    costs = _unit_costs(settings, output_dir)
    units = _plan_units(config, costs)
    if not units:
        raise SystemExit("No prediction units to run; check --datasets / --cell.")
    _initialise_queue(queue_dir, units)
    estimated = sum(unit["cost"] for unit in units)
    print(
        f"[run] {len(units)} (seed, dataset) unit(s) queued for {n_workers} GPU(s), "
        f"cell={settings['cell']}",
        flush=True,
    )
    if estimated:
        heaviest = ", ".join(f"{u['dataset']}({u['cost']:.0f}s)" for u in units[:5])
        print(
            f"[run] longest first: {heaviest}; estimated work per GPU "
            f"{estimated / n_workers / 60:.1f} min",
            flush=True,
        )
    script = Path(__file__).resolve()
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs: list[subprocess.Popen] = []
    handles: list = []
    workers: list[tuple[int, int]] = []
    for worker in range(n_workers):
        log_path = logs / f"worker_gpu{worker}.log"
        handle = open(log_path, "w", encoding="utf-8")
        handles.append(handle)
        cmd = [
            sys.executable,
            "-P",
            str(script),
            "run",
            "--worker",
            "--queue",
            str(queue_dir),
            *_settings_to_args(settings),
        ]
        proc = subprocess.Popen(
            cmd,
            env=_worker_environment(settings, worker, n_workers),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        procs.append(proc)
        workers.append((proc.pid, worker))
        print(f"[run] worker gpu {worker} pid={proc.pid} log={log_path}", flush=True)
    rc = 0
    for proc in procs:
        code = proc.wait()
        if code:
            rc = code
    for handle in handles:
        handle.close()
    claimed: dict[int, int] = {}
    claims = queue_dir / "claims"
    if claims.is_dir():
        for path in claims.iterdir():
            try:
                pid = int(path.read_text(encoding="utf-8").split()[0])
            except (IndexError, ValueError):
                continue
            claimed[pid] = claimed.get(pid, 0) + 1
    if claimed:
        print(
            "[run] units per worker -> "
            + ", ".join(f"gpu {worker}: {claimed.get(pid, 0)}" for pid, worker in workers),
            flush=True,
        )
    print(f"[run] workers finished (rc={rc})", flush=True)
    return rc


def _run_stage(settings: dict) -> int:
    output_dir = _output_dir(settings)
    if settings["worker"]:
        return _run_worker(settings)

    output_dir.mkdir(parents=True, exist_ok=True)
    _check_model_settings(settings, output_dir)
    config = _cell_config(settings)
    config_path = _ensure_cell_config(settings, config)
    config = _load_config(config_path, settings)

    if not settings["skip_prepare"]:
        print("[run] preparing dataset splits (cache warm-up)", flush=True)
        _prepare_stage(config)

    num_shards = settings["n_gpus"]
    if num_shards is None:
        num_shards = _visible_gpu_count() if settings["device"] == "gpu" else 1
    num_shards = max(1, int(num_shards))
    mode = _schedule_mode(settings)
    if num_shards == 1:
        mode = "single"
    if mode == "dynamic":
        rc = _spawn_queue_workers(settings, output_dir, num_shards, config)
        if rc:
            raise SystemExit(f"A worker failed; not running metrics on incomplete predictions (rc={rc}).")
    elif mode == "static" and settings["device"] == "gpu":
        rc = _spawn_shards(settings, output_dir, num_shards)
        if rc:
            raise SystemExit(f"A shard failed; not running metrics on incomplete predictions (rc={rc}).")
    else:
        _prepare_runtime(settings)
        _register_model(settings)
        config = _load_config(config_path, settings)
        _predict_stage(config, num_shards=1, shard_index=0)

    print("[run] computing metrics", flush=True)
    database = _metrics_stage(config, output_dir)
    print(f"[run] result database: {database}", flush=True)
    return 0


def _leaderboard_stage(settings: dict) -> int:
    from tabbench_bio.leaderboard import Leaderboard
    from tabbench_bio.result_store import merge_results

    output_dir = _output_dir(settings)
    cell = settings["cell"]
    local_sqlite = output_dir / "results.sqlite"
    if not local_sqlite.is_file():
        raise SystemExit(
            f"Missing {local_sqlite}; run the run stage first (or check --save-name/--save-root)."
        )

    source = local_sqlite
    baseline = settings["baseline"]
    if baseline is not None:
        cells = Leaderboard.sqlite_cells(baseline)
        if cell not in cells:
            raise SystemExit(
                f"Baseline {baseline} has no cell {cell!r} (available: {', '.join(cells)}). "
                "Choose a matching --cell or pass --no-baseline."
            )
        merged_dir = output_dir / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged = merged_dir / "results.sqlite"
        if merged.exists():
            merged.unlink()
        print(f"[leaderboard] merging {Path(baseline).name} + {local_sqlite.name}", flush=True)
        try:
            source = merge_results([baseline, local_sqlite], merged)
        except AssertionError as exc:
            raise SystemExit(
                f"Cannot merge with baseline {baseline}: {exc}\n"
                "The baseline was produced with different splits/datasets; "
                "use --no-baseline or a compatible baseline database."
            ) from exc
    else:
        print("[leaderboard] no baseline configured; ranking this run alone", flush=True)

    lb = Leaderboard.from_sqlite(
        source, cell=cell, metric_cache=output_dir / "fold_metrics.sqlite"
    )
    tasks = ["overall", "classification", "regression"] if settings["task"] == "overall" else [settings["task"]]
    summaries = []
    for task in tasks:
        ranking = lb.rank(task)
        summary = lb.summary(task)
        print(summary, flush=True)
        summaries.append(f"=== {task} ===\n{summary}\n")
        ranking.to_csv(output_dir / f"leaderboard_{task}.csv", index=False)
        if ranking["Elo"].notna().any():
            figure = lb.plot(task=task)
            figure.savefig(output_dir / f"leaderboard_{task}.png", dpi=150, bbox_inches="tight")
    (output_dir / "leaderboard_summary.txt").write_text("\n".join(summaries), encoding="utf-8")
    print(f"[leaderboard] outputs -> {output_dir / 'leaderboard_*.csv|png'}", flush=True)
    return 0


def _print_summary(settings: dict) -> None:
    output_dir = _output_dir(settings)
    print(f"[env]    python           : {sys.executable}")
    print(f"[model]  name             : {settings['model_name']}")
    print(f"[model]  source           : {settings['tabldm_src']}")
    print(f"[ckpt]   classification   : {settings['cls_ckpt']}")
    print(f"[ckpt]   regression       : {settings['reg_ckpt']}")
    print(f"[data]   cache            : {settings['dataset_cache_dir']}")
    print(f"[params] estimator        : {settings['params'] if settings['params'] else '{} (estimator defaults)'}")
    print(f"[eval]   cell             : {settings['cell']}; task={settings['task']}; datasets={settings['datasets'] or 'baseline cell/registry'}")
    print(f"[eval]   device           : {settings['device']}; threads={settings['threads']}; n_gpus={settings['n_gpus']}")
    print(f"[eval]   schedule         : {_schedule_mode(settings)}")
    print(f"[save]   output           : {output_dir}")
    print(f"[save]   baseline         : {settings['baseline']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "run", "leaderboard"],
        help="stage to run (default: all = run -> leaderboard)",
    )
    parser.add_argument("--python-bin", default=None)
    parser.add_argument("--tabldm-src", default=None)
    parser.add_argument("--cls-ckpt", default=None)
    parser.add_argument("--reg-ckpt", default=None)
    parser.add_argument("--dataset-cache-dir", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--save-root", default=None)
    parser.add_argument("--save-name", default=None)
    parser.add_argument("--cell", default=None)
    parser.add_argument("--task", default=None, choices=["overall", "classification", "regression"])
    parser.add_argument("--datasets", default=None, metavar="A,B")
    parser.add_argument("--device", default=None, choices=["gpu", "cpu"])
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--no-baseline", action="store_true", help="skip baseline merge on leaderboard")
    parser.add_argument("--skip-prepare", action="store_true", help="skip prepare_splits")
    parser.add_argument("--shard", default=None, metavar="G/N")
    parser.add_argument("--queue", default=None, metavar="DIR", help=argparse.SUPPRESS)
    parser.add_argument(
        "--schedule",
        default=None,
        choices=["auto", "dynamic", "static", "single"],
        help="multi-GPU task assignment: auto (default) = shared work queue when multi-GPU",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--params-json",
        default=None,
        metavar="JSON",
        help="merge a JSON object into PASSTHROUGH_PARAMS",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="override one estimator parameter; repeatable and JSON-parsed",
    )
    args = parser.parse_args()

    _bootstrap_environment()
    settings = _settings_from_args(args)
    _prepare_runtime(settings)
    runs_model = args.stage in ("all", "run")
    _validate_settings(settings, check_params=runs_model)
    if runs_model:
        _register_model(settings)
    _print_summary(settings)
    if settings["dry_run"]:
        print("[dry-run] no dataset will be executed.")
        return

    stage = args.stage
    if stage in ("all", "run"):
        rc = _run_stage(settings)
        if rc:
            raise SystemExit(rc)
    if stage in ("all", "leaderboard") and not settings["worker"]:
        rc = _leaderboard_stage(settings)
        if rc:
            raise SystemExit(rc)


if __name__ == "__main__":
    main()
