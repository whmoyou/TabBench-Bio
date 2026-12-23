#!/usr/bin/env bash
# =============================================================================
# TabBench-Bio 本地 TabLDM 评测执行脚本 (tabldm_local)
#
# 用法:
#   bash bio_local_work/run_tabldm_local.sh
#   bash bio_local_work/run_tabldm_local.sh --dry-run
#   bash bio_local_work/run_tabldm_local.sh run --save-name my_run
#   bash bio_local_work/run_tabldm_local.sh leaderboard
#   SAVE_NAME=my_run DEVICE=cpu bash bio_local_work/run_tabldm_local.sh run
#   PARAMS_JSON='{"enhance": false}' bash bio_local_work/run_tabldm_local.sh run
#   bash bio_local_work/run_tabldm_local.sh run --param 'enhance=false'
#
# 所有可修改默认值都在下面用环境变量定义, 也可以在命令行直接传参,
# 命令行参数最终追加到 python 脚本参数 (优先级最高)。
# 说明: 所有参数同时支持修改本文件顶部默认值或运行时用环境变量覆盖。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

# ------------------------------ 可修改默认值 ------------------------------
# 1) 运行环境
PYTHON_BIN="${PYTHON_BIN:-/mnt/ai-car-miks/wanghong17/opensource/benchmark_down/TabBench-Bio/.venvs/tabldm/bin/python}"

# 2) 模型代码与 checkpoint
TABLDM_SRC="${TABLDM_SRC:-/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm}"
CLS_CKPT="${CLS_CKPT:-/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm/results/ckpt/cls-18000.eval.ckpt}"
REG_CKPT="${REG_CKPT:-/mnt/ai-car-miks/wanghong17/open_source_prep/xiaomi-tabldm/results/ckpt/reg-18000.eval.ckpt}"

# 3) 数据集缓存
DATASET_CACHE_DIR="${DATASET_CACHE_DIR:-/mnt/ai-car-miks/wanghong17/opensource/benchmark_down/TabBench-Bio/datasets}"

# 4) 透传参数 (JSON 对象字符串, 留空 = estimator 默认参数)
PARAMS_JSON="${PARAMS_JSON:-}"

# 5) 评测注册名称
MODEL_NAME="${MODEL_NAME:-tabldm_local}"

# 6) 保存路径与保存名
SAVE_ROOT="${SAVE_ROOT:-/mnt/ai-car-miks/wanghong17/model_eval_result/tabbench-bio/test_first1222/outputs}"
SAVE_NAME="${SAVE_NAME:-}"

# 7) 评测设置
CELL="${CELL:-cap_10000_n100}"
TASK="${TASK:-overall}"
# 逗号分隔的数据集名, 留空 = 使用基线 cell 数据集/当前注册表全部启用数据集
DATASETS="${DATASETS:-}"

# 8) 本地运行资源
DEVICE="${DEVICE:-gpu}"
THREADS="${THREADS:-16}"
# 留空 = 使用当前可见 GPU 数; 设为 1 表示单进程
N_GPUS="${N_GPUS:-}"
# 多卡任务分配方式: auto (默认, 多卡时动态领取) / dynamic / static / single
#   dynamic: 共享队列, 每张卡跑完一个 (seed, 数据集) 单元就领下一个, 重任务先跑,
#            不会出现"最后只剩一张卡在跑"的堆积
#   static : 旧的 index % n_gpus 固定分片, 仅供复现旧结果
SCHEDULE="${SCHEDULE:-auto}"

# 9) 榜单基线
BASELINE_SQLITE="${BASELINE_SQLITE:-/mnt/ai-car-miks/wanghong17/opensource/benchmark_down/TabBench-Bio/benchmark3.0/results.sqlite}"

# 10) 布尔开关 (1 = 开启, 0/空 = 关闭)
NO_BASELINE="${NO_BASELINE:-0}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
DRY_RUN="${DRY_RUN:-0}"

STAGE="${STAGE:-all}"

# ------------------------------ 参数组装 ------------------------------
if [[ $# -gt 0 && ( "$1" == "all" || "$1" == "run" || "$1" == "leaderboard" ) ]]; then
    STAGE="$1"
    shift
fi

ARGS=("$STAGE")
[[ -n "$PYTHON_BIN" ]] && ARGS+=(--python-bin "$PYTHON_BIN")
[[ -n "$TABLDM_SRC" ]] && ARGS+=(--tabldm-src "$TABLDM_SRC")
[[ -n "$CLS_CKPT" ]] && ARGS+=(--cls-ckpt "$CLS_CKPT")
[[ -n "$REG_CKPT" ]] && ARGS+=(--reg-ckpt "$REG_CKPT")
[[ -n "$DATASET_CACHE_DIR" ]] && ARGS+=(--dataset-cache-dir "$DATASET_CACHE_DIR")
[[ -n "$PARAMS_JSON" ]] && ARGS+=(--params-json "$PARAMS_JSON")
[[ -n "$MODEL_NAME" ]] && ARGS+=(--model-name "$MODEL_NAME")
[[ -n "$SAVE_ROOT" ]] && ARGS+=(--save-root "$SAVE_ROOT")
[[ -n "$SAVE_NAME" ]] && ARGS+=(--save-name "$SAVE_NAME")
[[ -n "$CELL" ]] && ARGS+=(--cell "$CELL")
[[ -n "$TASK" ]] && ARGS+=(--task "$TASK")
[[ -n "$DATASETS" ]] && ARGS+=(--datasets "$DATASETS")
[[ -n "$DEVICE" ]] && ARGS+=(--device "$DEVICE")
[[ -n "$THREADS" ]] && ARGS+=(--threads "$THREADS")
[[ -n "$N_GPUS" ]] && ARGS+=(--gpus "$N_GPUS")
[[ -n "$SCHEDULE" ]] && ARGS+=(--schedule "$SCHEDULE")
if [[ "$NO_BASELINE" == "1" ]]; then
    ARGS+=(--no-baseline)
elif [[ -n "$BASELINE_SQLITE" ]]; then
    ARGS+=(--baseline "$BASELINE_SQLITE")
fi
[[ "$SKIP_PREPARE" == "1" ]] && ARGS+=(--skip-prepare)
[[ "$DRY_RUN" == "1" ]] && ARGS+=(--dry-run)

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src:$TABLDM_SRC${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON_BIN" -P "$SCRIPT_DIR/run_tabldm_local.py" "${ARGS[@]}" "$@"
