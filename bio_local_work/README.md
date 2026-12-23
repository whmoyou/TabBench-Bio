# bio_local_work

TabBench-Bio 本地评测工作区，用于评测本地 Xiaomi TabLDM v2 模型（评测注册名 `tabldm_local`）。
所有可修改参数集中在 `run_tabldm_local.py` 顶部的配置区，其余部分为固定框架。

## 配置区（脚本顶部一处修改）

- `PYTHON_BIN` / `ENV_VARS`: 运行环境
- `TABLDM_SRC` / `CLS_CKPT` / `REG_CKPT`: 模型源码与本地 checkpoint
- `DATASET_CACHE_DIR`: TabBench-Bio 数据集缓存根目录
- `PASSTHROUGH_PARAMS`: estimator 透传参数字典（空 `{}` = estimator 默认参数）
- `MODEL_NAME`: 注册名（`tabldm_local`）
- `SAVE_ROOT` / `SAVE_NAME`: 保存路径与保存名
- `CELL` / `TASK` / `DATASETS`: 评测 cell、任务类型与数据集
- `DEVICE` / `THREADS` / `N_GPUS`: 运行资源
- `SCHEDULE`: 多卡任务分配方式（`auto` 默认 / `dynamic` / `static` / `single`）
  - `dynamic`：所有 `(seed, 数据集)` 单元进一个共享队列，每张卡跑完一个就领下一个；
    单元按实测耗时从重到轻排，重数据集先跑，不会出现"尾声只剩一张卡"的堆积
  - `static`：旧的 `index % n_gpus` 固定分片，仅用于复现旧结果
- `BASELINE_SQLITE`: 榜单合并基线数据库（`None` 或 `--no-baseline` 只用本地结果）

## 用法

从仓库根目录执行：

```bash
python -P bio_local_work/run_tabldm_local.py --dry-run
python -P bio_local_work/run_tabldm_local.py
python -P bio_local_work/run_tabldm_local.py run
python -P bio_local_work/run_tabldm_local.py leaderboard
python -P bio_local_work/run_tabldm_local.py --save-name my_run
python -P bio_local_work/run_tabldm_local.py --param 'enhance=false' --param 'n_estimators=4'
python -P bio_local_work/run_tabldm_local.py --params-json '{"enhance": false}'
python -P bio_local_work/run_tabldm_local.py --datasets OpenML-1138,OpenML-1088 --task overall
python -P bio_local_work/run_tabldm_local.py --cell cap_2000_n100 --task classification
```

### 参数透传

`PASSTHROUGH_PARAMS` 会作为 estimator 参数传给 `TabLDMv2Classifier` / `TabLDMv2Regressor`。
不传时使用 estimator 自身默认值。`--param KEY=VALUE` 与 `--params-json` 在运行时可覆盖，
值按 JSON 解析，解析失败则保留字符串；`enhance_options` 字典做浅合并。参数会在加载数据集前
按 estimator 构造签名校验，`model_path` 与 `device` 由框架管理，不允许透传。

### 输出

结果写入 `<SAVE_ROOT>/<SAVE_NAME>/`（`SAVE_NAME` 默认等于 `MODEL_NAME`）：

- `model_settings.json`: 本次运行的模型/ckpt/参数记录（续跑时变更会报错）
- `cap_XXX/.../config.json`: 冻结的评测配置
- `results.sqlite`: 结果数据库（含 writer bundles，可续跑）
- `merged/results.sqlite`: 与基线合并后的数据库（配置了 baseline 时）
- `leaderboard_<task>.csv` / `leaderboard_<task>.png` / `leaderboard_summary.txt`: 榜单
