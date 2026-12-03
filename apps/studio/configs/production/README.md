# Studio Production Pipeline（6 路线 + 能力 1–9）

参考 [microsoft/qlib Online Serving](https://qlib.readthedocs.io/en/stable/component/online.html)、`AverageEnsemble`、`Rolling`/`DDG-DA`、`NestedExecutor`、Portfolio。

## 6 路线

| 路线 | 落地 |
|------|------|
| 1 决策闭环 | 日更 → 发布 signal → 回填真实收益 → 评估 IC/TopK |
| 2 标签/可买池 | `label.expression` 默认 5 日收益；主板过滤评估 |
| 3 模型集成 | LGB+XGB+CatBoost+DoubleEnsemble+Linear+DNN 日内 zscore 平均 |
| 4 Online 层 | 优先 Rolling `OnlineManager`+`TrainerR`；否则增量预测/重训 |
| 5 因子门槛 | `factor_candidates.yaml` → IC/ICIR/coverage 门控 |
| 6 职责边界 | API `/production/status.roles` |

## 能力 1–9（不打折扣接线）

| # | 能力 | CLI | 模块 |
|---|------|-----|------|
| 1 | Rolling OnlineManager | `rolling-online` | `rolling_online.py` |
| 2 | Alpha360 | `train-alpha360` / `train Alpha360` | `datasets.py` + `train_ensemble.py` |
| 3 | SoftTopk + EnhancedIndexing + riskdata | `portfolio` | `portfolio_run.py` |
| 4 | Optuna 超参 | `hyperparam` | `hyperparam.py` |
| 5 | Feature importance | `interpret` | `interpret.py` |
| 6 | 多模型族（含 DL） | `train` | `train_ensemble.py` |
| 7 | 官方 report 图 | `official-report` | `official_report.py` |
| 8 | Rolling baseline + DDG-DA | `dynamic-bench` | `dynamic_bench.py` |
| 9 | Nested decision | `nested` | `nested_day.py` |

> Nested：无 1min 数据时跑 **day NestedExecutor（TopkDropout → SoftTopk）**；有 `cn_data_1min` 时 `nested hf` 走官方 day→30min→5min。

## 命令

```bash
cd /data/ai/qlib/apps/studio
export PYTHONPATH=backend
/data/ai/qlib/.venv/bin/python scripts/production_pipeline.py status
/data/ai/qlib/.venv/bin/python scripts/production_pipeline.py daily
/data/ai/qlib/.venv/bin/python scripts/production_pipeline.py weekly
/data/ai/qlib/.venv/bin/python scripts/production_pipeline.py capabilities
/data/ai/qlib/.venv/bin/python scripts/production_pipeline.py verify-all
```

## API

- `GET /api/production/status`（含 `capabilities` 快照）
- `POST /api/production/run/daily|weekly|factor-gates|capabilities`
- `POST /api/production/run/rolling-online|train|portfolio|hyperparam|interpret|official-report|dynamic-bench|nested`

信号产物：`storage/production/signals/pred_latest.pkl`。
