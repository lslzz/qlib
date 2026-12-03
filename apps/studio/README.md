# Qlib 研究终端（apps/studio）

基于 [qlib-studio](https://github.com/ximilu0114-droid/qlib-studio)（MIT）骨架改造，作为本仓库自带前端：

- 决策终端：最新回测超额 / IR / 回撤 / 净值曲线 / TopK
- 工作台：数据路径与健康检查
- 工作流：YAML + 异步 `qrun`
- 实验中心：MLflow 浏览
- 回测分析：曲线、风险表、多 run 对比
- RD-Agent：可选

## 快速启动

```bash
# 使用仓库根目录已建好的 .venv
bash /data/ai/qlib/apps/studio/scripts/start.sh
```

- UI: http://127.0.0.1:5173  
- API: http://127.0.0.1:8000/docs  

默认对接：

- 行情：`/data/ai/qlib/qlib_data/cn_data`（实体在 `/data/ai/qlib/.qlib/qlib_data/cn_data`，`~/.qlib` 已软链到此）
- 实验：`/data/ai/qlib/examples/mlruns`
- 缓存：`/data/ai/qlib/.cache/uv`

## 协议

上游 qlib-studio 为 MIT；本目录保留其 LICENSE，并在此基础上适配 lslzz/qlib。
