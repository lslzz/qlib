# Qlib Studio 实战量化平台演进路线（实证定稿）

> 更新时间：2026-12-18  
> 生产基线：Dream-5 v3 冠军（Alpha158Promoted 159 维 + `valid_icir_rank_gauss` + `EMA2`，近 1 年主板 ICIR `0.414` / RankICIR `0.415`）。  
> 实证回测区间：`2025-01-02 ~ 2026-12-17`（475 交易日，扣双边 `0.24%` 成本，涨停跳过、跌停强持、零前视）。

---

## 第一阶段（P0 · 已落地）：周频组合风控 + 持仓调仓闭环 + 实战执行台

### 475 天 A/B 实证核心结论（已推翻拍脑袋假设）
1. **周频 `TopkDropout` 全面优于日频小池换仓**：每周五 14:45 校验 + 14:50 调仓，天然对齐 `Ref($close, -5)/Ref($close, -1) - 1` 标签并大幅压缩换手成本。
2. **行业上限必须宽松（`L2 <= 2~3`），严禁小组合硬限 `=1`**：实测 Top5 硬限 `L2 <= 1` 会砍掉领涨主线 Alpha（年化跌至 `-9.3%`），放宽至 `L2 <= 2` 则年化回升至 `+9.0%`。
3. **因果市况动态仓位（`95%/70%/45%/30%`）+ 20 日逆波动率配权**：在 Top10/Top15 周频组合上将最大回撤从 `-28%` 压至 **`-10.2% ~ -11.6%`**，卡玛飙升至 **`0.95 ~ 0.96`**（超过官方 50 只满仓组合）。
4. **已砍掉低收益/负收益设计**：移除 `-8%` 紧止损（实证腰斩收益）与 1 分钟高频早盘信号灯（直接用每周五 14:45 尾盘统一校验替代）。

### 已落地模块与验收状态
- [x] **离线全 A 股三级行业服务**（`backend/app/services/industry_service.py`）：对接东财 `RPT_F10_BASIC_ORGINFO`，4.6 秒拉取全市场三级行业并原子落盘 `storage/production/state/industry_map.json`。
- [x] **持久化实盘/影子账本表**（`backend/app/db/models.py`）：新增 `portfolio_configs`、`portfolio_positions`、`portfolio_trades`、`portfolio_nav_snapshots`。
- [x] **周频组合调仓引擎**（`backend/app/services/rebalance_service.py` + `backend/app/api/portfolio.py`）：
  - 内置 3 档实证预设：`极简 5 只 (Drop2, L2<=2)` / `黄金 10 只 (Drop3, L2<=2，默认)` / `稳健 15 只 (Drop4, L2<=3)`；
  - 因果 4 档市况仓位总闸 + 20 日逆波动率权重 + 单票上限封顶；
  - **14:45 实时涨跌停校验**（跌停自动锁定不强卖、涨停自动顺延下一候选股）+ 100 股整手下单测算 + 风控跳过透明日志；
  - 一键确认执行同步账本、手写持仓录入/编辑、成交流水与净值快照。
- [x] **前端正式实战执行台重构**（`DecisionDesk.tsx` + `PositionModal.tsx` + `RadarBoard.tsx` + 导航收口）：
  - 默认首页升级为三段式组合执行台（市况总闸 + 调仓执行单 + 行业集中度 & 影子净值图）；
  - 合并精简“选股雷达 & 自选”，清理工程调试噪音标签。
- [x] **单元测试补齐**（`tests/test_industry_and_portfolio.py`）：全量后端单测 75 项通过。

---

## 第二阶段（P1 · 已落地）：零前视财务排雷 + 行业相对因子门控 + 每日净值自动闭环

- [x] **下单前实时财务排雷（零前视，不做无 PIT 历史财报库）**（`backend/app/services/fundamental_risk.py`）：
  - 对接东财数据中心批量查询本周拟买/持有标的的最新季报（归母/扣非净利、同比增速、ROE、资产负债率，含金融行业高负债豁免）与股权质押率，6 小时本地+内存缓存，单批 <1 秒；
  - 前端实战执行台买入与持仓表直观展示 `财务健康 / 财务提示 / 财务红灯` 徽标与摘要。
- [x] **基于本地日频 bin + 行业库的行业相对动量 & 微结构因子双窗门控验证**（`backend/app/services/production/industry_factors.py`）：
  - 252 日 + 40 日双窗真实主板实证结果已落盘 `storage/production/reports/industry_factors_gate.json`：
    - 证伪行业相对追涨（`ind_rel_ret_5d/20d` 为负 IC）；
    - 验证行业内短期反转 `ind_rel_rev_5d`（近 40d IC `+0.0572`、与冠军相关 `-0.002`）与微结构量价背离 `neg_pv_corr_10`（RankICIR `+0.199`、近 40d IC `+0.0618`、与冠军相关 `-0.034`）具备高正交潜力；
    - 已将 4 个零前视微结构候选因子加入 `configs/production/factor_candidates.yaml` 纳入每日门控筛选（严格遵守“门控通过才晋升”原则，不盲目污染现役冠军）。
- [x] **每日收盘净值快照自动闭环**（`rebalance_service.record_daily_nav_snapshot` + `evolve.py` + `POST /api/portfolio/snapshot`）：
  - 每日 `run_evolve_daily()` 自动幂等记录实盘账本净值点；前端净值对比图自动叠加「我的实盘账本」曲线与 Dream-5 影子策略、沪深 300 同图跟踪误差。
