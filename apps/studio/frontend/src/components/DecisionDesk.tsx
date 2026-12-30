import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  deletePortfolioPosition,
  executePortfolioRebalance,
  fetchPortfolioDashboard,
  fetchProductionStatus,
  recordPortfolioSnapshot,
  refreshIndustryMap,
  updatePortfolioConfig,
} from "../api/client";
import type {
  EventRiskInfo,
  FundamentalRiskInfo,
  PortfolioDashboardResponse,
  ProductionStatus,
  RebalanceHoldItem,
} from "../types/api";
import { blockLabel, CacheBadge, priceSourceLabel, ProvenanceLine, shortId } from "./EvidenceInfo";
import DecisionLog from "./DecisionLog";
import PipelineStatusCard from "./PipelineStatusCard";
import PositionModal from "./PositionModal";

function fmtShare(v: number | null | undefined): string {
  return v == null ? "—" : `${(v * 100).toFixed(0)}%`;
}

const EVIDENCE_GAP: Record<string, string> = {
  no_report: "尚未生成",
  other_preset: "报告对应其他档位",
  protocol: "报告协议已过期",
  params: "参数已变化",
  scope: "股票池已变化",
  release: "信号版本不同",
  data_version: "行情版本不同",
  detail_missing: "缺少明细",
  summary_mismatch: "汇总与明细不一致",
  unreadable: "报告损坏",
  status: "回放未成功",
};

function evidenceGap(reason: string): string {
  return EVIDENCE_GAP[reason.split(":")[0]] || reason;
}

const EVIDENCE_KIND: Record<string, string> = {
  forward_ledger: "前瞻记录",
  mixed_forward_and_replay: "前瞻与回放混合",
  research_replay: "研究回放",
  legacy_unverified: "旧版未核验",
};
const TRADE_SOURCE: Record<string, string> = { manual: "手录", simulated: "模拟", legacy_unknown: "历史未标注" };

function newIdempotencyKey(): string {
  const b = crypto.getRandomValues(new Uint8Array(12));
  return `desk-${Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("")}`;
}

function fmtMoney(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `¥${v.toLocaleString("zh-CN", { maximumFractionDigits: 0 })}`;
}

function fmtPct(v: number | null | undefined, digits = 1, signed = true): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const sign = signed && v > 0 ? "+" : "";
  return `${sign}${(v * 100).toFixed(digits)}%`;
}

function tone(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v) || v === 0) return "text-on-surface";
  return v > 0 ? "text-gain" : "text-loss";
}

function code6(inst: string): string {
  return inst.replace(/^SH|^SZ|^BJ/, "");
}

function regimeTone(regime?: string): { pill: string; border: string; text: string } {
  if (regime === "bull" || regime === "full") {
    return { pill: "bg-gain/15 text-gain border-gain/30", border: "border-gain/50", text: "text-gain" };
  }
  if (regime === "bear") {
    return { pill: "bg-loss/15 text-loss border-loss/30", border: "border-loss/50", text: "text-loss" };
  }
  if (regime === "defensive") {
    return { pill: "bg-tertiary/15 text-tertiary border-tertiary/30", border: "border-tertiary/50", text: "text-tertiary" };
  }
  return { pill: "bg-primary/15 text-primary border-primary/30", border: "border-primary/50", text: "text-primary" };
}

function FundamentalBadge({ info }: { info?: FundamentalRiskInfo }) {
  if (!info || info.level === "UNKNOWN") {
    return <span className="text-[10px] text-on-surface-variant">待校验</span>;
  }
  const cls =
    info.level === "RED"
      ? "bg-loss/20 text-loss border-loss/40"
      : info.level === "YELLOW"
        ? "bg-tertiary/20 text-tertiary border-tertiary/40"
        : "bg-gain/15 text-gain border-gain/30";
  return (
    <div title={info.summary} className="space-y-0.5">
      <span className={`inline-block px-1.5 py-0.5 rounded border text-[10px] font-medium ${cls}`}>
        {info.label}
      </span>
      <div className="text-[10px] font-label-mono text-on-surface-variant truncate max-w-[175px]">
        {info.roe != null ? `ROE ${info.roe.toFixed(1)}%` : info.report_name || "—"}
        {info.profit_yoy != null
          ? ` · 净利${info.profit_yoy >= 0 ? "+" : ""}${info.profit_yoy.toFixed(0)}%`
          : ""}
      </div>
    </div>
  );
}

function EventRiskBadge({ info }: { info?: EventRiskInfo }) {
  if (!info || info.level === "UNKNOWN") {
    return null;
  }
  const cls =
    info.level === "RED"
      ? "bg-loss/20 text-loss border-loss/40"
      : info.level === "YELLOW"
        ? "bg-tertiary/20 text-tertiary border-tertiary/40"
        : "bg-gain/10 text-gain/90 border-gain/25";
  const topEvent = info.events?.[0];
  return (
    <div title={info.summary} className="space-y-0.5">
      <span className={`inline-block px-1.5 py-0.5 rounded border text-[10px] font-medium ${cls}`}>
        {info.label}
      </span>
      {topEvent && (
        <div className="text-[10px] text-tertiary truncate max-w-[195px]">
          {topEvent.url ? (
            <a
              href={topEvent.url}
              target="_blank"
              rel="noreferrer"
              className="hover:underline"
              title={`${topEvent.date} · ${topEvent.source} · ${topEvent.title}`}
            >
              {topEvent.category_label}：{topEvent.title}
            </a>
          ) : (
            <span>
              {topEvent.category_label}：{topEvent.title}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

interface EditableOrder {
  key: string;
  side: "SELL" | "BUY";
  action: string;
  instrument: string;
  name: string;
  l2: string;
  l2Slot?: string;
  rank: number | null;
  percentile: number | null;
  shares: number;
  price: number;
  change: number | null;
  targetWeight?: number;
  limitStatus: string;
  reason: string;
  riskNote?: string;
  fundamental?: FundamentalRiskInfo;
  eventRisk?: EventRiskInfo;
  heldDays?: number;
  pnlPct?: number | null;
  selected: boolean;
  executable: boolean;
  quotePrice: number;
  priceTime?: string | null;
  priceSource?: string | null;
  fee?: string;
  planShares: number;
  priceNote?: string | null;
  valuationUse?: string | null;
}

export default function DecisionDesk() {
  const [dash, setDash] = useState<PortfolioDashboardResponse | null>(null);
  const [prod, setProd] = useState<ProductionStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [checkingLive, setCheckingLive] = useState(false);
  const [savingCfg, setSavingCfg] = useState(false);
  const [executing, setExecuting] = useState(false);
  const [refreshingInd, setRefreshingInd] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  // Capital / cash inline editor
  const [editingCapital, setEditingCapital] = useState(false);
  const [capInput, setCapInput] = useState("300000");
  const [cashInput, setCashInput] = useState("300000");

  // Position modal
  const [posModalOpen, setPosModalOpen] = useState(false);
  const [editingPos, setEditingPos] = useState<RebalanceHoldItem | null>(null);

  // Order edits & tab state
  const [orders, setOrders] = useState<EditableOrder[]>([]);
  const [activeTab, setActiveTab] = useState<"orders" | "holds" | "trades">("orders");
  const [showSkipped, setShowSkipped] = useState(false);

  const [fillMode, setFillMode] = useState<"simulated" | "manual">("simulated");
  const [filledAt, setFilledAt] = useState("");
  const [tradeDate, setTradeDate] = useState("");
  const [attempts, setAttempts] = useState(0);
  const [tradeFilter, setTradeFilter] = useState<"all" | "simulated" | "manual">("all");
  const [now, setNow] = useState(() => Date.now());
  const loadSeq = useRef(0);
  const pending = useRef<{ sig: string; key: string } | null>(null);
  const submitting = useRef(false);

  const hydrateOrders = useCallback((d: PortfolioDashboardResponse) => {
    const list: EditableOrder[] = [];
    for (const s of d.plan.sells) {
      list.push({
        key: `SELL-${s.instrument}`,
        side: "SELL",
        action: s.action,
        instrument: s.instrument,
        name: s.name,
        l2: s.l2,
        rank: s.rank,
        percentile: s.percentile,
        shares: s.order_shares,
        price: s.price,
        change: s.change,
        limitStatus: s.limit_status,
        reason: s.reason,
        heldDays: s.held_days,
        pnlPct: s.pnl_pct,
        selected: true,
        executable: !!s.executable,
        quotePrice: s.price,
        priceTime: s.price_time,
        priceSource: s.price_source,
        planShares: s.order_shares,
        priceNote: s.price_note || blockLabel(s.price_code),
        valuationUse: s.valuation_use,
      });
    }
    for (const b of d.plan.buys) {
      list.push({
        key: `BUY-${b.instrument}`,
        side: "BUY",
        action: b.action,
        instrument: b.instrument,
        name: b.name,
        l2: b.l2,
        l2Slot: b.l2_slot,
        rank: b.rank,
        percentile: b.percentile,
        shares: b.order_shares,
        price: b.price,
        change: b.change,
        targetWeight: b.target_weight,
        limitStatus: b.limit_status,
        reason: b.reason,
        riskNote: b.risk_note,
        fundamental: b.fundamental,
        eventRisk: b.event_risk,
        selected: true,
        executable: !!b.executable,
        quotePrice: b.price,
        priceTime: b.price_time,
        priceSource: b.price_source,
        planShares: b.order_shares,
        priceNote: b.price_note || blockLabel(b.price_code),
        valuationUse: b.valuation_use,
      });
    }
    setOrders(list);
  }, []);

  const load = useCallback(
    async (liveCheck = false, refresh = false) => {
      const mine = ++loadSeq.current;
      setCheckingLive(liveCheck);
      setError(null);
      void fetchProductionStatus()
        .then(setProd)
        .catch(() => setProd(null));
      try {
        const res = await fetchPortfolioDashboard(liveCheck, refresh);
        if (mine !== loadSeq.current) return;
        setDash(res);
        setCapInput(String(Math.round(res.config.total_capital)));
        setCashInput(String(Math.round(res.config.cash_balance)));
        hydrateOrders(res);
        if (liveCheck) {
          setToast("已完成 14:45 实时盘口、财务与近 7 日公告/事件校验，调仓清单已按最新状态更新");
        }
      } catch (e) {
        if (mine === loadSeq.current) setError(e instanceof Error ? e.message : "加载实战组合台失败");
      } finally {
        if (mine === loadSeq.current) {
          setLoading(false);
          setCheckingLive(false);
        }
      }
    },
    [hydrateOrders],
  );

  useEffect(() => {
    void load(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 15000);
    return () => window.clearInterval(t);
  }, []);

  const handleConfigChange = async (
    patch: Parameters<typeof updatePortfolioConfig>[0],
    msg?: string,
  ) => {
    setSavingCfg(true);
    setToast(null);
    setError(null);
    try {
      await updatePortfolioConfig(patch);
      await load(false);
      if (msg) setToast(msg);
    } catch (e) {
      setError(e instanceof Error ? e.message : "策略参数更新失败");
    } finally {
      setSavingCfg(false);
    }
  };

  const handleSaveCapital = async () => {
    const cap = Number(capInput);
    const cash = Number(cashInput);
    if (!Number.isFinite(cap) || cap < 10000) {
      setError("总资金须不少于 ¥10,000");
      return;
    }
    if (!Number.isFinite(cash) || cash < 0) {
      setError("可用现金不能为负");
      return;
    }
    setEditingCapital(false);
    await handleConfigChange(
      { total_capital: cap, cash_balance: cash },
      "资金与现金余额已更新，已重新测算 100 股整手清单",
    );
  };

  const handleRefreshIndustry = async () => {
    setRefreshingInd(true);
    setToast(null);
    try {
      const res = await refreshIndustryMap();
      setToast(`已更新全 A 股行业库（共 ${res.count} 只）`);
      await load(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "行业库刷新失败");
    } finally {
      setRefreshingInd(false);
    }
  };

  const updateOrderField = (
    key: string,
    patch: Partial<Pick<EditableOrder, "selected" | "shares" | "price" | "fee">>,
  ) => {
    setOrders((prev) => prev.map((o) => (o.key === key ? { ...o, ...patch } : o)));
  };

  const selectedOrders = useMemo(
    () => orders.filter((o) => o.selected && o.shares > 0 && o.price > 0),
    [orders],
  );

  const selectedStats = useMemo(() => {
    let sellAmt = 0;
    let buyAmt = 0;
    let fees = 0;
    for (const o of selectedOrders) {
      const amt = o.shares * o.price;
      const manualFee = fillMode === "manual" && o.fee ? Number(o.fee) : null;
      if (o.side === "SELL") {
        sellAmt += amt;
        fees += manualFee ?? Math.max(5, amt * 0.0013);
      } else {
        buyAmt += amt;
        fees += manualFee ?? Math.max(5, amt * 0.0003);
      }
    }
    const baseCash = dash?.config.cash_balance ?? 0;
    return {
      sellAmt,
      buyAmt,
      fees,
      postCash: baseCash + sellAmt - buyAmt - fees,
    };
  }, [selectedOrders, dash, fillMode]);

  const changeFillMode = (mode: "simulated" | "manual") => {
    setFillMode(mode);
    if (mode === "simulated")
      setOrders((prev) => prev.map((o) => ({ ...o, price: o.quotePrice, shares: o.planShares, fee: undefined })));
  };

  const handleExecuteAll = async () => {
    if (selectedOrders.length === 0 || submitting.current) return;
    const manual = fillMode === "manual";
    const binding = dash?.plan.binding;
    if (manual ? !tradeDate : !binding?.plan_id) return;
    const stamp = manual && filledAt ? `${tradeDate} ${filledAt.slice(0, 5)}:00` : undefined;
    const body = {
      ...(manual
        ? { trade_date: tradeDate }
        : {
            plan_id: binding!.plan_id!,
            release_id: binding!.release_id!,
            scores_release_id: binding!.scores_release_id!,
            signal_asof: binding!.signal_asof!,
            review_deadline: binding!.review_deadline!,
            account_version: binding!.account_version!,
          }),
      source: fillMode,
      orders: selectedOrders.map((o) => ({
        instrument: o.instrument,
        name: o.name,
        side: o.side,
        shares: o.shares,
        price: o.price,
        reason: o.reason,
        ...(manual && o.fee ? { commission: Number(o.fee) } : {}),
        ...(stamp ? { filled_at: stamp } : {}),
      })),
    };
    const sig = JSON.stringify(body);
    // A retry of the same batch reuses its key so the ledger books it once.
    if (pending.current?.sig !== sig) pending.current = { sig, key: newIdempotencyKey() };
    submitting.current = true;
    setExecuting(true);
    setError(null);
    setToast(null);
    try {
      const res = await executePortfolioRebalance({ ...body, idempotency_key: pending.current.key });
      pending.current = null;
      const notes = [
        ...(res.clipped || []).map((c) => `${code6(c.instrument)} 裁切为 ${c.filled}/${c.requested} 股`),
        ...res.skipped.map((s) => `${code6(s.instrument)} 跳过：${s.reason}`),
      ];
      await load(false);
      setToast(
        (res.duplicate
          ? "该批订单已记录过，账本未重复写入"
          : `已记录 ${res.executed_count} 笔${TRADE_SOURCE[fillMode]}成交 · 当前持仓 ${res.position_count} 只 · 现金 ${fmtMoney(res.cash_balance)}`) +
          (notes.length ? ` · ${notes.join("；")}` : ""),
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : "执行写入账本失败");
    } finally {
      submitting.current = false;
      setExecuting(false);
      setAttempts((n) => n + 1);
    }
  };

  const handleDeletePosition = async (inst: string, name: string) => {
    try {
      await deletePortfolioPosition(inst);
      setToast(`已从持仓账本移除 ${name}`);
      await load(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "删除持仓失败");
    }
  };

  const handleRecordSnapshot = async () => {
    setToast(null);
    try {
      const res = await recordPortfolioSnapshot();
      setToast(
        [
          `${res.unchanged ? "净值未变化" : "已记录"} ${res.snap_date} 收盘净值 · 总资产 ${fmtMoney(res.total_equity)}（${res.position_count} 只持仓）`,
          res.revision ? `修订 ${res.revision}` : "",
          Object.keys(res.stale_marks || {}).length
            ? `陈旧估值 ${Object.entries(res.stale_marks || {}).map(([i, d]) => `${code6(i)}@${d}`).join("、")}`
            : "",
          res.benchmark_status === "unavailable" ? "基准缺失，超额不可用" : "",
        ]
          .filter(Boolean)
          .join(" · "),
      );
      await load(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : "记录净值快照失败");
    }
  };

  const mergedCurves = useMemo(() => {
    const shadowCurves = dash?.shadow.curves || [];
    const navByDate = new Map<string, number>();
    for (const pt of dash?.account_nav || []) {
      navByDate.set(pt.date, pt.nav);
    }
    return shadowCurves.map((c) => ({
      ...c,
      account_nav: navByDate.get(c.date) ?? null,
    }));
  }, [dash]);

  const sellOrders = orders.filter((o) => o.side === "SELL");
  const buyOrders = orders.filter((o) => o.side === "BUY");
  const currentPreset = dash?.presets.find((p) => p.id === dash.config.preset);
  const evidence = currentPreset?.evidence || null;
  const presetRef = currentPreset?.backtest_ref
    ? dash?.config.use_market_regime
      ? currentPreset.backtest_ref.regime_on
      : currentPreset.backtest_ref.full_invest
    : null;
  const initialized = !!dash?.config.initialized;
  const locked = savingCfg || !initialized;
  const unpriced = fillMode === "simulated" ? selectedOrders.filter((o) => !o.executable) : [];
  const binding = dash?.plan.binding;
  // Server stamps are exchange-local (Asia/Shanghai) wall time.
  const deadline = binding?.review_deadline ? Date.parse(`${binding.review_deadline.replace(" ", "T")}+08:00`) : NaN;
  const planBlock =
    fillMode !== "simulated"
      ? tradeDate
        ? ""
        : "请填写实际成交日期"
      : !binding?.plan_id
        ? blockLabel(binding?.blocked) || "服务端未签发可成交计划"
        : now >= deadline
          ? blockLabel("expired")
          : unpriced.length
            ? `所选订单不可成交：${unpriced.map((o) => `${code6(o.instrument)} ${o.priceNote || "缺少可成交报价"}`).join("；")}`
            : "";
  const cashShort = selectedStats.postCash < 0;
  const shownTrades = (dash?.trades || []).filter((t) => tradeFilter === "all" || t.source === tradeFilter);
  const priceInput = (o: EditableOrder) => (
    <>
      <input
        type="number"
        step="0.01"
        value={o.price}
        disabled={fillMode === "simulated"}
        aria-label={`${o.name} 成交价`}
        onChange={(e) => updateOrderField(o.key, { price: Math.max(0.01, Number(e.target.value)) })}
        className="w-20 text-right bg-surface-container-low border border-outline-variant rounded px-1.5 py-0.5 font-label-mono disabled:opacity-70"
      />
      {fillMode === "manual" ? (
        <input
          type="number"
          min={0}
          step="0.01"
          placeholder="税费(选填)"
          aria-label={`${o.name} 税费`}
          value={o.fee ?? ""}
          onChange={(e) => updateOrderField(o.key, { fee: e.target.value })}
          className="mt-1 block ml-auto w-20 text-right text-[10px] bg-surface-container-low border border-outline-variant rounded px-1.5 py-0.5 font-label-mono"
        />
      ) : (
        <div className={`text-[10px] mt-0.5 ${o.executable ? "text-on-surface-variant" : "text-tertiary"}`}>
          {priceSourceLabel(o.priceSource)} {o.priceTime?.slice(11, 16) || o.priceTime || ""}
          {!o.executable && (
            <div>
              {o.valuationUse === "close" ? "收盘估值 · " : ""}
              {o.priceNote || "不可成交"}
            </div>
          )}
        </div>
      )}
    </>
  );
  const rTone = regimeTone(dash?.regime.regime);
  const evalIc = prod?.latest_eval?.ic_main_board?.icir;

  return (
    <div className="space-y-5 -mt-2">
      {/* 1. Top Command Bar: Signal Health + Schedule + Primary Actions */}
      <section className="relative overflow-hidden rounded-xl border border-outline-variant bg-surface-container-lowest">
        <div
          className="absolute inset-0 opacity-35 pointer-events-none bg-terminal-grid bg-grid"
          aria-hidden
        />
        <div className="relative p-4 md:p-5 flex flex-col xl:flex-row xl:items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-label-mono text-[11px] tracking-[0.22em] text-primary">
                QLIB · QUANT EXECUTION DESK
              </span>
              <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] border border-gain/30 bg-gain/10 text-gain">
                <span className="h-1.5 w-1.5 rounded-full bg-gain" />
                Dream-5 v3
                {typeof evalIc === "number" ? ` · ICIR ${evalIc.toFixed(3)}` : ""}
              </span>
              {dash?.plan.schedule && (
                <span
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] border ${
                    dash.plan.schedule.is_rebalance_day
                      ? "border-gain/40 bg-gain/15 text-gain font-medium"
                      : "border-outline-variant bg-surface-container-low text-on-surface-variant"
                  }`}
                >
                  <span className="material-symbols-outlined text-[13px]">
                    {dash.plan.schedule.is_rebalance_day ? "schedule" : "hourglass_empty"}
                  </span>
                  {dash.plan.schedule.is_rebalance_day
                    ? "今日周五 · 14:45 调仓窗口"
                    : `${dash.plan.schedule.today_weekday} · 距周五调仓 ${dash.plan.schedule.days_until_rebalance} 天`}
                </span>
              )}
            </div>
            <h3 className="text-2xl font-semibold tracking-tight text-on-surface">
              实战组合执行台
            </h3>
            <p className="text-xs text-on-surface-variant">
              信号日{" "}
              <span className="font-label-mono text-on-surface">
                {dash?.plan.signal_asof || "—"}
              </span>
              {" · "}
              {dash?.plan.schedule.window_hint || "每周五 14:45 实时校验，14:50 按 100 股整手统一调仓"}
              {dash?.industry_meta?.count
                ? ` · 行业库 ${dash.industry_meta.count} 只`
                : ""}
            </p>
            {dash && (
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-on-surface-variant">
                <span className="font-label-mono" title={dash.release_id || ""}>
                  信号版本 {shortId(dash.release_id)}
                </span>
                <CacheBadge cache={dash.cache} />
                <button onClick={() => void load(false, true)} className="text-primary hover:underline">
                  重新计算
                </button>
              </div>
            )}
            {dash && (
              <div className="flex flex-wrap items-center gap-2 text-[11px] text-on-surface-variant">
                <ProvenanceLine provenance={dash.plan.provenance} />
                {dash.plan.universe && (
                  <span>
                    {dash.plan.universe.label || dash.plan.universe.pool || "执行池"} {dash.plan.universe.size} 只
                    {dash.plan.universe.membership && dash.plan.universe.membership !== "verified" && (
                      <span className="text-tertiary" title={dash.plan.universe.membership}>
                        {" "}· 名单未核验，仅为可观察截面
                      </span>
                    )}
                  </span>
                )}
                {dash.plan.market_phase && <span>{blockLabel(dash.plan.market_phase)}</span>}
                {dash.account_version && (
                  <span className="font-label-mono" title={dash.account_version}>
                    账户 {dash.account_version.slice(0, 12)}
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => void load(true)}
              disabled={checkingLive || loading}
              className="bg-primary text-on-primary px-3.5 py-2 rounded-md text-xs font-medium hover:opacity-90 disabled:opacity-50 flex items-center gap-1.5 shadow-sm"
            >
              <span className="material-symbols-outlined text-[16px]">verified</span>
              {checkingLive ? "校验盘口与公告…" : "14:45 盘口 & 公告校验"}
            </button>
            <button
              onClick={() => {
                setEditingPos(null);
                setPosModalOpen(true);
              }}
              disabled={!initialized}
              title={initialized ? "" : "请先初始化账户"}
              className="border border-outline-variant bg-surface-container px-3 py-2 rounded-md text-xs text-on-surface hover:bg-surface-container-low flex items-center gap-1 disabled:opacity-40"
            >
              <span className="material-symbols-outlined text-[15px]">add_circle</span>
              录入持仓
            </button>
            <button
              onClick={handleRefreshIndustry}
              disabled={refreshingInd}
              className="border border-outline-variant bg-surface-container px-3 py-2 rounded-md text-xs text-on-surface-variant hover:text-on-surface hover:bg-surface-container-low flex items-center gap-1 disabled:opacity-50"
            >
              <span className="material-symbols-outlined text-[15px]">category</span>
              {refreshingInd ? "刷新行业…" : "刷新行业库"}
            </button>
          </div>
        </div>
      </section>

      {toast && (
        <div className="rounded-lg border border-gain/35 bg-gain/10 px-4 py-2.5 text-xs text-gain flex items-center justify-between">
          <span>{toast}</span>
          <button onClick={() => setToast(null)} className="opacity-70 hover:opacity-100">
            ×
          </button>
        </div>
      )}
      {error && (
        <div className="rounded-lg border border-loss/40 bg-loss/10 px-4 py-2.5 text-xs text-loss flex items-center justify-between">
          <span>{error}</span>
          <button onClick={() => void load(false)} className="underline ml-3">
            重试
          </button>
        </div>
      )}

      {loading && !dash ? (
        <div className="terminal-panel p-12 text-center text-sm text-on-surface-variant">
          正在加载组合信号、市况仓位与持仓账本…
        </div>
      ) : null}

      {dash && !initialized && (
        <div className="rounded-lg border border-primary/40 bg-primary/10 px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
          <span>
            账户尚未初始化，下方清单按 {fmtMoney(dash.config.total_capital)} 预览。初始化后才能录入持仓和记录成交。
          </span>
          <button
            onClick={() => void handleConfigChange({ total_capital: dash.config.total_capital }, "账户已初始化，可在「调整资金」中修改金额")}
            disabled={savingCfg}
            className="px-3 py-1.5 rounded bg-primary text-on-primary font-medium disabled:opacity-50"
          >
            初始化账户
          </button>
        </div>
      )}
      {dash && dash.plan.summary.valuation === "reference" && (
        <div className="rounded-lg border border-tertiary/40 bg-tertiary/10 px-4 py-2 text-xs text-tertiary">
          {dash.plan.summary.reference_priced.map(code6).join("、")} 暂无有效估值价，总资产为参考估值。
        </div>
      )}
      {dash && dash.plan.summary.valuation === "close" && (
        <div className="rounded-lg border border-outline-variant px-4 py-2 text-xs text-on-surface-variant">
          总资产按收盘价估值；收盘价不可用于模拟成交。
        </div>
      )}

      {dash && (
        <>
          {/* 2. Exposure Gate + Account KPI + Strategy Preset Selector */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
            {/* Market Regime & Exposure Gate */}
            <div className={`terminal-panel p-4 lg:col-span-4 border-l-2 ${rTone.border} flex flex-col justify-between gap-3`}>
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-[11px] text-on-surface-variant">市况仓位总闸（因果）</div>
                  <div className="mt-1 flex items-baseline gap-2">
                    <span className={`text-3xl font-display tabular-nums ${rTone.text}`}>
                      {(dash.regime.target_exposure * 100).toFixed(0)}%
                    </span>
                    <span className={`text-xs px-2 py-0.5 rounded border ${rTone.pill}`}>
                      {dash.regime.regime_label}
                    </span>
                  </div>
                </div>
                <div className="text-right text-[11px] font-label-mono text-on-surface-variant">
                  <div>
                    MA20 偏离{" "}
                    <span
                      className={tone(
                        dash.regime.hs300_close && dash.regime.hs300_ma20
                          ? dash.regime.hs300_close / dash.regime.hs300_ma20 - 1
                          : null,
                      )}
                    >
                      {dash.regime.hs300_close && dash.regime.hs300_ma20
                        ? fmtPct(dash.regime.hs300_close / dash.regime.hs300_ma20 - 1, 1)
                        : "—"}
                    </span>
                  </div>
                  <div>
                    MA60 偏离{" "}
                    <span
                      className={tone(
                        dash.regime.hs300_close && dash.regime.hs300_ma60
                          ? dash.regime.hs300_close / dash.regime.hs300_ma60 - 1
                          : null,
                      )}
                    >
                      {dash.regime.hs300_close && dash.regime.hs300_ma60
                        ? fmtPct(dash.regime.hs300_close / dash.regime.hs300_ma60 - 1, 1)
                        : "—"}
                    </span>
                  </div>
                  <div>
                    站上MA20广度{" "}
                    <span className="text-on-surface">
                      {dash.regime.breadth_above_ma20 != null
                        ? `${(dash.regime.breadth_above_ma20 * 100).toFixed(0)}%`
                        : "—"}
                    </span>
                  </div>
                </div>
              </div>
              <p className="text-xs text-on-surface-variant leading-relaxed">
                {dash.regime.reason}
              </p>
            </div>

            {/* Account Equity & Cash Summary */}
            <div className="terminal-panel p-4 lg:col-span-4 flex flex-col justify-between gap-3">
              <div className="flex items-start justify-between">
                <div>
                  <div className="text-[11px] text-on-surface-variant">账户总资产 / 实际仓位</div>
                  <div className="mt-1 flex items-baseline gap-2.5">
                    <span className="text-2xl font-display tabular-nums text-on-surface">
                      {fmtMoney(dash.plan.summary.total_equity)}
                    </span>
                    <span className="text-xs font-label-mono text-on-surface-variant">
                      当前 {(dash.plan.summary.current_exposure * 100).toFixed(1)}% / 目标{" "}
                      {(dash.plan.summary.target_exposure * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>
                <button
                  onClick={() => setEditingCapital((v) => !v)}
                  className="text-[11px] text-primary hover:underline"
                >
                  {editingCapital ? "收起" : initialized ? "调整资金" : "自定义并初始化"}
                </button>
              </div>

              {editingCapital ? (
                <div className="grid grid-cols-2 gap-2 pt-1">
                  <div>
                    <label className="block text-[10px] text-on-surface-variant mb-0.5">
                      总资金（元）
                    </label>
                    <input
                      type="number"
                      value={capInput}
                      onChange={(e) => setCapInput(e.target.value)}
                      className="w-full bg-surface-container-low border border-outline-variant rounded px-2 py-1 text-xs font-label-mono"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-on-surface-variant mb-0.5">
                      可用现金（元）
                    </label>
                    <div className="flex gap-1">
                      <input
                        type="number"
                        value={cashInput}
                        onChange={(e) => setCashInput(e.target.value)}
                        className="w-full bg-surface-container-low border border-outline-variant rounded px-2 py-1 text-xs font-label-mono"
                      />
                      <button
                        onClick={handleSaveCapital}
                        disabled={savingCfg}
                        className="px-2.5 py-1 rounded bg-primary text-on-primary text-xs shrink-0"
                      >
                        确定
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-3 gap-2 pt-1 border-t border-outline-variant/50 text-xs">
                  <div>
                    <div className="text-[10px] text-on-surface-variant">持仓市值</div>
                    <div className="font-label-mono tabular-nums mt-0.5">
                      {fmtMoney(dash.plan.summary.market_value)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-on-surface-variant">可用现金</div>
                    <div className="font-label-mono tabular-nums mt-0.5">
                      {fmtMoney(dash.plan.summary.cash_balance)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-on-surface-variant">目标投入预算</div>
                    <div className="font-label-mono tabular-nums text-primary mt-0.5">
                      {fmtMoney(dash.plan.summary.invest_budget)}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Strategy Preset & Risk Switches */}
            <div className="terminal-panel p-4 lg:col-span-4 flex flex-col justify-between gap-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] text-on-surface-variant">
                  策略档位（{presetRef && evidence ? "参数模板 · 有周频报告" : "参数模板"}）
                </span>
                {presetRef ? (
                  <span className="text-[11px] font-label-mono text-on-surface-variant">
                    净年化{" "}
                    <span className={tone(presetRef.ann)}>{(presetRef.ann * 100).toFixed(1)}%</span> · 回撤{" "}
                    <span className="text-loss">{(presetRef.mdd * 100).toFixed(1)}%</span> · 卡玛{" "}
                    {presetRef.calmar?.toFixed(2) ?? "—"}
                  </span>
                ) : (
                  <span className="text-[11px] text-on-surface-variant" title={currentPreset?.evidence_missing || ""}>
                    暂无匹配的周频报告{currentPreset?.evidence_missing ? `（${evidenceGap(currentPreset.evidence_missing)}）` : ""}
                  </span>
                )}
              </div>
              {presetRef && evidence && (
                <div className="text-[10px] text-on-surface-variant leading-relaxed" title={evidence.report_id}>
                  {EVIDENCE_KIND[evidence.kind || ""] || "来源未知"}（前瞻 {evidence.forward_dates ?? "—"} / 回放 {evidence.replay_dates ?? "—"} 日）· {evidence.window[0]} 至 {evidence.window[1]} ·{" "}
                  {evidence.n_rebalances ?? "—"} 次调仓 · {presetRef.n_filled ?? "—"} 笔成交 · 净收益{" "}
                  {fmtPct(presetRef.net_return)} · 费用{" "}
                  {fmtMoney(presetRef.fees)} · 日线代理成交
                  <div>
                    {dash.config.use_market_regime ? "动态仓位" : `固定目标 ${fmtShare(evidence.fixed_target)}`} · 目标{" "}
                    {fmtShare(presetRef.target_exposure)} · 实际平均 {fmtShare(presetRef.actual_exposure)} · 完整周{" "}
                    {presetRef.n_weeks ?? "—"} · 初始资金 {fmtMoney(evidence.initial_cash)}
                  </div>
                  <div title={(evidence.limitations || []).join("\n")}>研究回放：行业取当前快照，未含历史 ST 状态，仅供参考</div>
                  {evidence.use_inverse_vol != null && evidence.use_inverse_vol !== dash.config.use_inverse_vol
                    ? " · 报告配权方式与当前不同"
                    : ""}
                  <div className="font-label-mono truncate">{evidence.report_id}</div>
                </div>
              )}

              <div className="grid grid-cols-3 gap-1.5">
                {dash.presets.map((p) => {
                  const active = dash.config.preset === p.id;
                  return (
                    <button
                      key={p.id}
                      disabled={locked}
                      onClick={() =>
                        handleConfigChange(
                          { preset: p.id },
                          `已切换至「${p.label}」（Top${p.topk}/周换${p.n_drop}/二级行业≤${p.max_per_l2}）`,
                        )
                      }
                      className={`rounded-md px-2 py-2 text-left border transition-colors ${
                        active
                          ? "border-primary bg-primary/15 text-on-surface"
                          : "border-outline-variant bg-surface-container-low text-on-surface-variant hover:text-on-surface"
                      }`}
                    >
                      <div className="text-xs font-medium">{p.label}</div>
                      <div className="text-[10px] font-label-mono opacity-80 mt-0.5">
                        Drop{p.n_drop} · L2≤{p.max_per_l2}
                      </div>
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs">
                <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={dash.config.use_market_regime}
                    disabled={locked}
                    onChange={(e) =>
                      handleConfigChange(
                        { use_market_regime: e.target.checked },
                        e.target.checked
                          ? "已开启市况动态总仓位"
                          : "已切换至固定仓位",
                      )
                    }
                    className="accent-primary"
                  />
                  <span>市况动态仓位</span>
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={dash.config.use_inverse_vol}
                    disabled={locked}
                    onChange={(e) =>
                      handleConfigChange(
                        { use_inverse_vol: e.target.checked },
                        e.target.checked ? "已开启 20 日逆波动率配权" : "已切换为等权配仓",
                      )
                    }
                    className="accent-primary"
                  />
                  <span>逆波动率配权</span>
                </label>
              </div>
            </div>
          </div>

          {/* 3. Main Execution Panel: Rebalance Orders / Current Holdings / Trade Ledger */}
          <section className="terminal-panel overflow-hidden">
            <div className="px-4 py-3 border-b border-outline-variant flex flex-wrap items-center justify-between gap-3 bg-surface-container-low/50">
              <div className="flex items-center gap-1.5">
                <button
                  onClick={() => setActiveTab("orders")}
                  className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${
                    activeTab === "orders"
                      ? "bg-primary text-on-primary"
                      : "text-on-surface-variant hover:bg-surface-container"
                  }`}
                >
                  本周调仓执行单 ({sellOrders.length} 卖 / {buyOrders.length} 买)
                </button>
                <button
                  onClick={() => setActiveTab("holds")}
                  className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${
                    activeTab === "holds"
                      ? "bg-primary text-on-primary"
                      : "text-on-surface-variant hover:bg-surface-container"
                  }`}
                >
                  当前持仓账本 ({dash.plan.holds.length})
                </button>
                <button
                  onClick={() => setActiveTab("trades")}
                  className={`px-3 py-1.5 rounded text-xs font-medium transition-colors ${
                    activeTab === "trades"
                      ? "bg-primary text-on-primary"
                      : "text-on-surface-variant hover:bg-surface-container"
                  }`}
                >
                  成交流水 ({dash.trades.length})
                </button>
              </div>

              <div className="flex items-center gap-2 text-[11px] font-label-mono text-on-surface-variant">
                {dash.plan.live_checked ? (
                  <span className="text-gain flex items-center gap-1">
                    <span className="h-1.5 w-1.5 rounded-full bg-gain" />
                    已完成实时盘口校验 ({dash.plan.checked_at.slice(11, 19)})
                  </span>
                ) : (
                  <span>报价预览（{dash.plan.checked_at.slice(11, 16)}）· 记录前请先做实时校验</span>
                )}
              </div>
            </div>

            {activeTab === "orders" && (
              <div className="p-4 space-y-5">
                {/* Sells */}
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <h4 className="text-xs font-semibold text-loss flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full bg-loss" />
                      ① 建议卖出指令（EXIT / TRIM）· {sellOrders.length} 笔
                    </h4>
                    <span className="text-[11px] text-on-surface-variant">
                      跌停（≤-9.5%）或停牌会自动锁定至持有区，避免无效挂单
                    </span>
                  </div>
                  {sellOrders.length === 0 ? (
                    <div className="rounded border border-outline-variant/60 bg-surface-container-low/40 px-4 py-3 text-xs text-on-surface-variant">
                      本周暂无需要卖出的持仓。
                    </div>
                  ) : (
                    <div className="overflow-x-auto rounded border border-outline-variant">
                      <table className="w-full text-xs text-left">
                        <thead className="bg-surface-container-low text-on-surface-variant">
                          <tr>
                            <th className="px-2.5 py-2 w-8">选</th>
                            <th className="px-2.5 py-2">标的</th>
                            <th className="px-2.5 py-2">二级行业</th>
                            <th className="px-2.5 py-2">动作</th>
                            <th className="px-2.5 py-2 text-right">卖出股数</th>
                            <th className="px-2.5 py-2 text-right">{fillMode === "manual" ? "成交价" : "参考价"}</th>
                            <th className="px-2.5 py-2 text-right">预计回笼</th>
                            <th className="px-2.5 py-2 text-right">持仓盈亏 / 天数</th>
                            <th className="px-2.5 py-2">轮出原因</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-outline-variant/60">
                          {sellOrders.map((o) => (
                            <tr key={o.key} className="hover:bg-surface-container-low/40">
                              <td className="px-2.5 py-2">
                                <input
                                  type="checkbox"
                                  checked={o.selected}
                                  onChange={(e) =>
                                    updateOrderField(o.key, { selected: e.target.checked })
                                  }
                                  className="accent-primary"
                                />
                              </td>
                              <td className="px-2.5 py-2 font-medium">
                                <div>{o.name}</div>
                                <div className="font-label-mono text-[10px] text-on-surface-variant">
                                  {code6(o.instrument)}
                                </div>
                              </td>
                              <td className="px-2.5 py-2 text-on-surface-variant">{o.l2}</td>
                              <td className="px-2.5 py-2">
                                <span className="px-1.5 py-0.5 rounded bg-loss/15 text-loss font-label-mono text-[10px]">
                                  {o.action}
                                </span>
                              </td>
                              <td className="px-2.5 py-2 text-right">
                                <input
                                  type="number"
                                  step={100}
                                  min={100}
                                  value={o.shares}
                                  disabled={fillMode === "simulated"}
                                  aria-label={`${o.name} 股数`}
                                  title={fillMode === "simulated" ? "模拟成交按已签发计划的股数记录" : ""}
                                  onChange={(e) =>
                                    updateOrderField(o.key, {
                                      shares: Math.max(0, Number(e.target.value)),
                                    })
                                  }
                                  className="w-20 text-right bg-surface-container-low border border-outline-variant rounded px-1.5 py-0.5 font-label-mono disabled:opacity-70"
                                />
                              </td>
                              <td className="px-2.5 py-2 text-right">
                                {priceInput(o)}
                              </td>
                              <td className="px-2.5 py-2 text-right font-label-mono tabular-nums">
                                {fmtMoney(o.shares * o.price)}
                              </td>
                              <td className="px-2.5 py-2 text-right font-label-mono tabular-nums">
                                <span className={tone(o.pnlPct)}>
                                  {fmtPct(o.pnlPct, 1)}
                                </span>
                                <span className="text-on-surface-variant ml-1">
                                  T+{o.heldDays ?? 0}
                                </span>
                              </td>
                              <td className="px-2.5 py-2 text-on-surface-variant max-w-xs">
                                {o.reason}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Buys */}
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <h4 className="text-xs font-semibold text-gain flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full bg-gain" />
                      ② 建议买入指令（ENTER / ADD · 100 股整手）· {buyOrders.length} 笔
                    </h4>
                    <span className="text-[11px] text-on-surface-variant">
                      已按二级行业 ≤ {dash.config.max_per_l2} 只分散 + 20 日逆波动率配权
                    </span>
                  </div>
                  {buyOrders.length === 0 ? (
                    <div className="rounded border border-outline-variant/60 bg-surface-container-low/40 px-4 py-3 text-xs text-on-surface-variant">
                      本周暂无需要新开或增仓的标的。
                    </div>
                  ) : (
                    <div className="overflow-x-auto rounded border border-outline-variant">
                      <table className="w-full text-xs text-left">
                        <thead className="bg-surface-container-low text-on-surface-variant">
                          <tr>
                            <th className="px-2.5 py-2 w-8">选</th>
                            <th className="px-2.5 py-2">标的</th>
                            <th className="px-2.5 py-2">二级行业 (占位)</th>
                            <th className="px-2.5 py-2 text-right">模型排名</th>
                            <th className="px-2.5 py-2 text-right">目标权重</th>
                            <th className="px-2.5 py-2 text-right">买入股数</th>
                            <th className="px-2.5 py-2 text-right">参考价 / 涨跌</th>
                            <th className="px-2.5 py-2 text-right">预计金额</th>
                            <th className="px-2.5 py-2">财务 / 事件排雷</th>
                            <th className="px-2.5 py-2">盘口风控</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-outline-variant/60">
                          {buyOrders.map((o) => (
                            <tr key={o.key} className="hover:bg-surface-container-low/40">
                              <td className="px-2.5 py-2">
                                <input
                                  type="checkbox"
                                  checked={o.selected}
                                  onChange={(e) =>
                                    updateOrderField(o.key, { selected: e.target.checked })
                                  }
                                  className="accent-primary"
                                />
                              </td>
                              <td className="px-2.5 py-2 font-medium">
                                <div className="flex items-center gap-1.5">
                                  <span>{o.name}</span>
                                  <span className="px-1 py-0.2 rounded bg-gain/15 text-gain font-label-mono text-[10px]">
                                    {o.action}
                                  </span>
                                </div>
                                <div className="font-label-mono text-[10px] text-on-surface-variant">
                                  {code6(o.instrument)}
                                </div>
                              </td>
                              <td className="px-2.5 py-2">
                                <span className="text-on-surface">{o.l2}</span>
                                {o.l2Slot && (
                                  <span className="ml-1.5 font-label-mono text-[10px] px-1.5 py-0.5 rounded bg-surface-container-low text-on-surface-variant">
                                    {o.l2Slot}
                                  </span>
                                )}
                              </td>
                              <td className="px-2.5 py-2 text-right font-label-mono tabular-nums">
                                <div>#{o.rank ?? "—"}</div>
                                <div className="text-[10px] text-on-surface-variant">
                                  {o.percentile != null
                                    ? `Top ${(100 - o.percentile).toFixed(1)}%`
                                    : ""}
                                </div>
                              </td>
                              <td className="px-2.5 py-2 text-right font-label-mono tabular-nums text-primary">
                                {o.targetWeight != null
                                  ? `${(o.targetWeight * 100).toFixed(1)}%`
                                  : "—"}
                              </td>
                              <td className="px-2.5 py-2 text-right">
                                <input
                                  type="number"
                                  step={100}
                                  min={100}
                                  value={o.shares}
                                  disabled={fillMode === "simulated"}
                                  aria-label={`${o.name} 股数`}
                                  title={fillMode === "simulated" ? "模拟成交按已签发计划的股数记录" : ""}
                                  onChange={(e) =>
                                    updateOrderField(o.key, {
                                      shares: Math.max(0, Number(e.target.value)),
                                    })
                                  }
                                  className="w-20 text-right bg-surface-container-low border border-outline-variant rounded px-1.5 py-0.5 font-label-mono disabled:opacity-70"
                                />
                              </td>
                              <td className="px-2.5 py-2 text-right">
                                {priceInput(o)}
                                <div className={`text-[10px] font-label-mono mt-0.5 ${tone(o.change)}`}>
                                  {fmtPct(o.change, 2)}
                                </div>
                              </td>
                              <td className="px-2.5 py-2 text-right font-label-mono tabular-nums">
                                {fmtMoney(o.shares * o.price)}
                              </td>
                              <td className="px-2.5 py-2 space-y-1">
                                <FundamentalBadge info={o.fundamental} />
                                <EventRiskBadge info={o.eventRisk} />
                              </td>
                              <td className="px-2.5 py-2">
                                {!o.executable || !binding?.plan_id ? (
                                  <span
                                    className="inline-block px-1.5 py-0.5 rounded bg-surface-container text-on-surface-variant text-[10px]"
                                    title={o.priceNote || blockLabel(binding?.blocked)}
                                  >
                                    仅预览
                                  </span>
                                ) : o.limitStatus === "HIGH_CHASE_WARN" ? (
                                  <span className="inline-block px-1.5 py-0.5 rounded bg-tertiary/20 text-tertiary text-[10px]">
                                    高位提醒
                                  </span>
                                ) : (
                                  <span className="inline-block px-1.5 py-0.5 rounded bg-gain/15 text-gain text-[10px]">
                                    可成交
                                  </span>
                                )}
                                {o.riskNote && (
                                  <div className="text-[10px] text-tertiary mt-0.5 max-w-[200px]">
                                    {o.riskNote}
                                  </div>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Skipped Candidates Transparency Log */}
                {dash.plan.skipped_candidates.length > 0 && (
                  <div className="rounded-lg border border-outline-variant/70 bg-surface-container-low/40 px-3.5 py-2.5">
                    <button
                      type="button"
                      onClick={() => setShowSkipped((v) => !v)}
                      className="w-full flex items-center justify-between text-xs text-on-surface-variant hover:text-on-surface"
                    >
                      <span className="flex items-center gap-1.5">
                        <span className="material-symbols-outlined text-[15px] text-tertiary">
                          filter_alt
                        </span>
                        风控过滤透明日志：已自动跳过并顺延 {dash.plan.skipped_candidates.length} 只高分候选（行业分散 / 涨停 / 排雷）
                      </span>
                      <span className="material-symbols-outlined text-[16px]">
                        {showSkipped ? "expand_less" : "expand_more"}
                      </span>
                    </button>
                    {showSkipped && (
                      <div className="mt-2.5 grid grid-cols-1 md:grid-cols-2 gap-2 pt-2 border-t border-outline-variant/50">
                        {dash.plan.skipped_candidates.map((s) => (
                          <div
                            key={`${s.instrument}-${s.tag}`}
                            className="flex items-start justify-between gap-2 text-xs rounded bg-surface-container px-2.5 py-1.5"
                          >
                            <div>
                              <span className="font-medium text-on-surface">{s.name}</span>{" "}
                              <span className="font-label-mono text-[10px] text-on-surface-variant">
                                #{s.rank} · {s.l2}
                              </span>
                              <div className="text-[11px] text-on-surface-variant mt-0.5">
                                {s.reason}
                              </div>
                            </div>
                            <span className="text-[10px] font-label-mono px-1.5 py-0.5 rounded bg-tertiary/15 text-tertiary shrink-0">
                              {s.tag}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Execution Commit Bar */}
                {orders.length > 0 && (
                  <div className="flex flex-wrap items-center gap-3 text-xs">
                    <span className="text-on-surface-variant">记录方式</span>
                    {(["simulated", "manual"] as const).map((m) => (
                      <label key={m} className="inline-flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="radio"
                          name="fill-mode"
                          checked={fillMode === m}
                          onChange={() => changeFillMode(m)}
                          className="accent-primary"
                        />
                        {m === "simulated" ? "系统模拟成交" : "手动录入真实成交"}
                      </label>
                    ))}
                    {fillMode === "manual" ? (
                      <>
                        <label className="inline-flex items-center gap-1.5 text-on-surface-variant">
                          实际成交日期
                          <input
                            type="date"
                            required
                            value={tradeDate}
                            onChange={(e) => setTradeDate(e.target.value)}
                            className="bg-surface-container-low border border-outline-variant rounded px-1.5 py-0.5 text-on-surface"
                          />
                        </label>
                        <label className="inline-flex items-center gap-1.5 text-on-surface-variant">
                          时间(选填)
                          <input
                            type="time"
                            value={filledAt}
                            onChange={(e) => setFilledAt(e.target.value)}
                            className="bg-surface-container-low border border-outline-variant rounded px-1.5 py-0.5 text-on-surface"
                          />
                        </label>
                        <span className="text-[11px] text-on-surface-variant">按填写的日期、股数和价格入账，记为手录</span>
                      </>
                    ) : (
                      <span className="text-[11px] text-on-surface-variant" title={binding?.plan_id || ""}>
                        {binding?.plan_id
                          ? `计划 ${binding.plan_id.slice(5, 13)} · 复核截止 ${(binding.review_deadline || "").slice(11, 16)} · 按提交时的实时报价成交，现金不足时整手裁切`
                          : "当前没有可模拟成交的计划"}
                      </span>
                    )}
                  </div>
                )}
                {orders.length > 0 && (
                  <div className="rounded-lg border border-primary/35 bg-primary/5 p-3.5 flex flex-col md:flex-row md:items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs">
                      <span>
                        已勾选{" "}
                        <strong className="font-label-mono text-on-surface">
                          {selectedOrders.length}
                        </strong>{" "}
                        笔
                      </span>
                      <span>
                        卖出回笼{" "}
                        <strong className="font-label-mono text-loss">
                          {fmtMoney(selectedStats.sellAmt)}
                        </strong>
                      </span>
                      <span>
                        买入支出{" "}
                        <strong className="font-label-mono text-gain">
                          {fmtMoney(selectedStats.buyAmt)}
                        </strong>
                      </span>
                      <span>
                        预估税费{" "}
                        <strong className="font-label-mono text-on-surface-variant">
                          {fmtMoney(selectedStats.fees)}
                        </strong>
                      </span>
                      <span>
                        成交后现金{" "}
                        <strong
                          className={`font-label-mono ${
                            selectedStats.postCash < 0 ? "text-loss" : "text-primary"
                          }`}
                        >
                          {fmtMoney(selectedStats.postCash)}
                        </strong>
                      </span>
                    </div>
                    <div className="flex flex-col md:items-end gap-1 shrink-0">
                      <button
                        onClick={handleExecuteAll}
                        disabled={executing || !initialized || selectedOrders.length === 0 || !!planBlock || (fillMode === "manual" && cashShort)}
                        title={!initialized ? "请先初始化账户" : planBlock}
                        className={`px-4 py-2 rounded-md font-semibold text-xs hover:opacity-90 disabled:opacity-40 flex items-center justify-center gap-1.5 ${
                          fillMode === "manual" ? "bg-primary text-on-primary" : "bg-gain text-black"
                        }`}
                      >
                        <span className="material-symbols-outlined text-[16px]">{fillMode === "manual" ? "edit_note" : "task_alt"}</span>
                        {executing ? "正在同步账本…" : fillMode === "manual" ? "录入手动成交" : "记录模拟成交"}
                      </button>
                      {initialized && planBlock && (
                        <span role="status" className="text-[11px] text-tertiary max-w-xs">
                          {fillMode === "simulated" ? "拦截：" : ""}
                          {planBlock}
                        </span>
                      )}
                      {initialized && cashShort && (
                        <span className="text-[11px] text-loss max-w-xs">
                          {fillMode === "manual" ? "扣除费用后现金不足，无法录入" : "扣除费用后现金不足，提交时将整手裁切"}
                        </span>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}

            {activeTab === "holds" && (
              <div className="p-4">
                {dash.plan.holds.length === 0 ? (
                  <div className="py-10 text-center space-y-2">
                    <p className="text-sm text-on-surface-variant">
                      当前账本为空仓。你可以按上方「本周调仓执行单」一键建仓，或点右上角「录入持仓」同步你的现有实盘持仓。
                    </p>
                  </div>
                ) : (
                  <div className="overflow-x-auto rounded border border-outline-variant">
                    <table className="w-full text-xs text-left">
                      <thead className="bg-surface-container-low text-on-surface-variant">
                        <tr>
                          <th className="px-3 py-2">标的</th>
                          <th className="px-3 py-2">二级行业</th>
                          <th className="px-3 py-2 text-right">股数</th>
                          <th className="px-3 py-2 text-right">成本 / 现价</th>
                          <th className="px-3 py-2 text-right">市值</th>
                          <th className="px-3 py-2 text-right">浮盈亏</th>
                          <th className="px-3 py-2 text-right">模型排名 / 权重</th>
                          <th className="px-3 py-2">财务 / 事件排雷</th>
                          <th className="px-3 py-2 text-right">持仓天数</th>
                          <th className="px-3 py-2 text-right">操作</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-outline-variant/60">
                        {dash.plan.holds.map((h) => (
                          <tr key={h.instrument} className="hover:bg-surface-container-low/40">
                            <td className="px-3 py-2 font-medium">
                              <div className="flex items-center gap-1.5">
                                <span>{h.name}</span>
                                {h.exit_blocked && h.limit_status !== "LIMIT_DOWN_LOCKED" && (
                                  <span className="px-1.5 py-0.5 rounded bg-tertiary/20 text-tertiary text-[10px]" title={h.note}>
                                    暂缓卖出
                                  </span>
                                )}
                                {h.limit_status === "LIMIT_DOWN_LOCKED" && (
                                  <span className="px-1.5 py-0.5 rounded bg-loss/20 text-loss text-[10px]">
                                    跌停锁定
                                  </span>
                                )}
                              </div>
                              <div className="font-label-mono text-[10px] text-on-surface-variant">
                                {code6(h.instrument)}
                              </div>
                            </td>
                            <td className="px-3 py-2 text-on-surface-variant">{h.l2}</td>
                            <td className="px-3 py-2 text-right font-label-mono tabular-nums">
                              {h.shares}
                              {h.sellable_shares != null && h.sellable_shares < h.shares && (
                                <div className="text-[10px] text-on-surface-variant" title="T+1：当日买入的股份次日可卖">
                                  可卖 {h.sellable_shares}
                                </div>
                              )}
                            </td>
                            <td className="px-3 py-2 text-right font-label-mono tabular-nums">
                              <div className={h.executable === false ? "text-tertiary" : ""} title={h.price_note || h.price_time || ""}>
                                {h.price.toFixed(2)}
                                {h.executable === false ? (h.valuation_use === "close" ? " 收盘估值" : " 参考") : ""}
                              </div>
                              <div className="text-[10px] text-on-surface-variant">
                                成本 {h.avg_cost.toFixed(2)}
                              </div>
                            </td>
                            <td className="px-3 py-2 text-right font-label-mono tabular-nums">
                              {fmtMoney(h.market_value)}
                            </td>
                            <td className={`px-3 py-2 text-right font-label-mono tabular-nums ${tone(h.pnl_pct)}`}>
                              <div>{fmtPct(h.pnl_pct, 2)}</div>
                              <div className="text-[10px]">{fmtMoney(h.pnl_amount)}</div>
                            </td>
                            <td className="px-3 py-2 text-right font-label-mono tabular-nums">
                              <div>#{h.rank ?? "—"}</div>
                              <div className="text-[10px] text-on-surface-variant">
                                实 {(h.current_weight * 100).toFixed(1)}% / 目 {(h.target_weight * 100).toFixed(1)}%
                              </div>
                            </td>
                            <td className="px-3 py-2 space-y-1">
                              <FundamentalBadge info={h.fundamental} />
                              <EventRiskBadge info={h.event_risk} />
                            </td>
                            <td className="px-3 py-2 text-right font-label-mono text-on-surface-variant">
                              T+{h.held_days}
                            </td>
                            <td className="px-3 py-2 text-right space-x-2">
                              <button
                                onClick={() => {
                                  setEditingPos(h);
                                  setPosModalOpen(true);
                                }}
                                className="text-primary hover:underline"
                              >
                                编辑
                              </button>
                              <button
                                onClick={() => void handleDeletePosition(h.instrument, h.name)}
                                className="text-on-surface-variant hover:text-loss"
                              >
                                移除
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}

            {activeTab === "trades" && (
              <div className="p-4">
                {dash.trades.length === 0 ? (
                  <div className="py-10 text-center text-xs text-on-surface-variant">
                    暂无成交流水。确认执行调仓后会自动记录每一笔买卖成本与手续费。
                  </div>
                ) : (
                  <div className="overflow-x-auto rounded border border-outline-variant">
                    <div className="flex gap-2 p-2 text-[11px]">
                      {(["all", "simulated", "manual"] as const).map((f) => (
                        <button
                          key={f}
                          onClick={() => setTradeFilter(f)}
                          aria-pressed={tradeFilter === f}
                          className={`px-2 py-0.5 rounded border ${tradeFilter === f ? "border-primary text-primary" : "border-outline-variant text-on-surface-variant"}`}
                        >
                          {f === "all" ? "全部" : TRADE_SOURCE[f]} (
                          {f === "all" ? dash.trades.length : dash.trades.filter((t) => t.source === f).length})
                        </button>
                      ))}
                    </div>
                    <table className="w-full text-xs text-left">
                      <thead className="bg-surface-container-low text-on-surface-variant">
                        <tr>
                          <th className="px-3 py-2">日期</th>
                          <th className="px-3 py-2">方向</th>
                          <th className="px-3 py-2">标的</th>
                          <th className="px-3 py-2 text-right">股数</th>
                          <th className="px-3 py-2 text-right">成交价</th>
                          <th className="px-3 py-2 text-right">成交额</th>
                          <th className="px-3 py-2 text-right">税费</th>
                          <th className="px-3 py-2">来源</th>
                          <th className="px-3 py-2">原因</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-outline-variant/60">
                        {shownTrades.map((tr) => (
                          <tr key={tr.id} className="hover:bg-surface-container-low/40">
                            <td className="px-3 py-2 font-label-mono text-on-surface-variant">
                              {tr.trade_date}
                            </td>
                            <td className="px-3 py-2">
                              <span
                                className={`px-1.5 py-0.5 rounded font-label-mono text-[10px] ${
                                  tr.side === "BUY"
                                    ? "bg-gain/15 text-gain"
                                    : "bg-loss/15 text-loss"
                                }`}
                              >
                                {tr.side}
                              </span>
                            </td>
                            <td className="px-3 py-2 font-medium">
                              {tr.name}{" "}
                              <span className="font-label-mono text-[10px] text-on-surface-variant">
                                {code6(tr.instrument)}
                              </span>
                            </td>
                            <td className="px-3 py-2 text-right font-label-mono">{tr.shares}</td>
                            <td className="px-3 py-2 text-right font-label-mono">
                              {tr.price.toFixed(2)}
                            </td>
                            <td className="px-3 py-2 text-right font-label-mono">
                              {fmtMoney(tr.amount)}
                            </td>
                            <td className="px-3 py-2 text-right font-label-mono text-on-surface-variant">
                              ¥{tr.commission.toFixed(1)}
                            </td>
                            <td
                              className="px-3 py-2 whitespace-nowrap"
                              title={[priceSourceLabel(tr.price_source), tr.price_time, tr.dedupe_key, tr.release_id]
                                .filter(Boolean)
                                .join(" · ")}
                            >
                              <span className={tr.source === "manual" ? "text-primary" : "text-on-surface-variant"}>
                                {TRADE_SOURCE[tr.source] || TRADE_SOURCE.legacy_unknown}
                              </span>
                              <div className="text-[10px] font-label-mono text-on-surface-variant">
                                {(tr.filled_at || tr.price_time || "").slice(11, 16)}
                                {tr.fee_source === "estimated" ? " 估算费" : ""}
                              </div>
                            </td>
                            <td className="px-3 py-2 text-on-surface-variant">{tr.reason}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </section>

          <DecisionLog refreshKey={`${attempts}:${dash.account_version || ""}:${dash.cache?.computed_at || ""}`} />

          {/* 4. Bottom Analytics: L2 Industry Concentration + Shadow Strategy vs CSI300 Curve */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <section className="terminal-panel p-4 lg:col-span-5 space-y-3">
              <div className="flex items-baseline justify-between">
                <div>
                  <h4 className="text-sm font-medium text-on-surface">
                    目标组合 · 二级行业分散监控
                  </h4>
                  <p className="text-xs text-on-surface-variant mt-0.5">
                    单二级行业硬上限 {dash.config.max_per_l2} 只 · 允许主线占席但杜绝孤注一掷
                  </p>
                </div>
                <span className="text-[11px] font-label-mono text-on-surface-variant">
                  覆盖 {dash.plan.industry_breakdown.length} 个行业
                </span>
              </div>

              {dash.plan.industry_breakdown.length === 0 ? (
                <div className="py-8 text-center text-xs text-on-surface-variant">
                  暂无行业分布数据
                </div>
              ) : (
                <div className="space-y-2.5">
                  {dash.plan.industry_breakdown.map((ind) => {
                    const ratio = Math.min(100, (ind.count / Math.max(ind.max_allowed, 1)) * 100);
                    const atCap = ind.count >= ind.max_allowed;
                    return (
                      <div key={ind.l2} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <div className="truncate pr-2">
                            <span className="font-medium text-on-surface">{ind.l2}</span>
                            <span className="ml-1.5 text-[11px] text-on-surface-variant">
                              {ind.stocks.join("、")}
                            </span>
                          </div>
                          <div className="font-label-mono tabular-nums shrink-0 text-[11px]">
                            <span className={atCap ? "text-tertiary" : "text-on-surface"}>
                              {ind.count}/{ind.max_allowed}只
                            </span>
                            <span className="text-on-surface-variant ml-1.5">
                              {(ind.weight * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>
                        <div className="h-1.5 rounded bg-surface-container-low overflow-hidden">
                          <div
                            className={`h-full rounded ${atCap ? "bg-tertiary/80" : "bg-primary/80"}`}
                            style={{ width: `${Math.max(12, ratio)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            <section className="terminal-panel p-4 lg:col-span-7 space-y-3">
              <div className="flex items-baseline justify-between gap-2">
                <div>
                  <h4 className="text-sm font-medium text-on-surface">
                    生产策略回测净值 vs 沪深 300（近 1 年含成本）
                  </h4>
                  <p className="text-xs text-on-surface-variant mt-0.5">
                    你的账户快照 {dash.account_nav.length} 期（收盘日更自动落盘）
                  </p>
                  {dash.shadow.disclosure && (
                    <p className="text-[11px] text-on-surface-variant mt-0.5">
                      {EVIDENCE_KIND[dash.shadow.disclosure.kind] || dash.shadow.disclosure.kind} ·{" "}
                      {dash.shadow.disclosure.n_days} 个交易日 · 毛收益 {fmtPct(dash.shadow.disclosure.gross_return)} ·
                      净收益 {fmtPct(dash.shadow.disclosure.net_return)} · 累计成本{" "}
                      {fmtPct(dash.shadow.disclosure.cost_rate_sum, 2, false)} ·{" "}
                      {dash.shadow.disclosure.deal_price === "close" ? "次日收盘价成交" : "成交假设未知"}
                    </p>
                  )}
                </div>
                <button
                  onClick={handleRecordSnapshot}
                  disabled={!initialized}
                  className="disabled:opacity-40 text-[11px] px-2.5 py-1 rounded border border-outline-variant text-on-surface-variant hover:text-on-surface hover:bg-surface-container-low shrink-0"
                >
                  记录收盘净值
                </button>
              </div>
              {dash.shadow.available && mergedCurves.length > 0 ? (
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={mergedCurves} margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                      <XAxis
                        dataKey="date"
                        tick={{ fontSize: 10, fill: "#9aa4b2" }}
                        minTickGap={32}
                      />
                      <YAxis
                        domain={["auto", "auto"]}
                        tick={{ fontSize: 10, fill: "#9aa4b2" }}
                        tickFormatter={(v: number) => v.toFixed(2)}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#141923",
                          border: "1px solid rgba(255,255,255,0.12)",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Line
                        type="monotone"
                        dataKey="strategy_nav"
                        name="Dream-5 策略净值"
                        stroke="#4f8fdb"
                        strokeWidth={2}
                        dot={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="benchmark_nav"
                        name="沪深 300"
                        stroke="#8a94a6"
                        strokeWidth={1.5}
                        dot={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="excess_nav"
                        name="相对超额"
                        stroke="#22c55e"
                        strokeWidth={1.5}
                        strokeDasharray="4 3"
                        dot={false}
                      />
                      {dash.account_nav.length >= 2 && (
                        <Line
                          type="monotone"
                          dataKey="account_nav"
                          name="我的实盘账本"
                          stroke="#f59e0b"
                          strokeWidth={2}
                          connectNulls
                          dot={{ r: 2.5 }}
                        />
                      )}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="py-12 text-center text-xs text-on-surface-variant">
                  策略回测净值曲线暂未生成
                </div>
              )}
            </section>
          </div>
        </>
      )}

      <PipelineStatusCard collapsible />

      <PositionModal
        key={editingPos?.instrument || (posModalOpen ? "new-open" : "closed")}
        open={posModalOpen}
        initial={
          editingPos
            ? {
                instrument: editingPos.instrument,
                name: editingPos.name,
                shares: editingPos.shares,
                avg_cost: editingPos.avg_cost,
                entry_date: editingPos.entry_date,
              }
            : null
        }
        onClose={() => setPosModalOpen(false)}
        onSaved={() => load(false)}
      />
    </div>
  );
}
