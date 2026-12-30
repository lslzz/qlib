import { useCallback, useEffect, useState } from "react";
import { fetchLeaderBoard, fetchProductionStatus } from "../api/client";
import type {
  CandidateStatus,
  LeaderBoardResponse,
  LeaderCandidate,
  PortfolioAnalysis,
  ProductionStatus,
  RiskBlock,
} from "../types/api";
import ConstraintBanner from "./ConstraintBanner";
import { CacheBadge, ProvenanceLine } from "./EvidenceInfo";

function pct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const sign = v > 0 ? "+" : "";
  return `${sign}${(v * 100).toFixed(digits)}%`;
}

function moneyYi(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const yi = v / 1e8;
  const sign = yi > 0 ? "+" : "";
  return `${sign}${yi.toFixed(1)}亿`;
}

function tone(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v) || v === 0) return "text-on-surface";
  return v > 0 ? "text-gain" : "text-loss";
}

function codeShort(inst: string): string {
  return inst.replace(/^SH|^SZ/, "");
}

function ScoreBar({ label, value }: { label: string; value: number }) {
  const v = Math.max(0, Math.min(100, value || 0));
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-[11px] text-on-surface-variant">
        <span>{label}</span>
        <span className="font-label-mono tabular-nums">{v.toFixed(0)}</span>
      </div>
      <div className="h-1.5 rounded bg-surface-container-high overflow-hidden">
        <div className="h-full rounded bg-primary/80" style={{ width: `${v}%` }} />
      </div>
    </div>
  );
}

function actionTone(action?: string): string {
  if (action === "弃") return "bg-loss/20 text-loss";
  if (action === "等") return "bg-tertiary/20 text-tertiary";
  return "bg-gain/20 text-gain";
}

function riskOf(analysis?: PortfolioAnalysis | null): RiskBlock | null {
  return analysis?.excess_return_with_cost?.risk || analysis?.excess_return_without_cost?.risk || null;
}

function irNum(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return v.toFixed(digits);
}

function CapChip({
  ok,
  label,
  detail,
}: {
  ok: boolean;
  label: string;
  detail?: string;
}) {
  return (
    <div
      className={`rounded px-2.5 py-1.5 border ${
        ok ? "border-gain/30 bg-gain/10" : "border-outline-variant/40 bg-surface-container"
      }`}
    >
      <div className="flex items-center gap-1.5">
        <span className={`h-1.5 w-1.5 rounded-full ${ok ? "bg-gain" : "bg-on-surface-variant/50"}`} />
        <span className="text-[11px] font-medium text-on-surface">{label}</span>
      </div>
      {detail && (
        <div className="mt-0.5 text-[11px] font-label-mono tabular-nums text-on-surface-variant leading-snug">
          {detail}
        </div>
      )}
    </div>
  );
}

function MetricTile({
  title,
  annual,
  ir,
  mdd,
  hint,
}: {
  title: string;
  annual?: number | null;
  ir?: number | null;
  mdd?: number | null;
  hint?: string;
}) {
  return (
    <div className="terminal-panel p-3 border border-outline-variant/25">
      <div className="text-[11px] text-on-surface-variant mb-1">{title}</div>
      <div className={`text-xl font-display tabular-nums leading-none ${tone(annual ?? null)}`}>
        {pct(annual)}
      </div>
      <div className="mt-2 grid grid-cols-2 gap-2 text-[11px]">
        <div>
          <div className="text-on-surface-variant">IR</div>
          <div className="font-label-mono tabular-nums">{irNum(ir)}</div>
        </div>
        <div>
          <div className="text-on-surface-variant">MDD</div>
          <div className={`font-label-mono tabular-nums ${tone(mdd ?? null)}`}>{pct(mdd)}</div>
        </div>
      </div>
      {hint && <div className="mt-1.5 text-[10px] text-on-surface-variant/80">{hint}</div>}
    </div>
  );
}

const CANDIDATE_STATUS: Record<string, string> = {
  shadow: "影子观察中",
  awaiting_approval: "等待人工审批",
  research_comparison: "旧版占位，需人工处置",
  research_only: "仅研究",
  rejected: "未通过",
  insufficient: "证据不足",
  invalidated: "已失效",
  pending: "待定",
};

function PromotionStatus({ c }: { c: CandidateStatus }) {
  const t = c.terms;
  const a = c.active;
  const last = c.recent?.[0];
  return (
    <div className="terminal-panel px-3 py-2.5 text-[11px] space-y-1" data-testid="promotion-status">
      <div className="text-on-surface-variant">候选晋升</div>
      {c.error && <div className="text-error">{c.error}</div>}
      {t && t.missing.length > 0 && (
        <div className="text-tertiary">
          待确认条款：{t.missing.map((k) => `${k}（${t.spec[k]?.unit}）`).join("、")}
        </div>
      )}
      {t?.errors.map((e) => <div key={e} className="text-tertiary font-label-mono">{e}</div>)}
      {t?.rules.rules.long_icir_lift && (
        <div className="font-label-mono text-on-surface-variant">
          长期 ICIR：{t.rules.rules.long_icir_lift.expression}
          {t.rules.rules.long_icir_lift.kind === "noninferiority" ? "（允许下降）"
            : t.rules.rules.long_icir_lift.kind === "improvement" ? "（要求提升）" : "（未确定）"}
        </div>
      )}
      {a ? (
        <div>
          <div>{CANDIDATE_STATUS[a.status] || a.status} · <span className="font-label-mono">{a.candidate_id}</span></div>
          {a.legacy_hold ? (
            <div className="font-label-mono">{a.legacy_hold.action}</div>
          ) : (
            <div className="text-on-surface-variant">
              成熟 {a.mature_forward_days ?? 0}/{a.required_forward_days ?? "—"} 日 · 完整周 {a.elapsed_weeks ?? 0}/
              {a.required_weeks ?? "—"} · 下次成熟 {a.next_maturity || a.earliest_maturity || "—"}
              {a.missing_dates?.length ? ` · 缺失 ${a.missing_dates.join("、")}` : ""}
              {a.remaining?.length ? ` · 剩余条件 ${a.remaining.length} 项` : ""}
            </div>
          )}
        </div>
      ) : last ? (
        <div className="text-on-surface-variant">
          最近候选：{CANDIDATE_STATUS[last.status] || last.status}{last.reason ? ` · ${last.reason}` : ""}
        </div>
      ) : null}
    </div>
  );
}

function ProductionCapStrip({ prod }: { prod: ProductionStatus }) {
  const caps = prod.capabilities || {};
  const eval_ = prod.latest_eval;
  const soft = riskOf(caps.soft_topk?.analysis);
  const enh = riskOf(caps.portfolio?.enhanced_indexing?.analysis);
  const nested = riskOf(caps.nested?.analysis);
  const trainModels = caps.train?.trained_models || [];
  const topFeats = (() => {
    const models = caps.interpret?.models || {};
    const first = Object.values(models).find((m) => m?.top30?.length);
    return (first?.top30 || []).slice(0, 3).map(([f]) => f);
  })();
  const hp = caps.hyperparam;
  const reportUrl = caps.official_report?.primary_report_url;
  const ddgOk = Boolean(caps.dynamic_bench?.ddgda?.ok);
  const rollOk = Boolean(
    caps.rolling_online &&
      ((caps.rolling_online as { published?: { ok?: boolean }; ok?: boolean }).published?.ok ||
        (caps.rolling_online as { ok?: boolean }).ok ||
        (caps.rolling_online as { published_at?: string }).published_at),
  );

  return (
    <div className="space-y-3">
      <div className="terminal-panel px-3 py-2.5 border border-primary/20">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <div className="font-label-mono text-[11px] tracking-[0.14em] text-primary">
            QLIB 生产能力 · 1–9
          </div>
          {reportUrl && (
            <a
              href={reportUrl}
              target="_blank"
              rel="noreferrer"
              className="text-[11px] px-2 py-0.5 rounded bg-primary/15 text-primary hover:opacity-90"
            >
              打开官方报告
            </a>
          )}
        </div>
        <div className="flex flex-wrap gap-1.5">
          <CapChip ok={rollOk} label="#1 Rolling" detail="日更 OnlineManager" />
          <CapChip
            ok={Boolean(caps.alpha360?.ok)}
            label="#2 Alpha360"
            detail={caps.dataset ? `主信号 ${String(caps.train?.dataset || caps.dataset)}` : undefined}
          />
          <CapChip ok={Boolean(soft)} label="#3 SoftTopk" detail={soft ? `年化 ${pct(soft.annualized_return)}` : undefined} />
          <CapChip
            ok={Boolean(hp?.applied?.ok || hp?.best_value != null)}
            label="#4 Optuna"
            detail={
              hp?.applied?.ok
                ? "已回灌 LGB"
                : hp?.best_value != null
                  ? `best ${hp.best_value.toFixed(3)}`
                  : undefined
            }
          />
          <CapChip
            ok={Boolean(caps.interpret?.ok)}
            label="#5 解释"
            detail={topFeats.length ? topFeats.join(" · ") : undefined}
          />
          <CapChip
            ok={trainModels.length > 0}
            label="#6 六模型"
            detail={trainModels.length ? trainModels.join("+") : undefined}
          />
          <CapChip ok={Boolean(caps.official_report?.ok)} label="#7 报告图" detail={reportUrl ? "可点开" : undefined} />
          <CapChip
            ok={ddgOk}
            label="#8 DDG-DA"
            detail={caps.dynamic_bench?.ddgda?.finished_at || (ddgOk ? "ok" : undefined)}
          />
          <CapChip
            ok={Boolean(nested)}
            label="#9 Nested"
            detail={caps.nested?.hf_available ? "含分钟嵌套" : "日频 SoftTopk"}
          />
        </div>
        {eval_?.ic_main_board && (
          <div className="mt-2 text-[11px] text-on-surface-variant font-label-mono tabular-nums">
            主板 IC {eval_.ic_main_board.ic_mean?.toFixed(3) ?? "—"}
            {eval_.ic_main_board.icir != null ? ` · ICIR ${eval_.ic_main_board.icir.toFixed(2)}` : ""}
            {eval_.topk_main_board?.hit_rate != null
              ? ` · Top${eval_.topk_main_board.topk ?? 10} 平均标签为正的日占比 ${(eval_.topk_main_board.hit_rate * 100).toFixed(1)}%`
              : ""}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <MetricTile
          title="SoftTopk 超额(含成本)"
          annual={soft?.annualized_return}
          ir={soft?.information_ratio}
          mdd={soft?.max_drawdown}
          hint={caps.soft_topk?.end ? `截止 ${caps.soft_topk.end}` : undefined}
        />
        <MetricTile
          title="EnhancedIndexing 超额(含成本)"
          annual={enh?.annualized_return}
          ir={enh?.information_ratio}
          mdd={enh?.max_drawdown}
          hint={caps.portfolio?.enhanced_indexing?.blocked_reason
            ? `已阻断：${caps.portfolio.enhanced_indexing.blocked_reason}` : "风险约束组合"}
        />
        <MetricTile
          title="Nested 决策超额(含成本)"
          annual={nested?.annualized_return}
          ir={nested?.information_ratio}
          mdd={nested?.max_drawdown}
          hint={caps.nested?.mode || "nested"}
        />
      </div>
      {caps.portfolio?.components && Object.keys(caps.portfolio.components).length > 0 && (
        <div className="terminal-panel px-3 py-2 text-[11px] flex flex-wrap gap-3" data-testid="portfolio-components">
          <span className="text-on-surface-variant">
            组合回测{caps.portfolio.status === "degraded" ? "（部分未完成）" : ""}
          </span>
          {Object.entries(caps.portfolio.components).map(([k, v]) => (
            <span key={k} title={v.reason || ""} className={v.status === "ok" ? "" : "text-tertiary"}>
              {k}: {v.status}{v.reason ? ` · ${v.reason}` : ""}
            </span>
          ))}
        </div>
      )}
      {caps.evolution?.candidates && <PromotionStatus c={caps.evolution.candidates} />}
    </div>
  );
}

function CandidateCard({ c }: { c: LeaderCandidate }) {
  const radar = c.radar || ({} as LeaderCandidate["radar"]);
  return (
    <div className="terminal-panel p-4 flex flex-col gap-3 border-l-2 border-gain/70">
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className={`text-xs px-2 py-0.5 rounded font-semibold ${actionTone(c.action)}`}>
              {c.action || "看"}
            </span>
            <span className="text-[11px] px-1.5 py-0.5 rounded bg-gain/15 text-gain">
              {c.asset_type || "主板"}
            </span>
            <span className="text-lg font-semibold text-on-surface">{c.name}</span>
            <span className="font-label-mono text-sm text-on-surface-variant">
              {codeShort(c.instrument)}
            </span>
          </div>
          <div className="text-xs text-on-surface-variant mt-1">
            {c.action_hint || "模型候选"}
          </div>
          <div className="flex flex-wrap gap-1 mt-1.5">
            {(c.tags || []).slice(0, 4).map((t) => (
              <span
                key={t}
                className="text-[11px] px-1.5 py-0.5 rounded bg-primary-container text-on-primary-container"
              >
                {t}
              </span>
            ))}
          </div>
        </div>
        <div className="text-right shrink-0">
          <div className="text-[11px] text-on-surface-variant">综合分</div>
          <div className="text-3xl font-display text-gain tabular-nums leading-none">
            {c.composite_score.toFixed(1)}
          </div>
          <div className="text-[11px] text-on-surface-variant mt-1">
            模型 {c.model_score.toFixed(3)}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div className="space-y-2">
          <ScoreBar label="趋势" value={radar.趋势} />
          <ScoreBar label="动量" value={radar.动量} />
          <ScoreBar label="量能" value={radar.量能} />
          <ScoreBar label="强度" value={radar.强度} />
          <ScoreBar label="稳定性" value={radar.稳定性} />
        </div>
        <div className="space-y-1.5 text-sm">
          <div className="flex justify-between">
            <span className="text-on-surface-variant">现价</span>
            <span className="font-label-mono tabular-nums">{c.close ?? "—"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-on-surface-variant">涨跌</span>
            <span className={`font-label-mono tabular-nums ${tone(c.change)}`}>{pct(c.change)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-on-surface-variant">距MA5</span>
            <span className={`font-label-mono tabular-nums ${tone(c.ma5_bias)}`}>
              {pct(c.ma5_bias)}
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-on-surface-variant">距MA20</span>
            <span className={`font-label-mono tabular-nums ${tone(c.ma20_bias)}`}>
              {pct(c.ma20_bias)}
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-on-surface-variant">5日 / 20日</span>
            <span className="font-label-mono tabular-nums">
              <span className={tone(c.ret_5d)}>{pct(c.ret_5d)}</span>
              <span className="text-on-surface-variant"> / </span>
              <span className={tone(c.ret_20d)}>{pct(c.ret_20d)}</span>
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-on-surface-variant">量比</span>
            <span className="font-label-mono tabular-nums">{c.vol_ratio ?? "—"}</span>
          </div>
        </div>
      </div>

      {c.advice && (
        <div className="text-xs leading-relaxed rounded bg-surface-container-low border border-outline-variant/60 p-2.5 text-on-surface">
          <span className="text-tertiary mr-1">建议</span>
          {c.advice}
        </div>
      )}
    </div>
  );
}

export default function LeaderBoard() {
  const [data, setData] = useState<LeaderBoardResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [prod, setProd] = useState<ProductionStatus | null>(null);
  const [prodNote, setProdNote] = useState<string>("");

  const load = useCallback(async (refresh = false) => {
    if (data) setRefreshing(true);
    else setLoading(true);
    setError(null);
    try {
      const [board, prodStatus] = await Promise.all([
        fetchLeaderBoard(2, refresh),
        fetchProductionStatus().catch(() => null),
      ]);
      setData(board);
      if (prodStatus) {
        setProd(prodStatus);
        const meta = prodStatus.signal_meta || {};
        const learn = prodStatus.learning || {};
        const roles = prodStatus.roles || {};
        const asof = String(meta.asof || board.asof || "—");
        const models = Array.isArray(meta.trained_models)
          ? (meta.trained_models as string[]).join("+")
          : Array.isArray(meta.models)
            ? (meta.models as string[]).join("+")
            : Array.isArray(prodStatus.capabilities?.train?.trained_models)
              ? prodStatus.capabilities!.train!.trained_models!.join("+")
              : "mlflow";
        setProdNote(
          `生产信号 ${asof} · ${models} · ${String(learn.note || roles.qlib || "Qlib截面排序")}`,
        );
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "加载失败");
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, [data]);

  useEffect(() => {
    void load(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (loading && !data) {
    return <div className="py-20 text-center text-on-surface-variant">正在综合 Qlib 信号与行情…</div>;
  }
  if (error && !data) {
    return (
      <div className="terminal-panel p-6 text-error">
        {error}
        <button onClick={() => load(true)} className="ml-3 px-3 py-1 rounded bg-primary text-on-primary text-sm">
          重试
        </button>
      </div>
    );
  }
  if (!data?.asof) {
    return <div className="terminal-panel p-6 text-on-surface-variant">暂无信号，请先跑最新回测。</div>;
  }

  const s = data.sentiment;
  const advice = data.advice;
  const watchList = data.candidates.filter((c) => (c.action || "看") === "看");
  const waitList = data.candidates.filter((c) => c.action === "等");

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="font-label-mono text-[11px] tracking-[0.18em] text-primary">
            QLIB · 信号看板
          </div>
          <div className="text-sm text-on-surface-variant mt-1">
            信号日 {data.asof}
            {data.run_id ? ` · run ${data.run_id.slice(0, 8)}` : ""}
            {refreshing ? " · 刷新中…" : ""}
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-on-surface-variant">
            <ProvenanceLine provenance={data.provenance} />
            {data.cache?.state && <CacheBadge cache={data.cache} />}
          </div>
        </div>
        <button
          onClick={() => load(true)}
          disabled={refreshing}
          className="bg-primary text-on-primary px-3 py-1.5 rounded text-sm hover:opacity-90 disabled:opacity-50"
        >
          {refreshing ? "刷新中…" : "刷新看板"}
        </button>
      </div>

      <ConstraintBanner
        text={data.constraint_banner}
        level={data.market_state?.regime === "bear" ? "block" : "info"}
      />
      {prodNote && (
        <div className="text-xs text-on-surface-variant terminal-panel px-3 py-2">
          {prodNote}
          <span className="ml-2 text-on-surface-variant/80">
            （Qlib 排序 · 终端门控 · 你定仓位）
          </span>
        </div>
      )}
      {prod?.capabilities && <ProductionCapStrip prod={prod} />}

      {/* 一眼行动卡 */}
      <div className="terminal-panel p-4 border border-primary/25">
        <div className="flex flex-wrap items-center gap-2 mb-3">
          <span className="text-xs px-2 py-0.5 rounded bg-primary/15 text-primary">今日怎么做</span>
          <span className="text-xl font-semibold">{advice?.stance || "—"}</span>
          {data.market_state?.label && (
            <span className="text-xs px-2 py-0.5 rounded bg-surface-container text-on-surface-variant">
              市况 {data.market_state.label} · 情绪 {s.label}({s.score})
            </span>
          )}
        </div>
        <p className="text-sm leading-relaxed text-on-surface mb-3">{advice?.summary}</p>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-2 text-sm">
          <div className="rounded bg-gain/10 border border-gain/20 p-3">
            <div className="text-xs text-gain mb-1">可看（观察池）</div>
            {watchList.length ? (
              watchList.map((c) => (
                <div key={c.instrument} className="font-medium">
                  {c.name}
                  <span className="ml-1 font-label-mono text-xs text-on-surface-variant">
                    {codeShort(c.instrument)}
                  </span>
                </div>
              ))
            ) : (
              <div className="text-on-surface-variant text-xs">暂无</div>
            )}
          </div>
          <div className="rounded bg-tertiary/10 border border-tertiary/20 p-3">
            <div className="text-xs text-tertiary mb-1">先等（不追）</div>
            {waitList.length ? (
              waitList.map((c) => (
                <div key={c.instrument} className="font-medium">
                  {c.name}
                </div>
              ))
            ) : (
              <div className="text-on-surface-variant text-xs">无追高风险票</div>
            )}
          </div>
          <div className="rounded bg-surface-container-low p-3">
            <div className="text-xs text-on-surface-variant mb-1">操作纪律</div>
            <ul className="text-xs text-on-surface-variant space-y-1">
              {(advice?.rules || []).slice(0, 3).map((r) => (
                <li key={r}>• {r}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      {/* 精简情绪条 */}
      <div className="terminal-panel p-3">
        <div className="flex flex-wrap gap-4 text-sm items-center">
          <div>
            <span className="text-on-surface-variant text-xs mr-2">情绪</span>
            <span className="font-display text-2xl tabular-nums text-gain">{s.score}</span>
            <span className="ml-1 text-xs text-on-surface-variant">{s.label}</span>
          </div>
          <div className="text-on-surface-variant">
            涨停/跌停{" "}
            <span className="text-gain font-label-mono">{s.limit_up}</span>/
            <span className="text-loss font-label-mono">{s.limit_down}</span>
          </div>
          <div className="text-on-surface-variant">
            涨跌家数{" "}
            <span className="text-gain font-label-mono">{s.advance}</span>/
            <span className="text-loss font-label-mono">{s.decline}</span>
          </div>
          {data.indices.slice(0, 3).map((idx) => (
            <div key={idx.code}>
              <span className="text-xs text-on-surface-variant mr-1">{idx.name}</span>
              <span className={`font-label-mono ${tone(idx.change)}`}>{pct(idx.change)}</span>
            </div>
          ))}
        </div>
      </div>

      <div>
        <div className="mb-2">
          <div className="text-sm">
            今日主板龙头 {data.candidates.length} 只
            <span className="ml-2 text-xs text-on-surface-variant">看=观察 · 等=不追</span>
          </div>
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
          {data.candidates.map((c) => (
            <CandidateCard key={c.instrument} c={c} />
          ))}
        </div>
      </div>

      <div className="terminal-panel p-4">
        <div className="text-sm mb-3">热点板块 TOP5</div>
        {data.hot_sectors.length === 0 ? (
          <div className="text-sm text-on-surface-variant">板块数据暂不可用</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-xs text-on-surface-variant">
                <tr>
                  <th className="text-left py-2">#</th>
                  <th className="text-left py-2">板块</th>
                  <th className="text-right py-2">涨跌</th>
                  <th className="text-right py-2">主力净流入</th>
                  <th className="text-left py-2 pl-4">龙头股</th>
                  <th className="text-right py-2">龙头涨跌</th>
                </tr>
              </thead>
              <tbody>
                {data.hot_sectors.map((h) => (
                  <tr key={h.name} className="border-t border-outline-variant/50">
                    <td className="py-2.5 font-label-mono text-on-surface-variant">{h.rank}</td>
                    <td className="py-2.5 font-medium">{h.name}</td>
                    <td className={`py-2.5 text-right font-label-mono ${tone(h.change)}`}>
                      {pct(h.change)}
                    </td>
                    <td className={`py-2.5 text-right font-label-mono ${tone(h.net_inflow)}`}>
                      {moneyYi(h.net_inflow)}
                    </td>
                    <td className="py-2.5 pl-4">{h.leader_name || "—"}</td>
                    <td className={`py-2.5 text-right font-label-mono ${tone(h.leader_change)}`}>
                      {pct(h.leader_change)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="terminal-panel p-4">
        <div className="text-sm mb-3">相关 ETF</div>
        {data.etfs.length === 0 ? (
          <div className="text-sm text-on-surface-variant">ETF 行情暂不可用</div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-2">
            {data.etfs.map((e) => (
              <div key={e.instrument} className="bg-surface-container-low rounded p-3">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="font-medium">{e.name}</div>
                    <div className="font-label-mono text-xs text-on-surface-variant">
                      {codeShort(e.instrument)}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="font-label-mono tabular-nums">{e.close}</div>
                    <div className={`font-label-mono text-sm tabular-nums ${tone(e.change)}`}>
                      {pct(e.change)}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {(data.warnings || []).filter((w) => w !== "cached").length > 0 && (
        <div className="text-xs text-tertiary space-y-1">
          {data.warnings.filter((w) => w !== "cached" && w !== "stale-cached").map((w, i) => (
            <div key={`${i}-${w}`}>⚠ {w}</div>
          ))}
        </div>
      )}
    </div>
  );
}
