import { useEffect, useState } from "react";
import { fetchPortfolioDecisions } from "../api/client";
import type { PortfolioDecisionEvent } from "../types/api";
import { blockLabel, shortId } from "./EvidenceInfo";

const KIND: Record<string, string> = {
  scheduled_plan: "定时计划",
  scheduled_review: "定时复核",
  order_booked: "已入账",
  order_refused: "已拒绝",
};

const REVIEW: Record<string, string> = {
  suspended_or_no_quote: "停牌或无报价",
  limit_up: "涨停",
  limit_down: "跌停",
  st_risk: "ST 风险",
  release_changed: "信号已换版",
  account_changed: "账户已变化",
  not_executable_at_plan: "计划时不可成交",
  owner_changed: "分数来源已变化",
  review_expired: "超过复核截止时间",
  review_before_plan: "复核早于计划生成",
  original_plan_missing: "缺少原计划原件",
  original_plan_corrupt: "原计划原件损坏",
  original_plan_mismatch: "原计划与记录不一致",
  quote_version_missing: "缺少报价版本",
  not_in_original_plan: "不在原计划内",
  shares_mismatch: "股数与原计划不符",
  duplicate_order: "订单重复",
  missing_from_review: "复核缺少该订单",
  quote_time_missing: "报价缺少时间",
  quote_other_session: "报价非当日",
  quote_outside_window: "报价超出窗口",
  quote_in_future: "报价晚于复核时间",
  received_time_missing: "缺少报价接收时间",
  received_outside_window: "报价接收超出窗口",
  received_in_future: "报价接收晚于复核时间",
  change_missing: "缺少涨跌幅",
  batch_refused: "同批有订单被拒",
  not_submitted: "未提交",
  order_id_mismatch: "订单标识不符",
  review_quote_stale: "复核报价已过期",
  review_quote_mismatch: "与封存报价不符",
  quote_too_old: "实时报价已过期",
};

const ORIGIN: Record<string, string> = {
  scheduled: "定时计划",
  desk: "即时计划",
  manual: "人工记录",
  legacy_unknown: "旧计划（来源不明，仅供查看）",
};

function reviewLabel(code: string | null | undefined): string {
  if (!code) return "原因未知";
  if (code.startsWith("plan_blocked:")) return "原计划被拦截";
  return REVIEW[code] || code;
}

function Facts({ e }: { e: PortfolioDecisionEvent }) {
  const s = e.summary;
  if (!s) return null;
  const r = s.review;
  return (
    <div className="basis-full flex flex-wrap gap-x-4 gap-y-0.5 text-[11px] text-on-surface-variant">
      {(s.stage === "plan" || s.stage === "review") && (
        <span className={s.plan_blocked ? "text-error" : ""}>
          原计划：
          {s.plan_blocked
            ? `已拦截（${blockLabel(s.plan_blocked)}）`
            : r?.status === "legacy_unverified" || r?.blocked?.startsWith("original_plan")
              ? "无法核验"
              : "未拦截"}
          {s.stage === "plan" && s.deadline ? ` · ${s.deadline.slice(11)} 前可入账` : ""}
        </span>
      )}
      {r && (
        <span className={r.blocked || r.late ? "text-error" : ""}>
          复核结果：
          {r.status === "legacy_unverified"
            ? "旧记录，未核验原计划"
            : r.blocked
              ? `整份未通过（${reviewLabel(r.blocked)}）`
              : `通过 ${r.passed}，取消 ${r.cancelled}`}
          {r.late ? " · 迟到留档" : ""}
          {r.reviewed_at ? ` · 实际 ${r.reviewed_at.slice(11)}` : ""}
          {r.deadline ? ` · 截止 ${r.deadline.slice(11)} 前` : ""}
          {r.bookable_seconds != null && !r.late
            ? r.bookable_seconds > 0
              ? ` · 剩余可入账 ${r.bookable_seconds} 秒`
              : " · 仅留档"
            : ""}
        </span>
      )}
      {(s.booked?.review_event || s.refused?.review_event) && (
        <span>
          依据复核：{s.booked?.review_event || s.refused?.review_event}
          {s.booked?.reviewed_at ? ` · ${s.booked.reviewed_at.slice(11)}` : ""}
        </span>
      )}
      {s.stage !== "unreadable" && (
        <span>
          入账事实：{s.booked ? `已入账 ${s.booked.executed} 笔` : "本条未产生成交"}
          {s.booked?.order_ids?.length ? ` · 订单 ${s.booked.order_ids.join("、")}` : ""}
        </span>
      )}
      {s.origin && (s.stage !== "review" && (s.stage !== "plan" || s.origin !== "scheduled")) && (
        <span>来源：{ORIGIN[s.origin] || s.origin}</span>
      )}
    </div>
  );
}

function describe(e: PortfolioDecisionEvent): string {
  const b = e.body;
  if (b.unreadable) return "记录损坏，无法读取";
  const held = Object.keys(b.holdings || {}).length;
  if (e.kind === "order_refused") {
    const off = e.summary?.refused?.unexecuted || [];
    return [
      b.reason || "原因未知",
      ...off.map((o) => `${o.instrument.slice(2)} 未执行：${reviewLabel(o.reason)}`),
    ].join(" · ");
  }
  if (e.kind === "order_booked") {
    const parts = [`${b.source === "manual" ? "手录" : "模拟"} ${b.executed?.length ?? 0} 笔`];
    for (const s of b.skipped || []) parts.push(`${s.instrument.slice(2)} 跳过：${s.reason}`);
    for (const c of b.clipped || []) parts.push(`${c.instrument.slice(2)} 裁切 ${c.requested}→${c.filled}`);
    const skipped = new Set((b.skipped || []).map((s) => s.instrument));
    for (const o of b.review_ref?.not_booked || [])
      if (!skipped.has(o.instrument)) parts.push(`${o.instrument.slice(2)} 未入账：${reviewLabel(o.reason)}`);
    return parts.join(" · ");
  }
  if (e.kind === "scheduled_review") {
    const rows = b.orders || [];
    const off = rows.filter((o) => o.review === "cancelled");
    if (e.summary?.review?.blocked) return `取消 ${off.length} / ${rows.length}`;
    return [
      `通过 ${rows.length - off.length} / ${rows.length}`,
      ...off.map((o) => `${o.instrument.slice(2)} 取消：${reviewLabel(o.reason)}`),
    ].join(" · ");
  }
  const d = b.decision;
  const sells = d?.sells?.length ?? 0;
  const buys = d?.buys?.length ?? 0;
  return [
    sells + buys ? `卖 ${sells} · 买 ${buys}` : "无需调仓",
    `持仓 ${held} 只`,
    !e.summary && b.binding?.blocked ? blockLabel(b.binding.blocked) : "",
  ]
    .filter(Boolean)
    .join(" · ");
}

export default function DecisionLog({ refreshKey }: { refreshKey: string }) {
  const [items, setItems] = useState<PortfolioDecisionEvent[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let live = true;
    fetchPortfolioDecisions()
      .then((r) => {
        if (!live) return;
        setItems(r.items);
        setError("");
      })
      .catch((e: unknown) => live && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      live = false;
    };
  }, [refreshKey]);

  return (
    <section className="terminal-panel p-4 space-y-2" aria-label="决策记录">
      <div className="flex items-baseline justify-between gap-2">
        <h4 className="text-sm font-medium text-on-surface">决策记录</h4>
        <span className="text-[11px] text-on-surface-variant">定时计划与复核、入账结果和被拒绝的订单</span>
      </div>
      {error && <div className="text-xs text-error">决策记录读取失败：{error}</div>}
      {items && items.length === 0 && <div className="text-xs text-on-surface-variant">暂无决策记录</div>}
      {!!items?.length && (
        <ul className="divide-y divide-outline-variant/60 text-xs max-h-72 overflow-y-auto">
          {items.map((e) => (
            <li key={e.id} className="py-1.5 flex flex-wrap gap-x-3 gap-y-0.5">
              <span className="font-label-mono text-on-surface-variant">{e.recorded_at.slice(0, 16)}</span>
              <span className={e.kind === "order_refused" ? "text-error" : "text-on-surface"}>
                {KIND[e.kind] || e.kind}
              </span>
              <span className="flex-1 min-w-[12rem] break-words text-on-surface-variant">{describe(e)}</span>
              <span className="font-label-mono text-[10px] text-on-surface-variant" title={e.release_id || ""}>
                {shortId(e.release_id)}
              </span>
              <Facts e={e} />
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
