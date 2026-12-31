import type { ReactNode } from "react";
import { useEffect, useState } from "react";
import { fetchPipelineOperations } from "../api/client";
import type { IdentityDimension, PipelineLane, PipelineOperations, PipelineStage, PromotionTermsView } from "../types/api";
import { ownerLabel, shortId } from "./EvidenceInfo";

const POLL_MS = 30_000;

const STATUS: Record<string, string> = {
  ok: "成功",
  running: "运行中",
  idle: "空闲",
  unknown: "未知",
  degraded: "部分失败",
  superseded: "已被新版本替代",
  failed: "失败",
  previous_batch: "上一批结果",
  interrupted: "中断",
  timeout: "超时",
  lock_timeout: "等锁超时",
  oom: "内存超限",
  memory_pressure: "内存压力中止",
  killed: "被强杀",
  terminated: "被终止",
  insufficient_memory: "内存预算不足",
  isolation_unavailable: "隔离不可用",
  isolation_unconfirmed: "隔离未确认",
  leaked_processes: "残留进程",
  input_changed: "输入已变化",
  skipped: "已跳过",
  busy: "忙",
  warn: "警告",
  fail: "失败",
  blocked: "已阻断",
  not_scheduled: "未安排",
  missing: "缺失",
  unreadable: "不可读",
  conflict: "配置冲突",
  outdated_protocol: "协议过期",
  other_release: "对应其他版本",
  lagging: "滞后",
  standalone: "独立阶段",
  inline: "随组合运行",
  no_active: "无在途候选",
  shadow: "影子观察中",
  awaiting_approval: "等待人工审批",
  research_comparison: "旧版研究占位",
  research_only: "仅研究",
  rejected: "未通过",
  insufficient: "证据不足",
  invalidated: "已失效",
  pending: "待定",
  approved: "已批准",
  dismissed: "已处置",
  staged: "已登记",
};

const ISSUE: Record<string, string> = {
  unknown_calendar: "交易日历未知",
  data_missing: "缺少行情状态",
  future_data: "行情日期在未来",
  future_asof: "信号日期在未来",
  same_day_revision: "同日行情内容已修订",
  data_version_differs: "信号与当前行情版本不同",
  data_version_incomparable: "版本不可比，无法判断是否修订",
  data_version_missing: "缺少版本字段",
  batch_unverified: "批次未验证（缺少批次号）",
  receipt_missing: "本批缺少发布回执",
  receipt_of_other_run: "回执属于其他批次",
  late_run_superseded: "有迟到批次被替代",
  data_version_sample_stale: "借用的版本采样已过期",
  signal_day_mismatch: "信号日与行情日不一致",
  signal_day_missing: "缺少信号日",
  data_day_missing: "缺少行情日",
  signal_day_future: "信号日在未来",
  target_unknown: "目标交易日未知",
  target_not_reached: "目标交易日尚未完成",
  target_exceeded: "信号日晚于目标交易日",
  target_pending_schedule: "夜间日更未到，沿用上一交易日",
  release_missing: "缺少发布号",
  release_unreadable: "发布不可读或不完整",
  receipt_release_mismatch: "回执发布号与当前发布不一致",
  receipt_asof_conflict: "回执日期与信号日冲突",
  receipt_data_conflict: "回执行情版本与发布冲突",
  receipt_time_conflict: "回执时间与发布时间冲突",
  receipt_incomplete: "回执缺少日期、版本或时间",
  job_report_missing: "缺少日更作业报告",
  job_failed: "日更作业失败",
  job_outcome_unknown: "作业结果未知",
  job_release_mismatch: "作业报告的发布与当前发布不一致",
  job_running: "日更作业运行中",
  job_unknown: "作业状态未知",
  artifact_time_missing: "缺少产物生成时间",
  artifact_time_invalid: "产物生成时间无效",
  artifact_time_future: "产物生成时间在未来",
  artifact_before_session: "产物生成早于信号日",
  generated_time_conflict: "生成时间与发布时间冲突",
  effective_time_missing: "缺少生效时间",
  effective_time_invalid: "生效时间无效",
  effective_time_conflict: "生效时间与发布时间冲突",
  identity_unavailable: "无法读取身份核验结果",
};

const DIMENSION: Record<string, string> = {
  version: "行情版本",
  session: "交易日",
  target: "目标日",
  receipt: "回执",
  batch: "批次",
  job: "作业",
  artifact_time: "生成时间",
  effective_time: "生效时间",
};

const NOTE: Record<string, string> = {
  market_closed: "今日休市，沿用最近交易日",
  before_close: "今日尚未收盘，目标为上一交易日",
  no_change: "本次发布内容无变化",
  same_day_rerun: "同日重跑",
  effective_next_session: "下一交易日开盘生效",
};

const LEVEL: Record<string, string> = { ok: "通过", info: "提示", warn: "警告", fail: "冲突" };

function label(s: string | null | undefined): string {
  return s ? STATUS[s] || s : "未知";
}

function statusTone(s: string | null | undefined): string {
  if (s === "ok" || s === "idle") return "text-loss border-loss/30 bg-loss/10";
  if (s === "running") return "text-primary border-primary/40 bg-primary/10";
  if (!s || ["unknown", "degraded", "warn", "skipped", "busy", "superseded", "previous_batch", "not_scheduled",
    "missing", "outdated_protocol", "other_release", "lagging", "no_active", "shadow", "awaiting_approval",
    "research_comparison", "standalone", "inline"].includes(s))
    return "text-tertiary border-tertiary/40 bg-tertiary/10";
  return "text-error border-error/40 bg-error/10";
}

function Pill({ status }: { status: string | null | undefined }) {
  return (
    <span className={`inline-block px-1.5 py-0.5 rounded border text-[11px] whitespace-nowrap ${statusTone(status)}`}>
      {label(status)}
    </span>
  );
}

function duration(sec: number | null | undefined): string {
  if (sec == null) return "—";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return h ? `${h}时${m}分` : m ? `${m}分${sec % 60}秒` : `${sec}秒`;
}

function bytes(v: number | null | undefined): string {
  if (v == null) return "—";
  return v >= 1024 ** 3 ? `${(v / 1024 ** 3).toFixed(1)}G` : `${(v / 1024 ** 2).toFixed(0)}M`;
}

function events(e: Record<string, number> | null | undefined): string {
  return Object.entries(e || {})
    .filter(([, n]) => n > 0)
    .map(([k, n]) => `${k}×${n}`)
    .join(" ");
}

function Lane({ title, lane }: { title: string; lane: PipelineLane }) {
  const job = lane.job || lane.last;
  return (
    <div className="bg-surface-container-low rounded p-3 space-y-1">
      <div className="flex items-center justify-between">
        <span className="text-xs text-on-surface-variant">{title}</span>
        <Pill status={lane.state} />
      </div>
      {lane.state === "unknown" && <div className="text-xs text-tertiary">锁被占用，持有者无法确认</div>}
      {lane.job && (
        <>
          <div className="text-sm font-medium">
            {lane.job.task} · {lane.job.stage || "准备中"}
          </div>
          <div className="text-[11px] font-label-mono text-on-surface-variant">
            已运行 {duration(lane.job.elapsed_sec)} · 开始于 {lane.job.started_at}
          </div>
        </>
      )}
      {lane.last && (
        <div className="text-[11px] text-on-surface-variant">
          上次 {lane.last.task}：{label(lane.last.status)} · {lane.last.finished_at || lane.last.started_at}
          {lane.last.exit_code ? ` · 退出码 ${lane.last.exit_code}` : ""}
        </div>
      )}
      {!job && lane.state === "idle" && <div className="text-[11px] text-on-surface-variant">尚无任务记录</div>}
      {job?.run_id && <div className="text-[10px] font-label-mono text-on-surface-variant truncate">{job.run_id}</div>}
    </div>
  );
}

function Field({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="bg-surface-container-low rounded p-3 space-y-1 min-w-0">
      <div className="text-xs text-on-surface-variant">{name}</div>
      {children}
    </div>
  );
}

function StageRow({ s }: { s: PipelineStage }) {
  const ev = events(s.cgroup_events);
  return (
    <tr className="border-t border-outline-variant/50">
      <td className="py-1.5 pr-3 font-medium">{s.stage}</td>
      <td className="py-1.5 pr-3"><Pill status={s.status} /></td>
      <td className="py-1.5 pr-3 font-label-mono text-on-surface-variant whitespace-nowrap">
        {s.status === "running" ? `已运行 ${duration(s.elapsed_sec)}` : s.finished_at || "—"}
      </td>
      <td className="py-1.5 pr-3 font-label-mono whitespace-nowrap">
        {bytes(s.memory_peak)} / {bytes(s.memory_limit)}
      </td>
      <td className="py-1.5 pr-3 font-label-mono">{s.exit_code ?? "—"}</td>
      <td className="py-1.5 text-on-surface-variant">
        {[s.reason, s.daemon_reason, ev].filter(Boolean).join(" · ") || "—"}
        {s.components && (
          <div className="font-label-mono text-[10px]">
            {Object.entries(s.components).map(([k, v]) => `${k}:${label(v.status)}`).join(" ")}
          </div>
        )}
      </td>
    </tr>
  );
}

function Line({ children, warn, title }: { children: ReactNode; warn?: boolean; title?: string | null }) {
  return (
    <div className={`text-[11px] break-all ${warn ? "text-tertiary" : "text-on-surface-variant"}`} title={title || undefined}>
      {children}
    </div>
  );
}

function Terms({ t, frozen }: { t?: PromotionTermsView | null; frozen?: boolean }) {
  if (!t) return null;
  const icir = t.rules.long_icir_lift;
  return (
    <>
      {frozen && (
        <Line title={t.digest}>
          已冻结条款：
          {Object.entries(t.values).map(([k, v]) => `${k} ${v.direction || ""} ${v.value ?? "未设"}`).join("，")}
        </Line>
      )}
      {t.missing.length > 0 && <Line warn>条款缺项：{t.missing.map((m) => `${m.key}（${m.unit}）`).join("、")}</Line>}
      {t.errors.map((e) => <Line key={e} warn>{e}</Line>)}
      {icir && (
        <Line warn={!icir.kind} title={icir.source}>
          长期 ICIR：{icir.expression}
          {icir.kind === "noninferiority" ? "（允许下降）" : icir.kind === "improvement" ? "（要求提升）" : "（未确定）"}
        </Line>
      )}
    </>
  );
}

const JOB_OUTCOME: Record<string, string> = { ok: "本次作业成功", failed: "本次作业失败", running: "本次作业运行中" };
const VERSION_OUTCOME: Record<string, string> = {
  verified: "版本与批次已核验",
  revised: "同日行情已修订，当前信号基于旧内容",
  unverified: "新版本未核验",
};

function Outlook({ o }: { o?: PipelineOperations["outlook"] }) {
  if (!o) return null;
  const r = o.release;
  return (
    <div className="space-y-0.5" aria-label="作业、发布与版本核验">
      <Line warn={o.job !== "ok" && o.job !== "running"}>{JOB_OUTCOME[o.job] || "本次作业结果未知"}</Line>
      <Line warn={!r.readable || !r.from_this_job} title={r.release_id}>
        {!r.readable
          ? "没有可读的发布"
          : `${r.from_this_job ? "本次发布可读" : "上次成功发布仍可读"} · ${r.asof || "—"} · ${shortId(r.release_id)}`}
      </Line>
      <Line warn={o.version !== "verified"}>{VERSION_OUTCOME[o.version] || VERSION_OUTCOME.unverified}</Line>
      <div className={`text-[11px] font-medium ${o.ready === true ? "text-loss" : "text-tertiary"}`} data-testid="readiness">
        {o.ready === true
          ? "整体就绪，满足本次使用要求"
          : o.usage?.current
            ? "本批尚未就绪，上一交易日发布仍有效"
            : r.readable
              ? "整体未就绪，当前发布仅供查看"
              : "整体未就绪"}
      </div>
      {o.usage?.blocked_by.filter((i) => ["job_running", "job_unknown", "release_unreadable", "identity_unavailable"].includes(i) || (i === "job_failed" && o.daily_state !== "failed")).map((i) => (
        <Line key={i} warn>{ISSUE[i] || i}</Line>
      ))}
    </div>
  );
}

function Dimensions({ dims, notes }: { dims: Record<string, IdentityDimension>; notes?: string[] }) {
  return (
    <div className="space-y-0.5" aria-label="分项核验">
      {Object.entries(dims).map(([k, d]) => (
        <div key={k} title={`来源 ${d.source}`} data-dimension={k}
          className={`text-[11px] break-all ${d.level === "fail" ? "text-error" : d.level === "warn" ? "text-tertiary" : "text-on-surface-variant"}`}>
          {DIMENSION[k] || k} · {d.status === "absent" ? "无回执，未核验" : LEVEL[d.level] || d.level}
          {d.reasons.length > 0 && `：${d.reasons.map((i) => ISSUE[i] || i).join("；")}`}
          {d.at && ` · ${d.at}`}
          {d.source === "freshness" && ` · 取自健康检查，采样于 ${d.sampled_at?.replace("T", " ") || "未知时间"}`}
        </div>
      ))}
      {notes?.map((n) => <Line key={n}>{NOTE[n] || n}</Line>)}
    </div>
  );
}

function EvidenceSections({ ops }: { ops: PipelineOperations }) {
  const { chain, champion, candidate, weekly, snapshot } = ops;
  const a = candidate?.active;
  const last = candidate?.recent?.[0];
  const w = weekly?.report;
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-2">
      <Field name="数据与日更链路">
        <Outlook o={ops.outlook} />
        {chain?.error ? <Line warn>{chain.error}</Line> : (
          <>
            <Line>预期 {chain?.expected || "未知"} · 行情 {chain?.data_asof || "—"} · 信号 {chain?.signal_asof || "—"}</Line>
            <Line title={chain?.data_version}>行情版本 {shortId(chain?.data_version)} · 信号所用 {shortId(chain?.signal_data_version)}</Line>
            <Line title={chain?.release_id}>当前 release {shortId(chain?.release_id)}</Line>
            {chain?.identity && (
              <Line>
                检查 {chain.identity.checked_at} · 目标日 {chain.identity.target_day || "未知"} · 产物生成{" "}
                {chain.identity.artifact_at || "—"}
              </Line>
            )}
            <Line warn={!chain?.receipt} title={chain?.receipt?.job_run_id}>
              本批回执 {chain?.receipt ? `${shortId(chain.receipt.release_id)} · ${chain.receipt.published_at || ""}` : "无"}
            </Line>
            {!!chain?.lag_sessions && <Line warn>目标日未到，差 {chain.lag_sessions} 个交易日</Line>}
            {chain?.identity?.dimensions && <Dimensions dims={chain.identity.dimensions} notes={chain.identity.notes} />}
            {chain?.issues
              ?.filter((i) => !Object.values(chain.identity?.dimensions || {}).some((d) => d.reasons.includes(i)))
              .map((i) => <Line key={i} warn>{ISSUE[i] || i}</Line>)}
            {chain?.late && <Line warn>迟到批次 {chain.late.job_run_id} · {label(chain.late.publication)}</Line>}
          </>
        )}
      </Field>
      <Field name="正式与候选">
        <Line warn={champion?.state !== "official"} title={champion?.scores_release_id}>
          当日分数 {champion?.state === "none" ? "无" : ownerLabel(champion?.state)} · 来源 {shortId(champion?.scores_release_id)}
        </Line>
        {champion?.bundle && <Line title={champion.model_version}>组合 {champion.bundle.slice(0, 10)} · {champion.fitted_state || "拟合状态未知"}</Line>}
        {champion?.weights && (
          <Line>{Object.entries(champion.weights).map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(" ")}</Line>
        )}
        <Pill status={candidate?.state} />
        {candidate?.error && <Line warn>{candidate.error}</Line>}
        {a ? (
          <>
            <Line>{a.candidate_id} · 冻结于 {a.frozen_at || "—"}</Line>
            {a.legacy_hold ? <Line warn>旧版研究占位，需人工审计处置</Line> : (
              <>
                <Line>有效日 {a.valid_days ?? a.mature_forward_days ?? 0}/{a.required_forward_days ?? "—"} · 完整周 {a.complete_weeks ?? a.elapsed_weeks ?? 0}/{a.required_weeks ?? "—"}</Line>
                <Line>最早成熟 {a.earliest_maturity || "—"} · 裁决截止 {a.deadline || "—"}</Line>
                {!!a.missing_dates?.length && <Line warn>缺失日期 {a.missing_dates.join("、")}</Line>}
                {!!a.retries && <Line warn>重试 {a.retries} 次 · {a.reason}</Line>}
                {a.status === "awaiting_approval" && <Line warn>判据已通过，等待人工审批</Line>}
                {!!a.remaining?.length && <Line title={a.remaining.join("、")}>剩余条件 {a.remaining.length} 项</Line>}
              </>
            )}
            <Terms t={a.frozen_terms} frozen />
          </>
        ) : (
          <>
            {last && <Line warn>最近候选 {label(last.status)}{last.reason ? ` · ${last.reason}` : ""}</Line>}
            <Terms t={candidate?.configured} />
          </>
        )}
      </Field>
      <Field name="周频证据">
        <div className="flex flex-wrap items-center gap-2">
          <Pill status={weekly?.state} />
          <span className="text-[11px] text-on-surface-variant">调度 {label(weekly?.schedule)}</span>
        </div>
        {weekly?.error && <Line warn>{weekly.error}</Line>}
        {w ? (
          <>
            <Line warn={w.protocol !== weekly?.expected_protocol}>协议 {w.protocol || "未知"}</Line>
            <Line title={w.release_id}>输入 {shortId(w.release_id)} · 数据 {shortId(w.data_version)}</Line>
            <Line title={w.scope_id}>目标池 {w.pool || "未知"} · {w.execution === "daily_bar_proxy" ? "日线代理成交" : w.execution || "执行方式未知"}</Line>
            <Line>截止 {w.end || "—"} · 调仓点 {w.n_rebalances ?? "—"} · 有效周 {w.n_weeks ?? "—"}</Line>
            <Line warn={!w.forward_dates}>真实前瞻 {w.forward_dates ?? "未知"} 日 · 重放 {w.replay_dates ?? "—"} 日</Line>
            {w.blocked_reason && <Line warn>{w.blocked_reason}</Line>}
          </>
        ) : (
          <Line warn={weekly?.state !== "not_scheduled"}>{weekly?.state === "missing" ? "已安排但尚无产物" : "无周频报告"}</Line>
        )}
        {Object.entries(weekly?.portfolio || {}).map(([k, v]) => (
          <Line key={k} warn={!["ok", "skipped", "not_scheduled", "standalone"].includes(v.status)}>
            {k}：{label(v.status)}{v.reason ? ` · ${v.reason}` : ""}
          </Line>
        ))}
        {ops.intraday && (
          <>
            {ops.intraday.error && <Line warn>{ops.intraday.error}</Line>}
            <Line warn={!ops.intraday.complete_days}>
              盘中报价 {ops.intraday.complete_days ?? 0} 日
              {ops.intraday.latest_day ? ` · 最近 ${ops.intraday.latest_day}` : " · 尚无完整的 14:45/14:50 记录"}
            </Line>
            {!!ops.intraday.incomplete_days?.length && (
              <Line warn>缺一个阶段：{ops.intraday.incomplete_days.join("、")}</Line>
            )}
            {ops.intraday.last_attempt?.status === "failed" && (
              <Line warn>
                采集失败 {ops.intraday.last_attempt.session} {ops.intraday.last_attempt.stage} ·{" "}
                {ops.intraday.last_attempt.reason}
              </Line>
            )}
          </>
        )}
      </Field>
      <Field name="对外镜像">
        <Pill status={snapshot?.state} />
        {snapshot?.error && <Line warn>{snapshot.error}</Line>}
        <Line title={snapshot?.snapshot_id}>snapshot {snapshot?.snapshot_id || "无"}</Line>
        <Line>最近成功 {snapshot?.created_at || "—"}</Line>
        <Line title={snapshot?.release_id}>对应 release {shortId(snapshot?.release_id)}</Line>
        {Object.entries(snapshot?.omitted_optional || {}).map(([k, v]) => (
          <Line key={k} warn>已拒可选文件 {k}：{v}</Line>
        ))}
      </Field>
    </div>
  );
}

export default function PipelineStatusCard({ collapsible = false }: { collapsible?: boolean }) {
  const [ops, setOps] = useState<PipelineOperations | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState(!collapsible);

  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const res = await fetchPipelineOperations();
        if (alive) {
          setOps(res);
          setError(null);
        }
      } catch (e) {
        if (alive) setError(e instanceof Error ? e.message : "状态读取失败");
      } finally {
        if (alive) timer = window.setTimeout(tick, POLL_MS);
      }
    };
    void tick();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, []);

  const queue = Object.entries(ops?.research_queue || {});
  const fail = ops?.last_failure;
  const pub = ops?.publication;

  return (
    <section className="terminal-panel p-4 space-y-3" aria-label="流水线状态">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h4 className="text-sm font-medium">流水线状态</h4>
          {ops && (
            <>
              <span className="text-[11px] text-on-surface-variant">日更</span>
              <Pill status={ops.daily.state} />
              <span className="text-[11px] text-on-surface-variant">核心任务</span>
              <Pill status={ops.core.state} />
              <span className="text-[11px] text-on-surface-variant">研究</span>
              <Pill status={ops.research.state} />
              {ops.alerts.length > 0 && (
                <span className="text-[11px] text-error">{ops.alerts.length} 条告警</span>
              )}
            </>
          )}
        </div>
        <div className="flex items-center gap-3 text-[11px] text-on-surface-variant">
          <span className="font-label-mono">{ops ? `${ops.generated_at} · 每 30 秒刷新` : error ? "" : "读取中…"}</span>
          {collapsible && (
            <button onClick={() => setOpen((v) => !v)} aria-expanded={open} className="text-primary hover:underline">
              {open ? "收起" : "展开"}
            </button>
          )}
        </div>
      </div>
      {error && <div className="text-xs text-error">{error}{ops ? `（状态已失效，显示 ${ops.generated_at} 的上次结果）` : ""}</div>}

      {open && ops && (
        <>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-2">
            <Lane title="核心流水线" lane={ops.core} />
            <Lane title="研究车道" lane={ops.research} />
            <Field name="行情数据">
              <div className="flex items-center gap-2">
                <Pill status={ops.data?.status} />
                <span className="font-label-mono text-sm">{ops.data?.calendar_end || "—"}</span>
              </div>
              <div className="text-[11px] text-on-surface-variant">
                包 {ops.data?.tag || "—"} · {ops.data?.updated_at?.replace("T", " ") || "时间未知"}
              </div>
              {ops.data?.reason && <div className="text-[11px] text-error">{ops.data.reason}</div>}
            </Field>
            <Field name="信号发布">
              <div className="flex items-center gap-2">
                <Pill status={pub?.ok ? "ok" : pub?.release_id ? "failed" : "unknown"} />
                <span className="font-label-mono text-sm">{pub?.asof || "—"}</span>
              </div>
              <div className="text-[11px] font-label-mono text-on-surface-variant truncate" title={pub?.release_id || ""}>
                {shortId(pub?.release_id)} · 生效 {pub?.effective_from || "—"}
              </div>
              {pub?.reason && <div className="text-[11px] text-tertiary break-all">{pub.reason}</div>}
            </Field>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-2">
            <Field name="最近日更批次">
              <div className="flex items-center gap-2">
                <Pill status={ops.daily.state} />
                <span className="font-label-mono text-xs">目标日 {ops.daily.target || "—"}</span>
              </div>
              <div className="text-[11px] font-label-mono text-on-surface-variant truncate">
                {ops.daily.job_run_id || "批次未知"} · 完成 {ops.daily.finished_at || "—"}
              </div>
              {ops.daily.failures?.map((f) => (
                <div key={f.stage} className="text-[11px] text-error" title={f.detail}>
                  {f.stage}: {f.reason}
                </div>
              ))}
            </Field>
            <Field name="新鲜度检查">
              <div className="flex items-center gap-2">
                <Pill status={ops.freshness?.status} />
                <span className="text-[11px] font-label-mono text-on-surface-variant">
                  {ops.freshness?.checked_at?.replace("T", " ") || "未运行"}
                </span>
              </div>
              {ops.freshness?.stale && <Line warn>该检查早于最近一次发布或已过期，不代表当前状态</Line>}
              {ops.freshness?.problems.map((p) => (
                <div key={p.name} className="text-[11px] text-tertiary break-all">
                  {p.name}: {p.detail}
                </div>
              ))}
            </Field>
            <Field name="页面预热">
              <div className="flex items-center gap-2">
                <Pill status={ops.prewarm ? (ops.prewarm.ok ? "ok" : "failed") : "unknown"} />
                <span className="text-[11px] font-label-mono text-on-surface-variant">
                  {ops.prewarm?.finished_at || "未运行"}
                </span>
              </div>
              {ops.prewarm?.pages?.map((p) => (
                <Line key={p.page} warn={!p.ok} title={p.scores_release_id || p.release_id}>
                  {p.page} {p.ok ? `${p.seconds ?? 0}s` : p.reason} · {shortId(p.release_id)}
                  {p.asof ? ` · ${p.asof}` : ""}
                </Line>
              ))}
              {ops.prewarm?.expired && <Line warn>预热缓存已超过新鲜期</Line>}
              {ops.prewarm?.mixed_versions && <Line warn>页面间版本不一致</Line>}
              {ops.prewarm && ops.prewarm.current === false && <Line warn>预热版本不是当前 release</Line>}
              {ops.prewarm?.business_unchanged === false && <Line warn>预热期间业务数据发生变化</Line>}
            </Field>
          </div>

          <EvidenceSections ops={ops} />

          {(fail || ops.alerts.length > 0) && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-2">
              {fail && (
                <div className="rounded border border-error/40 bg-error/5 p-3 space-y-1 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="text-on-surface-variant">最近失败</span>
                    <span className="font-medium">{fail.stage}</span>
                    <Pill status={fail.status} />
                    <span className="ml-auto font-label-mono text-[11px] text-on-surface-variant">{fail.at || "—"}</span>
                  </div>
                  <div className="break-all">{fail.reason}</div>
                  <div className="font-label-mono text-[11px] text-on-surface-variant break-all">
                    {[fail.run_id, fail.exit_code != null ? `退出码 ${fail.exit_code}` : null,
                      fail.memory_peak ? `峰值 ${bytes(fail.memory_peak)}` : null,
                      fail.daemon_reason, events(fail.cgroup_events)].filter(Boolean).join(" · ")}
                  </div>
                </div>
              )}
              {ops.alerts.length > 0 && (
                <div className="rounded border border-tertiary/40 p-3 space-y-1 text-xs">
                  <div className="text-on-surface-variant">未恢复告警</div>
                  {ops.alerts.map((a) => (
                    <div key={`${a.target}-${a.stage}-${a.reason}`} title={a.detail}>
                      <span className="font-medium">{a.stage}</span> {a.reason}
                      <span className="ml-2 text-[11px] text-on-surface-variant font-label-mono">
                        {a.target} · ×{a.count ?? 1} · {a.delivery === "skipped" ? "仅本地记录" : a.delivery}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {queue.length > 0 && (
            <div className="text-[11px] text-on-surface-variant">
              待运行研究：{queue.map(([k, v]) => `${k}（${v.reason || "排队"}）`).join("、")}
            </div>
          )}
          {ops.scopes.length > 0 && (
            <div className="flex flex-wrap gap-2 text-[11px] font-label-mono">
              {ops.scopes.map((s) => (
                <span key={s.name} className="px-2 py-1 rounded bg-surface-container-low">
                  {s.name} {bytes(s.memory_current)} · 峰值 {bytes(s.memory_peak)} / {bytes(s.memory_max)}
                </span>
              ))}
            </div>
          )}
          {ops.stages.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-on-surface-variant whitespace-nowrap">
                  <tr>
                    <th className="pb-1 pr-3 font-normal">重任务</th>
                    <th className="pb-1 pr-3 font-normal">最近结果</th>
                    <th className="pb-1 pr-3 font-normal">完成时间</th>
                    <th className="pb-1 pr-3 font-normal">内存峰值/上限</th>
                    <th className="pb-1 pr-3 font-normal">退出码</th>
                    <th className="pb-1 font-normal">原因</th>
                  </tr>
                </thead>
                <tbody>
                  {ops.stages.map((s) => <StageRow key={s.stage} s={s} />)}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-[11px] text-on-surface-variant">尚无隔离重任务记录</div>
          )}
        </>
      )}
    </section>
  );
}
