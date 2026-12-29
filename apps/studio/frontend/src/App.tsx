import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import type { QlibStatusResponse } from "./types/api";
import {
  fetchHealth,
  fetchQlibStatus,
  fetchSettings,
  saveQlibDataPath,
} from "./api/client";
import Sidebar from "./components/Sidebar";
import ReadinessBanner from "./components/ReadinessBanner";
import StatusCards from "./components/StatusCards";
import DataPathSection from "./components/DataPathSection";
import DataHealth from "./components/DataHealth";
import Warnings from "./components/Warnings";
import PipelineStatusCard from "./components/PipelineStatusCard";
import { useTranslation } from "./i18n";

const DecisionDesk = lazy(() => import("./components/DecisionDesk"));
const RadarBoard = lazy(() => import("./components/RadarBoard"));
const LeaderBoard = lazy(() => import("./components/LeaderBoard"));
const WatchFocus = lazy(() => import("./components/WatchFocus"));
const DecisionTerminal = lazy(() => import("./components/DecisionTerminal"));
const WorkflowRunner = lazy(() => import("./components/WorkflowRunner"));
const ExperimentCenter = lazy(() => import("./components/ExperimentCenter"));
const BacktestAnalyzer = lazy(() => import("./components/BacktestAnalyzer"));
const RDAgentRunner = lazy(() => import("./components/RDAgentRunner"));

export default function App() {
  const [backendOk, setBackendOk] = useState(false);
  const [backendError, setBackendError] = useState(false);
  const [qlibStatus, setQlibStatus] = useState<QlibStatusResponse | null>(null);
  const [dataPath, setDataPath] = useState("");
  const [appVersion, setAppVersion] = useState("");
  const [currentPage, setCurrentPage] = useState("desk");

  const { t, language, setLanguage } = useTranslation();

  const loadAll = useCallback(async () => {
    setBackendError(false);
    try {
      const [health, status, settings] = await Promise.all([
        fetchHealth(),
        fetchQlibStatus(),
        fetchSettings(),
      ]);
      setAppVersion(health.version);
      setQlibStatus(status);
      setDataPath(settings.qlib_data_path);
      setBackendOk(true);
    } catch {
      setBackendOk(false);
      setBackendError(true);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleSave = async (path: string) => {
    const res = await saveQlibDataPath(path);
    setDataPath(res.qlib_data_path);
    const status = await fetchQlibStatus();
    setQlibStatus(status);
  };

  const ready = qlibStatus?.ready ?? false;

  const pageTitle =
    currentPage === "desk"
      ? t("desk.title")
      : currentPage === "radar"
        ? t("radar.title")
        : currentPage === "leaders"
          ? t("leaders.title")
          : currentPage === "focus"
            ? t("focus.title")
            : currentPage === "decision"
              ? t("decision.title")
              : currentPage === "dashboard"
                ? t("dashboard.title")
                : currentPage === "workflows"
                  ? t("workflow.title")
                  : currentPage === "experiments"
                    ? t("experiment.title")
                    : currentPage === "backtest"
                      ? t("backtest.title")
                      : t("rdagent.title");

  const pageSubtitle =
    currentPage === "desk"
      ? t("desk.subtitle")
      : currentPage === "radar"
        ? t("radar.subtitle")
        : currentPage === "leaders"
          ? t("leaders.subtitle")
          : currentPage === "focus"
            ? t("focus.subtitle")
            : currentPage === "decision"
              ? t("decision.subtitle")
              : currentPage === "dashboard"
                ? t("dashboard.subtitle")
                : currentPage === "workflows"
                  ? t("workflow.subtitle")
                  : currentPage === "experiments"
                    ? t("experiment.subtitle")
                    : currentPage === "backtest"
                      ? t("backtest.subtitle")
                      : t("rdagent.subtitle");

  const mobilePages: { id: string; label: string }[] = [
    { id: "desk", label: t("nav.desk") },
    { id: "radar", label: t("nav.radar") },
    { id: "decision", label: t("nav.decision") },
    { id: "backtest", label: t("nav.backtestAnalyzer") },
    { id: "experiments", label: t("nav.experiments") },
    { id: "workflows", label: t("nav.workflows") },
    { id: "rdagent", label: t("nav.rdAgentCenter") },
    { id: "dashboard", label: t("nav.workbench") },
  ];

  const hideChromeHeader = currentPage === "desk";

  return (
    <div className="min-h-screen flex bg-background">
      <Sidebar
        appVersion={appVersion}
        currentPage={currentPage}
        onNavigate={setCurrentPage}
      />

      <main className="flex-1 flex flex-col md:ml-64 w-full">
        <header className="bg-surface-container-lowest text-on-surface font-body-sm border-b border-outline-variant flex justify-between items-center h-12 px-4 w-full z-50 md:hidden">
          <div className="flex items-center space-x-1 overflow-x-auto">
            {mobilePages.map((p) => (
              <button
                key={p.id}
                onClick={() => setCurrentPage(p.id)}
                className={`px-2 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                  currentPage === p.id
                    ? "bg-primary text-on-primary"
                    : "text-on-surface-variant hover:bg-surface-container-low"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
          <div className="flex items-center space-x-2">
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value as "en" | "zh-CN")}
              className="bg-surface-container-low border border-outline-variant rounded px-1 py-0.5 text-[10px] text-on-surface focus:outline-none focus:border-primary"
            >
              <option value="en">EN</option>
              <option value="zh-CN">中</option>
            </select>
            <button
              onClick={loadAll}
              className="text-on-surface-variant hover:bg-surface-container-low transition-colors cursor-pointer active:opacity-70 p-1 rounded"
            >
              <span className="material-symbols-outlined">refresh</span>
            </button>
          </div>
        </header>

        <div className="p-container-margin md:p-8 space-y-8 flex-1">
          {!hideChromeHeader && (
            <div className="flex justify-between items-end border-b border-outline-variant pb-4">
              <div>
                <h2 className="font-headline-sm text-headline-sm text-on-surface">
                  {pageTitle}
                </h2>
                <p className="font-body-md text-body-md text-on-surface-variant mt-1">
                  {pageSubtitle}
                </p>
              </div>
              {currentPage === "dashboard" && (
                <button
                  onClick={loadAll}
                  className="bg-primary text-on-primary border border-primary px-3 py-1.5 rounded font-body-sm text-body-sm hover:opacity-90 transition-opacity flex items-center shadow-sm"
                >
                  <span
                    className="material-symbols-outlined text-[16px] mr-1"
                    style={{ fontVariationSettings: "'FILL' 1" }}
                  >
                    refresh
                  </span>
                  {t("dashboard.refreshStatus")}
                </button>
              )}
            </div>
          )}

          {currentPage === "dashboard" ? (
            <>
              <ReadinessBanner ready={ready} />
              <PipelineStatusCard />
              <StatusCards
                backendOk={backendOk}
                pythonVersion={qlibStatus?.python_version ?? ""}
                qlibInstalled={qlibStatus?.qlib_installed ?? false}
                qlibVersion={qlibStatus?.qlib_version ?? null}
                mlflowInstalled={qlibStatus?.mlflow_installed ?? false}
                mlflowVersion={qlibStatus?.mlflow_version ?? null}
              />
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-panel-gap">
                <DataPathSection
                  currentPath={dataPath}
                  pathExists={qlibStatus?.data_path_exists ?? false}
                  onSave={handleSave}
                />
                <DataHealth
                  dataPathExists={qlibStatus?.data_path_exists ?? false}
                  calendarExists={qlibStatus?.calendar_exists ?? false}
                  instrumentsExists={qlibStatus?.instruments_exists ?? false}
                  featuresExists={qlibStatus?.features_exists ?? false}
                />
              </div>
              <Warnings
                warnings={qlibStatus?.warnings ?? []}
                backendError={backendError}
              />
            </>
          ) : (
            <Suspense
              fallback={
                <div className="py-16 text-center text-on-surface-variant">
                  {t("dashboard.loadingStatus")}
                </div>
              }
            >
              {currentPage === "desk" ? (
                <DecisionDesk />
              ) : currentPage === "radar" ? (
                <RadarBoard />
              ) : currentPage === "leaders" ? (
                <LeaderBoard />
              ) : currentPage === "focus" ? (
                <WatchFocus />
              ) : currentPage === "decision" ? (
                <DecisionTerminal />
              ) : currentPage === "workflows" ? (
                <WorkflowRunner />
              ) : currentPage === "experiments" ? (
                <ExperimentCenter />
              ) : currentPage === "backtest" ? (
                <BacktestAnalyzer />
              ) : (
                <RDAgentRunner />
              )}
            </Suspense>
          )}
        </div>
      </main>
    </div>
  );
}
