import { useTranslation } from "../i18n";
import type { TranslationKey } from "../i18n/translations";

interface Props {
  appVersion: string;
  currentPage: string;
  onNavigate: (page: string) => void;
}

const items: { id: string; icon: string; labelKey: TranslationKey }[] = [
  { id: "leaders", icon: "local_fire_department", labelKey: "nav.leaders" },
  { id: "focus", icon: "star", labelKey: "nav.focus" },
  { id: "decision", icon: "candlestick_chart", labelKey: "nav.decision" },
  { id: "dashboard", icon: "terminal", labelKey: "nav.workbench" },
  { id: "workflows", icon: "play_circle", labelKey: "nav.workflows" },
  { id: "experiments", icon: "science", labelKey: "nav.experiments" },
  { id: "backtest", icon: "assessment", labelKey: "nav.backtestAnalyzer" },
  { id: "rdagent", icon: "memory", labelKey: "nav.rdAgentCenter" },
];

export default function Sidebar({ appVersion, currentPage, onNavigate }: Props) {
  const { t, language, setLanguage } = useTranslation();

  return (
    <nav className="bg-surface-container-lowest text-on-surface font-body-sm fixed left-0 top-0 h-screen w-64 border-r border-outline-variant pt-10 z-40 hidden md:flex flex-col">
      <div className="px-5 mb-8">
        <div className="font-label-mono text-[10px] tracking-[0.2em] text-primary mb-1">
          QLIB · LEADERS
        </div>
        <h1 className="text-base font-semibold tracking-tight text-on-surface">
          热点龙头终端
        </h1>
        <span className="text-on-surface-variant font-label-mono text-label-mono mt-1 block">
          {appVersion ? `v${appVersion}` : "dev"}
        </span>
      </div>
      <div className="flex-1 px-2 space-y-0.5">
        {items.map((item) => (
          <button
            key={item.id}
            onClick={() => onNavigate(item.id)}
            className={`w-full text-left flex items-center px-3 py-2.5 transition-colors border-l-2 ${
              currentPage === item.id
                ? "nav-active"
                : "text-on-surface-variant hover:bg-surface-container-low hover:text-on-surface border-transparent"
            }`}
          >
            <span className="material-symbols-outlined mr-3 text-[18px]">
              {item.icon}
            </span>
            {t(item.labelKey)}
          </button>
        ))}
      </div>
      <div className="px-4 py-3 border-t border-outline-variant">
        <select
          value={language}
          onChange={(e) => setLanguage(e.target.value as "en" | "zh-CN")}
          className="w-full bg-surface-container-low border border-outline-variant rounded px-2 py-1.5 font-body-sm text-on-surface focus:outline-none focus:border-primary"
        >
          <option value="en">{t("lang.en")}</option>
          <option value="zh-CN">{t("lang.zhCN")}</option>
        </select>
      </div>
    </nav>
  );
}
