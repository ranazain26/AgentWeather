import { useEffect, useMemo, useState } from "react";
import {
  Activity, AlertTriangle, ArrowDownRight, ArrowUpRight, BarChart3, Bell,
  ChevronDown, ChevronRight, Cloud, CloudDrizzle, CloudRain, Compass, Cpu,
  Database, Droplets, Gauge, Github, Layers3, LoaderCircle, Menu, Search,
  ShieldAlert, Sparkles, Sun, Thermometer, Wind, X,
} from "lucide-react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, ComposedChart,
  Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

const NAV = [
  { id: "forecast", label: "Forecast & News", icon: Cloud },
  { id: "agents", label: "Agent activity", icon: Activity },
  { id: "eda", label: "EDA & explainability", icon: BarChart3 },
  { id: "drift", label: "Drift monitoring", icon: Gauge },
  { id: "logs", label: "LLM telemetry", icon: Layers3 },
];
const METRICS = [
  { key: "aqi", label: "Air quality", unit: "AQI", icon: Activity, color: "#fb7185", decimals: 0 },
  { key: "temperature", label: "Temperature", unit: "°C", icon: Thermometer, color: "#fb923c", decimals: 1 },
  { key: "precipitation_mm", label: "Precipitation", unit: "mm", icon: CloudRain, color: "#60a5fa", decimals: 1 },
  { key: "rain_probability", label: "Rain probability", unit: "%", icon: CloudDrizzle, color: "#818cf8", decimals: 0 },
  { key: "humidity", label: "Humidity", unit: "%", icon: Droplets, color: "#22d3ee", decimals: 0 },
  { key: "uv_index", label: "UV index", unit: "UV", icon: Sun, color: "#facc15", decimals: 1 },
  { key: "wind_speed", label: "Wind speed", unit: "km/h", icon: Wind, color: "#4ade80", decimals: 1 },
];
const RAW_DATA_URL = "https://raw.githubusercontent.com/ranazain26/AgentWeather/main/data";
const LOCAL_API_HOSTS = new Set(["localhost", "127.0.0.1"]);
const fmt = (value, decimals = 0) => Number.isFinite(Number(value)) ? Number(value).toFixed(decimals) : "—";
const timeLabel = (iso) => iso ? new Date(iso).toLocaleTimeString("en-PK", { hour: "2-digit", minute: "2-digit", timeZone: "Asia/Karachi" }) : "—";
const dateLabel = (iso) => iso ? new Date(iso).toLocaleDateString("en-PK", { weekday: "short", day: "numeric", month: "short", timeZone: "Asia/Karachi" }) : "—";

async function getApi(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

async function getRawData(filename) {
  const url = `${RAW_DATA_URL}/${filename}`;
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(`${filename}: ${response.status}`);
  return response.json();
}

async function loadDashboard() {
  if (LOCAL_API_HOSTS.has(window.location.hostname)) {
    const [overview, agents, eda, drift, logs] = await Promise.all([
      getApi("/api/overview"), getApi("/api/agents"), getApi("/api/eda-shap"),
      getApi("/api/drift"), getApi("/api/logs"),
    ]);
    return { overview, agents, eda, drift, logs };
  }

  const [cache, modelMetrics, edaSummary, forecastLedger, driftLogs, llmLogs] = await Promise.all([
    getRawData("dashboard_cache.json"),
    getRawData("model_metrics.json"),
    getRawData("eda_shap_summary.json"),
    getRawData("forecast_ledger.json"),
    getRawData("drift_logs.json"),
    getRawData("llm_logs.json"),
  ]);
  return {
    overview: {
      city: "Lahore, Pakistan",
      timezone: "Asia/Karachi",
      forecasts: cache.forecasts || [],
      news_report: cache.news_report,
      updated_at: cache.updated_at,
    },
    agents: {
      alerts: cache.alerts || [],
      forecast_ledger: forecastLedger,
    },
    eda: { eda: edaSummary, model_metrics: modelMetrics },
    drift: { events: driftLogs.length ? driftLogs : (cache.drift_logs || []) },
    logs: {
      calls: llmLogs,
      failures: cache.failures || llmLogs.filter((log) => log.status === "failed"),
    },
  };
}

function App() {
  const [view, setView] = useState("forecast");
  const [mobileNav, setMobileNav] = useState(false);
  const [data, setData] = useState({ overview: {}, agents: {}, eda: {}, drift: {}, logs: {} });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    loadDashboard().then((dashboard) => {
      if (active) setData(dashboard);
    }).catch((err) => {
      if (active) setError(err.message || "Unable to load dashboard data");
    }).finally(() => active && setLoading(false));
    return () => { active = false; };
  }, []);

  const title = NAV.find((item) => item.id === view)?.label || NAV[0].label;
  return (
    <div className="app-shell">
      {mobileNav && <button className="mobile-scrim" onClick={() => setMobileNav(false)} aria-label="Close navigation" />}
      <aside className={`sidebar ${mobileNav ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Cloud size={21} strokeWidth={2.2} /></div>
          <div><strong>agent<span>weather</span></strong><small>INTELLIGENCE SYSTEM</small></div>
          <button className="icon-btn mobile-close" onClick={() => setMobileNav(false)} aria-label="Close menu"><X size={18} /></button>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <div className="city-switcher">
          <span className="city-pin"><span /></span>
          <div><b>Lahore, Pakistan</b><small>31.5204° N · 74.3587° E</small></div>
          <ChevronDown size={15} className="muted" />
        </div>
        <div className="nav-label">COMMAND CENTER</div>
        <nav className="nav-list" aria-label="Main navigation">
          {NAV.map(({ id, label, icon: Icon }) => (
            <button key={id} onClick={() => { setView(id); setMobileNav(false); }} className={`nav-item ${view === id ? "active" : ""}`}>
              <Icon size={17} /><span>{label}</span>{id === "agents" && data.agents.alerts?.length > 0 && <i className="nav-dot" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="pipeline-card">
            <div className="pipeline-head"><span className="pulse-dot" /> SYSTEM STATUS</div>
            <b>Forecast pipeline online</b>
            <div className="pipeline-meta"><span>Hourly sync</span><span>● Active</span></div>
            <div className="pipeline-progress"><span /></div>
          </div>
          <div className="sidebar-foot"><span>AGENTWEATHER v1.0</span><a href="https://github.com/" aria-label="GitHub project"><Github size={15} /></a></div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="top-left">
            <button className="icon-btn menu-btn" onClick={() => setMobileNav(true)} aria-label="Open navigation"><Menu size={19} /></button>
            <div className="breadcrumbs"><span>AgentWeather</span><ChevronRight size={14} /><b>{title}</b></div>
          </div>
          <div className="top-actions">
            <div className="live-chip"><span className="pulse-dot" /> LIVE SYSTEM</div>
            <div className="top-divider" />
            <div className="clock-chip"><span>PKT</span>{new Intl.DateTimeFormat("en-PK", { hour: "2-digit", minute: "2-digit", timeZone: "Asia/Karachi" }).format(new Date())}</div>
            <button className="notification-btn" aria-label="Notifications"><Bell size={17} /><i /></button>
            <div className="avatar">AW</div>
          </div>
        </header>
        <section className="page-wrap">
          {error && <div className="error-banner"><AlertTriangle size={17} /> API unavailable: {error}. Showing available cached data.</div>}
          {loading && <div className="loading-banner"><LoaderCircle size={16} className="spin" /> Connecting to forecast services…</div>}
          {view === "forecast" && <ForecastView data={data} />}
          {view === "agents" && <AgentsView data={data} />}
          {view === "eda" && <EdaView data={data} />}
          {view === "drift" && <DriftView data={data} />}
          {view === "logs" && <LogsView data={data} />}
        </section>
      </main>
    </div>
  );
}

function PageHeading({ eyebrow, title, description, right }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{right}</div>;
}

function ForecastView({ data }) {
  const [selected, setSelected] = useState("temperature");
  const forecasts = data.overview.forecasts || [];
  const seriesByHour = useMemo(() => {
    const grouped = new Map();
    forecasts.forEach((row) => {
      const key = row.target_time_iso || row.target_time;
      if (!grouped.has(key)) grouped.set(key, { timestamp: key, time: timeLabel(row.target_time_iso) });
      grouped.get(key)[row.metric] = Number(row.forecast_value);
    });
    return [...grouped.values()].sort((a, b) => String(a.timestamp).localeCompare(String(b.timestamp)));
  }, [forecasts]);
  const first = seriesByHour[0] || {};
  const latest = seriesByHour[seriesByHour.length - 1] || {};
  const report = data.overview.news_report || {};
  const wind = Number(first.wind_direction || 0);
  return <>
    <PageHeading eyebrow="LAHORE · WEATHER INTELLIGENCE" title="Forecast overview" description="A clear view of the next 24 hours, powered by your forecasting agents." right={<div className="updated-chip"><span className="pulse-dot" /> 24H OUTLOOK <span className="sep">/</span>{dateLabel(new Date().toISOString())}</div>} />
    <div className="metric-grid">
      {METRICS.map(({ key, label, unit, icon: Icon, color, decimals }) => {
        const value = Number(first[key]);
        const end = Number(latest[key]);
        return <button key={key} className={`metric-card ${selected === key ? "metric-selected" : ""}`} onClick={() => setSelected(key)} style={{ "--metric": color }}>
          <div className="metric-top"><span className="metric-icon"><Icon size={17} /></span><span className="metric-unit">{unit}</span><span className="metric-arrow"><ArrowUpRight size={14} /></span></div>
          <div className="metric-name">{label}</div><div className="metric-value">{fmt(value, decimals)}<small> {unit}</small></div>
          <div className="metric-foot"><span>24H high / end</span><b>{fmt(end, decimals)} {unit}</b></div>
          {key === "aqi" && <span className={`aqi-severity ${value > 150 ? "bad" : value > 100 ? "warn" : "good"}`}>{value > 150 ? "Unhealthy" : value > 100 ? "Sensitive" : "Moderate"}</span>}
        </button>;
      })}
      <div className="metric-card wind-card" style={{ "--metric": "#4ade80" }}>
        <div className="metric-top"><span className="metric-icon"><Compass size={17} /></span><span className="metric-unit">DIRECTION</span></div>
        <div className="metric-name">Wind direction</div><div className="direction-readout"><span className="compass-face"><i style={{ transform: `rotate(${wind}deg)` }}>↑</i></span><b>{fmt(wind, 0)}°</b></div>
        <div className="metric-foot"><span>Cardinal bearing</span><b>{compassPoint(wind)}</b></div>
      </div>
    </div>
    <div className="content-grid forecast-layout">
      <section className="panel chart-panel">
        <div className="panel-heading"><div><div className="section-kicker">HOURLY MODEL OUTPUT</div><h2>Next 24 hours</h2></div>
          <div className="chart-controls"><span className="chart-legend"><i style={{ background: METRICS.find((m) => m.key === selected)?.color }} /> Forecast</span><select value={selected} onChange={(e) => setSelected(e.target.value)} aria-label="Forecast metric">{METRICS.map((m) => <option value={m.key} key={m.key}>{m.label}</option>)}</select></div>
        </div>
        <div className="chart-area">
          {seriesByHour.length ? <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={seriesByHour} margin={{ top: 14, right: 12, left: -18, bottom: 0 }}>
              <defs><linearGradient id="forecastFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={METRICS.find((m) => m.key === selected)?.color} stopOpacity={0.24} /><stop offset="95%" stopColor={METRICS.find((m) => m.key === selected)?.color} stopOpacity={0} /></linearGradient></defs>
              <CartesianGrid stroke="#202a3a" vertical={false} strokeDasharray="3 5" />
              <XAxis dataKey="time" tick={{ fill: "#738097", fontSize: 10 }} axisLine={false} tickLine={false} minTickGap={25} />
              <YAxis tick={{ fill: "#738097", fontSize: 10 }} axisLine={false} tickLine={false} width={45} />
              <Tooltip contentStyle={{ background: "#111827", border: "1px solid #293447", borderRadius: 10, color: "#e7edf7" }} />
              <Area type="monotone" dataKey={selected} stroke={METRICS.find((m) => m.key === selected)?.color} strokeWidth={2.5} fill="url(#forecastFill)" activeDot={{ r: 5, strokeWidth: 0 }} />
            </AreaChart>
          </ResponsiveContainer> : <EmptyState text="Forecasts will appear after the hourly pipeline runs." />}
        </div>
        <div className="chart-footnote"><span><span className="legend-dot blue" /> Hourly forecast</span><span>Forecast ledger · Asia/Karachi</span></div>
      </section>
      <section className="panel broadcast-panel">
        <div className="broadcast-top"><div className="report-icon"><Sparkles size={18} /></div><span className="agent-label">WEATHER REPORT AGENT</span><span className="status-tag">BROADCAST</span></div>
        <div className="broadcast-headline">{report.headline || "Lahore weather briefing"}</div>
        <div className="report-date">{report.timestamp ? `${dateLabel(report.timestamp)} · ${timeLabel(report.timestamp)} PKT` : "Next 24-hour forecast"}</div>
        <div className="broadcast-rule" />
        <p className="broadcast-copy">{report.body || "Your AI weather report will appear here after the forecasting agents complete their next run."}</p>
        <div className="broadcast-source"><span className="pulse-dot" /> {report.source || "Awaiting agent run"}<span className="source-right">Lahore, PK</span></div>
        <div className="broadcast-bottom"><div className="broadcast-mini"><span>Forecast window</span><b>Next 24 hours</b></div><div className="broadcast-mini"><span>Model output</span><b>{first.model_family || forecasts[0]?.model_family || "Ensemble"}</b></div></div>
      </section>
    </div>
    <div className="bottom-strip"><div className="strip-item"><span className="strip-icon cyan"><Database size={16} /></span><div><small>FEATURE STORE</small><b>Weather features <em>● synced</em></b></div></div><div className="strip-item"><span className="strip-icon violet"><Cpu size={16} /></span><div><small>ACTIVE MODEL</small><b>{first.model_family || forecasts[0]?.model_family || "Forecast model"} <em>● serving</em></b></div></div><div className="strip-item"><span className="strip-icon amber"><ShieldAlert size={16} /></span><div><small>AGENT STATUS</small><b>Hazard monitoring <em>● active</em></b></div></div><div className="strip-right">Updated automatically every hour <ArrowUpRight size={14} /></div></div>
  </>;
}

function compassPoint(degrees) {
  return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round((degrees % 360) / 45) % 8];
}

function AgentsView({ data }) {
  const [audience, setAudience] = useState("General Public");
  const [query, setQuery] = useState("");
  const alerts = data.agents.alerts || [];
  const rows = data.agents.forecast_ledger || [];
  const filtered = rows.filter((row) => `${row.metric} ${row.model_family} ${row.target_time_iso}`.toLowerCase().includes(query.toLowerCase()));
  const alert = alerts.find((item) => item.audience === audience);
  return <>
    <PageHeading eyebrow="AUTONOMOUS WEATHER AGENTS" title="Agent activity & alerts" description="Operational status, audience-specific guidance, and the complete forecast ledger." right={<span className="live-chip"><span className="pulse-dot" /> AGENTS ACTIVE</span>} />
    <div className="content-grid agent-grid">
      <section className="panel alert-panel"><div className="panel-heading"><div><div className="section-kicker">DETERMINISTIC HAZARD RULES</div><h2>Public safety alerts</h2></div><span className={`alert-status ${alerts.length ? "alert-active" : ""}`}><i />{alerts.length ? "Active alert" : "No active alerts"}</span></div>
        <div className="tabs">{["General Public", "Sensitive Groups", "Outdoor Workers"].map((item) => <button key={item} onClick={() => setAudience(item)} className={audience === item ? "tab-active" : ""}>{item}</button>)}</div>
        {alert ? <div className="alert-message"><div className="alert-symbol"><AlertTriangle size={18} /></div><div><span className="alert-eyebrow">{audience.toUpperCase()} · {alert.severity || "ADVISORY"}</span><p>{alert.message}</p><small>Issued {dateLabel(alert.issued_at)} at {timeLabel(alert.issued_at)} PKT</small></div></div> : <EmptyState text={`No active hazard alerts for ${audience.toLowerCase()}. Threshold monitoring is running.`} />}
        {alert?.hazards?.length > 0 && <div className="hazard-chips">{alert.hazards.slice(0, 5).map((hazard, i) => <span key={i}>{hazard.metric.replaceAll("_", " ")} <b>{fmt(hazard.forecast_value, 1)}</b></span>)}</div>}
      </section>
      <section className="panel agent-status-panel"><div className="section-kicker">AGENT WORKFLOW</div><h2>Four-stage pipeline</h2><div className="agent-steps">{[
        ["01", "Forecast agent", "Forecast ledger", Cloud],
        ["02", "Alert agent", "Hazard evaluation", ShieldAlert],
        ["03", "Weather report", "Broadcast generation", Sparkles],
        ["04", "Drift agent", "Model health checks", Activity],
      ].map(([num, name, detail, Icon], i) => <div className="agent-step" key={num}><span className="step-num">{num}</span><span className="step-icon"><Icon size={16} /></span><div><b>{name}</b><small>{detail}</small></div><span className={`step-state ${i < 2 ? "complete" : ""}`}>{i < 2 ? "Ready" : "Scheduled"}</span></div>)}</div></section>
    </div>
    <section className="panel ledger-panel"><div className="panel-heading"><div><div className="section-kicker">PERSISTED PREDICTIONS</div><h2>Forecast ledger <span className="count-pill">{filtered.length}</span></h2></div><label className="search-field"><Search size={15} /><input placeholder="Search forecasts…" value={query} onChange={(e) => setQuery(e.target.value)} /></label></div>
      <div className="table-scroll"><table><thead><tr><th>TARGET TIME</th><th>METRIC</th><th>FORECAST VALUE</th><th>MODEL FAMILY</th><th>RUN ID</th></tr></thead><tbody>
        {filtered.slice(0, 100).map((row, i) => <tr key={`${row.target_time}-${row.metric}-${i}`}><td>{dateLabel(row.target_time_iso)} <span className="table-time">{timeLabel(row.target_time_iso)} PKT</span></td><td><span className="metric-cell-dot" />{row.metric?.replaceAll("_", " ")}</td><td className="value-cell">{fmt(row.forecast_value, 1)}</td><td><span className="model-pill">{row.model_family || "Baseline"}</span></td><td className="mono">AW-{String(row.timestamp || i).slice(-6)}</td></tr>)}
      </tbody></table>{!filtered.length && <EmptyState text="No forecast ledger entries available." />}</div>
    </section>
  </>;
}

function EdaView({ data }) {
  const [metric, setMetric] = useState("temperature");
  const eda = data.eda.eda || {};
  const statistics = eda.statistics || {};
  const diurnal = eda.diurnal || [];
  const correlations = eda.correlation || {};
  const shapRows = eda.shap_importance?.[metric] || [];
  const models = data.eda.model_metrics?.models || [];
  const modelRows = models.filter((row) => row.metric === metric);
  return <>
    <PageHeading eyebrow="MODEL QUALITY & EXPLAINABILITY" title="EDA & SHAP explainability" description="Understand local weather patterns, model performance, and the features behind each prediction." right={<span className="data-chip"><Database size={14} /> FEATURE STORE DATA</span>} />
    <div className="stats-grid">{Object.entries(statistics).slice(0, 4).map(([name, values]) => <div className="stat-card" key={name}><span>{name.replaceAll("_", " ")}</span><b>{fmt(values.mean, 1)} <small>avg</small></b><div>σ {fmt(values.std, 1)} <i>·</i> {values.count || 0} rows</div></div>)}</div>
    <div className="content-grid eda-grid">
      <section className="panel"><div className="panel-heading"><div><div className="section-kicker">DIURNAL WEATHER PATTERN</div><h2>Hourly profile <span className="subtle-title">· Lahore local time</span></h2></div><select className="dark-select" value={metric} onChange={(e) => setMetric(e.target.value)}>{METRICS.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}</select></div>
        <div className="chart-area compact-chart">{diurnal.length ? <ResponsiveContainer width="100%" height="100%"><LineChart data={diurnal} margin={{ left: -15, right: 10, top: 10 }}><CartesianGrid stroke="#202a3a" vertical={false} strokeDasharray="3 5" /><XAxis dataKey="hour" tickFormatter={(v) => `${String(v).padStart(2, "0")}:00`} tick={{ fill: "#738097", fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: "#738097", fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "#111827", border: "1px solid #293447", borderRadius: 10 }} /><Line type="monotone" dataKey={metric} stroke={METRICS.find((m) => m.key === metric)?.color} strokeWidth={2.5} dot={false} activeDot={{ r: 4 }} /></LineChart></ResponsiveContainer> : <EmptyState text="Run the EDA job to populate diurnal profiles." />}</div>
      </section>
      <section className="panel"><div className="panel-heading"><div><div className="section-kicker">PEARSON CORRELATION</div><h2>Metric correlation</h2></div></div>
        <div className="correlation-grid">{METRICS.map((row) => <div className="corr-row" key={row.key}><span>{row.label}</span>{METRICS.map((column) => { const val = correlations[row.key]?.[column.key]; const alpha = Math.min(0.75, Math.abs(Number(val) || 0) * 0.75); return <div key={column.key} className="corr-cell" title={`${row.key} / ${column.key}: ${fmt(val, 2)}`} style={{ background: Number(val) >= 0 ? `rgba(56,189,248,${alpha})` : `rgba(251,113,133,${alpha})` }}>{Number.isFinite(Number(val)) ? Number(val).toFixed(1) : "·"}</div>; })}</div>)}
          <div className="corr-legend"><span><i className="positive" /> positive</span><span><i className="negative" /> negative</span></div>
        </div>
      </section>
    </div>
    <div className="content-grid explain-grid">
      <section className="panel model-panel"><div className="panel-heading"><div><div className="section-kicker">CHRONOLOGICAL VALIDATION · 80/20</div><h2>Model comparison</h2></div><span className="data-chip"><Activity size={14} /> RMSE · MAE · R²</span></div>
        <div className="table-scroll"><table><thead><tr><th>MODEL FAMILY</th><th>RMSE</th><th>MAE</th><th>R²</th><th>HOLDOUT</th></tr></thead><tbody>{modelRows.map((row, i) => <tr key={i}><td><span className={`model-dot ${row.model_family === "Random Forest" ? "dot-blue" : row.model_family === "LSTM" ? "dot-violet" : ""}`} />{row.model_family}</td><td className="value-cell">{fmt(row.rmse, 2)}</td><td>{fmt(row.mae, 2)}</td><td>{fmt(row.r2, 3)}</td><td>{row.validation_rows || "—"} hrs</td></tr>)}</tbody></table>{!modelRows.length && <EmptyState text="No benchmark table found. Run the training workflow to compare models." />}</div>
      </section>
      <section className="panel shap-panel"><div className="panel-heading"><div><div className="section-kicker">LOCAL MODEL EXPLANATIONS</div><h2>SHAP feature impact</h2></div><select className="dark-select" value={metric} onChange={(e) => setMetric(e.target.value)}>{METRICS.map((m) => <option key={m.key} value={m.key}>{m.label}</option>)}</select></div>
        {shapRows.length ? <div className="shap-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={shapRows.slice(0, 9)} layout="vertical" margin={{ left: 15, right: 15, top: 5, bottom: 5 }}><CartesianGrid stroke="#202a3a" horizontal={false} /><XAxis type="number" hide /><YAxis dataKey="feature" type="category" width={130} tick={{ fill: "#9aa7ba", fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "#111827", border: "1px solid #293447", borderRadius: 10 }} /><Bar dataKey="importance" radius={[0, 4, 4, 0]}>{shapRows.slice(0, 9).map((_, i) => <Cell key={i} fill={i === 0 ? "#38bdf8" : "#334b69"} />)}</Bar></BarChart></ResponsiveContainer></div> : <EmptyState text="SHAP importance appears after the daily EDA job." />}
      </section>
    </div>
  </>;
}

function DriftView({ data }) {
  const events = data.drift.events || [];
  const latestByMetric = new Map();
  events.forEach((event) => latestByMetric.set(`${event.metric}:${event.drift_type}`, event));
  const latest = [...latestByMetric.values()].slice(-12);
  const dataDrift = latest.filter((event) => ["KS", "PSI"].includes(event.drift_type));
  const modelDrift = latest.filter((event) => event.drift_type === "model_rmse");
  const driftChart = [...events].slice(-30).map((row, i) => ({ index: i + 1, score: Number(row.score), threshold: Number(row.threshold), metric: row.metric }));
  return <>
    <PageHeading eyebrow="CONTINUOUS MODEL HEALTH" title="Drift monitoring" description="Track feature distribution shifts and forecast error against validation baselines." right={<span className="data-chip"><Activity size={14} /> {events.length} CHECKS LOGGED</span>} />
    <div className="drift-summary">
      <DriftGauge title="DATA DRIFT" subtitle="KS / PSI · latest checks" rows={dataDrift} />
      <DriftGauge title="MODEL DRIFT" subtitle="24h rolling RMSE / validation" rows={modelDrift} />
      <div className="panel drift-health"><div className="section-kicker">AUTOMATED RESPONSE</div><div className="health-icon"><Activity size={19} /></div><h2>{events.some((e) => e.action_taken === "retraining_triggered") ? "Retraining recommended" : "Monitoring normally"}</h2><p>Checks run on the latest 24 hourly observations. Significant shifts dispatch the daily training workflow.</p><div className="health-foot"><span className="pulse-dot" /> GitHub Actions integration <b>{events.some((e) => e.action_taken === "retraining_triggered") ? "TRIGGERED" : "READY"}</b></div></div>
    </div>
    <div className="content-grid drift-grid">
      <section className="panel"><div className="panel-heading"><div><div className="section-kicker">RECENT MODEL ERROR</div><h2>Drift score history</h2></div><span className="chart-legend"><i className="legend-dashed" /> Threshold</span></div>
        <div className="chart-area compact-chart">{driftChart.length ? <ResponsiveContainer width="100%" height="100%"><ComposedChart data={driftChart} margin={{ left: -15, right: 10, top: 12 }}><CartesianGrid stroke="#202a3a" vertical={false} strokeDasharray="3 5" /><XAxis dataKey="index" tick={{ fill: "#738097", fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis tick={{ fill: "#738097", fontSize: 10 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "#111827", border: "1px solid #293447", borderRadius: 10 }} /><Line type="monotone" dataKey="score" stroke="#38bdf8" strokeWidth={2} dot={false} /><Line type="monotone" dataKey="threshold" stroke="#fb7185" strokeDasharray="5 5" dot={false} /></ComposedChart></ResponsiveContainer> : <EmptyState text="Drift history will populate after the agent graph runs." />}</div>
      </section>
      <section className="panel drift-table-panel"><div className="panel-heading"><div><div className="section-kicker">AUDIT TRAIL</div><h2>Recent drift events</h2></div></div>
        <div className="table-scroll"><table><thead><tr><th>FEATURE / METRIC</th><th>TYPE</th><th>SCORE</th><th>THRESHOLD</th><th>ACTION</th></tr></thead><tbody>{events.slice(-25).reverse().map((row, i) => <tr key={i}><td>{row.metric}</td><td><span className="model-pill">{row.drift_type}</span></td><td className="value-cell">{fmt(row.score, 3)}</td><td>{fmt(row.threshold, 3)}</td><td><span className={`action-state ${row.action_taken === "monitor" ? "action-ok" : "action-warn"}`}>{row.action_taken?.replaceAll("_", " ")}</span></td></tr>)}</tbody></table>{!events.length && <EmptyState text="No drift checks recorded yet." />}</div>
      </section>
    </div>
  </>;
}

function DriftGauge({ title, subtitle, rows }) {
  const breaches = rows.filter((row) => Number(row.score) > Number(row.threshold)).length;
  const ratio = rows.length ? Math.round((breaches / rows.length) * 100) : 0;
  return <div className="panel gauge-panel"><div className="section-kicker">{title}</div><p>{subtitle}</p><div className="gauge-wrap"><div className="gauge-ring" style={{ "--gauge": `${ratio * 3.6}deg`, "--gauge-color": ratio ? "#fb7185" : "#34d399" }}><div><b>{ratio}%</b><small>BREACH</small></div></div></div><div className="gauge-foot"><span>{rows.length} metrics checked</span><b className={ratio ? "text-warn" : "text-good"}>{ratio ? `${breaches} above threshold` : "Within threshold"}</b></div></div>;
}

function LogsView({ data }) {
  const [expanded, setExpanded] = useState(-1);
  const [filter, setFilter] = useState("all");
  const calls = data.logs.calls || [];
  const filtered = calls.filter((row) => filter === "all" || row.status === filter);
  const successes = calls.filter((row) => row.status === "success").length;
  const failures = calls.filter((row) => row.status === "failed").length;
  const latency = calls.filter((row) => Number.isFinite(Number(row.latency_ms))).map((row) => Number(row.latency_ms));
  const average = latency.length ? latency.reduce((a, b) => a + b, 0) / latency.length : 0;
  return <>
    <PageHeading eyebrow="LLM OBSERVABILITY" title="LLM telemetry & logs" description="Inspect agent prompts, generated responses, model latency, and fallback failures." right={<span className="data-chip"><Layers3 size={14} /> {calls.length} TRACE EVENTS</span>} />
    <div className="telemetry-stats"><div className="telemetry-card"><span className="telemetry-icon violet"><Layers3 size={17} /></span><div><small>TOTAL LLM CALLS</small><b>{calls.length}</b><em>Across all agents</em></div></div><div className="telemetry-card"><span className="telemetry-icon green"><Activity size={17} /></span><div><small>SUCCESSFUL</small><b>{successes}</b><em>{calls.length ? `${Math.round(successes / calls.length * 100)}% success rate` : "No call data yet"}</em></div></div><div className="telemetry-card"><span className="telemetry-icon red"><AlertTriangle size={17} /></span><div><small>FAILED / FALLBACK</small><b>{failures}</b><em>Failure records retained</em></div></div><div className="telemetry-card"><span className="telemetry-icon blue"><Gauge size={17} /></span><div><small>AVG LATENCY</small><b>{fmt(average, 0)}<small> ms</small></b><em>Successful and failed calls</em></div></div></div>
    <section className="panel logs-panel"><div className="panel-heading"><div><div className="section-kicker">PROMPT & RESPONSE INSPECTOR</div><h2>Agent call logs</h2></div><div className="logs-filter"><button className={filter === "all" ? "selected" : ""} onClick={() => setFilter("all")}>All <span>{calls.length}</span></button><button className={filter === "success" ? "selected" : ""} onClick={() => setFilter("success")}>Success</button><button className={filter === "failed" ? "selected" : ""} onClick={() => setFilter("failed")}>Failed <span>{failures}</span></button></div></div>
      <div className="log-list">{filtered.slice().reverse().map((row, i) => <div className={`log-entry ${expanded === i ? "log-expanded" : ""}`} key={`${row.timestamp}-${i}`}>
        <button className="log-summary" onClick={() => setExpanded(expanded === i ? -1 : i)}><span className={`log-status ${row.status === "success" ? "success" : "failed"}`}><i />{row.status}</span><b>{row.agent_name || "weather_agent"}</b><span className="log-model">{row.model || "Groq"}</span><span className="log-latency">{fmt(row.latency_ms, 0)} ms</span><span className="log-time">{dateLabel(row.timestamp)} · {timeLabel(row.timestamp)}</span><ChevronDown size={15} className="log-chevron" /></button>
        {expanded === i && <div className="log-details"><div><span>PROMPT</span><pre>{row.prompt || "No prompt recorded."}</pre></div><div><span>{row.status === "failed" ? "ERROR / FAILURE DETAIL" : "RESPONSE"}</span><pre>{row.response || "No response recorded."}</pre></div></div>}
      </div>)}
      {!filtered.length && <EmptyState text="No LLM calls recorded. Calls and fallback failures will appear after the graph runs." />}</div>
    </section>
    <div className="logs-note"><ShieldAlert size={15} /><span>Call telemetry is persisted for operational audit. API credentials and secrets are never included in this view.</span></div>
  </>;
}

function EmptyState({ text }) {
  return <div className="empty-state"><div><Cloud size={18} /></div><span>{text}</span></div>;
}

export default App;
