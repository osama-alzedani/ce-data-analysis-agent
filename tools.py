"""Tools that the AI agent can call.

Each tool takes simple JSON arguments (so a language model can call it),
works on pandas DataFrames, and returns a ToolResult with:
  * summary - short text with the key numbers and a recommendation
  * tables  - pandas tables shown in the web page
  * charts  - PNG charts (base64) shown in the web page
"""
from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import pandas as pd  # noqa: E402

DATA_DIR = Path(__file__).parent / "data"

DESCRIPTIONS = {
    "microcontrollers": "Lab benchmark of 11 microcontrollers: clock, memory, benchmark score, current.",
    "iot_devices": "Power profile of 10 IoT devices: protocol, currents, duty cycle, battery.",
    "sensors": "Operating hours and failure counts of 16 lab sensors.",
    "temperature_log": "Hourly temperature readings (7 days) for Lab A, Lab B and the Server Room.",
    "lab_equipment": "Maintenance records of 12 pieces of laboratory equipment.",
    "embedded_tests": "Measured response times (ms) of 5 embedded systems, 30 tests each.",
}

COLORS = ["#2f6db5", "#e07b39", "#2e8b57", "#8e5bb5", "#c0392b", "#7f8c8d", "#d4a017"]


# --------------------------------------------------------------------------- data
class DataRegistry:
    """Loads every CSV file in data/ (and data/uploads/) as a named dataset."""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.frames: dict[str, pd.DataFrame] = {}

    def load(self) -> "DataRegistry":
        for path in sorted(self.data_dir.glob("*.csv")) + sorted(self.data_dir.glob("uploads/*.csv")):
            self.frames[path.stem] = pd.read_csv(path)
        return self

    def names(self) -> list[str]:
        return list(self.frames)

    def get(self, name: str) -> pd.DataFrame:
        if name not in self.frames:
            raise ValueError(f"Unknown dataset '{name}'. Available: {', '.join(self.names())}")
        return self.frames[name].copy()

    def add_csv(self, filename: str, file_obj) -> str:
        name = re.sub(r"[^a-z0-9_]+", "_", Path(filename).stem.lower()).strip("_") or "uploaded"
        df = pd.read_csv(file_obj)
        uploads = self.data_dir / "uploads"
        uploads.mkdir(exist_ok=True)
        df.to_csv(uploads / f"{name}.csv", index=False)
        self.frames[name] = df
        return name

    def info(self) -> list[dict]:
        return [{"name": n, "rows": len(df), "columns": list(df.columns),
                 "description": DESCRIPTIONS.get(n, "Uploaded dataset")} for n, df in self.frames.items()]


@dataclass
class ToolResult:
    summary: str
    tables: list = field(default_factory=list)   # [{"title": str, "df": DataFrame}]
    charts: list = field(default_factory=list)   # [{"title": str, "png": base64 str}]

    def for_llm(self, max_rows: int = 20) -> dict:
        """Compact version of the result that is sent back to the language model."""
        out: dict = {"summary": self.summary}
        if self.tables:
            out["tables"] = [{"title": t["title"],
                              "rows": t["df"].head(max_rows).to_dict(orient="records")} for t in self.tables]
        if self.charts:
            out["charts_shown_to_user"] = [c["title"] for c in self.charts]
        return out


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x" if ax.get_xlabel() and not ylabel else "y", alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# --------------------------------------------------------------------------- tools
def list_datasets(reg: DataRegistry) -> ToolResult:
    df = pd.DataFrame([{"dataset": d["name"], "rows": d["rows"], "description": d["description"]}
                       for d in reg.info()])
    return ToolResult(f"{len(df)} datasets are available: {', '.join(df.dataset)}.",
                      tables=[{"title": "Available datasets", "df": df}])


def describe_dataset(reg: DataRegistry, dataset: str) -> ToolResult:
    df = reg.get(dataset)
    cols = pd.DataFrame({"column": df.columns, "type": [str(t) for t in df.dtypes],
                         "example": [df[c].iloc[0] for c in df.columns]})
    summary = f"Dataset '{dataset}' has {len(df)} rows and {len(df.columns)} columns: {', '.join(df.columns)}."
    return ToolResult(summary, tables=[{"title": f"Columns of {dataset}", "df": cols},
                                       {"title": "First rows", "df": df.head(5)}])


def compare_microcontrollers(reg: DataRegistry, sort_by: str = "benchmark_score") -> ToolResult:
    df = reg.get("microcontrollers")
    df["score_per_ma"] = (df["benchmark_score"] / df["avg_current_ma"]).round(1)
    key = {"efficiency": "score_per_ma", "clock": "clock_mhz", "current": "avg_current_ma"}.get(sort_by, sort_by)
    if key not in df.columns:
        key = "benchmark_score"
    df = df.sort_values(key, ascending=(key == "avg_current_ma")).reset_index(drop=True)

    fast = df.loc[df.benchmark_score.idxmax()]
    eff = df.loc[df.score_per_ma.idxmax()]
    slow = df.loc[df.benchmark_score.idxmin()]
    wifi = df[df.wifi == "Yes"].sort_values("benchmark_score", ascending=False).iloc[0]
    summary = (f"Fastest: {fast.mcu} (score {fast.benchmark_score:g} at {fast.clock_mhz:g} MHz). "
               f"Most energy-efficient: {eff.mcu} ({eff.score_per_ma:g} points per mA). "
               f"Slowest: {slow.mcu} (score {slow.benchmark_score:g}). "
               f"Recommendation: choose {eff.mcu} for battery-powered nodes, {fast.mcu} for heavy "
               f"processing (DSP, control), and {wifi.mcu} when Wi-Fi is required.")

    p = df.sort_values("benchmark_score")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    a1.barh(p.mcu, p.benchmark_score, color=COLORS[0])
    a1.set_xscale("log")
    _style(a1, "Benchmark score (log scale, higher = faster)")
    q = df.sort_values("score_per_ma")
    a2.barh(q.mcu, q.score_per_ma, color=COLORS[2])
    _style(a2, "Efficiency: score per mA")
    table = df[["mcu", "architecture", "clock_mhz", "ram_kb", "benchmark_score", "avg_current_ma", "score_per_ma", "wifi"]]
    return ToolResult(summary, tables=[{"title": "Microcontroller comparison", "df": table}],
                      charts=[{"title": "Microcontroller performance and efficiency", "png": _png(fig)}])


def compare_power_consumption(reg: DataRegistry, group_by: str = "device") -> ToolResult:
    df = reg.get("iot_devices")
    duty = df.duty_cycle_pct / 100
    df["avg_current_ma"] = (df.active_current_ma * duty + df.sleep_current_ua / 1000 * (1 - duty)).round(3)
    df["avg_power_mw"] = (df.voltage_v * df.avg_current_ma).round(2)
    df["battery_life_days"] = (df.battery_mah / df.avg_current_ma / 24).where(df.power_source == "Battery").round(0)
    df = df.sort_values("avg_power_mw", ascending=False).reset_index(drop=True)

    by_proto = (df.groupby("protocol").agg(devices=("device", "count"), avg_power_mw=("avg_power_mw", "mean"))
                .round(2).sort_values("avg_power_mw", ascending=False).reset_index())
    hi, lo = df.iloc[0], df.iloc[-1]
    batt = df.dropna(subset=["battery_life_days"]).sort_values("battery_life_days")
    short, long_ = batt.iloc[0], batt.iloc[-1]
    summary = (f"Highest consumption: {hi.device} ({hi.avg_power_mw:g} mW). "
               f"Lowest: {lo.device} ({lo.avg_power_mw:g} mW). "
               f"Shortest battery life: {short.device} (about {short.battery_life_days:.0f} days); "
               f"longest: {long_.device} (about {long_.battery_life_days / 365:.1f} years). "
               f"By protocol, {by_proto.protocol.iloc[0]} devices use the most power on average and "
               f"{by_proto.protocol.iloc[-1]} the least. Recommendation: use low-duty-cycle BLE, Zigbee or "
               f"LoRaWAN for battery sensors and keep Wi-Fi for mains-powered devices.")

    fig, ax = plt.subplots(figsize=(9, 4))
    p = df.sort_values("avg_power_mw")
    protos = list(dict.fromkeys(df.protocol))
    ax.barh(p.device, p.avg_power_mw, color=[COLORS[protos.index(x) % len(COLORS)] for x in p.protocol])
    ax.set_xscale("log")
    ax.legend(handles=[Patch(color=COLORS[i % len(COLORS)], label=p) for i, p in enumerate(protos)],
              frameon=False, fontsize=8, loc="lower right")
    _style(ax, "Average power per device (mW, log scale)")
    tables = [{"title": "Power consumption by device",
               "df": df[["device", "protocol", "power_source", "avg_current_ma", "avg_power_mw", "battery_life_days"]]},
              {"title": "Average power by protocol", "df": by_proto}]
    if group_by == "protocol":
        tables.reverse()
    return ToolResult(summary, tables=tables, charts=[{"title": "IoT power consumption", "png": _png(fig)}])


def rank_sensor_failures(reg: DataRegistry, top_n: int = 5, location: str | None = None) -> ToolResult:
    df = reg.get("sensors")
    if location:
        df = df[df.location.str.contains(location, case=False)]
        if df.empty:
            return ToolResult(f"No sensors found in location '{location}'.")
    df["failures_per_1000h"] = (df.failures / df.operating_hours * 1000).round(2)
    by_type = (df.groupby("sensor_type").agg(units=("sensor_id", "count"), hours=("operating_hours", "sum"),
                                             failures=("failures", "sum")).reset_index())
    by_type["failures_per_1000h"] = (by_type.failures / by_type.hours * 1000).round(2)
    by_type["mtbf_hours"] = (by_type.hours / by_type.failures.where(by_type.failures > 0)).round(0)
    by_type = by_type.sort_values("failures_per_1000h", ascending=False).reset_index(drop=True)
    worst_units = df.sort_values("failures_per_1000h", ascending=False).head(int(top_n)).reset_index(drop=True)

    w = by_type.iloc[0]
    second = by_type.iloc[1]
    summary = (f"Highest failure rate: {w.sensor_type} sensors ({w.failures_per_1000h:g} failures per 1000 h, "
               f"MTBF about {w.mtbf_hours:.0f} h), followed by {second.sensor_type} ({second.failures_per_1000h:g}). "
               f"Worst single units: {', '.join(worst_units.sensor_id + ' (' + worst_units.sensor_type + ')')}. "
               f"Recommendation: inspect or replace the {w.sensor_type} units first, keep spare parts "
               f"and add them to a calibration schedule.")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    p = by_type.sort_values("failures_per_1000h")
    ax.barh(p.sensor_type, p.failures_per_1000h, color=[COLORS[4] if t == w.sensor_type else COLORS[0] for t in p.sensor_type])
    _style(ax, "Failure rate by sensor type (failures per 1000 h)")
    return ToolResult(summary, tables=[{"title": "Failure rate by sensor type", "df": by_type},
                                       {"title": f"Top {len(worst_units)} sensors with the highest failure rate",
                                        "df": worst_units}],
                      charts=[{"title": "Sensor failure rates", "png": _png(fig)}])


def plot_temperature(reg: DataRegistry, location: str | None = None, start_date: str | None = None,
                     end_date: str | None = None) -> ToolResult:
    df = reg.get("temperature_log")
    df["timestamp"] = pd.to_datetime(df.timestamp)
    if location:
        df = df[df.location.str.contains(location, case=False)]
    if start_date:
        df = df[df.timestamp >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df.timestamp < pd.Timestamp(end_date) + pd.Timedelta(days=1)]
    if df.empty:
        return ToolResult("No temperature readings match this request.")

    stats = df.groupby("location").temperature_c.agg(["mean", "min", "max", "std"]).round(1).reset_index()
    # anomaly = reading more than 3 standard deviations above its location's mean
    z = df.groupby("location").temperature_c.transform(lambda s: (s - s.mean()) / s.std())
    anomalies = df[z > 3]

    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (loc, g) in enumerate(df.groupby("location")):
        ax.plot(g.timestamp, g.temperature_c, label=loc, color=COLORS[i % len(COLORS)], linewidth=1.3)
    if not anomalies.empty:
        ax.scatter(anomalies.timestamp, anomalies.temperature_c, color=COLORS[4], zorder=3, s=18, label="Anomaly")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    _style(ax, "Temperature variations (°C)", ylabel="°C")
    fig.autofmt_xdate()

    parts = [f"{r.location}: average {r['mean']} °C (min {r['min']}, max {r['max']})" for _, r in stats.iterrows()]
    summary = "Temperature summary - " + "; ".join(parts) + ". "
    if anomalies.empty:
        summary += "No abnormal readings were detected."
    else:
        a = anomalies.sort_values("timestamp")
        loc = a.location.iloc[0]
        peak = a.loc[a.temperature_c.idxmax()]
        summary += (f"Anomaly detected in {loc}: {len(a)} readings far above normal between "
                    f"{a.timestamp.min():%d %b %H:%M} and {a.timestamp.max():%d %b %H:%M}, peaking at "
                    f"{peak.temperature_c} °C. Recommendation: check the cooling system in {loc} for that period.")
    tables = [{"title": "Temperature statistics by location", "df": stats}]
    if not anomalies.empty:
        tables.append({"title": "Abnormal readings", "df": anomalies.assign(
            timestamp=anomalies.timestamp.dt.strftime("%Y-%m-%d %H:%M"))})
    return ToolResult(summary, tables=tables, charts=[{"title": "Temperature variations", "png": _png(fig)}])


def check_equipment_maintenance(reg: DataRegistry, as_of: str | None = None, soon_days: int = 30) -> ToolResult:
    df = reg.get("lab_equipment")
    today = pd.Timestamp(as_of) if as_of else pd.Timestamp(date.today())
    df["next_due"] = pd.to_datetime(df.last_maintenance) + pd.to_timedelta(df.interval_days, unit="D")
    df["days_left"] = (df.next_due - today).dt.days

    statuses, reasons, priorities = [], [], []
    for _, r in df.iterrows():
        why, status = [], "OK"
        if r.days_left < 0:
            why.append(f"overdue by {-r.days_left} days")
        if r.usage_hours_since >= r.max_usage_hours:
            why.append(f"usage {r.usage_hours_since} h ≥ limit {r.max_usage_hours} h")
        if r.error_reports >= 3:
            why.append(f"{r.error_reports} error reports")
        if why:
            status = "Maintenance required"
            high = len(why) > 1 or r.error_reports >= 3 or r.days_left < -60
            priorities.append("High" if high else "Medium")
        else:
            if 0 <= r.days_left <= soon_days:
                why.append(f"due in {r.days_left} days")
            if r.usage_hours_since >= 0.9 * r.max_usage_hours:
                why.append(f"usage at {r.usage_hours_since / r.max_usage_hours:.0%} of limit")
            status = "Due soon" if why else "OK"
            priorities.append("Low" if why else "")
        statuses.append(status)
        reasons.append("; ".join(why))
    df["status"], df["reason"], df["priority"] = statuses, reasons, priorities
    df["next_due"] = df.next_due.dt.strftime("%Y-%m-%d")

    order = {"High": 0, "Medium": 1, "Low": 2, "": 3}
    df = df.sort_values(by=["priority", "days_left"], key=lambda s: s.map(order) if s.name == "priority" else s)
    need = df[df.status == "Maintenance required"]
    soon = df[df.status == "Due soon"]
    summary = (f"As of {today:%Y-%m-%d}, {len(need)} of {len(df)} items require maintenance: "
               + ", ".join(f"{r.equipment} ({r.lab}, {r.priority} priority)" for _, r in need.iterrows())
               + (f". {len(soon)} more are due soon: " + ", ".join(soon.equipment) if len(soon) else "")
               + ". Recommendation: service the High-priority items this week and book the rest "
                 "before their due dates.")

    fig, ax = plt.subplots(figsize=(9, 4))
    p = df.sort_values("days_left")
    color = {"Maintenance required": COLORS[4], "Due soon": COLORS[6], "OK": COLORS[2]}
    ax.barh(p.equipment, p.days_left, color=[color[s] for s in p.status])
    ax.axvline(0, color="#333", linewidth=1)
    ax.legend(handles=[Patch(color=c, label=s) for s, c in color.items()],
              frameon=False, fontsize=8, loc="lower right")
    _style(ax, "Days until next scheduled maintenance (negative = overdue)")
    cols = ["equipment", "lab", "next_due", "days_left", "status", "priority", "reason"]
    return ToolResult(summary, tables=[{"title": "Equipment that needs attention",
                                        "df": df[df.status != "OK"][cols]}],
                      charts=[{"title": "Maintenance status", "png": _png(fig)}])


def embedded_response_times(reg: DataRegistry, system: str | None = None) -> ToolResult:
    df = reg.get("embedded_tests")
    if system:
        df = df[df.system.str.contains(system, case=False)]
        if df.empty:
            return ToolResult(f"No embedded system matches '{system}'.")
    df["miss"] = df.response_time_ms > df.deadline_ms
    g = (df.groupby("system").agg(tests=("test_id", "count"), avg_ms=("response_time_ms", "mean"),
                                  min_ms=("response_time_ms", "min"), max_ms=("response_time_ms", "max"),
                                  p95_ms=("response_time_ms", lambda s: s.quantile(0.95)),
                                  deadline_ms=("deadline_ms", "first"), deadline_misses=("miss", "sum"))
         .round(2).reset_index())
    g["load_pct_of_deadline"] = (g.avg_ms / g.deadline_ms * 100).round(1)
    g = g.sort_values("avg_ms").reset_index(drop=True)

    parts = [f"{r.system}: {r.avg_ms:g} ms" for _, r in g.iterrows()]
    misses = g[g.deadline_misses > 0]
    tight = g.loc[g.load_pct_of_deadline.idxmax()]
    summary = "Average response time - " + "; ".join(parts) + ". "
    if misses.empty:
        summary += "All tests met their deadlines. "
    else:
        summary += ("Deadline misses: " + ", ".join(f"{r.system} ({r.deadline_misses} of {r.tests} tests)"
                                                    for _, r in misses.iterrows()) + ". ")
    summary += (f"{tight.system} works closest to its deadline ({tight.load_pct_of_deadline:g}% of "
                f"{tight.deadline_ms:g} ms). Recommendation: optimise its control loop (interrupts, "
                f"faster MCU or lighter code) before deployment.")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    p = g.sort_values("load_pct_of_deadline")
    bars = ax.barh(p.system, p.load_pct_of_deadline,
                   color=[COLORS[4] if m else COLORS[0] for m in p.deadline_misses > 0])
    for b, (_, r) in zip(bars, p.iterrows()):
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{r.avg_ms:g} ms", va="center", fontsize=8)
    ax.axvline(100, color="#333", linestyle="--", linewidth=1)
    _style(ax, "Average response time as % of the deadline (red = has deadline misses)")
    return ToolResult(summary, tables=[{"title": "Response time per embedded system", "df": g}],
                      charts=[{"title": "Embedded response times", "png": _png(fig)}])


AGGS = {"mean", "sum", "min", "max", "count", "median"}


def group_aggregate(reg: DataRegistry, dataset: str, group_by: str, column: str, agg: str = "mean") -> ToolResult:
    df = reg.get(dataset)
    for c in (group_by, column):
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not in {dataset}. Columns: {', '.join(df.columns)}")
    agg = agg if agg in AGGS else "mean"
    out = df.groupby(group_by)[column].agg(agg).round(3).sort_values(ascending=False).reset_index()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    p = out.head(15).iloc[::-1]
    ax.barh(p[group_by].astype(str), p[column], color=COLORS[0])
    _style(ax, f"{agg} of {column} by {group_by}")
    top = out.iloc[0]
    return ToolResult(f"{agg} of {column} by {group_by} in {dataset}: highest is {top[group_by]} ({top[column]:g}); "
                      f"lowest is {out.iloc[-1][group_by]} ({out.iloc[-1][column]:g}).",
                      tables=[{"title": f"{agg} of {column} by {group_by}", "df": out}],
                      charts=[{"title": f"{agg} of {column} by {group_by}", "png": _png(fig)}])


def make_chart(reg: DataRegistry, dataset: str, x: str, y: str, kind: str = "bar",
               group_by: str | None = None, title: str | None = None) -> ToolResult:
    df = reg.get(dataset)
    for c in [x, y] + ([group_by] if group_by else []):
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not in {dataset}. Columns: {', '.join(df.columns)}")
    if "time" in x or "date" in x:
        try:
            df[x] = pd.to_datetime(df[x])
        except (ValueError, TypeError):
            pass
    fig, ax = plt.subplots(figsize=(9, 3.8))
    groups = df.groupby(group_by) if group_by else [(y, df)]
    for i, (name, g) in enumerate(groups):
        c = COLORS[i % len(COLORS)]
        if kind == "line":
            ax.plot(g[x], g[y], label=str(name), color=c)
        elif kind == "scatter":
            ax.scatter(g[x], g[y], label=str(name), color=c, s=18)
        else:
            ax.bar(g[x].astype(str), g[y], label=str(name), color=c)
    if group_by:
        ax.legend(frameon=False, fontsize=8)
    if kind == "bar":
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _style(ax, title or f"{y} vs {x}", xlabel=x, ylabel=y)
    return ToolResult(f"Created a {kind} chart of {y} against {x} from {dataset}.",
                      charts=[{"title": title or f"{y} vs {x}", "png": _png(fig)}])


# --------------------------------------------------------------------------- registry of tools
def tool_schemas(reg: DataRegistry) -> list[dict]:
    """JSON schemas that tell the language model which tools exist and how to call them."""
    ds = {"type": "string", "enum": reg.names(), "description": "Dataset name"}

    def fn(name, description, props=None, required=None):
        return {"type": "function", "function": {"name": name, "description": description, "parameters": {
            "type": "object", "properties": props or {}, "required": required or []}}}

    return [
        fn("list_datasets", "List the available engineering datasets."),
        fn("describe_dataset", "Show the columns and first rows of a dataset.", {"dataset": ds}, ["dataset"]),
        fn("compare_microcontrollers", "Analyze and compare microcontroller performance and energy efficiency.",
           {"sort_by": {"type": "string", "enum": ["benchmark_score", "efficiency", "clock", "current"]}}),
        fn("compare_power_consumption", "Compare the power consumption and battery life of IoT devices.",
           {"group_by": {"type": "string", "enum": ["device", "protocol"]}}),
        fn("rank_sensor_failures", "Identify the sensors and sensor types with the highest failure rates.",
           {"top_n": {"type": "integer", "minimum": 1, "maximum": 16},
            "location": {"type": "string", "description": "Optional lab, e.g. 'Lab A'"}}),
        fn("plot_temperature", "Plot temperature variations over time, give statistics and detect anomalies.",
           {"location": {"type": "string", "description": "Optional: 'Lab A', 'Lab B' or 'Server Room'"},
            "start_date": {"type": "string", "description": "Optional YYYY-MM-DD"},
            "end_date": {"type": "string", "description": "Optional YYYY-MM-DD"}}),
        fn("check_equipment_maintenance", "Find laboratory equipment that requires maintenance, with reasons and priority.",
           {"as_of": {"type": "string", "description": "Optional date YYYY-MM-DD (default: today)"}}),
        fn("embedded_response_times", "Calculate average, max and 95th-percentile response time of each embedded "
                                      "system and check deadline misses.",
           {"system": {"type": "string", "description": "Optional system name"}}),
        fn("group_aggregate", "Generic analysis: group a dataset by a column and aggregate another column.",
           {"dataset": ds, "group_by": {"type": "string"}, "column": {"type": "string"},
            "agg": {"type": "string", "enum": sorted(AGGS)}}, ["dataset", "group_by", "column"]),
        fn("make_chart", "Generic chart: draw a bar, line or scatter chart of two columns of a dataset.",
           {"dataset": ds, "x": {"type": "string"}, "y": {"type": "string"},
            "kind": {"type": "string", "enum": ["bar", "line", "scatter"]},
            "group_by": {"type": "string"}, "title": {"type": "string"}}, ["dataset", "x", "y"]),
    ]


TOOLS = {f.__name__: f for f in (list_datasets, describe_dataset, compare_microcontrollers,
                                 compare_power_consumption, rank_sensor_failures, plot_temperature,
                                 check_equipment_maintenance, embedded_response_times,
                                 group_aggregate, make_chart)}


def run_tool(reg: DataRegistry, name: str, args: dict | None = None) -> ToolResult:
    """Execute a tool safely; errors are returned as text so the agent can recover."""
    if name not in TOOLS:
        return ToolResult(f"Error: unknown tool '{name}'.")
    func = TOOLS[name]
    allowed = func.__code__.co_varnames[1:func.__code__.co_argcount]
    clean = {k: v for k, v in (args or {}).items() if k in allowed and v not in (None, "")}
    try:
        return func(reg, **clean)
    except Exception as exc:  # the agent sees the error and can try another tool
        return ToolResult(f"Error while running {name}: {exc}")
