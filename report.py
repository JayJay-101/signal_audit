"""CSV assembly, summary, audit plot, the Phase 2 gate, and batch-time estimate."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import Config
from manifest import read_json, write_csv

VIDEOS = ["video_id", "url", "title", "trade_date", "duration_s", "speech_s", "offset_s", "offset_error_ms",
          "segments", "status", "error"]
WORDS = ["video_id", "word", "start_ms", "end_ms", "prob"]
CALLS = ["call_id", "video_id", "media_start_ms", "media_end_ms", "call_time_ist", "url_with_timestamp",
         "raw_text", "intent", "underlying", "expiry", "strike", "option_type", "side", "quoted_entry",
         "quoted_sl", "quoted_target", "instrument_source", "confidence", "review_flag"]
RESULTS = ["call_id", "view", "entry_time", "entry_price", "exit_time", "exit_price", "exit_reason", "outcome",
           "pnl_points", "pnl_pct", "mfe_points", "mfe_pct", "secs_to_mfe", "mae_points", "mae_pct",
           "secs_to_mae", "max_drawdown_pct", "sl_hit", "sl_hit_time", "target_hit", "move_1m", "move_3m",
           "move_5m", "move_15m", "move_30m", "index_move_30m", "data_source", "bar_interval"]
PATH = ["call_id", "timestamp_ist", "open", "high", "low", "close"]
WINS, DECIDED = ("HIT", "EXIT_PROFIT"), ("HIT", "MISS", "EXIT_PROFIT", "EXIT_LOSS", "BREAKEVEN")


def ordered(df: pd.DataFrame, first: list[str]) -> pd.DataFrame:
    """Spec columns first, extras after."""
    for col in first:
        if col not in df.columns:
            df[col] = None
    return df[first + [c for c in df.columns if c not in first]]


def _stats(g: pd.DataFrame) -> dict:
    decided = g[g.outcome.isin(DECIDED)]
    pnl = pd.to_numeric(decided.pnl_pct, errors="coerce").dropna()
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    curve = np.concatenate([[0.0], pnl.cumsum().to_numpy()])
    mean = lambda col: round(float(pd.to_numeric(g[col], errors="coerce").mean()), 3)
    closed = g.get("exit_reason") == "CLOSED_BY_NEXT_ENTRY"
    targets = int((g.outcome == "HIT").sum())
    return {"calls": len(g), "decided": len(decided),
            "target_hit_rate": round(targets / len(decided), 4) if len(decided) else None,
            "n_closed_by_next_entry": int(closed.sum()),  # exit assumed from the one-trade rule
            "hit_rate": round(decided.outcome.isin(WINS).mean(), 4) if len(decided) else None,
            "target_hits": int((g.outcome == "HIT").sum()), "avg_pnl_pct": round(pnl.mean(), 3) if len(pnl) else None,
            "avg_pnl_points": mean("pnl_points"),
            "profit_factor": round(gains / losses, 3) if losses else None,
            "avg_mae_pct": mean("mae_pct"), "avg_mfe_pct": mean("mfe_pct"),
            "max_drawdown_cum_pct": round(float((np.maximum.accumulate(curve) - curve).max()), 3),
            "n_no_data": int((g.outcome == "NO_DATA").sum()), "n_ambiguous": int((g.outcome == "AMBIGUOUS").sum()),
            "n_not_triggered": int((g.outcome == "NOT_TRIGGERED").sum()),
            "n_price_mismatch": int((g.get("price_check") == "MISMATCH").sum()) if "price_check" in g else 0}


def summarise(results: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame(columns=["view", "group_by", "group", "calls", "hit_rate"])
    meta = calls[["call_id", "video_id", "underlying", "side", "call_time_ist"]]
    df = results.drop(columns=[c for c in ("video_id",) if c in results]).merge(meta, on="call_id", how="left")
    df["hour"] = df.call_time_ist.astype(str).str.slice(11, 13)
    df = df.sort_values("call_time_ist")
    rows = []
    for view, v in df.groupby("view"):
        rows.append({"view": view, "group_by": "all", "group": "all", **_stats(v)})
        for label, col in (("video", "video_id"), ("instrument", "underlying"), ("side", "side"), ("hour", "hour")):
            for key, g in v.groupby(col):
                rows.append({"view": view, "group_by": label, "group": key, **_stats(g)})
    return pd.DataFrame(rows)


def build(cfg: Config, scope_name: str = "full") -> None:
    """Rebuild the global CSVs from every video's stage outputs (idempotent)."""
    frames = {k: [] for k in ("videos", "words", "calls", "results", "path")}
    for d in sorted(Path(cfg.work_dir).glob(f"*/{scope_name}")):
        video = read_json(d / "video.json")
        if video:
            frames["videos"].append(pd.DataFrame([video]))
        for key in ("words", "calls", "results", "path"):
            f = d / f"{key}.csv"
            if f.exists() and f.stat().st_size > 1:
                frames[key].append(pd.read_csv(f))
    out = Path(cfg.output_dir) / scope_name
    merged = {}
    for key, cols, name in (("videos", VIDEOS, "videos.csv"), ("words", WORDS, "transcript_words.csv"),
                            ("calls", CALLS, "calls.csv"), ("results", RESULTS, "results.csv"),
                            ("path", PATH, "path.csv")):
        df = pd.concat(frames[key], ignore_index=True) if frames[key] else pd.DataFrame(columns=cols)
        merged[key] = ordered(df, cols)
        write_csv(out / name, merged[key])
    review = merged["calls"][merged["calls"].review_flag.fillna("") != ""]
    write_csv(out / "review.csv", review)
    write_csv(out / "summary.csv", summarise(merged["results"], merged["calls"]))
    print(f"CSVs written to {out}")


def plot_call(cfg: Config, call_id: str, scope_name: str = "full", view: str = "executable", show: bool = False) -> Path:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(cfg.output_dir) / scope_name
    path = pd.read_csv(out / "path.csv")
    path = path[path.call_id == call_id].reset_index(drop=True)
    if path.empty:
        raise ValueError(f"no bars stored for {call_id}")
    calls, results = pd.read_csv(out / "calls.csv"), pd.read_csv(out / "results.csv")
    call = calls[calls.call_id == call_id].iloc[0]
    res = results[(results.call_id == call_id) & (results["view"] == view)].iloc[0]
    ts = pd.to_datetime(path.timestamp_ist)

    fig, ax = plt.subplots(figsize=(13, 6))
    for i, r in path.iterrows():
        colour = "#26a69a" if r.close >= r.open else "#ef5350"
        ax.vlines(i, r.low, r.high, color=colour, lw=1)
        ax.bar(i, max(abs(r.close - r.open), 0.05), bottom=min(r.open, r.close), color=colour, width=0.6)
    x_of = lambda t: max(int((ts <= pd.Timestamp(t)).sum()) - 1, 0)  # bar containing t
    ax.axvline(x_of(call.call_time_ist), color="grey", ls=":", label="call")
    for name, marker in (("entry", "^"), ("exit", "v")):
        price = res[f"{name}_price"]
        if pd.notna(price) and pd.notna(res[f"{name}_time"]):
            ax.scatter(x_of(res[f"{name}_time"]), price, marker=marker, s=140, zorder=5, color="black",
                       label=f"{name} {price}")
    for col, colour in (("quoted_sl", "#ef5350"), ("quoted_target", "#26a69a"), ("quoted_entry", "#5c6bc0")):
        value = call.get(col)
        if pd.notna(value) and value and path.low.min() * 0.5 < value < path.high.max() * 1.5:
            ax.axhline(value, color=colour, ls="--", lw=1, label=f"{col} {value}")
    step = max(len(path) // 12, 1)
    ax.set_xticks(range(0, len(path), step), [t.strftime("%H:%M") for t in ts.iloc[::step]])
    ax.set_title(f"{call_id}\n{call.underlying} {call.strike} {call.option_type} {call.side} | {view}: "
                 f"{res.outcome} ({res.exit_reason})")
    ax.legend(loc="best", fontsize=8)
    target = out / "plots" / f"{call_id}_{view}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return target


def gate_sample(cfg: Config, scope_name: str = "full", n: int = 20, seed: int = 7) -> Path:
    """Sheet for the manual check. Fill true_clock (on-screen HH:MM:SS as he finishes the phrase),
    verdict (OK|WRONG) and instrument_ok (Y|N). Add calls the tool missed to missed.csv."""
    out = Path(cfg.output_dir) / scope_name
    calls = pd.read_csv(out / "calls.csv")
    sample = calls.sample(min(n, len(calls)), random_state=seed).sort_values("media_start_ms")
    cols = ["call_id", "url_with_timestamp", "call_time_ist", "intent", "underlying", "expiry", "strike",
            "option_type", "raw_text"]
    sheet = sample[cols].assign(true_clock="", verdict="", instrument_ok="", notes="")
    target = out / "gate_sheet.csv"
    if target.exists():
        raise FileExistsError(f"{target} exists; delete it first so your entries are not overwritten")
    write_csv(target, sheet)
    missed = out / "missed.csv"
    if not missed.exists():
        write_csv(missed, pd.DataFrame(columns=["video_id", "true_clock", "what_he_said", "notes"]))
    if len(calls) < n:
        print(f"only {len(calls)} calls detected (< {n})")
    return target


def gate_eval(cfg: Config, scope_name: str = "full") -> dict:
    out = Path(cfg.output_dir) / scope_name
    sheet = pd.read_csv(out / "gate_sheet.csv", dtype=str).fillna("")
    missed = pd.read_csv(out / "missed.csv") if (out / "missed.csv").exists() else pd.DataFrame()
    secs = lambda s: sum(int(x) * m for x, m in zip(s.strip().split(":"), (3600, 60, 1)))
    errors = [abs(secs(r.call_time_ist[11:19]) - secs(r.true_clock)) for r in sheet.itertuples() if r.true_clock]
    judged = sheet[sheet.verdict != ""]
    report = {
        "checked": len(judged), "with_timing": len(errors),
        "timing_error_s_median": float(np.median(errors)) if errors else None,
        "timing_error_s_p90": float(np.percentile(errors, 90)) if errors else None,
        "wrong_calls": int((judged.verdict.str.upper() == "WRONG").sum()), "missed_calls": len(missed),
        "instrument_errors": int((sheet.instrument_ok.str.upper() == "N").sum()),
        "note": "timing is whole-second (screen clock resolution)",
    }
    for k, v in report.items():
        print(f"{k:24} {v}")
    return report


def runtimes(cfg: Config, video_id: str, scope_name: str) -> None:
    """Per-stage runtime and a linear batch estimate from this video."""
    d = Path(cfg.work_dir) / video_id / scope_name
    stages, video = read_json(d / "manifest.json", {}), read_json(d / "video.json", {})
    total = 0.0
    for name, s in stages.items():
        print(f"{name:12} {s.get('status'):8} {s.get('runtime_s', 0):>9}s")
        total += s.get("runtime_s", 0)
    processed = video.get("processed_s") or 0
    if processed:
        ratio = total / processed
        per_video = video.get("duration_s") or processed
        print(f"total {total:.0f}s for {processed:.0f}s of media ({ratio:.2f}x realtime)")
        print(f"estimate: {cfg.batch_count} videos of {per_video / 60:.0f} min = "
              f"{ratio * per_video * cfg.batch_count / 3600:.1f} h (plus model load and throttling)")
