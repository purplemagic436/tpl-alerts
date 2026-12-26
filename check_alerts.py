#!/usr/bin/env python3
"""
check_alerts.py
===============
Weekday post-close signal monitor for Neutrino Quant v1.0.6 (T0-T4 exclusively),
drop-in compatible with the existing purplemagic436/tpl-alerts GitHub Actions workflow.

Key behaviors:
  - Locates Tactical-Portfolio-Lab in ./tpl_app (matching existing workflow), TPL_ENGINE_PATH,
    ./tpl_engine, or current directory.
  - Fetches daily adjusted close + adjusted volume from Tiingo for the 42 v1.0.6 tickers
    (39 strategy ETFs + SPY + SGOV + BIL; 8 requests below Tiingo Starter's 50 req/hr cap).
  - Evaluates Neutrino Quant v1.0.6 Tiers T0-T4 via v106_engine.evaluate_v106_signals()
    with Rule 8 (8% L1 rebalance band), 8-constraint water-fill caps, liquidity filter,
    and feed-integrity halt checks (missing ticker, stale >2d vs SPY, or |1D return| > 40%).
  - Preserves existing tpl-alerts workflow discipline:
      * Supports SEND_TEST_ALERT (and FORCE_BROADCAST) for manual workflow_dispatch tests.
      * Skips unchanged holiday/repeat market sessions cleanly.
      * Writes last_signal.json ONLY on first init, real rebalance, or new calendar month
        (monthly heartbeat keeps GitHub's 60-day Actions timer alive without daily commit spam).
      * Removes switch_alert.txt when no alert fires; writes switch_alert.txt + GITHUB_OUTPUT
        when an alert fires; chunks Discord messages <= 1900 chars so 5-tier alerts never truncate.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
TIER_KEYS: List[str] = ["nq_t0", "nq_t1", "nq_t2", "nq_t3", "nq_t4"]
TIER_LABELS: Dict[str, str] = {
    "nq_t0": "T0 (Max Growth 85/15)",
    "nq_t1": "T1 (High Growth 70/30)",
    "nq_t2": "T2 (Growth 50/50)",
    "nq_t3": "T3 (Moderate 40/60)",
    "nq_t4": "T4 (Conservative All-Weather)",
}

STATE_FILE = Path(os.environ.get("TPL_STATE_FILE", "last_signal.json"))
ALERT_FILE = Path(os.environ.get("TPL_ALERT_BODY_FILE", "switch_alert.txt"))
# 2015-01-01 costs the same single Tiingo request per ticker as 520 days and guarantees
# exact Rule 8 path parity with Tactical Portfolio Lab's live era (2016-present).
TIINGO_START_DATE = os.environ.get("TPL_TIINGO_START_DATE", "2015-01-01")
IDLE_CASH_TICKER = os.environ.get("TPL_IDLE_CASH_TICKER", "SGOV").strip().upper() or "SGOV"
APP_URL = os.environ.get("TPL_APP_URL", "https://tactical-portfolio-lab.streamlit.app/")
# Minimum L1 weight change (percentage points, 0..200) to trigger a rebalance alert
MIN_WEIGHT_L1_ALERT_PTS = 0.5


def _setup_tpl_imports() -> Path:
    """Locate Tactical-Portfolio-Lab checkout (checking ./tpl_app first) for headless import."""
    os.environ["TPL_CLI_MODE"] = "1"
    candidates: List[Path] = []
    env_path = os.environ.get("TPL_ENGINE_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([Path("tpl_app"), Path("tpl_engine"), Path(".")])

    engine_dir = None
    for cand in candidates:
        if (cand / "v106_engine.py").is_file():
            engine_dir = cand.resolve()
            break
    if engine_dir is None:
        checked = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"Could not locate v106_engine.py (checked: {checked}). "
            "Ensure v106_engine.py is committed to Tactical-Portfolio-Lab main."
        )

    if str(engine_dir) not in sys.path:
        sys.path.insert(0, str(engine_dir))

    # Provide lightweight yfinance stub if not installed in the Alerts runner
    if "yfinance" not in sys.modules:
        try:
            import yfinance  # noqa: F401
        except ImportError:
            sys.modules["yfinance"] = types.ModuleType("yfinance")

    return engine_dir


def fetch_tiingo_prices_and_volumes(
    tickers: List[str],
    api_key: str,
    start_date: str = TIINGO_START_DATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """
    Fetch daily adjClose and adjVolume from Tiingo once per unique ticker (42 calls total).
    Returns (prices_df, volume_df, errors).
    """
    if not api_key:
        raise RuntimeError("Missing TIINGO_API_KEY secret.")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Token {api_key.strip()}",
        "User-Agent": "TPL-Signal-Monitor/2.0",
    }

    price_series: Dict[str, pd.Series] = {}
    vol_series: Dict[str, pd.Series] = {}
    errors: Dict[str, str] = {}

    uniq_tickers = sorted(set(t.strip().upper() for t in tickers if t and t.strip()))
    session = requests.Session()
    session.headers.update(headers)

    for idx, tkr in enumerate(uniq_tickers):
        url = (
            f"https://api.tiingo.com/tiingo/daily/{tkr}/prices"
            f"?startDate={start_date}&format=json"
        )
        last_err: Optional[str] = None
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=25)
                if resp.status_code in (401, 403):
                    raise RuntimeError("Tiingo authentication failed (HTTP 401/403). Check TIINGO_API_KEY.")
                if resp.status_code == 429:
                    last_err = "Tiingo HTTP 429 rate limit reached"
                    if attempt < 2:
                        time.sleep(2.5 * (attempt + 1))
                        continue
                    break
                if resp.status_code != 200:
                    last_err = f"Tiingo HTTP {resp.status_code}: {resp.text[:120]}"
                    if attempt < 2 and resp.status_code >= 500:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break

                payload = resp.json()
                if not isinstance(payload, list) or not payload:
                    last_err = "Empty JSON payload from Tiingo"
                    break

                dt_idx = pd.to_datetime([row.get("date", "")[:10] for row in payload], errors="coerce")
                px_vals = [row.get("adjClose", row.get("close")) for row in payload]
                s_px = pd.Series(pd.to_numeric(px_vals, errors="coerce"), index=dt_idx, name=tkr).dropna()
                s_px = s_px[s_px > 0.0].sort_index()
                s_px = s_px[~s_px.index.duplicated(keep="last")]
                if s_px.empty:
                    last_err = "No valid positive adjClose values"
                    break
                price_series[tkr] = s_px.astype(np.float64)

                v_vals = [row.get("adjVolume", row.get("volume")) for row in payload]
                s_vol = pd.Series(pd.to_numeric(v_vals, errors="coerce"), index=dt_idx, name=tkr).dropna()
                if not s_vol.empty:
                    s_vol = s_vol.clip(lower=0.0).sort_index()
                    s_vol = s_vol[~s_vol.index.duplicated(keep="last")]
                    vol_series[tkr] = s_vol.astype(np.float32)

                last_err = None
                break
            except RuntimeError:
                raise
            except Exception as exc:
                last_err = str(exc)
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))

        if last_err is not None:
            errors[tkr] = last_err

        # Gentle pacing avoids burst 429s while finishing 42 tickers in ~15 seconds
        if idx < len(uniq_tickers) - 1:
            time.sleep(0.12)

    prices_df = pd.DataFrame(price_series).sort_index() if price_series else pd.DataFrame()
    if not prices_df.empty:
        prices_df = prices_df[~prices_df.index.duplicated(keep="last")]
    volume_df = (
        pd.DataFrame(vol_series).reindex(prices_df.index)
        if (vol_series and not prices_df.empty)
        else pd.DataFrame()
    )
    return prices_df, volume_df, errors


def _round_weights_pct(weights_frac: Dict[str, float]) -> Dict[str, float]:
    """Convert {ticker: fraction} into rounded percentage dict {ticker: pct} dropping dust < 0.05%."""
    out: Dict[str, float] = {}
    for t, w in sorted(weights_frac.items(), key=lambda kv: (-float(kv[1]), kv[0])):
        pct = round(float(w) * 100.0, 2)
        if pct >= 0.05:
            out[str(t).strip().upper()] = pct
    return out


def _compute_l1_pct(old_w_pct: Dict[str, float], new_w_pct: Dict[str, float]) -> float:
    """Return L1 sum of |new - old| in percentage points (0..200)."""
    keys = set(old_w_pct.keys()) | set(new_w_pct.keys())
    return round(sum(abs(float(new_w_pct.get(k, 0.0)) - float(old_w_pct.get(k, 0.0))) for k in keys), 2)


def _format_holdings_line(weights_pct: Dict[str, float]) -> str:
    if not weights_pct:
        return f"100.0% {IDLE_CASH_TICKER}"
    return ", ".join(f"{t} {w:.1f}%" for t, w in sorted(weights_pct.items(), key=lambda kv: (-kv[1], kv[0])))


def _format_deltas_line(old_w_pct: Dict[str, float], new_w_pct: Dict[str, float]) -> str:
    sells: List[str] = []
    buys: List[str] = []
    for t in sorted(set(old_w_pct.keys()) | set(new_w_pct.keys())):
        o = float(old_w_pct.get(t, 0.0))
        n = float(new_w_pct.get(t, 0.0))
        d = round(n - o, 2)
        if abs(d) < 0.1:
            continue
        if d < 0:
            tag = "EXIT" if n < 0.05 else f"{d:+.1f}%"
            sells.append(f"{t} ({tag})")
        else:
            tag = f"NEW {n:.1f}%" if o < 0.05 else f"{d:+.1f}%"
            buys.append(f"{t} ({tag})")
    parts = []
    if sells:
        parts.append("SELL: " + ", ".join(sells))
    if buys:
        parts.append("BUY: " + ", ".join(buys))
    return " | ".join(parts) if parts else "No weight changes"


def post_discord(webhook_url: str, content: str) -> None:
    """Send Discord alert split safely on line boundaries into <= 1900-char chunks."""
    if not webhook_url:
        return
    chunks: List[str] = []
    cur_lines: List[str] = []
    cur_len = 0
    for line in content.splitlines():
        add_len = len(line) + 1
        if cur_lines and (cur_len + add_len > 1900):
            chunks.append("\n".join(cur_lines))
            cur_lines = [line]
            cur_len = len(line)
        else:
            cur_lines.append(line)
            cur_len += add_len
    if cur_lines:
        chunks.append("\n".join(cur_lines))

    for i, chunk in enumerate(chunks, 1):
        resp = requests.post(webhook_url, json={"content": chunk}, timeout=20)
        resp.raise_for_status()
        if i < len(chunks):
            time.sleep(0.5)


def write_github_outputs(alert_triggered: bool, release_title: str) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT", "").strip()
    if not gh_out:
        return
    clean_title = release_title.replace("\n", " ").strip()
    with open(gh_out, "a", encoding="utf-8") as f:
        f.write(f"alert_triggered={'true' if alert_triggered else 'false'}\n")
        f.write(f"release_title={clean_title}\n")


def evaluate_all_tiers(
    prices_df: pd.DataFrame,
    volume_df: Optional[pd.DataFrame],
    idle_cash_ticker: str = IDLE_CASH_TICKER,
) -> Tuple[Dict[str, Dict], bool, List[str], str]:
    """Evaluate Neutrino Quant v1.0.6 T0-T4 via v106_engine.evaluate_v106_signals()."""
    from v106_engine import V106_MANIFEST_SHA256, base_v106_defaults, evaluate_v106_signals

    results: Dict[str, Dict] = {}
    any_halt = False
    all_alerts: List[str] = []
    latest_dates: List[str] = []

    for sk in TIER_KEYS:
        tier_code = sk.replace("nq_", "").upper()
        v_cfg = base_v106_defaults()
        v_cfg["tier_key"] = tier_code
        v_cfg["idle_cash_ticker"] = idle_cash_ticker
        strat_cfg = {
            "name": TIER_LABELS[sk],
            "engine_mode": "Neutrino Quant v1.0.6",
            "use_total_return": True,
            "v106": v_cfg,
        }

        _, diag = evaluate_v106_signals(prices_df, strat_cfg, volume_df=volume_df)
        if diag.get("error") or "latest_date" not in diag:
            any_halt = True
            all_alerts.append(f"{tier_code}: {diag.get('error', 'missing latest_date')}")
            continue

        bar_str = diag["latest_date"].strftime("%Y-%m-%d")
        latest_dates.append(bar_str)
        last_rebal_str = diag["v106_last_rebal_date"].strftime("%Y-%m-%d")
        weights_pct = _round_weights_pct(diag.get("target_weights_today", {}))

        if diag.get("v106_feed_halt", False):
            any_halt = True
            for a in diag.get("v106_feed_alerts", []):
                if a not in all_alerts:
                    all_alerts.append(a)

        results[sk] = {
            "tier": tier_code,
            "name": TIER_LABELS[sk],
            "manifest_sha256": V106_MANIFEST_SHA256,
            "last_rebal_date": last_rebal_str,
            "invested_pct": float(diag.get("v106_invested_pct", 0.0)),
            "idle_pct": float(diag.get("v106_idle_pct", 0.0)),
            "idle_cash_ticker": idle_cash_ticker,
            "lev_pct": float(diag.get("v106_lev_pct", 0.0)),
            "eff_lev": float(diag.get("v106_eff_lev", 1.0)),
            "qqq_dsemi20": round(float(diag.get("latest_vol_s4", 0.0)), 2),
            "weights_pct": weights_pct,
            "holdings_str": _format_holdings_line(weights_pct),
        }

    market_date = min(latest_dates) if latest_dates else ""
    return results, any_halt, all_alerts, market_date


def build_alert_message(
    mode: str,
    market_date: str,
    tier_results: Dict[str, Dict],
    changed_tiers: List[Tuple[str, float, str]],
    feed_alerts: List[str],
) -> Tuple[str, str]:
    """Return (header_title, full_alert_body)."""
    date_lbl = market_date or dt.date.today().isoformat()

    if mode == "HALT":
        header = f"TPL v1.0.6 FEED INTEGRITY HALT ({date_lbl}) - DO NOT REBALANCE"
        lines = [
            header,
            "",
            "DO NOT REBALANCE OR EXECUTE TRADES. Verify missing, stale, or unadjusted split feeds:",
        ] + [f"- {a}" for a in feed_alerts] + [
            "",
            f"Open Tactical Portfolio Lab: {APP_URL}",
        ]
        return header, "\n".join(lines)

    if mode == "INIT":
        header = f"TPL Neutrino Quant v1.0.6 Monitor Initialized ({date_lbl})"
        lines = [
            header,
            "",
            "Now monitoring Neutrino Quant v1.0.6 Tiers T0-T4 exclusively (Rule 8 8% L1 rebalance band):",
        ]
        for sk in TIER_KEYS:
            r = tier_results[sk]
            lines.append(
                f"- {r['name']} (Last Rule 8: {r['last_rebal_date']}, Inv {r['invested_pct']:.1f}%, "
                f"{r['eff_lev']:.2f}x): {r['holdings_str']}"
            )
        lines.extend([
            "",
            f"Execute staged midpoint limit orders 3:45-3:58 PM ET next session: {APP_URL}",
        ])
        return header, "\n".join(lines)

    if mode == "REBALANCE":
        tier_tags = ", ".join(tier_results[sk]["tier"] for sk, _, _ in changed_tiers)
        header = f"TPL v1.0.6 Rule 8 Rebalance Alert: {tier_tags} ({date_lbl})"
        lines = [
            header,
            "",
            f"Changed Tiers: {tier_tags} (execute staged midpoint limit orders 3:45-3:58 PM ET next session):",
        ]
        for sk, l1_pts, delta_str in changed_tiers:
            r = tier_results[sk]
            lines.append(
                f"- {r['name']} (L1 shift {l1_pts:.1f}%, Inv {r['invested_pct']:.1f}%, {r['eff_lev']:.2f}x)"
            )
            lines.append(f"  Trades: {delta_str}")
            lines.append(f"  New Target: {r['holdings_str']}")

        unchanged = [tier_results[sk]["tier"] for sk in TIER_KEYS if sk not in {c[0] for c in changed_tiers}]
        if unchanged:
            lines.append(f"- Unchanged (Hold): {', '.join(unchanged)}")
        lines.extend(["", f"Open Tactical Portfolio Lab to view updated allocations: {APP_URL}"])
        return header, "\n".join(lines)

    # TEST manual alert (SEND_TEST_ALERT=true when no real rebalance occurred)
    header = f"TPL v1.0.6 Test Alert ({date_lbl})"
    lines = [
        header,
        "",
        "No Rule 8 rebalances today. Current T0-T4 status:",
    ]
    for sk in TIER_KEYS:
        r = tier_results[sk]
        lines.append(
            f"- {r['name']} (Last Rule 8: {r['last_rebal_date']}, {r['eff_lev']:.2f}x): {r['holdings_str']}"
        )
    lines.extend(["", f"Open Tactical Portfolio Lab: {APP_URL}"])
    return header, "\n".join(lines)


def _clear_alert_file() -> None:
    if ALERT_FILE.exists():
        ALERT_FILE.unlink()


def main(
    prices_df: Optional[pd.DataFrame] = None,
    volume_df: Optional[pd.DataFrame] = None,
    dry_run: bool = False,
) -> Dict:
    _setup_tpl_imports()
    from v106_engine import V106_MANIFEST_SHA256, get_v106_required_tickers

    tiingo_key = os.environ.get("TIINGO_API_KEY", "").strip()
    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    force_test = (
        os.environ.get("SEND_TEST_ALERT", "").strip().lower() in ("1", "true", "yes")
        or os.environ.get("FORCE_BROADCAST", "").strip().lower() in ("1", "true", "yes")
    )

    prev_state: Dict = {}
    if STATE_FILE.is_file():
        try:
            prev_state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            prev_state = {}

    # Detect legacy pre-v0.3 state file and treat as clean first init for T0-T4
    is_v106_state = (prev_state.get("schema") == "v106_t0_t4")
    prev_map = prev_state.get("strategies", {}) if is_v106_state else {}
    is_first_init = not bool(prev_map) or any(sk not in prev_map for sk in TIER_KEYS)

    fetch_errors: Dict[str, str] = {}
    if prices_df is None:
        req_tickers = get_v106_required_tickers({"idle_cash_ticker": IDLE_CASH_TICKER})
        print(f"Fetching {len(req_tickers)} v1.0.6 tickers from Tiingo (start={TIINGO_START_DATE})...")
        prices_df, volume_df, fetch_errors = fetch_tiingo_prices_and_volumes(
            tickers=req_tickers,
            api_key=tiingo_key,
            start_date=TIINGO_START_DATE,
        )
        if prices_df.empty:
            raise RuntimeError("No price data returned from Tiingo.")

    tier_results, feed_halt, feed_alerts, market_date = evaluate_all_tiers(
        prices_df=prices_df,
        volume_df=volume_df,
        idle_cash_ticker=IDLE_CASH_TICKER,
    )
    if fetch_errors:
        for t, msg in sorted(fetch_errors.items()):
            note = f"Tiingo fetch error for {t}: {msg}"
            if note not in feed_alerts:
                feed_alerts.append(note)

    prev_market_date = prev_state.get("last_market_date", "") if is_v106_state else ""
    prev_heartbeat = prev_state.get("last_heartbeat_month", "") if is_v106_state else ""
    curr_month = market_date[:7] if market_date else ""

    # Skip repeat/holiday session checks cleanly unless feed halt or manual test
    if (not is_first_init) and (not feed_halt) and prev_market_date == market_date and (not force_test):
        _clear_alert_file()
        write_github_outputs(False, f"No Change ({market_date})")
        print(f"No new market session ({market_date}); skipping.")
        return {"mode": "SKIP", "alert_triggered": False, "state_written": False, "market_date": market_date}

    mode = "HOLD"
    changed_tiers: List[Tuple[str, float, str]] = []

    if feed_halt or len(tier_results) < len(TIER_KEYS):
        mode = "HALT"
    elif is_first_init:
        mode = "INIT"
    else:
        for sk in TIER_KEYS:
            cur_w = tier_results[sk]["weights_pct"]
            old_w = prev_map.get(sk, {}).get("weights_pct", {})
            l1_pts = _compute_l1_pct(old_w, cur_w)
            if l1_pts >= MIN_WEIGHT_L1_ALERT_PTS:
                changed_tiers.append((sk, l1_pts, _format_deltas_line(old_w, cur_w)))
        if changed_tiers:
            mode = "REBALANCE"
        elif force_test:
            mode = "TEST"

    alert_triggered = mode in ("HALT", "INIT", "REBALANCE", "TEST")

    # Preserve old workflow's clean commit discipline: only rewrite last_signal.json on
    # first init, real rebalance, or new calendar month heartbeat (never on daily holds,
    # never on SEND_TEST_ALERT, and never clobbering good weights during a HALT).
    state_changed = (
        (mode in ("INIT", "REBALANCE"))
        or (mode == "HOLD" and bool(curr_month) and curr_month != prev_heartbeat)
    )
    if state_changed:
        new_payload = {
            "schema": "v106_t0_t4",
            "manifest_sha256": V106_MANIFEST_SHA256,
            "last_market_date": market_date,
            "last_heartbeat_month": curr_month,
            "strategies": tier_results,
        }
        STATE_FILE.write_text(json.dumps(new_payload, indent=2) + "\n", encoding="utf-8")

    release_title = f"No Change ({market_date})"
    body = ""
    if alert_triggered:
        release_title, body = build_alert_message(
            mode=mode,
            market_date=market_date,
            tier_results=tier_results,
            changed_tiers=changed_tiers,
            feed_alerts=feed_alerts,
        )
        ALERT_FILE.write_text(body + "\n", encoding="utf-8")
        if not dry_run:
            post_discord(discord_url, body)
        print("Alert sent:\n" + body)
    else:
        _clear_alert_file()
        print(f"Checked {market_date}: no T0-T4 Rule 8 rebalances.")

    write_github_outputs(alert_triggered, release_title)
    return {
        "mode": mode,
        "alert_triggered": alert_triggered,
        "state_written": state_changed,
        "release_title": release_title,
        "body": body,
        "market_date": market_date,
    }


if __name__ == "__main__":
    main()
