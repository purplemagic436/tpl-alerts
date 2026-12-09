"""
check_alerts.py
===============
Weekday post-close signal flip monitor for all 5 Tactical Portfolio Lab Simple Mode options:
  1. Light Monthly Rotation (haa_light)
  2. Monthly Asset Rotation (haa_lab)
  3. Balanced Growth & Safety Switch (lv_ladder)
  4. High Growth Switch (mid_ladder)
  5. Adaptive Growth & Rotation Blend (60% HGS-A + 40% FR9 2.0x)

On regular mid-month weekdays (days 5-25), fetches only the 9 daily-strategy tickers to stay
well under Tiingo's 50 req/hour free limit. Fetches all 25 tickers on first init, manual test
runs, and month-end windows (days 26-31 and 1-4).
"""

import datetime as dt
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

TPL_DIR = os.path.abspath("tpl_app")
if TPL_DIR not in sys.path:
    sys.path.insert(0, TPL_DIR)

os.environ["TPL_CLI_MODE"] = "1"
import config_data as c
import engine as e

STATE_FILE = "last_signal.json"
ALERT_FILE = "switch_alert.txt"

MONITORED_SPECS = [
    ("haa_light", "Light Monthly Rotation", "monthly"),
    ("haa_lab", "Monthly Asset Rotation", "monthly"),
    ("lv_ladder", "Balanced Growth & Safety Switch", "daily"),
    ("mid_ladder", "High Growth Switch", "daily"),
    ("mid_ladder_adaptive", "Adaptive Growth & Rotation Blend (HGS-A 60% sleeve)", "daily"),
    ("factor_real9_2_0x_minvar_50", "Adaptive Growth & Rotation Blend (FR9 2.0x 40% sleeve)", "monthly"),
]


def _normalize_regime(raw_label: str) -> str:
    lbl = str(raw_label or "").strip()
    if lbl == "Safe Assets":
        return "Defensive"
    if lbl == "Calm Bull":
        return "Risk-On"
    return lbl or "Unknown"


def fetch_tiingo_prices(tickers: list[str], api_key: str, lookback_days: int = 520) -> pd.DataFrame:
    start_str = (dt.date.today() - dt.timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Token {api_key}",
        "User-Agent": "TPL-Signal-Monitor/1.1",
    }

    def _one(tkr: str):
        url = f"https://api.tiingo.com/tiingo/daily/{tkr}/prices?startDate={start_str}&format=json"
        r = requests.get(url, headers=headers, timeout=25)
        if r.status_code != 200:
            raise RuntimeError(f"Tiingo HTTP {r.status_code} for {tkr}: {r.text[:160]}")
        payload = r.json()
        dates = [row["date"][:10] for row in payload]
        vals = [row.get("adjClose", row.get("close")) for row in payload]
        s = pd.Series(pd.to_numeric(vals, errors="coerce"), index=pd.to_datetime(dates), name=tkr).dropna()
        return tkr, s[s > 0.0].sort_index()

    cols = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for tkr, s in pool.map(_one, sorted(set(tickers))):
            cols[tkr] = s
    df = pd.DataFrame(cols).sort_index()
    return df[~df.index.duplicated(keep="last")]


def post_discord(webhook_url: str, content: str) -> None:
    if not webhook_url:
        return
    resp = requests.post(webhook_url, json={"content": content[:1900]}, timeout=20)
    resp.raise_for_status()


def main() -> None:
    tiingo_key = os.environ.get("TIINGO_API_KEY", "").strip()
    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    force_test = os.environ.get("SEND_TEST_ALERT", "").strip().lower() in ("1", "true", "yes")

    if not tiingo_key:
        raise RuntimeError("Missing TIINGO_API_KEY secret.")

    prev_state = {}
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            prev_state = json.load(f)
    prev_map = prev_state.get("strategies", {})
    is_first_init = not bool(prev_map)

    today_utc = dt.datetime.now(dt.timezone.utc).date()
    missing_monthly = any(sk not in prev_map for sk, _, cad in MONITORED_SPECS if cad == "monthly")
    check_monthly = is_first_init or missing_monthly or force_test or (today_utc.day >= 26 or today_utc.day <= 4)

    cfg = c.DEFAULT_CONFIG
    active_specs = [
        spec for spec in MONITORED_SPECS
        if spec[2] == "daily" or check_monthly
    ]
    req_tickers = set()
    for sk, _, _ in active_specs:
        req_tickers.update(c.collect_required_tickers(cfg["strategies"][sk]))

    print(
        f"Fetching {len(req_tickers)} tickers "
        f"({'all 5 strategies' if check_monthly else 'daily strategies only; monthly strategies carried forward'})."
    )
    px = fetch_tiingo_prices(sorted(req_tickers), tiingo_key, lookback_days=520)
    if px.empty:
        raise RuntimeError("No price data returned from Tiingo.")

    latest_dates = []
    curr_states = {}
    for sk, label, cadence in MONITORED_SPECS:
        if cadence == "monthly" and not check_monthly:
            curr_states[sk] = prev_map[sk]
            continue

        _, diag = e.evaluate_signals(px, cfg["strategies"][sk])
        if diag.get("error") or "latest_date" not in diag:
            raise RuntimeError(f"Signal error on {sk}: {diag.get('error', 'missing latest_date')}")
        latest_dates.append(diag["latest_date"].strftime("%Y-%m-%d"))

        if cadence == "daily":
            next_regime = _normalize_regime(diag["raw_regime_latest"])
            curr_states[sk] = {"regime": next_regime, "holdings_sig": ""}
        else:
            if bool(diag.get("pending_month_end_execution", False)):
                next_regime = _normalize_regime(diag["raw_regime_latest"])
                holdings_sig = str(diag.get("provisional_holdings_str", "")).strip()
            else:
                next_regime = _normalize_regime(diag["delayed_regime_latest"])
                tw = diag.get("target_weights_today") or {}
                holdings_sig = ",".join(sorted(k for k, v in tw.items() if abs(float(v)) > 1e-6))
            curr_states[sk] = {"regime": next_regime, "holdings_sig": holdings_sig}

    market_date = min(latest_dates)
    prev_market_date = prev_state.get("last_market_date", "")
    curr_month = market_date[:7]
    prev_heartbeat = prev_state.get("last_heartbeat_month", "")

    if prev_market_date == market_date and not force_test:
        print(f"No new market session ({market_date}); skipping.")
        return

    alert_lines = []
    if is_first_init:
        alert_lines.append(f"Tactical Portfolio Lab Signal Monitor Initialized ({market_date})")
        alert_lines.append("Monitoring all 5 Simple Mode strategies for regime switches:")
        for sk, label, _ in MONITORED_SPECS:
            alert_lines.append(f"- {label}: currently {curr_states[sk]['regime']}")
    else:
        for sk, label, cadence in MONITORED_SPECS:
            old_r = prev_map.get(sk, {}).get("regime", "")
            new_r = curr_states[sk]["regime"]
            old_h = prev_map.get(sk, {}).get("holdings_sig", "")
            new_h = curr_states[sk]["holdings_sig"]
            if old_r and new_r != old_r:
                alert_lines.append(f"- {label}: regime changed from {old_r} to {new_r} for next session.")
            elif cadence == "monthly" and check_monthly and old_h and new_h and new_h != old_h:
                alert_lines.append(
                    f"- {label}: month-end rotation updated for next session (regime remains {new_r})."
                )

    if force_test and not alert_lines:
        alert_lines.append(f"Tactical Portfolio Lab Test Alert ({market_date})")
        alert_lines.append("No regime switches today. Current status:")
        for sk, label, _ in MONITORED_SPECS:
            alert_lines.append(f"- {label}: {curr_states[sk]['regime']}")

    state_changed = is_first_init or bool(alert_lines and not force_test) or (curr_month != prev_heartbeat)
    if state_changed:
        new_payload = {
            "last_market_date": market_date,
            "last_heartbeat_month": curr_month,
            "strategies": curr_states,
        }
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(new_payload, f, indent=2)

    if alert_lines:
        header = (
            f"TPL Signal Switch Alert ({market_date})"
            if not is_first_init and not force_test
            else alert_lines.pop(0)
        )
        body = "\n".join(
            [header, ""]
            + alert_lines
            + ["", "Open Tactical Portfolio Lab to view updated allocations: https://tactical-portfolio-lab.streamlit.app/"]
        )
        with open(ALERT_FILE, "w", encoding="utf-8") as f:
            f.write(body + "\n")
        post_discord(discord_url, body)
        print("Alert sent:\n" + body)
    else:
        if os.path.exists(ALERT_FILE):
            os.remove(ALERT_FILE)
        print(f"Checked {market_date}: no regime flips across monitored strategies.")


if __name__ == "__main__":
    main()
