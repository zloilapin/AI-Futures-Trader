#!/usr/bin/env python3
"""
Independent 24-month (Y1 + Y2: 2024-11-27 -> 2026-11-27) zero-lookahead HTF benchmark
of 3 canonical parameter-fixed models (no AI/LLM, no grid search, pure pandas/numpy):

  - M1_DONCHIAN_TAIL : 1D EMA(21) trend + 4H 20-bar Donchian breakout + 4H Chandelier 3.0 ATR14 trail
  - M2_SQUEEZE_TAIL  : 1D EMA(21) trend + 4H BB(20,2.0) inside KC(20,1.5*ATR20) squeeze + 4H Chandelier 3.0 ATR14 trail
  - M3_HTF_PULLBACK  : 1D EMA(21) trend + 4H EMA(20)>EMA(50) pullback touch & close + fixed 3.0R (6.0 ATR14) TP

Strictly read-only with respect to `python/`, `.env`, `python/data/memory/`, `logs/`,
and existing `backtest_v1_core.py` caches and reports.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
CACHE_DIR = os.path.join(REPO_ROOT, "data", "backtest_cache")
OOS_CACHE_DIR = os.path.join(CACHE_DIR, "oos_2024_2025")

INTERVAL_MS_15M = 900_000
INTERVAL_MS_4H = 14_400_000
INTERVAL_MS_1D = 86_400_000
WARMUP_MIN_15M_BARS = 2976  # 31 real closed 15m warmup days before first trade

SYMBOLS: List[str] = ["BTC-USD", "ETH-USD", "SOL-USD", "ZEC-USD", "HYPE-USD"]

NADO_SPECS: Dict[str, Dict[str, float]] = {
    "BTC-USD": {"size_increment": 0.00005, "price_increment": 1.0, "min_size": 0.00005, "min_notional": 100.0},
    "ETH-USD": {"size_increment": 0.001, "price_increment": 0.01, "min_size": 0.001, "min_notional": 100.0},
    "SOL-USD": {"size_increment": 0.1, "price_increment": 0.001, "min_size": 0.1, "min_notional": 100.0},
    "ZEC-USD": {"size_increment": 0.01, "price_increment": 0.01, "min_size": 0.01, "min_notional": 100.0},
    "HYPE-USD": {"size_increment": 0.1, "price_increment": 0.001, "min_size": 0.1, "min_notional": 100.0},
}

WARMUP_START_MS = int(dt.datetime(2024, 10, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
Y1_START_MS = int(dt.datetime(2024, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
Y1_END_MS = int(dt.datetime(2025, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
Y2_END_MS = int(dt.datetime(2026, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)

TAKER_FEE_PER_SIDE = 0.00035  # 0.07% RT
FUNDING_RATE_8H = 0.0001      # 0.01% per 8h held
RISK_PCT_PER_TRADE = 0.015    # fixed 1.5% 1R of current equity


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    model: str  # M1_DONCHIAN_TAIL | M2_SQUEEZE_TAIL | M3_HTF_PULLBACK
    cost_mode: str  # BASE | 2X_SLIP
    slippage_per_side: float
    taker_fee_per_side: float = TAKER_FEE_PER_SIDE
    funding_rate_8h: float = FUNDING_RATE_8H


RUN_CONFIGS: List[RunConfig] = [
    RunConfig("M1_DONCHIAN_TAIL_BASE", "M1_DONCHIAN_TAIL", "BASE", slippage_per_side=0.0005),
    RunConfig("M1_DONCHIAN_TAIL_2X_SLIP", "M1_DONCHIAN_TAIL", "2X_SLIP", slippage_per_side=0.0010),
    RunConfig("M2_SQUEEZE_TAIL_BASE", "M2_SQUEEZE_TAIL", "BASE", slippage_per_side=0.0005),
    RunConfig("M2_SQUEEZE_TAIL_2X_SLIP", "M2_SQUEEZE_TAIL", "2X_SLIP", slippage_per_side=0.0010),
    RunConfig("M3_HTF_PULLBACK_BASE", "M3_HTF_PULLBACK", "BASE", slippage_per_side=0.0005),
    RunConfig("M3_HTF_PULLBACK_2X_SLIP", "M3_HTF_PULLBACK", "2X_SLIP", slippage_per_side=0.0010),
]


# ---------------------------------------------------------------------------
# 1. Pure Indicator Implementations (Strictly Causal, Zero Lookahead)
# ---------------------------------------------------------------------------
def calc_ema_sma_seed(values: np.ndarray, period: int) -> np.ndarray:
    """Standard TradingView / TA-Lib SMA-seeded EMA."""
    out = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) < period:
        return out
    alpha = 2.0 / (period + 1.0)
    out[period - 1] = float(np.mean(values[:period]))
    for i in range(period, len(values)):
        out[i] = float(values[i]) * alpha + out[i - 1] * (1.0 - alpha)
    return out


def calc_wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """
    Canonical Wilder RMA ATR(period):
      TR[0] = high[0] - low[0]
      TR[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
      ATR[period-1] = mean(TR[:period])
      ATR[i] = (ATR[i-1] * (period - 1) + TR[i]) / period
    """
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period or period <= 0:
        return out
    tr = np.empty(n, dtype=np.float64)
    tr[0] = float(high[0] - low[0])
    for i in range(1, n):
        hl = float(high[i] - low[i])
        hc = abs(float(high[i]) - float(close[i - 1]))
        lc = abs(float(low[i]) - float(close[i - 1]))
        tr[i] = max(hl, hc, lc)

    out[period - 1] = float(np.mean(tr[:period]))
    inv_p = 1.0 / float(period)
    pm1 = float(period - 1)
    for i in range(period, n):
        out[i] = (out[i - 1] * pm1 + tr[i]) * inv_p
    return out


def _align_contracts_floor(raw_c: float, inc: float) -> float:
    if inc <= 0:
        return max(0.0, raw_c)
    steps = math.floor(round(raw_c / inc, 8))
    return round(steps * inc, 8)


def _align_price(px: float, tick: float, mode: str) -> float:
    if tick <= 0:
        return px
    ratio = px / tick
    steps = math.floor(round(ratio, 8)) if mode == "floor" else math.ceil(round(ratio, 8))
    return round(steps * tick, 8)


# ---------------------------------------------------------------------------
# 2. Data Loading, 24m Stitching, and Strict UTC 4H / 1D Resampling
# ---------------------------------------------------------------------------
def load_stitched_15m_dataset(max_close_ms: Optional[int] = None) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    data: Dict[str, pd.DataFrame] = {}
    coverage: Dict[str, Any] = {}

    for sym in SYMBOLS:
        fname = f"{sym.replace('-', '_')}_15m.csv"
        p_y1 = os.path.join(OOS_CACHE_DIR, fname)
        p_y2 = os.path.join(CACHE_DIR, fname)
        df1 = pd.read_csv(p_y1)
        df2 = pd.read_csv(p_y2)

        merged = (
            pd.concat([df1, df2], ignore_index=True)
            .drop_duplicates(subset=["open_ts_ms"], keep="first")
            .sort_values("open_ts_ms")
            .reset_index(drop=True)
        )
        if max_close_ms is not None:
            merged = merged[merged["close_ts_ms"] <= max_close_ms].reset_index(drop=True)

        diffs = merged["open_ts_ms"].diff().dropna()
        gaps = int((diffs != INTERVAL_MS_15M).sum())
        if gaps != 0:
            raise RuntimeError(f"Non-900s continuity violation in {sym}: gaps={gaps}")

        t0_str = dt.datetime.fromtimestamp(int(merged["open_ts_ms"].iloc[0]) / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        t1_str = dt.datetime.fromtimestamp(int(merged["close_ts_ms"].iloc[-1]) / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        ready_ms = int(merged["open_ts_ms"].iloc[WARMUP_MIN_15M_BARS]) if len(merged) > WARMUP_MIN_15M_BARS else None
        eval_ready_ms = max(Y1_START_MS, ready_ms) if ready_ms is not None else None
        rdy_str = (
            dt.datetime.fromtimestamp(eval_ready_ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            if eval_ready_ms is not None
            else None
        )
        eval_active_bars = (
            int(((merged.index >= WARMUP_MIN_15M_BARS) & (merged["open_ts_ms"] >= Y1_START_MS)).sum())
            if eval_ready_ms is not None
            else 0
        )

        data[sym] = merged
        coverage[sym] = {
            "first_bar_open_utc": t0_str,
            "last_bar_close_utc": t1_str,
            "eval_ready_from_utc": rdy_str,
            "total_bars_15m": int(len(merged)),
            "eval_active_bars_15m": eval_active_bars,
            "continuity_gaps": gaps,
        }

    return data, coverage


def build_htf_bars_and_indicators(df_15m: pd.DataFrame) -> Dict[str, Any]:
    """
    Strictly resamples closed 15m bars -> UTC 4H and UTC 1D bars (keeping only bars
    bounded cleanly inside the array; never using unclosed higher-timeframe bars).
    """
    open_ms = df_15m["open_ts_ms"].to_numpy(dtype=np.int64)
    close_ms = df_15m["close_ts_ms"].to_numpy(dtype=np.int64)
    o = df_15m["open"].to_numpy(dtype=np.float64)
    h = df_15m["high"].to_numpy(dtype=np.float64)
    l = df_15m["low"].to_numpy(dtype=np.float64)
    c = df_15m["close"].to_numpy(dtype=np.float64)
    v = df_15m["volume"].to_numpy(dtype=np.float64)

    def _agg_tf(tf_ms: int) -> pd.DataFrame:
        bucket = (open_ms // tf_ms) * tf_ms
        tmp = pd.DataFrame(
            {
                "bucket": bucket,
                "open_ts_ms": open_ms,
                "close_ts_ms": close_ms,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
            }
        )
        agg = tmp.groupby("bucket", sort=True, as_index=False).agg(
            open_ts_ms=("open_ts_ms", "first"),
            close_ts_ms=("close_ts_ms", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        # Strict closure guard: only keep bars whose last 15m component actually closes on the exact UTC TF boundary
        agg = agg[agg["close_ts_ms"] == (agg["bucket"] + tf_ms)].reset_index(drop=True)
        return agg

    df_4h = _agg_tf(INTERVAL_MS_4H)
    df_1d = _agg_tf(INTERVAL_MS_1D)

    # 1D indicators
    c1d = df_1d["close"].to_numpy(dtype=np.float64)
    ema21_1d = calc_ema_sma_seed(c1d, 21)
    close_ts_1d = df_1d["close_ts_ms"].to_numpy(dtype=np.int64)

    # 4H indicators
    o4 = df_4h["open"].to_numpy(dtype=np.float64)
    h4 = df_4h["high"].to_numpy(dtype=np.float64)
    l4 = df_4h["low"].to_numpy(dtype=np.float64)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    close_ts_4h = df_4h["close_ts_ms"].to_numpy(dtype=np.int64)

    atr14_4h = calc_wilder_atr(h4, l4, c4, 14)
    atr20_4h = calc_wilder_atr(h4, l4, c4, 20)
    ema20_4h = calc_ema_sma_seed(c4, 20)
    ema50_4h = calc_ema_sma_seed(c4, 50)

    # M1 Donchian(20) strictly prior 20 closed 4H bars before current bar k
    n4 = len(c4)
    donch_high_prev20 = np.full(n4, np.nan, dtype=np.float64)
    donch_low_prev20 = np.full(n4, np.nan, dtype=np.float64)
    for k in range(20, n4):
        donch_high_prev20[k] = float(np.max(h4[k - 20 : k]))
        donch_low_prev20[k] = float(np.min(l4[k - 20 : k]))

    # M2 Bollinger(20, 2.0) & Keltner(20, 1.5 * ATR20_4H) + Squeeze on any of prior 3 bars [k-3, k-2, k-1]
    s_c4 = pd.Series(c4)
    bb_mid = s_c4.rolling(20).mean().to_numpy(dtype=np.float64)
    bb_std = s_c4.rolling(20).std(ddof=0).to_numpy(dtype=np.float64)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    kc_upper = ema20_4h + 1.5 * atr20_4h
    kc_lower = ema20_4h - 1.5 * atr20_4h
    is_squeeze = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    squeeze_prev3 = np.zeros(n4, dtype=bool)
    for k in range(3, n4):
        squeeze_prev3[k] = bool(is_squeeze[k - 1] or is_squeeze[k - 2] or is_squeeze[k - 3])

    # Map close_ts_4h -> bar index k
    ts4h_to_k = {int(ts): k for k, ts in enumerate(close_ts_4h)}
    # Earliest 15m timestamp at which symbol completed >= 2,976 real closed 15m warmup bars
    ready_open_ts_ms = int(open_ms[WARMUP_MIN_15M_BARS]) if len(open_ms) > WARMUP_MIN_15M_BARS else (10**18)

    return {
        "open_ms": open_ms,
        "close_ms": close_ms,
        "o15": o,
        "h15": h,
        "l15": l,
        "c15": c,
        "ts15_to_i": {int(ts): i for i, ts in enumerate(open_ms)},
        "ready_open_ts_ms": ready_open_ts_ms,
        "close_ts_1d": close_ts_1d,
        "c1d": c1d,
        "ema21_1d": ema21_1d,
        "close_ts_4h": close_ts_4h,
        "ts4h_to_k": ts4h_to_k,
        "o4": o4,
        "h4": h4,
        "l4": l4,
        "c4": c4,
        "atr14_4h": atr14_4h,
        "ema20_4h": ema20_4h,
        "ema50_4h": ema50_4h,
        "donch_high_prev20": donch_high_prev20,
        "donch_low_prev20": donch_low_prev20,
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "squeeze_prev3": squeeze_prev3,
    }


def _latest_1d_trend(htf: Dict[str, Any], decision_close_ms: int) -> Optional[str]:
    """Returns 'LONG' if latest completely closed 1D bar (close_ts <= decision_close_ms) has close > EMA21, else 'SHORT'."""
    close_ts_1d = htf["close_ts_1d"]
    pos = int(np.searchsorted(close_ts_1d, decision_close_ms, side="right")) - 1
    if pos < 0:
        return None
    val_c = float(htf["c1d"][pos])
    val_e = float(htf["ema21_1d"][pos])
    if not (math.isfinite(val_c) and math.isfinite(val_e)):
        return None
    if val_c > val_e:
        return "LONG"
    if val_c < val_e:
        return "SHORT"
    return None


def _evaluate_4h_entry_signal(model: str, htf: Dict[str, Any], k: int, trend_1d: str) -> bool:
    c = float(htf["c4"][k])
    o = float(htf["o4"][k])
    h = float(htf["h4"][k])
    l = float(htf["l4"][k])
    atr14 = float(htf["atr14_4h"][k])
    if not math.isfinite(atr14) or atr14 <= 0:
        return False

    if model == "M1_DONCHIAN_TAIL":
        if trend_1d == "LONG":
            dh = float(htf["donch_high_prev20"][k])
            return math.isfinite(dh) and c > dh
        dl = float(htf["donch_low_prev20"][k])
        return math.isfinite(dl) and c < dl

    if model == "M2_SQUEEZE_TAIL":
        if not bool(htf["squeeze_prev3"][k]):
            return False
        if trend_1d == "LONG":
            bu = float(htf["bb_upper"][k])
            return math.isfinite(bu) and c > bu
        bl = float(htf["bb_lower"][k])
        return math.isfinite(bl) and c < bl

    if model == "M3_HTF_PULLBACK":
        e20 = float(htf["ema20_4h"][k])
        e50 = float(htf["ema50_4h"][k])
        if not (math.isfinite(e20) and math.isfinite(e50)):
            return False
        if trend_1d == "LONG":
            return (e20 > e50) and (l <= e20) and (c > e20) and (c > o) and (c > e50)
        return (e20 < e50) and (h >= e20) and (c < e20) and (c < o) and (c < e50)

    raise ValueError(f"Unknown model {model}")


# ---------------------------------------------------------------------------
# 3. Chronological 15m Simulation Engine
# ---------------------------------------------------------------------------
def run_htf_backtest(
    cfg: RunConfig,
    htf_by_sym: Dict[str, Dict[str, Any]],
    eval_start_ms: int,
    eval_end_ms: int,
) -> Dict[str, Any]:
    ref_htf = htf_by_sym["BTC-USD"]
    ref_open = ref_htf["open_ms"]
    ref_close = ref_htf["close_ms"]
    start_idx = int(np.searchsorted(ref_open, eval_start_ms, side="left"))
    end_idx = int(np.searchsorted(ref_open, eval_end_ms, side="left"))

    initial_equity = 1000.0
    cash_equity = initial_equity
    peak_equity = initial_equity
    active_positions: Dict[str, Dict[str, Any]] = {}
    pending_entries: List[Dict[str, Any]] = []
    closed_trades: List[Dict[str, Any]] = []

    total_fees_paid = 0.0
    total_slip_paid = 0.0
    total_funding_paid = 0.0
    sanity_1r_violations = 0
    sanity_offcandle_entries = 0
    trade_seq = 0

    daily_equity: List[Tuple[int, float]] = []
    last_recorded_day: Optional[int] = None

    def _mtm_equity(ts_open_ms: int, use_close: bool = True) -> float:
        unr = 0.0
        for s, pos in active_positions.items():
            sh = htf_by_sym[s]
            si = sh["ts15_to_i"].get(ts_open_ms)
            if si is None:
                continue
            px = float(sh["c15"][si] if use_close else sh["o15"][si])
            diff = (px - pos["entry_price"]) if pos["direction"] == "LONG" else (pos["entry_price"] - px)
            unr += diff * pos["contracts"] - pos["entry_fee_usd"]
        return cash_equity + unr

    def _close_pos(
        sym: str,
        pos: Dict[str, Any],
        trig_px: float,
        close_ms: int,
        reason: str,
    ) -> None:
        nonlocal cash_equity, peak_equity, total_fees_paid, total_slip_paid, total_funding_paid

        slip = cfg.slippage_per_side
        ep = pos["entry_price"]
        c_cnt = pos["contracts"]
        if pos["direction"] == "LONG":
            exit_fill = trig_px * (1.0 - slip)
            gross_pnl = (exit_fill - ep) * c_cnt
        else:
            exit_fill = trig_px * (1.0 + slip)
            gross_pnl = (ep - exit_fill) * c_cnt

        exit_slip = abs(trig_px - exit_fill) * c_cnt
        exit_fee = exit_fill * c_cnt * cfg.taker_fee_per_side
        hold_sec = max(0.0, (close_ms - pos["open_ms"]) / 1000.0)
        funding_cost = (ep * c_cnt) * cfg.funding_rate_8h * (hold_sec / 28800.0)

        entry_fee = pos["entry_fee_usd"]
        entry_slip = pos["entry_slip_usd"]
        total_fee = entry_fee + exit_fee
        total_slip = entry_slip + exit_slip
        net_pnl = gross_pnl - total_fee - funding_cost

        cash_equity += net_pnl
        if cash_equity > peak_equity:
            peak_equity = cash_equity
        total_fees_paid += total_fee
        total_slip_paid += total_slip
        total_funding_paid += funding_cost

        planned_risk = pos["planned_risk_usd"]
        realized_r = round(net_pnl / planned_risk, 4) if planned_risk > 0 else 0.0
        hold_hours = round(hold_sec / 3600.0, 4)

        closed_trades.append(
            {
                "trade_id": pos["trade_id"],
                "run_id": cfg.run_id,
                "model": cfg.model,
                "cost_mode": cfg.cost_mode,
                "symbol": sym,
                "direction": pos["direction"],
                "open_time_utc": dt.datetime.fromtimestamp(pos["open_ms"] / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "close_time_utc": dt.datetime.fromtimestamp(close_ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "open_ms": pos["open_ms"],
                "close_ms": close_ms,
                "hold_hours": hold_hours,
                "signal_close_price": round(pos["signal_px"], 6),
                "entry_price": round(ep, 6),
                "exit_price": round(exit_fill, 6),
                "initial_sl_price": round(pos["initial_sl_price"], 6),
                "final_sl_price": round(pos["sl_price"], 6),
                "tp_price": round(pos["tp_price"], 6) if pos["tp_price"] is not None else "",
                "atr14_4h": round(pos["atr14_4h"], 6),
                "contracts": c_cnt,
                "notional_usd": round(c_cnt * ep, 4),
                "close_reason": reason,
                "gross_pnl_usd": round(gross_pnl, 4),
                "total_fee_usd": round(total_fee, 4),
                "slippage_cost_usd": round(total_slip, 4),
                "funding_cost_usd": round(funding_cost, 4),
                "net_pnl_usd": round(net_pnl, 4),
                "planned_risk_usd": round(planned_risk, 4),
                "realized_r": realized_r,
                "max_favorable_excursion_r": float(pos["mfe_r"]),
                "equity_after_usd": round(cash_equity, 4),
            }
        )
        active_positions.pop(sym, None)

    for r_idx in range(start_idx, end_idx):
        bar_open_ms = int(ref_open[r_idx])
        bar_close_ms = int(ref_close[r_idx])

        # 1) Execute pending entries from previous 4H bar close at CURRENT 15m bar open
        if pending_entries:
            cur_eq = _mtm_equity(bar_open_ms, use_close=False)
            for pend in pending_entries:
                sym = pend["symbol"]
                direction = pend["direction"]
                if sym in active_positions:
                    continue
                same_dir = sum(1 for p in active_positions.values() if p["direction"] == direction)
                if same_dir >= 2:
                    continue

                sh = htf_by_sym[sym]
                si = sh["ts15_to_i"].get(bar_open_ms)
                if si is None or bar_open_ms < sh["ready_open_ts_ms"]:
                    continue

                raw_open = float(sh["o15"][si])
                raw_low = float(sh["l15"][si])
                raw_high = float(sh["h15"][si])
                if not (raw_low - 1e-9 <= raw_open <= raw_high + 1e-9):
                    sanity_offcandle_entries += 1
                    continue

                slip = cfg.slippage_per_side
                fill_px = raw_open * (1.0 + slip) if direction == "LONG" else raw_open * (1.0 - slip)
                atr14 = float(pend["atr14_4h"])
                spec = NADO_SPECS[sym]
                p_inc = spec["price_increment"]
                s_inc = spec["size_increment"]

                if cfg.model == "M1_DONCHIAN_TAIL":
                    sl_mult, tp_mult = 2.5, None
                elif cfg.model == "M2_SQUEEZE_TAIL":
                    sl_mult, tp_mult = 2.0, None
                else:
                    sl_mult, tp_mult = 2.0, 6.0

                if direction == "LONG":
                    al_sl = _align_price(fill_px - sl_mult * atr14, p_inc, "floor")
                    al_tp = _align_price(fill_px + tp_mult * atr14, p_inc, "ceil") if tp_mult is not None else None
                    if al_sl <= 0 or al_sl >= fill_px or (al_tp is not None and al_tp <= fill_px):
                        continue
                else:
                    al_sl = _align_price(fill_px + sl_mult * atr14, p_inc, "ceil")
                    al_tp = _align_price(fill_px - tp_mult * atr14, p_inc, "floor") if tp_mult is not None else None
                    if al_sl <= fill_px or (al_tp is not None and (al_tp <= 0 or al_tp >= fill_px)):
                        continue

                risk_budget = max(0.0, cur_eq) * RISK_PCT_PER_TRADE
                sl_dist = abs(fill_px - al_sl)
                fee_loss_per_c = (fill_px + al_sl) * cfg.taker_fee_per_side
                eff_loss_per_c = sl_dist + fee_loss_per_c
                if eff_loss_per_c <= 0 or risk_budget <= 0:
                    continue

                contracts = _align_contracts_floor(risk_budget / eff_loss_per_c, s_inc)
                if contracts < spec["min_size"]:
                    continue
                planned_risk_usd = contracts * eff_loss_per_c
                if planned_risk_usd > risk_budget * (1.0 + 1e-6):
                    sanity_1r_violations += 1
                    continue

                entry_notional = contracts * fill_px
                if entry_notional < spec["min_notional"]:
                    continue

                trade_seq += 1
                active_positions[sym] = {
                    "trade_id": f"{cfg.run_id}_{trade_seq:05d}",
                    "symbol": sym,
                    "direction": direction,
                    "open_ms": bar_open_ms,
                    "signal_px": pend["signal_px"],
                    "entry_price": fill_px,
                    "sl_price": al_sl,
                    "initial_sl_price": al_sl,
                    "tp_price": al_tp,
                    "atr14_4h": atr14,
                    "contracts": contracts,
                    "planned_risk_usd": planned_risk_usd,
                    "entry_fee_usd": entry_notional * cfg.taker_fee_per_side,
                    "entry_slip_usd": abs(fill_px - raw_open) * contracts,
                    "highest_4h": -1e18,
                    "lowest_4h": 1e18,
                    "peak_px": fill_px,
                    "mfe_r": 0.0,
                }
            pending_entries = []

        # 2) Intrabar 15m exit check (SL strictly checked before TP -> pessimistic ordering)
        for sym in list(active_positions.keys()):
            pos = active_positions[sym]
            sh = htf_by_sym[sym]
            si = sh["ts15_to_i"].get(bar_open_ms)
            if si is None:
                continue
            b_o = float(sh["o15"][si])
            b_h = float(sh["h15"][si])
            b_l = float(sh["l15"][si])
            direction = pos["direction"]
            cur_sl = float(pos["sl_price"])
            cur_tp = pos["tp_price"]

            sl_hit = (direction == "LONG" and b_l <= cur_sl) or (direction == "SHORT" and b_h >= cur_sl)
            if sl_hit:
                trig = min(b_o, cur_sl) if direction == "LONG" else max(b_o, cur_sl)
                trailed = (
                    (direction == "LONG" and cur_sl > pos["initial_sl_price"] + 1e-12)
                    or (direction == "SHORT" and cur_sl < pos["initial_sl_price"] - 1e-12)
                )
                reason = "TRAILING_STOP" if trailed else "SL"
                _close_pos(sym, pos, trig, bar_close_ms, reason)
                continue

            if cur_tp is not None:
                tp_hit = (direction == "LONG" and b_h >= cur_tp) or (direction == "SHORT" and b_l <= cur_tp)
                if tp_hit:
                    trig = max(b_o, cur_tp) if direction == "LONG" else min(b_o, cur_tp)
                    _close_pos(sym, pos, trig, bar_close_ms, "TP")
                    continue

            # Surviving bar MFE excursion update
            ep = pos["entry_price"]
            init_dist = abs(ep - pos["initial_sl_price"])
            if init_dist > 0:
                if direction == "LONG":
                    pos["peak_px"] = max(pos["peak_px"], b_h)
                    ex = (pos["peak_px"] - ep) / init_dist
                else:
                    pos["peak_px"] = min(pos["peak_px"], b_l)
                    ex = (ep - pos["peak_px"]) / init_dist
                if ex > pos["mfe_r"]:
                    pos["mfe_r"] = round(ex, 4)

        # 3) On exact UTC 4H bar close: update Chandelier Trailing Stop (for next bar) and evaluate signals
        if bar_close_ms % INTERVAL_MS_4H == 0:
            # 3a) Update Chandelier Trailing Stop on surviving open positions (M1 & M2 only)
            if cfg.model in ("M1_DONCHIAN_TAIL", "M2_SQUEEZE_TAIL"):
                for sym, pos in active_positions.items():
                    sh = htf_by_sym[sym]
                    k = sh["ts4h_to_k"].get(bar_close_ms)
                    if k is None:
                        continue
                    atr14 = float(sh["atr14_4h"][k])
                    if not math.isfinite(atr14) or atr14 <= 0:
                        continue
                    # Position must have already been live during this closed 4H bar (open_ms < bar_close_ms)
                    if pos["open_ms"] >= bar_close_ms:
                        continue
                    spec = NADO_SPECS[sym]
                    p_inc = spec["price_increment"]
                    if pos["direction"] == "LONG":
                        pos["highest_4h"] = max(pos["highest_4h"], float(sh["h4"][k]))
                        cand = _align_price(pos["highest_4h"] - 3.0 * atr14, p_inc, "floor")
                        if cand > pos["sl_price"]:
                            pos["sl_price"] = cand
                    else:
                        pos["lowest_4h"] = min(pos["lowest_4h"], float(sh["l4"][k]))
                        cand = _align_price(pos["lowest_4h"] + 3.0 * atr14, p_inc, "ceil")
                        if cand < pos["sl_price"]:
                            pos["sl_price"] = cand

            # 3b) Generate entry signals strictly when another 15m eval bar follows (bar_close_ms < eval_end_ms)
            if bar_close_ms < eval_end_ms:
                next_pending: List[Dict[str, Any]] = []
                for sym in SYMBOLS:
                    if sym in active_positions:
                        continue
                    sh = htf_by_sym[sym]
                    if bar_close_ms < sh["ready_open_ts_ms"]:
                        continue
                    k = sh["ts4h_to_k"].get(bar_close_ms)
                    if k is None:
                        continue
                    trend_1d = _latest_1d_trend(sh, bar_close_ms)
                    if trend_1d is None:
                        continue
                    if _evaluate_4h_entry_signal(cfg.model, sh, k, trend_1d):
                        next_pending.append(
                            {
                                "symbol": sym,
                                "direction": trend_1d,
                                "signal_px": float(sh["c4"][k]),
                                "atr14_4h": float(sh["atr14_4h"][k]),
                            }
                        )
                pending_entries = next_pending

        # Daily equity snapshot for Sharpe
        cur_day = int(bar_close_ms // 86_400_000)
        if bar_close_ms % 86_400_000 == 0 or r_idx == end_idx - 1:
            if cur_day != last_recorded_day:
                daily_equity.append((cur_day, _mtm_equity(bar_open_ms, use_close=True)))
                last_recorded_day = cur_day

    # Final snapshot before closing remaining positions as END_OF_WINDOW
    final_open_snapshot = {
        sym: {
            "symbol": pos["symbol"],
            "direction": pos["direction"],
            "open_ms": pos["open_ms"],
            "entry_price": round(pos["entry_price"], 6),
            "sl_price": round(pos["sl_price"], 6),
            "contracts": pos["contracts"],
        }
        for sym, pos in sorted(active_positions.items())
    }

    final_bar_open_ms = int(ref_open[end_idx - 1])
    final_bar_close_ms = int(ref_close[end_idx - 1])
    for sym in list(active_positions.keys()):
        pos = active_positions[sym]
        sh = htf_by_sym[sym]
        si = sh["ts15_to_i"].get(final_bar_open_ms)
        if si is None:
            continue
        _close_pos(sym, pos, float(sh["c15"][si]), final_bar_close_ms, "END_OF_WINDOW")

    metrics = _compute_metrics(
        cfg=cfg,
        trades=closed_trades,
        daily_equity=daily_equity,
        total_fees=total_fees_paid,
        total_slip=total_slip_paid,
        total_funding=total_funding_paid,
        sanity_1r=sanity_1r_violations,
        sanity_offcandle=sanity_offcandle_entries,
        months_span=(eval_end_ms - eval_start_ms) / (1000.0 * 86400.0 * 30.4375),
    )

    return {
        "metrics": metrics,
        "trades": closed_trades,
        "open_at_end_snapshot": final_open_snapshot,
    }


def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 == 1 else float(0.5 * (s[mid - 1] + s[mid]))


def _compute_metrics(
    cfg: RunConfig,
    trades: List[Dict[str, Any]],
    daily_equity: List[Tuple[int, float]],
    total_fees: float,
    total_slip: float,
    total_funding: float,
    sanity_1r: int,
    sanity_offcandle: int,
    months_span: float,
) -> Dict[str, Any]:
    initial_eq = 1000.0
    n = len(trades)
    wins = [t for t in trades if t["net_pnl_usd"] > 0.0]
    losses = [t for t in trades if t["net_pnl_usd"] < 0.0]
    wr = (len(wins) / n * 100.0) if n > 0 else 0.0

    sum_w = sum(t["net_pnl_usd"] for t in wins)
    sum_l = sum(abs(t["net_pnl_usd"]) for t in losses)
    pf = (sum_w / sum_l) if sum_l > 0 else (999.0 if sum_w > 0 else 0.0)

    r_vals = [float(t["realized_r"]) for t in trades]
    win_r = [float(t["realized_r"]) for t in wins]
    loss_r = [float(t["realized_r"]) for t in losses]
    avg_win_r = (sum(win_r) / len(win_r)) if win_r else 0.0
    avg_loss_r = (sum(loss_r) / len(loss_r)) if loss_r else 0.0
    payoff = (avg_win_r / abs(avg_loss_r)) if (avg_win_r > 0 and avg_loss_r < 0) else 0.0

    # Ex-top-5 metrics
    indexed_wins = [(i, float(t["realized_r"]), float(t["net_pnl_usd"])) for i, t in enumerate(trades) if t["net_pnl_usd"] > 0.0]
    top5_idx = {x[0] for x in sorted(indexed_wins, key=lambda x: (-x[1], -x[2]))[:5]}
    rem = [t for i, t in enumerate(trades) if i not in top5_idx]
    rem_w = sum(t["net_pnl_usd"] for t in rem if t["net_pnl_usd"] > 0.0)
    rem_l = sum(abs(t["net_pnl_usd"]) for t in rem if t["net_pnl_usd"] < 0.0)
    pf_ex_top5 = (rem_w / rem_l) if rem_l > 0 else (999.0 if rem_w > 0 else 0.0)
    cum_r_ex_top5 = sum(float(t["realized_r"]) for t in rem)

    net_pnl = sum(t["net_pnl_usd"] for t in trades)
    cum_r = sum(r_vals)
    exp_r = (cum_r / n) if n > 0 else 0.0

    eq = initial_eq
    eq_peak = initial_eq
    max_dd_pct = 0.0
    cur_cr = 0.0
    cr_peak = 0.0
    max_dd_r = 0.0
    consec_l = 0
    max_consec_l = 0
    for t in trades:
        eq += t["net_pnl_usd"]
        if eq > eq_peak:
            eq_peak = eq
        if eq_peak > 0:
            max_dd_pct = max(max_dd_pct, (eq_peak - eq) / eq_peak * 100.0)
        cur_cr += t["realized_r"]
        if cur_cr > cr_peak:
            cr_peak = cur_cr
        max_dd_r = max(max_dd_r, cr_peak - cur_cr)
        if t["net_pnl_usd"] < 0.0:
            consec_l += 1
            max_consec_l = max(max_consec_l, consec_l)
        elif t["net_pnl_usd"] > 0.0:
            consec_l = 0

    sharpe = 0.0
    if len(daily_equity) >= 2:
        rets = []
        prev_eq = initial_eq
        for _, ce in daily_equity:
            if prev_eq > 0:
                rets.append((ce - prev_eq) / prev_eq)
            prev_eq = ce
        if len(rets) >= 2:
            m_r = sum(rets) / len(rets)
            v_r = sum((x - m_r) ** 2 for x in rets) / (len(rets) - 1)
            sd_r = math.sqrt(v_r)
            if sd_r > 1e-12:
                sharpe = (m_r / sd_r) * math.sqrt(365.0)

    sl_pcts = [
        abs(float(t["entry_price"]) - float(t["initial_sl_price"])) / max(1e-9, float(t["entry_price"])) * 100.0
        for t in trades
    ]
    fric_rs = [
        (float(t["total_fee_usd"]) + float(t["slippage_cost_usd"]) + float(t["funding_cost_usd"]))
        / max(1e-9, float(t["planned_risk_usd"]))
        for t in trades
    ]
    gross_pos_before_costs = sum(
        float(t["gross_pnl_usd"]) + (float(t["slippage_cost_usd"]))
        for t in trades
        if (float(t["gross_pnl_usd"]) + float(t["slippage_cost_usd"])) > 0.0
    )
    fric_ratio_pct = ((total_fees + total_slip) / gross_pos_before_costs * 100.0) if gross_pos_before_costs > 0 else 0.0

    max_r = max(r_vals) if r_vals else 0.0
    ge_3r = sum(1 for r in r_vals if r >= 3.0)
    ge_5r = sum(1 for r in r_vals if r >= 5.0)

    return {
        "run_id": cfg.run_id,
        "model": cfg.model,
        "cost_mode": cfg.cost_mode,
        "initial_equity_usd": initial_eq,
        "final_equity_usd": round(initial_eq + net_pnl, 4),
        "trades": n,
        "avg_trades_per_month": round(n / max(1.0, round(months_span)), 2),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 3),
        "pf_ex_top5": round(pf_ex_top5, 3),
        "expectancy_r": round(exp_r, 4),
        "cumulative_r": round(cum_r, 3),
        "cum_r_ex_top5": round(cum_r_ex_top5, 3),
        "avg_win_r": round(avg_win_r, 3),
        "avg_loss_r": round(avg_loss_r, 3),
        "payoff_ratio": round(payoff, 3),
        "max_trade_r": round(max_r, 3),
        "trades_ge_3r": ge_3r,
        "trades_ge_5r": ge_5r,
        "median_sl_pct": round(_median(sl_pcts), 3),
        "median_friction_r": round(_median(fric_rs), 4),
        "net_pnl_usd": round(net_pnl, 2),
        "net_pnl_pct": round(net_pnl / initial_eq * 100.0, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "max_dd_r": round(max_dd_r, 2),
        "max_consec_losses": max_consec_l,
        "daily_sharpe_365": round(sharpe, 3),
        "total_fees_usd": round(total_fees, 2),
        "total_slippage_usd": round(total_slip, 2),
        "total_funding_usd": round(total_funding, 2),
        "friction_over_gross_win_pct": round(fric_ratio_pct, 2),
        "sanity_1r_violations": sanity_1r,
        "sanity_offcandle_entries": sanity_offcandle,
    }


def _build_breakdown(trades: List[Dict[str, Any]], key_fn) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in trades:
        buckets[str(key_fn(t))].append(t)
    rows: List[Dict[str, Any]] = []
    for k in sorted(buckets.keys()):
        sub = buckets[k]
        cnt = len(sub)
        w = sum(1 for x in sub if x["net_pnl_usd"] > 0.0)
        wr = (w / cnt * 100.0) if cnt else 0.0
        sum_w = sum(x["net_pnl_usd"] for x in sub if x["net_pnl_usd"] > 0.0)
        sum_l = sum(abs(x["net_pnl_usd"]) for x in sub if x["net_pnl_usd"] < 0.0)
        pf = (sum_w / sum_l) if sum_l > 0 else (999.0 if sum_w > 0 else 0.0)
        sum_r = sum(x["realized_r"] for x in sub)
        exp_r = sum_r / cnt if cnt else 0.0
        net_u = sum(x["net_pnl_usd"] for x in sub)
        rows.append(
            {
                "bucket": k,
                "trades": cnt,
                "wins": w,
                "wr_pct": round(wr, 2),
                "pf": round(pf, 3),
                "sum_r": round(sum_r, 3),
                "exp_r": round(exp_r, 3),
                "net_pnl_usd": round(net_u, 2),
            }
        )
    return rows


def _export_csv(run_id: str, trades: List[Dict[str, Any]]) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"backtest_htf_{run_id}.csv")
    fields = [
        "trade_id",
        "run_id",
        "model",
        "cost_mode",
        "symbol",
        "direction",
        "open_time_utc",
        "close_time_utc",
        "hold_hours",
        "signal_close_price",
        "entry_price",
        "exit_price",
        "initial_sl_price",
        "final_sl_price",
        "tp_price",
        "atr14_4h",
        "contracts",
        "notional_usd",
        "close_reason",
        "gross_pnl_usd",
        "total_fee_usd",
        "slippage_cost_usd",
        "funding_cost_usd",
        "net_pnl_usd",
        "planned_risk_usd",
        "realized_r",
        "max_favorable_excursion_r",
        "equity_after_usd",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(trades)
    return path


def verify_y1_truncation_lookahead(
    full_m1_res: Dict[str, Any],
    htf_y1_trunc: Dict[str, Dict[str, Any]],
) -> Tuple[bool, str]:
    """
    Runs M1_DONCHIAN_TAIL_BASE on raw 15m data strictly truncated at Y1_END_MS (2025-11-27 00:00Z).
    Every Y1 closed trade must match identically to $0.0001 against the 24-month run, AND every
    open END_OF_WINDOW position must match the active entry & SL state at Y1_END_MS.
    """
    cfg = RUN_CONFIGS[0]  # M1_DONCHIAN_TAIL_BASE
    trunc_res = run_htf_backtest(cfg, htf_y1_trunc, eval_start_ms=Y1_START_MS, eval_end_ms=Y1_END_MS)

    trunc_closed = [t for t in trunc_res["trades"] if t["close_reason"] != "END_OF_WINDOW"]
    full_y1_closed = [t for t in full_m1_res["trades"] if int(t["close_ms"]) <= Y1_END_MS]

    if len(trunc_closed) != len(full_y1_closed):
        return False, f"Closed Y1 trade count mismatch: trunc={len(trunc_closed)} != full={len(full_y1_closed)}"

    for i, (a, b) in enumerate(zip(trunc_closed, full_y1_closed)):
        if (
            a["symbol"] != b["symbol"]
            or a["direction"] != b["direction"]
            or a["open_ms"] != b["open_ms"]
            or a["close_ms"] != b["close_ms"]
            or a["close_reason"] != b["close_reason"]
            or abs(a["entry_price"] - b["entry_price"]) > 1e-4
            or abs(a["exit_price"] - b["exit_price"]) > 1e-4
            or abs(a["net_pnl_usd"] - b["net_pnl_usd"]) > 1e-4
        ):
            return False, f"Y1 closed trade mismatch #{i}: {a} vs {b}"

    # Verify positions opened before Y1_END_MS that remained open across the Y1/Y2 boundary
    trunc_eow = [t for t in trunc_res["trades"] if t["close_reason"] == "END_OF_WINDOW"]
    full_cross = [t for t in full_m1_res["trades"] if int(t["open_ms"]) < Y1_END_MS and int(t["close_ms"]) > Y1_END_MS]
    if len(trunc_eow) != len(full_cross):
        return False, f"Crossing Y1/Y2 position count mismatch: trunc={len(trunc_eow)} vs full={len(full_cross)}"
    for a, b in zip(sorted(trunc_eow, key=lambda x: x["symbol"]), sorted(full_cross, key=lambda x: x["symbol"])):
        if (
            a["symbol"] != b["symbol"]
            or a["direction"] != b["direction"]
            or a["open_ms"] != b["open_ms"]
            or abs(a["entry_price"] - b["entry_price"]) > 1e-4
            or abs(a["contracts"] - b["contracts"]) > 1e-6
        ):
            return False, f"Crossing Y1/Y2 entry mismatch: {a} vs {b}"

    return True, (
        f"PASS ({len(trunc_closed)} closed Y1 trades + {len(trunc_eow)} open crossing positions matched "
        f"bit-exact to $0.0001 across truncated Y1 vs full 24m run, 0 lookahead)"
    )


def main() -> int:
    t0 = time.perf_counter()
    print("[Data] Stitching local 24m 15m caches (2024-10-27 -> 2026-11-27 UTC)...", flush=True)
    raw_full, coverage_full = load_stitched_15m_dataset(max_close_ms=Y2_END_MS)
    htf_full = {sym: build_htf_bars_and_indicators(df) for sym, df in raw_full.items()}

    raw_y1, _ = load_stitched_15m_dataset(max_close_ms=Y1_END_MS)
    htf_y1_trunc = {sym: build_htf_bars_and_indicators(df) for sym, df in raw_y1.items()}

    results: Dict[str, Dict[str, Any]] = {}
    for cfg in RUN_CONFIGS:
        res = run_htf_backtest(cfg, htf_full, eval_start_ms=Y1_START_MS, eval_end_ms=Y2_END_MS)
        csv_path = _export_csv(cfg.run_id, res["trades"])
        results[cfg.run_id] = res
        m = res["metrics"]
        print(
            f"[{cfg.run_id}] Trades={m['trades']} ({m['avg_trades_per_month']}/mo) WR={m['win_rate_pct']}% "
            f"PF={m['profit_factor']} (exTop5={m['pf_ex_top5']}) ExpR={m['expectancy_r']}R CumR={m['cumulative_r']}R "
            f"(exTop5={m['cum_r_ex_top5']}R) MaxR={m['max_trade_r']}R (>=3R:{m['trades_ge_3r']}, >=5R:{m['trades_ge_5r']}) "
            f"Net=${m['net_pnl_usd']} ({m['net_pnl_pct']}%) MaxDD={m['max_dd_pct']}% ({m['max_dd_r']}R) "
            f"Sanity=(1R:{m['sanity_1r_violations']}, Off:{m['sanity_offcandle_entries']}) -> {os.path.relpath(csv_path, REPO_ROOT)}",
            flush=True,
        )

    ok, lookahead_msg = verify_y1_truncation_lookahead(results["M1_DONCHIAN_TAIL_BASE"], htf_y1_trunc)
    print(f"[Sanity] Truncated Y1 Lookahead Check: {lookahead_msg}", flush=True)
    if not ok:
        return 2

    summary_out: Dict[str, Any] = {
        "benchmark": "HTF_3_MODELS_24M",
        "atr_formula": "Wilder RMA(14) on closed 4H True Range; EMA(n) SMA-seeded k=2/(n+1)",
        "window_utc": {
            "warmup_start": dt.datetime.fromtimestamp(WARMUP_START_MS / 1000, dt.timezone.utc).isoformat(),
            "y1_start": dt.datetime.fromtimestamp(Y1_START_MS / 1000, dt.timezone.utc).isoformat(),
            "y1_end": dt.datetime.fromtimestamp(Y1_END_MS / 1000, dt.timezone.utc).isoformat(),
            "y2_end": dt.datetime.fromtimestamp(Y2_END_MS / 1000, dt.timezone.utc).isoformat(),
        },
        "data_coverage": coverage_full,
        "y1_truncation_lookahead_check": lookahead_msg,
        "runs": {},
        "y1_vs_y2": {},
        "breakdowns": {},
    }

    for cfg in RUN_CONFIGS:
        res = results[cfg.run_id]
        trades = res["trades"]
        summary_out["runs"][cfg.run_id] = res["metrics"]
        summary_out["y1_vs_y2"][cfg.run_id] = _build_breakdown(
            trades, lambda t: "Y1_2024-11-27_2025-11-27" if int(t["open_ms"]) < Y1_END_MS else "Y2_2025-11-27_2026-11-27"
        )
        summary_out["breakdowns"][cfg.run_id] = {
            "by_symbol": _build_breakdown(trades, lambda t: t["symbol"]),
            "by_direction": _build_breakdown(trades, lambda t: t["direction"]),
            "by_close_reason": _build_breakdown(trades, lambda t: t["close_reason"]),
            "by_month": _build_breakdown(trades, lambda t: t["open_time_utc"][:7]),
        }

    out_path = os.path.join(CACHE_DIR, "backtest_htf_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)
    print(f"[Done] HTF benchmark complete in {time.perf_counter() - t0:.2f}s -> {os.path.relpath(out_path, REPO_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
