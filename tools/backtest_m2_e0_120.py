#!/usr/bin/env python3
"""
Lightweight Offline 36-Month Simulation ($120 Nado Realism) on Pure E0 Core:
  - Model: M2_SQUEEZE_TAIL (1-to-1 copy from tools/backtest_htf_bench.py & tools/backtest_m2_expanded.py)
  - Basket: Strictly E0 (BTC-USD, ETH-USD, SOL-USD, ZEC-USD, HYPE-USD), cap 2/2, max 1 pos/coin.
  - Data source: Reads ONLY cached local CSVs in data/backtest_cache/expanded_36m/ (zero network calls).
  - Output: Saves ONLY data/backtest_cache/backtest_m2_e0_120_summary.json.
"""

from __future__ import annotations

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
EXPANDED_CACHE_DIR = os.path.join(CACHE_DIR, "expanded_36m")

INTERVAL_MS_15M = 900_000
INTERVAL_MS_4H = 14_400_000
INTERVAL_MS_1D = 86_400_000
WARMUP_MIN_15M_BARS = 2976  # 31 real closed 15m days before trade eligibility

E0_SYMBOLS: List[str] = ["BTC-USD", "ETH-USD", "SOL-USD", "ZEC-USD", "HYPE-USD"]

NADO_E0_SPECS: Dict[str, Dict[str, float]] = {
    "BTC-USD": {"size_increment": 0.00005, "price_increment": 1.0, "min_size": 0.00005, "min_notional": 100.0},
    "ETH-USD": {"size_increment": 0.001, "price_increment": 0.01, "min_size": 0.001, "min_notional": 100.0},
    "SOL-USD": {"size_increment": 0.1, "price_increment": 0.001, "min_size": 0.1, "min_notional": 100.0},
    "ZEC-USD": {"size_increment": 0.01, "price_increment": 0.01, "min_size": 0.01, "min_notional": 100.0},
    "HYPE-USD": {"size_increment": 0.1, "price_increment": 0.001, "min_size": 0.1, "min_notional": 100.0},
}

WARMUP_36M_START_MS = int(dt.datetime(2023, 10, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
Y0_START_MS = int(dt.datetime(2023, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
Y1_START_MS = int(dt.datetime(2024, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
Y1_END_MS = int(dt.datetime(2025, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
Y2_END_MS = int(dt.datetime(2026, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)

TAKER_FEE_PER_SIDE = 0.00035  # 0.07% round-trip
FUNDING_RATE_8H = 0.0001      # 0.01% per 8h held
NATIVE_SL_MIN_NOTIONAL_USD = 101.0
HYBRID_TIER_B_MIN_NOTIONAL_USD = 45.0
NADO_MIN_FEE_NOTIONAL_USD = 100.0
DIR_CAP = 2


def _build_36_monthly_boundaries_ms() -> List[Tuple[str, int, int]]:
    bounds: List[Tuple[str, int, int]] = []
    yr, mo = 2023, 11
    for _ in range(36):
        cur = dt.datetime(yr, mo, 27, 0, 0, tzinfo=dt.timezone.utc)
        nyr, nmo = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
        nxt = dt.datetime(nyr, nmo, 27, 0, 0, tzinfo=dt.timezone.utc)
        bounds.append((cur.strftime("%Y-%m"), int(cur.timestamp() * 1000), int(nxt.timestamp() * 1000)))
        yr, mo = nyr, nmo
    return bounds


MONTHLY_36_BOUNDS = _build_36_monthly_boundaries_ms()


@dataclass(frozen=True)
class E0Config:
    run_id: str
    label: str
    cost_mode: str              # "BASE" | "2X_SLIP"
    slippage_per_side: float
    initial_equity: float
    risk_pct: float
    account_mode: str           # "STANDARD" | "NADO_120_HYBRID" | "NADO_120_NATIVE_ONLY"
    taker_fee_per_side: float = TAKER_FEE_PER_SIDE
    funding_rate_8h: float = FUNDING_RATE_8H


# ---------------------------------------------------------------------------
# 1. Local CSV Loader & 1-to-1 Causal Indicator Builder
# ---------------------------------------------------------------------------
def _calc_ema_sma_seed(values: np.ndarray, period: int) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    if len(values) < period:
        return out
    alpha = 2.0 / (period + 1.0)
    out[period - 1] = float(np.mean(values[:period]))
    for i in range(period, len(values)):
        out[i] = float(values[i]) * alpha + out[i - 1] * (1.0 - alpha)
    return out


def _calc_wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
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


def load_local_e0_htf_states() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    htf_by_sym: Dict[str, Dict[str, Any]] = {}
    coverage: Dict[str, Any] = {}

    for sym in E0_SYMBOLS:
        csv_path = os.path.join(EXPANDED_CACHE_DIR, f"{sym.replace('-', '_')}_15m.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing cached CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        df = df[(df["open_ts_ms"] >= WARMUP_36M_START_MS) & (df["close_ts_ms"] <= Y2_END_MS)].reset_index(drop=True)
        diffs = df["open_ts_ms"].diff().dropna()
        gaps = int((diffs != INTERVAL_MS_15M).sum())
        if gaps != 0:
            raise RuntimeError(f"Continuity gap in {sym}: gaps={gaps}")

        open_ms = df["open_ts_ms"].to_numpy(dtype=np.int64)
        close_ms = df["close_ts_ms"].to_numpy(dtype=np.int64)
        o = df["open"].to_numpy(dtype=np.float64)
        h = df["high"].to_numpy(dtype=np.float64)
        l = df["low"].to_numpy(dtype=np.float64)
        c = df["close"].to_numpy(dtype=np.float64)
        v = df["volume"].to_numpy(dtype=np.float64)

        def _agg_tf(tf_ms: int) -> pd.DataFrame:
            bucket = (open_ms // tf_ms) * tf_ms
            tmp = pd.DataFrame(
                {"bucket": bucket, "open_ts_ms": open_ms, "close_ts_ms": close_ms,
                 "open": o, "high": h, "low": l, "close": c, "volume": v}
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
            return agg[agg["close_ts_ms"] == (agg["bucket"] + tf_ms)].reset_index(drop=True)

        df_4h = _agg_tf(INTERVAL_MS_4H)
        df_1d = _agg_tf(INTERVAL_MS_1D)

        c1d = df_1d["close"].to_numpy(dtype=np.float64)
        ema21_1d = _calc_ema_sma_seed(c1d, 21)
        close_ts_1d = df_1d["close_ts_ms"].to_numpy(dtype=np.int64)

        h4 = df_4h["high"].to_numpy(dtype=np.float64)
        l4 = df_4h["low"].to_numpy(dtype=np.float64)
        c4 = df_4h["close"].to_numpy(dtype=np.float64)
        close_ts_4h = df_4h["close_ts_ms"].to_numpy(dtype=np.int64)

        atr14_4h = _calc_wilder_atr(h4, l4, c4, 14)
        atr20_4h = _calc_wilder_atr(h4, l4, c4, 20)
        ema20_4h = _calc_ema_sma_seed(c4, 20)

        n4 = len(c4)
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

        ts4h_to_k = {int(ts): k for k, ts in enumerate(close_ts_4h)}
        ready_open_ts_ms = int(open_ms[WARMUP_MIN_15M_BARS]) if len(open_ms) > WARMUP_MIN_15M_BARS else (10**18)

        sig_by_4h_close: Dict[int, Tuple[str, float, float]] = {}
        for k in range(n4):
            ts_c4 = int(close_ts_4h[k])
            if ts_c4 < ready_open_ts_ms:
                continue
            atr14 = float(atr14_4h[k])
            if not (math.isfinite(atr14) and atr14 > 0.0):
                continue
            if not bool(squeeze_prev3[k]):
                continue
            pos = int(np.searchsorted(close_ts_1d, ts_c4, side="right")) - 1
            if pos < 0:
                continue
            val_c = float(c1d[pos])
            val_e = float(ema21_1d[pos])
            if not (math.isfinite(val_c) and math.isfinite(val_e)):
                continue
            if val_c > val_e:
                bu = float(bb_upper[k])
                if math.isfinite(bu) and float(c4[k]) > bu:
                    sig_by_4h_close[ts_c4] = ("LONG", float(c4[k]), atr14)
            elif val_c < val_e:
                bl = float(bb_lower[k])
                if math.isfinite(bl) and float(c4[k]) < bl:
                    sig_by_4h_close[ts_c4] = ("SHORT", float(c4[k]), atr14)

        htf_by_sym[sym] = {
            "first_open_ms": int(open_ms[0]),
            "n15": len(open_ms),
            "open_ms": open_ms,
            "close_ms": close_ms,
            "o15": o,
            "h15": h,
            "l15": l,
            "c15": c,
            "ready_open_ts_ms": ready_open_ts_ms,
            "ts4h_to_k": ts4h_to_k,
            "h4": h4,
            "l4": l4,
            "atr14_4h": atr14_4h,
            "sig_by_4h_close": sig_by_4h_close,
        }
        coverage[sym] = {
            "first_bar_open_utc": dt.datetime.fromtimestamp(int(open_ms[0]) / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "eval_ready_from_utc": dt.datetime.fromtimestamp(max(Y0_START_MS, ready_open_ts_ms) / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "last_bar_close_utc": dt.datetime.fromtimestamp(int(close_ms[-1]) / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "total_bars_15m": int(len(open_ms)),
            "continuity_gaps": gaps,
        }

    return htf_by_sym, coverage


def _idx15(sh: Dict[str, Any], ts_open_ms: int) -> Optional[int]:
    offset = ts_open_ms - sh["first_open_ms"]
    if offset < 0:
        return None
    i = offset // INTERVAL_MS_15M
    return i if i < sh["n15"] else None


# ---------------------------------------------------------------------------
# 2. Sizing Modes (Standard $1000 Parity, Hybrid >=$45, Native-Only >=$101)
# ---------------------------------------------------------------------------
def _size_order(
    account_mode: str,
    risk_budget: float,
    fill_px: float,
    al_sl: float,
    spec: Dict[str, float],
    fee_per_side: float,
) -> Tuple[Optional[Tuple[float, float, str]], str]:
    sl_dist = abs(fill_px - al_sl)
    if sl_dist <= 0 or risk_budget <= 0:
        return None, "SKIP_INVALID"

    s_inc = float(spec["size_increment"])
    min_sz = float(spec["min_size"])

    if account_mode == "STANDARD":
        eff_loss = sl_dist + (fill_px + al_sl) * fee_per_side
        contracts = _align_contracts_floor(risk_budget / eff_loss, s_inc)
        if contracts < min_sz:
            return None, "SKIP_SIZE_INC"
        planned_risk = contracts * eff_loss
        if planned_risk > risk_budget * (1.0 + 1e-6):
            return None, "SKIP_1R_GUARD"
        notional = contracts * fill_px
        if notional < spec["min_notional"]:
            return None, "SKIP_MIN_NOTIONAL"
        tier = "TIER_A_NATIVE" if notional >= NATIVE_SL_MIN_NOTIONAL_USD else "TIER_B_STD"
        return (contracts, planned_risk, tier), "OK"

    # Real Nado $120 fee physics: max(notional, 100.0) per side
    def _calc_nado_risk(c_val: float) -> float:
        ent_fn = max(c_val * fill_px, NADO_MIN_FEE_NOTIONAL_USD)
        sl_fn = max(c_val * al_sl, NADO_MIN_FEE_NOTIONAL_USD)
        return c_val * sl_dist + (ent_fn + sl_fn) * fee_per_side

    eff_prop = sl_dist + (fill_px + al_sl) * fee_per_side
    c_prop = _align_contracts_floor(risk_budget / eff_prop, s_inc)
    while c_prop > 0 and _calc_nado_risk(c_prop) > risk_budget * (1.0 + 1e-6):
        c_prop = round(c_prop - s_inc, 8)

    prop_notional = c_prop * fill_px
    if prop_notional >= NATIVE_SL_MIN_NOTIONAL_USD and c_prop >= min_sz:
        pr = _calc_nado_risk(c_prop)
        if pr <= risk_budget * (1.0 + 1e-6):
            return (c_prop, pr, "TIER_A_NATIVE"), "OK"

    if account_mode == "NADO_120_NATIVE_ONLY":
        return None, "SKIP_BELOW_101"

    # NADO_120_HYBRID: allow Tier B [$45, $101) with exact min-fee ($100/side) deduction
    fixed_min_fee_rt = 2.0 * NADO_MIN_FEE_NOTIONAL_USD * fee_per_side
    if risk_budget <= fixed_min_fee_rt:
        return None, "SKIP_BELOW_45"

    c_raw = (risk_budget - fixed_min_fee_rt) / sl_dist
    if c_raw > 0 and (c_raw * fill_px) < NADO_MIN_FEE_NOTIONAL_USD and (c_raw * al_sl) >= NADO_MIN_FEE_NOTIONAL_USD:
        c_raw = (risk_budget - NADO_MIN_FEE_NOTIONAL_USD * fee_per_side) / (sl_dist + al_sl * fee_per_side)

    contracts = _align_contracts_floor(c_raw, s_inc)
    while contracts > 0 and _calc_nado_risk(contracts) > risk_budget * (1.0 + 1e-6):
        contracts = round(contracts - s_inc, 8)

    if contracts <= 0 or contracts < min_sz:
        return None, "SKIP_BELOW_45"

    entry_notional = contracts * fill_px
    if entry_notional < HYBRID_TIER_B_MIN_NOTIONAL_USD:
        return None, "SKIP_BELOW_45"

    planned_risk = _calc_nado_risk(contracts)
    if planned_risk > risk_budget * (1.0 + 1e-6):
        return None, "SKIP_1R_GUARD"

    tier = "TIER_A_NATIVE" if entry_notional >= NATIVE_SL_MIN_NOTIONAL_USD else "TIER_B_HYBRID"
    return (contracts, planned_risk, tier), "OK"


# ---------------------------------------------------------------------------
# 3. Chronological Simulation & Metrics
# ---------------------------------------------------------------------------
def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return float(s[m]) if len(s) % 2 == 1 else float(0.5 * (s[m - 1] + s[m]))


def run_e0_sim(cfg: E0Config, htf_by_sym: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ref_htf = htf_by_sym["BTC-USD"]
    ref_open = ref_htf["open_ms"]
    ref_close = ref_htf["close_ms"]
    start_idx = int(np.searchsorted(ref_open, Y0_START_MS, side="left"))
    end_idx = int(np.searchsorted(ref_open, Y2_END_MS, side="left"))

    initial_equity = cfg.initial_equity
    cash_equity = initial_equity
    active_positions: Dict[str, Dict[str, Any]] = {}
    pending_entries: List[Dict[str, Any]] = []
    closed_trades: List[Dict[str, Any]] = []

    total_fees_paid = 0.0
    total_slip_paid = 0.0
    total_funding_paid = 0.0
    sanity_1r_violations = 0
    sanity_offcandle_entries = 0
    skip_counts: Dict[str, int] = defaultdict(int)
    max_concurrent_positions = 0
    max_gross_notional_usd = 0.0
    trade_seq = 0

    daily_equity: List[Tuple[int, float]] = []
    last_recorded_day: Optional[int] = None

    year_bounds = [
        ("Y0", Y0_START_MS, Y1_START_MS),
        ("Y1", Y1_START_MS, Y1_END_MS),
        ("Y2", Y1_END_MS, Y2_END_MS),
    ]
    boundary_ts = sorted({Y0_START_MS, Y1_START_MS, Y1_END_MS, Y2_END_MS} | {b for _, m0, m1 in MONTHLY_36_BOUNDS for b in (m0, m1)})
    b_set = set(boundary_ts)
    mtm_at_boundary: Dict[int, float] = {Y0_START_MS: initial_equity}

    def _mtm_equity(ts_open_ms: int, use_close: bool = True) -> float:
        if not active_positions:
            return cash_equity
        unr = 0.0
        for s, pos in active_positions.items():
            sh = htf_by_sym[s]
            si = _idx15(sh, ts_open_ms)
            if si is None:
                continue
            px = float(sh["c15"][si] if use_close else sh["o15"][si])
            diff = (px - pos["entry_price"]) if pos["direction"] == "LONG" else (pos["entry_price"] - px)
            unr += diff * pos["contracts"] - pos["entry_fee_usd"]
        return cash_equity + unr

    def _close_pos(sym: str, pos: Dict[str, Any], trig_px: float, close_ms: int, reason: str) -> None:
        nonlocal cash_equity, total_fees_paid, total_slip_paid, total_funding_paid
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
        exit_notional = exit_fill * c_cnt
        if cfg.account_mode != "STANDARD":
            exit_fee = max(exit_notional, NADO_MIN_FEE_NOTIONAL_USD) * cfg.taker_fee_per_side
        else:
            exit_fee = exit_notional * cfg.taker_fee_per_side

        hold_sec = max(0.0, (close_ms - pos["open_ms"]) / 1000.0)
        funding_cost = (ep * c_cnt) * cfg.funding_rate_8h * (hold_sec / 28800.0)

        total_fee = pos["entry_fee_usd"] + exit_fee
        total_slip = pos["entry_slip_usd"] + exit_slip
        net_pnl = gross_pnl - total_fee - funding_cost

        cash_equity += net_pnl
        total_fees_paid += total_fee
        total_slip_paid += total_slip
        total_funding_paid += funding_cost

        planned_risk = pos["planned_risk_usd"]
        realized_r = round(net_pnl / planned_risk, 4) if planned_risk > 0 else 0.0

        closed_trades.append(
            {
                "trade_id": pos["trade_id"],
                "symbol": sym,
                "direction": pos["direction"],
                "tier": pos["tier"],
                "open_ms": pos["open_ms"],
                "close_ms": close_ms,
                "entry_price": round(ep, 6),
                "exit_price": round(exit_fill, 6),
                "initial_sl_price": round(pos["initial_sl_price"], 6),
                "contracts": c_cnt,
                "notional_usd": round(c_cnt * ep, 4),
                "close_reason": reason,
                "total_fee_usd": round(total_fee, 4),
                "slippage_cost_usd": round(total_slip, 4),
                "funding_cost_usd": round(funding_cost, 4),
                "net_pnl_usd": round(net_pnl, 4),
                "planned_risk_usd": round(planned_risk, 4),
                "realized_r": realized_r,
                "equity_after_usd": round(cash_equity, 4),
            }
        )
        active_positions.pop(sym, None)

    for r_idx in range(start_idx, end_idx):
        bar_open_ms = int(ref_open[r_idx])
        bar_close_ms = int(ref_close[r_idx])

        if pending_entries:
            cur_eq = _mtm_equity(bar_open_ms, use_close=False)
            for pend in pending_entries:
                sym = pend["symbol"]
                direction = pend["direction"]
                if sym in active_positions:
                    continue
                same_dir = sum(1 for p in active_positions.values() if p["direction"] == direction)
                if same_dir >= DIR_CAP:
                    skip_counts["DIR_CAP"] += 1
                    continue

                sh = htf_by_sym[sym]
                si = _idx15(sh, bar_open_ms)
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
                spec = NADO_E0_SPECS[sym]
                p_inc = float(spec["price_increment"])

                if direction == "LONG":
                    al_sl = _align_price(fill_px - 2.0 * atr14, p_inc, "floor")
                    if al_sl <= 0 or al_sl >= fill_px:
                        continue
                else:
                    al_sl = _align_price(fill_px + 2.0 * atr14, p_inc, "ceil")
                    if al_sl <= fill_px:
                        continue

                risk_budget = max(0.0, cur_eq) * cfg.risk_pct
                sized, skip_tag = _size_order(
                    cfg.account_mode, risk_budget, fill_px, al_sl, spec, cfg.taker_fee_per_side
                )
                if sized is None:
                    skip_counts[skip_tag] += 1
                    continue

                contracts, planned_risk_usd, tier_label = sized
                if planned_risk_usd > risk_budget * (1.0 + 1e-6):
                    sanity_1r_violations += 1
                    continue

                entry_notional = contracts * fill_px
                if cfg.account_mode != "STANDARD":
                    entry_fee_usd = max(entry_notional, NADO_MIN_FEE_NOTIONAL_USD) * cfg.taker_fee_per_side
                else:
                    entry_fee_usd = entry_notional * cfg.taker_fee_per_side

                trade_seq += 1
                active_positions[sym] = {
                    "trade_id": f"{cfg.run_id}_{trade_seq:04d}",
                    "symbol": sym,
                    "direction": direction,
                    "tier": tier_label,
                    "open_ms": bar_open_ms,
                    "entry_price": fill_px,
                    "sl_price": al_sl,
                    "initial_sl_price": al_sl,
                    "atr14_4h": atr14,
                    "contracts": contracts,
                    "planned_risk_usd": planned_risk_usd,
                    "entry_fee_usd": entry_fee_usd,
                    "entry_slip_usd": abs(fill_px - raw_open) * contracts,
                    "highest_4h": -1e18,
                    "lowest_4h": 1e18,
                }
            pending_entries = []

        if active_positions:
            max_concurrent_positions = max(max_concurrent_positions, len(active_positions))
            gross_notional = sum(p["contracts"] * p["entry_price"] for p in active_positions.values())
            max_gross_notional_usd = max(max_gross_notional_usd, gross_notional)

            for sym in list(active_positions.keys()):
                pos = active_positions[sym]
                sh = htf_by_sym[sym]
                si = _idx15(sh, bar_open_ms)
                if si is None:
                    continue
                b_o = float(sh["o15"][si])
                b_h = float(sh["h15"][si])
                b_l = float(sh["l15"][si])
                direction = pos["direction"]
                cur_sl = float(pos["sl_price"])

                sl_hit = (direction == "LONG" and b_l <= cur_sl) or (direction == "SHORT" and b_h >= cur_sl)
                if sl_hit:
                    trig = min(b_o, cur_sl) if direction == "LONG" else max(b_o, cur_sl)
                    trailed = (
                        (direction == "LONG" and cur_sl > pos["initial_sl_price"] + 1e-12)
                        or (direction == "SHORT" and cur_sl < pos["initial_sl_price"] - 1e-12)
                    )
                    _close_pos(sym, pos, trig, bar_close_ms, "TRAILING_STOP" if trailed else "SL")

        if bar_close_ms % INTERVAL_MS_4H == 0:
            for sym, pos in active_positions.items():
                if pos["open_ms"] >= bar_close_ms:
                    continue
                sh = htf_by_sym[sym]
                k = sh["ts4h_to_k"].get(bar_close_ms)
                if k is None:
                    continue
                atr14 = float(sh["atr14_4h"][k])
                if not (math.isfinite(atr14) and atr14 > 0):
                    continue
                p_inc = float(NADO_E0_SPECS[sym]["price_increment"])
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

            if bar_close_ms < Y2_END_MS:
                next_pending = []
                for sym in E0_SYMBOLS:
                    if sym in active_positions:
                        continue
                    sig = htf_by_sym[sym]["sig_by_4h_close"].get(bar_close_ms)
                    if sig is not None:
                        direction, _, atr14_v = sig
                        next_pending.append({"symbol": sym, "direction": direction, "atr14_4h": atr14_v})
                pending_entries = next_pending

        cur_day = int(bar_close_ms // 86_400_000)
        if bar_close_ms % 86_400_000 == 0 or r_idx == end_idx - 1:
            mtm_eq = _mtm_equity(bar_open_ms, use_close=True)
            if cur_day != last_recorded_day:
                daily_equity.append((cur_day, mtm_eq))
                last_recorded_day = cur_day
            if bar_close_ms in b_set:
                mtm_at_boundary[bar_close_ms] = mtm_eq

    final_bar_open_ms = int(ref_open[end_idx - 1])
    final_bar_close_ms = int(ref_close[end_idx - 1])
    for sym in list(active_positions.keys()):
        pos = active_positions[sym]
        sh = htf_by_sym[sym]
        si = _idx15(sh, final_bar_open_ms)
        if si is not None:
            _close_pos(sym, pos, float(sh["c15"][si]), final_bar_close_ms, "END_OF_WINDOW")

    # Metrics calculation
    n = len(closed_trades)
    wins = [t for t in closed_trades if t["net_pnl_usd"] > 0.0]
    losses = [t for t in closed_trades if t["net_pnl_usd"] < 0.0]
    wr = (len(wins) / n * 100.0) if n > 0 else 0.0
    sum_w = sum(t["net_pnl_usd"] for t in wins)
    sum_l = sum(abs(t["net_pnl_usd"]) for t in losses)
    pf = (sum_w / sum_l) if sum_l > 0 else (999.0 if sum_w > 0 else 0.0)

    r_vals = [float(t["realized_r"]) for t in closed_trades]
    net_pnl = sum(t["net_pnl_usd"] for t in closed_trades)
    cum_r = sum(r_vals)
    exp_r = (cum_r / n) if n > 0 else 0.0

    eq = initial_equity
    eq_peak = initial_equity
    max_dd_pct = 0.0
    cur_cr = 0.0
    cr_peak = 0.0
    max_dd_r = 0.0
    consec_l = 0
    max_consec_l = 0
    for t in closed_trades:
        eq += t["net_pnl_usd"]
        eq_peak = max(eq_peak, eq)
        if eq_peak > 0:
            max_dd_pct = max(max_dd_pct, (eq_peak - eq) / eq_peak * 100.0)
        cur_cr += t["realized_r"]
        cr_peak = max(cr_peak, cur_cr)
        max_dd_r = max(max_dd_r, cr_peak - cur_cr)
        if t["net_pnl_usd"] < 0.0:
            consec_l += 1
            max_consec_l = max(max_consec_l, consec_l)
        elif t["net_pnl_usd"] > 0.0:
            consec_l = 0

    daily_sharpe = 0.0
    mtm_max_dd_pct = 0.0
    if len(daily_equity) >= 2:
        rets = []
        prev_eq = initial_equity
        d_peak = initial_equity
        for _, ce in daily_equity:
            d_peak = max(d_peak, ce)
            if d_peak > 0:
                mtm_max_dd_pct = max(mtm_max_dd_pct, (d_peak - ce) / d_peak * 100.0)
            if prev_eq > 0:
                rets.append((ce - prev_eq) / prev_eq)
            prev_eq = ce
        if len(rets) >= 2:
            m_r = sum(rets) / len(rets)
            v_r = sum((x - m_r) ** 2 for x in rets) / (len(rets) - 1)
            sd_r = math.sqrt(v_r)
            if sd_r > 1e-12:
                daily_sharpe = (m_r / sd_r) * math.sqrt(365.0)

    # Exact 36-month distribution (27th -> 27th UTC)
    m_rows = []
    m_rets = []
    for lbl, m0, m1 in MONTHLY_36_BOUNDS:
        eq0 = mtm_at_boundary.get(m0)
        eq1 = mtm_at_boundary.get(m1)
        if eq0 is not None and eq1 is not None and eq0 > 0:
            r_pct = (eq1 - eq0) / eq0 * 100.0
            m_rets.append(r_pct / 100.0)
            m_rows.append({"month": lbl, "ret_pct": round(r_pct, 2), "eq_end_usd": round(eq1, 2)})
    monthly_sharpe = 0.0
    if len(m_rets) >= 2:
        mm = sum(m_rets) / len(m_rets)
        mv = sum((x - mm) ** 2 for x in m_rets) / (len(m_rets) - 1)
        msd = math.sqrt(mv)
        if msd > 1e-12:
            monthly_sharpe = (mm / msd) * math.sqrt(12.0)

    ret_pcts = [r["ret_pct"] for r in m_rows]
    monthly_dist = {
        "months_count": len(m_rows),
        "positive_months": sum(1 for x in ret_pcts if x > 0.0),
        "ge_10_pct_months": sum(1 for x in ret_pcts if x >= 10.0),
        "ge_15_pct_months": sum(1 for x in ret_pcts if x >= 15.0),
        "ge_30_pct_months": sum(1 for x in ret_pcts if x >= 30.0),
        "le_minus_15_pct_months": sum(1 for x in ret_pcts if x <= -15.0),
        "le_minus_25_pct_months": sum(1 for x in ret_pcts if x <= -25.0),
        "best_month": max(m_rows, key=lambda x: x["ret_pct"]) if m_rows else None,
        "worst_month": min(m_rows, key=lambda x: x["ret_pct"]) if m_rows else None,
        "median_month_pct": round(_median(ret_pcts), 2),
    }

    fric_rs = [
        (float(t["total_fee_usd"]) + float(t["slippage_cost_usd"]) + float(t["funding_cost_usd"]))
        / max(1e-9, float(t["planned_risk_usd"]))
        for t in closed_trades
    ]
    tier_a_cnt = sum(1 for t in closed_trades if float(t["notional_usd"]) >= NATIVE_SL_MIN_NOTIONAL_USD)

    year_breakdown = []
    for y_lbl, y0, y1 in year_bounds:
        sub = [t for t in closed_trades if y0 <= int(t["open_ms"]) < y1]
        sw = sum(t["net_pnl_usd"] for t in sub if t["net_pnl_usd"] > 0.0)
        sl = sum(abs(t["net_pnl_usd"]) for t in sub if t["net_pnl_usd"] < 0.0)
        eq0 = mtm_at_boundary.get(y0, initial_equity)
        eq1 = mtm_at_boundary.get(y1, cash_equity)
        year_breakdown.append(
            {
                "year": y_lbl,
                "trades": len(sub),
                "wr_pct": round((sum(1 for t in sub if t["net_pnl_usd"] > 0.0) / len(sub) * 100.0) if sub else 0.0, 2),
                "pf": round((sw / sl) if sl > 0 else (999.0 if sw > 0 else 0.0), 3),
                "sum_r": round(sum(float(t["realized_r"]) for t in sub), 3),
                "mtm_ret_pct": round(((eq1 - eq0) / eq0 * 100.0) if eq0 > 0 else 0.0, 2),
                "eq_end_usd": round(eq1, 2),
            }
        )

    return {
        "run_id": cfg.run_id,
        "label": cfg.label,
        "cost_mode": cfg.cost_mode,
        "risk_pct": round(cfg.risk_pct * 100.0, 2),
        "account_mode": cfg.account_mode,
        "initial_equity_usd": initial_equity,
        "final_equity_usd": round(initial_equity + net_pnl, 4),
        "net_pnl_usd": round(net_pnl, 2),
        "net_pnl_pct": round(net_pnl / initial_equity * 100.0, 2),
        "trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 3),
        "expectancy_r": round(exp_r, 4),
        "cumulative_r": round(cum_r, 3),
        "max_dd_pct": round(max_dd_pct, 2),
        "mtm_max_dd_pct": round(mtm_max_dd_pct, 2),
        "max_dd_r": round(max_dd_r, 2),
        "max_consec_losses": max_consec_l,
        "daily_sharpe_365": round(daily_sharpe, 3),
        "monthly_sharpe_12": round(monthly_sharpe, 3),
        "tier_a_ge_101_count": tier_a_cnt,
        "tier_a_ge_101_pct": round((tier_a_cnt / n * 100.0) if n else 0.0, 2),
        "tier_b_sub_101_count": n - tier_a_cnt,
        "median_friction_r": round(_median(fric_rs), 4),
        "skip_counts": dict(skip_counts),
        "max_concurrent_positions": max_concurrent_positions,
        "max_gross_notional_usd": round(max_gross_notional_usd, 2),
        "total_fees_usd": round(total_fees_paid, 2),
        "total_slippage_usd": round(total_slip_paid, 2),
        "total_funding_usd": round(total_funding_paid, 2),
        "sanity_1r_violations": sanity_1r_violations,
        "sanity_offcandle_entries": sanity_offcandle_entries,
        "by_year": year_breakdown,
        "monthly_36m_distribution": monthly_dist,
    }


def main() -> int:
    t0 = time.perf_counter()
    print("[Data] Loading local E0 15m CSVs from data/backtest_cache/expanded_36m/ (offline)...", flush=True)
    htf_e0, coverage = load_local_e0_htf_states()

    # 1. Mandatory E0 $1000 / 1.5% parity check against E0_5PAIRS_36M_CAP22_BASE
    parity_cfg = E0Config(
        "E0_PARITY_1000_1_5PCT_BASE", "PARITY_1000_1.5%", "BASE", 0.0005, 1000.0, 0.015, "STANDARD"
    )
    parity_res = run_e0_sim(parity_cfg, htf_e0)

    exp_sum_path = os.path.join(CACHE_DIR, "backtest_m2_expanded_summary.json")
    with open(exp_sum_path, "r", encoding="utf-8") as f:
        ref_e0 = json.load(f)["block_b_runs"]["E0_5PAIRS_36M_CAP22_BASE"]

    parity_ok = (
        parity_res["trades"] == ref_e0["trades"]
        and abs(parity_res["cumulative_r"] - ref_e0["cumulative_r"]) <= 1e-4
        and abs(parity_res["profit_factor"] - ref_e0["profit_factor"]) <= 1e-4
        and abs(parity_res["final_equity_usd"] - ref_e0["final_equity_usd"]) <= 1e-4
        and parity_res["sanity_1r_violations"] == 0
        and parity_res["sanity_offcandle_entries"] == 0
    )
    parity_msg = (
        f"{'PASS' if parity_ok else 'FAIL'}: trades={parity_res['trades']} (ref {ref_e0['trades']}), "
        f"SumR={parity_res['cumulative_r']} (ref {ref_e0['cumulative_r']}), "
        f"PF={parity_res['profit_factor']} (ref {ref_e0['profit_factor']}), "
        f"FinalEq=${parity_res['final_equity_usd']} (ref ${ref_e0['final_equity_usd']})"
    )
    print(f"[Parity] {parity_msg}", flush=True)
    if not parity_ok:
        return 2

    # 2. Run 6 $120 configurations in BASE and 2X_SLIP
    specs_6 = [
        ("E0_120_HYBRID_1_5PCT", 0.015, "NADO_120_HYBRID"),
        ("E0_120_HYBRID_2_5PCT", 0.025, "NADO_120_HYBRID"),
        ("E0_120_HYBRID_3_0PCT", 0.030, "NADO_120_HYBRID"),
        ("E0_120_HYBRID_3_5PCT", 0.035, "NADO_120_HYBRID"),
        ("E0_120_NATIVE_ONLY_3_0PCT", 0.030, "NADO_120_NATIVE_ONLY"),
        ("E0_120_NATIVE_ONLY_3_5PCT", 0.035, "NADO_120_NATIVE_ONLY"),
    ]
    cfgs: List[E0Config] = []
    for base_lbl, r_pct, mode in specs_6:
        cfgs.append(E0Config(f"{base_lbl}_BASE", base_lbl, "BASE", 0.0005, 120.0, r_pct, mode))
        cfgs.append(E0Config(f"{base_lbl}_2X_SLIP", base_lbl, "2X_SLIP", 0.0010, 120.0, r_pct, mode))

    runs_out: Dict[str, Dict[str, Any]] = {}
    for cfg in cfgs:
        r = run_e0_sim(cfg, htf_e0)
        runs_out[cfg.run_id] = r
        md = r["monthly_36m_distribution"]
        print(
            f"[{cfg.run_id}] T={r['trades']} skip={r['skip_counts']} WR={r['win_rate_pct']}% PF={r['profit_factor']} "
            f"SumR={r['cumulative_r']}R Eq=${r['final_equity_usd']:.2f} ({r['net_pnl_pct']}%) "
            f"DD(Cl/MTM/R)={r['max_dd_pct']}%/{r['mtm_max_dd_pct']}%/{r['max_dd_r']}R "
            f"Sh(D/M)={r['daily_sharpe_365']}/{r['monthly_sharpe_12']} >=$101={r['tier_a_ge_101_pct']}% "
            f"FricR={r['median_friction_r']}R Mo(+10/+15/+30/-15/-25)="
            f"{md['ge_10_pct_months']}/{md['ge_15_pct_months']}/{md['ge_30_pct_months']}/{md['le_minus_15_pct_months']}/{md['le_minus_25_pct_months']}",
            flush=True,
        )

    out_json = {
        "benchmark": "M2_SQUEEZE_TAIL_E0_120_36M",
        "window_utc": {
            "warmup_start": dt.datetime.fromtimestamp(WARMUP_36M_START_MS / 1000, dt.timezone.utc).isoformat(),
            "eval_start": dt.datetime.fromtimestamp(Y0_START_MS / 1000, dt.timezone.utc).isoformat(),
            "eval_end": dt.datetime.fromtimestamp(Y2_END_MS / 1000, dt.timezone.utc).isoformat(),
        },
        "e0_coverage": coverage,
        "parity_gate": parity_msg,
        "parity_run": parity_res,
        "runs": runs_out,
    }
    out_path = os.path.join(CACHE_DIR, "backtest_m2_e0_120_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)
    print(f"[Done] E0 $120 36M suite completed in {time.perf_counter() - t0:.2f}s -> {os.path.relpath(out_path, REPO_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
