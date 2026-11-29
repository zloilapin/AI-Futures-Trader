"""
M2_SQUEEZE_TAIL Strategy Engine (4H / 1D Open-Tail Breakout, 0% LLM).

Strict 1-to-1 implementation of the validated backtest logic from:
- tools/backtest_htf_bench.py
- tools/backtest_m2_e0_120.py

Key mathematical invariants:
1. Closed-bar causality: active/unclosed 4H and 1D candles are discarded via
   `open_ts + interval_sec <= now_ts`, and 1D trend alignment uses the latest
   1D bar whose `close_ts <= bar_4h_close_ts`.
2. Indicators:
   - EMA(21) on 1D closes, SMA-seeded on first 21 bars.
   - EMA(20) on 4H closes, SMA-seeded on first 20 bars.
   - ATR(14) and ATR(20) on 4H OHLC, Wilder RMA (SMA seed on first `period` TRs).
   - Bollinger Bands (20, 2.0) on 4H closes using population std (`ddof=0`).
   - Keltner Channels (20, 1.5 * ATR20_4H) on 4H closes (`ema20_4h ± 1.5 * atr20_4h`).
3. Squeeze & Breakout Signal:
   - Squeeze active if `(bb_upper < kc_upper) and (bb_lower > kc_lower)` on at least
     1 of the prior 3 closed 4H bars `[k-3, k-2, k-1]` before breakout bar `k`.
   - 1D trend `c1d > ema21_1d` and `c4[k] > bb_upper[k]` -> LONG.
   - 1D trend `c1d < ema21_1d` and `c4[k] < bb_lower[k]` -> SHORT.
4. Initial Stop & Open Tail:
   - `sl = entry_price - 2.0 * atr14_4h` (LONG, floored to tick) or
     `entry_price + 2.0 * atr14_4h` (SHORT, ceiled to tick).
   - `tp = None` (open tail).
5. Chandelier Trailing Stop (`3.0 * ATR14_4H`):
   - Never moves on the entry 4H bar (`open_time >= bar_close_ts`).
   - Monotonically tightens only: LONG trails `max(highest_4h) - 3.0 * atr14_4h`,
     SHORT trails `min(lowest_4h) + 3.0 * atr14_4h`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

INTERVAL_SEC_4H = 14400
INTERVAL_SEC_1D = 86400
WARMUP_MIN_4H_BARS = 186  # 31 days * 6 closed 4H bars/day
WARMUP_MIN_1D_BARS = 31   # 31 closed 1D bars

E0_SYMBOLS: List[str] = ["BTC-USD", "ETH-USD", "SOL-USD", "ZEC-USD", "HYPE-USD"]

NADO_E0_FALLBACK_SPECS: Dict[str, Dict[str, float]] = {
    "BTC-USD": {"size_increment": 0.00005, "price_increment": 1.0, "min_size": 0.00005, "min_notional": 100.0},
    "ETH-USD": {"size_increment": 0.001, "price_increment": 0.01, "min_size": 0.001, "min_notional": 100.0},
    "SOL-USD": {"size_increment": 0.1, "price_increment": 0.001, "min_size": 0.1, "min_notional": 100.0},
    "ZEC-USD": {"size_increment": 0.01, "price_increment": 0.01, "min_size": 0.01, "min_notional": 100.0},
    "HYPE-USD": {"size_increment": 0.1, "price_increment": 0.001, "min_size": 0.1, "min_notional": 100.0},
}

NADO_MIN_FEE_NOTIONAL_USD = 100.0
NADO_TAKER_FEE_PER_SIDE = 0.00035
M2_NATIVE_MIN_NOTIONAL_USD = 101.0
M2_HYBRID_MIN_NOTIONAL_USD = 45.0


@dataclass(frozen=True)
class M2SignalResult:
    symbol: str
    signal: Optional[str]          # "LONG" | "SHORT" | None
    reason: str
    bar_open_ts: int
    bar_close_ts: int
    close_4h: float
    high_4h: float
    low_4h: float
    atr14_4h: float
    bb_upper: float
    bb_lower: float
    squeeze_prev3: bool
    trend_1d: Optional[str]
    close_1d: float
    ema21_1d: float
    initial_sl: Optional[float]
    tp_price: Optional[float] = None


@dataclass(frozen=True)
class M2SizingResult:
    contracts: float
    notional_usd: float
    planned_risk_usd: float
    entry_fee_usd: float
    est_exit_fee_usd: float
    tier: str                      # "TIER_A_NATIVE" | "TIER_B_HYBRID" | "TIER_B_STD"
    sl_protection_mode: str        # "NATIVE_AND_SOFTWARE" | "SOFTWARE_ONLY"


def _to_epoch_sec(raw_ts: Any) -> float:
    ts = float(raw_ts)
    if ts > 1e12:
        ts /= 1000.0
    return ts


def align_contracts_floor(raw_contracts: float, size_increment: float) -> float:
    """Floors contract quantity cleanly to exchange size_increment."""
    if raw_contracts <= 0 or not math.isfinite(raw_contracts):
        return 0.0
    inc = float(size_increment)
    if inc <= 0:
        return round(float(raw_contracts), 8)
    steps = math.floor(round(float(raw_contracts) / inc, 8))
    return round(max(0.0, steps * inc), 8)


def align_price(px: float, price_increment: float, mode: str) -> float:
    """Aligns price conservatively to exchange tick ('floor' or 'ceil')."""
    if not math.isfinite(px):
        return px
    tick = float(price_increment)
    if tick <= 0:
        return float(px)
    ratio = float(px) / tick
    steps = math.floor(round(ratio, 8)) if mode == "floor" else math.ceil(round(ratio, 8))
    return round(steps * tick, 8)


def drop_unclosed_candles(
    candles: Sequence[Dict[str, Any]],
    interval_sec: int,
    now_ts: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Normalizes, deduplicates, sorts ascending by bar open UTC timestamp,
    and removes any currently open (unclosed) candle where `open_ts + interval_sec > now_ts`.
    """
    if not candles:
        return []
    cur_now = float(time.time() if now_ts is None else now_ts)
    by_ts: Dict[int, Dict[str, Any]] = {}

    for c in candles:
        raw_ts = c.get("timestamp", c.get("open_ts_ms", c.get("open_ts")))
        if raw_ts is None:
            continue
        open_sec = int(round(_to_epoch_sec(raw_ts)))
        close_sec = open_sec + int(interval_sec)
        if close_sec > cur_now + 1e-6:
            continue
        by_ts[open_sec] = {
            "timestamp": open_sec,
            "close_timestamp": close_sec,
            "open": float(c["open"]),
            "high": float(c["high"]),
            "low": float(c["low"]),
            "close": float(c["close"]),
            "volume": float(c.get("volume", 0.0) or 0.0),
        }

    return [by_ts[k] for k in sorted(by_ts.keys())]


def calc_ema_sma_seed(values: Sequence[float] | np.ndarray, period: int) -> np.ndarray:
    """Computes EMA seeded by the SMA of the first `period` values."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return out
    alpha = 2.0 / (float(period) + 1.0)
    out[period - 1] = float(np.mean(arr[:period]))
    for i in range(period, n):
        out[i] = float(arr[i]) * alpha + out[i - 1] * (1.0 - alpha)
    return out


def calc_wilder_atr(
    high: Sequence[float] | np.ndarray,
    low: Sequence[float] | np.ndarray,
    close: Sequence[float] | np.ndarray,
    period: int,
) -> np.ndarray:
    """Computes Wilder RMA ATR seeded with SMA of the first `period` True Ranges."""
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return out

    tr = np.empty(n, dtype=np.float64)
    tr[0] = float(h[0] - l[0])
    for i in range(1, n):
        hl = float(h[i] - l[i])
        hc = abs(float(h[i]) - float(c[i - 1]))
        lc = abs(float(l[i]) - float(c[i - 1]))
        tr[i] = max(hl, hc, lc)

    out[period - 1] = float(np.mean(tr[:period]))
    inv_p = 1.0 / float(period)
    pm1 = float(period - 1)
    for i in range(period, n):
        out[i] = (out[i - 1] * pm1 + tr[i]) * inv_p
    return out


def calc_bollinger_bands(
    close: Sequence[float] | np.ndarray,
    period: int = 20,
    num_std: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes Bollinger mid, upper, lower with `ddof=0` matching pandas rolling.std(ddof=0)."""
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    mid = np.full(n, np.nan, dtype=np.float64)
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    if period <= 0 or n < period:
        return mid, upper, lower

    for i in range(period - 1, n):
        win = c[i - period + 1 : i + 1]
        m = float(np.mean(win))
        s = float(np.std(win, ddof=0))
        mid[i] = m
        upper[i] = m + num_std * s
        lower[i] = m - num_std * s
    return mid, upper, lower


def compute_initial_sl(
    direction: str,
    entry_price: float,
    atr14_4h: float,
    price_increment: float,
) -> Optional[float]:
    """Computes initial 2.0 * ATR14_4H structural stop aligned to exchange tick."""
    if not (math.isfinite(entry_price) and entry_price > 0 and math.isfinite(atr14_4h) and atr14_4h > 0):
        return None
    d = str(direction).upper()
    if d == "LONG":
        sl = align_price(entry_price - 2.0 * atr14_4h, price_increment, "floor")
        return sl if 0 < sl < entry_price else None
    if d == "SHORT":
        sl = align_price(entry_price + 2.0 * atr14_4h, price_increment, "ceil")
        return sl if sl > entry_price else None
    return None


def compute_chandelier_stop(
    direction: str,
    current_sl: float,
    bar_high_4h: float,
    bar_low_4h: float,
    atr14_4h: float,
    price_increment: float,
    highest_4h_high: Optional[float] = None,
    lowest_4h_low: Optional[float] = None,
    open_time: Optional[float] = None,
    bar_close_ts: Optional[int] = None,
    last_chandelier_bar_ts: Optional[int] = None,
) -> Tuple[bool, float, Optional[float], Optional[float], Optional[int]]:
    """
    Monotonically updates 4H Chandelier stop (`extreme ± 3.0 * ATR14_4H`).

    Returns:
        (updated, next_sl, new_highest_4h_high, new_lowest_4h_low, new_last_bar_ts)
    """
    cur_sl = float(current_sl)
    if open_time is not None and bar_close_ts is not None and float(open_time) >= float(bar_close_ts):
        return False, cur_sl, highest_4h_high, lowest_4h_low, last_chandelier_bar_ts
    if last_chandelier_bar_ts is not None and bar_close_ts is not None and int(bar_close_ts) <= int(last_chandelier_bar_ts):
        return False, cur_sl, highest_4h_high, lowest_4h_low, last_chandelier_bar_ts
    if not (math.isfinite(atr14_4h) and atr14_4h > 0):
        return False, cur_sl, highest_4h_high, lowest_4h_low, last_chandelier_bar_ts

    d = str(direction).upper()
    next_bar_ts = int(bar_close_ts) if bar_close_ts is not None else last_chandelier_bar_ts

    if d == "LONG":
        prev_hi = -1e18 if highest_4h_high is None else float(highest_4h_high)
        new_hi = max(prev_hi, float(bar_high_4h))
        cand = align_price(new_hi - 3.0 * float(atr14_4h), price_increment, "floor")
        updated = math.isfinite(cand) and cand > 0 and cand > cur_sl
        next_sl = cand if updated else cur_sl
        return updated, next_sl, new_hi, lowest_4h_low, next_bar_ts

    prev_lo = 1e18 if lowest_4h_low is None else float(lowest_4h_low)
    new_lo = min(prev_lo, float(bar_low_4h))
    cand = align_price(new_lo + 3.0 * float(atr14_4h), price_increment, "ceil")
    updated = math.isfinite(cand) and cand > 0 and cand < cur_sl
    next_sl = cand if updated else cur_sl
    return updated, next_sl, highest_4h_high, new_lo, next_bar_ts


def compute_m2_1r_order_size(
    execution_policy: str,
    equity_usd: float,
    risk_pct: float,
    fill_price: float,
    sl_price: float,
    size_increment: float,
    min_size: float,
    min_notional: float = 100.0,
    taker_fee_per_side: float = NADO_TAKER_FEE_PER_SIDE,
    min_fee_notional_usd: float = NADO_MIN_FEE_NOTIONAL_USD,
    native_min_notional_usd: float = M2_NATIVE_MIN_NOTIONAL_USD,
    hybrid_min_notional_usd: float = M2_HYBRID_MIN_NOTIONAL_USD,
) -> Tuple[Optional[M2SizingResult], str]:
    """
    Computes exact 1R contract quantity with floor rounding and Nado minimum fee physics
    (`max(notional, 100.0) * taker_fee_per_side` per side).
    Matches `_size_order` in tools/backtest_m2_e0_120.py verbatim.
    """
    sl_dist = abs(float(fill_price) - float(sl_price))
    risk_budget = max(0.0, float(equity_usd)) * (float(risk_pct) / 100.0)
    if sl_dist <= 0 or risk_budget <= 0 or fill_price <= 0:
        return None, "M2_SKIP_INVALID"

    s_inc = float(size_increment)
    m_sz = float(min_size)
    fee_side = float(taker_fee_per_side)
    policy = str(execution_policy or "NATIVE_ONLY").strip().upper()

    if policy == "STANDARD":
        eff_loss = sl_dist + (fill_price + sl_price) * fee_side
        contracts = align_contracts_floor(risk_budget / eff_loss, s_inc)
        if contracts < m_sz or contracts <= 0:
            return None, "M2_SKIP_SIZE_INC"
        planned_risk = contracts * eff_loss
        if planned_risk > risk_budget * (1.0 + 1e-6):
            return None, "M2_SKIP_1R_GUARD"
        notional = contracts * fill_price
        if notional < float(min_notional):
            return None, "M2_SKIP_MIN_NOTIONAL"
        tier = "TIER_A_NATIVE" if notional >= native_min_notional_usd else "TIER_B_STD"
        prot = "NATIVE_AND_SOFTWARE" if tier == "TIER_A_NATIVE" else "SOFTWARE_ONLY"
        return (
            M2SizingResult(
                contracts=contracts,
                notional_usd=notional,
                planned_risk_usd=planned_risk,
                entry_fee_usd=notional * fee_side,
                est_exit_fee_usd=(contracts * sl_price) * fee_side,
                tier=tier,
                sl_protection_mode=prot,
            ),
            "OK",
        )

    def _calc_nado_risk(c_val: float) -> Tuple[float, float, float]:
        ent_fee = max(c_val * fill_price, min_fee_notional_usd) * fee_side
        sl_fee = max(c_val * sl_price, min_fee_notional_usd) * fee_side
        return c_val * sl_dist + ent_fee + sl_fee, ent_fee, sl_fee

    eff_prop = sl_dist + (fill_price + sl_price) * fee_side
    c_prop = align_contracts_floor(risk_budget / eff_prop, s_inc)
    while c_prop > 0 and _calc_nado_risk(c_prop)[0] > risk_budget * (1.0 + 1e-6):
        c_prop = round(c_prop - s_inc, 8)

    prop_notional = c_prop * fill_price
    if prop_notional >= native_min_notional_usd and c_prop >= m_sz and c_prop > 0:
        pr, ent_f, sl_f = _calc_nado_risk(c_prop)
        if pr <= risk_budget * (1.0 + 1e-6):
            return (
                M2SizingResult(
                    contracts=c_prop,
                    notional_usd=prop_notional,
                    planned_risk_usd=pr,
                    entry_fee_usd=ent_f,
                    est_exit_fee_usd=sl_f,
                    tier="TIER_A_NATIVE",
                    sl_protection_mode="NATIVE_AND_SOFTWARE",
                ),
                "OK",
            )

    if policy == "NATIVE_ONLY":
        return None, "M2_SKIP_BELOW_NATIVE_MIN"

    fixed_min_fee_rt = 2.0 * min_fee_notional_usd * fee_side
    if risk_budget <= fixed_min_fee_rt:
        return None, "M2_SKIP_BELOW_HYBRID_MIN"

    c_raw = (risk_budget - fixed_min_fee_rt) / sl_dist
    if c_raw > 0 and (c_raw * fill_price) < min_fee_notional_usd and (c_raw * sl_price) >= min_fee_notional_usd:
        c_raw = (risk_budget - min_fee_notional_usd * fee_side) / (sl_dist + sl_price * fee_side)

    contracts = align_contracts_floor(c_raw, s_inc)
    while contracts > 0 and _calc_nado_risk(contracts)[0] > risk_budget * (1.0 + 1e-6):
        contracts = round(contracts - s_inc, 8)

    if contracts <= 0 or contracts < m_sz:
        return None, "M2_SKIP_BELOW_HYBRID_MIN"

    entry_notional = contracts * fill_price
    if entry_notional < hybrid_min_notional_usd:
        return None, "M2_SKIP_BELOW_HYBRID_MIN"

    planned_risk, ent_f, sl_f = _calc_nado_risk(contracts)
    if planned_risk > risk_budget * (1.0 + 1e-6):
        return None, "M2_SKIP_1R_GUARD"

    tier = "TIER_A_NATIVE" if entry_notional >= native_min_notional_usd else "TIER_B_HYBRID"
    prot = "NATIVE_AND_SOFTWARE" if tier == "TIER_A_NATIVE" else "SOFTWARE_ONLY"
    return (
        M2SizingResult(
            contracts=contracts,
            notional_usd=entry_notional,
            planned_risk_usd=planned_risk,
            entry_fee_usd=ent_f,
            est_exit_fee_usd=sl_f,
            tier=tier,
            sl_protection_mode=prot,
        ),
        "OK",
    )


class M2SignalEngine:
    """Stateful-free causal signal & feature calculator for M2_SQUEEZE_TAIL."""

    def __init__(
        self,
        warmup_min_4h_bars: int = WARMUP_MIN_4H_BARS,
        warmup_min_1d_bars: int = WARMUP_MIN_1D_BARS,
    ):
        self.warmup_min_4h_bars = int(warmup_min_4h_bars)
        self.warmup_min_1d_bars = int(warmup_min_1d_bars)

    @staticmethod
    def compute_4h_1d_features(
        candles_4h: Sequence[Dict[str, Any]],
        candles_1d: Sequence[Dict[str, Any]],
        now_ts: Optional[float] = None,
        already_closed: bool = False,
    ) -> Dict[str, Any]:
        """Builds exact M2_SQUEEZE_TAIL 4H & 1D arrays from closed OHLCV bars."""
        if already_closed:
            c4_list = list(candles_4h)
            c1d_list = list(candles_1d)
        else:
            c4_list = drop_unclosed_candles(candles_4h, INTERVAL_SEC_4H, now_ts=now_ts)
            c1d_list = drop_unclosed_candles(candles_1d, INTERVAL_SEC_1D, now_ts=now_ts)

        n4 = len(c4_list)
        open_ts_4h = np.array([int(x["timestamp"]) for x in c4_list], dtype=np.int64)
        close_ts_4h = open_ts_4h + INTERVAL_SEC_4H
        h4 = np.array([float(x["high"]) for x in c4_list], dtype=np.float64)
        l4 = np.array([float(x["low"]) for x in c4_list], dtype=np.float64)
        c4 = np.array([float(x["close"]) for x in c4_list], dtype=np.float64)

        n1d = len(c1d_list)
        open_ts_1d = np.array([int(x["timestamp"]) for x in c1d_list], dtype=np.int64)
        close_ts_1d = open_ts_1d + INTERVAL_SEC_1D
        c1d = np.array([float(x["close"]) for x in c1d_list], dtype=np.float64)

        ema21_1d = calc_ema_sma_seed(c1d, 21)
        atr14_4h = calc_wilder_atr(h4, l4, c4, 14)
        atr20_4h = calc_wilder_atr(h4, l4, c4, 20)
        ema20_4h = calc_ema_sma_seed(c4, 20)
        bb_mid, bb_upper, bb_lower = calc_bollinger_bands(c4, period=20, num_std=2.0)

        kc_upper = ema20_4h + 1.5 * atr20_4h
        kc_lower = ema20_4h - 1.5 * atr20_4h
        is_squeeze = (bb_upper < kc_upper) & (bb_lower > kc_lower)
        squeeze_prev3 = np.zeros(n4, dtype=bool)
        for k in range(3, n4):
            squeeze_prev3[k] = bool(is_squeeze[k - 1] or is_squeeze[k - 2] or is_squeeze[k - 3])

        return {
            "n4": n4,
            "n1d": n1d,
            "open_ts_4h": open_ts_4h,
            "close_ts_4h": close_ts_4h,
            "h4": h4,
            "l4": l4,
            "c4": c4,
            "open_ts_1d": open_ts_1d,
            "close_ts_1d": close_ts_1d,
            "c1d": c1d,
            "ema21_1d": ema21_1d,
            "atr14_4h": atr14_4h,
            "bb_mid": bb_mid,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "kc_upper": kc_upper,
            "kc_lower": kc_lower,
            "is_squeeze": is_squeeze,
            "squeeze_prev3": squeeze_prev3,
        }

    def evaluate_from_features(
        self,
        symbol: str,
        feat: Dict[str, Any],
        k: Optional[int] = None,
        price_increment: float = 0.0,
        enforce_warmup: bool = True,
    ) -> M2SignalResult:
        """Evaluates closed 4H bar index `k` (defaults to latest closed 4H bar)."""
        n4 = int(feat["n4"])
        n1d = int(feat["n1d"])
        idx = (n4 - 1) if k is None else int(k)

        if idx < 0 or idx >= n4 or n1d == 0:
            return M2SignalResult(
                symbol=symbol,
                signal=None,
                reason="NO_BARS",
                bar_open_ts=0,
                bar_close_ts=0,
                close_4h=0.0,
                high_4h=0.0,
                low_4h=0.0,
                atr14_4h=0.0,
                bb_upper=float("nan"),
                bb_lower=float("nan"),
                squeeze_prev3=False,
                trend_1d=None,
                close_1d=float("nan"),
                ema21_1d=float("nan"),
                initial_sl=None,
            )

        open_ts = int(feat["open_ts_4h"][idx])
        close_ts = int(feat["close_ts_4h"][idx])
        c4_v = float(feat["c4"][idx])
        h4_v = float(feat["h4"][idx])
        l4_v = float(feat["l4"][idx])
        atr14_v = float(feat["atr14_4h"][idx]) if math.isfinite(feat["atr14_4h"][idx]) else 0.0
        bb_u = float(feat["bb_upper"][idx])
        bb_l = float(feat["bb_lower"][idx])
        sq3 = bool(feat["squeeze_prev3"][idx])

        pos_1d = int(np.searchsorted(feat["close_ts_1d"], close_ts, side="right")) - 1
        c1d_v = float(feat["c1d"][pos_1d]) if pos_1d >= 0 else float("nan")
        e21_v = float(feat["ema21_1d"][pos_1d]) if pos_1d >= 0 else float("nan")

        trend_1d: Optional[str] = None
        if math.isfinite(c1d_v) and math.isfinite(e21_v):
            if c1d_v > e21_v:
                trend_1d = "LONG"
            elif c1d_v < e21_v:
                trend_1d = "SHORT"

        if enforce_warmup and ((idx + 1) < self.warmup_min_4h_bars or (pos_1d + 1) < self.warmup_min_1d_bars):
            return M2SignalResult(
                symbol=symbol,
                signal=None,
                reason="WARMUP_INSUFFICIENT",
                bar_open_ts=open_ts,
                bar_close_ts=close_ts,
                close_4h=c4_v,
                high_4h=h4_v,
                low_4h=l4_v,
                atr14_4h=atr14_v,
                bb_upper=bb_u,
                bb_lower=bb_l,
                squeeze_prev3=sq3,
                trend_1d=trend_1d,
                close_1d=c1d_v,
                ema21_1d=e21_v,
                initial_sl=None,
            )

        if not (math.isfinite(atr14_v) and atr14_v > 0.0):
            reason = "INVALID_ATR"
            sig = None
        elif not sq3:
            reason = "NO_SQUEEZE_PREV3"
            sig = None
        elif trend_1d is None:
            reason = "TREND_1D_FLAT"
            sig = None
        elif trend_1d == "LONG" and math.isfinite(bb_u) and c4_v > bb_u:
            sig = "LONG"
            reason = "SIGNAL_LONG"
        elif trend_1d == "SHORT" and math.isfinite(bb_l) and c4_v < bb_l:
            sig = "SHORT"
            reason = "SIGNAL_SHORT"
        else:
            sig = None
            reason = "NO_BREAKOUT"

        init_sl = compute_initial_sl(sig, c4_v, atr14_v, price_increment) if sig else None
        return M2SignalResult(
            symbol=symbol,
            signal=sig,
            reason=reason,
            bar_open_ts=open_ts,
            bar_close_ts=close_ts,
            close_4h=c4_v,
            high_4h=h4_v,
            low_4h=l4_v,
            atr14_4h=atr14_v,
            bb_upper=bb_u,
            bb_lower=bb_l,
            squeeze_prev3=sq3,
            trend_1d=trend_1d,
            close_1d=c1d_v,
            ema21_1d=e21_v,
            initial_sl=init_sl,
            tp_price=None,
        )

    def evaluate_signal(
        self,
        symbol: str,
        candles_4h: Sequence[Dict[str, Any]],
        candles_1d: Sequence[Dict[str, Any]],
        now_ts: Optional[float] = None,
        price_increment: float = 0.0,
        enforce_warmup: bool = True,
    ) -> M2SignalResult:
        """Filters unclosed candles and evaluates M2_SQUEEZE_TAIL on the latest closed 4H bar."""
        feat = self.compute_4h_1d_features(candles_4h, candles_1d, now_ts=now_ts, already_closed=False)
        return self.evaluate_from_features(
            symbol=symbol,
            feat=feat,
            k=None,
            price_increment=price_increment,
            enforce_warmup=enforce_warmup,
        )
