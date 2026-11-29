#!/usr/bin/env python3
"""
36-Month Stress Test of Untouched M2_SQUEEZE_TAIL on Expanded Nado Mainnet Perpetuals Basket.

Strict isolation guarantees:
  - Read-only toward `python/`, `.env`, `python/data/memory/`, `logs/`,
    `tools/backtest_v1_core.py`, `tools/backtest_htf_bench.py`, and existing
    `data/backtest_cache/backtest_*.json/.csv`.
  - All new caches & artifacts saved under `data/backtest_cache/expanded_36m/`
    and `data/backtest_cache/backtest_m2_expanded_summary.json`.
  - Pure pandas/numpy execution, zero LLM, zero parameter tuning (1-to-1 copy of
    `M2_SQUEEZE_TAIL` from `tools/backtest_htf_bench.py`).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
CACHE_DIR = os.path.join(REPO_ROOT, "data", "backtest_cache")
OOS_CACHE_DIR = os.path.join(CACHE_DIR, "oos_2024_2025")
EXPANDED_CACHE_DIR = os.path.join(CACHE_DIR, "expanded_36m")

INTERVAL_MS_15M = 900_000
INTERVAL_MS_4H = 14_400_000
INTERVAL_MS_1D = 86_400_000
WARMUP_MIN_15M_BARS = 2976  # 31 real closed 15m days before trade eligibility

BASE_SYMBOLS: List[str] = ["BTC-USD", "ETH-USD", "SOL-USD", "ZEC-USD", "HYPE-USD"]

WARMUP_36M_START_MS = int(dt.datetime(2023, 10, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
WARMUP_24M_START_MS = int(dt.datetime(2024, 10, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
Y0_START_MS = int(dt.datetime(2023, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
Y1_START_MS = int(dt.datetime(2024, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)  # == Y0_END_MS
Y1_END_MS = int(dt.datetime(2025, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)    # == Y2_START_MS
Y2_END_MS = int(dt.datetime(2026, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)

TAKER_FEE_PER_SIDE = 0.00035  # 0.07% round-trip
FUNDING_RATE_8H = 0.0001      # 0.01% per 8h held
NATIVE_SL_MIN_NOTIONAL_USD = 101.0
HYBRID_TIER_B_MIN_NOTIONAL_USD = 45.0
NADO_MIN_FEE_NOTIONAL_USD = 100.0


def _build_36_monthly_boundaries_ms() -> List[Tuple[str, int, int]]:
    """Builds exact 36 monthly periods: 2023-11-27 -> 2026-11-27 (27th to 27th UTC)."""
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
class SimConfig:
    run_id: str
    basket_mode: str         # "BASE5" | "EXPANDED"
    cost_mode: str           # "BASE" | "2X_SLIP"
    slippage_per_side: float
    dir_cap: int
    initial_equity: float
    risk_pct: float
    account_mode: str = "STANDARD"  # "STANDARD" | "NADO_120_HYBRID"
    taker_fee_per_side: float = TAKER_FEE_PER_SIDE
    funding_rate_8h: float = FUNDING_RATE_8H


# ---------------------------------------------------------------------------
# 1. Nado Mainnet Universe Discovery + Strict Binance Futures Mapping
# ---------------------------------------------------------------------------
def _skip_reason_for_nado_perp(nado_symbol: str, binance_matches: List[Tuple[str, Dict[str, Any]]]) -> str:
    base = nado_symbol[:-5] if nado_symbol.endswith("-PERP") else nado_symbol
    fx_set = {"EURUSD", "GBPUSD", "USDJPY"}
    commodity_set = {"XAG", "WTI"}
    rwa_stocks_set = {
        "QQQ", "SPY", "AAPL", "AMZN", "GOOGL", "META", "MSFT", "NVDA", "TSLA",
        "AMD", "AVGO", "DELL", "INTC", "MRVL", "MU", "SNDK", "SPCX", "MSTR",
        "CRCL", "NBIS", "HIMS", "LLY", "ORCL", "SKHY", "PENG", "BBX", "ZHIPU",
        "ANTHROPIC",
    }
    if not binance_matches:
        if base in rwa_stocks_set:
            return "RWA/Equity/Pre-IPO PERP (no clean 24/7 Binance USDT perp feed)"
        if base in fx_set:
            return "FX PERP (no Binance USDT perpetual feed)"
        if base in commodity_set:
            return "Commodity PERP (no standard 24/7 Binance USDT CRYPTO PERPETUAL feed)"
        return "No matching Binance Futures USDT PERPETUAL contract"
    parts = [f"{s}(ct={info.get('contractType')},st={info.get('status')})" for s, info in binance_matches]
    return f"Non-clean Binance contract status/type: {', '.join(parts)}"


def fetch_or_load_nado_universe(refresh: bool = False) -> Dict[str, Any]:
    """
    Queries Nado Mainnet read-only (`get_all_product_symbols` + `get_all_engine_markets`)
    and maps every active `*-PERP` against Binance Futures `exchangeInfo` + `ticker/price`.
    Caches result in `data/backtest_cache/expanded_36m/nado_universe_manifest.json`.
    """
    os.makedirs(EXPANDED_CACHE_DIR, exist_ok=True)
    manifest_path = os.path.join(EXPANDED_CACHE_DIR, "nado_universe_manifest.json")
    if os.path.exists(manifest_path) and not refresh:
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    from nado_protocol.client import create_nado_client

    client = create_nado_client("mainnet", None)
    prods = client.market.get_all_product_symbols()
    mkts = client.market.get_all_engine_markets()
    sym_by_id = {int(p.product_id): str(p.symbol) for p in prods}

    sess = requests.Session()
    ex_resp = sess.get("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=20)
    ex_resp.raise_for_status()
    binfo = ex_resp.json()
    px_resp = sess.get("https://fapi.binance.com/fapi/v1/ticker/price", timeout=20)
    px_resp.raise_for_status()
    b_prices = {str(x["symbol"]): float(x["price"]) for x in px_resp.json()}

    all_b_usdt = {
        str(s["symbol"]): s
        for s in binfo.get("symbols", [])
        if s.get("quoteAsset") == "USDT"
    }
    clean_b_perps = {
        sym: info
        for sym, info in all_b_usdt.items()
        if info.get("contractType") == "PERPETUAL" and info.get("status") == "TRADING"
    }

    records: List[Dict[str, Any]] = []
    specs_by_sym: Dict[str, Dict[str, Any]] = {}

    for m in sorted(mkts.perp_products, key=lambda x: int(x.product_id)):
        pid = int(m.product_id)
        nado_sym = sym_by_id.get(pid, f"UNKNOWN-{pid}")
        base = nado_sym[:-5] if nado_sym.endswith("-PERP") else nado_sym
        canon_sym = f"{base}-USD"

        bi = getattr(m, "book_info", None)
        size_inc = float(getattr(bi, "size_increment", 0) or 0) / 1e18
        raw_min_sz = float(getattr(bi, "min_size", 0) or 0) / 1e18
        px_inc = float(getattr(bi, "price_increment_x18", 0) or 0) / 1e18
        oracle_px = float(getattr(m, "oracle_price_x18", 0) or 0) / 1e18

        # Nado contract convention (matches nado_trading_service._get_market_parameters)
        min_notional = raw_min_sz if raw_min_sz >= 10.0 else 100.0
        min_size = size_inc if (raw_min_sz >= 10.0 or raw_min_sz <= 0.0) else raw_min_sz

        candidates = [f"{base}USDT"]
        if base.startswith("k"):
            candidates.append(f"1000{base[1:]}USDT")

        clean_matches = [c for c in candidates if c in clean_b_perps]
        any_matches = [(c, all_b_usdt[c]) for c in candidates if c in all_b_usdt]

        mapped_bsym: Optional[str] = None
        status = "SKIPPED"
        reason = ""
        onboard_ms: Optional[int] = None
        onboard_utc: Optional[str] = None
        price_ratio: Optional[float] = None

        if clean_matches:
            cand_bsym = clean_matches[0]
            b_px = b_prices.get(cand_bsym, 0.0)
            ratio = (oracle_px / b_px) if (oracle_px > 0 and b_px > 0) else 1.0
            if 0.95 <= ratio <= 1.05:
                mapped_bsym = cand_bsym
                status = "MAPPED"
                price_ratio = round(ratio, 5)
                ob_raw = clean_b_perps[cand_bsym].get("onboardDate")
                onboard_ms = int(ob_raw) if ob_raw else None
                if onboard_ms:
                    onboard_utc = dt.datetime.fromtimestamp(onboard_ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                specs_by_sym[canon_sym] = {
                    "symbol": canon_sym,
                    "nado_symbol": nado_sym,
                    "product_id": pid,
                    "binance_symbol": mapped_bsym,
                    "size_increment": size_inc,
                    "price_increment": px_inc,
                    "min_size": min_size,
                    "min_notional": min_notional,
                    "onboard_ms": onboard_ms,
                }
            else:
                reason = f"Price scale mismatch vs {cand_bsym} (ratio={ratio:.4f})"
        else:
            reason = _skip_reason_for_nado_perp(nado_sym, any_matches)

        records.append(
            {
                "product_id": pid,
                "nado_symbol": nado_sym,
                "canonical_symbol": canon_sym,
                "binance_symbol": mapped_bsym,
                "status": status,
                "reason": reason,
                "size_increment": size_inc,
                "min_size": min_size,
                "price_increment": px_inc,
                "min_notional": min_notional,
                "oracle_price": oracle_px,
                "price_ratio": price_ratio,
                "onboard_utc": onboard_utc,
            }
        )

    # Ordering: BASE_SYMBOLS first (preserving exact parity priority), then remaining MAPPED by product_id
    remaining_mapped = [
        r["canonical_symbol"]
        for r in records
        if r["status"] == "MAPPED" and r["canonical_symbol"] not in BASE_SYMBOLS
    ]
    expanded_order = list(BASE_SYMBOLS) + remaining_mapped

    manifest = {
        "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_nado_perps": len(records),
        "mapped_count": len(expanded_order),
        "skipped_count": len(records) - len(expanded_order),
        "expanded_symbol_order": expanded_order,
        "specs_by_symbol": specs_by_sym,
        "records": records,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


# ---------------------------------------------------------------------------
# 2. 36-Month 15m Binance Futures Acquisition & Local Stitching
# ---------------------------------------------------------------------------
_RATE_LOCK = threading.Lock()
_LAST_REQ_TS = [0.0]


def _throttled_get(sess: requests.Session, url: str, params: Dict[str, Any]) -> requests.Response:
    """Rate-limited GET obeying Binance Futures 2400 weight/min (~10 weight per 1500-bar call)."""
    for attempt in range(7):
        with _RATE_LOCK:
            now = time.perf_counter()
            wait = 0.27 - (now - _LAST_REQ_TS[0])
            if wait > 0:
                time.sleep(wait)
            _LAST_REQ_TS[0] = time.perf_counter()
        try:
            resp = sess.get(url, params=params, timeout=25)
            used_w = int(resp.headers.get("X-MBX-USED-WEIGHT-1M", "0") or 0)
            if resp.status_code in (418, 429):
                time.sleep(min(20.0, 2.0 * (attempt + 1)))
                continue
            if used_w > 1950:
                time.sleep(2.5)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            if attempt == 6:
                raise RuntimeError(f"HTTP fetch failed ({params.get('symbol')}): {exc}") from exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Unreachable retry exhaustion for {params.get('symbol')}")


def _fetch_binance_klines_range(
    binance_sym: str,
    start_ms: int,
    end_ms_excl: int,
) -> List[Dict[str, Any]]:
    url = "https://fapi.binance.com/fapi/v1/klines"
    rows: List[Dict[str, Any]] = []
    cur = int(start_ms)
    last_bar_open = int(end_ms_excl - INTERVAL_MS_15M)
    sess = requests.Session()
    while cur <= last_bar_open:
        resp = _throttled_get(
            sess,
            url,
            {
                "symbol": binance_sym,
                "interval": "15m",
                "startTime": cur,
                "endTime": last_bar_open,
                "limit": 1500,
            },
        )
        data = resp.json()
        if not data:
            break
        for k in data:
            open_ms = int(k[0])
            if open_ms < start_ms or open_ms >= end_ms_excl:
                continue
            rows.append(
                {
                    "open_ts_ms": open_ms,
                    "close_ts_ms": open_ms + INTERVAL_MS_15M,
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                    "quote_volume": float(k[7]),
                    "trades": int(k[8]),
                }
            )
        next_cur = int(data[-1][0]) + INTERVAL_MS_15M
        if next_cur <= cur:
            break
        cur = next_cur
    return rows


def _expanded_csv_path(sym: str) -> str:
    return os.path.join(EXPANDED_CACHE_DIR, f"{sym.replace('-', '_')}_15m.csv")


def _stitch_and_validate_bars(raw_rows: List[Dict[str, Any]], sym: str) -> Tuple[pd.DataFrame, int]:
    """Deduplicates, sorts, forward-fills any mid-series exchange downtime gap, verifies continuity=0."""
    dedup: Dict[int, Dict[str, Any]] = {int(r["open_ts_ms"]): r for r in raw_rows}
    keys = sorted(dedup.keys())
    if not keys:
        raise RuntimeError(f"No bars available for {sym}")

    first_open = keys[0]
    filled: List[Dict[str, Any]] = []
    raw_gaps_filled = 0
    for t_ms in range(first_open, Y2_END_MS, INTERVAL_MS_15M):
        if t_ms in dedup:
            filled.append(dedup[t_ms])
        elif filled:
            raw_gaps_filled += 1
            prev_c = float(filled[-1]["close"])
            filled.append(
                {
                    "open_ts_ms": t_ms,
                    "close_ts_ms": t_ms + INTERVAL_MS_15M,
                    "open": prev_c,
                    "high": prev_c,
                    "low": prev_c,
                    "close": prev_c,
                    "volume": 0.0,
                    "quote_volume": 0.0,
                    "trades": 0,
                }
            )
        else:
            raise RuntimeError(f"Missing anchor bar {t_ms} for {sym}")

    df = pd.DataFrame(filled)
    diffs = df["open_ts_ms"].diff().dropna()
    if int((diffs != INTERVAL_MS_15M).sum()) != 0:
        raise RuntimeError(f"Continuity check failed for {sym}")
    return df, raw_gaps_filled


def _prepare_single_symbol_csv(spec: Dict[str, Any], force_refetch: bool = False) -> Tuple[str, Dict[str, Any]]:
    sym = spec["symbol"]
    bsym = spec["binance_symbol"]
    out_csv = _expanded_csv_path(sym)

    if os.path.exists(out_csv) and not force_refetch:
        df = pd.read_csv(out_csv)
        if not df.empty and int(df["close_ts_ms"].iloc[-1]) == Y2_END_MS:
            diffs = df["open_ts_ms"].diff().dropna()
            gaps = int((diffs != INTERVAL_MS_15M).sum())
            if gaps == 0:
                return sym, _summarize_coverage(df, sym, bsym, raw_gaps_filled=0)

    raw_rows: List[Dict[str, Any]] = []
    if sym in BASE_SYMBOLS:
        fname = f"{sym.replace('-', '_')}_15m.csv"
        p_y1 = os.path.join(OOS_CACHE_DIR, fname)
        p_y2 = os.path.join(CACHE_DIR, fname)
        for p in (p_y1, p_y2):
            if os.path.exists(p):
                sub = pd.read_csv(p)
                raw_rows.extend(sub.to_dict("records"))

        earliest_local = min(int(r["open_ts_ms"]) for r in raw_rows) if raw_rows else WARMUP_24M_START_MS
        onboard_ms = int(spec.get("onboard_ms") or WARMUP_36M_START_MS)
        if onboard_ms < earliest_local and earliest_local > WARMUP_36M_START_MS:
            fetch_from = max(WARMUP_36M_START_MS, (onboard_ms // INTERVAL_MS_15M) * INTERVAL_MS_15M)
            if fetch_from < earliest_local:
                raw_rows.extend(_fetch_binance_klines_range(bsym, fetch_from, earliest_local))
    else:
        onboard_ms = int(spec.get("onboard_ms") or WARMUP_36M_START_MS)
        fetch_from = max(WARMUP_36M_START_MS, (onboard_ms // INTERVAL_MS_15M) * INTERVAL_MS_15M)
        raw_rows = _fetch_binance_klines_range(bsym, fetch_from, Y2_END_MS)

    df, raw_gaps_filled = _stitch_and_validate_bars(raw_rows, sym)
    df.to_csv(out_csv, index=False)
    return sym, _summarize_coverage(df, sym, bsym, raw_gaps_filled=raw_gaps_filled)


def _summarize_coverage(df: pd.DataFrame, sym: str, bsym: str, raw_gaps_filled: int) -> Dict[str, Any]:
    n = len(df)
    t0 = dt.datetime.fromtimestamp(int(df["open_ts_ms"].iloc[0]) / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    t1 = dt.datetime.fromtimestamp(int(df["close_ts_ms"].iloc[-1]) / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    ready_ms = int(df["open_ts_ms"].iloc[WARMUP_MIN_15M_BARS]) if n > WARMUP_MIN_15M_BARS else None
    eval_ready_ms = max(Y0_START_MS, ready_ms) if ready_ms is not None else None
    rdy_str = (
        dt.datetime.fromtimestamp(eval_ready_ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        if eval_ready_ms is not None
        else None
    )
    active_bars = (
        int(((df.index >= WARMUP_MIN_15M_BARS) & (df["open_ts_ms"] >= Y0_START_MS)).sum())
        if eval_ready_ms is not None
        else 0
    )
    return {
        "binance_symbol": bsym,
        "first_bar_open_utc": t0,
        "last_bar_close_utc": t1,
        "eval_ready_from_utc": rdy_str,
        "total_bars_15m": int(n),
        "eval_active_bars_15m": active_bars,
        "raw_gaps_filled": int(raw_gaps_filled),
        "continuity_gaps": 0,
    }


def ensure_expanded_36m_datasets(universe: Dict[str, Any], force_refetch: bool = False) -> Dict[str, Dict[str, Any]]:
    os.makedirs(EXPANDED_CACHE_DIR, exist_ok=True)
    dm_path = os.path.join(EXPANDED_CACHE_DIR, "dataset_manifest_36m.json")
    specs = universe["specs_by_symbol"]
    order = universe["expanded_symbol_order"]

    # Check if manifest and all CSVs already exist cleanly
    if os.path.exists(dm_path) and not force_refetch:
        with open(dm_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if all(s in existing and os.path.exists(_expanded_csv_path(s)) for s in order):
            return existing

    # Fetch missing symbols concurrently with adaptive rate limiting
    coverage: Dict[str, Dict[str, Any]] = {}
    todo_specs = [specs[s] for s in order]
    print(f"[Data] Preparing 36M+31d 15m datasets for {len(todo_specs)} MAPPED Nado assets...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_prepare_single_symbol_csv, sp, force_refetch): sp["symbol"] for sp in todo_specs}
        done = 0
        for fut in as_completed(futs):
            sym, cov = fut.result()
            coverage[sym] = cov
            done += 1
            if done % 8 == 0 or done == len(todo_specs):
                print(
                    f"[Data] {done}/{len(todo_specs)} ready (latest={sym}: {cov['first_bar_open_utc']} -> "
                    f"active_from={cov['eval_ready_from_utc']}, bars={cov['total_bars_15m']}, gaps_filled={cov['raw_gaps_filled']})",
                    flush=True,
                )

    ordered_cov = {s: coverage[s] for s in order}
    with open(dm_path, "w", encoding="utf-8") as f:
        json.dump(ordered_cov, f, indent=2, ensure_ascii=False)
    return ordered_cov


def load_raw_15m_map(symbols: List[str], min_open_ms: Optional[int] = None, max_close_ms: Optional[int] = None) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = pd.read_csv(_expanded_csv_path(sym))
        if min_open_ms is not None:
            df = df[df["open_ts_ms"] >= min_open_ms]
        if max_close_ms is not None:
            df = df[df["close_ts_ms"] <= max_close_ms]
        df = df.reset_index(drop=True)
        diffs = df["open_ts_ms"].diff().dropna()
        if int((diffs != INTERVAL_MS_15M).sum()) != 0:
            raise RuntimeError(f"Continuity gap after slice for {sym}")
        out[sym] = df
    return out


# ---------------------------------------------------------------------------
# 3. 1-to-1 Causal Indicator Builder (Exact Mirror of tools/backtest_htf_bench.py)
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
    """Canonical Wilder RMA ATR(period)."""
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


def build_m2_htf_state(df_15m: pd.DataFrame) -> Dict[str, Any]:
    """
    Strictly resamples closed 15m bars -> UTC 4H and UTC 1D bars (closed bars only)
    and computes exact M2_SQUEEZE_TAIL features identically to `backtest_htf_bench.py`.
    """
    if df_15m.empty:
        return {
            "empty": True,
            "ready_open_ts_ms": 10**18,
            "n15": 0,
            "sig_by_4h_close": {},
            "ts4h_to_k": {},
        }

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
        return agg[agg["close_ts_ms"] == (agg["bucket"] + tf_ms)].reset_index(drop=True)

    df_4h = _agg_tf(INTERVAL_MS_4H)
    df_1d = _agg_tf(INTERVAL_MS_1D)

    c1d = df_1d["close"].to_numpy(dtype=np.float64)
    ema21_1d = calc_ema_sma_seed(c1d, 21)
    close_ts_1d = df_1d["close_ts_ms"].to_numpy(dtype=np.int64)

    h4 = df_4h["high"].to_numpy(dtype=np.float64)
    l4 = df_4h["low"].to_numpy(dtype=np.float64)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    close_ts_4h = df_4h["close_ts_ms"].to_numpy(dtype=np.int64)

    atr14_4h = calc_wilder_atr(h4, l4, c4, 14)
    atr20_4h = calc_wilder_atr(h4, l4, c4, 20)
    ema20_4h = calc_ema_sma_seed(c4, 20)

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

    # Precompute causal signal at every closed 4H bar k (depends ONLY on bars <= k and 1D bars <= close_ts_4h[k])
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

    return {
        "empty": False,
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
        "c4": c4,
        "atr14_4h": atr14_4h,
        "sig_by_4h_close": sig_by_4h_close,
    }


def _idx15(sh: Dict[str, Any], ts_open_ms: int) -> Optional[int]:
    if sh.get("empty"):
        return None
    offset = ts_open_ms - sh["first_open_ms"]
    if offset < 0:
        return None
    i = offset // INTERVAL_MS_15M
    if i >= sh["n15"]:
        return None
    return i


# ---------------------------------------------------------------------------
# 4. Chronological Simulation Engine (Standard & Nado $120 Tier A/B Hybrid)
# ---------------------------------------------------------------------------
def _size_order_standard(
    risk_budget: float,
    fill_px: float,
    al_sl: float,
    spec: Dict[str, Any],
    fee_per_side: float,
) -> Optional[Tuple[float, float, str]]:
    """Exact mirror of `backtest_htf_bench.py` sizing (1.5% 1R, floor size_increment, >= min_notional)."""
    sl_dist = abs(fill_px - al_sl)
    eff_loss_per_c = sl_dist + (fill_px + al_sl) * fee_per_side
    if eff_loss_per_c <= 0 or risk_budget <= 0:
        return None
    contracts = _align_contracts_floor(risk_budget / eff_loss_per_c, spec["size_increment"])
    if contracts < spec["min_size"]:
        return None
    planned_risk = contracts * eff_loss_per_c
    if planned_risk > risk_budget * (1.0 + 1e-6):
        return None
    entry_notional = contracts * fill_px
    if entry_notional < spec["min_notional"]:
        return None
    return contracts, planned_risk, ("TIER_A_NATIVE" if entry_notional >= NATIVE_SL_MIN_NOTIONAL_USD else "TIER_B_STD")


def _size_order_nado_120_hybrid(
    risk_budget: float,
    fill_px: float,
    al_sl: float,
    spec: Dict[str, Any],
    fee_per_side: float,
) -> Tuple[Optional[Tuple[float, float, str]], str]:
    """
    Nado $120 account realistic sizing:
      - Uses `math.floor` by real Nado `size_increment`.
      - Enforces minimum taker fee notional `$100.0` per side (`max(notional, 100.0)`).
      - Notional >= $101.0 -> Tier A (native server-side trigger SL).
      - Notional in [$45.0, $101.0) -> Tier B Hybrid Software SL with closed-form 1R min-fee reserve.
      - Notional < $45.0 -> skipped (`SKIP_BELOW_45`).
    """
    sl_dist = abs(fill_px - al_sl)
    if sl_dist <= 0 or risk_budget <= 0:
        return None, "SKIP_INVALID"

    s_inc = float(spec["size_increment"])
    min_sz = float(spec["min_size"])

    def _calc_planned_risk(c_val: float) -> float:
        ent_fn = max(c_val * fill_px, NADO_MIN_FEE_NOTIONAL_USD)
        sl_fn = max(c_val * al_sl, NADO_MIN_FEE_NOTIONAL_USD)
        return c_val * sl_dist + (ent_fn + sl_fn) * fee_per_side

    # 1) Try standard proportional sizing first (matches RiskManager Stage 6)
    eff_prop = sl_dist + (fill_px + al_sl) * fee_per_side
    c_prop = _align_contracts_floor(risk_budget / eff_prop, s_inc)
    prop_notional = c_prop * fill_px
    if prop_notional >= NATIVE_SL_MIN_NOTIONAL_USD and c_prop >= min_sz:
        pr = _calc_planned_risk(c_prop)
        if pr <= risk_budget * (1.0 + 1e-6):
            return (c_prop, pr, "TIER_A_NATIVE"), "OK"

    # 2) Hybrid Tier B [$45, $101) with exact min-fee ($100/side) deduction
    fixed_min_fee_rt = 2.0 * NADO_MIN_FEE_NOTIONAL_USD * fee_per_side
    if risk_budget <= fixed_min_fee_rt:
        return None, "SKIP_FEE_EXCEEDS_RISK"

    c_raw = (risk_budget - fixed_min_fee_rt) / sl_dist
    # If exit notional >= 100 while entry notional < 100 (possible for SHORT where sl > entry)
    if c_raw > 0 and (c_raw * fill_px) < NADO_MIN_FEE_NOTIONAL_USD and (c_raw * al_sl) >= NADO_MIN_FEE_NOTIONAL_USD:
        c_raw = (risk_budget - NADO_MIN_FEE_NOTIONAL_USD * fee_per_side) / (sl_dist + al_sl * fee_per_side)

    contracts = _align_contracts_floor(c_raw, s_inc)
    while contracts > 0 and _calc_planned_risk(contracts) > risk_budget * (1.0 + 1e-6):
        contracts = round(contracts - s_inc, 8)

    if contracts <= 0 or contracts < min_sz:
        return None, "SKIP_BELOW_45"

    entry_notional = contracts * fill_px
    if entry_notional < HYBRID_TIER_B_MIN_NOTIONAL_USD:
        return None, "SKIP_BELOW_45"

    planned_risk = _calc_planned_risk(contracts)
    if planned_risk > risk_budget * (1.0 + 1e-6):
        return None, "SKIP_1R_GUARD"

    tier = "TIER_A_NATIVE" if entry_notional >= NATIVE_SL_MIN_NOTIONAL_USD else "TIER_B_HYBRID"
    return (contracts, planned_risk, tier), "OK"


def run_m2_simulation(
    cfg: SimConfig,
    symbols: List[str],
    htf_by_sym: Dict[str, Dict[str, Any]],
    specs_by_sym: Dict[str, Dict[str, Any]],
    eval_start_ms: int,
    eval_end_ms: int,
    track_36m_months: bool = False,
) -> Dict[str, Any]:
    ref_htf = htf_by_sym["BTC-USD"]
    ref_open = ref_htf["open_ms"]
    ref_close = ref_htf["close_ms"]
    start_idx = int(np.searchsorted(ref_open, eval_start_ms, side="left"))
    end_idx = int(np.searchsorted(ref_open, eval_end_ms, side="left"))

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

    # Year & 36-month boundary MTM equity trackers
    year_bounds = [
        ("Y0", Y0_START_MS, Y1_START_MS),
        ("Y1", Y1_START_MS, Y1_END_MS),
        ("Y2", Y1_END_MS, Y2_END_MS),
    ]
    boundary_timestamps = sorted({eval_start_ms, eval_end_ms, Y0_START_MS, Y1_START_MS, Y1_END_MS, Y2_END_MS})
    if track_36m_months:
        for _, m0, m1 in MONTHLY_36_BOUNDS:
            boundary_timestamps.extend([m0, m1])
        boundary_timestamps = sorted(set(boundary_timestamps))
    mtm_at_boundary: Dict[int, float] = {}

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
        if cfg.account_mode == "NADO_120_HYBRID":
            exit_fee = max(exit_notional, NADO_MIN_FEE_NOTIONAL_USD) * cfg.taker_fee_per_side
        else:
            exit_fee = exit_notional * cfg.taker_fee_per_side

        hold_sec = max(0.0, (close_ms - pos["open_ms"]) / 1000.0)
        funding_cost = (ep * c_cnt) * cfg.funding_rate_8h * (hold_sec / 28800.0)

        entry_fee = pos["entry_fee_usd"]
        entry_slip = pos["entry_slip_usd"]
        total_fee = entry_fee + exit_fee
        total_slip = entry_slip + exit_slip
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
                "run_id": cfg.run_id,
                "symbol": sym,
                "direction": pos["direction"],
                "tier": pos["tier"],
                "open_time_utc": dt.datetime.fromtimestamp(pos["open_ms"] / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "close_time_utc": dt.datetime.fromtimestamp(close_ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "open_ms": pos["open_ms"],
                "close_ms": close_ms,
                "hold_hours": round(hold_sec / 3600.0, 4),
                "signal_close_price": round(pos["signal_px"], 6),
                "entry_price": round(ep, 6),
                "exit_price": round(exit_fill, 6),
                "initial_sl_price": round(pos["initial_sl_price"], 6),
                "final_sl_price": round(pos["sl_price"], 6),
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

    b_set = set(boundary_timestamps)
    if eval_start_ms in b_set:
        mtm_at_boundary[eval_start_ms] = initial_equity

    for r_idx in range(start_idx, end_idx):
        bar_open_ms = int(ref_open[r_idx])
        bar_close_ms = int(ref_close[r_idx])

        # 1) Execute pending entries from previous 4H close on current 15m bar open
        if pending_entries:
            cur_eq = _mtm_equity(bar_open_ms, use_close=False)
            for pend in pending_entries:
                sym = pend["symbol"]
                direction = pend["direction"]
                if sym in active_positions:
                    continue
                same_dir = sum(1 for p in active_positions.values() if p["direction"] == direction)
                if same_dir >= cfg.dir_cap:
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
                spec = specs_by_sym[sym]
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
                if cfg.account_mode == "NADO_120_HYBRID":
                    sized, skip_tag = _size_order_nado_120_hybrid(
                        risk_budget, fill_px, al_sl, spec, cfg.taker_fee_per_side
                    )
                    if sized is None:
                        skip_counts[skip_tag] += 1
                        continue
                    contracts, planned_risk_usd, tier_label = sized
                    entry_notional = contracts * fill_px
                    entry_fee_usd = max(entry_notional, NADO_MIN_FEE_NOTIONAL_USD) * cfg.taker_fee_per_side
                else:
                    sized = _size_order_standard(risk_budget, fill_px, al_sl, spec, cfg.taker_fee_per_side)
                    if sized is None:
                        skip_counts["STD_SIZING_SKIP"] += 1
                        continue
                    contracts, planned_risk_usd, tier_label = sized
                    entry_notional = contracts * fill_px
                    entry_fee_usd = entry_notional * cfg.taker_fee_per_side

                if planned_risk_usd > risk_budget * (1.0 + 1e-6):
                    sanity_1r_violations += 1
                    continue

                trade_seq += 1
                active_positions[sym] = {
                    "trade_id": f"{cfg.run_id}_{trade_seq:05d}",
                    "symbol": sym,
                    "direction": direction,
                    "tier": tier_label,
                    "open_ms": bar_open_ms,
                    "signal_px": pend["signal_px"],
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
                    "peak_px": fill_px,
                    "mfe_r": 0.0,
                }
            pending_entries = []

        if active_positions:
            max_concurrent_positions = max(max_concurrent_positions, len(active_positions))
            gross_notional = sum(p["contracts"] * p["entry_price"] for p in active_positions.values())
            max_gross_notional_usd = max(max_gross_notional_usd, gross_notional)

            # 2) Intrabar 15m SL check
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
                    continue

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

        # 3) On UTC 4H close: update Chandelier Trailing Stop (3.0 ATR14_4H) + evaluate signals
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
                p_inc = float(specs_by_sym[sym]["price_increment"])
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

            if bar_close_ms < eval_end_ms:
                next_pending: List[Dict[str, Any]] = []
                for sym in symbols:
                    if sym in active_positions:
                        continue
                    sig = htf_by_sym[sym]["sig_by_4h_close"].get(bar_close_ms)
                    if sig is not None:
                        direction, signal_px, atr14_v = sig
                        next_pending.append(
                            {
                                "symbol": sym,
                                "direction": direction,
                                "signal_px": signal_px,
                                "atr14_4h": atr14_v,
                            }
                        )
                pending_entries = next_pending

        # Daily MTM equity snapshot & period boundary MTM snapshots
        cur_day = int(bar_close_ms // 86_400_000)
        if bar_close_ms % 86_400_000 == 0 or r_idx == end_idx - 1:
            mtm_eq = _mtm_equity(bar_open_ms, use_close=True)
            if cur_day != last_recorded_day:
                daily_equity.append((cur_day, mtm_eq))
                last_recorded_day = cur_day
            if bar_close_ms in b_set:
                mtm_at_boundary[bar_close_ms] = mtm_eq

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
        si = _idx15(sh, final_bar_open_ms)
        if si is not None:
            _close_pos(sym, pos, float(sh["c15"][si]), final_bar_close_ms, "END_OF_WINDOW")

    metrics = _compute_metrics(
        cfg=cfg,
        trades=closed_trades,
        daily_equity=daily_equity,
        mtm_at_boundary=mtm_at_boundary,
        total_fees=total_fees_paid,
        total_slip=total_slip_paid,
        total_funding=total_funding_paid,
        sanity_1r=sanity_1r_violations,
        sanity_offcandle=sanity_offcandle_entries,
        months_span=(eval_end_ms - eval_start_ms) / (1000.0 * 86400.0 * 30.4375),
        max_concurrent_positions=max_concurrent_positions,
        max_gross_notional_usd=max_gross_notional_usd,
        skip_counts=dict(skip_counts),
        track_36m_months=track_36m_months,
    )

    year_breakdown = []
    for y_lbl, y0, y1 in year_bounds:
        if eval_end_ms <= y0 or eval_start_ms >= y1:
            continue
        sub = [t for t in closed_trades if y0 <= int(t["open_ms"]) < y1]
        eq0 = mtm_at_boundary.get(y0, initial_equity)
        eq1 = mtm_at_boundary.get(y1, cash_equity)
        year_breakdown.append(_summarize_bucket(y_lbl, sub, eq0=eq0, eq1=eq1, initial_eq=initial_equity))

    return {
        "metrics": metrics,
        "trades": closed_trades,
        "by_year": year_breakdown,
        "by_symbol": _build_breakdown(closed_trades, lambda t: t["symbol"]),
        "by_direction": _build_breakdown(closed_trades, lambda t: t["direction"]),
        "by_close_reason": _build_breakdown(closed_trades, lambda t: t["close_reason"]),
        "open_at_end_snapshot": final_open_snapshot,
    }


def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return float(s[m]) if len(s) % 2 == 1 else float(0.5 * (s[m - 1] + s[m]))


def _summarize_bucket(
    label: str,
    sub: List[Dict[str, Any]],
    eq0: Optional[float] = None,
    eq1: Optional[float] = None,
    initial_eq: float = 1000.0,
) -> Dict[str, Any]:
    cnt = len(sub)
    w = sum(1 for x in sub if x["net_pnl_usd"] > 0.0)
    wr = (w / cnt * 100.0) if cnt else 0.0
    sum_w = sum(x["net_pnl_usd"] for x in sub if x["net_pnl_usd"] > 0.0)
    sum_l = sum(abs(x["net_pnl_usd"]) for x in sub if x["net_pnl_usd"] < 0.0)
    pf = (sum_w / sum_l) if sum_l > 0 else (999.0 if sum_w > 0 else 0.0)
    sum_r = sum(float(x["realized_r"]) for x in sub)
    exp_r = (sum_r / cnt) if cnt else 0.0
    net_u = sum(x["net_pnl_usd"] for x in sub)
    out = {
        "bucket": label,
        "trades": cnt,
        "wins": w,
        "wr_pct": round(wr, 2),
        "pf": round(pf, 3),
        "sum_r": round(sum_r, 3),
        "exp_r": round(exp_r, 4),
        "net_pnl_usd": round(net_u, 2),
        "net_pnl_of_initial_pct": round(net_u / initial_eq * 100.0, 2) if initial_eq > 0 else 0.0,
    }
    if eq0 is not None and eq1 is not None and eq0 > 0:
        out["mtm_period_ret_pct"] = round((eq1 - eq0) / eq0 * 100.0, 2)
        out["mtm_eq_start_usd"] = round(eq0, 2)
        out["mtm_eq_end_usd"] = round(eq1, 2)
    return out


def _build_breakdown(trades: List[Dict[str, Any]], key_fn) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in trades:
        buckets[str(key_fn(t))].append(t)
    return [_summarize_bucket(k, buckets[k]) for k in sorted(buckets.keys())]


def _compute_metrics(
    cfg: SimConfig,
    trades: List[Dict[str, Any]],
    daily_equity: List[Tuple[int, float]],
    mtm_at_boundary: Dict[int, float],
    total_fees: float,
    total_slip: float,
    total_funding: float,
    sanity_1r: int,
    sanity_offcandle: int,
    months_span: float,
    max_concurrent_positions: int,
    max_gross_notional_usd: float,
    skip_counts: Dict[str, int],
    track_36m_months: bool,
) -> Dict[str, Any]:
    initial_eq = cfg.initial_equity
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

    net_pnl = sum(t["net_pnl_usd"] for t in trades)
    cum_r = sum(r_vals)
    exp_r = (cum_r / n) if n > 0 else 0.0

    # Ex-Best-Asset (removing single top contributing symbol by cumulative_r)
    by_sym_r: Dict[str, float] = defaultdict(float)
    for t in trades:
        by_sym_r[t["symbol"]] += float(t["realized_r"])
    best_sym = max(by_sym_r.items(), key=lambda kv: kv[1])[0] if by_sym_r else ""
    rem_asset = [t for t in trades if t["symbol"] != best_sym]
    rem_w = sum(t["net_pnl_usd"] for t in rem_asset if t["net_pnl_usd"] > 0.0)
    rem_l = sum(abs(t["net_pnl_usd"]) for t in rem_asset if t["net_pnl_usd"] < 0.0)
    pf_ex_best_asset = (rem_w / rem_l) if rem_l > 0 else (999.0 if rem_w > 0 else 0.0)
    cum_r_ex_best_asset = sum(float(t["realized_r"]) for t in rem_asset)

    # Equity curve drawdowns (closed-trade curve, exact same definition as backtest_htf_bench.py)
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

    # Daily MTM drawdown and Sharpe (sqrt(365))
    daily_sharpe = 0.0
    mtm_max_dd_pct = 0.0
    if len(daily_equity) >= 2:
        rets = []
        prev_eq = initial_eq
        d_peak = initial_eq
        for _, ce in daily_equity:
            if ce > d_peak:
                d_peak = ce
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

    # Monthly 36-period MTM distribution & Monthly Sharpe (sqrt(12))
    monthly_stats: Optional[Dict[str, Any]] = None
    monthly_sharpe = 0.0
    if track_36m_months:
        m_rows = []
        m_rets = []
        for lbl, m0, m1 in MONTHLY_36_BOUNDS:
            eq0 = mtm_at_boundary.get(m0)
            eq1 = mtm_at_boundary.get(m1)
            if eq0 is not None and eq1 is not None and eq0 > 0:
                r_pct = (eq1 - eq0) / eq0 * 100.0
                m_rets.append(r_pct / 100.0)
                m_rows.append({"month": lbl, "ret_pct": round(r_pct, 2), "eq_end_usd": round(eq1, 2)})
        if len(m_rets) >= 2:
            mm = sum(m_rets) / len(m_rets)
            mv = sum((x - mm) ** 2 for x in m_rets) / (len(m_rets) - 1)
            msd = math.sqrt(mv)
            if msd > 1e-12:
                monthly_sharpe = (mm / msd) * math.sqrt(12.0)
        ret_pcts = [r["ret_pct"] for r in m_rows]
        monthly_stats = {
            "months_count": len(m_rows),
            "ge_10_pct_months": sum(1 for x in ret_pcts if x >= 10.0),
            "ge_15_pct_months": sum(1 for x in ret_pcts if x >= 15.0),
            "ge_30_pct_months": sum(1 for x in ret_pcts if x >= 30.0),
            "le_minus_15_pct_months": sum(1 for x in ret_pcts if x <= -15.0),
            "best_month": max(m_rows, key=lambda x: x["ret_pct"]) if m_rows else None,
            "worst_month": min(m_rows, key=lambda x: x["ret_pct"]) if m_rows else None,
            "median_month_pct": round(_median(ret_pcts), 2),
            "positive_months": sum(1 for x in ret_pcts if x > 0.0),
            "series": m_rows,
        }

    sl_pcts = [
        abs(float(t["entry_price"]) - float(t["initial_sl_price"])) / max(1e-9, float(t["entry_price"])) * 100.0
        for t in trades
    ]
    fric_rs = [
        (float(t["total_fee_usd"]) + float(t["slippage_cost_usd"]) + float(t["funding_cost_usd"]))
        / max(1e-9, float(t["planned_risk_usd"]))
        for t in trades
    ]

    tier_a_cnt = sum(1 for t in trades if float(t["notional_usd"]) >= NATIVE_SL_MIN_NOTIONAL_USD)
    tier_b_cnt = sum(1 for t in trades if float(t["notional_usd"]) < NATIVE_SL_MIN_NOTIONAL_USD)

    return {
        "run_id": cfg.run_id,
        "cost_mode": cfg.cost_mode,
        "dir_cap": cfg.dir_cap,
        "risk_pct": round(cfg.risk_pct * 100.0, 2),
        "account_mode": cfg.account_mode,
        "initial_equity_usd": initial_eq,
        "final_equity_usd": round(initial_eq + net_pnl, 4),
        "trades": n,
        "avg_trades_per_month": round(n / max(1.0, round(months_span)), 2),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 3),
        "expectancy_r": round(exp_r, 4),
        "cumulative_r": round(cum_r, 3),
        "avg_win_r": round(avg_win_r, 3),
        "avg_loss_r": round(avg_loss_r, 3),
        "payoff_ratio": round(payoff, 3),
        "max_trade_r": round(max(r_vals) if r_vals else 0.0, 3),
        "trades_ge_3r": sum(1 for r in r_vals if r >= 3.0),
        "trades_ge_5r": sum(1 for r in r_vals if r >= 5.0),
        "median_sl_pct": round(_median(sl_pcts), 3),
        "median_friction_r": round(_median(fric_rs), 4),
        "net_pnl_usd": round(net_pnl, 2),
        "net_pnl_pct": round(net_pnl / initial_eq * 100.0, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "mtm_max_dd_pct": round(mtm_max_dd_pct, 2),
        "max_dd_r": round(max_dd_r, 2),
        "max_consec_losses": max_consec_l,
        "daily_sharpe_365": round(daily_sharpe, 3),
        "monthly_sharpe_12": round(monthly_sharpe, 3),
        "best_asset_symbol": best_sym,
        "best_asset_sum_r": round(by_sym_r.get(best_sym, 0.0), 3),
        "ex_best_asset_sum_r": round(cum_r_ex_best_asset, 3),
        "ex_best_asset_pf": round(pf_ex_best_asset, 3),
        "tier_a_ge_101_count": tier_a_cnt,
        "tier_a_ge_101_pct": round(tier_a_cnt / n * 100.0, 2) if n else 0.0,
        "tier_b_sub_101_count": tier_b_cnt,
        "max_concurrent_positions": max_concurrent_positions,
        "max_gross_notional_usd": round(max_gross_notional_usd, 2),
        "skip_counts": skip_counts,
        "total_fees_usd": round(total_fees, 2),
        "total_slippage_usd": round(total_slip, 2),
        "total_funding_usd": round(total_funding, 2),
        "sanity_1r_violations": sanity_1r,
        "sanity_offcandle_entries": sanity_offcandle,
        "monthly_36m_distribution": monthly_stats,
    }


def _export_csv(run_id: str, trades: List[Dict[str, Any]]) -> str:
    os.makedirs(EXPANDED_CACHE_DIR, exist_ok=True)
    path = os.path.join(EXPANDED_CACHE_DIR, f"trades_{run_id}.csv")
    fields = [
        "trade_id", "run_id", "symbol", "direction", "tier",
        "open_time_utc", "close_time_utc", "hold_hours",
        "signal_close_price", "entry_price", "exit_price",
        "initial_sl_price", "final_sl_price", "atr14_4h",
        "contracts", "notional_usd", "close_reason",
        "gross_pnl_usd", "total_fee_usd", "slippage_cost_usd", "funding_cost_usd",
        "net_pnl_usd", "planned_risk_usd", "realized_r",
        "max_favorable_excursion_r", "equity_after_usd",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(trades)
    return path


# ---------------------------------------------------------------------------
# 5. Parity & Prefix Lookahead Gates
# ---------------------------------------------------------------------------
def verify_block_a_parity(p0_res: Dict[str, Any]) -> Tuple[bool, str]:
    htf_sum_path = os.path.join(CACHE_DIR, "backtest_htf_summary.json")
    with open(htf_sum_path, "r", encoding="utf-8") as f:
        ref_sum = json.load(f)
    ref_m2 = ref_sum["runs"]["M2_SQUEEZE_TAIL_BASE"]
    cur = p0_res["metrics"]

    checks = [
        ("trades", cur["trades"] == ref_m2["trades"], cur["trades"], ref_m2["trades"]),
        ("cumulative_r", abs(cur["cumulative_r"] - ref_m2["cumulative_r"]) <= 1e-4, cur["cumulative_r"], ref_m2["cumulative_r"]),
        ("profit_factor", abs(cur["profit_factor"] - ref_m2["profit_factor"]) <= 1e-4, cur["profit_factor"], ref_m2["profit_factor"]),
        ("final_equity_usd", abs(cur["final_equity_usd"] - ref_m2["final_equity_usd"]) <= 1e-4, cur["final_equity_usd"], ref_m2["final_equity_usd"]),
    ]
    for name, ok, a, b in checks:
        if not ok:
            return False, f"Parity mismatch on {name}: got {a} != expected {b}"
    return True, (
        f"PASS: P0_PARITY_5PAIRS_24M == M2_SQUEEZE_TAIL_BASE "
        f"(trades={cur['trades']}, CumR={cur['cumulative_r']}, PF={cur['profit_factor']}, FinalEq=${cur['final_equity_usd']})"
    )


def verify_prefix_lookahead_e2(
    full_e2_res: Dict[str, Any],
    symbols_expanded: List[str],
    specs_by_sym: Dict[str, Dict[str, Any]],
) -> Tuple[bool, str]:
    """Runs E2_ALL_NADO_36M_CAP33_BASE strictly truncated at Y1_END_MS (2025-11-27 00:00Z)."""
    raw_trunc = load_raw_15m_map(symbols_expanded, max_close_ms=Y1_END_MS)
    htf_trunc = {s: build_m2_htf_state(df) for s, df in raw_trunc.items()}
    cfg_trunc = SimConfig(
        run_id="PREFIX_CHECK_E2_CAP33",
        basket_mode="EXPANDED",
        cost_mode="BASE",
        slippage_per_side=0.0005,
        dir_cap=3,
        initial_equity=1000.0,
        risk_pct=0.015,
    )
    trunc_res = run_m2_simulation(
        cfg_trunc, symbols_expanded, htf_trunc, specs_by_sym,
        eval_start_ms=Y0_START_MS, eval_end_ms=Y1_END_MS, track_36m_months=False
    )

    tm = trunc_res["metrics"]
    if tm["sanity_1r_violations"] != 0 or tm["sanity_offcandle_entries"] != 0:
        return False, f"Prefix sanity failed: 1R={tm['sanity_1r_violations']}, offcandle={tm['sanity_offcandle_entries']}"

    trunc_closed = [t for t in trunc_res["trades"] if t["close_reason"] != "END_OF_WINDOW"]
    full_closed = [t for t in full_e2_res["trades"] if int(t["close_ms"]) <= Y1_END_MS]
    if len(trunc_closed) != len(full_closed):
        return False, f"Prefix closed trade count mismatch: trunc={len(trunc_closed)} != full={len(full_closed)}"

    for idx, (a, b) in enumerate(zip(trunc_closed, full_closed)):
        if (
            a["symbol"] != b["symbol"]
            or a["direction"] != b["direction"]
            or int(a["open_ms"]) != int(b["open_ms"])
            or int(a["close_ms"]) != int(b["close_ms"])
            or abs(float(a["entry_price"]) - float(b["entry_price"])) > 1e-4
            or abs(float(a["exit_price"]) - float(b["exit_price"])) > 1e-4
            or abs(float(a["net_pnl_usd"]) - float(b["net_pnl_usd"])) > 1e-4
        ):
            return False, f"Prefix closed trade #{idx} mismatch: {a} vs {b}"

    trunc_eow = [t for t in trunc_res["trades"] if t["close_reason"] == "END_OF_WINDOW"]
    full_cross = [t for t in full_e2_res["trades"] if int(t["open_ms"]) < Y1_END_MS and int(t["close_ms"]) > Y1_END_MS]
    if len(trunc_eow) != len(full_cross):
        return False, f"Prefix crossing position count mismatch: trunc={len(trunc_eow)} != full={len(full_cross)}"
    for a, b in zip(sorted(trunc_eow, key=lambda x: x["symbol"]), sorted(full_cross, key=lambda x: x["symbol"])):
        if (
            a["symbol"] != b["symbol"]
            or a["direction"] != b["direction"]
            or int(a["open_ms"]) != int(b["open_ms"])
            or abs(float(a["entry_price"]) - float(b["entry_price"])) > 1e-4
            or abs(float(a["contracts"]) - float(b["contracts"])) > 1e-6
        ):
            return False, f"Prefix crossing entry mismatch: {a} vs {b}"

    return True, (
        f"PASS: {len(trunc_closed)} closed trades <= 2025-11-27 + {len(trunc_eow)} crossing positions "
        f"matched bit-exact to $0.0001 (0 lookahead, 0 1R violations, 0 off-candle entries)"
    )


# ---------------------------------------------------------------------------
# 6. Main Runner
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="36M Nado Expanded M2_SQUEEZE_TAIL Stress Test")
    ap.add_argument("--refresh-universe", action="store_true", help="Re-query Nado & Binance market list")
    ap.add_argument("--force-refetch", action="store_true", help="Re-download 15m CSVs into expanded_36m/")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[Init] Fetching Nado Mainnet universe & mapping to Binance Futures USDT PERPs...", flush=True)
    universe = fetch_or_load_nado_universe(refresh=args.refresh_universe)
    symbols_expanded: List[str] = universe["expanded_symbol_order"]
    specs_by_sym: Dict[str, Dict[str, Any]] = universe["specs_by_symbol"]
    print(
        f"[Init] Nado PERPs={universe['total_nado_perps']} -> MAPPED={universe['mapped_count']}, SKIPPED={universe['skipped_count']}",
        flush=True,
    )

    coverage_36m = ensure_expanded_36m_datasets(universe, force_refetch=args.force_refetch)

    # ── Блок А: Mandatory Parity Gate (P0_PARITY_5PAIRS_24M) ──
    print("[Block A] Running P0_PARITY_5PAIRS_24M (Y1+Y2 with 2024-10-27 warmup)...", flush=True)
    raw_p0 = load_raw_15m_map(BASE_SYMBOLS, min_open_ms=WARMUP_24M_START_MS, max_close_ms=Y2_END_MS)
    htf_p0 = {s: build_m2_htf_state(df) for s, df in raw_p0.items()}
    cfg_p0 = SimConfig(
        run_id="P0_PARITY_5PAIRS_24M",
        basket_mode="BASE5",
        cost_mode="BASE",
        slippage_per_side=0.0005,
        dir_cap=2,
        initial_equity=1000.0,
        risk_pct=0.015,
    )
    p0_res = run_m2_simulation(
        cfg_p0, BASE_SYMBOLS, htf_p0, specs_by_sym, eval_start_ms=Y1_START_MS, eval_end_ms=Y2_END_MS
    )
    parity_ok, parity_msg = verify_block_a_parity(p0_res)
    print(f"[Parity] {parity_msg}", flush=True)
    if not parity_ok:
        return 2

    # ── Load full 36M+31d HTF feature state once for all expanded coins ──
    print("[HTF] Building 4H/1D causal indicators for 36M+31d expanded basket...", flush=True)
    raw_36m = load_raw_15m_map(symbols_expanded, min_open_ms=WARMUP_36M_START_MS, max_close_ms=Y2_END_MS)
    htf_36m = {s: build_m2_htf_state(df) for s, df in raw_36m.items()}

    # ── Блок Б: 36-Month Runs (E0, E1, E2, E3 x BASE & 2X_SLIP) ──
    block_b_cfgs: List[SimConfig] = [
        SimConfig("E0_5PAIRS_36M_CAP22_BASE", "BASE5", "BASE", 0.0005, dir_cap=2, initial_equity=1000.0, risk_pct=0.015),
        SimConfig("E0_5PAIRS_36M_CAP22_2X_SLIP", "BASE5", "2X_SLIP", 0.0010, dir_cap=2, initial_equity=1000.0, risk_pct=0.015),
        SimConfig("E1_ALL_NADO_36M_CAP22_BASE", "EXPANDED", "BASE", 0.0005, dir_cap=2, initial_equity=1000.0, risk_pct=0.015),
        SimConfig("E1_ALL_NADO_36M_CAP22_2X_SLIP", "EXPANDED", "2X_SLIP", 0.0010, dir_cap=2, initial_equity=1000.0, risk_pct=0.015),
        SimConfig("E2_ALL_NADO_36M_CAP33_BASE", "EXPANDED", "BASE", 0.0005, dir_cap=3, initial_equity=1000.0, risk_pct=0.015),
        SimConfig("E2_ALL_NADO_36M_CAP33_2X_SLIP", "EXPANDED", "2X_SLIP", 0.0010, dir_cap=3, initial_equity=1000.0, risk_pct=0.015),
        SimConfig("E3_ALL_NADO_36M_CAP44_BASE", "EXPANDED", "BASE", 0.0005, dir_cap=4, initial_equity=1000.0, risk_pct=0.015),
        SimConfig("E3_ALL_NADO_36M_CAP44_2X_SLIP", "EXPANDED", "2X_SLIP", 0.0010, dir_cap=4, initial_equity=1000.0, risk_pct=0.015),
    ]

    block_b_results: Dict[str, Dict[str, Any]] = {}
    for cfg in block_b_cfgs:
        syms = BASE_SYMBOLS if cfg.basket_mode == "BASE5" else symbols_expanded
        res = run_m2_simulation(
            cfg, syms, htf_36m, specs_by_sym,
            eval_start_ms=Y0_START_MS, eval_end_ms=Y2_END_MS, track_36m_months=True
        )
        _export_csv(cfg.run_id, res["trades"])
        block_b_results[cfg.run_id] = res
        m = res["metrics"]
        print(
            f"[{cfg.run_id}] T={m['trades']} ({m['avg_trades_per_month']}/mo) WR={m['win_rate_pct']}% "
            f"PF={m['profit_factor']} ExpR={m['expectancy_r']}R CumR={m['cumulative_r']}R "
            f"Eq=${m['final_equity_usd']} ({m['net_pnl_pct']}%) MaxDD={m['max_dd_pct']}% "
            f"ShD={m['daily_sharpe_365']} ShM={m['monthly_sharpe_12']} ExBest={m['ex_best_asset_sum_r']}R",
            flush=True,
        )

    # Prefix lookahead gate on E2_ALL_NADO_36M_CAP33_BASE
    prefix_ok, prefix_msg = verify_prefix_lookahead_e2(
        block_b_results["E2_ALL_NADO_36M_CAP33_BASE"], symbols_expanded, specs_by_sym
    )
    print(f"[Prefix] {prefix_msg}", flush=True)
    if not prefix_ok:
        return 3

    # ── Select Best Scenario from Block B (BASE) for Block C ($120 Nado Realism) ──
    base_candidates = [cfg.run_id for cfg in block_b_cfgs if cfg.cost_mode == "BASE"]
    best_base_id = max(
        base_candidates,
        key=lambda rid: (
            block_b_results[rid]["metrics"]["net_pnl_usd"],
            block_b_results[rid]["metrics"]["profit_factor"],
        ),
    )
    best_cfg = next(c for c in block_b_cfgs if c.run_id == best_base_id)
    best_syms = BASE_SYMBOLS if best_cfg.basket_mode == "BASE5" else symbols_expanded
    print(f"[Block C] Best BASE Block B scenario selected: {best_base_id} (dir_cap={best_cfg.dir_cap})", flush=True)

    block_c_cfgs = [
        SimConfig(
            "S120_CONSERVATIVE_1_5PCT", best_cfg.basket_mode, "BASE", 0.0005,
            dir_cap=best_cfg.dir_cap, initial_equity=120.0, risk_pct=0.015, account_mode="NADO_120_HYBRID"
        ),
        SimConfig(
            "S120_SPRINT_3_5PCT", best_cfg.basket_mode, "BASE", 0.0005,
            dir_cap=best_cfg.dir_cap, initial_equity=120.0, risk_pct=0.035, account_mode="NADO_120_HYBRID"
        ),
    ]
    block_c_results: Dict[str, Dict[str, Any]] = {}
    for cfg in block_c_cfgs:
        res = run_m2_simulation(
            cfg, best_syms, htf_36m, specs_by_sym,
            eval_start_ms=Y0_START_MS, eval_end_ms=Y2_END_MS, track_36m_months=True
        )
        _export_csv(cfg.run_id, res["trades"])
        block_c_results[cfg.run_id] = res
        m = res["metrics"]
        md = m["monthly_36m_distribution"]
        print(
            f"[{cfg.run_id}] T={m['trades']} WR={m['win_rate_pct']}% PF={m['profit_factor']} "
            f"Final=${m['final_equity_usd']} ({m['net_pnl_pct']}%) MaxDD={m['max_dd_pct']}% "
            f"MaxConsecL={m['max_consec_losses']} >=$101={m['tier_a_ge_101_pct']}% "
            f"Months(+10/+15/+30/-15)={md['ge_10_pct_months']}/{md['ge_15_pct_months']}/{md['ge_30_pct_months']}/{md['le_minus_15_pct_months']}",
            flush=True,
        )

    # Assemble Top-5 / Bottom-5 symbol lists for best BASE scenario and expanded cap=3/cap=2
    best_by_sym_sorted = sorted(
        block_b_results[best_base_id]["by_symbol"], key=lambda x: (-x["sum_r"], -x["net_pnl_usd"])
    )

    summary_out: Dict[str, Any] = {
        "benchmark": "M2_SQUEEZE_TAIL_EXPANDED_NADO_36M",
        "window_utc": {
            "warmup_36m_start": dt.datetime.fromtimestamp(WARMUP_36M_START_MS / 1000, dt.timezone.utc).isoformat(),
            "y0_start": dt.datetime.fromtimestamp(Y0_START_MS / 1000, dt.timezone.utc).isoformat(),
            "y1_start": dt.datetime.fromtimestamp(Y1_START_MS / 1000, dt.timezone.utc).isoformat(),
            "y2_start": dt.datetime.fromtimestamp(Y1_END_MS / 1000, dt.timezone.utc).isoformat(),
            "y2_end": dt.datetime.fromtimestamp(Y2_END_MS / 1000, dt.timezone.utc).isoformat(),
        },
        "sanity_checks": {
            "p0_parity_gate": parity_msg,
            "e2_prefix_lookahead_gate": prefix_msg,
        },
        "universe_summary": {
            "total_nado_perps": universe["total_nado_perps"],
            "mapped_count": universe["mapped_count"],
            "skipped_count": universe["skipped_count"],
            "records": [
                {
                    **rec,
                    "first_bar_open_utc": coverage_36m.get(rec["canonical_symbol"], {}).get("first_bar_open_utc"),
                    "eval_ready_from_utc": coverage_36m.get(rec["canonical_symbol"], {}).get("eval_ready_from_utc"),
                    "eval_active_bars_15m": coverage_36m.get(rec["canonical_symbol"], {}).get("eval_active_bars_15m"),
                    "raw_gaps_filled": coverage_36m.get(rec["canonical_symbol"], {}).get("raw_gaps_filled"),
                }
                for rec in universe["records"]
            ],
        },
        "block_a_parity": {
            "metrics": p0_res["metrics"],
        },
        "block_b_runs": {rid: res["metrics"] for rid, res in block_b_results.items()},
        "block_b_by_year": {rid: res["by_year"] for rid, res in block_b_results.items()},
        "block_b_by_direction": {rid: res["by_direction"] for rid, res in block_b_results.items()},
        "block_b_by_symbol": {rid: res["by_symbol"] for rid, res in block_b_results.items()},
        "best_block_b_base_id": best_base_id,
        "best_block_b_top5_symbols": best_by_sym_sorted[:5],
        "best_block_b_bottom5_symbols": list(reversed(best_by_sym_sorted[-5:])) if len(best_by_sym_sorted) >= 5 else best_by_sym_sorted,
        "block_c_120_realism": {
            "base_scenario": best_base_id,
            "dir_cap": best_cfg.dir_cap,
            "runs": {rid: res["metrics"] for rid, res in block_c_results.items()},
            "by_year": {rid: res["by_year"] for rid, res in block_c_results.items()},
        },
    }

    out_path = os.path.join(CACHE_DIR, "backtest_m2_expanded_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)
    print(f"[Done] Expanded 36M stress test completed in {time.perf_counter() - t0:.2f}s -> {os.path.relpath(out_path, REPO_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
