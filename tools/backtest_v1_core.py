#!/usr/bin/env python3
"""
Offline zero-lookahead 12-month historical backtest of Quantix V1 deterministic core (627d8d1).

Strictly read-only with respect to live bot runtime state (`python/`, `.env`, `python/data/memory/`,
`logs/`) and running background daemons. Uses real production core modules (`RegimeAgent`,
`ScannerAgent`, `CandleAgent`, `OrderBookAgent`, `OIFundingAgent`, `NewsAgent`, `IndicatorAgent`,
`StrategyRouter`, `DeterministicGuard`, `DirectionalQuarantine`, `RiskManager`,
`PartialTPCalculator`, `SentinelAgent`, `TradingPipeline`) under an isolated in-memory clock and
state store, replacing only LLM calls (`CEO`, `Bull`, `Bear`, `Universe`) with deterministic stubs.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import datetime as dt
import gzip
import io
import json
import math
import os
import pickle
import sys
import time as _real_time_mod
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests

# Resolve REPO_ROOT strictly to AI-Futures-Trader-v1-choch regardless of caller CWD
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PYTHON_DIR = os.path.join(REPO_ROOT, "python")
CACHE_DIR = os.path.join(REPO_ROOT, "data", "backtest_cache")

os.chdir(REPO_ROOT)
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

_ORIG_TIME_FN = _real_time_mod.time
_ORIG_SLEEP_FN = _real_time_mod.sleep

# ---------------------------------------------------------------------------
# Universe, Window, and Real Nado Exchange Contract Specs
# ---------------------------------------------------------------------------
SYMBOLS: Dict[str, str] = {
    "BTC-USD": "BTCUSDT",
    "ETH-USD": "ETHUSDT",
    "SOL-USD": "SOLUSDT",
    "ZEC-USD": "ZECUSDT",
    "HYPE-USD": "HYPEUSDT",
}

INTERVAL_MS_15M = 900_000
INTERVAL_MS_1H = 3_600_000
INTERVAL_MS_4H = 14_400_000

# 2025-10-27 00:00:00Z -> 2025-11-27 00:00:00Z warmup (2,976 x 15m bars = 31 days)
# 2025-11-27 00:00:00Z -> 2026-11-27 00:00:00Z eval   (35,040 x 15m bars = 365 days)
WARMUP_START_MS = 1761523200000
EVAL_START_MS = 1764201600000
EVAL_END_MS = 1795737600000  # exclusive close bound (last bar opens 23:45Z, closes 2026-11-27 00:00Z)

# Blind Out-of-Sample (OOS) 2024-10-27 -> 2025-11-27 (non-overlapping prior year)
OOS_CACHE_DIR = os.path.join(CACHE_DIR, "oos_2024_2025")
OOS_WARMUP_START_MS = int(dt.datetime(2024, 10, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
OOS_EVAL_START_MS = int(dt.datetime(2024, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
OOS_EVAL_END_MS = EVAL_START_MS  # exclusive close bound: 2025-11-27 00:00:00Z
OOS_H2_CUTOFF_TS = dt.datetime(2025, 5, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp()
IS_H2_CUTOFF_TS = dt.datetime(2026, 5, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp()
WARMUP_MIN_BARS = 2976

# Exact static Nado Mainnet perpetual product specs
NADO_SPECS: Dict[str, Dict[str, float]] = {
    "BTC-USD": {
        "product_id": 2,
        "size_increment": 0.00005,
        "price_increment": 1.0,
        "min_size": 0.00005,
        "min_notional": 100.0,
        "maintenance_margin_pct": 0.01,
    },
    "ETH-USD": {
        "product_id": 4,
        "size_increment": 0.001,
        "price_increment": 0.01,
        "min_size": 0.001,
        "min_notional": 100.0,
        "maintenance_margin_pct": 0.01,
    },
    "SOL-USD": {
        "product_id": 8,
        "size_increment": 0.1,
        "price_increment": 0.001,
        "min_size": 0.1,
        "min_notional": 100.0,
        "maintenance_margin_pct": 0.0125,
    },
    "HYPE-USD": {
        "product_id": 16,
        "size_increment": 0.1,
        "price_increment": 0.001,
        "min_size": 0.1,
        "min_notional": 100.0,
        "maintenance_margin_pct": 0.025,
    },
    "ZEC-USD": {
        "product_id": 18,
        "size_increment": 0.01,
        "price_increment": 0.01,
        "min_size": 0.01,
        "min_notional": 100.0,
        "maintenance_margin_pct": 0.05,
    },
}

TAKER_FEE_PER_SIDE = 0.00035  # 0.035% per side = 0.07% round-trip
FUNDING_RATE_8H = 0.0001      # conservative -0.01% per 8h held


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    initial_equity: float
    slippage_per_side: float
    use_r_ratchet: bool
    taker_fee_per_side: float = TAKER_FEE_PER_SIDE
    funding_rate_8h: float = FUNDING_RATE_8H
    exit_mode: str = "CURRENT"  # "CURRENT" | "CONVEX_EXITS" | "RAW_SL_TP"
    via_negativa: bool = False
    risk_taker_fee_per_side: Optional[float] = None
    risk_slippage_per_side: Optional[float] = None
    disable_watchlist: bool = False
    disable_booster1: bool = False
    geometry_scale: float = 1.0
    only_trending: bool = False
    dataset_tag: str = "IS_2025_2026"


SCENARIOS: List[ScenarioConfig] = [
    ScenarioConfig("S1_REAL_120", initial_equity=120.0, slippage_per_side=0.0005, use_r_ratchet=True),
    ScenarioConfig("S2_PURE_EDGE_1000", initial_equity=1000.0, slippage_per_side=0.0005, use_r_ratchet=True),
    ScenarioConfig("S3_NO_RATCHET_1000", initial_equity=1000.0, slippage_per_side=0.0005, use_r_ratchet=False),
    ScenarioConfig("S4_STRESS_2X_FRICTION", initial_equity=1000.0, slippage_per_side=0.0010, use_r_ratchet=True),
]

VN_SCENARIOS: List[ScenarioConfig] = [
    ScenarioConfig(
        "VN0_FULL_YEAR_CURRENT",
        initial_equity=1000.0,
        slippage_per_side=0.0005,
        use_r_ratchet=True,
        exit_mode="CURRENT",
        via_negativa=True,
    ),
    ScenarioConfig(
        "VN1_CONVEX_EXITS",
        initial_equity=1000.0,
        slippage_per_side=0.0005,
        use_r_ratchet=False,
        exit_mode="CONVEX_EXITS",
        via_negativa=True,
    ),
    ScenarioConfig(
        "VN2_RAW_SL_TP_ONLY",
        initial_equity=1000.0,
        slippage_per_side=0.0005,
        use_r_ratchet=False,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
    ),
    ScenarioConfig(
        "VN3_RAW_SL_TP_ZERO_FRICTION",
        initial_equity=1000.0,
        slippage_per_side=0.0,
        use_r_ratchet=False,
        taker_fee_per_side=0.0,
        funding_rate_8h=0.0,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
        risk_taker_fee_per_side=TAKER_FEE_PER_SIDE,
        risk_slippage_per_side=0.0005,
    ),
]

EDGE_SCENARIOS: List[ScenarioConfig] = [
    ScenarioConfig(
        "E0_DIRECT_RAW",
        initial_equity=1000.0,
        slippage_per_side=0.0005,
        use_r_ratchet=False,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
        disable_watchlist=True,
        disable_booster1=False,
        geometry_scale=1.0,
    ),
    ScenarioConfig(
        "E1_DIRECT_NO_BOOSTER1",
        initial_equity=1000.0,
        slippage_per_side=0.0005,
        use_r_ratchet=False,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
        disable_watchlist=True,
        disable_booster1=True,
        geometry_scale=1.0,
    ),
    ScenarioConfig(
        "E2_DIRECT_2X_GEOMETRY",
        initial_equity=1000.0,
        slippage_per_side=0.0005,
        use_r_ratchet=False,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
        disable_watchlist=True,
        disable_booster1=True,
        geometry_scale=2.0,
    ),
    ScenarioConfig(
        "E3_E2_STRESS_2X_SLIP",
        initial_equity=1000.0,
        slippage_per_side=0.0010,
        use_r_ratchet=False,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
        disable_watchlist=True,
        disable_booster1=True,
        geometry_scale=2.0,
    ),
]

OOS_SCENARIOS: List[ScenarioConfig] = [
    ScenarioConfig(
        "T0_IS_TRENDING_BASE",
        initial_equity=1000.0,
        slippage_per_side=0.0005,
        use_r_ratchet=False,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
        disable_watchlist=True,
        disable_booster1=True,
        geometry_scale=2.0,
        only_trending=True,
        dataset_tag="IS_2025_2026",
    ),
    ScenarioConfig(
        "T1_IS_TRENDING_2X_SLIP",
        initial_equity=1000.0,
        slippage_per_side=0.0010,
        use_r_ratchet=False,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
        disable_watchlist=True,
        disable_booster1=True,
        geometry_scale=2.0,
        only_trending=True,
        dataset_tag="IS_2025_2026",
    ),
    ScenarioConfig(
        "T2_OOS_TRENDING_BASE",
        initial_equity=1000.0,
        slippage_per_side=0.0005,
        use_r_ratchet=False,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
        disable_watchlist=True,
        disable_booster1=True,
        geometry_scale=2.0,
        only_trending=True,
        dataset_tag="OOS_2024_2025",
    ),
    ScenarioConfig(
        "T3_OOS_TRENDING_2X_SLIP",
        initial_equity=1000.0,
        slippage_per_side=0.0010,
        use_r_ratchet=False,
        exit_mode="RAW_SL_TP",
        via_negativa=True,
        disable_watchlist=True,
        disable_booster1=True,
        geometry_scale=2.0,
        only_trending=True,
        dataset_tag="OOS_2024_2025",
    ),
]


# ---------------------------------------------------------------------------
# 1. Binance Futures Historical 15m Downloader & CSV Cache
# ---------------------------------------------------------------------------
def _fetch_binance_klines_range(
    binance_sym: str,
    start_ms: int,
    end_ms_excl: int,
    interval: str = "15m",
) -> List[Dict[str, Any]]:
    url = "https://fapi.binance.com/fapi/v1/klines"
    rows: List[Dict[str, Any]] = []
    cur = int(start_ms)
    last_bar_open = int(end_ms_excl - INTERVAL_MS_15M)
    sess = requests.Session()
    while cur <= last_bar_open:
        data = None
        for attempt in range(6):
            try:
                resp = sess.get(
                    url,
                    params={
                        "symbol": binance_sym,
                        "interval": interval,
                        "startTime": cur,
                        "endTime": last_bar_open,
                        "limit": 1500,
                    },
                    timeout=20,
                )
                if resp.status_code == 429:
                    _ORIG_SLEEP_FN(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as exc:
                if attempt == 5:
                    raise RuntimeError(f"Failed fetching {binance_sym} @ {cur}: {exc}") from exc
                _ORIG_SLEEP_FN(0.8 * (attempt + 1))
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
        _ORIG_SLEEP_FN(0.03)
    return rows


def _csv_path(symbol: str, base_dir: str = CACHE_DIR) -> str:
    return os.path.join(base_dir, f"{symbol.replace('-', '_')}_15m.csv")


def _load_csv_rows(path: str) -> List[Dict[str, Any]]:
    loaded: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            loaded.append(
                {
                    "open_ts_ms": int(r["open_ts_ms"]),
                    "close_ts_ms": int(r["close_ts_ms"]),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume": float(r["volume"]),
                    "quote_volume": float(r.get("quote_volume", 0.0) or 0.0),
                    "trades": int(float(r.get("trades", 0) or 0)),
                }
            )
    return loaded


def ensure_historical_csvs(force_refetch: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    bars_by_symbol: Dict[str, List[Dict[str, Any]]] = {}
    expected_count = (EVAL_END_MS - WARMUP_START_MS) // INTERVAL_MS_15M

    for sym, bsym in SYMBOLS.items():
        path = _csv_path(sym, CACHE_DIR)
        if os.path.exists(path) and not force_refetch:
            loaded = _load_csv_rows(path)
            if (
                len(loaded) == expected_count
                and loaded[0]["open_ts_ms"] == WARMUP_START_MS
                and loaded[-1]["close_ts_ms"] == EVAL_END_MS
            ):
                bars_by_symbol[sym] = loaded
                continue

        print(f"[Fetch] Downloading {sym} ({bsym}) 15m klines 2025-10-27 -> 2026-11-27...", flush=True)
        raw = _fetch_binance_klines_range(bsym, WARMUP_START_MS, EVAL_END_MS, interval="15m")
        dedup: Dict[int, Dict[str, Any]] = {}
        for row in raw:
            dedup[row["open_ts_ms"]] = row
        sorted_keys = sorted(dedup.keys())
        if not sorted_keys:
            raise RuntimeError(f"Zero bars returned for {sym}")

        # Verify continuity on exact 15m grid; forward-fill only if exchange maintenance gap exists
        filled: List[Dict[str, Any]] = []
        gaps = 0
        for t_ms in range(WARMUP_START_MS, EVAL_END_MS, INTERVAL_MS_15M):
            if t_ms in dedup:
                filled.append(dedup[t_ms])
            elif filled:
                gaps += 1
                prev_c = filled[-1]["close"]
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
                raise RuntimeError(f"Missing initial bar at {t_ms} for {sym}")

        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "open_ts_ms",
                    "close_ts_ms",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_volume",
                    "trades",
                ],
            )
            writer.writeheader()
            writer.writerows(filled)

        t0_str = dt.datetime.fromtimestamp(filled[0]["open_ts_ms"] / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
        t1_str = dt.datetime.fromtimestamp(filled[-1]["close_ts_ms"] / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
        print(f"[Fetch] {sym}: {len(filled)} bars ({t0_str} -> {t1_str} UTC), gaps_filled={gaps}", flush=True)
        bars_by_symbol[sym] = filled

    return bars_by_symbol


def ensure_oos_csvs(force_refetch: bool = False) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """
    Fetches & caches blind OOS 15m Binance Futures candles (2024-10-27 -> 2025-11-27) into
    data/backtest_cache/oos_2024_2025/. Late-listed symbols NEVER get pre-listing synthetic bars;
    they start strictly at their real first Binance Futures candle and require >= 2,976 real warmup bars.
    """
    os.makedirs(OOS_CACHE_DIR, exist_ok=True)
    manifest_path = os.path.join(OOS_CACHE_DIR, "oos_dataset_manifest.json")
    manifest: Dict[str, Any] = {}
    if os.path.exists(manifest_path) and not force_refetch:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = {}

    bars_by_symbol: Dict[str, List[Dict[str, Any]]] = {}
    all_cached = (not force_refetch) and bool(manifest) and all(sym in manifest for sym in SYMBOLS)
    if all_cached:
        for sym in SYMBOLS:
            path = _csv_path(sym, OOS_CACHE_DIR)
            if not os.path.exists(path):
                all_cached = False
                break
            loaded = _load_csv_rows(path)
            if not loaded or loaded[-1]["close_ts_ms"] != OOS_EVAL_END_MS or loaded[0]["open_ts_ms"] < OOS_WARMUP_START_MS:
                all_cached = False
                break
            bars_by_symbol[sym] = loaded
        if all_cached:
            return bars_by_symbol, manifest

    bars_by_symbol = {}
    manifest = {}
    for sym, bsym in SYMBOLS.items():
        path = _csv_path(sym, OOS_CACHE_DIR)
        print(f"[OOS Fetch] Downloading {sym} ({bsym}) 15m klines 2024-10-27 -> 2025-11-27...", flush=True)
        raw = _fetch_binance_klines_range(bsym, OOS_WARMUP_START_MS, OOS_EVAL_END_MS, interval="15m")
        dedup: Dict[int, Dict[str, Any]] = {row["open_ts_ms"]: row for row in raw}
        sorted_keys = sorted(dedup.keys())
        if not sorted_keys:
            raise RuntimeError(f"Zero OOS bars returned for {sym}")

        first_open_ms = sorted_keys[0]
        filled: List[Dict[str, Any]] = []
        gaps = 0
        for t_ms in range(first_open_ms, OOS_EVAL_END_MS, INTERVAL_MS_15M):
            if t_ms in dedup:
                filled.append(dedup[t_ms])
            elif filled:
                gaps += 1
                prev_c = filled[-1]["close"]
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
                raise RuntimeError(f"Missing first bar at {t_ms} for {sym}")

        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "open_ts_ms",
                    "close_ts_ms",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_volume",
                    "trades",
                ],
            )
            writer.writeheader()
            writer.writerows(filled)

        ready_idx = WARMUP_MIN_BARS if len(filled) > WARMUP_MIN_BARS else None
        eval_ready_ms = max(OOS_EVAL_START_MS, filled[ready_idx]["open_ts_ms"]) if ready_idx is not None else None
        active_eval_bars = (
            sum(1 for idx, b in enumerate(filled) if idx >= WARMUP_MIN_BARS and b["open_ts_ms"] >= OOS_EVAL_START_MS)
            if ready_idx is not None
            else 0
        )
        t0_str = dt.datetime.fromtimestamp(filled[0]["open_ts_ms"] / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        t1_str = dt.datetime.fromtimestamp(filled[-1]["close_ts_ms"] / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        rdy_str = (
            dt.datetime.fromtimestamp(eval_ready_ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            if eval_ready_ms is not None
            else None
        )
        manifest[sym] = {
            "binance_symbol": bsym,
            "first_bar_open_utc": t0_str,
            "last_bar_close_utc": t1_str,
            "eval_ready_from_utc": rdy_str,
            "raw_bars": len(sorted_keys),
            "total_bars": len(filled),
            "eval_active_bars": active_eval_bars,
            "gaps_filled": gaps,
            "late_listing": first_open_ms > OOS_WARMUP_START_MS,
        }
        print(
            f"[OOS Fetch] {sym}: total={len(filled)} (raw={len(sorted_keys)}, gaps={gaps}) "
            f"[{t0_str} -> {t1_str} UTC], eval_ready={rdy_str}, active_eval_bars={active_eval_bars}",
            flush=True,
        )
        bars_by_symbol[sym] = filled

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return bars_by_symbol, manifest


# ---------------------------------------------------------------------------
# 2. Causal Candle Slicing & MarketDataService Feature Parity
# ---------------------------------------------------------------------------
class _NullLogger:
    def log_decision(self, *args, **kwargs): pass
    def info(self, *args, **kwargs): pass
    def warning(self, *args, **kwargs): pass
    def error(self, *args, **kwargs): pass
    def debug(self, *args, **kwargs): pass
    def critical(self, *args, **kwargs): pass
    def log_trade(self, *args, **kwargs): pass
    def log_cycle(self, *args, **kwargs): pass
    def __getattr__(self, _name):
        return lambda *args, **kwargs: None


class _CausalHTFIndex:
    """
    O(N) causal pre-aggregator for 1H and 4H candles strictly from closed 15m bars `0..idx`.
    Guarantees bit-identical output to scanning `bars_15m[:idx+1]` and never reads `idx + 1`.
    """

    def __init__(self, bars_15m: List[Dict[str, Any]]):
        self.bars_15m = bars_15m
        self.comp_1h, self.end_1h, self.cur_1h = self._build_tf(bars_15m, INTERVAL_MS_1H)
        self.comp_4h, self.end_4h, self.cur_4h = self._build_tf(bars_15m, INTERVAL_MS_4H)

    @staticmethod
    def _build_tf(
        bars: List[Dict[str, Any]],
        tf_ms: int,
    ) -> Tuple[List[Dict[str, Any]], List[int], List[Optional[Dict[str, Any]]]]:
        completed: List[Dict[str, Any]] = []
        end_pos: List[int] = []
        partials: List[Optional[Dict[str, Any]]] = []
        cur_bk: Optional[int] = None
        agg: Optional[Dict[str, Any]] = None

        for b in bars:
            bk = (b["open_ts_ms"] // tf_ms) * tf_ms
            if cur_bk != bk:
                if agg is not None:
                    completed.append(agg)
                cur_bk = bk
                agg = {
                    "timestamp": bk,
                    "open": b["open"],
                    "high": b["high"],
                    "low": b["low"],
                    "close": b["close"],
                    "volume": b["volume"],
                }
            else:
                assert agg is not None
                agg = {
                    "timestamp": bk,
                    "open": agg["open"],
                    "high": b["high"] if b["high"] > agg["high"] else agg["high"],
                    "low": b["low"] if b["low"] < agg["low"] else agg["low"],
                    "close": b["close"],
                    "volume": agg["volume"] + b["volume"],
                }

            close_ms = b["close_ts_ms"]
            if close_ms % tf_ms == 0:
                completed.append(agg)
                agg = None
                cur_bk = None
                end_pos.append(len(completed))
                partials.append(None)
            else:
                end_pos.append(len(completed))
                partials.append(agg)

        return completed, end_pos, partials

    def window(self, idx: int, tf_ms: int, max_bars: int) -> List[Dict[str, Any]]:
        if tf_ms == INTERVAL_MS_1H:
            comp, end_arr, part_arr = self.comp_1h, self.end_1h, self.cur_1h
        else:
            comp, end_arr, part_arr = self.comp_4h, self.end_4h, self.cur_4h

        end_c = end_arr[idx]
        part = part_arr[idx]
        start_c = max(0, end_c - (max_bars - 1))
        out = list(comp[start_c:end_c])
        if part is not None:
            out.append(part)
        else:
            last_close = self.bars_15m[idx]["close"]
            out.append(
                {
                    "timestamp": self.bars_15m[idx]["close_ts_ms"],
                    "open": last_close,
                    "high": last_close,
                    "low": last_close,
                    "close": last_close,
                    "volume": 0.0,
                }
            )
        return out[-max_bars:]


def build_causal_15m_window(bars_15m: List[Dict[str, Any]], end_idx: int, max_bars: int = 250) -> List[Dict[str, Any]]:
    """Returns `max_bars - 1` closed 15m candles up to `end_idx` plus a 0s forming stub at `close_ts_ms`."""
    start_idx = max(0, end_idx - (max_bars - 2))
    out = [
        {
            "timestamp": b["open_ts_ms"],
            "open": b["open"],
            "high": b["high"],
            "low": b["low"],
            "close": b["close"],
            "volume": b["volume"],
        }
        for b in bars_15m[start_idx : end_idx + 1]
    ]
    last_b = bars_15m[end_idx]
    c_px = last_b["close"]
    out.append(
        {
            "timestamp": last_b["close_ts_ms"],
            "open": c_px,
            "high": c_px,
            "low": c_px,
            "close": c_px,
            "volume": 0.0,
        }
    )
    return out[-max_bars:]


def _compute_static_features_worker(args: Tuple[str, List[Dict[str, Any]], List[int]]) -> Tuple[str, Dict[int, Dict[str, Any]]]:
    """
    Worker computing real unmodified `MarketDataService` indicator & MTF scalar dictionaries
    strictly on causal prefixes `bars_15m[:idx+1]` for a single symbol.
    """
    sym, bars_15m, indices = args
    os.chdir(REPO_ROOT)
    if PYTHON_DIR not in sys.path:
        sys.path.insert(0, PYTHON_DIR)

    import asyncio as _aio
    import time as _t
    from services.market_data_service import MarketDataService
    from core.config import config

    _t.time = lambda: _local_ts[0]
    _local_ts = [float(bars_15m[0]["close_ts_ms"]) / 1000.0]

    htf_idx = _CausalHTFIndex(bars_15m)
    orig_engine = getattr(config, "TRADING_ENGINE", "NADO")
    orig_nado_live = bool(getattr(config, "NADO_LIVE_TRADING_ENABLED", False))
    config.TRADING_ENGINE = "OFFLINE_BACKTEST"
    config.NADO_LIVE_TRADING_ENABLED = False
    try:
        mds = MarketDataService(logger=_NullLogger())
    finally:
        config.TRADING_ENGINE = orig_engine
        config.NADO_LIVE_TRADING_ENABLED = orig_nado_live
    mds.nado_client = None
    mds.is_nado = True

    cur_slices: Dict[int, List[Dict[str, Any]]] = {}

    async def _fake_nado(_sym: str, interval_min: int, limit: int) -> List[Dict[str, Any]]:
        return cur_slices[interval_min][-limit:]

    async def _fake_ob(_sym: str) -> Dict[str, Any]:
        px = cur_slices[15][-1]["close"]
        return {"best_bid": px * 0.9999, "best_ask": px * 1.0001, "mid_price": px, "spread_pct": 0.02, "imbalance": 0.0, "timestamp": _local_ts[0]}

    async def _fake_oi(_sym: str) -> Dict[str, Any]:
        return {"open_interest": 1_000_000.0, "open_interest_usd": 1_000_000.0, "open_interest_trend": "FLAT", "funding_rate": FUNDING_RATE_8H, "funding_rate_hourly": FUNDING_RATE_8H / 8.0, "timestamp": _local_ts[0]}

    async def _fake_news(_sym: str) -> Dict[str, Any]:
        return {"sentiment": "NEUTRAL", "sentiment_score": 50.0, "fear_greed_index": 50}

    async def _fake_margin(_sym: str) -> Dict[str, Any]:
        return {"maintenance_margin_pct": NADO_SPECS[sym]["maintenance_margin_pct"]}

    mds._fetch_nado_candles = _fake_nado
    mds.fetch_order_book = _fake_ob
    mds.fetch_oi_funding = _fake_oi
    mds.fetch_news_sentiment = _fake_news
    mds.fetch_margin_requirements = _fake_margin

    async def _run_all() -> Dict[int, Dict[str, Any]]:
        results: Dict[int, Dict[str, Any]] = {}
        for idx in indices:
            decision_ts = bars_15m[idx]["close_ts_ms"] / 1000.0
            _local_ts[0] = decision_ts
            mds._candle_cache.clear()
            cur_slices[15] = build_causal_15m_window(bars_15m, idx, 250)
            cur_slices[60] = htf_idx.window(idx, INTERVAL_MS_1H, 250)
            cur_slices[240] = htf_idx.window(idx, INTERVAL_MS_4H, 250)
            md = await mds.fetch_all_market_data(sym)
            mtf = md.get("multi_timeframe", {})
            pd_dict = md.get("price_data", {})
            results[idx] = {
                "indicators": md.get("indicators", {}),
                "volatility_metrics": md.get("volatility_metrics", {}),
                "trend_15m": mtf.get("trend_15m", "NEUTRAL"),
                "trend_1h": mtf.get("trend_1h", "NEUTRAL"),
                "trend_4h": mtf.get("trend_4h", "NEUTRAL"),
                "mtf_alignment": mtf.get("mtf_alignment", "MIXED_CHOP"),
                "recent_volume": pd_dict.get("recent_volume", 0.0),
                "pd_trend": pd_dict.get("trend", "NEUTRAL"),
            }
        return results

    loop = _aio.new_event_loop()
    try:
        out = loop.run_until_complete(_run_all())
    finally:
        loop.close()
    return sym, out


def _feature_cache_path(eval_start_idx: int, eval_end_idx: int) -> str:
    return os.path.join(CACHE_DIR, f"features_30m_{eval_start_idx}_{eval_end_idx}.pkl.gz")


def build_or_load_30m_feature_cache(
    bars_by_symbol: Dict[str, List[Dict[str, Any]]],
    eval_start_idx: int,
    eval_end_idx: int,
    use_disk_cache: bool = True,
    cache_path_override: Optional[str] = None,
    eval_start_ms_bound: int = EVAL_START_MS,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    cache_path = cache_path_override or _feature_cache_path(eval_start_idx, eval_end_idx)
    if use_disk_cache and os.path.exists(cache_path):
        with gzip.open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, dict) and all(s in cached for s in bars_by_symbol):
            return cached

    # Compute causal 30m indices per symbol (each symbol requires >= 2,976 real closed warmup bars before entry)
    sym_indices_map: Dict[str, List[int]] = {}
    total_snapshots = 0
    for sym, sym_bars in bars_by_symbol.items():
        s_indices = [
            idx
            for idx in range(WARMUP_MIN_BARS, len(sym_bars))
            if sym_bars[idx]["open_ts_ms"] >= eval_start_ms_bound
            and (sym_bars[idx]["close_ts_ms"] // 1000) % 1800 == 0
        ]
        # Respect explicit eval_end_idx bound when running truncated IS/prefix slices
        if cache_path_override is None and len(sym_bars) >= eval_end_idx and sym_bars[0]["open_ts_ms"] == WARMUP_START_MS:
            s_indices = [i for i in s_indices if eval_start_idx <= i < eval_end_idx]
        sym_indices_map[sym] = s_indices
        total_snapshots += len(s_indices)

    print(
        f"[Features] Precomputing real MarketDataService snapshots ({total_snapshots} total across {len(bars_by_symbol)} pairs, "
        f"causal prefixes only)...",
        flush=True,
    )
    t0 = _real_time_mod.perf_counter()
    features: Dict[str, Dict[int, Dict[str, Any]]] = {sym: {} for sym in bars_by_symbol}
    tasks: List[Tuple[str, List[Dict[str, Any]], List[int]]] = []
    for sym, s_indices in sym_indices_map.items():
        if not s_indices:
            continue
        n_chunks = 3 if len(s_indices) >= 3000 else 1
        if n_chunks == 1:
            tasks.append((sym, bars_by_symbol[sym], s_indices))
        else:
            step = math.ceil(len(s_indices) / n_chunks)
            for k in range(0, len(s_indices), step):
                tasks.append((sym, bars_by_symbol[sym], s_indices[k : k + step]))

    workers = min(len(tasks), max(1, os.cpu_count() or 2))
    if workers > 1 and total_snapshots > 400:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_compute_static_features_worker, t) for t in tasks]
            for fut in as_completed(futs):
                sym, sym_map = fut.result()
                features[sym].update(sym_map)
                if len(features[sym]) == len(sym_indices_map[sym]):
                    print(f"[Features]   {sym}: {len(features[sym])} snapshots ready ({_real_time_mod.perf_counter() - t0:.1f}s)", flush=True)
    else:
        for t in tasks:
            sym, sym_map = _compute_static_features_worker(t)
            features[sym].update(sym_map)

    if use_disk_cache:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp_path = cache_path + ".tmp"
        with gzip.open(tmp_path, "wb", compresslevel=3) as f:
            pickle.dump(features, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
        print(f"[Features] Cached to {os.path.relpath(cache_path, REPO_ROOT)} in {_real_time_mod.perf_counter() - t0:.1f}s", flush=True)

    return features


# ---------------------------------------------------------------------------
# 3. In-Memory Sandbox & Clock Isolation (Zero Live File Touch)
# ---------------------------------------------------------------------------
class _BacktestSandbox:
    """Isolates time.time, StateStore, diagnostics, and DirectionalQuarantine strictly in RAM."""

    def __init__(self, initial_equity: float):
        self.initial_equity = initial_equity
        self.mem_store: Dict[str, Any] = {
            "data/memory/trade_journal.json": [],
            "data/memory/pullback_watchlist.json": {},
            "data/memory/regime_state.json": {},
            "data/memory/directional_quarantine.json": {},
            "data/memory/diagnostics.json": {},
        }
        self.clock_ts: float = float(EVAL_START_MS) / 1000.0
        self.decision_snapshots: List[Dict[str, Any]] = []
        self._saved_patches: Dict[str, Any] = {}

    def _norm_key(self, filepath: str) -> str:
        s = str(filepath).replace("\\", "/")
        if "data/memory/" in s:
            return "data/memory/" + s.split("data/memory/", 1)[1]
        if s.startswith("python/"):
            return s[7:]
        return s

    def set_time(self, ts_sec: float) -> None:
        self.clock_ts = float(ts_sec)

    def __enter__(self) -> "_BacktestSandbox":
        import asyncio as asyncio_mod
        import time as time_mod
        from core.config import config
        from core.state_store import StateStore
        from core.diagnostics import tracker
        from core.directional_quarantine import directional_quarantine
        import agents.sentinel_agent as sentinel_mod

        self._saved_patches = {
            "time_fn": time_mod.time,
            "asyncio_sleep": asyncio_mod.sleep,
            "StateStore_load": StateStore.load,
            "StateStore_save": StateStore.save,
            "tracker_load": tracker._load_stats,
            "tracker_save": tracker._save_stats,
            "tracker_snap": tracker.record_decision_snapshot,
            "tracker_stats": deepcopy(tracker.stats),
            "r_ratchet": sentinel_mod._compute_r_ratchet_floor,
            "cfg_profile": config.TRADING_PROFILE,
            "cfg_antibot": config.ANTI_BOT_MODE,
            "cfg_shadow": config.SHADOW_MODE,
            "cfg_autopred": getattr(config, "AUTO_PREDATOR_SWITCH", False),
            "cfg_fastdebate": getattr(config, "FAST_DEBATE_BYPASS", False),
            "cfg_partial_mode": getattr(config, "PARTIAL_TP_MODE", "2_TIER"),
            "cfg_block_d": getattr(config, "BLOCK_COHORT_D_TRADES", True),
            "cfg_starting": getattr(config, "STARTING_BALANCE", 120.0),
        }

        sandbox = self
        orig_aio_sleep = asyncio_mod.sleep

        def _fake_time() -> float:
            return sandbox.clock_ts

        async def _fast_async_sleep(_delay: float, result: Any = None) -> Any:
            return await orig_aio_sleep(0, result=result)

        @classmethod  # type: ignore[misc]
        def _mem_load(cls, filepath: str, default: Any = None) -> Any:
            key = sandbox._norm_key(filepath)
            if key in sandbox.mem_store:
                val = sandbox.mem_store[key]
                # Closed trade_journal entries are write-once immutable; avoid O(N) deepcopy on every cycle
                if key == "data/memory/trade_journal.json" and isinstance(val, list):
                    return list(val)
                return deepcopy(val)
            return deepcopy(default)

        @classmethod  # type: ignore[misc]
        def _mem_save(cls, filepath: str, data: Any) -> None:
            key = sandbox._norm_key(filepath)
            if key == "data/memory/trade_journal.json" and isinstance(data, list):
                sandbox.mem_store[key] = list(data)
            else:
                sandbox.mem_store[key] = deepcopy(data)

        time_mod.time = _fake_time
        asyncio_mod.sleep = _fast_async_sleep  # type: ignore[assignment]
        StateStore.load = _mem_load  # type: ignore[assignment]
        StateStore.save = _mem_save  # type: ignore[assignment]

        tracker._load_stats = lambda: None  # type: ignore[method-assign]
        tracker._save_stats = lambda: None  # type: ignore[method-assign]
        tracker.record_decision_snapshot = lambda snap, filepath="": None  # type: ignore[method-assign]
        tracker.stats = {
            "total_scans": 0,
            "trades_executed": 0,
            "execution_failed": 0,
            "win_trades": 0,
            "loss_trades": 0,
            "breakeven_trades": 0,
            "total_pnl_usd": 0.0,
            "rejections": defaultdict(int),
        }

        # Reset DirectionalQuarantine cleanly in RAM
        directional_quarantine.reset_quarantine()

        # Match live v1-choch config exactly (never touch live .env)
        config.TRADING_PROFILE = "BALANCED"
        config.ANTI_BOT_MODE = False
        config.AUTO_PREDATOR_SWITCH = False
        config.FAST_DEBATE_BYPASS = False
        config.SHADOW_MODE = True
        config.PARTIAL_TP_MODE = "2_TIER"
        config.BLOCK_COHORT_D_TRADES = True
        config.STARTING_BALANCE = self.initial_equity
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        import asyncio as asyncio_mod
        import time as time_mod
        from core.config import config
        from core.state_store import StateStore
        from core.diagnostics import tracker
        from core.directional_quarantine import directional_quarantine
        import agents.sentinel_agent as sentinel_mod

        p = self._saved_patches
        time_mod.time = p["time_fn"]
        asyncio_mod.sleep = p["asyncio_sleep"]
        StateStore.load = p["StateStore_load"]
        StateStore.save = p["StateStore_save"]
        tracker._load_stats = p["tracker_load"]
        tracker._save_stats = p["tracker_save"]
        tracker.record_decision_snapshot = p["tracker_snap"]
        tracker.stats = p["tracker_stats"]
        sentinel_mod._compute_r_ratchet_floor = p["r_ratchet"]

        config.TRADING_PROFILE = p["cfg_profile"]
        config.ANTI_BOT_MODE = p["cfg_antibot"]
        config.SHADOW_MODE = p["cfg_shadow"]
        config.AUTO_PREDATOR_SWITCH = p["cfg_autopred"]
        config.FAST_DEBATE_BYPASS = p["cfg_fastdebate"]
        config.PARTIAL_TP_MODE = p["cfg_partial_mode"]
        config.BLOCK_COHORT_D_TRADES = p["cfg_block_d"]
        config.STARTING_BALANCE = p["cfg_starting"]
        directional_quarantine._stopouts = {}


# ---------------------------------------------------------------------------
# 4. Deterministic Offline MarketData Provider & Agent Stubs
# ---------------------------------------------------------------------------
class HistoricalMarketDataProvider:
    """Serves causally valid `market_data` snapshots matching `MarketDataService` schema 100%."""

    def __init__(
        self,
        bars_by_symbol: Dict[str, List[Dict[str, Any]]],
        cached_30m: Optional[Dict[str, Dict[int, Dict[str, Any]]]],
        slippage_per_side: float,
        taker_fee_per_side: float,
    ):
        self.bars_by_symbol = bars_by_symbol
        self.ref_sym = "BTC-USD" if "BTC-USD" in bars_by_symbol else next(iter(bars_by_symbol))
        self.ref_bars = bars_by_symbol[self.ref_sym]
        self.htf_indices: Dict[str, _CausalHTFIndex] = {
            sym: _CausalHTFIndex(bars) for sym, bars in bars_by_symbol.items() if bars
        }
        self._same_grid: Dict[str, bool] = {
            sym: (
                len(bars) == len(self.ref_bars)
                and bool(bars)
                and bars[0]["open_ts_ms"] == self.ref_bars[0]["open_ts_ms"]
            )
            for sym, bars in bars_by_symbol.items()
        }
        self._ts_to_local_idx: Dict[str, Dict[int, int]] = {
            sym: ({} if self._same_grid.get(sym) else {b["close_ts_ms"]: i for i, b in enumerate(bars)})
            for sym, bars in bars_by_symbol.items()
        }
        self.cached_30m = cached_30m or {}
        self.slippage_per_side = float(slippage_per_side)
        self.taker_fee_per_side = float(taker_fee_per_side)
        self.cur_idx: int = 0
        self._ondemand_mds = None
        self._ondemand_slices: Dict[int, List[Dict[str, Any]]] = {}
        self._ondemand_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}

    def _local_idx(self, symbol: str, ref_idx: Optional[int] = None) -> Optional[int]:
        r_idx = self.cur_idx if ref_idx is None else ref_idx
        if symbol not in self.bars_by_symbol or not self.bars_by_symbol[symbol]:
            return None
        if self._same_grid.get(symbol):
            return r_idx if 0 <= r_idx < len(self.bars_by_symbol[symbol]) else None
        close_ms = self.ref_bars[r_idx]["close_ts_ms"]
        return self._ts_to_local_idx[symbol].get(close_ms)

    def is_symbol_ready(self, symbol: str, ref_idx: Optional[int] = None) -> bool:
        l_idx = self._local_idx(symbol, ref_idx)
        return l_idx is not None and l_idx >= WARMUP_MIN_BARS

    def _get_ondemand_mds(self):
        if self._ondemand_mds is None:
            from services.market_data_service import MarketDataService
            from core.config import config

            orig_engine = getattr(config, "TRADING_ENGINE", "NADO")
            orig_nado_live = bool(getattr(config, "NADO_LIVE_TRADING_ENABLED", False))
            config.TRADING_ENGINE = "OFFLINE_BACKTEST"
            config.NADO_LIVE_TRADING_ENABLED = False
            try:
                mds = MarketDataService(logger=_NullLogger())
            finally:
                config.TRADING_ENGINE = orig_engine
                config.NADO_LIVE_TRADING_ENABLED = orig_nado_live
            mds.nado_client = None
            mds.is_nado = True
            provider = self

            async def _fake_nado(_sym: str, interval_min: int, limit: int) -> List[Dict[str, Any]]:
                return provider._ondemand_slices[interval_min][-limit:]

            async def _fake_ob(_sym: str) -> Dict[str, Any]:
                px = provider._ondemand_slices[15][-1]["close"]
                return {"best_bid": px * 0.9999, "best_ask": px * 1.0001, "mid_price": px, "spread_pct": 0.02, "imbalance": 0.0, "timestamp": provider.current_ts_sec()}

            async def _fake_oi(_sym: str) -> Dict[str, Any]:
                return {"open_interest": 1_000_000.0, "open_interest_usd": 1_000_000.0, "open_interest_trend": "FLAT", "funding_rate": FUNDING_RATE_8H, "funding_rate_hourly": FUNDING_RATE_8H / 8.0, "timestamp": provider.current_ts_sec()}

            async def _fake_news(_sym: str) -> Dict[str, Any]:
                return {"sentiment": "NEUTRAL", "sentiment_score": 50.0, "fear_greed_index": 50}

            async def _fake_margin(sym: str) -> Dict[str, Any]:
                return {"maintenance_margin_pct": NADO_SPECS[sym]["maintenance_margin_pct"]}

            mds._fetch_nado_candles = _fake_nado
            mds.fetch_order_book = _fake_ob
            mds.fetch_oi_funding = _fake_oi
            mds.fetch_news_sentiment = _fake_news
            mds.fetch_margin_requirements = _fake_margin
            self._ondemand_mds = mds
        return self._ondemand_mds

    def current_ts_sec(self) -> float:
        return float(self.ref_bars[self.cur_idx]["close_ts_ms"]) / 1000.0

    def current_price(self, symbol: str) -> float:
        l_idx = self._local_idx(symbol)
        if l_idx is None:
            raise KeyError(f"Symbol {symbol} has no bar at ref_idx={self.cur_idx}")
        return float(self.bars_by_symbol[symbol][l_idx]["close"])

    def current_bar(self, symbol: str) -> Dict[str, Any]:
        l_idx = self._local_idx(symbol)
        if l_idx is None:
            raise KeyError(f"Symbol {symbol} has no bar at ref_idx={self.cur_idx}")
        return self.bars_by_symbol[symbol][l_idx]

    async def fetch_active_perps(self, limit: int = 30) -> List[Dict[str, Any]]:
        out = [
            {"symbol": sym, "price": self.current_price(sym)}
            for sym in SYMBOLS
            if self.is_symbol_ready(sym)
        ]
        return out[:limit]

    async def fetch_order_book(self, symbol: str) -> Dict[str, Any]:
        px = self.current_price(symbol)
        return {
            "best_bid": round(px * 0.9999, 8),
            "best_ask": round(px * 1.0001, 8),
            "mid_price": px,
            "spread_pct": 0.02,
            "imbalance": 0.0,
            "timestamp": self.current_ts_sec(),
        }

    async def fetch_ohlcv(self, symbol: str, timeframe: str = "15m", limit: int = 20) -> Dict[str, Any]:
        bars = self.bars_by_symbol[symbol]
        l_idx = self._local_idx(symbol)
        if l_idx is None:
            raise KeyError(f"Symbol {symbol} has no OHLCV bar at ref_idx={self.cur_idx}")
        win = build_causal_15m_window(bars, l_idx, max_bars=max(20, limit))
        cur_px = bars[l_idx]["close"]
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "candles_20": win[-20:],
            "current_price": cur_px,
            "timestamp": self.current_ts_sec(),
            "recent_volume": bars[l_idx]["volume"],
            "trend": "NEUTRAL",
        }

    async def _get_scalar_bundle(self, symbol: str, idx: int) -> Dict[str, Any]:
        sym_cache = self.cached_30m.get(symbol)
        if sym_cache is not None and idx in sym_cache:
            return sym_cache[idx]
        od_key = (symbol, idx)
        if od_key in self._ondemand_cache:
            return self._ondemand_cache[od_key]

        mds = self._get_ondemand_mds()
        mds._candle_cache.clear()
        bars = self.bars_by_symbol[symbol]
        htf = self.htf_indices[symbol]
        self._ondemand_slices[15] = build_causal_15m_window(bars, idx, 250)
        self._ondemand_slices[60] = htf.window(idx, INTERVAL_MS_1H, 250)
        self._ondemand_slices[240] = htf.window(idx, INTERVAL_MS_4H, 250)
        md = await mds.fetch_all_market_data(symbol)
        mtf = md.get("multi_timeframe", {})
        pd_d = md.get("price_data", {})
        bundle = {
            "indicators": md.get("indicators", {}),
            "volatility_metrics": md.get("volatility_metrics", {}),
            "trend_15m": mtf.get("trend_15m", "NEUTRAL"),
            "trend_1h": mtf.get("trend_1h", "NEUTRAL"),
            "trend_4h": mtf.get("trend_4h", "NEUTRAL"),
            "mtf_alignment": mtf.get("mtf_alignment", "MIXED_CHOP"),
            "recent_volume": pd_d.get("recent_volume", 0.0),
            "pd_trend": pd_d.get("trend", "NEUTRAL"),
        }
        # Bound ondemand RAM usage cleanly
        if len(self._ondemand_cache) > 4096:
            self._ondemand_cache.clear()
        self._ondemand_cache[od_key] = bundle
        return bundle

    async def fetch_all_market_data(self, symbol: str) -> Dict[str, Any]:
        idx = self._local_idx(symbol)
        if idx is None:
            raise KeyError(f"Symbol {symbol} not active/listed at ref_idx={self.cur_idx}")
        bars = self.bars_by_symbol[symbol]
        ts_sec = float(bars[idx]["close_ts_ms"]) / 1000.0
        cur_px = float(bars[idx]["close"])
        bundle = await self._get_scalar_bundle(symbol, idx)

        htf = self.htf_indices[symbol]
        c_15m = build_causal_15m_window(bars, idx, 60)
        c_1h = htf.window(idx, INTERVAL_MS_1H, 60)
        c_4h = htf.window(idx, INTERVAL_MS_4H, 60)
        spec = NADO_SPECS[symbol]

        return {
            "exchange": "NADO",
            "symbol": symbol,
            "multi_timeframe": {
                "trend_15m": bundle["trend_15m"],
                "trend_1h": bundle["trend_1h"],
                "trend_4h": bundle["trend_4h"],
                "mtf_alignment": bundle["mtf_alignment"],
                "tf_15m": {"candles": c_15m, "current_price": cur_px},
                "tf_1h": {"candles": c_1h, "current_price": cur_px},
                "tf_4h": {"candles": c_4h, "current_price": cur_px},
            },
            "price_data": {
                "symbol": symbol,
                "timeframe": "15m",
                "current_price": cur_px,
                "candles_20": c_15m[-20:],
                "recent_volume": bundle["recent_volume"],
                "trend": bundle["pd_trend"],
                "timestamp": ts_sec,
            },
            "order_book_data": {
                "best_bid": round(cur_px * 0.9999, 8),
                "best_ask": round(cur_px * 1.0001, 8),
                "mid_price": cur_px,
                "spread_pct": 0.02,
                "imbalance": 0.0,
                "timestamp": ts_sec,
            },
            "derivatives_data": {
                "open_interest": 1_000_000.0,
                "open_interest_usd": 1_000_000.0,
                "open_interest_trend": "FLAT",
                "funding_rate": FUNDING_RATE_8H,
                "funding_rate_hourly": FUNDING_RATE_8H / 8.0,
                "taker_fee_pct": self.taker_fee_per_side,
                "expected_slippage_pct": self.slippage_per_side,
                "size_increment": spec["size_increment"],
                "price_increment": spec["price_increment"],
                "min_size": spec["min_size"],
                "min_notional": spec["min_notional"],
                "maintenance_margin_pct": spec["maintenance_margin_pct"],
                "strict_metadata": True,
                "confirmed_min_size": True,
                "timestamp": ts_sec,
            },
            "indicators": dict(bundle["indicators"]),
            "volatility_metrics": dict(bundle["volatility_metrics"]),
            "news_data": {"sentiment": "NEUTRAL", "sentiment_score": 50.0, "fear_greed_index": 50},
        }


class DeterministicUniverseStub:
    async def analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        perps = data.get("trending_perps") if isinstance(data, dict) else None
        if isinstance(perps, list) and perps:
            return {"selected_pairs": [p["symbol"] for p in perps if isinstance(p, dict) and p.get("symbol")]}
        return {"selected_pairs": list(SYMBOLS.keys())}


class DeterministicDebateStub:
    """Deterministic Bull/Bear thesis builder mirroring LLM thesis schema cleanly."""

    def __init__(self, side: str):
        self.side = side.upper()  # BULL or BEAR
        self.name = f"{side}_Stub"

    async def analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        mtf = data.get("multi_timeframe_context") or {}
        kl = data.get("key_levels") or {}
        ind = data.get("indicators") or {}
        reports = data.get("analyst_reports") or []

        target_sig = "BULLISH" if self.side == "BULL" else "BEARISH"
        opp_sig = "BEARISH" if self.side == "BULL" else "BULLISH"
        score = 5
        for rep in reports:
            if not isinstance(rep, dict):
                continue
            sig = str(rep.get("signal", "NEUTRAL")).upper()
            conf = float(rep.get("confidence", 50) or 50)
            if sig == target_sig and conf >= 60:
                score += 2 if conf >= 75 else 1
            elif sig == opp_sig and conf >= 60:
                score -= 1

        t1h = str(mtf.get("trend_1h", "NEUTRAL")).upper()
        t4h = str(mtf.get("trend_4h", "NEUTRAL")).upper()
        if t1h == target_sig:
            score += 1
        elif t1h == opp_sig:
            score -= 1
        if t4h == target_sig:
            score += 1
        score = max(0, min(10, int(score)))

        px = float(kl.get("current_price") or ind.get("current_price") or 0.0)
        atr = float(kl.get("atr_14") or ind.get("atr_14") or (px * 0.015))
        sw_l = float(kl.get("swing_low_15m") or ind.get("swing_low_15m") or 0.0)
        sw_h = float(kl.get("swing_high_15m") or ind.get("swing_high_15m") or 0.0)

        if self.side == "BULL":
            return {
                "thesis_score": score,
                "bullish_arguments": [f"Deterministic bull score {score}/10 (1H={t1h}, 4H={t4h})"],
                "potential_target": round(px + 2.0 * atr, 4) if px > 0 else 0.0,
                "invalidation_level": round(sw_l - 0.25 * atr, 4) if sw_l > 0 else round(px - 1.5 * atr, 4),
                "summary": f"DeterministicBullStub score={score}",
            }
        return {
            "thesis_score": score,
            "bearish_arguments": [f"Deterministic bear score {score}/10 (1H={t1h}, 4H={t4h})"],
            "potential_target": round(px - 2.0 * atr, 4) if px > 0 else 0.0,
            "invalidation_level": round(sw_h + 0.25 * atr, 4) if sw_h > 0 else round(px + 1.5 * atr, 4),
            "summary": f"DeterministicBearStub score={score}",
        }


class DeterministicCEOStub:
    """
    Zero-LLM replacement for CEOAgent using strictly deterministic pre-trade inputs:
    1) 1H / 4H MTF direction & alignment
    2) Technical analyst quorum & opposing vote count
    3) 15m normalized distance to 20 EMA (`(price - ema_20) / atr_14`)
    """

    def __init__(self):
        self.name = "Deterministic_CEO_Stub"

    @staticmethod
    def _norm_trend(raw: Any) -> str:
        s = str(raw or "").strip().upper()
        if "BULL" in s:
            return "BULLISH"
        if "BEAR" in s:
            return "BEARISH"
        return "NEUTRAL"

    async def analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        from agents.ceo_agent import ScoreResult

        direction = str(data.get("direction_bias", "NEUTRAL")).strip().upper()
        if direction not in ("LONG", "SHORT"):
            return ScoreResult(
                {
                    "decision": "HOLD",
                    "conviction": 0,
                    "directional_confidence": 0,
                    "entry_quality": 0,
                    "risk_score": 0,
                    "risk_penalties": 0,
                    "trade_action": "HOLD",
                    "reasoning_en": "CEO_STUB_HOLD: Non-directional StrategyRouter bias.",
                    "reasoning": "CEO_STUB_HOLD: Non-directional StrategyRouter bias.",
                }
            )

        strategy_mode = str(data.get("strategy_mode", "TREND_FOLLOWING")).upper()
        macro_regime = str(data.get("macro_regime", "RANGE_CHOPPY")).upper()
        is_retest = bool(data.get("is_pullback_retest"))
        mtf = data.get("multi_timeframe_context") or {}
        ind = data.get("indicators") or {}
        reports = data.get("subordinate_analyst_reports") or []

        target_sig = "BULLISH" if direction == "LONG" else "BEARISH"
        opp_sig = "BEARISH" if direction == "LONG" else "BULLISH"

        t1h = self._norm_trend(mtf.get("trend_1h"))
        t4h = self._norm_trend(mtf.get("trend_4h"))
        mtf_align = str(mtf.get("mtf_alignment", "MIXED_CHOP")).upper()

        # 1) Technical analyst quorum (exclude News_Agent fallback for directional balance)
        dir_votes = 0
        opp_votes = 0
        aligned_confs: List[float] = []
        for rep in reports:
            if not isinstance(rep, dict):
                continue
            aname = str(rep.get("agent_name", ""))
            sig = self._norm_trend(rep.get("signal"))
            conf = float(rep.get("confidence", 50) or 50)
            if sig == target_sig and conf >= 55:
                dir_votes += 1
                aligned_confs.append(conf)
            elif sig == opp_sig and conf >= 55:
                opp_votes += 1
        avg_conf = (sum(aligned_confs) / len(aligned_confs)) if aligned_confs else 58.0

        # 2) Directional confidence score [0..95]
        dir_conf = 58.0
        if t1h == target_sig:
            dir_conf += 12.0
        elif t1h == opp_sig:
            if strategy_mode in ("REVERSAL_TREND_SHIFT", "COUNTER_TREND", "MEAN_REVERSION"):
                dir_conf -= 4.0
            else:
                dir_conf -= 10.0

        if t4h == target_sig:
            dir_conf += 6.0
        elif t4h == opp_sig:
            dir_conf -= 4.0

        if "FULL_ALIGNMENT" in mtf_align:
            dir_conf += 5.0
        elif "PARTIAL_ALIGNMENT" in mtf_align:
            dir_conf += 2.0

        dir_conf += max(-12.0, min(16.0, 4.0 * (dir_votes - opp_votes)))
        dir_conf += max(-6.0, min(8.0, 0.25 * (avg_conf - 60.0)))
        if strategy_mode == "PULLBACK_RETEST" or is_retest:
            dir_conf += 4.0
        dir_conf_int = int(max(0, min(95, round(dir_conf))))

        # 3) Distance to 20 EMA -> entry location quality [0..95]
        cur_px = float(data.get("current_price") or ind.get("current_price") or 0.0)
        ema_20 = float(ind.get("ema_20_15m") or ind.get("ema_20") or 0.0)
        atr_14 = float(ind.get("atr_14") or 0.0)
        if cur_px > 0 and ema_20 > 0 and atr_14 > 0:
            signed_ema_atr = ((cur_px - ema_20) / atr_14) if direction == "LONG" else ((ema_20 - cur_px) / atr_14)
            abs_ema_atr = abs(signed_ema_atr)
        else:
            signed_ema_atr = 0.0
            abs_ema_atr = 0.0

        entry_qual = 80.0
        if not is_retest and signed_ema_atr > 0.85:
            entry_qual -= (signed_ema_atr - 0.85) * 14.0
        elif abs_ema_atr <= 0.65:
            entry_qual += 4.0

        entry_qual -= 6.0 * opp_votes
        if macro_regime == "RANGE_CHOPPY" and strategy_mode == "TREND_FOLLOWING":
            entry_qual -= 6.0
        elif macro_regime == "VOLATILITY_SPIKE":
            entry_qual -= 5.0
        if is_retest:
            entry_qual += 3.0
        entry_qual_int = int(max(0, min(95, round(entry_qual))))

        # 4) Action Classification
        counter_1h_blocked = (
            t1h == opp_sig
            and strategy_mode not in ("REVERSAL_TREND_SHIFT", "COUNTER_TREND", "MEAN_REVERSION")
            and dir_conf_int < 72
        )
        if dir_conf_int < 62 or opp_votes > dir_votes or counter_1h_blocked:
            action = "HOLD"
            final_dec = "HOLD"
            final_conv = min(entry_qual_int, 50)
        elif (
            not is_retest
            and strategy_mode not in ("BREAKOUT", "VOLATILITY_MOMENTUM", "MEAN_REVERSION", "REVERSAL_TREND_SHIFT")
            and signed_ema_atr > 1.05
            and dir_conf_int >= 70
        ):
            action = "WAIT_FOR_PULLBACK"
            final_dec = direction
            final_conv = min(entry_qual_int, 72)
        elif dir_conf_int >= 74 and entry_qual_int >= 73:
            action = "ENTER"
            final_dec = direction
            final_conv = entry_qual_int
        elif dir_conf_int >= 66 and entry_qual_int >= 64:
            action = "REDUCE_SIZE"
            final_dec = direction
            final_conv = entry_qual_int
        else:
            action = "HOLD"
            final_dec = "HOLD"
            final_conv = min(entry_qual_int, 55)

        reason = (
            f"CEOStub[{final_dec}/{action}] mode={strategy_mode} dirConf={dir_conf_int} "
            f"entryQ={entry_qual_int} 1H={t1h} votes={dir_votes}v{opp_votes} emaDist={signed_ema_atr:.2f}ATR"
        )
        return ScoreResult(
            {
                "decision": final_dec,
                "conviction": final_conv,
                "directional_confidence": dir_conf_int,
                "entry_quality": entry_qual_int,
                "risk_score": entry_qual_int,
                "risk_penalties": 0,
                "trade_action": action,
                "reasoning_en": reason,
                "reasoning": reason,
            }
        )


class _NullMemoryManager:
    def save_cycle(self, *_a, **_k): pass
    def get_recent_context(self, *_a, **_k): return []


class _NullReflector:
    enabled = False
    def get_lessons(self, *_a, **_k): return []
    async def reflect(self, *_a, **_k): pass


class _NullTelegramAgent:
    def format_signal(self, *_a, **_k): return ""
    async def analyze(self, *_a, **_k): return {"message": ""}


class _NullTelegramService:
    async def send_message(self, *_a, **_k): return True
    async def broadcast_to_channel(self, *_a, **_k): return True


# ---------------------------------------------------------------------------
# 5. Simulated Execution & Portfolio Engine (Pessimistic Intrabar Physics)
# ---------------------------------------------------------------------------
def _align_price(px: float, inc: float, mode: str = "nearest") -> float:
    if inc <= 0:
        return round(px, 6)
    inc_str = f"{inc:.10f}".rstrip("0")
    decs = len(inc_str.split(".")[1]) if "." in inc_str else 0
    if mode == "floor":
        ticks = math.floor(round(px / inc, 8))
    elif mode == "ceil":
        ticks = math.ceil(round(px / inc, 8))
    else:
        ticks = round(px / inc)
    return round(ticks * inc, min(decs, 8))


def _align_contracts_floor(amount: float, inc: float) -> float:
    if inc <= 0:
        return round(amount, 6)
    inc_str = f"{inc:.10f}".rstrip("0")
    decs = len(inc_str.split(".")[1]) if "." in inc_str else 0
    steps = math.floor(round(amount / inc, 8))
    return round(steps * inc, min(decs, 8))


class BacktestTradingService:
    """
    Replaces `NadoTradingService` inside `TradingPipeline` without network I/O or disk mutation.
    Enforces real Nado increments, exact fees/slippage/funding, 2-tier Partial TP (or BE-lock below
    $200 notional), pessimistic intrabar SL-first conflict resolution, and next-bar Sentinel SL protection.
    """

    def __init__(
        self,
        scenario: ScenarioConfig,
        provider: HistoricalMarketDataProvider,
        sandbox: _BacktestSandbox,
    ):
        self.scenario = scenario
        self.provider = provider
        self.sandbox = sandbox
        self.cash_equity: float = float(scenario.initial_equity)
        self.initial_balance: float = float(scenario.initial_equity)
        self.peak_balance: float = float(scenario.initial_equity)
        self.daily_start_balance: float = float(scenario.initial_equity)
        self.daily_start_day: int = int((EVAL_START_MS // 1000) // 86400)

        self.active_positions: Dict[str, Dict[str, Any]] = {}
        self.closed_trades: List[Dict[str, Any]] = []
        self.current_entry_trigger_type: Dict[str, str] = {}
        self.last_execution_status: Optional[str] = None
        self.trade_seq: int = 0

        self.total_fees_paid: float = 0.0
        self.total_slippage_cost: float = 0.0
        self.total_funding_cost: float = 0.0
        self.gross_winning_pnl: float = 0.0
        self.sanity_1r_violations: int = 0
        self.sanity_offcandle_entries: int = 0

    async def get_market_limits(self, symbol: str) -> Dict[str, float]:
        spec = NADO_SPECS[symbol]
        return {
            "size_increment": spec["size_increment"],
            "min_size": spec["min_size"],
            "min_notional": spec["min_notional"],
            "price_increment": spec["price_increment"],
        }

    def mark_to_market_equity(self) -> float:
        mtm = self.cash_equity
        for sym, pos in self.active_positions.items():
            px = self.provider.current_price(sym)
            rem = float(pos["contracts"])
            entry = float(pos["entry_price"])
            if pos["direction"] == "LONG":
                mtm += (px - entry) * rem
            else:
                mtm += (entry - px) * rem
        return mtm

    def maybe_roll_utc_day(self, ts_sec: float) -> None:
        cur_day = int(ts_sec // 86400)
        if cur_day != self.daily_start_day:
            self.daily_start_day = cur_day
            self.daily_start_balance = max(0.0, self.mark_to_market_equity())

    async def get_portfolio_summary(self) -> Dict[str, Any]:
        ts_sec = self.sandbox.clock_ts
        self.maybe_roll_utc_day(ts_sec)
        mtm = self.mark_to_market_equity()
        if mtm > self.peak_balance:
            self.peak_balance = mtm

        used_margin = sum(float(p.get("margin_usd", 0.0) or 0.0) for p in self.active_positions.values())
        eff_equity = max(mtm, self.initial_balance * 0.25) if self.scenario.via_negativa else mtm
        avail_margin = max(0.0, eff_equity - used_margin)
        unrealized_pnl = mtm - self.cash_equity
        dd_pct = 0.0
        if self.daily_start_balance > 0 and mtm < self.daily_start_balance:
            dd_pct = (self.daily_start_balance - mtm) / self.daily_start_balance
        dd_peak_pct = max(0.0, (self.peak_balance - mtm) / self.peak_balance) if self.peak_balance > 0 else 0.0

        wins = [t for t in self.closed_trades if float(t["net_pnl_usd"]) > 0.0]
        losses = [t for t in self.closed_trades if float(t["net_pnl_usd"]) < 0.0]
        win_count = len(wins)
        loss_count = len(losses)

        window_20 = self.closed_trades[-20:]
        filtered_trades = [
            t for t in window_20
            if abs(float(t.get("net_pnl_usd", 0.0) or 0.0)) > 0.05
            and not (-0.22 <= float(t.get("realized_r", 0.0) or 0.0) <= 0.15)
        ]
        win_pnls = [float(t["net_pnl_usd"]) for t in filtered_trades if float(t["net_pnl_usd"]) > 0.0]
        loss_pnls = [abs(float(t["net_pnl_usd"])) for t in filtered_trades if float(t["net_pnl_usd"]) < 0.0]
        avg_win = (sum(win_pnls) / len(win_pnls)) if win_pnls else 0.0
        avg_loss = (sum(loss_pnls) / len(loss_pnls)) if loss_pnls else 0.0
        if avg_loss > 0:
            payoff = round(avg_win / avg_loss, 4)
        elif avg_win > 0:
            payoff = round(avg_win, 4)
        else:
            payoff = 0.0

        streak = []
        for t in self.closed_trades[-15:]:
            pnl = float(t["net_pnl_usd"])
            if pnl > 0.0:
                streak.append("WIN")
            elif pnl < 0.0:
                streak.append("LOSS")

        eq_clamped = max(0.0, round(eff_equity, 2))
        return {
            "total_usd": eq_clamped,
            "total_balance": eq_clamped,
            "balance": eq_clamped,
            "equity": eq_clamped,
            "current_balance": eq_clamped,
            "spot_balance": max(0.0, round(self.cash_equity, 2)),
            "spot_usdc": max(0.0, round(self.cash_equity, 2)),
            "available_margin": round(avail_margin, 2),
            "free_margin": round(avail_margin, 2),
            "margin_used": round(used_margin, 2),
            "used_margin": round(used_margin, 2),
            "maintenance_health_usd": round(avail_margin, 2),
            "maintenance_liabilities_usd": round(used_margin, 2),
            "unrealized_pnl_usd": round(unrealized_pnl, 2),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "active_positions_count": len(self.active_positions),
            "peak_balance": round(self.peak_balance, 2),
            "peak_balance_usd": round(self.peak_balance, 2),
            "initial_balance": round(self.initial_balance, 2),
            "drawdown_from_peak_pct": round(dd_peak_pct, 4),
            "daily_drawdown_pct": round(dd_pct, 4),
            "win_count": win_count,
            "loss_count": loss_count,
            "window_win_count": len(win_pnls),
            "window_loss_count": len(loss_pnls),
            "window_trades_count": len(filtered_trades),
            "avg_win_usd": round(avg_win, 4),
            "avg_loss_usd": round(avg_loss, 4),
            "historical_payoff_ratio": payoff,
            "recent_streak": streak,
            "min_kelly_mult": 0.85,
            "strict_portfolio_health": True,
            "active_positions": self.active_positions,
        }

    async def get_active_positions(self) -> List[Dict[str, Any]]:
        return list(self.active_positions.values())

    async def sync_with_exchange(self) -> None:
        return None

    async def check_and_update_positions(self, symbol: str, current_price: float) -> List[Dict[str, Any]]:
        return []

    async def force_close_position(self, symbol: str, bypass_check: bool = False) -> Tuple[bool, str]:
        return False, "Not used in backtest"

    async def open_position(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        limit_price: Optional[float] = None,
        notional_usd: float = 0.0,
        tp_price: float = 0.0,
        sl_price: float = 0.0,
        leverage: float = 10.0,
        original_thesis: str = "",
        contracts: float = 0.0,
        atr_value: float = 0.0,
        max_slippage_pct: Optional[float] = None,
        approved_risk_usd: float = 0.0,
        taker_fee_pct: float = TAKER_FEE_PER_SIDE,
        planned_risk_usd: float = 0.0,
        base_risk_pct: float = 0.0,
        final_risk_pct: float = 0.0,
        cohort: str = "UNKNOWN",
        applied_multipliers: Optional[Dict[str, Any]] = None,
        funding_rate_hourly: float = 0.0,
        holding_hours: float = 4.0,
        slippage_stress_pct: float = 0.001,
        strategy_mode: str = "TREND_FOLLOWING",
        macro_regime: str = "UNKNOWN",
        entry_quality: float = 0.0,
        bb_pos_pct: float = 50.0,
        macro_range_score: float = 0.0,
        use_software_tpsl: bool = False,
        software_sl_tp_only: bool = False,
        hard_max_risk_usd: float = 0.0,
        **_extra,
    ) -> bool:
        from services.partial_tp_calculator import PartialTPCalculator
        from core.config import config

        self.last_execution_status = "FAILED"
        direction = str(direction).upper().strip()
        spec = NADO_SPECS[symbol]
        inc = spec["size_increment"]
        p_inc = spec["price_increment"]

        bar = self.provider.current_bar(symbol)
        sig_entry = float(entry_price)
        if not (bar["low"] - 1e-9 <= sig_entry <= bar["high"] + 1e-9):
            self.sanity_offcandle_entries += 1
            return False

        slip_side = self.scenario.slippage_per_side
        fill_price = sig_entry * (1.0 + slip_side) if direction == "LONG" else sig_entry * (1.0 - slip_side)
        entry_slip_usd = abs(fill_price - sig_entry) * float(contracts)

        c_cnt = _align_contracts_floor(float(contracts), inc)
        if c_cnt <= 0:
            c_cnt = float(contracts)
        if c_cnt <= 0:
            return False

        # Align TP and SL onto valid exchange ticks
        if direction == "LONG":
            al_sl = _align_price(float(sl_price), p_inc, mode="floor")
            al_tp = _align_price(float(tp_price), p_inc, mode="ceil")
            if al_sl >= fill_price or al_tp <= fill_price:
                return False
        else:
            al_sl = _align_price(float(sl_price), p_inc, mode="ceil")
            al_tp = _align_price(float(tp_price), p_inc, mode="floor")
            if al_sl <= fill_price or al_tp >= fill_price:
                return False

        # Sanity Check #1: Verify strict 1R Homogeneity against RiskManager's hard ceiling
        eff_planned_risk = float(planned_risk_usd or approved_risk_usd or 0.0)
        if hard_max_risk_usd > 0 and eff_planned_risk > hard_max_risk_usd * (1.0 + 1e-6):
            self.sanity_1r_violations += 1
            return False

        # Margin check
        real_notional = c_cnt * fill_price
        lev = max(1.0, float(leverage or 1.0))
        margin_usd = real_notional / lev
        used_margin = sum(float(p.get("margin_usd", 0.0) or 0.0) for p in self.active_positions.values())
        avail_base = max(self.mark_to_market_equity(), self.initial_balance * 0.25) if self.scenario.via_negativa else self.mark_to_market_equity()
        avail = max(0.0, avail_base - used_margin)
        if margin_usd > avail:
            return False

        # Build Partial TP 2_TIER plan strictly for CURRENT exit mode (disabled in CONVEX_EXITS / RAW_SL_TP)
        ptp_dict = None
        if self.scenario.exit_mode == "CURRENT":
            try:
                plan = PartialTPCalculator.calculate_plan(
                    symbol=symbol,
                    direction=direction,
                    entry_price=fill_price,
                    tp_final_price=al_tp,
                    total_contracts=c_cnt,
                    market_params={
                        "size_increment": inc,
                        "price_increment": p_inc,
                        "min_size": spec["min_size"],
                    },
                    created_at=self.sandbox.clock_ts,
                    preferred_mode=getattr(config, "PARTIAL_TP_MODE", "2_TIER"),
                    sl_price=al_sl,
                )
                ptp_dict = plan.to_dict()
            except Exception:
                ptp_dict = None

        self.trade_seq += 1
        entry_fee_usd = real_notional * self.scenario.taker_fee_per_side
        pos_id = f"{self.scenario.name}_{self.trade_seq:05d}"

        self.active_positions[symbol] = {
            "position_id": pos_id,
            "symbol": symbol,
            "direction": direction,
            "signal_entry_price": sig_entry,
            "entry_price": fill_price,
            "open_bar_idx": self.provider.cur_idx,
            "open_bar_low": bar["low"],
            "open_bar_high": bar["high"],
            "open_time": self.sandbox.clock_ts,
            "timestamp": self.sandbox.clock_ts,
            "contracts": c_cnt,
            "initial_contracts": c_cnt,
            "notional_usd": round(real_notional, 4),
            "size_usd": round(real_notional, 4),
            "margin_usd": round(margin_usd, 4),
            "leverage": lev,
            "tp_price": al_tp,
            "initial_tp": al_tp,
            "sl_price": al_sl,
            "initial_sl_price": al_sl,
            "initial_sl": al_sl,
            "approved_sl_price": al_sl,
            "atr_reference": float(atr_value or 0.0),
            "highest_price": fill_price,
            "lowest_price": fill_price,
            "max_favorable_excursion_r": 0.0,
            "protection_state": "PROTECTED",
            "partial_tp_plan": ptp_dict,
            "partial_tp_executed": False,
            "planned_risk_usd": eff_planned_risk,
            "approved_risk_usd": float(approved_risk_usd or eff_planned_risk),
            "hard_max_risk_usd": float(hard_max_risk_usd or 0.0),
            "base_risk_pct": base_risk_pct,
            "final_risk_pct": final_risk_pct,
            "cohort": cohort,
            "strategy_mode": str(strategy_mode or "UNKNOWN").upper(),
            "macro_regime": str(macro_regime or "UNKNOWN").upper(),
            "entry_type": self.current_entry_trigger_type.get(symbol, "DIRECT_SCAN"),
            "entry_quality": float(entry_quality or 0.0),
            "entry_fee_total_usd": entry_fee_usd,
            "entry_slippage_total_usd": entry_slip_usd,
            "accumulated_gross_pnl_usd": 0.0,
            "accumulated_exit_fee_usd": 0.0,
            "accumulated_exit_slip_usd": 0.0,
            "accumulated_funding_usd": 0.0,
            "accumulated_realized_net_usd": 0.0,
            "tp1_hit": False,
            "tp1_fill_price": None,
        }
        self.last_execution_status = "SUCCESS"
        return True

    def _close_slice_financials(
        self,
        pos: Dict[str, Any],
        slice_contracts: float,
        trigger_price: float,
        now_ts: float,
    ) -> Tuple[float, float, float, float, float]:
        """Returns (exit_fill_price, gross_pnl_after_slip, exit_fee, exit_slip_usd, funding_cost)."""
        entry_px = float(pos["entry_price"])
        slip_side = self.scenario.slippage_per_side
        if pos["direction"] == "LONG":
            exit_fill = trigger_price * (1.0 - slip_side)
            gross_pnl = (exit_fill - entry_px) * slice_contracts
        else:
            exit_fill = trigger_price * (1.0 + slip_side)
            gross_pnl = (entry_px - exit_fill) * slice_contracts

        exit_slip_usd = abs(trigger_price - exit_fill) * slice_contracts
        exit_notional = exit_fill * slice_contracts
        exit_fee = exit_notional * self.scenario.taker_fee_per_side
        hold_sec = max(0.0, now_ts - float(pos["open_time"]))
        entry_slice_notional = entry_px * slice_contracts
        funding_cost = entry_slice_notional * self.scenario.funding_rate_8h * (hold_sec / 28800.0)
        return exit_fill, gross_pnl, exit_fee, exit_slip_usd, funding_cost

    def _map_close_reason(self, protection_state: str, exit_px: float, pos: Dict[str, Any]) -> str:
        st = str(protection_state or "").upper()
        if "PROFIT_LOCK_05R" in st:
            return "PROFIT_LOCK_05R"
        if "TIME_STOP_BE" in st:
            return "TIME_STOP_BE"
        if "TRAILING" in st:
            return "TRAILING_STOP"
        if "BREAK_EVEN" in st or "STAGNATION_BE" in st:
            return "BREAK_EVEN"
        # Otherwise initial or half-risk/time-tighten stop
        return "SL"

    def _finalize_close(
        self,
        symbol: str,
        pos: Dict[str, Any],
        exit_fill: float,
        close_reason: str,
        gross_slice: float,
        exit_fee_slice: float,
        exit_slip_slice: float,
        funding_slice: float,
        now_ts: float,
    ) -> Dict[str, Any]:
        from core.directional_quarantine import directional_quarantine
        from core.state_store import StateStore
        from core.diagnostics import tracker

        rem_contracts = float(pos["contracts"])
        init_contracts = float(pos["initial_contracts"])
        entry_fee_rem = float(pos["entry_fee_total_usd"]) * (rem_contracts / init_contracts)
        net_slice = gross_slice - entry_fee_rem - exit_fee_slice - funding_slice

        # Cash equity receives final slice net PnL (any partial TP slice net PnL was already credited)
        self.cash_equity += net_slice

        total_gross_pnl = float(pos["accumulated_gross_pnl_usd"]) + gross_slice
        total_entry_fee = float(pos["entry_fee_total_usd"])
        total_exit_fee = float(pos["accumulated_exit_fee_usd"]) + exit_fee_slice
        total_fee = total_entry_fee + total_exit_fee
        total_slip = float(pos["entry_slippage_total_usd"]) + float(pos["accumulated_exit_slip_usd"]) + exit_slip_slice
        total_funding = float(pos["accumulated_funding_usd"]) + funding_slice
        total_net_pnl = float(pos["accumulated_realized_net_usd"]) + net_slice

        self.total_fees_paid += total_fee
        self.total_slippage_cost += total_slip
        self.total_funding_cost += total_funding
        if total_net_pnl > 0.0:
            self.gross_winning_pnl += total_net_pnl

        planned_risk = float(pos.get("planned_risk_usd") or 0.0)
        if planned_risk <= 0:
            planned_risk = max(1e-6, abs(pos["entry_price"] - pos["initial_sl_price"]) * init_contracts)
        realized_r = round(total_net_pnl / planned_risk, 4)

        hold_hours = round((now_ts - float(pos["open_time"])) / 3600.0, 4)
        record = {
            "position_id": pos["position_id"],
            "scenario": self.scenario.name,
            "symbol": symbol,
            "direction": pos["direction"],
            "strategy_mode": pos["strategy_mode"],
            "macro_regime": pos["macro_regime"],
            "entry_type": pos.get("entry_type", "DIRECT_SCAN"),
            "cohort": pos["cohort"],
            "open_time_utc": dt.datetime.fromtimestamp(pos["open_time"], dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "close_time_utc": dt.datetime.fromtimestamp(now_ts, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": float(now_ts),
            "open_time": float(pos["open_time"]),
            "close_time": float(now_ts),
            "hold_hours": hold_hours,
            "signal_entry_price": round(float(pos["signal_entry_price"]), 6),
            "entry_price": round(float(pos["entry_price"]), 6),
            "bar_low_at_open": float(pos["open_bar_low"]),
            "bar_high_at_open": float(pos["open_bar_high"]),
            "exit_price": round(float(exit_fill), 6),
            "initial_sl_price": round(float(pos["initial_sl_price"]), 6),
            "final_sl_price": round(float(pos["sl_price"]), 6),
            "tp_price": round(float(pos["tp_price"]), 6),
            "contracts": init_contracts,
            "notional_usd": round(float(pos["notional_usd"]), 4),
            "leverage": float(pos["leverage"]),
            "tp1_hit": bool(pos["tp1_hit"]),
            "tp1_fill_price": round(float(pos["tp1_fill_price"]), 6) if pos["tp1_fill_price"] else "",
            "close_reason": close_reason,
            "gross_pnl_usd": round(total_gross_pnl, 4),
            "total_fee_usd": round(total_fee, 4),
            "slippage_cost_usd": round(total_slip, 4),
            "funding_cost_usd": round(total_funding, 4),
            "net_pnl_usd": round(total_net_pnl, 4),
            "planned_risk_usd": round(planned_risk, 4),
            "hard_max_risk_usd": round(float(pos.get("hard_max_risk_usd") or 0.0), 4),
            "base_risk_pct": round(float(pos.get("base_risk_pct") or 0.0), 6),
            "final_risk_pct": round(float(pos.get("final_risk_pct") or 0.0), 6),
            "realized_r": realized_r,
            "max_favorable_excursion_r": float(pos.get("max_favorable_excursion_r", 0.0) or 0.0),
            "equity_after_usd": round(self.cash_equity, 4),
        }

        self.active_positions.pop(symbol, None)
        self.closed_trades.append(record)
        if self.cash_equity > self.peak_balance:
            self.peak_balance = self.cash_equity

        # Sync in-memory trade_journal, DirectionalQuarantine, and Diagnostics exactly as production
        StateStore.save("data/memory/trade_journal.json", self.closed_trades)
        directional_quarantine.record_stopout(
            direction=pos["direction"],
            timestamp=now_ts,
            realized_r=realized_r,
        )

        outcome = "WIN" if total_net_pnl > 0.001 else ("LOSS" if total_net_pnl < -0.001 else "BREAK_EVEN")
        tracker.record_closed_trade(outcome, total_net_pnl)
        return record

    async def process_bar_exits_and_sentinel(
        self,
        sentinel_agent: Any,
        risk_manager: Any,
        effective_profile: str,
        bar_idx: int,
    ) -> None:
        """
        Step A on closed bar `bar_idx`:
        1) Check pre-existing active positions against bar `bar_idx` [open, high, low, close].
           Pessimistic rule: if both SL and TP/TP1 overlap the candle range, SL executes first.
        2) Update surviving positions' extreme excursions from `bar[bar_idx]` and invoke real
           `SentinelAgent.analyze`. Any `new_sl` updates `pos['sl_price']` strictly AFTER bar close
           so it takes effect on bar `bar_idx + 1`.
        """
        if not self.active_positions:
            return

        now_ts = self.sandbox.clock_ts
        for sym in list(self.active_positions.keys()):
            pos = self.active_positions[sym]
            # Position opened on this same closed bar only begins risk monitoring on next bar
            if int(pos["open_bar_idx"]) >= bar_idx:
                continue

            bar = self.provider.current_bar(sym)
            b_o = float(bar["open"])
            b_h = float(bar["high"])
            b_l = float(bar["low"])
            b_c = float(bar["close"])
            direction = pos["direction"]
            cur_sl = float(pos["sl_price"])
            cur_tp = float(pos["tp_price"])
            rem = float(pos["contracts"])
            init_c = float(pos["initial_contracts"])

            # 1) Stop-Loss Check FIRST (pessimistic intrabar resolution)
            sl_hit = (direction == "LONG" and b_l <= cur_sl) or (direction == "SHORT" and b_h >= cur_sl)
            if sl_hit:
                trig = min(b_o, cur_sl) if direction == "LONG" else max(b_o, cur_sl)
                e_fill, g_pnl, e_fee, e_slip, fund = self._close_slice_financials(pos, rem, trig, now_ts)
                reason = self._map_close_reason(pos.get("protection_state", ""), e_fill, pos)
                self._finalize_close(sym, pos, e_fill, reason, g_pnl, e_fee, e_slip, fund, now_ts)
                continue

            # 2) Partial TP Tier 1 Check (strictly CURRENT exit mode)
            ptp = pos.get("partial_tp_plan") if self.scenario.exit_mode == "CURRENT" else None
            if isinstance(ptp, dict) and ptp.get("mode") != "SINGLE_TIER":
                tiers = ptp.get("tiers", [])
                if tiers and isinstance(tiers, list) and not tiers[0].get("is_final", False) and tiers[0].get("status") == "PENDING":
                    t1 = tiers[0]
                    t1_px = float(t1.get("target_price") or 0.0)
                    t1_hit = t1_px > 0 and (
                        (direction == "LONG" and b_h >= t1_px) or (direction == "SHORT" and b_l <= t1_px)
                    )
                    if t1_hit:
                        pos["tp1_hit"] = True
                        pos["tp1_fill_price"] = t1_px
                        rem_notional = rem * t1_px
                        if rem_notional < 200.0:
                            # small_pos_protect: move SL to BE (effective next bar) without closing half,
                            # keeping partial_tp_executed=False so R-Ratchet +0.5R lock remains active!
                            t1["status"] = "SKIPPED_SMALL_POS_BE"
                            spec = NADO_SPECS[sym]
                            cost_buf = pos["entry_price"] * 0.0020
                            be_sl = (pos["entry_price"] + cost_buf) if direction == "LONG" else (pos["entry_price"] - cost_buf)
                            be_sl = _align_price(be_sl, spec["price_increment"], "ceil" if direction == "LONG" else "floor")
                            if direction == "LONG" and be_sl > pos["sl_price"] and be_sl < b_c:
                                pos["sl_price"] = be_sl
                                pos["protection_state"] = "BREAK_EVEN"
                            elif direction == "SHORT" and be_sl < pos["sl_price"] and be_sl > b_c:
                                pos["sl_price"] = be_sl
                                pos["protection_state"] = "BREAK_EVEN"
                            ptp["be_activated"] = True
                        else:
                            c1 = min(rem, float(t1.get("close_contracts") or 0.0))
                            if c1 > 0 and (rem - c1) > 0:
                                _, g1, f1, slp1, fnd1 = self._close_slice_financials(pos, c1, t1_px, now_ts)
                                entry_fee_c1 = float(pos["entry_fee_total_usd"]) * (c1 / init_c)
                                net_c1 = g1 - entry_fee_c1 - f1 - fnd1
                                self.cash_equity += net_c1
                                pos["accumulated_gross_pnl_usd"] += g1
                                pos["accumulated_exit_fee_usd"] += f1
                                pos["accumulated_exit_slip_usd"] += slp1
                                pos["accumulated_funding_usd"] += fnd1
                                pos["accumulated_realized_net_usd"] += net_c1
                                pos["contracts"] = round(rem - c1, 8)
                                rem = float(pos["contracts"])
                                t1["status"] = "FILLED"
                                pos["partial_tp_executed"] = True
                                ptp["be_activated"] = True
                                # Move SL to BE + buffer for bar_idx + 1 (if below bar_c for LONG / above bar_c for SHORT)
                                spec = NADO_SPECS[sym]
                                cost_buf = pos["entry_price"] * 0.0020
                                be_sl = (pos["entry_price"] + cost_buf) if direction == "LONG" else (pos["entry_price"] - cost_buf)
                                be_sl = _align_price(be_sl, spec["price_increment"], "ceil" if direction == "LONG" else "floor")
                                if direction == "LONG" and be_sl > pos["sl_price"] and be_sl < b_c:
                                    pos["sl_price"] = be_sl
                                    pos["protection_state"] = "BREAK_EVEN"
                                elif direction == "SHORT" and be_sl < pos["sl_price"] and be_sl > b_c:
                                    pos["sl_price"] = be_sl
                                    pos["protection_state"] = "BREAK_EVEN"

            # 3) Final TP Check on remaining contracts
            tp_hit = (direction == "LONG" and b_h >= cur_tp) or (direction == "SHORT" and b_l <= cur_tp)
            if tp_hit:
                trig = max(b_o, cur_tp) if direction == "LONG" else min(b_o, cur_tp)
                e_fill, g_pnl, e_fee, e_slip, fund = self._close_slice_financials(pos, rem, trig, now_ts)
                self._finalize_close(sym, pos, e_fill, "TP", g_pnl, e_fee, e_slip, fund, now_ts)
                continue

            # 4) Update intrabar extremes / MFE and post-bar SL protection for NEXT bar
            entry_px_pos = float(pos["entry_price"])
            init_sl_pos = float(pos["initial_sl_price"])
            if direction == "LONG":
                pos["highest_price"] = max(float(pos["highest_price"]), b_h)
                peak_diff = float(pos["highest_price"]) - entry_px_pos
            else:
                pos["lowest_price"] = min(float(pos["lowest_price"]), b_l)
                peak_diff = entry_px_pos - float(pos["lowest_price"])

            planned_r_dist = abs(entry_px_pos - init_sl_pos)
            mfe_r = max(0.0, peak_diff / planned_r_dist) if planned_r_dist > 0 else 0.0
            if mfe_r > float(pos.get("max_favorable_excursion_r", 0.0) or 0.0):
                pos["max_favorable_excursion_r"] = round(mfe_r, 4)

            if self.scenario.exit_mode == "RAW_SL_TP":
                continue

            if self.scenario.exit_mode == "CONVEX_EXITS":
                # Trail strictly after MFE >= 1.5R: sl_r = max(+1.0R, mfe_r - 0.50R)
                if mfe_r >= 1.50 and planned_r_dist > 0:
                    sl_r = max(1.00, mfe_r - 0.50)
                    cand_sl = (entry_px_pos + sl_r * planned_r_dist) if direction == "LONG" else (entry_px_pos - sl_r * planned_r_dist)
                    spec = NADO_SPECS[sym]
                    if direction == "LONG":
                        clamped = min(cand_sl, b_c * (1.0 - 0.0010))
                        al_new = _align_price(clamped, spec["price_increment"], "ceil")
                        if al_new > float(pos["sl_price"]) and al_new < b_c:
                            pos["sl_price"] = al_new
                            pos["protection_state"] = "TRAILING"
                    else:
                        clamped = max(cand_sl, b_c * (1.0 + 0.0010))
                        al_new = _align_price(clamped, spec["price_increment"], "floor")
                        if al_new < float(pos["sl_price"]) and al_new > b_c:
                            pos["sl_price"] = al_new
                            pos["protection_state"] = "TRAILING"
                continue

            atr_val = float(pos.get("atr_reference") or 0.0)
            mkt_sentinel = {
                "price_data": {"current_price": b_c},
                "indicators": {"atr_14": atr_val},
            }
            prof_rules = risk_manager._get_profile_rules(effective_profile, pos.get("strategy_mode", "TREND_FOLLOWING"))
            sent_res = await sentinel_agent.analyze(pos, mkt_sentinel, prof_rules, atr_val)
            new_sl = sent_res.get("new_sl")
            new_state = sent_res.get("state")
            if new_sl is not None:
                spec = NADO_SPECS[sym]
                mode_tick = "ceil" if direction == "LONG" else "floor"
                al_new = _align_price(float(new_sl), spec["price_increment"], mode_tick)
                if direction == "LONG" and al_new > float(pos["sl_price"]) and al_new < b_c:
                    pos["sl_price"] = al_new
                    if new_state:
                        pos["protection_state"] = str(new_state)
                elif direction == "SHORT" and al_new < float(pos["sl_price"]) and al_new > b_c:
                    pos["sl_price"] = al_new
                    if new_state:
                        pos["protection_state"] = str(new_state)


def _create_risk_manager(
    logger: Any,
    via_negativa: bool,
    disable_booster1: bool = False,
    geometry_scale: float = 1.0,
    only_trending: bool = False,
) -> Any:
    from agents.risk_manager import RiskManager

    if not via_negativa and not disable_booster1 and abs(geometry_scale - 1.0) < 1e-9 and not only_trending:
        return RiskManager(logger, None)

    class _ViaNegativaRiskManager(RiskManager):
        """Simulator-only RiskManager supporting Via Negativa, Booster #1 ablation, and uniform geometry scaling."""

        def is_pre_debate_viable(self, portfolio_data: Dict[str, Any], profile_name: str = "BALANCED") -> Tuple[bool, str]:
            return True, "VIABLE_VIA_NEGATIVA"

        def _calculate_drawdown_multiplier(
            self,
            streak: list,
            daily_drawdown_pct: float = 0.0,
            current_balance: float = 0.0,
            peak_balance: float = 0.0,
        ) -> Tuple[float, str]:
            return 1.0, "VN_DD_FIXED_1.0"

        def _calculate_kelly_multiplier(
            self,
            win_rate: float,
            payoff_ratio: float = 0.0,
            total_trades: int = 0,
            realized_rr: Optional[float] = None,
        ) -> float:
            return 1.0

        def get_bayesian_strategy_multiplier(
            self,
            strategy_tag: str,
            regime: str,
            streak_history_by_tag: Optional[Dict[str, Any]] = None,
        ) -> Tuple[float, float, str]:
            return 1.0, 0.50, f"VN_BAYES_FIXED_1.0 [{regime}:{strategy_tag}]"

        def _rescale_approved_geometry(self, res: Dict[str, Any], market_data: Dict[str, Any], scale: float) -> Dict[str, Any]:
            from core.risk_calculator import estimate_total_loss, calculate_max_tolerated_risk, calculate_max_allowed_stress_loss

            exec_entry = float(res["entry_price"])
            sig_entry = float((market_data.get("price_data") or {}).get("current_price") or exec_entry)
            orig_sl = float(res["stop_loss_price"])
            orig_tp = float(res["take_profit_price"])
            is_long = orig_tp > sig_entry
            orig_sl_dist = abs(sig_entry - orig_sl)
            orig_tp_dist = abs(orig_tp - sig_entry)
            if exec_entry <= 0 or sig_entry <= 0 or orig_sl_dist <= 0 or orig_tp_dist <= 0:
                return res

            new_sl_dist = orig_sl_dist * scale
            new_tp_dist = orig_tp_dist * scale
            new_sl = (sig_entry - new_sl_dist) if is_long else (sig_entry + new_sl_dist)
            new_tp = (sig_entry + new_tp_dist) if is_long else (sig_entry - new_tp_dist)
            if new_sl <= 0 or new_tp <= 0:
                return self._build_veto_result("INVALID_PRICE_LEVELS", "Scaled SL/TP non-positive", res.get("trade_action", "ENTER"))
            if (is_long and (new_sl >= exec_entry or new_tp <= exec_entry)) or (
                not is_long and (new_sl <= exec_entry or new_tp >= exec_entry)
            ):
                return self._build_veto_result("INVALID_PRICE_LEVELS", "Scaled SL/TP inverted vs exec_entry", res.get("trade_action", "ENTER"))

            sym = str(market_data.get("symbol") or "").replace("/", "-").upper()
            spec = NADO_SPECS.get(sym, {})
            deriv = market_data.get("derivatives_data") or {}
            size_inc = float(deriv.get("size_increment") or spec.get("size_increment") or 0.001)
            min_size = float(deriv.get("min_size") or spec.get("min_size") or size_inc)
            taker_fee_pct = float(deriv.get("taker_fee_pct") or 0.0005)
            funding_hourly = float(res.get("funding_rate_hourly") or 0.0)
            holding_hours = float(res.get("holding_hours") or 4.0)
            slip_stress = float(res.get("slippage_stress_pct") or 0.001)
            mmf = float(res.get("maintenance_margin_pct") or spec.get("maintenance_margin_pct") or 0.025)

            exec_sl_dist = abs(exec_entry - new_sl)
            exec_tp_dist = abs(new_tp - exec_entry)
            hard_max_risk_usd = float(res.get("hard_max_risk_usd") or res.get("approved_risk_usd") or 0.0)
            target_risk_usd = min(float(res.get("approved_risk_usd") or res.get("risk_amount_usd") or 0.0), hard_max_risk_usd)
            unit_funding = (funding_hourly if is_long else -funding_hourly) * holding_hours
            fee_per_c = (exec_entry + new_sl) * taker_fee_pct
            eff_loss_per_c = exec_sl_dist + fee_per_c + max(0.0, exec_entry * unit_funding)
            if eff_loss_per_c <= 0 or target_risk_usd <= 0:
                return res

            contracts = _align_contracts_floor(target_risk_usd / eff_loss_per_c, size_inc)
            if contracts < min_size:
                return self._build_veto_result("MIN_SIZE", f"Scaled contracts {contracts} < min_size {min_size}", res.get("trade_action", "ENTER"))

            actual_risk_usd = contracts * eff_loss_per_c
            if actual_risk_usd > hard_max_risk_usd * 1.0001:
                contracts = round(max(0.0, contracts - size_inc), 8)
                actual_risk_usd = contracts * eff_loss_per_c
                if contracts < min_size or actual_risk_usd > hard_max_risk_usd * 1.0001:
                    return self._build_veto_result("MIN_NOTIONAL_RISK_CAP_VETO", "Scaled risk exceeds hard cap", res.get("trade_action", "ENTER"))

            notional_usd = round(contracts * exec_entry, 2)
            if notional_usd < 100.0:
                return self._build_veto_result("MIN_NOTIONAL", f"Scaled notional ${notional_usd:.2f} < $100.0", res.get("trade_action", "ENTER"))

            sl_dist_pct = exec_sl_dist / exec_entry
            max_liq_lev = 1.0 / ((sl_dist_pct / 0.70) + mmf)
            orig_lev = float(res.get("leverage") or 10.0)
            eff_lev = max(1.0, float(int(min(orig_lev, max_liq_lev))))
            liq_price = max(
                0.0,
                round(exec_entry * (1.0 - (1.0 / eff_lev) + mmf) if is_long else exec_entry * (1.0 + (1.0 / eff_lev) - mmf), 6),
            )
            margin_usd = round(notional_usd / eff_lev, 2)
            risk_usd_rounded = round(actual_risk_usd, 2)

            loss_calc = estimate_total_loss(
                contracts=contracts,
                fill_price=exec_entry,
                sl_price=round(new_sl, 6),
                taker_fee_pct=taker_fee_pct,
                slippage_stress_pct=slip_stress,
                funding_rate_hourly=funding_hourly,
                holding_hours=holding_hours,
                approved_risk=risk_usd_rounded,
                is_long=is_long,
            )
            if loss_calc.total_expected_loss_usd > calculate_max_tolerated_risk(risk_usd_rounded):
                return self._build_veto_result("EXCESSIVE_RISK", "Scaled expected loss exceeds budget", res.get("trade_action", "ENTER"))
            if loss_calc.total_stress_loss_usd > calculate_max_allowed_stress_loss(risk_usd_rounded):
                return self._build_veto_result("EXCESSIVE_STRESS_RISK", "Scaled stress loss exceeds limit", res.get("trade_action", "ENTER"))

            out = dict(res)
            out["stop_loss_price"] = round(new_sl, 6)
            out["sl_price"] = round(new_sl, 6)
            out["take_profit_price"] = round(new_tp, 6)
            out["tp_price"] = round(new_tp, 6)
            out["stop_loss_pct"] = round(sl_dist_pct * 100.0, 2)
            out["take_profit_pct"] = round((exec_tp_dist / exec_entry) * 100.0, 2)
            out["contracts"] = contracts
            out["notional_usd"] = notional_usd
            out["notional_size_usd"] = notional_usd
            out["margin_usd"] = margin_usd
            out["leverage"] = eff_lev
            out["effective_leverage"] = eff_lev
            out["liquidation_price"] = liq_price
            out["estimated_liquidation_price"] = liq_price
            out["risk_amount_usd"] = risk_usd_rounded
            out["approved_risk_usd"] = risk_usd_rounded
            out["planned_risk_usd"] = risk_usd_rounded
            out["planned_price_risk_usd"] = round(contracts * exec_sl_dist, 2)
            out["expected_fee_usd"] = loss_calc.fee_loss_usd
            out["total_expected_loss_usd"] = loss_calc.total_expected_loss_usd
            out["total_stress_loss_usd"] = loss_calc.total_stress_loss_usd
            out["max_tolerated_risk_usd"] = loss_calc.max_tolerated_risk_usd
            out["max_allowed_stress_loss_usd"] = round(calculate_max_allowed_stress_loss(risk_usd_rounded), 2)
            return out

        async def analyze(
            self,
            ceo_decision: Dict[str, Any],
            portfolio_data: Dict[str, Any],
            market_data: Dict[str, Any],
            effective_profile: str = "BALANCED",
            macro_regime: Optional[str] = None,
            strategy_mode: str = "TREND_FOLLOWING",
        ) -> Dict[str, Any]:
            if only_trending:
                reg_up = str(macro_regime or self.default_macro_regime or "UNKNOWN").strip().upper()
                if reg_up != "TRENDING":
                    return self._build_veto_result(
                        "REGIME_NON_TRENDING_VETO",
                        f"Structural TRENDING-only gate: macro_regime={reg_up} != TRENDING.",
                        "HOLD",
                    )

            self._expectancy_penalty_active = False
            clean_port = dict(portfolio_data or {})
            clean_port["win_count"] = 0
            clean_port["loss_count"] = 0
            clean_port["window_win_count"] = 0
            clean_port["window_loss_count"] = 0
            clean_port["window_trades_count"] = 0
            clean_port["historical_payoff_ratio"] = 0.0
            clean_port["recent_streak"] = []
            clean_port["streak_history_by_tag"] = {}

            mkt_arg = market_data
            if disable_booster1 and isinstance(market_data, dict):
                mkt_arg = dict(market_data)
                ind_copy = dict(market_data.get("indicators") or {})
                ind_copy["low_48h"] = 0.0
                ind_copy["high_48h"] = 0.0
                mkt_arg["indicators"] = ind_copy

            res = await super().analyze(
                ceo_decision=ceo_decision,
                portfolio_data=clean_port,
                market_data=mkt_arg,
                effective_profile=effective_profile,
                macro_regime=macro_regime,
                strategy_mode=strategy_mode,
            )
            if abs(geometry_scale - 1.0) >= 1e-9 and res.get("approved"):
                return self._rescale_approved_geometry(res, market_data, geometry_scale)
            return res

    return _ViaNegativaRiskManager(logger, None)


# ---------------------------------------------------------------------------
# 6. Core Single-Scenario Runner (Shares Identical Engine for Prefix Test)
# ---------------------------------------------------------------------------
async def run_scenario_async(
    scenario: ScenarioConfig,
    bars_by_symbol: Dict[str, List[Dict[str, Any]]],
    cached_30m: Optional[Dict[str, Dict[int, Dict[str, Any]]]],
    eval_start_idx: int,
    eval_end_idx: int,
    verbose: bool = True,
) -> Dict[str, Any]:
    with _BacktestSandbox(scenario.initial_equity) as sandbox:
        import agents.sentinel_agent as sentinel_mod

        if not scenario.use_r_ratchet:
            sentinel_mod._compute_r_ratchet_floor = lambda *args, **kwargs: (None, None, "")  # type: ignore[assignment]

        from agents.regime_agent import RegimeAgent
        from agents.scanner_agent import ScannerAgent
        from agents.candle_agent import CandleAgent
        from agents.order_book_agent import OrderBookAgent
        from agents.oi_funding_agent import OIFundingAgent
        from agents.news_agent import NewsAgent
        from agents.indicator_agent import IndicatorAgent
        from agents.sentinel_agent import SentinelAgent
        from core.pipeline import TradingPipeline, AgentRegistry, ServiceRegistry
        from core.diagnostics import tracker

        logger = _NullLogger()
        risk_slip = scenario.risk_slippage_per_side if scenario.risk_slippage_per_side is not None else scenario.slippage_per_side
        risk_fee = scenario.risk_taker_fee_per_side if scenario.risk_taker_fee_per_side is not None else scenario.taker_fee_per_side
        provider = HistoricalMarketDataProvider(
            bars_by_symbol=bars_by_symbol,
            cached_30m=cached_30m,
            slippage_per_side=risk_slip,
            taker_fee_per_side=risk_fee,
        )
        trading_svc = BacktestTradingService(scenario=scenario, provider=provider, sandbox=sandbox)
        risk_mgr = _create_risk_manager(
            logger,
            via_negativa=scenario.via_negativa,
            disable_booster1=scenario.disable_booster1,
            geometry_scale=scenario.geometry_scale,
            only_trending=scenario.only_trending,
        )

        agents = AgentRegistry(
            universe=DeterministicUniverseStub(),  # type: ignore[arg-type]
            scanner=ScannerAgent(logger, None),
            candle=CandleAgent(logger, None),
            orderbook=OrderBookAgent(logger, None),
            oi_funding=OIFundingAgent(logger, None),
            news=NewsAgent(logger, None),
            indicator=IndicatorAgent(logger, None),
            bull=DeterministicDebateStub("BULL"),  # type: ignore[arg-type]
            bear=DeterministicDebateStub("BEAR"),  # type: ignore[arg-type]
            ceo=DeterministicCEOStub(),  # type: ignore[arg-type]
            sentinel=SentinelAgent(logger, None),
            regime=RegimeAgent(logger, None),
            risk=risk_mgr,
            telegram=_NullTelegramAgent(),  # type: ignore[arg-type]
            reflector=_NullReflector(),  # type: ignore[arg-type]
            memory=_NullMemoryManager(),  # type: ignore[arg-type]
        )
        services = ServiceRegistry(
            logger=logger,  # type: ignore[arg-type]
            fetcher=provider,  # type: ignore[arg-type]
            tg_sender=_NullTelegramService(),  # type: ignore[arg-type]
            trading_service=trading_svc,  # type: ignore[arg-type]
        )
        pipeline = TradingPipeline(agents=agents, services=services, exchange_name="NADO")

        if scenario.disable_watchlist:
            pipeline.register_pullback_candidate = lambda *args, **kwargs: None  # type: ignore[method-assign]

            async def _noop_check_watchlist() -> Tuple[bool, str, str]:
                return False, "", ""

            pipeline.check_pullback_watchlist = _noop_check_watchlist  # type: ignore[method-assign]

        # Track per-symbol entry trigger type (DIRECT_SCAN vs PULLBACK_RETEST) cleanly
        orig_eval_cand = pipeline.evaluate_candidate

        async def _wrapped_eval_cand(*args, **kwargs):
            sym = kwargs.get("symbol") or (args[0] if args else "")
            r_sym = kwargs.get("retest_symbol")
            if sym:
                trading_svc.current_entry_trigger_type[sym] = (
                    "PULLBACK_RETEST" if (r_sym and sym == r_sym) else "DIRECT_SCAN"
                )
            return await orig_eval_cand(*args, **kwargs)

        pipeline.evaluate_candidate = _wrapped_eval_cand  # type: ignore[method-assign]

        ref_sym = provider.ref_sym
        ref_bars = provider.ref_bars
        cycle_num = 0
        total_bars = eval_end_idx - eval_start_idx
        prev_ready_syms: Optional[Tuple[str, ...]] = None

        # Daily MTM equity series for Sharpe & Drawdown calculation
        daily_equity: List[Tuple[int, float]] = []
        last_recorded_day: Optional[int] = None
        t0_wall = _real_time_mod.perf_counter()

        sink = io.StringIO()
        for idx in range(eval_start_idx, eval_end_idx):
            provider.cur_idx = idx
            bar_close_ms = ref_bars[idx]["close_ts_ms"]
            ts_sec = float(bar_close_ms) / 1000.0
            sandbox.set_time(ts_sec)

            # Invalidate 1h Universe cache immediately when a late-listed asset finishes its 2,976-bar warmup
            cur_ready_syms = tuple(s for s in SYMBOLS if provider.is_symbol_ready(s, idx))
            if prev_ready_syms is not None and cur_ready_syms != prev_ready_syms:
                pipeline._universe_cache = None
                pipeline._universe_cache_time = 0.0
            prev_ready_syms = cur_ready_syms

            # Seed pipeline._last_portfolio_data so register_pullback_candidate sees exact dynamic equity
            pipeline._last_portfolio_data = await trading_svc.get_portfolio_summary()

            with contextlib.redirect_stdout(sink):
                # Step A: Evaluate existing open positions' SL / TP1 / TP and update Sentinel for next bar
                await trading_svc.process_bar_exits_and_sentinel(
                    sentinel_agent=agents.sentinel,
                    risk_manager=agents.risk,
                    effective_profile=getattr(pipeline, "_effective_profile", "BALANCED"),
                    bar_idx=idx,
                )

                # Step B: Watchlist 15m retest monitoring (0 LLM tokens)
                wl_trig, wl_sym, _ = await pipeline.check_pullback_watchlist()

                is_scheduled_30m = (int(ts_sec) % 1800 == 0)
                if is_scheduled_30m:
                    cycle_num += 1
                    await pipeline.run_cycle(cycle_number=cycle_num, force_scan=False, targeted_symbol=None)
                elif wl_trig and wl_sym:
                    cycle_num += 1
                    await pipeline.run_cycle(cycle_number=cycle_num, force_scan=False, targeted_symbol=wl_sym)

            sink.seek(0)
            sink.truncate(0)

            cur_day = int(ts_sec // 86400)
            if int(ts_sec) % 86400 == 0 or idx == eval_end_idx - 1:
                if cur_day != last_recorded_day:
                    daily_equity.append((cur_day, trading_svc.mark_to_market_equity()))
                    last_recorded_day = cur_day

            done_bars = idx - eval_start_idx + 1
            if verbose and done_bars % 5000 == 0:
                elapsed = _real_time_mod.perf_counter() - t0_wall
                print(
                    f"[{scenario.name}] {done_bars}/{total_bars} bars | "
                    f"trades={len(trading_svc.closed_trades)} | cash=${trading_svc.cash_equity:.2f} | "
                    f"{elapsed:.1f}s",
                    flush=True,
                )

        # Close any remaining open position cleanly at final bar close for end-of-window accounting
        final_ts = float(ref_bars[eval_end_idx - 1]["close_ts_ms"]) / 1000.0
        sandbox.set_time(final_ts)
        for sym in list(trading_svc.active_positions.keys()):
            pos = trading_svc.active_positions[sym]
            rem = float(pos["contracts"])
            c_px = provider.current_price(sym)
            e_fill, g_pnl, e_fee, e_slip, fund = trading_svc._close_slice_financials(pos, rem, c_px, final_ts)
            trading_svc._finalize_close(sym, pos, e_fill, "END_OF_WINDOW", g_pnl, e_fee, e_slip, fund, final_ts)

        metrics = compute_scenario_metrics(
            scenario=scenario,
            trades=trading_svc.closed_trades,
            daily_equity=daily_equity,
            total_fees=trading_svc.total_fees_paid,
            total_slip=trading_svc.total_slippage_cost,
            total_funding=trading_svc.total_funding_cost,
            gross_win=trading_svc.gross_winning_pnl,
            rejections=dict(tracker.stats.get("rejections", {})),
            scans=int(tracker.stats.get("total_scans", 0)),
            sanity_1r_violations=trading_svc.sanity_1r_violations,
            sanity_offcandle_entries=trading_svc.sanity_offcandle_entries,
        )
        return {
            "metrics": metrics,
            "trades": trading_svc.closed_trades,
            "rejections": dict(tracker.stats.get("rejections", {})),
        }


# ---------------------------------------------------------------------------
# 7. Performance Metrics & Breakdown Aggregator
# ---------------------------------------------------------------------------
def compute_scenario_metrics(
    scenario: ScenarioConfig,
    trades: List[Dict[str, Any]],
    daily_equity: List[Tuple[int, float]],
    total_fees: float,
    total_slip: float,
    total_funding: float,
    gross_win: float,
    rejections: Dict[str, int],
    scans: int,
    sanity_1r_violations: int,
    sanity_offcandle_entries: int,
) -> Dict[str, Any]:
    n = len(trades)
    wins = [t for t in trades if t["net_pnl_usd"] > 0.0]
    losses = [t for t in trades if t["net_pnl_usd"] < 0.0]
    wr_pct = (len(wins) / n * 100.0) if n > 0 else 0.0

    sum_win_usd = sum(t["net_pnl_usd"] for t in wins)
    sum_loss_usd = sum(abs(t["net_pnl_usd"]) for t in losses)
    pf = (sum_win_usd / sum_loss_usd) if sum_loss_usd > 0 else (999.0 if sum_win_usd > 0 else 0.0)

    r_vals = [float(t["realized_r"]) for t in trades]
    win_r = [float(t["realized_r"]) for t in wins]
    loss_r = [float(t["realized_r"]) for t in losses]
    avg_win_r = (sum(win_r) / len(win_r)) if win_r else 0.0
    avg_loss_r = (sum(loss_r) / len(loss_r)) if loss_r else 0.0  # negative
    payoff = (avg_win_r / abs(avg_loss_r)) if (avg_win_r > 0 and avg_loss_r < 0) else 0.0

    exp_r = (sum(r_vals) / n) if n > 0 else 0.0
    net_pnl_usd = sum(t["net_pnl_usd"] for t in trades)
    exp_usd = (net_pnl_usd / n) if n > 0 else 0.0
    net_pnl_pct = (net_pnl_usd / scenario.initial_equity * 100.0) if scenario.initial_equity > 0 else 0.0

    # Trade-by-trade Peak-to-Trough MaxDD (% of equity curve & in R)
    eq = scenario.initial_equity
    eq_peak = eq
    max_dd_pct = 0.0
    cum_r = 0.0
    cum_r_peak = 0.0
    max_dd_r = 0.0
    consec_losses = 0
    max_consec_losses = 0

    for t in trades:
        eq += t["net_pnl_usd"]
        if eq > eq_peak:
            eq_peak = eq
        if eq_peak > 0:
            dd_pct = (eq_peak - eq) / eq_peak * 100.0
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct

        cum_r += t["realized_r"]
        if cum_r > cum_r_peak:
            cum_r_peak = cum_r
        dd_r = cum_r_peak - cum_r
        if dd_r > max_dd_r:
            max_dd_r = dd_r

        if t["net_pnl_usd"] < 0.0:
            consec_losses += 1
            if consec_losses > max_consec_losses:
                max_consec_losses = consec_losses
        elif t["net_pnl_usd"] > 0.0:
            consec_losses = 0

    # Daily Sharpe (annualized over 365 calendar days)
    sharpe = 0.0
    if len(daily_equity) >= 2:
        daily_rets: List[float] = []
        prev_eq = scenario.initial_equity
        for _, cur_eq in daily_equity:
            if prev_eq > 0:
                daily_rets.append((cur_eq - prev_eq) / prev_eq)
            prev_eq = cur_eq
        if len(daily_rets) >= 2:
            mean_r = sum(daily_rets) / len(daily_rets)
            var_r = sum((x - mean_r) ** 2 for x in daily_rets) / (len(daily_rets) - 1)
            std_r = math.sqrt(var_r)
            if std_r > 1e-12:
                sharpe = (mean_r / std_r) * math.sqrt(365.0)

    # Cost drag: (Fee + Slippage + Funding) / Gross Positive Trade Profit %
    gross_pos_before_costs = sum(
        float(t["gross_pnl_usd"]) + float(t["slippage_cost_usd"])
        for t in trades
        if (float(t["gross_pnl_usd"]) + float(t["slippage_cost_usd"])) > 0
    )
    friction_total = total_fees + total_slip
    friction_ratio_pct = (
        (friction_total / gross_pos_before_costs * 100.0)
        if gross_pos_before_costs > 0
        else (100.0 if friction_total > 0 else 0.0)
    )

    def _median(vals: List[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        mid = len(s) // 2
        return float(s[mid]) if len(s) % 2 == 1 else float(0.5 * (s[mid - 1] + s[mid]))

    indexed_wins = [
        (i, float(t["realized_r"]), float(t["net_pnl_usd"]))
        for i, t in enumerate(trades)
        if t["net_pnl_usd"] > 0.0
    ]
    top5_idx = {x[0] for x in sorted(indexed_wins, key=lambda x: (-x[1], -x[2]))[:5]}
    rem_trades = [t for i, t in enumerate(trades) if i not in top5_idx]
    rem_win_usd = sum(t["net_pnl_usd"] for t in rem_trades if t["net_pnl_usd"] > 0.0)
    rem_loss_usd = sum(abs(t["net_pnl_usd"]) for t in rem_trades if t["net_pnl_usd"] < 0.0)
    pf_ex_top5 = (rem_win_usd / rem_loss_usd) if rem_loss_usd > 0 else (999.0 if rem_win_usd > 0 else 0.0)
    cum_r_ex_top5 = sum(float(t["realized_r"]) for t in rem_trades)

    sl_pcts = [
        abs(float(t["entry_price"]) - float(t["initial_sl_price"])) / max(1e-9, float(t["entry_price"])) * 100.0
        for t in trades
    ]
    fric_rs = [
        (float(t["total_fee_usd"]) + float(t["slippage_cost_usd"]) + float(t["funding_cost_usd"]))
        / max(1e-9, float(t["planned_risk_usd"]))
        for t in trades
    ]

    return {
        "scenario": scenario.name,
        "initial_equity_usd": scenario.initial_equity,
        "final_equity_usd": round(scenario.initial_equity + net_pnl_usd, 4),
        "scans": scans,
        "trades": n,
        "avg_trades_per_month": round(n / 12.0, 2),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(wr_pct, 2),
        "profit_factor": round(pf, 3),
        "pf_ex_top5": round(pf_ex_top5, 3),
        "expectancy_r": round(exp_r, 4),
        "cumulative_r": round(sum(r_vals), 3),
        "cum_r_ex_top5": round(cum_r_ex_top5, 3),
        "expectancy_usd": round(exp_usd, 4),
        "avg_win_r": round(avg_win_r, 3),
        "avg_loss_r": round(avg_loss_r, 3),
        "payoff_ratio": round(payoff, 3),
        "median_sl_pct": round(_median(sl_pcts), 3),
        "median_friction_r": round(_median(fric_rs), 4),
        "net_pnl_usd": round(net_pnl_usd, 2),
        "net_pnl_pct": round(net_pnl_pct, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "max_dd_r": round(max_dd_r, 2),
        "max_consec_losses": max_consec_losses,
        "daily_sharpe_365": round(sharpe, 3),
        "total_fees_usd": round(total_fees, 2),
        "total_slippage_usd": round(total_slip, 2),
        "total_funding_usd": round(total_funding, 2),
        "friction_over_gross_win_pct": round(friction_ratio_pct, 2),
        "sanity_1r_violations": sanity_1r_violations,
        "sanity_offcandle_entries": sanity_offcandle_entries,
        "top_rejections": sorted(rejections.items(), key=lambda kv: -kv[1])[:15],
        "all_rejections": sorted(rejections.items(), key=lambda kv: -kv[1]),
    }


def build_breakdown(trades: List[Dict[str, Any]], key_fn) -> List[Dict[str, Any]]:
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
                "pf": round(pf, 2),
                "sum_r": round(sum_r, 3),
                "exp_r": round(exp_r, 3),
                "net_pnl_usd": round(net_u, 2),
            }
        )
    return rows


def export_trades_csv(scenario_name: str, trades: List[Dict[str, Any]], file_prefix: str = "backtest_trades_") -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{file_prefix}{scenario_name}.csv")
    fields = [
        "position_id",
        "scenario",
        "symbol",
        "direction",
        "strategy_mode",
        "macro_regime",
        "entry_type",
        "cohort",
        "open_time_utc",
        "close_time_utc",
        "hold_hours",
        "signal_entry_price",
        "entry_price",
        "bar_low_at_open",
        "bar_high_at_open",
        "exit_price",
        "initial_sl_price",
        "final_sl_price",
        "tp_price",
        "contracts",
        "notional_usd",
        "leverage",
        "tp1_hit",
        "tp1_fill_price",
        "close_reason",
        "gross_pnl_usd",
        "total_fee_usd",
        "slippage_cost_usd",
        "funding_cost_usd",
        "net_pnl_usd",
        "planned_risk_usd",
        "hard_max_risk_usd",
        "base_risk_pct",
        "final_risk_pct",
        "realized_r",
        "max_favorable_excursion_r",
        "equity_after_usd",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trades)
    return path


# ---------------------------------------------------------------------------
# 8. Sanity Check #3: Zero-Lookahead Prefix Equivalence Test
# ---------------------------------------------------------------------------
async def run_lookahead_prefix_sanity_test(
    bars_by_symbol: Dict[str, List[Dict[str, Any]]],
    cached_30m: Dict[str, Dict[int, Dict[str, Any]]],
    eval_start_idx: int,
    prefix_bars: int = 2500,
    scenario: Optional[ScenarioConfig] = None,
    eval_start_ms_bound: int = EVAL_START_MS,
) -> Tuple[bool, str]:
    """
    Runs `scenario` (default S2_PURE_EDGE_1000) strictly on time-truncated slice `close_ts_ms <= cutoff_close_ms`
    WITHOUT cached features, vs first `prefix_bars` of full un-truncated arrays WITH cached features.
    Requires bit-exact matching trades and metrics to prove zero lookahead leaks.
    """
    sc = scenario or SCENARIOS[1]
    ref_sym = "BTC-USD" if "BTC-USD" in bars_by_symbol else next(iter(bars_by_symbol))
    ref_bars = bars_by_symbol[ref_sym]
    prefix_end = min(len(ref_bars), eval_start_idx + prefix_bars)
    cutoff_close_ms = ref_bars[prefix_end - 1]["close_ts_ms"]

    truncated_bars: Dict[str, List[Dict[str, Any]]] = {}
    for sym, bars in bars_by_symbol.items():
        sliced = [b for b in bars if b["close_ts_ms"] <= cutoff_close_ms]
        if sliced:
            truncated_bars[sym] = sliced

    trunc_cache = build_or_load_30m_feature_cache(
        truncated_bars,
        eval_start_idx=eval_start_idx,
        eval_end_idx=prefix_end,
        use_disk_cache=False,
        eval_start_ms_bound=eval_start_ms_bound,
    )

    res_trunc = await run_scenario_async(
        sc, truncated_bars, cached_30m=trunc_cache, eval_start_idx=eval_start_idx, eval_end_idx=prefix_end, verbose=False
    )
    res_slice = await run_scenario_async(
        sc, bars_by_symbol, cached_30m=cached_30m, eval_start_idx=eval_start_idx, eval_end_idx=prefix_end, verbose=False
    )

    t_a = res_trunc["trades"]
    t_b = res_slice["trades"]
    if len(t_a) != len(t_b):
        return False, f"Prefix trade count mismatch: {len(t_a)} != {len(t_b)}"
    for i, (a, b) in enumerate(zip(t_a, t_b)):
        if (
            a["symbol"] != b["symbol"]
            or a["direction"] != b["direction"]
            or abs(a["entry_price"] - b["entry_price"]) > 1e-8
            or abs(a["exit_price"] - b["exit_price"]) > 1e-8
            or abs(a["net_pnl_usd"] - b["net_pnl_usd"]) > 1e-8
            or a["close_reason"] != b["close_reason"]
        ):
            return False, f"Prefix mismatch at trade #{i}: {a} vs {b}"

    return True, f"PASS ({len(t_a)} trades over {prefix_bars} bars [{sc.name}] matched identically to $0.0001, 0 lookahead)"


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint
# ---------------------------------------------------------------------------
def _run_scenario_worker(args: Tuple[ScenarioConfig, int, int, str, str]) -> Tuple[str, Dict[str, Any]]:
    sc, eval_start_idx, eval_end_idx, cache_path, file_prefix = args
    os.chdir(REPO_ROOT)
    if PYTHON_DIR not in sys.path:
        sys.path.insert(0, PYTHON_DIR)
    if sc.dataset_tag == "OOS_2024_2025":
        bars_by_symbol, _ = ensure_oos_csvs(force_refetch=False)
    else:
        bars_by_symbol = ensure_historical_csvs(force_refetch=False)
    with gzip.open(cache_path, "rb") as f:
        cached_30m = pickle.load(f)
    res = asyncio.run(
        run_scenario_async(
            sc, bars_by_symbol, cached_30m=cached_30m, eval_start_idx=eval_start_idx, eval_end_idx=eval_end_idx, verbose=True
        )
    )
    export_trades_csv(sc.name, res["trades"], file_prefix=file_prefix)
    return sc.name, res


async def main_async(args: argparse.Namespace) -> int:
    is_vn = (args.suite == "via_negativa")
    is_edge = (args.suite == "structural_edge")
    is_oos = (args.suite == "oos_validation")

    if is_oos:
        is_bars_by_sym = ensure_historical_csvs(force_refetch=False)
        oos_bars_by_sym, oos_manifest = ensure_oos_csvs(force_refetch=args.force_refetch)
        if args.fetch_only:
            print("[Done] IS & OOS 15m CSVs verified and cached.", flush=True)
            return 0

        is_ref_bars = is_bars_by_sym["BTC-USD"]
        is_eval_start_idx = next(i for i, b in enumerate(is_ref_bars) if b["open_ts_ms"] >= EVAL_START_MS)
        is_eval_end_idx = len(is_ref_bars)
        if args.max_eval_bars > 0:
            is_eval_end_idx = min(is_eval_end_idx, is_eval_start_idx + args.max_eval_bars)

        is_cache_path = _feature_cache_path(is_eval_start_idx, len(is_ref_bars))
        if not os.path.exists(is_cache_path):
            raise FileNotFoundError(
                f"Expected existing IS 30m cache at {is_cache_path}. Refusing to overwrite in oos_validation mode."
            )
        print(f"[Cache] Reusing IS cache {os.path.relpath(is_cache_path, REPO_ROOT)} (zero recalculation)...", flush=True)
        with gzip.open(is_cache_path, "rb") as f:
            is_cached_30m = pickle.load(f)

        oos_ref_bars = oos_bars_by_sym["BTC-USD"]
        oos_eval_start_idx = next(i for i, b in enumerate(oos_ref_bars) if b["open_ts_ms"] >= OOS_EVAL_START_MS)
        oos_eval_end_idx = len(oos_ref_bars)
        if args.max_eval_bars > 0:
            oos_eval_end_idx = min(oos_eval_end_idx, oos_eval_start_idx + args.max_eval_bars)

        oos_cache_path = os.path.join(OOS_CACHE_DIR, "features_30m_oos_2024_2025.pkl.gz")
        if os.path.exists(oos_cache_path):
            print(f"[Cache] Reusing OOS cache {os.path.relpath(oos_cache_path, REPO_ROOT)}...", flush=True)
        oos_cached_30m = build_or_load_30m_feature_cache(
            oos_bars_by_sym,
            eval_start_idx=oos_eval_start_idx,
            eval_end_idx=oos_eval_end_idx,
            use_disk_cache=True,
            cache_path_override=oos_cache_path,
            eval_start_ms_bound=OOS_EVAL_START_MS,
        )

        if args.cache_only:
            print("[Done] OOS 30m causal feature cache ready.", flush=True)
            return 0

        oos_prefix_msg = "SKIPPED"
        if not args.skip_sanity:
            p_bars = min(1500, oos_eval_end_idx - oos_eval_start_idx)
            print(f"[Sanity] Running OOS Zero-Lookahead prefix check ({p_bars} bars on T2_OOS_TRENDING_BASE)...", flush=True)
            ok, oos_prefix_msg = await run_lookahead_prefix_sanity_test(
                oos_bars_by_sym,
                cached_30m=oos_cached_30m,
                eval_start_idx=oos_eval_start_idx,
                prefix_bars=p_bars,
                scenario=OOS_SCENARIOS[2],
                eval_start_ms_bound=OOS_EVAL_START_MS,
            )
            print(f"[Sanity] OOS Lookahead check: {oos_prefix_msg}", flush=True)
            if not ok:
                return 2

        target_scenarios = [s for s in OOS_SCENARIOS if not args.scenarios or s.name in args.scenarios]
        file_prefix = "backtest_oos_"
        summary_name = "backtest_oos_summary.json"
        summary_out: Dict[str, Any] = {
            "suite": args.suite,
            "windows_utc": {
                "IS_2025_2026": {
                    "warmup_start": dt.datetime.fromtimestamp(WARMUP_START_MS / 1000, dt.timezone.utc).isoformat(),
                    "eval_start": dt.datetime.fromtimestamp(EVAL_START_MS / 1000, dt.timezone.utc).isoformat(),
                    "eval_end": dt.datetime.fromtimestamp(is_ref_bars[is_eval_end_idx - 1]["close_ts_ms"] / 1000, dt.timezone.utc).isoformat(),
                    "eval_bars_15m": is_eval_end_idx - is_eval_start_idx,
                },
                "OOS_2024_2025": {
                    "warmup_start": dt.datetime.fromtimestamp(OOS_WARMUP_START_MS / 1000, dt.timezone.utc).isoformat(),
                    "eval_start": dt.datetime.fromtimestamp(OOS_EVAL_START_MS / 1000, dt.timezone.utc).isoformat(),
                    "eval_end": dt.datetime.fromtimestamp(oos_ref_bars[oos_eval_end_idx - 1]["close_ts_ms"] / 1000, dt.timezone.utc).isoformat(),
                    "eval_bars_15m": oos_eval_end_idx - oos_eval_start_idx,
                },
            },
            "oos_data_coverage": oos_manifest,
            "oos_prefix_sanity": oos_prefix_msg,
            "scenarios": {},
            "split_half_h1_h2": {},
            "breakdowns": {},
        }

        use_parallel = (args.max_eval_bars == 0 and len(target_scenarios) > 1)
        scenario_results: Dict[str, Dict[str, Any]] = {}
        if use_parallel:
            print(f"\n=== Running {len(target_scenarios)} Full-Year Scenarios (IS + Blind OOS) in Parallel ===", flush=True)
            worker_args = []
            for sc in target_scenarios:
                if sc.dataset_tag == "OOS_2024_2025":
                    worker_args.append((sc, oos_eval_start_idx, oos_eval_end_idx, oos_cache_path, file_prefix))
                else:
                    worker_args.append((sc, is_eval_start_idx, is_eval_end_idx, is_cache_path, file_prefix))
            with ProcessPoolExecutor(max_workers=min(len(worker_args), os.cpu_count() or 2)) as pool:
                futs = [pool.submit(_run_scenario_worker, wa) for wa in worker_args]
                for fut in as_completed(futs):
                    sc_name, res = fut.result()
                    scenario_results[sc_name] = res
        else:
            for sc in target_scenarios:
                is_sc_oos = (sc.dataset_tag == "OOS_2024_2025")
                b_map = oos_bars_by_sym if is_sc_oos else is_bars_by_sym
                c_map = oos_cached_30m if is_sc_oos else is_cached_30m
                s_i = oos_eval_start_idx if is_sc_oos else is_eval_start_idx
                e_i = oos_eval_end_idx if is_sc_oos else is_eval_end_idx
                print(f"\n=== Running Scenario {sc.name} ({sc.dataset_tag}, slip={sc.slippage_per_side*100:.2f}%/side) ===", flush=True)
                res = await run_scenario_async(sc, b_map, cached_30m=c_map, eval_start_idx=s_i, eval_end_idx=e_i)
                export_trades_csv(sc.name, res["trades"], file_prefix=file_prefix)
                scenario_results[sc.name] = res

        for sc in target_scenarios:
            res = scenario_results[sc.name]
            m = res["metrics"]
            trades = res["trades"]
            csv_path = os.path.join(CACHE_DIR, f"{file_prefix}{sc.name}.csv")
            print(
                f"[{sc.name}] Trades={m['trades']} WR={m['win_rate_pct']}% PF={m['profit_factor']} (exTop5={m['pf_ex_top5']}) "
                f"ExpR={m['expectancy_r']}R CumR={m['cumulative_r']}R (exTop5={m['cum_r_ex_top5']}R) "
                f"NetPnL=${m['net_pnl_usd']} ({m['net_pnl_pct']}%) MaxDD={m['max_dd_pct']}% ({m['max_dd_r']}R) "
                f"MedSL={m['median_sl_pct']}% MedFric={m['median_friction_r']}R SanityViolations=(1R:{m['sanity_1r_violations']}, OffCandle:{m['sanity_offcandle_entries']}) "
                f"-> {os.path.relpath(csv_path, REPO_ROOT)}",
                flush=True,
            )
            summary_out["scenarios"][sc.name] = m
            cutoff_ts = OOS_H2_CUTOFF_TS if sc.dataset_tag == "OOS_2024_2025" else IS_H2_CUTOFF_TS
            h1_lbl = "H1_2024-11-27_2025-05-27" if sc.dataset_tag == "OOS_2024_2025" else "H1_2025-11-27_2026-05-27"
            h2_lbl = "H2_2025-05-27_2025-11-27" if sc.dataset_tag == "OOS_2024_2025" else "H2_2026-05-27_2026-11-27"
            summary_out["split_half_h1_h2"][sc.name] = build_breakdown(
                trades, lambda t, c=cutoff_ts, a=h1_lbl, b=h2_lbl: a if float(t["open_time"]) < c else b
            )
            summary_out["breakdowns"][sc.name] = {
                "by_symbol": build_breakdown(trades, lambda t: t["symbol"]),
                "by_direction": build_breakdown(trades, lambda t: t["direction"]),
                "by_regime": build_breakdown(trades, lambda t: t["macro_regime"]),
                "by_entry_type": build_breakdown(trades, lambda t: t.get("entry_type", "DIRECT_SCAN")),
                "by_strategy": build_breakdown(trades, lambda t: t["strategy_mode"]),
                "by_close_reason": build_breakdown(trades, lambda t: t["close_reason"]),
                "by_month": build_breakdown(trades, lambda t: t["open_time_utc"][:7]),
            }

        summary_path = os.path.join(CACHE_DIR, summary_name)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_out, f, indent=2, ensure_ascii=False)
        print(f"\n[Done] Summary written to {os.path.relpath(summary_path, REPO_ROOT)}", flush=True)
        return 0

    bars_by_symbol = ensure_historical_csvs(force_refetch=args.force_refetch)
    if args.fetch_only:
        print("[Done] Historical 15m CSVs verified and cached.", flush=True)
        return 0

    any_sym = next(iter(SYMBOLS))
    ref_bars = bars_by_symbol[any_sym]
    eval_start_idx = next(i for i, b in enumerate(ref_bars) if b["open_ts_ms"] >= EVAL_START_MS)
    eval_end_idx = len(ref_bars)
    if args.max_eval_bars > 0:
        eval_end_idx = min(eval_end_idx, eval_start_idx + args.max_eval_bars)

    reuse_full_cache = (is_vn or is_edge)
    if reuse_full_cache:
        full_cache_path = _feature_cache_path(eval_start_idx, len(ref_bars))
        if not os.path.exists(full_cache_path):
            raise FileNotFoundError(
                f"Expected existing 30m cache at {full_cache_path}. Refusing to rebuild in {args.suite} mode."
            )
        print(f"[Cache] Reusing existing {os.path.relpath(full_cache_path, REPO_ROOT)} (zero recalculation)...", flush=True)
        with gzip.open(full_cache_path, "rb") as f:
            cached_30m = pickle.load(f)
        cache_path = full_cache_path
    else:
        cached_30m = build_or_load_30m_feature_cache(
            bars_by_symbol, eval_start_idx=eval_start_idx, eval_end_idx=eval_end_idx, use_disk_cache=(args.max_eval_bars == 0)
        )
        cache_path = _feature_cache_path(eval_start_idx, eval_end_idx)

    if args.cache_only:
        print("[Done] 30m causal feature cache ready.", flush=True)
        return 0

    if not args.skip_sanity and not reuse_full_cache:
        p_bars = min(2000, eval_end_idx - eval_start_idx)
        print(f"[Sanity] Running Zero-Lookahead prefix equivalence check ({p_bars} bars)...", flush=True)
        ok, msg = await run_lookahead_prefix_sanity_test(
            bars_by_symbol, cached_30m=cached_30m, eval_start_idx=eval_start_idx, prefix_bars=p_bars
        )
        print(f"[Sanity] Lookahead check: {msg}", flush=True)
        if not ok:
            return 2

    if is_vn:
        suite_scenarios = VN_SCENARIOS
        file_prefix = "backtest_vn_"
        summary_name = "backtest_vn_summary.json"
    elif is_edge:
        suite_scenarios = EDGE_SCENARIOS
        file_prefix = "backtest_edge_"
        summary_name = "backtest_edge_summary.json"
    else:
        suite_scenarios = SCENARIOS
        file_prefix = "backtest_trades_"
        summary_name = "backtest_summary.json"
    target_scenarios = [s for s in suite_scenarios if not args.scenarios or s.name in args.scenarios]

    summary_out: Dict[str, Any] = {
        "suite": args.suite,
        "window_utc": {
            "warmup_start": dt.datetime.fromtimestamp(WARMUP_START_MS / 1000, dt.timezone.utc).isoformat(),
            "eval_start": dt.datetime.fromtimestamp(EVAL_START_MS / 1000, dt.timezone.utc).isoformat(),
            "eval_end": dt.datetime.fromtimestamp(ref_bars[eval_end_idx - 1]["close_ts_ms"] / 1000, dt.timezone.utc).isoformat(),
            "eval_bars_15m": eval_end_idx - eval_start_idx,
        },
        "scenarios": {},
        "breakdowns": {},
    }
    if is_edge:
        summary_out["split_half_h1_h2"] = {}

    use_parallel = (args.max_eval_bars == 0 and len(target_scenarios) > 1 and os.path.exists(cache_path))
    scenario_results: Dict[str, Dict[str, Any]] = {}

    if use_parallel:
        print(f"\n=== Running {len(target_scenarios)} Full-Year Scenarios ({args.suite}) in Parallel ===", flush=True)
        with ProcessPoolExecutor(max_workers=min(len(target_scenarios), os.cpu_count() or 2)) as pool:
            futs = [pool.submit(_run_scenario_worker, (sc, eval_start_idx, eval_end_idx, cache_path, file_prefix)) for sc in target_scenarios]
            for fut in as_completed(futs):
                sc_name, res = fut.result()
                scenario_results[sc_name] = res
    else:
        for sc in target_scenarios:
            print(f"\n=== Running Scenario {sc.name} (eq=${sc.initial_equity}, slip={sc.slippage_per_side*100:.2f}%/side, mode={sc.exit_mode}) ===", flush=True)
            res = await run_scenario_async(sc, bars_by_symbol, cached_30m=cached_30m, eval_start_idx=eval_start_idx, eval_end_idx=eval_end_idx)
            export_trades_csv(sc.name, res["trades"], file_prefix=file_prefix)
            scenario_results[sc.name] = res

    h2_cutoff_ts = dt.datetime(2026, 5, 27, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp()

    for sc in target_scenarios:
        res = scenario_results[sc.name]
        m = res["metrics"]
        csv_path = os.path.join(CACHE_DIR, f"{file_prefix}{sc.name}.csv")
        print(
            f"[{sc.name}] Trades={m['trades']} WR={m['win_rate_pct']}% PF={m['profit_factor']} (exTop5={m['pf_ex_top5']}) "
            f"ExpR={m['expectancy_r']}R CumR={m['cumulative_r']}R (exTop5={m['cum_r_ex_top5']}R) "
            f"NetPnL=${m['net_pnl_usd']} ({m['net_pnl_pct']}%) MaxDD={m['max_dd_pct']}% ({m['max_dd_r']}R) "
            f"MedSL={m['median_sl_pct']}% MedFric={m['median_friction_r']}R SanityViolations=(1R:{m['sanity_1r_violations']}, OffCandle:{m['sanity_offcandle_entries']}) "
            f"-> {os.path.relpath(csv_path, REPO_ROOT)}",
            flush=True,
        )
        summary_out["scenarios"][sc.name] = m
        if is_vn or is_edge or sc.name in ("S1_REAL_120", "S2_PURE_EDGE_1000"):
            trades = res["trades"]
            summary_out["breakdowns"][sc.name] = {
                "by_symbol": build_breakdown(trades, lambda t: t["symbol"]),
                "by_direction": build_breakdown(trades, lambda t: t["direction"]),
                "by_regime": build_breakdown(trades, lambda t: t["macro_regime"]),
                "by_entry_type": build_breakdown(trades, lambda t: t.get("entry_type", "DIRECT_SCAN")),
                "by_strategy": build_breakdown(trades, lambda t: t["strategy_mode"]),
                "by_close_reason": build_breakdown(trades, lambda t: t["close_reason"]),
                "by_month": build_breakdown(trades, lambda t: t["open_time_utc"][:7]),
            }
        if is_edge:
            trades = res["trades"]
            h1_h2 = build_breakdown(
                trades,
                lambda t: "H1_2025-11-27_2026-05-27" if float(t["open_time"]) < h2_cutoff_ts else "H2_2026-05-27_2026-11-27",
            )
            summary_out["split_half_h1_h2"][sc.name] = h1_h2
            if sc.name == "E2_DIRECT_2X_GEOMETRY" and trades:
                notionals_actual = []
                notionals_15 = []
                notionals_215 = []
                for t in trades:
                    ep = float(t["entry_price"])
                    slp = float(t["initial_sl_price"])
                    sl_ratio = abs(ep - slp) / max(1e-9, ep)
                    fee_ratio = (ep + slp) / max(1e-9, ep) * TAKER_FEE_PER_SIDE
                    eff_loss_ratio = max(1e-9, sl_ratio + fee_ratio)
                    r_pct = float(t.get("final_risk_pct") or 0.0)
                    if r_pct <= 0:
                        r_pct = 0.0215 if str(t.get("cohort", "")).upper() == "A" else 0.015
                    notionals_actual.append((120.0 * r_pct) / eff_loss_ratio)
                    notionals_15.append((120.0 * 0.015) / eff_loss_ratio)
                    notionals_215.append((120.0 * 0.0215) / eff_loss_ratio)

                def _med(xs: List[float]) -> float:
                    s = sorted(xs)
                    k = len(s) // 2
                    return float(s[k]) if len(s) % 2 == 1 else float(0.5 * (s[k - 1] + s[k]))

                summary_out["small_account_120_compat"] = {
                    "scenario": sc.name,
                    "trades": len(trades),
                    "clob_threshold_usd": 105.50,
                    "using_actual_risk_pct": {
                        "below_105_50_count": sum(1 for x in notionals_actual if x < 105.50),
                        "below_105_50_pct": round(sum(1 for x in notionals_actual if x < 105.50) / len(notionals_actual) * 100.0, 2),
                        "median_notional_usd": round(_med(notionals_actual), 2),
                    },
                    "at_fixed_1_50pct": {
                        "below_105_50_count": sum(1 for x in notionals_15 if x < 105.50),
                        "below_105_50_pct": round(sum(1 for x in notionals_15 if x < 105.50) / len(notionals_15) * 100.0, 2),
                        "median_notional_usd": round(_med(notionals_15), 2),
                    },
                    "at_fixed_2_15pct": {
                        "below_105_50_count": sum(1 for x in notionals_215 if x < 105.50),
                        "below_105_50_pct": round(sum(1 for x in notionals_215 if x < 105.50) / len(notionals_215) * 100.0, 2),
                        "median_notional_usd": round(_med(notionals_215), 2),
                    },
                }

    summary_path = os.path.join(CACHE_DIR, summary_name)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)
    print(f"\n[Done] Summary written to {os.path.relpath(summary_path, REPO_ROOT)}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Quantix V1 Offline Historical Backtester")
    p.add_argument(
        "--suite",
        choices=["standard", "via_negativa", "structural_edge", "oos_validation"],
        default="standard",
        help="Scenario suite to execute",
    )
    p.add_argument("--fetch-only", action="store_true", help="Only fetch & cache 15m Binance Futures CSVs")
    p.add_argument("--cache-only", action="store_true", help="Only build 30m causal MarketDataService feature cache")
    p.add_argument("--force-refetch", action="store_true", help="Force re-download of historical CSVs")
    p.add_argument("--skip-sanity", action="store_true", help="Skip 2000-bar prefix zero-lookahead sanity test")
    p.add_argument("--max-eval-bars", type=int, default=0, help="Truncate eval length for fast smoke runs")
    p.add_argument("--scenarios", nargs="*", default=None, help="Subset of scenario names to execute")
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
