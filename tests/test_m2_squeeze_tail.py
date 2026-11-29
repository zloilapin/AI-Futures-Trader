"""
Comprehensive verification suite for M2_SQUEEZE_TAIL live/shadow contour:
  1. >= 6-month historical Parity Gate (BTC-USD & ETH-USD) vs tools/backtest_htf_bench.py
  2. Closed-bar UTC causality (drop_unclosed_candles) & warmup gate (>= 186 4H, >= 31 1D)
  3. Open-tail lifecycle in NadoTradingService (tp_price=None, sync_with_exchange, no V1 exits, Chandelier trail, m2_trades.jsonl)
  4. $120 NATIVE_ONLY sizing/fees, dir cap 2/2, HWM 60% DD halt, BOT_MEMORY_DIR isolation, TG prefix & listener off
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from core.config import config  # noqa: E402
from core.state_store import StateStore  # noqa: E402
from run_m2_bot import run_m2_tick  # noqa: E402
from services.nado_trading_service import NadoTradingService  # noqa: E402
from services.telegram_bot_listener import TelegramBotListener  # noqa: E402
from services.telegram_service import TelegramService  # noqa: E402
from strategies.m2_squeeze_tail import (  # noqa: E402
    INTERVAL_SEC_1D,
    INTERVAL_SEC_4H,
    M2SignalEngine,
    NADO_E0_FALLBACK_SPECS,
    WARMUP_MIN_1D_BARS,
    WARMUP_MIN_4H_BARS,
    align_price,
    compute_chandelier_stop,
    compute_initial_sl,
    compute_m2_1r_order_size,
    drop_unclosed_candles,
)
from tools.backtest_htf_bench import (  # noqa: E402
    NADO_SPECS,
    _align_price as bench_align_price,
    _evaluate_4h_entry_signal as bench_eval_signal,
    _latest_1d_trend as bench_latest_1d_trend,
    build_htf_bars_and_indicators,
)


def _make_mock_market_info(product_id: int, size_inc: float, price_inc: float, min_notional: float = 100.0):
    book_info = SimpleNamespace(
        size_increment=str(int(round(size_inc * 1e18))),
        price_increment_x18=str(int(round(price_inc * 1e18))),
        min_size=str(int(round(min_notional * 1e18))),
    )
    return SimpleNamespace(
        product_id=product_id,
        book_info=book_info,
        oracle_price_x18=None,
    )


def _make_mock_trading_service(monkeypatch, tmp_path: Path, equity_usd: float = 120.0) -> NadoTradingService:
    mem_dir = tmp_path / "memory_m2"
    mem_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("BOT_MEMORY_DIR", str(mem_dir))
    monkeypatch.setattr(StateStore, "_base_dir_override", None)
    monkeypatch.setattr(config, "SHADOW_MODE", True)
    monkeypatch.setattr(config, "SHADOW_VIRTUAL_EQUITY_USD", equity_usd)
    monkeypatch.setattr(config, "BOT_MEMORY_DIR", str(mem_dir))
    monkeypatch.setattr(config, "MIN_NOTIONAL_FLOOR_USD", 35.0)
    monkeypatch.setattr(config, "ENABLE_HYBRID_SUB100", False)
    monkeypatch.setattr(config, "ENABLE_LATE_BE", True)
    monkeypatch.setattr(config, "ENABLE_PARTIAL_TP", True)

    svc = NadoTradingService(nado_client=None)
    svc.is_connected = True
    svc.default_subaccount_id = "0xshadowsubaccount"
    svc.product_map = {
        "BTC": 2,
        "BTC-USD": 2,
        "ETH": 4,
        "ETH-USD": 4,
        "SOL": 8,
        "SOL-USD": 8,
        "ZEC": 10,
        "ZEC-USD": 10,
        "HYPE": 12,
        "HYPE-USD": 12,
    }
    svc._market_cache = {
        2: _make_mock_market_info(2, 0.00005, 1.0),
        4: _make_mock_market_info(4, 0.001, 0.01),
        8: _make_mock_market_info(8, 0.1, 0.001),
        10: _make_mock_market_info(10, 0.01, 0.01),
        12: _make_mock_market_info(12, 0.1, 0.001),
    }
    svc._market_cache_ts = 1e18
    svc.client = MagicMock()
    svc.client.market.get_latest_market_price.return_value = None
    return svc


# ---------------------------------------------------------------------------
# 1. Parity Gate (>= 6 Months BTC & ETH vs backtest_htf_bench.py)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("symbol", ["BTC-USD", "ETH-USD"])
def test_parity_gate_6m_btc_eth(symbol: str):
    csv_path = REPO_ROOT / "data" / "backtest_cache" / "expanded_36m" / f"{symbol.replace('-', '_')}_15m.csv"
    assert csv_path.exists(), f"Missing backtest CSV for parity test: {csv_path}"

    df = pd.read_csv(csv_path)
    # 9-month slice (~270 days: >= 6 months eval + >= 31d warmup)
    start_ms = int(dt.datetime(2026, 2, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    eval_from_ms = int(dt.datetime(2026, 4, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    df = df[df["open_ts_ms"] >= start_ms].reset_index(drop=True)
    assert len(df) > 20_000, f"Expected > 6 months of 15m bars for {symbol}"

    htf_bench = build_htf_bars_and_indicators(df)
    p_inc = float(NADO_SPECS[symbol]["price_increment"])

    # Rebuild raw Nado-format closed bars from the exact resampled bars in htf_bench
    o15 = htf_bench["open_ms"]
    bars_4h: List[Dict[str, Any]] = []
    for k, cts_ms in enumerate(htf_bench["close_ts_4h"]):
        open_sec = (int(cts_ms) - INTERVAL_SEC_4H * 1000) // 1000
        bars_4h.append(
            {
                "timestamp": open_sec,
                "open": float(htf_bench["o4"][k]),
                "high": float(htf_bench["h4"][k]),
                "low": float(htf_bench["l4"][k]),
                "close": float(htf_bench["c4"][k]),
                "volume": 1.0,
            }
        )

    bars_1d: List[Dict[str, Any]] = []
    for pos, cts_ms in enumerate(htf_bench["close_ts_1d"]):
        open_sec = (int(cts_ms) - INTERVAL_SEC_1D * 1000) // 1000
        bars_1d.append(
            {
                "timestamp": open_sec,
                "open": float(htf_bench["c1d"][pos]),
                "high": float(htf_bench["c1d"][pos]),
                "low": float(htf_bench["c1d"][pos]),
                "close": float(htf_bench["c1d"][pos]),
                "volume": 1.0,
            }
        )

    engine = M2SignalEngine()
    feat_live = engine.compute_4h_1d_features(bars_4h, bars_1d, now_ts=1e12, already_closed=False)
    assert feat_live["n4"] == len(htf_bench["close_ts_4h"])
    assert feat_live["n1d"] == len(htf_bench["close_ts_1d"])

    signal_count = 0
    matched_signals: List[Dict[str, Any]] = []
    for k, cts_ms in enumerate(htf_bench["close_ts_4h"]):
        if int(cts_ms) < max(eval_from_ms, int(htf_bench["ready_open_ts_ms"])):
            continue
        bench_trend = bench_latest_1d_trend(htf_bench, int(cts_ms))
        bench_trig = bool(bench_trend is not None and bench_eval_signal("M2_SQUEEZE_TAIL", htf_bench, k, bench_trend))

        res_live = engine.evaluate_from_features(symbol, feat_live, k=k, price_increment=p_inc, enforce_warmup=True)
        assert (res_live.signal is not None) == bench_trig, f"Signal mismatch at bar k={k}, close={cts_ms}"

        if bench_trig:
            signal_count += 1
            assert res_live.signal == bench_trend
            c4_k = float(htf_bench["c4"][k])
            atr14_k = float(htf_bench["atr14_4h"][k])
            bench_sl = bench_align_price(
                c4_k - 2.0 * atr14_k if bench_trend == "LONG" else c4_k + 2.0 * atr14_k,
                p_inc,
                "floor" if bench_trend == "LONG" else "ceil",
            )
            assert res_live.initial_sl == pytest.approx(bench_sl, rel=0, abs=1e-9)
            matched_signals.append({"k": k, "dir": bench_trend, "entry": c4_k, "sl": bench_sl, "bar_close_ts": res_live.bar_close_ts})

            # Verify causal single-bar evaluate_signal + lookahead drop of unclosed bar (k+1)
            now_causal = float(int(cts_ms) // 1000) + 15.0
            res_causal = engine.evaluate_signal(symbol, bars_4h[: k + 2], bars_1d, now_ts=now_causal, price_increment=p_inc)
            assert res_causal.signal == bench_trend
            assert res_causal.bar_close_ts == int(cts_ms) // 1000
            assert res_causal.initial_sl == pytest.approx(bench_sl, rel=0, abs=1e-9)

    assert signal_count >= 5, f"Expected >=5 historical M2 signals over >=6M on {symbol}, got {signal_count}"

    # Verify step-by-step Chandelier trailing parity over sample matched signals
    for sig in matched_signals[:4]:
        k0 = sig["k"]
        direction = sig["dir"]
        sl_bench = sig["sl"]
        hi_b, lo_b = -1e18, 1e18
        sl_live = sig["sl"]
        hi_l, lo_l, last_ts_l = None, None, sig["bar_close_ts"]
        open_sec = float(sig["bar_close_ts"] + 15)

        # Entry bar itself (open_time >= bar_close_ts) must NOT move Chandelier
        upd0, sl_live, hi_l, lo_l, last_ts_l = compute_chandelier_stop(
            direction=direction,
            current_sl=sl_live,
            bar_high_4h=float(htf_bench["h4"][k0]),
            bar_low_4h=float(htf_bench["l4"][k0]),
            atr14_4h=float(htf_bench["atr14_4h"][k0]),
            price_increment=p_inc,
            highest_4h_high=hi_l,
            lowest_4h_low=lo_l,
            open_time=open_sec,
            bar_close_ts=sig["bar_close_ts"],
            last_chandelier_bar_ts=last_ts_l,
        )
        assert upd0 is False
        assert sl_live == sig["sl"]

        for k in range(k0 + 1, min(k0 + 40, len(htf_bench["h4"]))):
            atr14 = float(htf_bench["atr14_4h"][k])
            hk = float(htf_bench["h4"][k])
            lk = float(htf_bench["l4"][k])
            cts_sec = int(htf_bench["close_ts_4h"][k]) // 1000

            if direction == "LONG":
                hi_b = max(hi_b, hk)
                cand = bench_align_price(hi_b - 3.0 * atr14, p_inc, "floor")
                if cand > sl_bench:
                    sl_bench = cand
            else:
                lo_b = min(lo_b, lk)
                cand = bench_align_price(lo_b + 3.0 * atr14, p_inc, "ceil")
                if cand < sl_bench:
                    sl_bench = cand

            _, sl_live, hi_l, lo_l, last_ts_l = compute_chandelier_stop(
                direction=direction,
                current_sl=sl_live,
                bar_high_4h=hk,
                bar_low_4h=lk,
                atr14_4h=atr14,
                price_increment=p_inc,
                highest_4h_high=hi_l,
                lowest_4h_low=lo_l,
                open_time=open_sec,
                bar_close_ts=cts_sec,
                last_chandelier_bar_ts=last_ts_l,
            )
            assert sl_live == pytest.approx(sl_bench, rel=0, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. Closed-Bar Filtering & Warmup Gate
# ---------------------------------------------------------------------------
def test_drop_unclosed_candles_and_warmup_gate():
    # Nado UTC sample: 2026-11-28 17:50:32 UTC
    now_ts = dt.datetime(2026, 11, 28, 17, 50, 32, tzinfo=dt.timezone.utc).timestamp()
    t_1200 = int(dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc).timestamp())
    t_1600 = int(dt.datetime(2026, 11, 28, 16, 0, tzinfo=dt.timezone.utc).timestamp())  # unclosed until 20:00
    d_yest = int(dt.datetime(2026, 11, 27, 0, 0, tzinfo=dt.timezone.utc).timestamp())
    d_today = int(dt.datetime(2026, 11, 28, 0, 0, tzinfo=dt.timezone.utc).timestamp())  # unclosed until tomorrow

    raw_4h = [
        {"timestamp": t_1200, "open": 100, "high": 105, "low": 99, "close": 104, "volume": 10},
        {"timestamp": t_1600, "open": 104, "high": 110, "low": 103, "close": 109, "volume": 20},
    ]
    raw_1d = [
        {"timestamp": d_yest, "open": 95, "high": 105, "low": 94, "close": 102, "volume": 100},
        {"timestamp": d_today, "open": 102, "high": 110, "low": 101, "close": 109, "volume": 50},
    ]

    closed_4h = drop_unclosed_candles(raw_4h, INTERVAL_SEC_4H, now_ts=now_ts)
    closed_1d = drop_unclosed_candles(raw_1d, INTERVAL_SEC_1D, now_ts=now_ts)
    assert [c["timestamp"] for c in closed_4h] == [t_1200]
    assert [c["timestamp"] for c in closed_1d] == [d_yest]

    # Warmup gate (< 186 closed 4H or < 31 closed 1D -> WARMUP_INSUFFICIENT)
    engine = M2SignalEngine()
    res = engine.evaluate_signal("BTC-USD", closed_4h, closed_1d, now_ts=now_ts)
    assert res.signal is None
    assert res.reason == "WARMUP_INSUFFICIENT"


# ---------------------------------------------------------------------------
# 3. Open-Tail Execution, No V1 Exits, Chandelier, Sync & Journal
# ---------------------------------------------------------------------------
def test_open_tail_execution_chandelier_sync_and_close(monkeypatch, tmp_path: Path):
    svc = _make_mock_trading_service(monkeypatch, tmp_path, equity_usd=120.0)

    ok = asyncio.run(
        svc.open_position(
            symbol="BTC-USD",
            direction="LONG",
            entry_price=90000.0,
            notional_usd=105.0,
            tp_price=None,
            sl_price=88500.0,
            leverage=5,
            original_thesis="M2 unit test open tail",
            contracts=0.00115,
            atr_value=750.0,
            approved_risk_usd=1.80,
            planned_risk_usd=1.80,
            strategy_mode="M2_SQUEEZE_TAIL",
            strategy_engine="M2_SQUEEZE",
            open_tail=True,
            atr14_4h=750.0,
            last_chandelier_bar_ts=1_700_000_000,
            m2_entry_fee_usd=0.0368,
            m2_tier="TIER_A_NATIVE",
        )
    )
    assert ok is True
    pos = svc.active_positions["BTC-USD"]
    assert pos["tp_price"] == 0.0
    assert pos["open_tail"] is True
    assert pos["strategy_engine"] == "M2_SQUEEZE"
    assert pos["is_anti_bot"] is False

    # Huge favorable rally (+20%) must NEVER hit TP or LATE_BE on M2 open-tail
    pos["highest_price"] = 108000.0
    reports_up = asyncio.run(svc.check_and_update_positions("BTC-USD", current_price=108000.0))
    assert reports_up == []
    assert "BTC-USD" in svc.active_positions
    assert pos["sl_price"] == 88500.0  # Untouched by V1 ratchets

    # Chandelier update moves SL upward and marks TRAILING
    ok_sl = asyncio.run(svc.update_stop_loss("BTC-USD", 96000.0, new_protection_state="TRAILING"))
    assert ok_sl is True
    assert svc.active_positions["BTC-USD"]["sl_price"] == 96000.0

    # Sync with exchange preserves open_tail without flagging tp_price=0 as unverified
    svc.client.subaccount.get_subaccounts.return_value = SimpleNamespace(
        subaccounts=[SimpleNamespace(subaccount="0xshadowsubaccount")]
    )
    svc.client.market.get_open_trigger_orders.return_value = SimpleNamespace(orders=[])
    asyncio.run(svc.update_stop_loss("BTC-USD", 96500.0, new_protection_state="TRAILING"))
    saved = StateStore.load("data/memory/active_positions.json", default={})
    assert saved["BTC-USD"]["open_tail"] is True
    assert saved["BTC-USD"]["tp_price"] == 0.0

    # Breach of trailed SL closes cleanly, updates shadow_equity.json & appends m2_trades.jsonl
    closed = asyncio.run(svc.force_close_position("BTC-USD", bypass_check=True, exit_reason="TRAILING_STOP"))
    assert closed[0] is True
    assert "BTC-USD" not in svc.active_positions

    jsonl_file = tmp_path / "memory_m2" / "m2_trades.jsonl"
    assert jsonl_file.exists()
    rows = [json.loads(line) for line in jsonl_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["strategy_engine"] == "M2_SQUEEZE"
    assert rows[0]["open_tail"] is True
    assert rows[0]["close_reason"] == "TRAILING_STOP"

    shadow_eq = json.loads((tmp_path / "memory_m2" / "shadow_equity.json").read_text(encoding="utf-8"))
    assert shadow_eq["current_equity"] != 120.0


def test_sync_with_exchange_preserves_open_tail_with_zero_tp(monkeypatch, tmp_path: Path):
    svc = _make_mock_trading_service(monkeypatch, tmp_path, equity_usd=120.0)
    monkeypatch.setattr(config, "SHADOW_MODE", False)  # Exercise exchange sync restoration branch
    StateStore.save(
        "data/memory/active_positions.json",
        {
            "ETH-USD": {
                "symbol": "ETH-USD",
                "direction": "LONG",
                "entry_price": 3000.0,
                "sl_price": 2900.0,
                "initial_sl": 2900.0,
                "tp_price": 0.0,
                "strategy_engine": "M2_SQUEEZE",
                "strategy_mode": "M2_SQUEEZE_TAIL",
                "open_tail": True,
                "highest_4h_high": 3250.0,
                "last_chandelier_bar_ts": 1_700_014_400,
                "atr14_4h": 50.0,
                "sl_digest": "0xsl123",
            }
        },
    )
    svc.active_positions = {}
    svc.get_active_positions = AsyncMock(
        return_value=[{"symbol": "ETH-USD", "direction": "LONG", "entry_price": 3000.0, "amount": 0.04, "size_usd": 120.0, "leverage": 5}]
    )
    svc.client.market.get_open_trigger_orders.return_value = SimpleNamespace(orders=[])

    asyncio.run(svc.sync_with_exchange(is_startup=True))
    eth = svc.active_positions["ETH-USD"]
    assert eth["open_tail"] is True
    assert eth["strategy_engine"] == "M2_SQUEEZE"
    assert eth["tp_price"] == 0.0
    assert eth["highest_4h_high"] == 3250.0
    assert eth["last_chandelier_bar_ts"] == 1_700_014_400
    assert eth["unverified_triggers"] is False


# ---------------------------------------------------------------------------
# 4. Sizing ($120 NATIVE_ONLY), Cap 2/2, HWM DD Halt, Isolation & TG
# ---------------------------------------------------------------------------
def test_1r_native_only_sizing_and_min_fee():
    # $120 equity * 3% = $3.60 risk budget
    # Wide stop where max safe 1R position notional falls below $101 -> SKIP in NATIVE_ONLY, ALLOW in HYBRID
    fill_px = 100.0
    sl_px = 95.0  # $5/unit stop -> ~$70 max notional (< $101)
    res_native, tag_native = compute_m2_1r_order_size(
        execution_policy="NATIVE_ONLY",
        equity_usd=120.0,
        risk_pct=3.0,
        fill_price=fill_px,
        sl_price=sl_px,
        size_increment=0.1,
        min_size=0.1,
        min_notional=100.0,
    )
    assert res_native is None
    assert tag_native == "M2_SKIP_BELOW_NATIVE_MIN"

    res_hyb, tag_hyb = compute_m2_1r_order_size(
        execution_policy="HYBRID",
        equity_usd=120.0,
        risk_pct=3.0,
        fill_price=fill_px,
        sl_price=sl_px,
        size_increment=0.1,
        min_size=0.1,
        min_notional=100.0,
    )
    assert tag_hyb == "OK" and res_hyb is not None
    assert res_hyb.tier == "TIER_B_HYBRID"
    assert res_hyb.planned_risk_usd <= 3.60 * (1.0 + 1e-6)
    # Check $100 min fee floor is included on both sides when notional < $100
    assert res_hyb.entry_fee_usd == pytest.approx(100.0 * 0.00035)
    assert res_hyb.est_exit_fee_usd == pytest.approx(100.0 * 0.00035)

    # Tight stop on $120 equity fits >= $101 NATIVE_ONLY cleanly
    res_ok, tag_ok = compute_m2_1r_order_size(
        execution_policy="NATIVE_ONLY",
        equity_usd=120.0,
        risk_pct=3.0,
        fill_price=100.0,
        sl_price=97.5,  # $2.50 risk/unit -> ~$140 notional >= $101
        size_increment=0.1,
        min_size=0.1,
        min_notional=100.0,
    )
    assert tag_ok == "OK" and res_ok is not None
    assert res_ok.notional_usd >= 101.0
    assert res_ok.planned_risk_usd <= 3.60 * (1.0 + 1e-6)


def test_dir_cap_hwm_halt_and_isolation(monkeypatch, tmp_path: Path):
    svc = _make_mock_trading_service(monkeypatch, tmp_path, equity_usd=500.0)
    monkeypatch.setattr(config, "M2_DIR_CAP", 2)
    monkeypatch.setattr(config, "M2_RISK_PCT", 3.0)
    monkeypatch.setattr(config, "M2_EXECUTION_POLICY", "NATIVE_ONLY")
    monkeypatch.setattr(config, "M2_MAX_DD_HALT_PCT", 60.0)
    monkeypatch.setenv("TELEGRAM_ALERT_PREFIX", "[M2-SHADOW]")
    monkeypatch.setenv("ENABLE_TELEGRAM_LISTENER", "false")
    monkeypatch.setattr(config, "ENABLE_TELEGRAM_LISTENER", False)

    # Memory isolation verification: StateStore points into tmp_path/memory_m2, never default memory
    norm_active = StateStore._normalize_path("data/memory/active_positions.json")
    assert str(tmp_path / "memory_m2").lower() in norm_active.lower()
    assert StateStore.get_memory_dir().lower() == str((tmp_path / "memory_m2")).lower()

    # Telegram prefix & listener disabled verification
    assert TelegramService._apply_alert_prefix("Hello") == "[M2-SHADOW] Hello"
    assert TelegramService._apply_alert_prefix("[M2-SHADOW] Hello") == "[M2-SHADOW] Hello"
    listener = TelegramBotListener(svc)
    asyncio.run(listener.start_listening())
    assert listener.running is False

    # Synthesize squeeze-breakout LONG dataset (closed bars)
    now_ts = dt.datetime(2026, 6, 15, 4, 0, 15, tzinfo=dt.timezone.utc).timestamp()
    t0_1d = int(now_ts) - 50 * INTERVAL_SEC_1D - 15
    t0_1d = (t0_1d // INTERVAL_SEC_1D) * INTERVAL_SEC_1D
    c1d = [{"timestamp": t0_1d + i * INTERVAL_SEC_1D, "open": 100 + i * 0.5, "high": 101 + i * 0.5, "low": 99 + i * 0.5, "close": 100.5 + i * 0.5, "volume": 100} for i in range(45)]
    t_end_4h = ((int(now_ts) // INTERVAL_SEC_4H) * INTERVAL_SEC_4H) - INTERVAL_SEC_4H
    c4 = []
    for i in range(WARMUP_MIN_4H_BARS + 5):
        ts = t_end_4h - (WARMUP_MIN_4H_BARS + 4 - i) * INTERVAL_SEC_4H
        if i < WARMUP_MIN_4H_BARS + 4:
            px = 100.0
            c4.append({"timestamp": ts, "open": px, "high": px + 0.05, "low": px - 0.05, "close": px, "volume": 10})
        else:
            c4.append({"timestamp": ts, "open": 100.0, "high": 106.0, "low": 99.9, "close": 105.5, "volume": 100})

    class FakeMDS:
        def __init__(self):
            self._candle_cache = {"stale": 1}

        async def _fetch_nado_candles(self, symbol: str, interval_min: int, limit: int = 250):
            return list(c4) if interval_min == 240 else list(c1d)

    mds = FakeMDS()
    tg = MagicMock()
    tg.send_message = AsyncMock(return_value=True)
    engine = M2SignalEngine()

    res = asyncio.run(
        run_m2_tick(
            engine=engine,
            mds=mds,
            trading_service=svc,
            tg_service=tg,
            symbols=["BTC-USD", "ETH-USD", "SOL-USD"],
            now_ts=now_ts,
            evaluate_entries=True,
        )
    )
    # 3 LONG signals generated, capped at M2_DIR_CAP=2
    assert len(res["entries_opened"]) == 2
    assert "M2_SKIP_DIR_CAP" in res["skips"].get("SOL-USD", "")

    # Now simulate >= 60% HWM drawdown: peak=$500, cash_equity dropped to $180 -> DD = 64%
    sh_state = svc._get_shadow_equity_state()
    sh_state["current_equity"] = 180.0
    StateStore.save("data/memory/shadow_equity.json", sh_state)
    svc.active_positions.clear()

    res_halt = asyncio.run(
        run_m2_tick(
            engine=engine,
            mds=mds,
            trading_service=svc,
            tg_service=tg,
            symbols=["BTC-USD", "ETH-USD", "SOL-USD"],
            now_ts=now_ts + INTERVAL_SEC_4H,
            evaluate_entries=True,
        )
    )
    assert res_halt["halted"] is True
    assert res_halt["entries_opened"] == []
    assert any("M2 KILL-SWITCH HALT" in str(call.args[0]) for call in tg.send_message.await_args_list)


def test_protection_degraded_calls_emergency_protect_without_typeerror(monkeypatch, tmp_path: Path):
    svc = _make_mock_trading_service(monkeypatch, tmp_path, equity_usd=500.0)
    monkeypatch.setattr(config, "SHADOW_MODE", False)
    monkeypatch.setattr(config, "ENABLE_MAKER_LIMIT_ENTRY", False)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    svc.wallet = MagicMock()
    svc.wallet.get_address.return_value = "0x1111111111111111111111111111111111111111"
    svc.fast_monitor_disabled = True
    svc.is_software_protection_confirmed = MagicMock(return_value=False)

    filled_qty_x18 = str(int(round(0.0012 * 1e18)))
    filled_quote_x18 = str(int(round(108.0 * 1e18)))
    svc.client.market.place_order.return_value = SimpleNamespace(data=SimpleNamespace(digest="0xfill_degraded"))
    svc.client.market.get_historical_orders_by_digest.return_value = SimpleNamespace(
        orders=[SimpleNamespace(base_filled=filled_qty_x18, quote_filled=filled_quote_x18, fee=0)]
    )
    svc.client.market.place_price_trigger_order.side_effect = RuntimeError("Native trigger placement rejected")
    svc.client.context.indexer_client = None
    svc.force_close_position = AsyncMock(return_value=(True, -0.25))

    calls: List[Dict[str, Any]] = []
    real_emergency = NadoTradingService.emergency_protect_risk_breach

    async def _spy_emergency(self_arg, *args, **kwargs):
        calls.append({"args": args, "kwargs": dict(kwargs)})
        return await real_emergency(self_arg, *args, **kwargs)

    monkeypatch.setattr(svc, "emergency_protect_risk_breach", _spy_emergency.__get__(svc, NadoTradingService))

    ok = asyncio.run(
        svc.open_position(
            symbol="BTC-USD",
            direction="LONG",
            entry_price=90000.0,
            notional_usd=108.0,
            tp_price=None,
            sl_price=88500.0,
            leverage=5,
            original_thesis="Test PROTECTION_DEGRADED path",
            contracts=0.0012,
            atr_value=750.0,
            approved_risk_usd=10.0,
            planned_risk_usd=1.80,
            strategy_engine="M2_SQUEEZE",
            open_tail=True,
        )
    )

    assert ok is False
    assert svc.last_execution_status == "ABORTED_PROTECTION_FAILURE"
    assert len(calls) == 1
    assert "PROTECTION_DEGRADED" in str(calls[0]["kwargs"].get("reason", ""))
    assert calls[0]["kwargs"].get("contracts") == pytest.approx(0.0012, rel=0, abs=1e-9)
    svc.force_close_position.assert_awaited_once_with("BTC-USD", bypass_check=True, max_retries=3)
    assert "BTC-USD" not in svc.active_positions

