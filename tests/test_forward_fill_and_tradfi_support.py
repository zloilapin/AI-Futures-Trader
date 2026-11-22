import os
import sys
import time
import pytest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))

from services.market_data_service import MarketDataService
from services.nado_trading_service import NadoTradingService
from agents.universe_agent import UniverseAgent
from core.data_quality_guard import DataQualityGuard


def test_forward_fill_internal_gap_2_3_candles():
    """
    Verifies that an internal gap of 2-3 candles is properly forward-filled:
    - flat candles: O = H = L = C = prev_close, volume = 0.0
    - exact timestamps step by step
    """
    base_ts = 1_700_000_000.0  # Unix timestamp in seconds
    step_sec = 15 * 60  # 900s for 15m

    # Input: Candle 0 at t=0, Candle 1 at t=3*900 (2 missing intervals in between)
    raw_candles = [
        {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.5, "volume": 50.0, "timestamp": base_ts},
        {"open": 101.5, "high": 103.0, "low": 101.0, "close": 102.8, "volume": 40.0, "timestamp": base_ts + (3 * step_sec)}
    ]

    filled = MarketDataService.forward_fill_candles(raw_candles, interval_min=15, max_gap_candles=16)

    # 1 real + 2 synthetic + 1 real = 4 candles total
    assert len(filled) == 4

    # Verify synthetic candle 1
    c1 = filled[1]
    assert c1["timestamp"] == base_ts + step_sec
    assert c1["open"] == 101.5
    assert c1["high"] == 101.5
    assert c1["low"] == 101.5
    assert c1["close"] == 101.5
    assert c1["volume"] == 0.0

    # Verify synthetic candle 2
    c2 = filled[2]
    assert c2["timestamp"] == base_ts + (2 * step_sec)
    assert c2["open"] == 101.5
    assert c2["high"] == 101.5
    assert c2["low"] == 101.5
    assert c2["close"] == 101.5
    assert c2["volume"] == 0.0

    # Verify final real candle
    c3 = filled[3]
    assert c3["timestamp"] == base_ts + (3 * step_sec)
    assert c3["close"] == 102.8
    assert c3["volume"] == 40.0


def test_forward_fill_continuous_candles_unmodified():
    """
    Verifies that a regular, unbroken series of candles is returned without distortion.
    """
    base_ts = 1_700_000_000.0
    step_sec = 900

    raw_candles = [
        {"open": 100.0 + i, "high": 101.0 + i, "low": 99.5 + i, "close": 100.5 + i, "volume": 10.0, "timestamp": base_ts + (i * step_sec)}
        for i in range(10)
    ]

    filled = MarketDataService.forward_fill_candles(raw_candles, interval_min=15, max_gap_candles=16)
    assert len(filled) == 10
    assert filled == raw_candles


def test_forward_fill_stale_tail_not_masked():
    """
    Safety invariant: forward_fill MUST NOT append synthetic candles after the last real candle.
    The tail timestamp must stay strictly honest so DataQualityGuard detects stale feeds.
    """
    stale_ts = time.time() - 7200.0  # 2 hours in the past
    step_sec = 900

    raw_candles = [
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10.0, "timestamp": stale_ts},
        {"open": 100.5, "high": 101.5, "low": 100.0, "close": 101.0, "volume": 12.0, "timestamp": stale_ts + step_sec}
    ]

    filled = MarketDataService.forward_fill_candles(raw_candles, interval_min=15, max_gap_candles=16)
    assert len(filled) == 2
    assert filled[-1]["timestamp"] == stale_ts + step_sec


def test_forward_fill_large_gap_exceeding_max_not_filled():
    """
    Verifies that continuous gaps exceeding max_gap_candles (>16 candles) are NOT filled,
    preserving major multi-hour feed outage detection.
    """
    base_ts = 1_700_000_000.0
    step_sec = 900

    # Gap of 20 intervals (5 hours)
    raw_candles = [
        {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.5, "volume": 50.0, "timestamp": base_ts},
        {"open": 105.0, "high": 106.0, "low": 104.0, "close": 105.5, "volume": 40.0, "timestamp": base_ts + (20 * step_sec)}
    ]

    filled = MarketDataService.forward_fill_candles(raw_candles, interval_min=15, max_gap_candles=16)
    # Gap > 16 -> should not fill
    assert len(filled) == 2
    assert filled[0]["timestamp"] == base_ts
    assert filled[1]["timestamp"] == base_ts + (20 * step_sec)


def test_tradfi_product_mapping_and_increments():
    """
    Verifies that XAUT (PID 28) and QQQ (PID 98) are correctly mapped in both services
    and present in NADO_SIZE_INCREMENTS.
    """
    mds = MarketDataService(exchange_name="NADO", logger=None)
    assert mds.product_map.get("XAUT") == 28
    assert mds.product_map.get("XAUT-USD") == 28
    assert mds.product_map.get("QQQ") == 98
    assert mds.product_map.get("QQQ-USD") == 98

    nts = NadoTradingService(nado_client=MagicMock())
    assert nts.product_map.get("XAUT") == 28
    assert nts.product_map.get("XAUT-USD") == 28
    assert nts.product_map.get("QQQ") == 98
    assert nts.product_map.get("QQQ-USD") == 98


def test_universe_agent_selects_xaut_and_qqq():
    """
    Verifies that UniverseAgent includes XAUT-USD and QQQ-USD in priority majors.
    """
    ua = UniverseAgent(logger=MagicMock())
    res = ua.select_deterministic_universe({"trending_perps": [
        {"symbol": "BTC-PERP", "volumeQuote": 1000000},
        {"symbol": "ETH-PERP", "volumeQuote": 900000},
        {"symbol": "SOL-PERP", "volumeQuote": 800000},
        {"symbol": "XAUT-PERP", "volumeQuote": 700000},
        {"symbol": "QQQ-PERP", "volumeQuote": 600000},
        {"symbol": "ZEC-PERP", "volumeQuote": 500000},
        {"symbol": "BNB-PERP", "volumeQuote": 400000},
    ]}, limit=7)

    selected = res.get("selected_pairs", [])
    assert "XAUT-USD" in selected
    assert "QQQ-USD" in selected
    assert "BTC-USD" in selected
    assert "ETH-USD" in selected
    assert "SOL-USD" in selected


def test_data_quality_guard_passes_forward_filled_candles():
    """
    Verifies that DataQualityGuard validates a market_data structure that contains
    forward-filled flat candles (O=H=L=C, volume=0.0) without raising validation errors.
    """
    now_ts = time.time()
    step_sec = 900

    candles = []
    for i in range(25):
        t = now_ts - ((25 - i) * step_sec) + 30.0  # Fresh recent candles
        if i in (10, 11):
            # Synthetic forward-filled candles
            candles.append({
                "open": 2500.0,
                "high": 2500.0,
                "low": 2500.0,
                "close": 2500.0,
                "volume": 0.0,
                "timestamp": t
            })
        else:
            candles.append({
                "open": 2495.0 + (i * 0.5),
                "high": 2502.0 + (i * 0.5),
                "low": 2490.0 + (i * 0.5),
                "close": 2500.0 + (i * 0.5),
                "volume": 15.0,
                "timestamp": t
            })

    market_data = {
        "price_data": {
            "current_price": candles[-1]["close"],
            "timestamp": now_ts - 10.0,
            "candles_20": candles
        },
        "order_book_data": {
            "best_bid": 2511.0,
            "best_ask": 2512.0
        },
        "derivatives_data": {
            "open_interest": 500000.0,
            "funding_rate": 0.0001,
            "timestamp": now_ts - 20.0
        }
    }

    dq = DataQualityGuard()
    is_valid, reason = dq.validate("XAUT-USD", market_data)
    assert is_valid is True, f"Expected valid market data, got: {reason}"
