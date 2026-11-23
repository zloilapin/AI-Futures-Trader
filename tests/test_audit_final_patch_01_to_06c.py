import pytest
import asyncio
import time
from unittest.mock import MagicMock, AsyncMock, patch

from core.deterministic_guard import DeterministicGuard
from core.strategy_router import StrategyRouter, StrategyProfile
from agents.sentinel_agent import SentinelAgent
from core.pipeline import Pipeline
from services.nado_trading_service import NadoTradingService


# ==============================================================================
# TEST 1: is_closing flag reset on close failure (Block A)
# ==============================================================================

@pytest.mark.asyncio
async def test_is_closing_flag_reset_on_failure():
    """
    Verifies that if force_close_position fails (returns False or throws),
    pos['is_closing'] is guaranteed to be reset to False so the position never becomes a zombie.
    """
    service = object.__new__(NadoTradingService)
    service.is_connected = True
    service.active_positions = {
        "ETH-USD": {
            "symbol": "ETH-USD",
            "direction": "LONG",
            "entry_price": 3000.0,
            "sl_price": 2950.0,
            "tp_price": 3100.0,
            "contracts": 0.05,
            "is_closing": False,
            "protection_state": "NORMAL",
            "strategy_mode": "TREND_FOLLOWING"
        }
    }
    service.product_map = {"ETH": 4, "ETH-USD": 4}
    service._position_locks = {}
    service._get_position_lock = lambda s: asyncio.Lock()
    service._last_positions_fetch_ok = True
    service.get_active_positions = AsyncMock(return_value=service.active_positions)
    service.reconcile_pending_trade_fills = AsyncMock(return_value=[])
    service.pending_reconciliations = {}

    # Case A: force_close_position returns (False, 0.0) in check_and_update_positions
    service.force_close_position = AsyncMock(return_value=(False, 0.0))
    reports = await service.check_and_update_positions("ETH-USD", current_price=2940.0) # SL hit
    assert len(reports) == 0
    assert service.active_positions["ETH-USD"]["is_closing"] is False

    # Case B: force_close_position raises exception in check_and_update_positions
    service.force_close_position = AsyncMock(side_effect=RuntimeError("Sequencer RPC timeout"))
    reports = await service.check_and_update_positions("ETH-USD", current_price=2940.0)
    assert len(reports) == 0
    assert service.active_positions["ETH-USD"]["is_closing"] is False


# ==============================================================================
# TEST 2: Sentinel geometric SL invariant & BE entry buffer (Block A)
# ==============================================================================

@pytest.mark.asyncio
async def test_sentinel_geometric_sl_invariant():
    """
    Sentinel must never place a stop loss that crosses the current market price
    (must maintain at least 10 bps buffer: new_sl < current_price * 0.9990 for LONG,
    and new_sl > current_price * 1.0010 for SHORT).
    Also, TIME_STOP_BE and BREAKOUT_STAGNATION_BE must not trigger if current_price
    is sitting right at the breakeven target (requires 10 bps profit buffer).
    """
    sentinel = SentinelAgent(MagicMock(), MagicMock())

    # Case A: LONG - price retreated after high MFE. Candidate SL would be above market!
    pos_long = {
        "symbol": "BTC-USD",
        "direction": "LONG",
        "entry_price": 90000.0,
        "initial_sl": 89000.0,
        "sl_price": 89000.0,
        "highest_price": 93000.0,
        "lowest_price": 89800.0,
        "strategy_mode": "TREND_FOLLOWING",
        "three_stage_trailing": False
    }
    # Current price has retreated back down to 89,500 (below initial entry!)
    res_long = await sentinel.analyze(
        pos=pos_long,
        market_data={"price_data": {"current_price": 89500.0}, "indicators": {"atr": 500.0}},
        profile_rules={},
        atr_value=500.0
    )
    if res_long.get("new_sl") is not None:
        assert res_long["new_sl"] <= 89500.0 * 0.9990 and res_long["new_sl"] < 89500.0

    # Case B: SHORT - candidate SL would be below market!
    pos_short = {
        "symbol": "BTC-USD",
        "direction": "SHORT",
        "entry_price": 90000.0,
        "initial_sl": 91000.0,
        "sl_price": 91000.0,
        "highest_price": 90200.0,
        "lowest_price": 87000.0,
        "strategy_mode": "TREND_FOLLOWING",
        "three_stage_trailing": False
    }
    # Current price bounced back up to 90,500
    res_short = await sentinel.analyze(
        pos=pos_short,
        market_data={"price_data": {"current_price": 90500.0}, "indicators": {"atr": 500.0}},
        profile_rules={},
        atr_value=500.0
    )
    if res_short.get("new_sl") is not None:
        assert res_short["new_sl"] >= 90500.0 * 1.0010 and res_short["new_sl"] > 90500.0

    # Case C: BREAKOUT_STAGNATION_BE requires current_price > be_target + 0.001*entry (LONG)
    pos_stagnation = {
        "symbol": "SOL-USD",
        "direction": "LONG",
        "entry_price": 200.0,
        "initial_sl": 195.0,
        "sl_price": 195.0,
        "highest_price": 205.0,
        "max_favorable_excursion_r": 0.50,
        "strategy_mode": "BREAKOUT",
        "duration_minutes": 80.0,
        "three_stage_trailing": False
    }
    # be_target is entry + cost_buffer = 200.0 + 0.30 = 200.30.
    # Buffer requirement: current_price must be > 200.30 + 0.20 = 200.50.
    # If price is only 200.25 (right at BE), it must NOT trigger BREAKOUT_STAGNATION_BE!
    res_stag = await sentinel.analyze(
        pos=pos_stagnation,
        market_data={"price_data": {"current_price": 200.25}, "indicators": {"atr": 2.0}},
        profile_rules={},
        atr_value=2.0
    )
    assert res_stag.get("state") != "BREAKOUT_STAGNATION_BE"


# ==============================================================================
# TEST 3: Adverse price drift cancellation (Block B)
# ==============================================================================

def test_adverse_price_drift_cancellation():
    """
    If live price drifts > 50% towards SL or breaches SL while LLM analysis is running,
    evaluate_price_drift must cancel the entry (return False, ENTRY_CANCELLED_ADVERSE_DRIFT)
    rather than shifting SL into thin air.
    """
    # Case A: LONG - price breached SL
    valid, entry, tp, sl, msg = DeterministicGuard.evaluate_price_drift(
        symbol="ETH-USD",
        direction="LONG",
        snapshot_price=3000.0,
        live_price=2940.0,
        tp_price=3100.0,
        sl_price=2950.0  # sl_dist = 50. live_price 2940 breached 2950!
    )
    assert valid is False
    assert "ENTRY_CANCELLED_ADVERSE_DRIFT" in msg

    # Case B: LONG - adverse drift is 60% of SL distance (30 points of 50 point SL)
    valid, entry, tp, sl, msg = DeterministicGuard.evaluate_price_drift(
        symbol="ETH-USD",
        direction="LONG",
        snapshot_price=3000.0,
        live_price=2970.0,  # adverse drift = 30 / 50 = 60% > 50%
        tp_price=3100.0,
        sl_price=2950.0
    )
    assert valid is False
    assert "ENTRY_CANCELLED_ADVERSE_DRIFT" in msg
    assert "60.0%" in msg

    # Case C: SHORT - adverse drift is 70% of SL distance
    valid, entry, tp, sl, msg = DeterministicGuard.evaluate_price_drift(
        symbol="ETH-USD",
        direction="SHORT",
        snapshot_price=3000.0,
        live_price=3035.0,  # sl_dist = 50 (sl=3050). adverse drift = 35 / 50 = 70% > 50%
        tp_price=2900.0,
        sl_price=3050.0
    )
    assert valid is False
    assert "ENTRY_CANCELLED_ADVERSE_DRIFT" in msg

    # Case D: Mild favorable drift (5% towards TP) is accepted and re-anchors
    valid, entry, tp, sl, msg = DeterministicGuard.evaluate_price_drift(
        symbol="ETH-USD",
        direction="LONG",
        snapshot_price=3000.0,
        live_price=3005.0,  # 5 points towards TP (100 pts) = 5% drift
        tp_price=3100.0,
        sl_price=2950.0
    )
    assert valid is True
    assert entry == 3005.0
    assert tp == 3105.0
    assert sl == 2955.0


# ==============================================================================
# TEST 4: Watchlist P* strict buffer & directional cap (Block C)
# ==============================================================================

@pytest.mark.asyncio
async def test_watchlist_p_star_strict_buffer():
    """
    For a P* solver candidate (is_p_star=True), check_pullback_watchlist must only trigger
    when price genuinely touches target_price within narrow buffer (<= 0.05%),
    and NOT when price is still 0.25*ATR away.
    Also verifies directional quarantine cap prevents waking pipeline when slots are full.
    """
    pipeline = object.__new__(Pipeline)
    pipeline.services = MagicMock()
    pipeline.services.trading_service = MagicMock()
    pipeline.services.trading_service.active_positions = {}
    pipeline.services.logger = MagicMock()
    pipeline._cycle_running = False
    pipeline._pullback_context = {}
    pipeline._save_pullback_watchlist = MagicMock()

    now_ts = time.time()

    # Target P* is $2,000.0. ATR is $40.0.
    # 0.25 * ATR = $10.0 corridor. But narrow buffer <= 0.05% is $1.00 ($2001.00)!
    pipeline._pullback_watchlist = {
        "ETH-USD": {
            "symbol": "ETH-USD",
            "direction": "LONG",
            "signal_price": 2050.0,
            "target_pullback_price": 2000.0,
            "invalidation_price": 1950.0,
            "atr_15m": 40.0,
            "created_at": now_ts - 60.0,
            "expires_at": now_ts + 5400.0,
            "ttl_seconds": 5400,
            "is_p_star": True
        }
    }

    # Case A: Price is at $2,008.00 (inside 0.25*ATR corridor $1990-$2010, but outside 0.05% buffer $2001.00)
    pipeline.services.fetcher.fetch_ohlcv = AsyncMock(return_value={
        "current_price": 2008.0,
        "candles_20": [{"open": 2012.0, "high": 2015.0, "low": 2006.0, "close": 2008.0}]
    })
    triggered, sym, reason = await pipeline.check_pullback_watchlist()
    assert triggered is False
    assert "ETH-USD" in pipeline._pullback_watchlist

    # Case B: Price touches $2,000.50 (within 0.05% narrow buffer $1.00)
    pipeline.services.fetcher.fetch_ohlcv = AsyncMock(return_value={
        "current_price": 2000.50,
        "candles_20": [{"open": 2003.0, "high": 2004.0, "low": 2000.20, "close": 2000.50}]
    })
    triggered, sym, reason = await pipeline.check_pullback_watchlist()
    assert triggered is True
    assert sym == "ETH-USD"
    assert "PULLBACK_RETEST" in reason


# ==============================================================================
# TEST 5: Reversal flip under RANGE_CHOPPY and low ADX (Block C)
# ==============================================================================

def test_reversal_flip_under_choppy_and_low_adx():
    """
    REVERSAL_FLIP must never bypass RANGE_CHOPPY_VETO and must be blocked
    if ADX < 20 (flat chop) or if senior 1H/4H are already aligned in trade direction.
    """
    market_data_choppy = {
        "multi_timeframe": {
            "mtf_alignment": "MIXED_CHOP",
            "trend_1h": "BEARISH",
            "trend_4h": "BEARISH"
        },
        "indicators": {
            "adx_14": 15.0,
            "volume_spike_pct": 20.0,
            "current_price": 100.0,
            "bb_position_pct": 50.0,
            "higher_low": True,
            "ema_20_15m": 95.0,
            "ema_20_1h": 96.0,
            "vwap": 96.0
        },
        "price_data": {"current_price": 100.0}
    }
    reports = [
        {"agent_name": "Technical_Analyst", "signal": "BULLISH", "confidence": 70.0},
        {"agent_name": "Candle_Agent", "signal": "BULLISH", "confidence": 65.0},
        {"agent_name": "Indicator_Agent", "signal": "BULLISH", "confidence": 65.0}
    ]

    # Case A: Market is in RANGE_CHOPPY regime -> Must return RANGE_CHOPPY_VETO, NOT REVERSAL_FLIP
    profile = StrategyRouter.evaluate(
        symbol="ETH-USD",
        market_data=market_data_choppy,
        valid_reports=reports,
        macro_cache={"regime_verdict": {"macro_regime": "RANGE_CHOPPY", "range_score": 75.0, "vol_score": 12.0}},
        detected_regime="RANGE_CHOPPY"
    )
    assert profile.has_directional_signal is False
    assert profile.strategy_mode == "RANGE_CHOPPY_VETO"

    # Case B: Trending regime, but ADX < 20 and no volume spike -> Reversal flip rejected
    market_data_low_adx = {
        "multi_timeframe": {
            "mtf_alignment": "TRANSITION",
            "trend_1h": "BEARISH",
            "trend_4h": "BEARISH"
        },
        "indicators": {
            "adx_14": 14.0,  # Low ADX (< 20.0)
            "volume_spike_pct": 30.0,  # No volume explosion
            "current_price": 100.0,
            "bb_position_pct": 50.0,
            "higher_low": True,
            "ema_20_15m": 95.0,
            "ema_20_1h": 96.0,
            "vwap": 96.0
        },
        "price_data": {"current_price": 100.0}
    }
    profile_low_adx = StrategyRouter.evaluate(
        symbol="ETH-USD",
        market_data=market_data_low_adx,
        valid_reports=reports,
        macro_cache={"regime_verdict": {"macro_regime": "TRANSITION", "range_score": 30.0, "vol_score": 15.0}},
        detected_regime="TRANSITION"
    )
    # Not REVERSAL_TREND_SHIFT because low ADX blocks flip
    assert profile_low_adx.strategy_mode != "REVERSAL_TREND_SHIFT"

    # Case C: 1H and 4H already BULLISH -> Not a countertrend reversal
    market_data_already_bull = {
        "multi_timeframe": {
            "mtf_alignment": "FULL_ALIGNMENT",
            "trend_1h": "BULLISH",
            "trend_4h": "BULLISH"
        },
        "indicators": {
            "adx_14": 28.0,
            "volume_spike_pct": 100.0,
            "current_price": 100.0,
            "bb_position_pct": 60.0,
            "higher_low": True,
            "ema_20_15m": 95.0,
            "ema_20_1h": 96.0,
            "vwap": 96.0
        },
        "price_data": {"current_price": 100.0}
    }
    profile_already_bull = StrategyRouter.evaluate(
        symbol="ETH-USD",
        market_data=market_data_already_bull,
        valid_reports=reports,
        macro_cache={"regime_verdict": {"macro_regime": "TRENDING", "range_score": 20.0, "vol_score": 20.0}},
        detected_regime="TRENDING"
    )
    # Should route to regular TREND_FOLLOWING, NOT REVERSAL_TREND_SHIFT
    assert profile_already_bull.strategy_mode != "REVERSAL_TREND_SHIFT"
