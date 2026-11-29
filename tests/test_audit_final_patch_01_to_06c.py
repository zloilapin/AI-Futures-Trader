import pytest
import asyncio
import time
from unittest.mock import MagicMock, AsyncMock, patch

from core.deterministic_guard import DeterministicGuard
from core.strategy_router import StrategyRouter, StrategyProfile
from agents.sentinel_agent import SentinelAgent
from agents.risk_manager import RiskManager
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

    with patch("core.config.config.ENABLE_PULLBACK_WATCHLIST", True):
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


# ==============================================================================
# TEST 6: Macro Ceiling Guard bypassed on WATCHLIST_RETEST
# ==============================================================================

def test_macro_ceiling_guard_bypassed_on_watchlist_retest():
    """
    Verifies that WATCHLIST_RETEST (is_pullback_retest=True) in TRENDING at
    Box=88.9%, BB=62.9%, RVOL=0.52 passes Macro Ceiling Guard, whereas a regular
    market entry with the same numbers receives MACRO_BOX_CEILING_VETO.
    """
    reports = [
        {"agent_name": "Bull_Agent", "signal": "BULLISH", "confidence": 75.0},
        {"agent_name": "Order_Book_Agent", "signal": "BULLISH", "confidence": 70.0}
    ]

    base_market_data = {
        "multi_timeframe": {
            "mtf_alignment": "FULL_BULLISH",
            "trend_1h": "BULLISH",
            "trend_4h": "BULLISH"
        },
        "indicators": {
            "macro_box_pos_pct": 88.9, # > 68.0%
            "bb_position_pct": 62.9,   # > 62.0%
            "rvol": 0.52,              # < 1.6
            "atr_14": 0.5,
            "adx_14": 28.0,
            "ema_20": 62.4,
            "rsi_14": 55.0
        },
        "price_data": {"current_price": 62.79}
    }

    # Case A: Regular market entry without retest flag -> Vetoed
    data_regular = dict(base_market_data)
    data_regular["is_pullback_retest"] = False
    profile_regular = StrategyRouter.evaluate(
        symbol="HYPE-USD",
        market_data=data_regular,
        valid_reports=reports,
        macro_cache={},
        detected_regime="TRENDING",
        profile="BALANCED"
    )
    assert profile_regular.has_directional_signal is False
    assert profile_regular.strategy_mode == "MACRO_BOX_CEILING_VETO"
    assert "Macro Ceiling Guard" in profile_regular.reasoning

    # Case B: WATCHLIST_RETEST (is_pullback_retest=True) -> Passes Macro Ceiling Guard
    data_retest = dict(base_market_data)
    data_retest["is_pullback_retest"] = True
    profile_retest = StrategyRouter.evaluate(
        symbol="HYPE-USD",
        market_data=data_retest,
        valid_reports=reports,
        macro_cache={},
        detected_regime="TRENDING",
        profile="BALANCED"
    )
    assert profile_retest.has_directional_signal is True
    assert profile_retest.strategy_mode == "TREND_FOLLOWING"
    assert profile_retest.direction_bias == "LONG"


# ==============================================================================
# TEST 7: Cross-asset breadth noise filter (disp >= 0.40*ATR, RSI <= 44/56)
# ==============================================================================

def test_cross_asset_breadth_flush_noise_filter():
    """
    Verifies that micro-noise of BTC & ETH under 15m EMA-20 with RSI=47 and dist < 0.4*ATR
    returns NEUTRAL (does not trigger BEARISH_FLUSH), while real flush (dist >= 0.4*ATR,
    RSI <= 44, red candle) returns BEARISH_FLUSH.
    """
    # Case A: Micro-noise (dist < 0.40*ATR, RSI=47) -> NEUTRAL
    noise_universe = {
        "BTC-USD": {
            "price_data": {"current_price": 61255.0},
            "indicators": {
                "current_price": 61255.0,
                "ema_20_15m": 61260.0, # dist = 5 < 0.40 * 100 = 40
                "atr_14": 100.0,
                "rsi_15m": 47.0,
                "candle_open": 61250.0,
                "last_closed_candle_close": 61255.0 # green candle
            }
        },
        "ETH-USD": {
            "price_data": {"current_price": 1721.5},
            "indicators": {
                "current_price": 1721.5,
                "ema_20_15m": 1722.5, # dist = 1.0 < 0.40 * 10 = 4.0
                "atr_14": 10.0,
                "rsi_15m": 47.5,
                "candle_open": 1721.0,
                "last_closed_candle_close": 1721.5 # green candle
            }
        }
    }
    shift_noise = Pipeline.check_cross_asset_reversal_breadth(noise_universe, macro_regime="RANGE_CHOPPY")
    assert shift_noise == "NEUTRAL"

    # Case B: Real flush (dist >= 0.40*ATR, RSI <= 44, red candle) -> BEARISH_FLUSH
    flush_universe = {
        "BTC-USD": {
            "price_data": {"current_price": 60500.0},
            "indicators": {
                "current_price": 60500.0,
                "ema_20_15m": 61200.0, # dist = 700 >= 0.40 * 100 = 40
                "atr_14": 100.0,
                "rsi_15m": 41.0, # <= 44.0
                "candle_open": 61200.0,
                "last_closed_candle_close": 60500.0 # red candle
            }
        },
        "ETH-USD": {
            "price_data": {"current_price": 1680.0},
            "indicators": {
                "current_price": 1680.0,
                "ema_20_15m": 1720.0, # dist = 40 >= 0.40 * 10 = 4.0
                "atr_14": 10.0,
                "rsi_15m": 39.0, # <= 44.0
                "candle_open": 1720.0,
                "last_closed_candle_close": 1680.0 # red candle
            }
        }
    }
    shift_flush = Pipeline.check_cross_asset_reversal_breadth(flush_universe, macro_regime="RANGE_CHOPPY")
    assert shift_flush == "BEARISH_FLUSH"


# ==============================================================================
# TEST 8: purge_watchlist_on_breadth_shift preserves TradFi assets
# ==============================================================================

def test_purge_watchlist_on_breadth_shift_preserves_tradfi():
    """
    Verifies that purge_watchlist_on_breadth_shift('BEARISH_FLUSH') removes crypto
    long (SOL-USD), but preserves TradFi longs (XAUT-USD, QQQ-USD).
    """
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.services = MagicMock()
    pipeline.services.logger = MagicMock()
    pipeline._save_pullback_watchlist = MagicMock()

    pipeline._pullback_watchlist = {
        "SOL-USD": {"direction": "LONG", "target_pullback_price": 71.0},
        "XAUT-USD": {"direction": "LONG", "target_pullback_price": 2700.0},
        "QQQ-USD": {"direction": "LONG", "target_pullback_price": 500.0}
    }

    purged = pipeline.purge_watchlist_on_breadth_shift("BEARISH_FLUSH")

    assert purged == ["SOL-USD"]
    assert "SOL-USD" not in pipeline._pullback_watchlist
    assert "XAUT-USD" in pipeline._pullback_watchlist
    assert "QQQ-USD" in pipeline._pullback_watchlist
    pipeline._save_pullback_watchlist.assert_called_once()


# ==============================================================================
# TEST 9: Quantization risk leakage prevention (Defect 2)
# ==============================================================================

@pytest.mark.asyncio
async def test_xaut_risk_never_leaks_above_hard_max_risk_usd_after_quantization():
    """
    Verifies that on high-price assets (e.g. XAUT-USD or BTC-USD) where contract quantization
    via math.ceil could increase position size by dozens of percent, risk_amount_usd is never
    approved above hard_max_risk_usd (1R Homogeneity).
    If stepping down cannot satisfy both CLOB_MIN_NOTIONAL and hard_max_risk_usd,
    it must veto with MIN_NOTIONAL_RISK_CAP_VETO and solve P*.
    """
    from agents.risk_manager import RiskManager
    rm = RiskManager(MagicMock(), MagicMock())

    ceo_decision = {
        "symbol": "XAUT-USD",
        "decision": "LONG",
        "conviction": 80,
        "trade_action": "ENTER",
        "entry_price": 2700.0,
        "sl_price": 2650.0,
        "tp_price": 2800.0
    }

    market = {
        "price_data": {"current_price": 2700.0},
        "indicators": {"atr_14": 25.0, "ema_20": 2680.0},
        "derivatives_data": {
            "taker_fee_pct": 0.0005,
            "funding_rate": 0.0,
            "size_increment": 0.001,
            "price_increment": 0.1,
            "min_size": 0.001,
            "min_notional": 100.0
        }
    }

    portfolio = {
        "total_usd": 61.0,
        "available_margin": 61.0,
        "daily_drawdown_pct": 0.0,
        "recent_streak": []
    }

    verdict = await rm.analyze(
        ceo_decision, portfolio, market,
        effective_profile="BALANCED",
        strategy_mode="TREND_FOLLOWING",
        macro_regime="TRENDING"
    )

    hard_cap = float(verdict.get("hard_max_risk_usd") or 0.0)
    if verdict.get("approved"):
        assert hard_cap > 0.0
        approved_risk = float(verdict.get("approved_risk_usd") or verdict.get("planned_risk_usd") or 0.0)
        assert approved_risk <= hard_cap * 1.0001
        assert verdict.get("notional_usd", 0.0) >= 101.0
    else:
        assert verdict.get("veto_category") in ("MIN_NOTIONAL_RISK_CAP_VETO", "MIN_NOTIONAL", "RISK_BUDGET_EXCEEDED")
        if verdict.get("trade_action") == "WAIT_FOR_PULLBACK":
            assert verdict.get("target_pullback_price") is not None


# ==============================================================================
# TEST 10: Retest not vetoed by pullback candle without structural break (Defect 1)
# ==============================================================================

def test_retest_not_vetoed_by_pullback_candle_without_structural_break():
    """
    Verifies that a healthy pullback towards 20 EMA in an uptrend (red candle in upper box)
    does not trigger false STRUCTURAL_REVERSAL_VETO when there is no lower high (has_lh=False),
    no CHoCH swing low breakdown, and no opposing analyst consensus.
    Also verifies that if there IS a true structural break (has_lh=True), STRUCTURAL_REVERSAL_VETO triggers.
    """
    retest_market_data = {
        "symbol": "SOL-USD",
        "current_price": 100.1,
        "is_pullback_retest": True,
        "pullback_retest_direction": "LONG",
        "price_data": {
            "current_price": 100.1,
            "candles": [
                {"open": 101.0, "high": 101.5, "low": 100.0, "close": 100.1}
            ]
        },
        "indicators": {
            "current_price": 100.1,
            "ema_20": 100.2,
            "ema_20_15m": 100.2,
            "ema_20_1h": 98.0,
            "vwap": 99.0,
            "atr_14": 1.0,
            "atr_15m": 1.0,
            "macro_box_pos_pct": 75.0,
            "bb_position_pct": 60.0,
            "rsi_15m": 47.0,
            "lower_high": False,
            "lh": False,
            "higher_low": False,
            "hl": False,
            "swing_low_15m": 95.0,
            "candle_open": 101.0,
            "last_closed_candle_close": 100.1
        },
        "analyst_reports": []
    }

    # Step A: DeterministicGuard must NOT declare bearish reversal
    reversal_state = DeterministicGuard.evaluate_structural_reversal_state(
        symbol_data=retest_market_data,
        analyst_reports=[],
        macro_trend="BULLISH",
        macro_regime="TRENDING"
    )
    assert reversal_state["is_bearish_reversal"] is False

    # Step B: StrategyRouter must NOT veto with STRUCTURAL_REVERSAL_VETO
    profile = StrategyRouter.evaluate(
        symbol="SOL-USD",
        market_data=retest_market_data,
        valid_reports=[],
        macro_cache={"BTC-USD": {"multi_timeframe": {"mtf_alignment": "FULL_ALIGNMENT", "trend_1h": "BULLISH"}},
                     "ETH-USD": {"multi_timeframe": {"mtf_alignment": "FULL_ALIGNMENT", "trend_1h": "BULLISH"}}},
        detected_regime="TRENDING",
        profile="BALANCED"
    )
    assert profile.strategy_mode != "STRUCTURAL_REVERSAL_VETO"

    # Step C: If there IS a true structural break (has_lh = True and price below 1h mean), it MUST be vetoed
    retest_market_data["indicators"]["lower_high"] = True
    retest_market_data["indicators"]["lh"] = True
    retest_market_data["indicators"]["ema_20_1h"] = 101.0 # 1h mean breakdown confirms reversal
    reversal_state_broken = DeterministicGuard.evaluate_structural_reversal_state(
        symbol_data=retest_market_data,
        analyst_reports=[],
        macro_trend="BULLISH",
        macro_regime="TRENDING"
    )
    assert reversal_state_broken["is_bearish_reversal"] is True

    profile_broken = StrategyRouter.evaluate(
        symbol="SOL-USD",
        market_data=retest_market_data,
        valid_reports=[],
        macro_cache={"BTC-USD": {"multi_timeframe": {"mtf_alignment": "FULL_ALIGNMENT", "trend_1h": "BULLISH"}},
                     "ETH-USD": {"multi_timeframe": {"mtf_alignment": "FULL_ALIGNMENT", "trend_1h": "BULLISH"}}},
        detected_regime="TRENDING",
        profile="BALANCED"
    )
    assert profile_broken.strategy_mode == "STRUCTURAL_REVERSAL_VETO"


# ==============================================================================
# TEST 11: Virtual shadow equity ($120.0) & percentage 1R scaling (ENTER & REDUCE_SIZE)
# ==============================================================================

@pytest.mark.asyncio
async def test_shadow_mode_virtual_equity_scaling(monkeypatch, tmp_path):
    """
    Test 11: When SHADOW_MODE=true and SHADOW_VIRTUAL_EQUITY_USD=120.0,
    get_portfolio_summary returns $120.00, and RiskManager evaluates
    REDUCE_SIZE cap as $1.80 (1.50%) and ENTER cap as $2.58 (2.15%).
    """
    monkeypatch.setattr("core.config.config.SHADOW_MODE", True)
    monkeypatch.setattr("core.config.config.SHADOW_VIRTUAL_EQUITY_USD", 120.0)

    from core.state_store import StateStore

    service = object.__new__(NadoTradingService)
    service.is_connected = False
    service.default_subaccount_id = None
    service.win_count = 0
    service.loss_count = 0
    service.active_positions = {}

    monkeypatch.setattr(StateStore, "load", lambda p, default=None: (
        {"base_equity": 120.0, "current_equity": 120.0, "realized_pnl_usd": 0.0}
        if "shadow_equity" in str(p) else default
    ))
    monkeypatch.setattr(StateStore, "save", lambda p, d: None)

    summary = await service.get_portfolio_summary()
    assert summary["total_usd"] == 120.0
    assert summary["equity"] == 120.0
    assert summary["spot_balance"] == 120.0
    assert summary["available_margin"] == 120.0

    # Risk Manager sizing verification
    rm = RiskManager(logger=MagicMock(), llm_client=MagicMock())
    market_data = {
        "price_data": {"current_price": 100.0},
        "indicators": {"atr_14": 1.0},
        "derivatives_data": {"min_notional": 100.0, "taker_fee_pct": 0.0005, "step_size": 0.01},
        "order_book_data": {"spread_pct": 0.0002}
    }
    portfolio_data = {
        "total_balance": summary["total_usd"],
        "available_margin": summary["available_margin"],
        "active_positions": {},
        "recent_streak": ["WIN"],
        "daily_drawdown_pct": 0.0,
        "win_rate": 60.0,
        "payoff_ratio": 1.5,
        "total_trades": 10
    }

    # Case A: ENTER -> hard cap must be exactly 0.0215 * 120.0 = $2.58
    ceo_enter = {
        "action": "ENTER",
        "trade_action": "ENTER",
        "decision": "LONG",
        "conviction": 80,
        "entry_price": 100.0,
        "sl_price": 99.0, # 1% SL -> $100 notional * 1% = $1.00 risk <= $2.58
        "tp_price": 103.0,
        "strategy_mode": "TREND_FOLLOWING",
        "symbol": "SOL-USD"
    }
    res_enter = await rm.analyze(
        ceo_decision=ceo_enter,
        portfolio_data=portfolio_data,
        market_data=market_data,
        effective_profile="BALANCED",
        strategy_mode="TREND_FOLLOWING",
        macro_regime="TRENDING"
    )
    assert res_enter["hard_max_risk_usd"] == pytest.approx(2.58, abs=1e-3)

    # Case B: REDUCE_SIZE -> hard cap must be exactly 0.0150 * 120.0 = $1.80
    ceo_reduce = dict(ceo_enter)
    ceo_reduce["action"] = "REDUCE_SIZE"
    ceo_reduce["trade_action"] = "REDUCE_SIZE"
    ceo_reduce["sl_price"] = 99.5
    market_data_reduce = dict(market_data)
    market_data_reduce["indicators"] = {"atr_14": 0.4}
    res_reduce = await rm.analyze(
        ceo_decision=ceo_reduce,
        portfolio_data=portfolio_data,
        market_data=market_data_reduce,
        effective_profile="BALANCED",
        strategy_mode="TREND_FOLLOWING",
        macro_regime="TRENDING"
    )
    assert res_reduce["hard_max_risk_usd"] == pytest.approx(1.80, abs=1e-3)


# ==============================================================================
# TEST 12: Virtual shadow equity ignored in live mode (SHADOW_MODE=false)
# ==============================================================================

@pytest.mark.asyncio
async def test_shadow_virtual_equity_ignored_in_live_mode(monkeypatch):
    """
    Test 12: When SHADOW_MODE=false, SHADOW_VIRTUAL_EQUITY_USD is completely ignored
    (live on-chain balance / default is strictly enforced).
    """
    monkeypatch.setattr("core.config.config.SHADOW_MODE", False)
    monkeypatch.setattr("core.config.config.SHADOW_VIRTUAL_EQUITY_USD", 120.0)

    service = object.__new__(NadoTradingService)
    service.is_connected = False
    service.default_subaccount_id = None

    summary = await service.get_portfolio_summary()
    # When disconnected and SHADOW_MODE=false, must return strictly 0.0, NOT 120.0!
    assert summary["total_usd"] == 0.0
    assert summary["balance"] == 0.0
    assert summary["equity"] == 0.0


# ==============================================================================
# TEST 13: Shadow position with product_id closes virtually & updates shadow equity
# ==============================================================================

@pytest.mark.asyncio
async def test_shadow_position_with_product_id_closes_virtually_and_updates_equity(monkeypatch):
    """
    Test 13: A shadow position containing product_id=16, is_shadow=True, is_virtual=True,
    open_digest="0xshadow_test" must close via the virtual branch in force_close_position
    when SHADOW_MODE=true, update shadow_equity.json (120.0 + net_pnl), append to
    trade_journal.json, populate _last_close_info, and NEVER call client.market.close_position
    or enqueue pending_reconciliations.
    """
    from core.state_store import StateStore

    monkeypatch.setattr("core.config.config.SHADOW_MODE", True)
    monkeypatch.setattr("core.config.config.SHADOW_VIRTUAL_EQUITY_USD", 120.0)

    service = NadoTradingService()
    service.is_connected = True
    service.client = MagicMock()
    service.client.market = MagicMock()
    service.client.market.close_position = MagicMock(side_effect=AssertionError("Exchange close_position must NOT be called for shadow position!"))
    service.pending_reconciliations = {}

    entry_px = 60.0
    exit_px = 58.0
    contracts = 2.0
    gross_pnl = (entry_px - exit_px) * contracts  # SHORT: +4.0
    fee = contracts * exit_px * 0.0005  # 0.058
    net_pnl = gross_pnl - fee  # 3.942

    service.active_positions["HYPE-USD"] = {
        "position_id": "HYPE-USD_test",
        "symbol": "HYPE-USD",
        "direction": "SHORT",
        "entry_price": entry_px,
        "current_price": exit_px,
        "contracts": contracts,
        "sl_price": 61.0,
        "tp_price": 57.0,
        "planned_risk_usd": 2.0,
        "product_id": 16,
        "is_shadow": True,
        "is_virtual": True,
        "open_digest": "0xshadow_test",
        "strategy_mode": "TREND_FOLLOWING",
        "macro_regime": "TRENDING",
    }

    success, returned_pnl = await service.force_close_position("HYPE-USD", bypass_check=True, exit_reason="STOP_LOSS")

    assert success is True
    assert returned_pnl == pytest.approx(gross_pnl, abs=1e-4)
    assert service.client.market.close_position.call_count == 0
    assert "HYPE-USD" not in service.active_positions
    assert StateStore.load("data/memory/active_positions.json", default={}) == {}
    assert len(service.pending_reconciliations) == 0
    assert StateStore.load("data/memory/pending_reconciliations.json", default={}) == {}

    shadow_state = StateStore.load("data/memory/shadow_equity.json")
    assert shadow_state["base_equity"] == pytest.approx(120.0, abs=1e-4)
    assert shadow_state["realized_pnl_usd"] == pytest.approx(net_pnl, abs=1e-4)
    assert shadow_state["current_equity"] == pytest.approx(120.0 + net_pnl, abs=1e-4)

    journal = StateStore.load("data/memory/trade_journal.json", default=[])
    assert len(journal) == 1
    assert journal[0]["symbol"] == "HYPE-USD"
    assert journal[0]["net_pnl_usd"] == pytest.approx(net_pnl, abs=1e-4)
    assert journal[0]["close_reason"] == "STOP_LOSS"

    close_info = service._last_close_info.get("HYPE-USD")
    assert close_info is not None
    assert close_info["symbol"] == "HYPE-USD"
    assert close_info["exit_price"] == exit_px
    assert close_info["net_pnl_usd"] == pytest.approx(net_pnl, abs=1e-4)
    assert close_info["close_reason"] == "STOP_LOSS"


# ==============================================================================
# TEST 14: Real on-chain position is never closed virtually
# ==============================================================================

@pytest.mark.asyncio
async def test_real_onchain_position_blocked_from_virtual_close(monkeypatch):
    """
    Test 14: A real on-chain position (is_shadow=False, is_virtual=False, sender="0xabc...",
    open_digest="0xreal123", product_id=16) must NEVER take the virtual close branch
    when SHADOW_MODE=false (and even if SHADOW_MODE=true due to has_real_onchain_proof).
    """
    from core.state_store import StateStore

    monkeypatch.setattr("core.config.config.SHADOW_MODE", False)

    service = NadoTradingService()
    service.is_connected = True
    service.product_map = {"HYPE": 16, "HYPE-USD": 16}
    service.wallet = MagicMock()
    service.wallet.get_address.return_value = "0xabc"
    service.client = MagicMock()
    mock_sub = MagicMock()
    mock_sub.subaccount = "0xabcsub"
    service.client.subaccount.get_subaccounts.return_value = MagicMock(subaccounts=[mock_sub])
    service.get_active_positions = AsyncMock(return_value=[{"symbol": "HYPE-USD", "product_id": 16, "pnl": 0.0}])
    service.client.market.close_position = MagicMock(side_effect=RuntimeError("Sequencer RPC timeout"))

    service.active_positions["HYPE-USD"] = {
        "symbol": "HYPE-USD",
        "direction": "SHORT",
        "entry_price": 60.0,
        "current_price": 58.0,
        "contracts": 2.0,
        "product_id": 16,
        "sender": "0xabc123",
        "open_digest": "0xreal123",
        "is_shadow": False,
        "is_virtual": False,
    }

    with patch.object(service, "_update_shadow_equity_pnl") as mock_shadow_eq:
        success, pnl = await service.force_close_position("HYPE-USD", bypass_check=True, max_retries=1, exit_reason="STOP_LOSS")

        assert success is False
        assert service.client.market.close_position.call_count >= 1
        assert "HYPE-USD" in service.active_positions
        assert mock_shadow_eq.call_count == 0
        assert StateStore.load("data/memory/trade_journal.json", default=[]) == []

        # Also verify Invariant 3 holds even if SHADOW_MODE=True while real on-chain position exists
        monkeypatch.setattr("core.config.config.SHADOW_MODE", True)
        service.client.market.close_position.reset_mock()
        success_shadow_on, _ = await service.force_close_position("HYPE-USD", bypass_check=True, max_retries=1, exit_reason="STOP_LOSS")
        assert success_shadow_on is False
        assert service.client.market.close_position.call_count >= 1
        assert mock_shadow_eq.call_count == 0


# ==============================================================================
# TEST 15: SentinelAgent single-unit monotonic R-Ratchet (Fix #1)
# ==============================================================================

@pytest.mark.asyncio
async def test_sentinel_single_unit_r_ratchet():
    """
    Verifies monotonic R-Ratchet SL floor anchored on immutable 1R (initial_sl_price / planned_risk_usd):
    - MFE = 0.70R -> R-Ratchet does not intervene
    - MFE = 1.21R (no partial_tp_executed) -> SL locks >= +0.50R (subject to 10 bps clamp)
    - MFE = 1.60R -> SL locks >= +1.10R (MFE - 0.50R)
    - MFE = 1.96R (TP=2.06R) -> SL locks >= +1.61R (MFE - 0.35R), monotonically non-worsening
    """
    sentinel = SentinelAgent(MagicMock(), MagicMock())
    pos = {
        "symbol": "HYPE-USD",
        "direction": "LONG",
        "entry_price": 100.0,
        "sl_price": 98.0,
        "initial_sl": 98.0,
        "initial_sl_price": 98.0,
        "tp_price": 104.12,  # +2.06R
        "contracts": 5.0,
        "planned_risk_usd": 10.0,
        "highest_price": 101.40,
        "lowest_price": 99.80,
        "protection_state": "PROTECTED",
        "strategy_mode": "TREND_FOLLOWING",
        "three_stage_trailing": True,
        "partial_tp_executed": False,
        "open_time": time.time() - 600.0,
    }
    rules = {
        "sentinel_be_atr": 1.0,
        "sentinel_trail_activation_atr": 2.0,
        "sentinel_trail_distance_atr": 1.5,
        "sentinel_min_improve_atr": 0.25,
    }

    # 1. MFE = 0.70R -> untouched
    res_070 = await sentinel.analyze(pos, {"price_data": {"current_price": 101.40}}, rules, atr_value=0.8)
    assert res_070["new_sl"] is None
    assert pos["initial_sl_price"] == 98.0

    # 2. MFE = 1.21R -> +0.50R floor (101.00)
    pos["highest_price"] = 102.42
    res_121 = await sentinel.analyze(pos, {"price_data": {"current_price": 102.42}}, rules, atr_value=0.8)
    assert res_121["new_sl"] is not None
    assert res_121["new_sl"] >= 101.00 - 1e-6
    assert res_121["new_sl"] <= 102.42 * 0.9990 + 1e-9
    assert res_121["state"] == "PROFIT_LOCK_05R"
    pos["sl_price"] = res_121["new_sl"]
    pos["protection_state"] = res_121["state"]

    # 3. MFE = 1.60R -> max(+1.00R, 1.60 - 0.50 = +1.10R) -> 102.20
    pos["highest_price"] = 103.20
    res_160 = await sentinel.analyze(pos, {"price_data": {"current_price": 103.20}}, rules, atr_value=0.8)
    assert res_160["new_sl"] is not None
    assert res_160["new_sl"] >= 102.20 - 1e-6
    assert res_160["new_sl"] > pos["sl_price"]
    assert res_160["state"] == "TRAILING"
    pos["sl_price"] = res_160["new_sl"]
    pos["protection_state"] = res_160["state"]

    # 4. MFE = 1.96R (TP=2.06R) -> max(+1.25R, 1.96 - 0.35 = +1.61R) -> 103.22
    pos["highest_price"] = 103.92
    res_196 = await sentinel.analyze(pos, {"price_data": {"current_price": 103.92}}, rules, atr_value=0.8)
    assert res_196["new_sl"] is not None
    assert res_196["new_sl"] >= 103.22 - 1e-6
    assert res_196["new_sl"] > pos["sl_price"]
    assert res_196["state"] == "TRAILING"
    assert pos["initial_sl_price"] == 98.0

    # 5. SHORT symmetry check at MFE = 1.21R without partial_tp_executed
    pos_short = {
        "symbol": "ETH-USD",
        "direction": "SHORT",
        "entry_price": 2000.0,
        "sl_price": 2040.0,
        "initial_sl_price": 2040.0,  # 1R = 40.0
        "tp_price": 1900.0,
        "contracts": 0.1,
        "planned_risk_usd": 4.0,
        "highest_price": 2002.0,
        "lowest_price": 1951.6,  # 1.21R
        "protection_state": "PROTECTED",
        "strategy_mode": "TREND_FOLLOWING",
        "three_stage_trailing": True,
        "partial_tp_executed": False,
        "open_time": time.time() - 600.0,
    }
    res_short = await sentinel.analyze(pos_short, {"price_data": {"current_price": 1951.6}}, rules, atr_value=12.0)
    assert res_short["new_sl"] is not None
    assert res_short["new_sl"] <= 1980.0 + 1e-6  # <= entry - 0.50R
    assert res_short["new_sl"] >= 1951.6 * 1.0010 - 1e-9
    assert res_short["state"] == "PROFIT_LOCK_05R"


# ==============================================================================
# TEST 16: Block 30s CEO_WAIT_FOR_PULLBACK -> instant WATCHLIST_RETEST loop (Fix #2)
# ==============================================================================

@pytest.mark.asyncio
async def test_ceo_wait_for_pullback_no_instant_same_price_retest(monkeypatch):
    """
    Verifies that registering CEO_WAIT_FOR_PULLBACK when price already sits on 20 EMA
    sets target_pullback_price strictly better than signal_price by >= min_improve,
    blocks same-price retest after 30s (< 180s cooldown), and triggers only after real improvement.
    """
    from core.config import config
    monkeypatch.setattr(config, "ENABLE_PULLBACK_WATCHLIST", True)
    pipeline = Pipeline.__new__(Pipeline)
    pipeline._pullback_watchlist = {}
    pipeline._pullback_context = {}
    pipeline._cycle_running = False
    pipeline._last_portfolio_data = {"total_usd": 120.0}
    pipeline._save_pullback_watchlist = MagicMock()
    pipeline.services = MagicMock()
    pipeline.services.logger = MagicMock()
    pipeline.services.trading_service = MagicMock()
    pipeline.services.trading_service.active_positions = {}

    market_data = {
        "price_data": {"current_price": 100.0},
        "indicators": {
            "ema_20": 100.0,  # Already sitting right on 20 EMA!
            "atr_14": 1.0,
            "swing_low_15m": 96.0,
            "swing_high_15m": 102.0,
            "high_48h": 103.0,
            "low_48h": 95.0,
        },
    }
    profile = StrategyProfile(
        strategy_mode="TREND_FOLLOWING",
        has_directional_signal=True,
        direction_bias="LONG",
        reasoning="test",
    )

    registered = pipeline.register_pullback_candidate(
        symbol="SOL-USD",
        decision="LONG",
        current_price=100.0,
        directional_conf=80,
        conviction=65,
        strategy_mode="TREND_FOLLOWING",
        market_data=market_data,
        ceo_verdict={"reasoning": "EntryQuality < 70%", "trade_action": "WAIT_FOR_PULLBACK"},
        strategy_profile=profile,
        reason="CEO WAIT_FOR_PULLBACK",
        source="CEO_WAIT_FOR_PULLBACK",
    )
    assert registered is not False
    assert "SOL-USD" in pipeline._pullback_watchlist
    item = pipeline._pullback_watchlist["SOL-USD"]
    min_improve = max(0.35 * 1.0, 0.0025 * 100.0)  # 0.35
    assert item["source"] == "CEO_WAIT_FOR_PULLBACK"
    assert item["target_pullback_price"] <= 100.0 - min_improve + 1e-6

    # Tick at T + 30s at the EXACT SAME price (100.0) -> must NOT trigger!
    item["created_at"] = time.time() - 30.0
    pipeline.services.fetcher.fetch_ohlcv = AsyncMock(return_value={
        "current_price": 100.0,
        "candles_20": [{"open": 100.0, "high": 100.1, "low": 99.95, "close": 100.0, "volume": 1000.0}] * 20,
    })
    triggered_same, _, _ = await pipeline.check_pullback_watchlist()
    assert triggered_same is False
    assert "SOL-USD" in pipeline._pullback_watchlist

    # Genuine pullback down to target price (improvement >= min_improve) -> triggers!
    target_px = item["target_pullback_price"]
    pipeline.services.fetcher.fetch_ohlcv = AsyncMock(return_value={
        "current_price": target_px,
        "candles_20": [{"open": 100.0, "high": 100.0, "low": target_px - 0.02, "close": target_px, "volume": 1000.0}] * 20,
    })
    triggered_pullback, sym, _ = await pipeline.check_pullback_watchlist()
    assert triggered_pullback is True
    assert sym == "SOL-USD"

    # Invalidation breach check: if improved target already breaches swing_low_15m - 0.30*ATR, discard
    pipeline._pullback_watchlist.clear()
    bad_market = {
        "price_data": {"current_price": 100.0},
        "indicators": {"ema_20": 100.0, "atr_14": 1.0, "swing_low_15m": 100.0},  # struct_floor = 99.70 > 99.65
    }
    res_discard = pipeline.register_pullback_candidate(
        symbol="ADA-USD",
        decision="LONG",
        current_price=100.0,
        directional_conf=80,
        conviction=65,
        strategy_mode="TREND_FOLLOWING",
        market_data=bad_market,
        ceo_verdict={"reasoning": "EntryQuality < 70%"},
        strategy_profile=profile,
        source="CEO_WAIT_FOR_PULLBACK",
    )
    assert res_discard is False
    assert "ADA-USD" not in pipeline._pullback_watchlist


# ==============================================================================
# TEST 17: POOR_RISK_REWARD solver never returns P* == current entry price (Fix #3)
# ==============================================================================

@pytest.mark.asyncio
async def test_poor_rr_solver_never_returns_current_entry_price():
    """
    Verifies C#120 regression (BTC-USD LONG @ $60,829 with Booster #1 clipped TP):
    solve_optimal_pullback_entry and POOR_RISK_REWARD must NEVER emit P* == current_price.
    Returns either a strictly better pullback price with net R:R >= min_rr_required or None / HOLD.
    """
    from agents.risk_manager import solve_optimal_pullback_entry, _eval_pullback_net_rr

    # Direct solver verification on C#120 inputs with slippage
    p_star_strict = solve_optimal_pullback_entry(
        direction="LONG",
        current_price=60829.0,
        structural_sl=60281.539,
        target_tp=61575.5985,
        atr_15m=156.0,
        max_sl_dist_pct=2.0,
        max_risk_usd=2.58,
        min_notional_usd=104.0,
        min_net_rr=1.25,
        taker_fee_pct=0.0005,
        expected_slippage_pct=0.001,
        funding_cost_pct=0.0,
        require_strict_improvement=True,
    )
    if p_star_strict is not None:
        assert p_star_strict < 60829.0
        assert p_star_strict > 60281.539
        assert _eval_pullback_net_rr("LONG", p_star_strict, 60281.539, 61575.5985, 0.001, 0.0005, 0.0) >= 1.25

    # Infeasible clipped TP (room between SL + 0.6*ATR and TP cannot reach net R:R >= 1.25) -> None
    p_star_impossible = solve_optimal_pullback_entry(
        direction="LONG",
        current_price=60829.0,
        structural_sl=60281.539,
        target_tp=60520.0,
        atr_15m=156.0,
        max_sl_dist_pct=2.0,
        max_risk_usd=2.58,
        min_notional_usd=104.0,
        min_net_rr=1.25,
        taker_fee_pct=0.0005,
        expected_slippage_pct=0.001,
        funding_cost_pct=0.0,
        require_strict_improvement=True,
    )
    assert p_star_impossible is None

    # Full RiskManager.analyze check forcing POOR_RISK_REWARD (both solver -> WAIT_FOR_PULLBACK and infeasible -> HOLD)
    rm = RiskManager(MagicMock(), MagicMock())
    ceo_decision = {
        "symbol": "BTC-USD",
        "decision": "LONG",
        "conviction": 78,
        "trade_action": "ENTER",
        "entry_price": 60829.0,
        "sl_price": 60350.0,
        "tp_price": 62500.0,
    }
    market_clipped = {
        "price_data": {"current_price": 60829.0},
        "indicators": {
            "atr_14": 156.0,
            "ema_20": 60750.0,
            "high_48h": 61610.0,  # Booster #1 clips TP to ~61586.60 (R:R ~1.58 >= 1.45, then slippage+fees+funding push net_rr < 1.25)
            "low_48h": 60000.0,
        },
        "derivatives_data": {
            "taker_fee_pct": 0.0005,
            "funding_rate_hourly": 0.0002,
            "expected_slippage_pct": 0.0015,
            "size_increment": 0.0001,
            "price_increment": 0.1,
            "min_size": 0.0001,
            "min_notional": 100.0,
        },
        "order_book_data": {"spread_pct": 0.02},
    }
    portfolio = {
        "total_usd": 120.0,
        "available_margin": 120.0,
        "daily_drawdown_pct": 0.0,
        "recent_streak": [],
    }
    verdict = await rm.analyze(
        ceo_decision,
        portfolio,
        market_clipped,
        effective_profile="BALANCED",
        strategy_mode="TREND_FOLLOWING",
        macro_regime="TRENDING",
    )
    assert verdict.get("veto_category") == "POOR_RISK_REWARD"
    if verdict.get("trade_action") == "WAIT_FOR_PULLBACK":
        p_out = verdict.get("target_pullback_price")
        assert p_out is not None
        assert p_out < 60829.0
        assert p_out > 60350.0
    else:
        assert verdict.get("trade_action") == "HOLD"
        assert verdict.get("target_pullback_price") is None


