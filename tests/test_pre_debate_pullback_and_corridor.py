import os
import sys
import time
import json
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))

from core.pipeline import TradingPipeline
from core.strategy_router import StrategyProfile
from core.models import FinalTradeDecision
from core.state_store import StateStore


@pytest.fixture
def clean_watchlist_file(tmp_path, monkeypatch):
    from core.config import config
    monkeypatch.setattr(StateStore, "_base_dir_override", str(tmp_path))
    monkeypatch.setattr(config, "ENABLE_PULLBACK_WATCHLIST", True)
    yield tmp_path


def create_mock_agents():
    agents = MagicMock()
    for name in ["candle", "orderbook", "oi_funding", "news", "indicator"]:
        agent = getattr(agents, name)
        agent.name = name
        agent.analyze = AsyncMock(return_value={"signal": "BUY", "confidence": 75})
    agents.bull.analyze = AsyncMock(return_value={"signal": "BUY", "summary": "bullish thesis"})
    agents.bear.analyze = AsyncMock(return_value={"signal": "HOLD", "summary": "bearish thesis"})
    agents.ceo.analyze = AsyncMock(return_value={"decision": "HOLD", "conviction": 50, "reasoning": "Holding"})
    agents.scanner.analyze = AsyncMock(return_value={"proceed": True})
    agents.risk = MagicMock()
    agents.risk.is_pre_debate_viable = MagicMock(return_value=(True, "OK"))
    agents.memory = MagicMock()
    agents.memory.get_recent_context.return_value = []
    agents.reflector = MagicMock()
    agents.reflector.get_lessons.return_value = []
    return agents


@pytest.mark.asyncio
async def test_pre_debate_pullback_gate_skips_debates_when_extended_long(clean_watchlist_file):
    """
    Verifies that when an asset is confirmed by StrategyRouter as LONG,
    but price is extended from 20 EMA (> 0.85 * ATR_15m):
    1. Stage 4 debates (Bull/Bear) are NOT called (100% token savings).
    2. Asset is immediately registered in _pullback_watchlist at target_pullback_price = 20 EMA.
    3. Pipeline candidate evaluation returns False without LLM debate costs.
    """
    mock_agents = create_mock_agents()

    mock_services = MagicMock()
    mock_services.logger = MagicMock()
    mock_services.trading_service.active_positions = {}
    mock_services.trading_service.get_market_limits = AsyncMock(return_value={"size_increment": 0.01, "price_increment": 0.01})
    mock_services.trading_service.get_portfolio_summary = AsyncMock(return_value={"total_usd": 1000.0, "total_balance": 1000.0})

    pipeline = TradingPipeline(mock_agents, mock_services, "nado")
    pipeline.data_guard = MagicMock()
    pipeline.data_guard.validate.return_value = (True, "OK")

    market_data = {
        "price_data": {"current_price": 102.50, "timestamp": time.time()},
        "indicators": {
            "ema_20": 100.0,
            "atr_14": 2.0,
            "current_price": 102.50
        },
        "multi_timeframe": {}
    }
    pipeline.services.fetcher.fetch_all_market_data = AsyncMock(return_value=market_data)

    # StrategyRouter approves trend following LONG
    with patch("core.strategy_router.StrategyRouter.evaluate") as mock_router:
        mock_router.return_value = StrategyProfile(
            has_directional_signal=True,
            strategy_mode="TREND_FOLLOWING",
            direction_bias="LONG",
            reasoning="Trend confirmed bullish"
        )

        res = await pipeline.evaluate_candidate(
            symbol="SOL-USD",
            cycle_number=1,
            detected_regime="TRENDING",
            profile="BALANCED"
        )

    # Must return False (waiting for pullback)
    assert res is False

    # Bull and Bear LLM debates MUST NOT be called!
    mock_agents.bull.analyze.assert_not_called()
    mock_agents.bear.analyze.assert_not_called()
    mock_agents.ceo.analyze.assert_not_called()

    # Asset must be in _pullback_watchlist targeting 20 EMA (100.0)
    assert "SOL-USD" in pipeline._pullback_watchlist
    entry = pipeline._pullback_watchlist["SOL-USD"]
    assert entry["direction"] == "LONG"
    assert entry["target_pullback_price"] == 100.0
    assert entry["atr_15m"] == 2.0


@pytest.mark.asyncio
async def test_pre_debate_pullback_gate_skips_debates_when_extended_short(clean_watchlist_file):
    """
    Verifies that when an asset is confirmed as SHORT, but price is dumped far below 20 EMA:
    1. Debates are skipped.
    2. Asset is registered in pullback watchlist with target at 20 EMA.
    """
    mock_agents = create_mock_agents()

    mock_services = MagicMock()
    mock_services.logger = MagicMock()
    mock_services.trading_service.active_positions = {}
    mock_services.trading_service.get_market_limits = AsyncMock(return_value={"size_increment": 0.01, "price_increment": 0.01})
    mock_services.trading_service.get_portfolio_summary = AsyncMock(return_value={"total_usd": 1000.0, "total_balance": 1000.0})

    pipeline = TradingPipeline(mock_agents, mock_services, "nado")
    pipeline.data_guard = MagicMock()
    pipeline.data_guard.validate.return_value = (True, "OK")

    market_data = {
        "price_data": {"current_price": 1950.0, "timestamp": time.time()},
        "indicators": {
            "ema_20": 2000.0,
            "atr_14": 40.0,  # 0.5 * 40 = 20.0, price 1950 is 50 below EMA (extended)
            "current_price": 1950.0
        },
        "multi_timeframe": {}
    }
    pipeline.services.fetcher.fetch_all_market_data = AsyncMock(return_value=market_data)

    with patch("core.strategy_router.StrategyRouter.evaluate") as mock_router:
        mock_router.return_value = StrategyProfile(
            has_directional_signal=True,
            strategy_mode="TREND_FOLLOWING",
            direction_bias="SHORT",
            reasoning="Trend confirmed bearish"
        )

        res = await pipeline.evaluate_candidate(
            symbol="ETH-USD",
            cycle_number=1,
            detected_regime="TRENDING",
            profile="BALANCED"
        )

    assert res is False
    mock_agents.bull.analyze.assert_not_called()
    mock_agents.bear.analyze.assert_not_called()

    assert "ETH-USD" in pipeline._pullback_watchlist
    entry = pipeline._pullback_watchlist["ETH-USD"]
    assert entry["direction"] == "SHORT"
    assert entry["target_pullback_price"] == 2000.0


@pytest.mark.asyncio
async def test_pre_debate_pullback_gate_allows_debates_when_near_20_ema(clean_watchlist_file):
    """
    Verifies that when price is within 0.85 * ATR of 20 EMA, debates proceed.
    """
    mock_agents = create_mock_agents()

    mock_services = MagicMock()
    mock_services.logger = MagicMock()
    mock_services.trading_service.active_positions = {}
    mock_services.trading_service.get_market_limits = AsyncMock(return_value={"size_increment": 0.01, "price_increment": 0.01})
    mock_services.trading_service.get_portfolio_summary = AsyncMock(return_value={"total_usd": 1000.0, "total_balance": 1000.0})

    pipeline = TradingPipeline(mock_agents, mock_services, "nado")
    pipeline.data_guard = MagicMock()
    pipeline.data_guard.validate.return_value = (True, "OK")

    # Current price 100.20 is very close to ema_20=100.0 (dist 0.20 <= 0.85 * 2.0 = 1.70)
    market_data = {
        "price_data": {"current_price": 100.20, "timestamp": time.time()},
        "indicators": {
            "ema_20": 100.0,
            "atr_14": 2.0,
            "current_price": 100.20
        },
        "multi_timeframe": {}
    }
    pipeline.services.fetcher.fetch_all_market_data = AsyncMock(return_value=market_data)

    with patch("core.strategy_router.StrategyRouter.evaluate") as mock_router:
        mock_router.return_value = StrategyProfile(
            has_directional_signal=True,
            strategy_mode="TREND_FOLLOWING",
            direction_bias="LONG",
            reasoning="Trend confirmed bullish"
        )

        res = await pipeline.evaluate_candidate(
            symbol="SOL-USD",
            cycle_number=1,
            detected_regime="TRENDING",
            profile="BALANCED"
        )

    # Bull and Bear debates MUST be invoked because price is at value level
    assert mock_agents.bull.analyze.called is True
    assert mock_agents.bear.analyze.called is True


@pytest.mark.asyncio
async def test_pre_debate_pullback_gate_allows_debates_in_expanded_threshold(clean_watchlist_file):
    """
    Verifies that with the expanded 0.85 * ATR threshold (0.50 -> 0.85 * ATR),
    a setup at distance 1.30 (0.65 * ATR) from 20 EMA is NO LONGER sent to PullbackWatchlist,
    and directly proceeds to Bull/Bear debates.
    """
    mock_agents = create_mock_agents()

    mock_services = MagicMock()
    mock_services.logger = MagicMock()
    mock_services.trading_service.active_positions = {}
    mock_services.trading_service.get_market_limits = AsyncMock(return_value={"size_increment": 0.01, "price_increment": 0.01})
    mock_services.trading_service.get_portfolio_summary = AsyncMock(return_value={"total_usd": 1000.0, "total_balance": 1000.0})

    pipeline = TradingPipeline(mock_agents, mock_services, "nado")
    pipeline.data_guard = MagicMock()
    pipeline.data_guard.validate.return_value = (True, "OK")

    # Current price 101.30, ema_20=100.0, atr_14=2.0 -> dist 1.30.
    # 0.50 * 2.0 = 1.00 (would be extended under old threshold)
    # 0.85 * 2.0 = 1.70 (within threshold, debates allowed)
    market_data = {
        "price_data": {"current_price": 101.30, "timestamp": time.time()},
        "indicators": {
            "ema_20": 100.0,
            "atr_14": 2.0,
            "current_price": 101.30
        },
        "multi_timeframe": {}
    }
    pipeline.services.fetcher.fetch_all_market_data = AsyncMock(return_value=market_data)

    with patch("core.strategy_router.StrategyRouter.evaluate") as mock_router:
        mock_router.return_value = StrategyProfile(
            has_directional_signal=True,
            strategy_mode="TREND_FOLLOWING",
            direction_bias="LONG",
            reasoning="Trend confirmed bullish"
        )

        res = await pipeline.evaluate_candidate(
            symbol="SOL-USD",
            cycle_number=1,
            detected_regime="TRENDING",
            profile="BALANCED"
        )

    # Under 0.85 * ATR, debates MUST be called
    assert mock_agents.bull.analyze.called is True
    assert mock_agents.bear.analyze.called is True
    assert "SOL-USD" not in pipeline._pullback_watchlist


@pytest.mark.asyncio
async def test_check_pullback_watchlist_dynamic_corridor_long(clean_watchlist_file):
    """
    Verifies that check_pullback_watchlist uses dynamic corridor target_price ± 0.25 * ATR_15m.
    Target: 100.0, ATR: 4.0 -> Corridor band: 1.0 -> [99.0, 101.0].
    """
    mock_agents = create_mock_agents()
    mock_services = MagicMock()
    mock_services.logger = MagicMock()
    pipeline = TradingPipeline(mock_agents, mock_services, "nado")
    pipeline._cycle_running = False
    pipeline.services.trading_service.active_positions = {}

    pipeline._pullback_watchlist["SOL-USD"] = {
        "symbol": "SOL-USD",
        "direction": "LONG",
        "signal_price": 105.0,
        "target_pullback_price": 100.0,
        "target_entry": 100.0,
        "invalidation_price": 95.0,
        "atr_15m": 4.0,
        "expires_at": time.time() + 1000,
        "created_at": time.time(),
        "ttl_seconds": 5400,
        "status": "WATCHING"
    }

    # Case 1: Price 101.50 (above corridor [99.0, 101.0]) -> False
    pipeline.services.fetcher.fetch_ohlcv = AsyncMock(return_value={"current_price": 101.50})
    triggered, sym, _ = await pipeline.check_pullback_watchlist()
    assert triggered is False

    # Case 2: Price 100.80 (inside corridor [99.0, 101.0]) -> True
    pipeline.services.fetcher.fetch_ohlcv = AsyncMock(return_value={"current_price": 100.80})
    triggered, sym, reason = await pipeline.check_pullback_watchlist()
    assert triggered is True
    assert sym == "SOL-USD"
    assert "retest" in reason.lower()


@pytest.mark.asyncio
async def test_check_pullback_watchlist_dynamic_corridor_short(clean_watchlist_file):
    """
    Verifies that check_pullback_watchlist triggers inside corridor for SHORT.
    Target: 2000.0, ATR: 40.0 -> Corridor band: 10.0 -> [1990.0, 2010.0].
    """
    mock_agents = create_mock_agents()
    mock_services = MagicMock()
    mock_services.logger = MagicMock()
    pipeline = TradingPipeline(mock_agents, mock_services, "nado")
    pipeline._cycle_running = False
    pipeline.services.trading_service.active_positions = {}

    pipeline._pullback_watchlist["ETH-USD"] = {
        "symbol": "ETH-USD",
        "direction": "SHORT",
        "signal_price": 1940.0,
        "target_pullback_price": 2000.0,
        "target_entry": 2000.0,
        "invalidation_price": 2050.0,
        "atr_15m": 40.0,
        "expires_at": time.time() + 1000,
        "created_at": time.time(),
        "ttl_seconds": 5400,
        "status": "WATCHING"
    }

    # Case 1: Price 1985.0 (below corridor [1990.0, 2010.0]) -> False
    pipeline.services.fetcher.fetch_ohlcv = AsyncMock(return_value={"current_price": 1985.0})
    triggered, sym, _ = await pipeline.check_pullback_watchlist()
    assert triggered is False

    # Case 2: Price 1995.0 (inside corridor [1990.0, 2010.0]) -> True
    pipeline.services.fetcher.fetch_ohlcv = AsyncMock(return_value={"current_price": 1995.0})
    triggered, sym, reason = await pipeline.check_pullback_watchlist()
    assert triggered is True
    assert sym == "ETH-USD"


@pytest.mark.asyncio
async def test_explicit_logging_on_retest_failure(clean_watchlist_file):
    """
    Verifies that when a confirmed retest (is_retest=True) fails at any stage
    (such as StrategyRouter blocking due to macro regime TRANSITION),
    an explicit warning log '[PullbackWatchlist] 🛑 Retest failed for {symbol}: ...' is recorded.
    """
    mock_agents = create_mock_agents()

    mock_services = MagicMock()
    mock_services.logger = MagicMock()
    mock_services.trading_service.active_positions = {}
    mock_services.trading_service.get_market_limits = AsyncMock(return_value={"size_increment": 0.01, "price_increment": 0.01})
    mock_services.trading_service.get_portfolio_summary = AsyncMock(return_value={"total_usd": 1000.0, "total_balance": 1000.0})

    pipeline = TradingPipeline(mock_agents, mock_services, "nado")
    pipeline.data_guard = MagicMock()
    pipeline.data_guard.validate.return_value = (True, "OK")

    market_data = {
        "price_data": {"current_price": 100.0, "timestamp": time.time()},
        "indicators": {"ema_20": 100.0, "atr_14": 2.0},
        "multi_timeframe": {}
    }
    pipeline.services.fetcher.fetch_all_market_data = AsyncMock(return_value=market_data)

    # StrategyRouter rejects candidate due to TRANSITION macro regime
    transition_reason = "Макро-режим TRANSITION: трендовый ретест заблокирован из-за смены рыночной структуры"
    with patch("core.strategy_router.StrategyRouter.evaluate") as mock_router:
        mock_router.return_value = StrategyProfile(
            has_directional_signal=False,
            strategy_mode="NO_EDGE_CHOP_VETO",
            direction_bias="NEUTRAL",
            reasoning=transition_reason
        )

        res = await pipeline.evaluate_candidate(
            symbol="ETH-USD",
            cycle_number=1,
            detected_regime="TRANSITION",
            profile="BALANCED",
            retest_symbol="ETH-USD",
            retest_direction="SHORT"
        )

    assert res is False

    # Verify that explicit retest failure warning was logged
    warning_calls = [str(call) for call in mock_services.logger.warning.call_args_list]
    retest_warnings = [c for c in warning_calls if "[PullbackWatchlist] 🛑 Retest failed for ETH-USD" in c]
    assert len(retest_warnings) >= 1, f"Expected retest failure log, got calls: {warning_calls}"
    assert transition_reason in retest_warnings[0]


def test_router_pullback_retest_admitted_in_transition_with_preserved_structure():
    """
    Contract Branch 1: In TRANSITION regime, a pullback retest (is_retest=True)
    with preserved structure and valid technical alignment is ADMITTED (has_directional_signal=True,
    strategy_mode='TREND_FOLLOWING') under BALANCED profile.
    """
    from core.strategy_router import StrategyRouter
    market_data = {
        "is_pullback_retest": True,
        "pullback_retest_direction": "LONG",
        "price_data": {"current_price": 100.0},
        "indicators": {
            "bb_pos": 50.0,
            "adx_14": 25.0,  # >= 22.0 required in TRANSITION
            "atr_14": 2.0,
            "rsi_14": 50.0,
            "ema_20": 100.0,
            "trend_1h": "BULLISH"
        },
        "multi_timeframe": {
            "trend_1h": "BULLISH",
            "mtf_alignment": "FULL_ALIGNMENT"
        }
    }
    valid_reports = [
        {"agent_name": "Trend_Agent", "signal": "BULLISH"},
        {"agent_name": "Candle_Agent", "signal": "BULLISH"},
        {"agent_name": "Indicator_Agent", "signal": "BULLISH"}
    ]
    profile = StrategyRouter.evaluate(
        symbol="SOL-USD",
        market_data=market_data,
        valid_reports=valid_reports,
        macro_cache={},
        detected_regime="TRANSITION"
    )
    assert profile.has_directional_signal is True
    assert profile.strategy_mode == "TREND_FOLLOWING"
    assert profile.direction_bias == "LONG"
    assert "PULLBACK_RETEST LONG" in profile.reasoning


def test_router_pullback_retest_blocked_in_transition_on_structural_reversal_veto():
    """
    Contract Branch 2: In TRANSITION regime, a pullback retest (is_retest=True)
    where market structure breaks in the opposite direction (STRUCTURAL_REVERSAL_VETO / CHoCH)
    is strictly BLOCKED.
    """
    from core.strategy_router import StrategyRouter
    market_data = {
        "is_pullback_retest": True,
        "pullback_retest_direction": "SHORT",
        "price_data": {"current_price": 105.0},
        "indicators": {
            "current_price": 105.0,
            "ema_20_15m": 101.0,
            "ema_20_1h": 103.0,
            "vwap": 102.0,
            "swing_high_15m": 104.0,
            "macro_box_pos_pct": 35.0,
            "rsi_15m": 56.0,
            "higher_low": True,
            "adx_14": 25.0
        },
        "multi_timeframe": {
            "trend_1h": "BEARISH",
            "trend_4h": "BEARISH",
            "mtf_alignment": "FULL_ALIGNMENT"
        }
    }
    valid_reports = [
        {"agent_name": "Candle_Agent", "signal": "BULLISH", "confidence": 65.0},
        {"agent_name": "Indicator_Agent", "signal": "BULLISH", "confidence": 60.0},
        {"agent_name": "Order_Book_Agent", "signal": "NEUTRAL", "confidence": 50.0},
        {"agent_name": "OI_Funding_Agent", "signal": "BEARISH", "confidence": 55.0}
    ]
    profile = StrategyRouter.evaluate(
        symbol="SOL-USD",
        market_data=market_data,
        valid_reports=valid_reports,
        macro_cache={},
        detected_regime="TRANSITION"
    )
    assert profile.has_directional_signal is False
    assert profile.strategy_mode == "STRUCTURAL_REVERSAL_VETO"
    assert "STRUCTURAL_REVERSAL_VETO" in profile.reasoning


def test_router_pullback_retest_blocked_in_range_choppy():
    """
    Contract Branch 3: In RANGE_CHOPPY regime, pullback retests from Watchlist
    are strictly BLOCKED (RANGE_CHOPPY_RETEST_VETO) to avoid chop churn.
    """
    from core.strategy_router import StrategyRouter
    market_data = {
        "is_pullback_retest": True,
        "pullback_retest_direction": "LONG",
        "price_data": {"current_price": 100.0},
        "indicators": {"bb_pos": 50.0, "atr_14": 1.0, "adx_14": 15.0}
    }
    profile = StrategyRouter.evaluate(
        symbol="SOL-USD",
        market_data=market_data,
        valid_reports=[],
        macro_cache={},
        detected_regime="RANGE_CHOPPY"
    )
    assert profile.has_directional_signal is False
    assert profile.strategy_mode == "RANGE_CHOPPY_RETEST_VETO"
    assert "RANGE_CHOPPY" in profile.reasoning
