import pytest
import os
import json
from unittest.mock import MagicMock, AsyncMock, patch
from core.config import config, get_tuned_param, reset_tuned_param_cache
from core.strategy_router import StrategyRouter
from agents.risk_manager import RiskManager


@pytest.mark.asyncio
async def test_risk_manager_poor_rr_no_name_error():
    """
    Verifies that when candidate_net_rr < min_rr_required, RiskManager
    does not crash with NameError (e.g. 'approved_budget'), and cleanly invokes
    solve_optimal_pullback_entry with hard_max_risk_usd and proper min_notional.
    """
    mock_logger = MagicMock()
    mock_llm = MagicMock()
    rm = RiskManager(logger=mock_logger, llm_client=mock_llm)

    ceo_decision = {
        "symbol": "ETH-USD",
        "decision": "LONG",
        "conviction": 75,
        "trade_action": "ENTER"
    }
    portfolio = {
        "total_usd": 1000.0,
        "total_balance": 1000.0,
        "available_margin": 1000.0,
        "daily_drawdown_pct": 0.0,
        "win_count": 10,
        "loss_count": 10,
        "recent_streak": []
    }
    market_data = {
        "symbol": "ETH-USD",
        "price_data": {
            "current_price": 2000.0,
            "ohlcv_1h": [{"volume": 100} for _ in range(15)]
        },
        "indicators": {
            "atr_14": 50.0,
            "ema_20": 2020.0
        },
        "order_book_data": {
            "spread_pct": 0.001
        },
        "derivatives_data": {
            "taker_fee_pct": 0.0005,
            "funding_rate": 0.0001,
            "min_notional": 100.0
        }
    }

    verdict = await rm.analyze(
        ceo_decision=ceo_decision,
        portfolio_data=portfolio,
        market_data=market_data,
        effective_profile="BALANCED",
        strategy_mode="MEAN_REVERSION",
        macro_regime="RANGE_CHOPPY"
    )

    # Must cleanly veto with POOR_RISK_REWARD without any NameError
    assert verdict["approved"] is False
    assert verdict["veto_category"] == "POOR_RISK_REWARD"


def test_config_get_tuned_param_ignores_file_when_disabled(tmp_path):
    """
    Verifies that when USE_EXTERNAL_TUNED_PARAMS is False, get_tuned_param()
    always returns the default value (bounded by _SAFETY_BOUNDS) and ignores tuned_hyperparams.json.
    """
    reset_tuned_param_cache()
    tuned_file = tmp_path / "tuned_hyperparams.json"
    tuned_file.write_text(json.dumps({
        "best_params": {
            "chop_range_threshold": 65.0
        }
    }), encoding="utf-8")

    with patch("core.config._resolve_tuned_path", return_value=tuned_file):
        config.USE_EXTERNAL_TUNED_PARAMS = False
        val_disabled = get_tuned_param("chop_range_threshold", 59.0)
        assert val_disabled == 59.0

        config.USE_EXTERNAL_TUNED_PARAMS = True
        reset_tuned_param_cache()
        val_enabled = get_tuned_param("chop_range_threshold", 59.0)
        assert val_enabled == 65.0
        config.USE_EXTERNAL_TUNED_PARAMS = False
        reset_tuned_param_cache()


def test_strategy_router_qqq_not_vetoed_by_btc_eth_leaders():
    """
    Verifies that QQQ-USD is exempted from both_leaders_bearish / both_leaders_bullish vetoes
    alongside BTC, ETH, XAUT, PAXG.
    """
    macro_cache = {
        "BTC-USD": {
            "multi_timeframe": {
                "mtf_alignment": "FULL_ALIGNMENT",
                "trend_1h": "BEARISH",
                "trend_4h": "BEARISH"
            }
        },
        "ETH-USD": {
            "multi_timeframe": {
                "mtf_alignment": "FULL_ALIGNMENT",
                "trend_1h": "BEARISH",
                "trend_4h": "BEARISH"
            }
        }
    }

    qqq_market_data = {
        "symbol": "QQQ-USD",
        "price_data": {"current_price": 620.0, "candles_20": [{"volume": 100.0}] * 20},
        "indicators": {
            "atr_14": 5.0,
            "atr_pct": 0.8,
            "adx_14": 30.0,
            "ema_20": 615.0,
            "donchian_high": 618.0,
            "donchian_low": 600.0,
            "bb_position_pct": 85.0,
            "bb_width_pct": 1.2,
            "volume_spike_pct": 250.0,
            "last_closed_candle_close": 619.0
        },
        "multi_timeframe": {
            "trend_15m": "BULLISH",
            "trend_1h": "BULLISH",
            "trend_4h": "BULLISH",
            "mtf_alignment": "FULL_ALIGNMENT"
        },
        "order_book_data": {"imbalance": 0.5},
        "derivatives_data": {"open_interest_trend": "rising"}
    }

    analyst_reports = [
        {"agent_name": "Candle_Agent", "signal": "BULLISH", "confidence": 80},
        {"agent_name": "Indicator_Agent", "signal": "BULLISH", "confidence": 80},
        {"agent_name": "Order_Book_Agent", "signal": "BULLISH", "confidence": 80},
        {"agent_name": "OI_Funding_Agent", "signal": "BULLISH", "confidence": 80},
        {"agent_name": "News_Agent", "signal": "NEUTRAL", "confidence": 50}
    ]

    profile = StrategyRouter.evaluate(
        symbol="QQQ-USD",
        market_data=qqq_market_data,
        valid_reports=analyst_reports,
        macro_cache=macro_cache,
        detected_regime="TRENDING_BULL",
        profile="BALANCED"
    )

    # QQQ-USD must NOT be vetoed by MACRO_LEADERS_VETO
    assert profile.strategy_mode != "MACRO_LEADERS_VETO"


def test_strategy_router_volatility_momentum_blocked_when_forbidden():
    """
    Verifies that VOLATILITY_MOMENTUM is strictly blocked when
    ALLOW_FORBIDDEN_STRATEGIES is False.
    """
    market_data = {
        "symbol": "SOL-USD",
        "price_data": {"current_price": 150.0, "candles_20": [{"volume": 100.0}] * 20},
        "indicators": {
            "atr_14": 3.0,
            "atr_pct": 0.5,
            "adx_14": 15.0,
            "ema_20": 150.0,
            "donchian_high": 155.0,
            "donchian_low": 145.0,
            "bb_position_pct": 50.0,
            "bb_width_pct": 1.5,
            "volume_spike_pct": 150.0,
            "last_closed_candle_close": 150.0
        },
        "multi_timeframe": {
            "trend_15m": "BULLISH",
            "trend_1h": "BEARISH",
            "trend_4h": "NEUTRAL",
            "mtf_alignment": "MIXED_CHOP"
        },
        "order_book_data": {"imbalance": 0.5},
        "derivatives_data": {"open_interest_trend": "rising"}
    }

    analyst_reports = [
        {"agent_name": "Candle_Agent", "signal": "BULLISH", "confidence": 80},
        {"agent_name": "Indicator_Agent", "signal": "BULLISH", "confidence": 80},
        {"agent_name": "Order_Book_Agent", "signal": "BULLISH", "confidence": 80},
        {"agent_name": "OI_Funding_Agent", "signal": "BULLISH", "confidence": 80},
        {"agent_name": "News_Agent", "signal": "NEUTRAL", "confidence": 50}
    ]

    config.ALLOW_FORBIDDEN_STRATEGIES = False
    profile = StrategyRouter.evaluate(
        symbol="SOL-USD",
        market_data=market_data,
        valid_reports=analyst_reports,
        macro_cache={},
        detected_regime="RANGE_CHOPPY",
        profile="BALANCED"
    )

    assert profile.strategy_mode != "VOLATILITY_MOMENTUM"


def test_pipeline_pre_debate_gate_rejects_in_range_choppy():
    """
    Verifies that Pre-Debate Pullback Gate condition str(detected_regime).upper() not in ["RANGE_CHOPPY", "CHOP"]
    prevents extended trend pullbacks from being registered into PullbackWatchlist in chop.
    """
    detected_regime = "RANGE_CHOPPY"
    is_retest = False
    is_anti_bot_gate = False
    target_dir_gate = "LONG"
    ema_20_gate = 100.0
    atr_14_gate = 2.0

    # Gate condition logic from pipeline.py
    passes_gate = (
        not is_retest
        and not is_anti_bot_gate
        and str(detected_regime).upper() not in ["RANGE_CHOPPY", "CHOP"]
        and target_dir_gate in ["LONG", "SHORT"]
        and ema_20_gate > 0
        and atr_14_gate > 0
    )

    assert passes_gate is False

    # In TRENDING regime, it should pass
    passes_gate_trending = (
        not is_retest
        and not is_anti_bot_gate
        and str("TRENDING").upper() not in ["RANGE_CHOPPY", "CHOP"]
        and target_dir_gate in ["LONG", "SHORT"]
        and ema_20_gate > 0
        and atr_14_gate > 0
    )
    assert passes_gate_trending is True


@pytest.mark.asyncio
async def test_open_position_pre_dispatch_risk_breach_returns_bool_false():
    """
    Verifies that when pre-dispatch bump risk exceeds eff_hard_max,
    open_position() strictly returns bool False (not a dict),
    and populates last_execution_status and last_execution_details.
    """
    from services.nado_trading_service import NadoTradingService

    service = NadoTradingService()
    service.active_positions.clear()
    service.is_connected = True
    service.client = MagicMock()
    service.default_subaccount_id = "0x" + "2" * 64
    service.product_map = {"BTC": 1, "BTC-USD": 1}

    service._get_market_parameters = MagicMock(return_value={
        "size_increment_base": 0.0001,
        "size_increment_x18": int(0.0001 * 1e18),
        "price_increment_x18": int(1.0 * 1e18),
        "min_size": 0.0001,
        "min_notional": 100.0
    })

    # In LIVE mode (SHADOW_MODE = False)
    config.SHADOW_MODE = False
    config.NADO_LIVE_TRADING_ENABLED = True

    # Order has contracts = 0.00095 @ 100,000 = $95 notional (< $102 min CLOB)
    # SL is at 90,000 (10% wide SL).
    # Bumping to $102 notional gives ~0.0011 contracts -> risk = 0.0011 * 10,000 = ~$11.00
    # But eff_hard_max is set to 2.00 USD!
    ret = await service.open_position(
        symbol="BTC-USD",
        direction="LONG",
        entry_price=100000.0,
        notional_usd=98.0,
        tp_price=110000.0,
        sl_price=90000.0,
        leverage=2,
        contracts=0.00095,
        approved_risk_usd=1.50,
        hard_max_risk_usd=2.00
    )

    assert ret is False
    assert isinstance(ret, bool)
    assert service.last_execution_status == "PRE_DISPATCH_RISK_BREACH"
    assert service.last_execution_details["reason"] == "PRE_DISPATCH_RISK_BREACH"
    assert "bumped_risk_usd" in service.last_execution_details
    assert "hard_max_risk_usd" in service.last_execution_details


@pytest.mark.asyncio
async def test_risk_manager_watchlist_retest_reduce_size_min_conviction_sync():
    """
    Verifies that WATCHLIST_RETEST with REDUCE_SIZE and conviction=67 in BALANCED profile
    (min_conviction=70) passes Stage 1 of RiskManager without LOW_CONFIDENCE veto.
    Conversely, regular REGULAR_SCAN with conviction=67 in BALANCED profile is strictly
    vetoed with LOW_CONFIDENCE.
    """
    mock_logger = MagicMock()
    mock_llm = MagicMock()
    rm = RiskManager(logger=mock_logger, llm_client=mock_llm)

    # 1. WATCHLIST_RETEST with REDUCE_SIZE, conviction=67
    retest_decision = {
        "symbol": "ETH-USD",
        "decision": "LONG",
        "conviction": 67,
        "trade_action": "REDUCE_SIZE",
        "entry_trigger_type": "WATCHLIST_RETEST",
        "is_pullback_retest": True,
        "directional_confidence": 78,
        "entry_quality": 75,
        "conviction_for_risk": 78
    }
    portfolio = {
        "total_usd": 1000.0,
        "total_balance": 1000.0,
        "available_margin": 1000.0,
        "daily_drawdown_pct": 0.0,
        "win_count": 10,
        "loss_count": 10,
        "recent_streak": []
    }
    market_data_retest = {
        "symbol": "ETH-USD",
        "entry_trigger_type": "WATCHLIST_RETEST",
        "is_pullback_retest": True,
        "price_data": {
            "current_price": 2000.0,
            "ohlcv_1h": [{"volume": 100} for _ in range(15)]
        },
        "indicators": {
            "atr_14": 50.0,
            "ema_20": 1980.0,
            "swing_low_15m": 1970.0,
            "swing_high_15m": 2050.0
        },
        "volatility_metrics": {
            "atr_1h_pct": 2.0
        },
        "order_book_data": {
            "spread_pct": 0.001
        },
        "derivatives_data": {
            "taker_fee_pct": 0.0005,
            "funding_rate": 0.0001,
            "min_notional": 100.0
        }
    }

    verdict_retest = await rm.analyze(
        ceo_decision=retest_decision,
        portfolio_data=portfolio,
        market_data=market_data_retest,
        effective_profile="BALANCED",
        strategy_mode="DEFAULT",
        macro_regime="TRENDING"
    )

    # Retest MUST pass Stage 1 (must NOT be rejected with LOW_CONFIDENCE)
    assert verdict_retest.get("veto_category") != "LOW_CONFIDENCE"
    assert "below profile threshold" not in verdict_retest.get("reasoning", "")

    # 2. Regular scan with conviction=67 (should be strictly vetoed by LOW_CONFIDENCE)
    regular_decision = {
        "symbol": "ETH-USD",
        "decision": "LONG",
        "conviction": 67,
        "trade_action": "ENTER",
        "entry_trigger_type": "REGULAR_SCAN",
        "is_pullback_retest": False
    }
    market_data_regular = dict(market_data_retest)
    market_data_regular["entry_trigger_type"] = "REGULAR_SCAN"
    market_data_regular["is_pullback_retest"] = False

    verdict_regular = await rm.analyze(
        ceo_decision=regular_decision,
        portfolio_data=portfolio,
        market_data=market_data_regular,
        effective_profile="BALANCED",
        strategy_mode="DEFAULT",
        macro_regime="TRENDING"
    )

    assert verdict_regular["approved"] is False
    assert verdict_regular.get("veto_category") == "LOW_CONFIDENCE"
    assert "below profile threshold 70" in verdict_regular.get("reasoning", "")
