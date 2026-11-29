import asyncio
import math
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from core.config import config, CLOB_MIN_NOTIONAL_USD, CLOB_SAFE_BUMP_USD, CLOB_SAFE_BUMP_MAJORS_USD
from core.risk_calculator import estimate_total_loss
from agents.risk_manager import RiskManager
from agents.sentinel_agent import SentinelAgent
from services.nado_trading_service import NadoTradingService


def _make_market(price=100.0, atr=1.0, size_inc=0.01, min_notional=100.0, **extra):
    deriv = {
        "taker_fee_pct": 0.0005,
        "funding_rate": 0.0,
        "size_increment": size_inc,
        "price_increment": 0.01,
        "min_size": size_inc,
        "min_notional": min_notional,
        "strict_metadata": True,
    }
    deriv.update(extra.pop("derivatives_data", {}))
    mkt = {
        "price_data": {"current_price": price, "ohlcv_1h": [{"volume": 1000}] * 15},
        "indicators": {"atr_14": atr, "ema_20": price, "bb_middle": price},
        "order_book_data": {"spread_pct": 0.01},
        "derivatives_data": deriv,
    }
    mkt.update(extra)
    return mkt


def _make_portfolio(balance=120.0, peak=120.0, dd=0.0, streak=None, **extra):
    port = {
        "total_usd": balance,
        "total_balance": balance,
        "available_margin": balance,
        "peak_balance": peak,
        "daily_drawdown_pct": dd,
        "active_positions": {},
        "win_count": 0,
        "loss_count": 0,
        "recent_streak": list(streak or []),
    }
    port.update(extra)
    return port


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1: Soft Stepped DD Tiers, -12% Unblock, DD>=25% Halt, Bayesian Disable
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_step1_soft_stepped_dd_tiers_and_unblocked_pre_debate():
    rm = RiskManager(logger=MagicMock(), llm_client=MagicMock(), default_macro_regime="TRENDING")
    ceo = {"symbol": "SOL-USD", "decision": "LONG", "conviction": 85, "trade_action": "ENTER"}
    mkt = _make_market(price=100.0, atr=0.6, size_inc=0.01, min_notional=100.0)

    # 1. DD = 5% (< 8%): Full BALANCED base risk 1.50%
    p_low = _make_portfolio(balance=95.0, peak=100.0)
    assert rm.is_pre_debate_viable(p_low, "BALANCED")[0] is True
    v_low = await rm.analyze(ceo, p_low, mkt, effective_profile="BALANCED", macro_regime="TRENDING")
    assert v_low["approved"] is True
    assert v_low["final_risk_pct"] == pytest.approx(0.015, rel=0.05)

    # 2. DD = 13% (8% <= DD < 15%, passes old -12% freeze!): stepped risk ~1.00%
    p_mid = _make_portfolio(balance=87.0, peak=100.0, streak=["LOSS", "LOSS"])
    viable_mid, _ = rm.is_pre_debate_viable(p_mid, "BALANCED")
    assert viable_mid is True
    v_mid = await rm.analyze(ceo, p_mid, mkt, effective_profile="BALANCED", macro_regime="TRENDING")
    assert v_mid["approved"] is True
    assert 0.0075 <= v_mid["final_risk_pct"] <= 0.0105

    # 3. DD = 20% (15% <= DD < 25%, even with severe streak): hard floor 0.75% > min_viable_risk (0.375%)
    p_deep = _make_portfolio(balance=80.0, peak=100.0, streak=["LOSS"] * 5)
    viable_deep, _ = rm.is_pre_debate_viable(p_deep, "BALANCED")
    assert viable_deep is True
    v_deep = await rm.analyze(ceo, p_deep, mkt, effective_profile="BALANCED", macro_regime="TRENDING")
    assert v_deep["approved"] is True
    assert v_deep["final_risk_pct"] == pytest.approx(0.0075, rel=1e-4)

    # 4. DD = 26% (>= 25%): emergency catastrophic halt + explicit reset_peak recovery
    p_cat = _make_portfolio(balance=74.0, peak=100.0)
    viable_cat, reason_cat = rm.is_pre_debate_viable(p_cat, "BALANCED")
    assert viable_cat is False
    assert "CATASTROPHIC_DD_HALT" in reason_cat
    v_cat = await rm.analyze(ceo, p_cat, mkt, effective_profile="BALANCED", macro_regime="TRENDING")
    assert v_cat["approved"] is False
    assert v_cat["veto_category"] == "CATASTROPHIC_DD_HALT"


@pytest.mark.asyncio
async def test_step1_bayesian_veto_disabled_and_multiplier_locked_to_1():
    rm = RiskManager(logger=MagicMock(), llm_client=MagicMock(), default_macro_regime="TRENDING")
    ceo = {"symbol": "ETH-USD", "decision": "LONG", "conviction": 85, "trade_action": "ENTER"}
    mkt = _make_market(price=2500.0, atr=18.0, size_inc=0.001, min_notional=100.0)
    # 12 losses, 0 wins in mature bucket would previously force NEGATIVE_BAYESIAN_EXPECTANCY veto & <1.0 mult
    port = _make_portfolio(
        balance=500.0,
        peak=500.0,
        streak_history_by_tag={"TRENDING:TREND_FOLLOWING": {"wins": 0.0, "losses": 12.0, "total": 12}},
    )
    res = await rm.analyze(ceo, port, mkt, effective_profile="BALANCED", macro_regime="TRENDING", strategy_mode="TREND_FOLLOWING")
    assert res["approved"] is True
    assert res["veto_category"] != "NEGATIVE_BAYESIAN_EXPECTANCY"
    assert res["bayes_strategy_multiplier"] == pytest.approx(1.0)
    assert res["applied_multipliers"]["bayes_mult"] == pytest.approx(1.0)
    assert 0.0 < res["bayes_posterior_win_prob"] < 0.40  # Telemetry retained


def test_step1_reset_peak_shadow_recovery():
    svc = NadoTradingService.__new__(NadoTradingService)
    svc.is_connected = False
    svc.default_subaccount_id = None
    svc._peak_balance = 160.0
    svc._initial_balance = 120.0
    svc.win_count = 0
    svc.loss_count = 0
    svc.recent_streak = []
    svc._save_state = MagicMock()
    with patch.object(config, "SHADOW_MODE", True), patch.object(config, "SHADOW_VIRTUAL_EQUITY_USD", 120.0):
        svc._get_shadow_equity_state = MagicMock(return_value={"current_equity": 89.0})
        new_peak = svc.reset_peak()
    assert new_peak == pytest.approx(89.0)
    assert svc._peak_balance == pytest.approx(89.0)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2: Sentinel LATE_BE Only, Booster #1 Gate, GEOMETRY_SCALE, Pullback Gate
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_step2_sentinel_disables_early_ratchets_and_triggers_late_be_at_1_5r():
    sentinel = SentinelAgent(MagicMock())
    rules = {"sentinel_min_improve_atr": 0.1}
    base_pos = {
        "symbol": "ETH-USD",
        "direction": "LONG",
        "entry_price": 2000.0,
        "sl_price": 1960.0,        # 1R = $40
        "initial_sl_price": 1960.0,
        "tp_price": 2120.0,        # 3R = $120
        "contracts": 0.05,
        "planned_risk_usd": 2.0,
        "strategy_mode": "BREAKOUT",
        "protection_state": "NATIVE_SL_CONFIRMED",
        "open_time": 1.0,          # Very old age (> 360m) to verify Time-Stop/Stagnation is dead
    }

    # Test 0.50R, 0.75R (Half-Risk), 1.00R (Profit Lock), 1.15R (Early BE), 1.35R (Parabolic) -> SL UNTOUCHED!
    for r_level in (0.50, 0.75, 1.00, 1.15, 1.35, 1.49):
        pos = dict(base_pos)
        px = 2000.0 + r_level * 40.0
        pos["highest_price"] = px
        res = await sentinel.analyze(pos, {"price_data": {"current_price": px}}, rules, atr_value=20.0)
        assert res["new_sl"] is None, f"Sentinel prematurely moved SL at {r_level}R: {res}"

    # At MFE = 1.50R -> SL moves strictly to +0.15R (2000 + 0.15 * 40 = 2006.0)
    pos_hit = dict(base_pos)
    res_hit = await sentinel.analyze(pos_hit, {"price_data": {"current_price": 2060.0}}, rules, atr_value=20.0)
    assert res_hit["state"] == "LATE_BE"
    assert res_hit["new_sl"] == pytest.approx(2006.0)

    # SHORT symmetry at MFE = 1.60R -> SL moves to entry - 0.15R (2000 - 6 = 1994.0)
    pos_short = {
        "symbol": "ETH-USD",
        "direction": "SHORT",
        "entry_price": 2000.0,
        "sl_price": 2040.0,
        "initial_sl_price": 2040.0,
        "tp_price": 1880.0,
        "contracts": 0.05,
        "planned_risk_usd": 2.0,
        "protection_state": "NATIVE_SL_CONFIRMED",
    }
    res_short = await sentinel.analyze(pos_short, {"price_data": {"current_price": 1936.0}}, rules, atr_value=20.0)
    assert res_short["state"] == "LATE_BE"
    assert res_short["new_sl"] == pytest.approx(1994.0)

    # Disabled via flag -> untouched even at 1.8R
    with patch.object(config, "ENABLE_LATE_BE", False):
        pos_off = dict(base_pos)
        res_off = await sentinel.analyze(pos_off, {"price_data": {"current_price": 2072.0}}, rules, atr_value=20.0)
        assert res_off["new_sl"] is None


@pytest.mark.asyncio
async def test_step2_geometry_scale_and_booster1_gate():
    rm = RiskManager(logger=MagicMock(), llm_client=MagicMock(), default_macro_regime="TRENDING")
    ceo = {"symbol": "ETH-USD", "decision": "LONG", "conviction": 85, "trade_action": "ENTER"}
    port = _make_portfolio(balance=500.0, peak=500.0)
    # 48h high slightly below 2R TP target so Booster #1 would truncate TP if enabled
    mkt = _make_market(
        price=2000.0,
        atr=20.0,
        size_inc=0.001,
        min_notional=100.0,
        indicators={"atr_14": 20.0, "ema_20": 2000.0, "bb_middle": 2000.0, "high_48h": 2045.0, "low_48h": 1900.0},
    )

    with patch.object(config, "ENABLE_BOOSTER1_TP_CAP", False), patch.object(config, "GEOMETRY_SCALE", 1.0):
        v1 = await rm.analyze(ceo, port, mkt, effective_profile="BALANCED", macro_regime="TRENDING", strategy_mode="TREND_FOLLOWING")
    assert v1["approved"] is True
    assert v1["take_profit_price"] > 2045.0  # Booster #1 NOT clamping TP

    # Check GEOMETRY_SCALE=1.5 scales SL and TP distances by 1.5x preserving dollar 1R & R:R
    with patch.object(config, "ENABLE_BOOSTER1_TP_CAP", False), patch.object(config, "GEOMETRY_SCALE", 1.5):
        v2 = await rm.analyze(ceo, port, mkt, effective_profile="BALANCED", macro_regime="TRENDING", strategy_mode="TREND_FOLLOWING")
    assert v2["approved"] is True
    sl_d1 = v1["entry_price"] - v1["stop_loss_price"]
    sl_d2 = v2["entry_price"] - v2["stop_loss_price"]
    tp_d1 = v1["take_profit_price"] - v1["entry_price"]
    tp_d2 = v2["take_profit_price"] - v2["entry_price"]
    assert sl_d2 / sl_d1 == pytest.approx(1.5, rel=0.05)
    assert tp_d2 / tp_d1 == pytest.approx(1.5, rel=0.05)
    assert v2["planned_price_risk_usd"] <= v2["hard_max_risk_usd"]


def test_step2_entry_type_and_execution_mode_persisted_in_journal(monkeypatch):
    captured = []
    monkeypatch.setattr("core.state_store.StateStore.load", lambda f, default=None: [] if "journal" in f else {})
    monkeypatch.setattr("core.state_store.StateStore.save", lambda f, d: captured.append((f, d)))

    svc = NadoTradingService.__new__(NadoTradingService)
    svc._record_closed_trade_journal(
        symbol="ETH-USD",
        direction="LONG",
        entry_price=2000.0,
        exit_price=2060.0,
        net_pnl=1.80,
        pos_data={
            "planned_risk_usd": 1.20,
            "entry_type": "PULLBACK_RETEST",
            "execution_mode": "HYBRID_SOFTWARE_SL",
            "strategy_mode": "TREND_FOLLOWING",
        },
        fee=0.10,
        triggered_by="LATE_BE",
    )
    j_saves = [d for f, d in captured if "trade_journal" in f]
    assert len(j_saves) == 1
    assert j_saves[0][0]["entry_type"] == "PULLBACK_RETEST"
    assert j_saves[0][0]["execution_mode"] == "HYBRID_SOFTWARE_SL"


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3: Tier A vs Tier B Selection, Min-Fee Math, Floor Distortion, IOC Exec
# ═════════════════════════════════════════════════════════════════════════════

def test_step3_risk_calculator_applies_nado_min_fee_below_101():
    # Tier B ($60 notional < $101 CLOB_MIN_NOTIONAL_USD): min fee applies max(notional, 100.0) on BOTH legs!
    res_b = estimate_total_loss(contracts=0.6, fill_price=100.0, sl_price=98.0, taker_fee_pct=0.0005, slippage_stress_pct=0.0, holding_hours=0.0)
    # Linear would be 0.6 * 198 * 0.0005 = $0.06; Nado min fee yields (100 + 100) * 0.0005 = $0.10
    assert res_b.fee_loss_usd == pytest.approx(0.10)
    assert res_b.price_loss_usd == pytest.approx(1.20)
    assert res_b.total_expected_loss_usd == pytest.approx(1.30)

    # Tier A ($2000 notional >= $101): proportional fee applies without min-fee floor
    res_a = estimate_total_loss(contracts=20.0, fill_price=100.0, sl_price=98.0, taker_fee_pct=0.0005, slippage_stress_pct=0.0, holding_hours=0.0)
    # (2000 + 1960) * 0.0005 = 1.98
    assert res_a.fee_loss_usd == pytest.approx(1.98)


@pytest.mark.asyncio
async def test_step3_tier_a_vs_tier_b_and_floor_distortion_veto():
    rm = RiskManager(logger=MagicMock(), llm_client=MagicMock(), default_macro_regime="TRENDING")
    ceo = {"symbol": "SOL-USD", "decision": "LONG", "conviction": 85, "trade_action": "ENTER"}

    # 1. Tier B accepted ($120 balance, ~2.0% SL -> ~$78 notional; bumping to $105.50 exceeds $2.58 cap!)
    port = _make_portfolio(balance=120.0, peak=120.0)
    mkt_b = _make_market(price=100.0, atr=1.45, size_inc=0.01, min_notional=100.0)
    with patch.object(config, "ENABLE_HYBRID_SUB100", True), patch.object(config, "HYBRID_MIN_NOTIONAL_USD", 45.0):
        res_b = await rm.analyze(ceo, port, mkt_b, effective_profile="BALANCED", macro_regime="TRENDING")
    assert res_b["approved"] is True
    assert res_b["execution_mode"] == "HYBRID_SOFTWARE_SL"
    assert res_b["is_software_tpsl"] is True
    assert 45.0 <= res_b["notional_size_usd"] < CLOB_SAFE_BUMP_USD
    # Strictly adheres to Nado min fee ($0.10) + price risk <= 1R
    assert res_b["expected_fee_usd"] == pytest.approx(0.10, abs=0.01)
    assert res_b["risk_amount_usd"] <= res_b["hard_max_risk_usd"]

    # 2. Tier A bump approved when $105.50 fits within hard_max_risk_usd (tight SL = 1.5% -> bump $106 * 1.5% = $1.69 <= $2.58)
    mkt_a = _make_market(price=100.0, atr=0.8, size_inc=0.01, min_notional=100.0)
    res_a = await rm.analyze(ceo, port, mkt_a, effective_profile="BALANCED", macro_regime="TRENDING")
    assert res_a["approved"] is True
    assert res_a["execution_mode"] == "NATIVE_TPSL"
    assert res_a["is_software_tpsl"] is False
    assert res_a["notional_size_usd"] >= CLOB_MIN_NOTIONAL_USD

    # 3. Quantization distortion > 15% on coarse increment triggers ROUNDING_RISK_DISTORTION veto
    mkt_coarse = _make_market(price=100.0, atr=1.45, size_inc=0.5, min_notional=100.0)
    with patch.object(config, "ENABLE_HYBRID_SUB100", True):
        res_dist = await rm.analyze(ceo, port, mkt_coarse, effective_profile="BALANCED", macro_regime="TRENDING")
    assert res_dist["approved"] is False
    assert res_dist["veto_category"] == "ROUNDING_RISK_DISTORTION"

    # 4. Below HYBRID_MIN_NOTIONAL_USD ($45.0) -> never opens Tier B
    port_tiny = _make_portfolio(balance=50.0, peak=50.0)
    mkt_tiny = _make_market(price=100.0, atr=1.45, size_inc=0.01, min_notional=100.0)
    with patch.object(config, "ENABLE_HYBRID_SUB100", True), patch.object(config, "HYBRID_MIN_NOTIONAL_USD", 45.0):
        res_tiny = await rm.analyze(ceo, port_tiny, mkt_tiny, effective_profile="BALANCED", macro_regime="TRENDING")
    assert res_tiny["approved"] is False
    assert res_tiny["veto_category"] in ("MIN_NOTIONAL", "MIN_NOTIONAL_RISK_CAP_VETO")


@pytest.mark.asyncio
async def test_step3_open_position_hybrid_tier_b_sends_ioc_and_skips_native_triggers():
    from nado_protocol.utils.expiration import OrderType
    svc = NadoTradingService.__new__(NadoTradingService)
    svc.is_connected = True
    svc.active_positions = {}
    svc.product_map = {"SOL": 8}
    svc.wallet = MagicMock()
    svc.wallet.get_address.return_value = "0x1234567890123456789012345678901234567890"
    svc.default_subaccount_id = "0xsub"
    svc.build_order_appendix = MagicMock(side_effect=lambda order_type=None: int(order_type) if order_type is not None else 1)
    svc._get_market_parameters = MagicMock(return_value={
        "size_increment_x18": int(0.1 * 1e18),
        "price_increment_x18": int(0.01 * 1e18),
        "min_size": 0.1,
        "min_notional": 100.0,
    })
    svc._market_cache = {8: MagicMock(product_id=8)}
    svc._market_cache_ts = 9999999999.0
    svc._save_positions = MagicMock()
    svc._save_state = MagicMock()
    svc.is_software_protection_confirmed = MagicMock(return_value=True)
    svc._verify_on_chain_position = AsyncMock(return_value=None)

    mock_client = MagicMock()
    place_res = MagicMock()
    place_res.data.digest = "0xhybriddigest"
    mock_client.market.place_order = MagicMock(return_value=place_res)
    hist_ord = MagicMock(base_filled=str(int(0.6 * 1e18)), quote_filled=str(int(60 * 1e18)), fee=str(int(0.05 * 1e18)))
    mock_client.market.get_historical_orders_by_digest = MagicMock(return_value=MagicMock(orders=[hist_ord]))
    svc.client = mock_client
    svc._mock_mode = True

    with patch.object(config, "SHADOW_MODE", False), patch.object(config, "NADO_LIVE_TRADING_ENABLED", True), patch.object(config, "ENABLE_HYBRID_SUB100", True):
        ok = await svc.open_position(
            symbol="SOL-USD",
            direction="LONG",
            entry_price=100.0,
            notional_usd=60.0,  # Tier B sub-$100!
            tp_price=106.0,
            sl_price=97.0,
            leverage=5,
            contracts=0.6,
            approved_risk_usd=1.80,
            strategy_mode="TREND_FOLLOWING",
            use_software_tpsl=True,
            software_sl_tp_only=True,
            execution_mode="HYBRID_SOFTWARE_SL",
            entry_type="PULLBACK_RETEST",
        )

    assert ok is True
    # Must bypass POST_ONLY and immediately build IOC appendix!
    svc.build_order_appendix.assert_called_with(order_type=OrderType.IOC)
    # Must skip native SL/TP triggers and partial TP plan!
    mock_client.market.place_price_trigger_order.assert_not_called()
    pos = svc.active_positions["SOL-USD"]
    assert pos["execution_mode"] == "HYBRID_SOFTWARE_SL"
    assert pos["entry_type"] == "PULLBACK_RETEST"
    assert pos["sl_protection_mode"] == "SOFTWARE_ONLY"
    assert "partial_tp_plan" not in pos
    svc._save_positions.assert_called()


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4: FastPriceMonitor 2s Poll, 0% Buffer, Concurrent Fetch & 2094 Fallback
# ═════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_step4_update_stop_loss_2094_cleanly_switches_to_software_only():
    svc = NadoTradingService.__new__(NadoTradingService)
    svc.is_connected = True
    svc.product_map = {"XRP": 10, "XRP-USD": 10}
    svc.default_subaccount_id = "0xsub"
    svc.client = MagicMock()
    svc.client.market.place_price_trigger_order = MagicMock(side_effect=Exception("Error 2094: too small"))
    svc._get_market_parameters = MagicMock(return_value={
        "price_increment_x18": int(0.0001 * 1e18),
        "size_increment_x18": int(1.0 * 1e18),
    })
    svc._save_positions = MagicMock()
    svc._cancel_trigger_digests = AsyncMock(return_value=True)
    svc.active_positions = {
        "XRP-USD": {
            "symbol": "XRP-USD",
            "direction": "LONG",
            "entry_price": 1.33,
            "sl_price": 1.30,
            "initial_sl": 1.30,
            "contracts": 45.0,
            "sl_digest": "0xold_sl_digest",
            "protection_state": "NATIVE_SL_CONFIRMED",
            "sl_protection_mode": "EXCHANGE_PROTECTED",
            "product_id": 10,
        }
    }

    ok = await svc.update_stop_loss("XRP-USD", 1.3345, new_protection_state="LATE_BE")
    assert ok is True
    pos = svc.active_positions["XRP-USD"]
    assert pos["sl_protection_mode"] == "SOFTWARE_ONLY"
    assert pos["protection_state"] == "LATE_BE"
    assert pos["sl_price"] == pytest.approx(1.3345)
    assert pos["sl_digest"] is None
    svc._cancel_trigger_digests.assert_awaited_once()
    svc._save_positions.assert_called()


@pytest.mark.asyncio
async def test_step4_fast_price_monitor_2s_poll_0_buffer_and_concurrent_gather():
    svc = NadoTradingService.__new__(NadoTradingService)
    svc.is_connected = True
    svc.product_map = {"SOL": 8, "ETH": 4}
    svc.active_positions = {
        "SOL-USD": {
            "symbol": "SOL-USD",
            "product_id": 8,
            "direction": "LONG",
            "entry_price": 100.0,
            "sl_price": 98.0,
            "initial_sl": 98.0,
            "tp_price": 106.0,
            "contracts": 0.6,
            "planned_risk_usd": 1.2,
            "strategy_mode": "MEAN_REVERSION",
            "is_anti_bot": True,
            "sl_protection_mode": "SOFTWARE_ONLY",
            "use_software_tpsl": True,
            "protection_state": "SOFTWARE_PROTECTED",
        },
        "ETH-USD": {
            "symbol": "ETH-USD",
            "product_id": 4,
            "direction": "LONG",
            "entry_price": 2000.0,
            "sl_price": 1950.0,
            "initial_sl": 1950.0,
            "tp_price": 2150.0,
            "contracts": 0.1,
            "planned_risk_usd": 5.0,
            "sl_digest": "0xethsl",
            "sl_protection_mode": "EXCHANGE_PROTECTED",
        },
    }
    # Force market cache age > 8s to verify proactive oracle refresh runs
    svc._market_cache_ts = 0.0
    svc._market_cache = {}
    from types import SimpleNamespace
    sol_prod = SimpleNamespace(product_id=8, oracle_price_x18=str(int(98.0 * 1e18)))  # Exact SL hit (0% buffer!)
    eth_prod = SimpleNamespace(product_id=4, oracle_price_x18=str(int(2010.0 * 1e18)))

    svc.client = MagicMock()
    svc.client.market.get_all_engine_markets = MagicMock(return_value=SimpleNamespace(perp_products=[sol_prod, eth_prod]))

    # Simulate timeout/failure on ETH price while SOL still completes concurrently!
    def _mock_latest_px(pid):
        if pid == 8:
            return SimpleNamespace(price=98.0)
        raise RuntimeError("Transient RPC glitch")

    svc.client.market.get_latest_market_price = MagicMock(side_effect=_mock_latest_px)
    svc.force_close_position = AsyncMock(return_value=(True, -1.2))
    svc._get_position_lock = MagicMock(return_value=asyncio.Lock())
    svc._save_positions = MagicMock()

    sleep_intervals = []

    async def _fake_sleep(sec):
        sleep_intervals.append(sec)
        if len(sleep_intervals) >= 2:
            raise asyncio.CancelledError()

    with patch("asyncio.sleep", side_effect=_fake_sleep):
        try:
            await svc.start_fast_price_monitor()
        except asyncio.CancelledError:
            pass

    # Verify 2.0s dynamic interval used when SOFTWARE_ONLY active
    assert sleep_intervals[0] == pytest.approx(2.0)
    # Verify oracle cache refreshed
    assert 8 in svc._market_cache and svc._market_cache_ts > 0.0
    # Verify SOL SOFTWARE_ONLY closed via bypass_check=True with 0% buffer despite MEAN_REVERSION/anti_bot
    svc.force_close_position.assert_awaited_with("SOL-USD", bypass_check=True, exit_reason="STOP_LOSS")



@pytest.mark.asyncio
async def test_step4_fast_price_monitor_late_be_no_early_half_risk():
    """Verifies FastPriceMonitor ignores 0.75R/1.15R and relocates SL to +0.15R strictly at MFE >= 1.5R."""
    svc = NadoTradingService.__new__(NadoTradingService)
    svc.is_connected = True
    svc.product_map = {"ETH": 4}
    svc.active_positions = {
        "ETH-USD": {
            "symbol": "ETH-USD",
            "product_id": 4,
            "direction": "LONG",
            "entry_price": 2000.0,
            "sl_price": 1960.0,      # 1R = 40
            "initial_sl": 1960.0,
            "tp_price": 2120.0,
            "contracts": 0.05,
            "planned_risk_usd": 2.0,
            "sl_protection_mode": "SOFTWARE_ONLY",
            "use_software_tpsl": True,
            "protection_state": "SOFTWARE_PROTECTED",
        }
    }
    from types import SimpleNamespace
    svc._market_cache_ts = 9999999999.0
    svc._market_cache = {4: SimpleNamespace(product_id=4, oracle_price_x18=str(int(2046.0 * 1e18)))}  # +1.15R (below 1.5R)
    svc.client = MagicMock()
    svc.client.market.get_latest_market_price = MagicMock(
        side_effect=[SimpleNamespace(price=2046.0), SimpleNamespace(price=2062.0)]  # Cycle 1: +1.15R, Cycle 2: +1.55R
    )
    svc.update_stop_loss = AsyncMock(return_value=True)
    svc._save_positions = MagicMock()

    iters = [0]
    real_sleep = asyncio.sleep

    async def _cycle_sleep(_sec):
        iters[0] += 1
        if iters[0] == 1:
            svc._market_cache[4].oracle_price_x18 = str(int(2062.0 * 1e18))
            await real_sleep(0.02)
        else:
            await real_sleep(0.02)
            raise asyncio.CancelledError()

    with patch("core.config.config.ENABLE_LATE_BE", True), patch("asyncio.sleep", side_effect=_cycle_sleep):
        try:
            await svc.start_fast_price_monitor()
        except asyncio.CancelledError:
            pass

    # Called ONLY once (on +1.55R >= 1.5R, NOT on +1.15R!) moving SL to +0.15R = 2006.0
    svc.update_stop_loss.assert_awaited_once()
    args, kwargs = svc.update_stop_loss.call_args
    assert args[0] == "ETH-USD"
    assert args[1] == pytest.approx(2006.0)
    assert kwargs["new_protection_state"] == "LATE_BE"


@pytest.mark.asyncio
async def test_step2_pullback_watchlist_gate_and_pipeline_wiring():
    from pathlib import Path
    from core.config import Settings
    from core.pipeline import TradingPipeline
    from core.strategy_router import StrategyProfile

    # 1. Default Settings and active config / .env must have ENABLE_PULLBACK_WATCHLIST=False
    assert Settings.model_fields["ENABLE_PULLBACK_WATCHLIST"].default is False
    assert config.ENABLE_PULLBACK_WATCHLIST is False
    env_lines = Path(".env").read_text(encoding="utf-8").splitlines()
    assert "ENABLE_PULLBACK_WATCHLIST=false" in env_lines

    pipe = TradingPipeline.__new__(TradingPipeline)
    pipe._pullback_watchlist = {}
    pipe._save_pullback_watchlist = MagicMock()
    pipe._cycle_running = False
    pipe.services = MagicMock()

    with patch.object(config, "ENABLE_PULLBACK_WATCHLIST", False):
        pipe.register_pullback_candidate(
            symbol="SOL-USD",
            decision="LONG",
            current_price=100.0,
            directional_conf=80,
            conviction=80,
            strategy_mode="TREND_FOLLOWING",
            market_data={"indicators": {"atr_14": 1.0, "ema_20": 99.0}},
            ceo_verdict={},
            strategy_profile=None,
        )
        assert pipe._pullback_watchlist == {}
        trig, sym, reason = await pipe.check_pullback_watchlist()
        assert (trig, sym, reason) == (False, "", "")

    # 2. When ENABLE_PULLBACK_WATCHLIST=False, extended setup (>0.85*ATR from 20 EMA)
    # bypasses PRE_DEBATE_PULLBACK_GATE and reaches Stage 4 Bull/Bear/CEO directly.
    mock_agents = MagicMock()
    for name in ["candle", "orderbook", "oi_funding", "news", "indicator"]:
        ag = getattr(mock_agents, name)
        ag.name = name
        ag.analyze = AsyncMock(return_value={"signal": "BUY", "confidence": 80})
    mock_agents.bull.analyze = AsyncMock(return_value={"signal": "BUY", "summary": "bull"})
    mock_agents.bear.analyze = AsyncMock(return_value={"signal": "HOLD", "summary": "bear"})
    mock_agents.ceo.analyze = AsyncMock(return_value={"decision": "HOLD", "conviction": 50, "reasoning": "Hold"})
    mock_agents.scanner.analyze = AsyncMock(return_value={"proceed": True})
    mock_agents.risk = MagicMock()
    mock_agents.risk.is_pre_debate_viable = MagicMock(return_value=(True, "OK"))
    mock_agents.memory = MagicMock()
    mock_agents.memory.get_recent_context.return_value = []
    mock_agents.reflector = MagicMock()
    mock_agents.reflector.get_lessons.return_value = []

    mock_services = MagicMock()
    mock_services.logger = MagicMock()
    mock_services.trading_service.active_positions = {}
    mock_services.trading_service.get_market_limits = AsyncMock(return_value={"size_increment": 0.01, "price_increment": 0.01})
    mock_services.trading_service.get_portfolio_summary = AsyncMock(return_value={"total_usd": 120.0, "total_balance": 120.0})

    full_pipe = TradingPipeline(mock_agents, mock_services, "nado")
    full_pipe.data_guard = MagicMock()
    full_pipe.data_guard.validate.return_value = (True, "OK")
    full_pipe.services.fetcher.fetch_all_market_data = AsyncMock(return_value={
        "price_data": {"current_price": 102.50, "timestamp": 1700000000.0},
        "indicators": {"ema_20": 100.0, "atr_14": 2.0, "current_price": 102.50},
        "multi_timeframe": {},
    })

    with patch.object(config, "ENABLE_PULLBACK_WATCHLIST", False), patch("core.strategy_router.StrategyRouter.evaluate") as mock_router:
        mock_router.return_value = StrategyProfile(
            has_directional_signal=True,
            strategy_mode="TREND_FOLLOWING",
            direction_bias="LONG",
            reasoning="Trend confirmed bullish",
        )
        await full_pipe.evaluate_candidate(
            symbol="SOL-USD",
            cycle_number=1,
            detected_regime="TRENDING",
            profile="BALANCED",
        )

    assert mock_agents.bull.analyze.called is True
    assert mock_agents.bear.analyze.called is True
    assert mock_agents.ceo.analyze.called is True
    assert full_pipe._pullback_watchlist == {}
