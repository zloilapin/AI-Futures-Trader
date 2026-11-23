"""
Quantum/Quantix AI Stress-Test & Chaos Fuzzer (tools/stress_test_pipeline.py)
Autonomous, 100% offline diagnostic harness for AI Futures Trader V1.
Zero LLM calls, zero network RPC requests, zero live disk writes.
"""

import sys
import os
import io
import math
import time
import random
import asyncio
import contextlib
from typing import Dict, Any, List, Tuple, Optional
from unittest.mock import MagicMock, patch

# Ensure python root is importable
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PYTHON_PATH = os.path.join(REPO_ROOT, "python")
if PYTHON_PATH not in sys.path:
    sys.path.insert(0, PYTHON_PATH)

# Core imports
from core.strategy_router import StrategyRouter, StrategyProfile
from core.deterministic_guard import DeterministicGuard
from core.models import FinalTradeDecision
from core.pipeline import TradingPipeline
from agents.risk_manager import RiskManager
from agents.sentinel_agent import SentinelAgent


# ==============================================================================
# In-Memory Fast Indicator Engine
# ==============================================================================

def calc_ema_series(data: List[float], period: int) -> List[float]:
    if not data or len(data) < period:
        return [data[-1] if data else 0.0] * len(data)
    emas = [0.0] * (period - 1)
    ema = sum(data[:period]) / period
    emas.append(ema)
    k = 2.0 / (period + 1.0)
    for price in data[period:]:
        ema = (price - ema) * k + ema
        emas.append(ema)
    return emas


def compute_indicators_from_candles(candles: List[Dict[str, Any]], symbol: str, rvol_override: Optional[float] = None) -> Dict[str, Any]:
    closes = [float(c["close"]) for c in candles]
    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    volumes = [float(c.get("volume", 100.0) or 100.0) for c in candles]
    current_price = closes[-1]

    # 1. RSI-14 Wilder's RMA
    gains = [max(0.0, closes[i] - closes[i - 1]) for i in range(1, len(closes))]
    losses = [max(0.0, closes[i - 1] - closes[i]) for i in range(1, len(closes))]
    if len(gains) >= 14:
        avg_gain = sum(gains[:14]) / 14.0
        avg_loss = sum(losses[:14]) / 14.0
        for i in range(14, len(gains)):
            avg_gain = (avg_gain * 13.0 + gains[i]) / 14.0
            avg_loss = (avg_loss * 13.0 + losses[i]) / 14.0
        rs = avg_gain / (avg_loss + 1e-6)
        rsi = round(100.0 - (100.0 / (1.0 + rs)), 2)
    else:
        rsi = 50.0

    # 2. EMAs
    ema_20_series = calc_ema_series(closes, 20)
    ema_20 = round(ema_20_series[-1], 6)
    ema_50_series = calc_ema_series(closes, 50)
    ema_50 = round(ema_50_series[-1], 6) if len(closes) >= 50 else ema_20
    ema_200_series = calc_ema_series(closes, 200)
    ema_200 = round(ema_200_series[-1], 6) if len(closes) >= 200 else ema_50

    # 3. ATR-14 Wilder's RMA
    tr_list = [max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])) for i in range(1, len(closes))]
    if len(tr_list) >= 14:
        atr_14 = sum(tr_list[:14]) / 14.0
        for i in range(14, len(tr_list)):
            atr_14 = (atr_14 * 13.0 + tr_list[i]) / 14.0
    else:
        atr_14 = current_price * 0.015
    atr_pct = round((atr_14 / current_price) * 100.0, 2) if current_price > 0 else 1.0

    # 4. ADX-14
    adx_14 = 25.0
    if len(closes) >= 29 and len(tr_list) >= 14:
        plus_dm = []
        minus_dm = []
        for i in range(1, len(closes)):
            up_m = highs[i] - highs[i - 1]
            down_m = lows[i - 1] - lows[i]
            plus_dm.append(up_m if up_m > down_m and up_m > 0 else 0.0)
            minus_dm.append(down_m if down_m > up_m and down_m > 0 else 0.0)
        tr_s = sum(tr_list[:14])
        pdm_s = sum(plus_dm[:14])
        mdm_s = sum(minus_dm[:14])
        dx_list = []
        for i in range(14, len(tr_list)):
            tr_s = tr_s - (tr_s / 14.0) + tr_list[i]
            pdm_s = pdm_s - (pdm_s / 14.0) + plus_dm[i]
            mdm_s = mdm_s - (mdm_s / 14.0) + minus_dm[i]
            p_di = 100.0 * (pdm_s / tr_s) if tr_s > 0 else 0.0
            m_di = 100.0 * (mdm_s / tr_s) if tr_s > 0 else 0.0
            di_sum = p_di + m_di
            dx = 100.0 * (abs(p_di - m_di) / di_sum) if di_sum > 0 else 0.0
            dx_list.append(dx)
        if len(dx_list) >= 14:
            adx_val = sum(dx_list[:14]) / 14.0
            for d in dx_list[14:]:
                adx_val = (adx_val * 13.0 + d) / 14.0
            adx_14 = round(adx_val, 2)

    # 5. Bollinger Bands (20, 2)
    if len(closes) >= 21:
        sma_20 = sum(closes[-21:-1]) / 20.0
        variance = sum((x - sma_20) ** 2 for x in closes[-21:-1]) / 20.0
        std_dev = max(0.0, variance) ** 0.5
        bb_upper = round(sma_20 + (2.0 * std_dev), 6)
        bb_lower = round(sma_20 - (2.0 * std_dev), 6)
        bb_position_pct = round(((current_price - bb_lower) / (bb_upper - bb_lower + 1e-6)) * 100.0, 2)
    else:
        bb_upper = current_price * 1.02
        bb_lower = current_price * 0.98
        bb_position_pct = 50.0

    # 6. Donchian & Extremes
    recent_slice = candles[-96:] if len(candles) >= 96 else candles
    high_48h = max(float(c["high"]) for c in recent_slice)
    low_48h = min(float(c["low"]) for c in recent_slice)
    macro_box_pos_pct = round(((current_price - low_48h) / (high_48h - low_48h + 1e-6)) * 100.0, 2)

    # 7. RVOL
    if rvol_override is not None:
        rvol = rvol_override
    else:
        avg_vol = sum(volumes[-20:]) / 20.0 if len(volumes) >= 20 else (volumes[-1] or 100.0)
        rvol = round(volumes[-1] / (avg_vol + 1e-6), 2)
    volume_spike_pct = rvol * 100.0

    swing_low_15m = min(float(c["low"]) for c in candles[-20:])
    swing_high_15m = max(float(c["high"]) for c in candles[-20:])

    return {
        "symbol": symbol,
        "current_price": current_price,
        "rsi_14": rsi,
        "ema_20": ema_20,
        "ema_50": ema_50,
        "ema_200": ema_200,
        "atr_14": round(atr_14, 6),
        "atr_pct": atr_pct,
        "adx_14": adx_14,
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "bb_position_pct": bb_position_pct,
        "bb_pos": bb_position_pct,
        "high_48h": high_48h,
        "low_48h": low_48h,
        "macro_box_pos_pct": macro_box_pos_pct,
        "rvol": rvol,
        "volume_spike_pct": volume_spike_pct,
        "donchian_high": high_48h,
        "donchian_low": low_48h,
        "swing_low_15m": swing_low_15m,
        "swing_high_15m": swing_high_15m,
        "last_closed_candle_close": closes[-2] if len(closes) >= 2 else current_price,
        "candle_open": float(candles[-1].get("open", current_price)),
        "candles": candles[-30:]
    }


# ==============================================================================
# Synthetic Market Data Generator for 6 Regimes
# ==============================================================================

def generate_regime_candles(regime_id: int, num_candles: int = 280) -> List[Dict[str, Any]]:
    random.seed(42 + regime_id)
    candles = []
    price = 100.0

    # Warmup 250 candles with realistic two-sided variance
    for i in range(250):
        if regime_id == 1: # Uptrend warmup
            shock = random.gauss(0, 0.22)
            price += 0.07 + shock
        elif regime_id == 2: # Downtrend warmup
            shock = random.gauss(0, 0.22)
            price -= 0.07 - shock
        elif regime_id == 3: # Spike prep (quiet base)
            shock = random.gauss(0, 0.15)
            price += shock
        elif regime_id == 4: # Dead flat chop (ADX < 18)
            price = 100.0 + math.sin(i * 0.4) * 0.25 + random.gauss(0, 0.05)
        elif regime_id == 5: # Flash crash prep (steady)
            shock = random.gauss(0, 0.15)
            price += shock
        elif regime_id == 6: # TradFi divergence prep
            shock = random.gauss(0, 0.20)
            price += 0.06 + shock

        h = price + random.uniform(0.1, 0.3)
        l = price - random.uniform(0.1, 0.3)
        v = random.uniform(800, 1500)
        candles.append({"open": price - 0.05, "high": h, "low": l, "close": price, "volume": v})

    # Active 30 test candles (250 to 279)
    for step in range(30):
        if regime_id == 1:
            # Smooth Uptrend with pullbacks to 20 EMA:
            if step in [0, 1, 2, 3]:
                price += random.uniform(0.7, 1.1) # Extension above 20 EMA
                v = random.uniform(1500, 2500)
            elif step in [4, 5, 6]:
                price -= random.uniform(1.2, 1.5) # Pullback retracing directly to 20 EMA
                v = random.uniform(400, 600) # RVOL ~0.5-0.7
            elif step in [7, 8]:
                price += random.uniform(0.4, 0.7) # Bounce off 20 EMA
                v = random.uniform(1000, 1600)
            elif step in [9, 10, 11]:
                price += random.uniform(0.6, 0.9) # Second extension
                v = random.uniform(1400, 2200)
            elif step in [12, 13, 14]:
                price -= random.uniform(1.1, 1.4) # Second pullback to 20 EMA
                v = random.uniform(400, 600)
            else:
                price += random.gauss(0.08, 0.2)
                v = random.uniform(800, 1200)

        elif regime_id == 2:
            # Smooth Downtrend with pullbacks to 20 EMA:
            if step in [0, 1, 2, 3]:
                price -= random.uniform(0.7, 1.1) # Extension below 20 EMA
                v = random.uniform(1500, 2500)
            elif step in [4, 5, 6]:
                price += random.uniform(1.2, 1.5) # Pullback retracing up to 20 EMA
                v = random.uniform(400, 600) # low volume
            elif step in [7, 8]:
                price -= random.uniform(0.4, 0.7) # Bounce off 20 EMA down
                v = random.uniform(1000, 1600)
            elif step in [9, 10, 11]:
                price -= random.uniform(0.6, 0.9)
                v = random.uniform(1400, 2200)
            elif step in [12, 13, 14]:
                price += random.uniform(1.1, 1.4)
                v = random.uniform(400, 600)
            else:
                price -= random.gauss(0.08, 0.2)
                v = random.uniform(800, 1200)

        elif regime_id == 3:
            # Vertical Pump / Spike: extreme extension, BB > 95%, no pullback
            price += random.uniform(1.8, 3.2)
            v = random.uniform(3500, 7000)

        elif regime_id == 4:
            # Dead Flat / Chop: tiny noise around 100.0, ADX low
            price = 100.0 + math.sin(step * 0.8) * 0.20
            v = random.uniform(200, 500)

        elif regime_id == 5:
            # Market-wide Flash Crash: sharp drop with dist >= 0.5 * ATR, RSI < 40
            if step < 4:
                price += random.uniform(-0.1, 0.1)
                v = random.uniform(600, 1000)
            else:
                price -= random.uniform(1.8, 3.5) # severe dump
                v = random.uniform(5000, 9000)

        elif regime_id == 6:
            # TradFi Divergence: XAUT/QQQ rising steadily with pullbacks while BTC drops
            if step in [0, 1, 2, 3]:
                price += random.uniform(0.5, 0.9) # Extension
                v = random.uniform(1200, 2000)
            elif step in [4, 5, 6]:
                price -= random.uniform(0.9, 1.3) # Pullback to 20 EMA
                v = random.uniform(400, 600) # low volume
            elif step in [7, 8]:
                price += random.uniform(0.4, 0.7)
                v = random.uniform(1000, 1500)
            else:
                price += random.gauss(0.07, 0.2)
                v = random.uniform(800, 1200)

        h = price + random.uniform(0.1, 0.3)
        l = price - random.uniform(0.1, 0.3)
        candles.append({"open": price - 0.05, "high": h, "low": l, "close": price, "volume": v})

    return candles


# ==============================================================================
# Part 1: Funnel Simulator across 6 Market Regimes
# ==============================================================================

async def run_part1_simulations() -> List[Dict[str, Any]]:
    regimes_def = [
        (1, "Smooth Uptrend + 20 EMA Pullback", "BTC-USD", "TRENDING"),
        (2, "Smooth Downtrend + 20 EMA Pullback", "BTC-USD", "TRENDING"),
        (3, "Vertical Pump / Spike (No Pullback)", "SOL-USD", "TRENDING"),
        (4, "Dead Flat / Chop (ADX < 18)", "ETH-USD", "RANGE_CHOPPY"),
        (5, "Market-wide Flash Crash", "BTC-USD", "TRENDING"),
        (6, "TradFi Divergence (XAUT/QQQ)", "XAUT-USD", "TRENDING")
    ]

    mock_logger = MagicMock()
    mock_llm = MagicMock()
    risk_manager = RiskManager(logger=mock_logger, llm_client=mock_llm)

    funnel_results = []

    for reg_id, reg_name, symbol, macro_regime in regimes_def:
        candles_all = generate_regime_candles(reg_id, num_candles=280)

        steps_tested = 30
        router_passed = 0
        pre_debate_watchlist = 0
        watchlist_retest_triggered = 0
        retest_passed_router = 0
        guard_passed = 0
        rm_approved = 0
        rejections = {}

        watchlist: Dict[str, Dict[str, Any]] = {}

        # For flash crash test (regime 5), pre-populate watchlist with crypto and TradFi
        if reg_id == 5:
            watchlist = {
                "SOL-USD": {"symbol": "SOL-USD", "direction": "LONG", "target_pullback_price": 95.0, "expires_at": time.time() + 3600},
                "ETH-USD": {"symbol": "ETH-USD", "direction": "LONG", "target_pullback_price": 95.0, "expires_at": time.time() + 3600},
                "XAUT-USD": {"symbol": "XAUT-USD", "direction": "LONG", "target_pullback_price": 95.0, "expires_at": time.time() + 3600},
                "QQQ-USD": {"symbol": "QQQ-USD", "direction": "LONG", "target_pullback_price": 95.0, "expires_at": time.time() + 3600},
            }

        for step_idx in range(steps_tested):
            curr_idx = 250 + step_idx
            candle_window = candles_all[:curr_idx + 1]
            indicators = compute_indicators_from_candles(candle_window, symbol)
            current_price = indicators["current_price"]
            ema_20 = indicators["ema_20"]
            atr_14 = indicators["atr_14"]
            c_low = float(candle_window[-1].get("low", current_price))
            c_high = float(candle_window[-1].get("high", current_price))

            # MTF & Reports setup
            if reg_id == 1:
                trend_1h, trend_4h = "BULLISH", "BULLISH"
                reports = [{"agent_name": "Trend_Agent", "signal": "BULLISH", "confidence": 80}, {"agent_name": "Pattern_Agent", "signal": "BULLISH", "confidence": 75}]
            elif reg_id == 2:
                trend_1h, trend_4h = "BEARISH", "BEARISH"
                reports = [{"agent_name": "Trend_Agent", "signal": "BEARISH", "confidence": 80}, {"agent_name": "Pattern_Agent", "signal": "BEARISH", "confidence": 75}]
            elif reg_id == 3:
                trend_1h, trend_4h = "BULLISH", "BULLISH"
                reports = [{"agent_name": "Trend_Agent", "signal": "BULLISH", "confidence": 85}]
            elif reg_id == 4:
                trend_1h, trend_4h = "NEUTRAL", "NEUTRAL"
                indicators["adx_14"] = 14.5
                reports = [{"agent_name": "Trend_Agent", "signal": "NEUTRAL", "confidence": 50}]
            elif reg_id == 5:
                trend_1h, trend_4h = "BEARISH", "BEARISH"
                reports = [{"agent_name": "Trend_Agent", "signal": "BEARISH", "confidence": 90}]
            elif reg_id == 6:
                trend_1h, trend_4h = "BULLISH", "BULLISH"
                reports = [{"agent_name": "Trend_Agent", "signal": "BULLISH", "confidence": 80}, {"agent_name": "Pattern_Agent", "signal": "BULLISH", "confidence": 75}]

            mkt = {
                "symbol": symbol,
                "price_data": {"current_price": current_price, "candles_20": candle_window[-20:]},
                "indicators": indicators,
                "multi_timeframe": {
                    "trend_1h": trend_1h,
                    "trend_4h": trend_4h,
                    "mtf_alignment": "FULL_ALIGNMENT" if macro_regime == "TRENDING" else "CHOP"
                }
            }

            macro_cache = {
                "regime_verdict": {"regime": macro_regime, "range_score": 15.0 if macro_regime == "TRENDING" else 75.0},
                "BTC-USD": {"multi_timeframe": {"trend_1h": "BEARISH" if reg_id == 5 else "BULLISH", "mtf_alignment": "FULL_ALIGNMENT"}},
                "ETH-USD": {"multi_timeframe": {"trend_1h": "BEARISH" if reg_id == 5 else "BULLISH", "mtf_alignment": "FULL_ALIGNMENT"}}
            }

            # Regime 5: Breadth detector check
            if reg_id == 5 and step_idx >= 4:
                universe_mkt = {
                    "BTC-USD": {"price_data": {"current_price": current_price}, "indicators": {**indicators, "ema_20_15m": current_price + 1.2 * atr_14, "rsi_15m": 35.0, "candle_open": current_price + 1.0, "last_closed_candle_close": current_price}},
                    "ETH-USD": {"price_data": {"current_price": current_price}, "indicators": {**indicators, "ema_20_15m": current_price + 1.2 * atr_14, "rsi_15m": 34.0, "candle_open": current_price + 1.0, "last_closed_candle_close": current_price}},
                }
                breadth_shift = TradingPipeline.check_cross_asset_reversal_breadth(universe_mkt, macro_regime="TRENDING")
                if breadth_shift == "BEARISH_FLUSH":
                    with patch("core.state_store.StateStore.load", return_value={}):
                        with contextlib.redirect_stdout(io.StringIO()):
                            pipe = TradingPipeline(MagicMock(), MagicMock(), "nado")
                            pipe._pullback_watchlist = watchlist
                            pipe._save_pullback_watchlist = MagicMock()
                            pipe.purge_watchlist_on_breadth_shift(breadth_shift)
                            watchlist = pipe._pullback_watchlist
                    rejections["BEARISH_FLUSH_PURGE"] = rejections.get("BEARISH_FLUSH_PURGE", 0) + 1
                    continue

            # 1. Watchlist Retest Check
            active_item = watchlist.get(symbol)
            if active_item is not None:
                target_p = active_item["target_pullback_price"]
                corridor = 0.25 * atr_14
                hit = False
                if active_item["direction"] == "LONG":
                    hit = (target_p - corridor <= current_price <= target_p + corridor) or (c_low <= target_p + corridor and current_price <= target_p + 2 * corridor)
                else:
                    hit = (target_p - corridor <= current_price <= target_p + corridor) or (c_high >= target_p - corridor and current_price >= target_p - 2 * corridor)

                if hit:
                    watchlist_retest_triggered += 1
                    watchlist.pop(symbol, None)

                    # Retest Evaluation through StrategyRouter
                    retest_mkt = dict(mkt)
                    retest_mkt["is_pullback_retest"] = True
                    retest_mkt["pullback_retest_direction"] = active_item["direction"]
                    retest_mkt["entry_trigger_type"] = "WATCHLIST_RETEST"
                    retest_profile = StrategyRouter.evaluate(symbol, retest_mkt, reports, macro_cache, detected_regime=macro_regime)

                    if retest_profile.has_directional_signal and retest_profile.direction_bias in ["LONG", "SHORT"]:
                        retest_passed_router += 1

                        # Deterministic Guard Evaluation
                        ceo_proposal = {
                            "symbol": symbol,
                            "decision": active_item["direction"],
                            "trade_action": "ENTER",
                            "conviction": 78,
                            "entry_quality": 75,
                            "entry_trigger_type": "WATCHLIST_RETEST",
                            "is_pullback_retest": True,
                            "proposed_entry": current_price,
                            "proposed_sl": (current_price - 0.9 * atr_14) if active_item["direction"] == "LONG" else (current_price + 0.9 * atr_14),
                            "proposed_tp": (current_price + 2.2 * atr_14) if active_item["direction"] == "LONG" else (current_price - 2.2 * atr_14)
                        }
                        guard_dec = DeterministicGuard.evaluate(retest_profile, ceo_proposal, "BALANCED", risk_manager, market_data=retest_mkt, symbol=symbol)

                        if guard_dec.is_actionable:
                            guard_passed += 1
                            portfolio_data = {"total_usd": 85.0, "free_collateral": 85.0}
                            verdict = await risk_manager.analyze(guard_dec, portfolio_data, retest_mkt, effective_profile="BALANCED", macro_regime=macro_regime, strategy_mode="TREND_FOLLOWING")

                            if verdict.get("approved"):
                                rm_approved += 1
                            else:
                                veto_cat = verdict.get("veto_category") or "RISK_VETO"
                                rejections[veto_cat] = rejections.get(veto_cat, 0) + 1
                        else:
                            rej = guard_dec.rejection_tag or "GUARD_VETO"
                            rejections[rej] = rejections.get(rej, 0) + 1
                    else:
                        rejections[retest_profile.strategy_mode] = rejections.get(retest_profile.strategy_mode, 0) + 1
                    continue

            # 2. Regular Scan Evaluation
            profile_res = StrategyRouter.evaluate(symbol, mkt, reports, macro_cache, detected_regime=macro_regime)
            
            # Check if router approved or routed to pullback (Macro Floor/Ceiling or Anti-Chase Guard)
            is_anti_chase = (profile_res.strategy_mode == "ANTI_CHASE_REENTRY_VETO")
            is_macro_box = profile_res.strategy_mode in ["MACRO_BOX_FLOOR_VETO", "MACRO_BOX_CEILING_VETO"]
            is_pullback_route = is_anti_chase or is_macro_box or ("WAIT_FOR_PULLBACK" in str(profile_res.reasoning))
            target_pb_dir = str(profile_res.direction_bias or "").upper()

            if is_pullback_route and target_pb_dir in ["LONG", "SHORT"]:
                # Registered into Watchlist via Macro Guard / Anti-Chase
                pre_debate_watchlist += 1
                watchlist[symbol] = {
                    "symbol": symbol,
                    "direction": target_pb_dir,
                    "target_pullback_price": ema_20,
                    "invalidation_price": (current_price - 1.5 * atr_14) if target_pb_dir == "LONG" else (current_price + 1.5 * atr_14),
                    "expires_at": time.time() + 5400
                }
                rejections[profile_res.strategy_mode] = rejections.get(profile_res.strategy_mode, 0) + 1
            elif profile_res.has_directional_signal and profile_res.direction_bias in ["LONG", "SHORT"]:
                router_passed += 1
                target_dir = profile_res.direction_bias

                # Pre-Debate Pullback Gate check
                is_extended = False
                ext_thresh = 0.85 * atr_14
                if target_dir == "LONG" and (current_price - ema_20) > ext_thresh:
                    is_extended = True
                elif target_dir == "SHORT" and (ema_20 - current_price) > ext_thresh:
                    is_extended = True

                if is_extended:
                    pre_debate_watchlist += 1
                    watchlist[symbol] = {
                        "symbol": symbol,
                        "direction": target_dir,
                        "target_pullback_price": ema_20,
                        "invalidation_price": (current_price - 1.5 * atr_14) if target_dir == "LONG" else (current_price + 1.5 * atr_14),
                        "expires_at": time.time() + 5400
                    }
                    rejections["PRE_DEBATE_WAIT_PULLBACK"] = rejections.get("PRE_DEBATE_WAIT_PULLBACK", 0) + 1
                else:
                    rejections["PRICE_AT_BASE"] = rejections.get("PRICE_AT_BASE", 0) + 1
            else:
                rejections[profile_res.strategy_mode] = rejections.get(profile_res.strategy_mode, 0) + 1

        total_rej = sum(rejections.values()) or 1
        sorted_rej = sorted(rejections.items(), key=lambda x: x[1], reverse=True)[:3]
        top3_str = ", ".join([f"{k} ({v/total_rej*100:.0f}%)" for k, v in sorted_rej]) if sorted_rej else "None"

        # Deadlock check: in trend regimes (1, 2, 6), Watchlist Registered > 0 but RM Approved == 0
        is_trend_regime = reg_id in [1, 2, 6]
        deadlock_flag = False
        if is_trend_regime and pre_debate_watchlist > 0 and rm_approved == 0:
            deadlock_flag = True

        funnel_results.append({
            "regime_id": reg_id,
            "regime_name": reg_name,
            "candles": steps_tested,
            "router_passed": router_passed,
            "pre_debate_watchlist": pre_debate_watchlist,
            "watchlist_retest_triggered": watchlist_retest_triggered,
            "retest_passed_router": retest_passed_router,
            "guard_passed": guard_passed,
            "rm_approved": rm_approved,
            "top3_rejections": top3_str,
            "deadlock": deadlock_flag
        })

    return funnel_results


# ==============================================================================
# Part 2: Chaos Fuzzer (10,000+ Random & Adversarial Cases)
# ==============================================================================

async def run_part2_chaos_fuzzer() -> Dict[str, Any]:
    random.seed(42)
    mock_logger = MagicMock()
    mock_llm = MagicMock()
    risk_manager = RiskManager(logger=mock_logger, llm_client=mock_llm)
    sentinel = SentinelAgent(logger=mock_logger)

    total_cases = 10000

    inv_results = {
        1: {"name": "Zero Crash", "tested": 0, "violations": 0, "counterexample": None},
        2: {"name": "Contract Symmetry (Guard <-> RM)", "tested": 0, "violations": 0, "counterexample": None},
        3: {"name": "1R Homogeneity (Dollar Risk <= Hard Cap)", "tested": 0, "violations": 0, "counterexample": None},
        4: {"name": "CLOB Min Notional (>= $101.0)", "tested": 0, "violations": 0, "counterexample": None},
        5: {"name": "PriceDriftGuard Symmetry (> 50% SL drift -> Reject)", "tested": 0, "violations": 0, "counterexample": None},
        6: {"name": "Sentinel Geometry & Monotonicity (SL valid & never worsens)", "tested": 0, "violations": 0, "counterexample": None},
        7: {"name": "TradFi Breadth Immunity (XAUT/PAXG/QQQ preserved on flush)", "tested": 0, "violations": 0, "counterexample": None},
    }

    balances = [50.0, 61.0, 85.0, 150.0, 1000.0, 50000.0]
    symbols = ["BTC-USD", "ETH-USD", "SOL-USD", "HYPE-USD", "XAUT-USD", "QQQ-USD", "ZEC-USD", "LIT-USD"]
    directions = ["LONG", "SHORT"]
    actions = ["ENTER", "REDUCE_SIZE"]
    triggers = ["REGULAR_SCAN", "WATCHLIST_RETEST", "REVERSAL_FLIP"]

    for i in range(total_cases):
        try:
            # ------------------------------------------------------------------
            # Test Slice A: Guard & RiskManager Fuzzing (Invariants 1, 2, 3, 4)
            # ------------------------------------------------------------------
            bal = random.choice(balances)
            sym = random.choice(symbols)
            direction = random.choice(directions)
            action = random.choice(actions)
            trigger = random.choice(triggers)
            conv = random.randint(50, 98)
            qual = random.randint(50, 95)
            px = random.uniform(5.0, 60000.0)
            atr_mode = random.choice(["normal", "near_zero", "none"])

            if atr_mode == "normal":
                atr = px * random.uniform(0.005, 0.03)
            elif atr_mode == "near_zero":
                atr = 0.00001
            else:
                atr = 0.0

            sl_dist = max(atr * random.uniform(0.6, 2.5), px * 0.008)
            tp_dist = sl_dist * random.uniform(1.4, 3.5)
            sl_px = (px - sl_dist) if direction == "LONG" else (px + sl_dist)
            tp_px = (px + tp_dist) if direction == "LONG" else (px - tp_dist)

            vol = 0.0 if random.random() < 0.1 else random.uniform(500, 5000)
            is_inside_bar = (random.random() < 0.15)
            is_retest = (trigger == "WATCHLIST_RETEST")

            strat_prof = StrategyProfile(True, "TREND_FOLLOWING", direction, "Fuzzer Test Setup")
            ceo_prop = {
                "symbol": sym,
                "decision": direction,
                "trade_action": action,
                "conviction": conv,
                "entry_quality": qual,
                "entry_trigger_type": trigger,
                "is_pullback_retest": is_retest,
                "proposed_entry": px,
                "proposed_sl": sl_px,
                "proposed_tp": tp_px
            }

            candle_high = px + (0.1 * atr if is_inside_bar else 0.5 * atr)
            candle_low = px - (0.1 * atr if is_inside_bar else 0.5 * atr)
            mkt = {
                "symbol": sym,
                "price_data": {"current_price": px, "candles_20": [{"open": px, "high": candle_high, "low": candle_low, "close": px, "volume": vol}]},
                "is_pullback_retest": is_retest,
                "entry_trigger_type": trigger,
                "indicators": {
                    "current_price": px,
                    "atr_14": atr,
                    "ema_20": px,
                    "rsi_14": 52.0,
                    "bb_position_pct": 50.0,
                    "low_48h": px * 0.90,
                    "high_48h": px * 1.10,
                    "macro_box_pos_pct": 50.0,
                    "rvol": 0.8,
                    "swing_low_15m": px - sl_dist,
                    "swing_high_15m": px + sl_dist
                },
                "multi_timeframe": {
                    "trend_1h": "BULLISH" if direction == "LONG" else "BEARISH",
                    "trend_4h": "BULLISH" if direction == "LONG" else "BEARISH",
                    "mtf_alignment": "FULL_ALIGNMENT"
                }
            }
            port = {"total_usd": bal, "free_collateral": bal}

            # Invariant 1 check: Zero Crash on Guard evaluate
            inv_results[1]["tested"] += 1
            guard_dec = DeterministicGuard.evaluate(strat_prof, ceo_prop, "BALANCED", risk_manager, market_data=mkt, symbol=sym)

            # Invariant 2 check: Contract Symmetry (Guard <-> RM)
            if is_retest and (action == "REDUCE_SIZE" or guard_dec.trade_action == "REDUCE_SIZE") and guard_dec.is_actionable:
                inv_results[2]["tested"] += 1
                inv_results[1]["tested"] += 1
                verdict = await risk_manager.analyze(guard_dec, port, mkt, effective_profile="BALANCED", macro_regime="TRENDING", strategy_mode="TREND_FOLLOWING")
                if verdict.get("veto_category") == "LOW_CONFIDENCE":
                    inv_results[2]["violations"] += 1
                    if not inv_results[2]["counterexample"]:
                        inv_results[2]["counterexample"] = f"conviction={conv}, action={guard_dec.trade_action}, trigger={trigger}, RM vetoed with LOW_CONFIDENCE"
            elif guard_dec.is_actionable:
                inv_results[1]["tested"] += 1
                verdict = await risk_manager.analyze(guard_dec, port, mkt, effective_profile="BALANCED", macro_regime="TRENDING", strategy_mode="TREND_FOLLOWING")
                if verdict.get("approved"):
                    hard_cap = float(verdict.get("hard_max_risk_usd") or 0.0)
                    planned_risk = float(verdict.get("planned_risk_usd") or verdict.get("approved_risk_usd") or 0.0)
                    notional = float(verdict.get("notional_usd") or 0.0)

                    # Invariant 3 check: 1R Homogeneity
                    inv_results[3]["tested"] += 1
                    if planned_risk > hard_cap * 1.001:
                        inv_results[3]["violations"] += 1
                        if not inv_results[3]["counterexample"]:
                            inv_results[3]["counterexample"] = f"sym={sym}, bal=${bal:.1f}, hard_cap=${hard_cap:.4f}, approved_risk=${planned_risk:.4f} (leak +{(planned_risk-hard_cap)/hard_cap*100:.1f}%)"

                    # Invariant 4 check: CLOB Min Notional
                    inv_results[4]["tested"] += 1
                    if notional < 101.0 - 1e-4:
                        inv_results[4]["violations"] += 1
                        if not inv_results[4]["counterexample"]:
                            inv_results[4]["counterexample"] = f"sym={sym}, bal=${bal:.1f}, approved notional=${notional:.2f} < $101.00"

            # ------------------------------------------------------------------
            # Test Slice B: PriceDriftGuard Symmetry (Invariant 5)
            # ------------------------------------------------------------------
            drift_sym = random.choice(symbols)
            drift_dir = random.choice(directions)
            snap_px = random.uniform(10.0, 5000.0)
            d_sl_dist = snap_px * random.uniform(0.01, 0.04)
            d_tp_dist = d_sl_dist * 2.0
            if drift_dir == "LONG":
                d_sl_px = snap_px - d_sl_dist
                d_tp_px = snap_px + d_tp_dist
                adverse_factor = random.uniform(0.51, 1.80)
                live_px = snap_px - (adverse_factor * d_sl_dist)
            else:
                d_sl_px = snap_px + d_sl_dist
                d_tp_px = snap_px - d_tp_dist
                adverse_factor = random.uniform(0.51, 1.80)
                live_px = snap_px + (adverse_factor * d_sl_dist)

            inv_results[1]["tested"] += 1
            inv_results[5]["tested"] += 1
            is_drift_allowed, _, _, _, drift_msg = DeterministicGuard.evaluate_price_drift(
                drift_sym, drift_dir, snap_px, live_px, d_tp_px, d_sl_px
            )
            if is_drift_allowed:
                inv_results[5]["violations"] += 1
                if not inv_results[5]["counterexample"]:
                    inv_results[5]["counterexample"] = f"dir={drift_dir}, snap={snap_px:.2f}, live={live_px:.2f}, sl={d_sl_px:.2f}, adverse_factor={adverse_factor:.2f}"

            # ------------------------------------------------------------------
            # Test Slice C: Sentinel Geometry & Monotonicity (Invariant 6)
            # ------------------------------------------------------------------
            s_dir = random.choice(directions)
            s_entry = random.uniform(10.0, 2000.0)
            s_atr = s_entry * random.uniform(0.01, 0.03)
            s_sl_dist = s_atr * random.uniform(1.0, 2.5)

            if s_dir == "LONG":
                s_init_sl = s_entry - s_sl_dist
                s_cur_sl = s_entry - s_sl_dist * random.uniform(0.0, 0.95)
                peak_r = random.uniform(0.75, 3.5)
                s_highest = s_entry + peak_r * s_sl_dist
                cur_r = random.uniform(0.05, peak_r)
                s_cur_p = s_entry + cur_r * s_sl_dist
            else:
                s_init_sl = s_entry + s_sl_dist
                s_cur_sl = s_entry + s_sl_dist * random.uniform(0.0, 0.95)
                peak_r = random.uniform(0.75, 3.5)
                s_lowest = s_entry - peak_r * s_sl_dist
                cur_r = random.uniform(0.05, peak_r)
                s_cur_p = s_entry - cur_r * s_sl_dist

            pos = {
                "symbol": "SOL-USD",
                "direction": s_dir,
                "entry_price": s_entry,
                "initial_sl": s_init_sl,
                "sl_price": s_cur_sl,
                "highest_price": s_highest if s_dir == "LONG" else s_entry,
                "lowest_price": s_lowest if s_dir == "SHORT" else s_entry,
                "planned_risk_usd": 1.5,
                "contracts": 10.0,
                "protection_state": "PROTECTED",
                "three_stage_trailing": True
            }
            s_mkt = {"price_data": {"current_price": s_cur_p}}
            s_rules = {"be_activation_r": 1.15, "half_risk_activation_r": 0.75, "trail_activation_r": 1.50}

            inv_results[1]["tested"] += 1
            inv_results[6]["tested"] += 1
            sent_res = await sentinel.analyze(pos, s_mkt, s_rules, s_atr)
            new_sl = sent_res.get("new_sl")
            if new_sl is not None:
                if s_dir == "LONG":
                    if new_sl < s_cur_sl:
                        inv_results[6]["violations"] += 1
                        if not inv_results[6]["counterexample"]:
                            inv_results[6]["counterexample"] = f"LONG monotonicity breached: cur_sl={s_cur_sl:.4f} > new_sl={new_sl:.4f}"
                    if new_sl > s_cur_p * 0.9990 + 1e-6:
                        inv_results[6]["violations"] += 1
                        if not inv_results[6]["counterexample"]:
                            inv_results[6]["counterexample"] = f"LONG geometry breached: new_sl={new_sl:.4f} > cur_p*0.9990 ({s_cur_p*0.9990:.4f})"
                else:
                    if new_sl > s_cur_sl:
                        inv_results[6]["violations"] += 1
                        if not inv_results[6]["counterexample"]:
                            inv_results[6]["counterexample"] = f"SHORT monotonicity breached: cur_sl={s_cur_sl:.4f} < new_sl={new_sl:.4f}"
                    if new_sl < s_cur_p * 1.0010 - 1e-6:
                        inv_results[6]["violations"] += 1
                        if not inv_results[6]["counterexample"]:
                            inv_results[6]["counterexample"] = f"SHORT geometry breached: new_sl={new_sl:.4f} < cur_p*1.0010 ({s_cur_p*1.0010:.4f})"

            # ------------------------------------------------------------------
            # Test Slice D: TradFi Breadth Immunity (Invariant 7)
            # ------------------------------------------------------------------
            if i % 10 == 0:
                inv_results[1]["tested"] += 1
                inv_results[7]["tested"] += 1
                with patch("core.state_store.StateStore.load", return_value={}):
                    with contextlib.redirect_stdout(io.StringIO()):
                        p_inst = TradingPipeline(MagicMock(), MagicMock(), "nado")
                        p_inst._save_pullback_watchlist = MagicMock()
                        p_inst._pullback_watchlist = {
                            "XAUT-USD": {"direction": "LONG"},
                            "PAXG-USD": {"direction": "LONG"},
                            "QQQ-USD": {"direction": "LONG"},
                            "BTC-USD": {"direction": "LONG"},
                            "ETH-USD": {"direction": "LONG"},
                            "SOL-USD": {"direction": "LONG"},
                        }
                        p_inst.purge_watchlist_on_breadth_shift("BEARISH_FLUSH")
                        if "XAUT-USD" not in p_inst._pullback_watchlist or "PAXG-USD" not in p_inst._pullback_watchlist or "QQQ-USD" not in p_inst._pullback_watchlist:
                            inv_results[7]["violations"] += 1
                            if not inv_results[7]["counterexample"]:
                                inv_results[7]["counterexample"] = "TradFi symbol was purged during BEARISH_FLUSH"

        except Exception as exc:
            inv_results[1]["violations"] += 1
            if not inv_results[1]["counterexample"]:
                inv_results[1]["counterexample"] = f"Exception in iteration {i}: {type(exc).__name__}: {str(exc)}"

    return inv_results


# ==============================================================================
# Main Runner & Report Formatter
# ==============================================================================

async def main():
    t_start = time.time()
    print("=" * 80)
    print("🚀 QUANTIX AI — FULL PIPELINE STRESS-TEST & CHAOS FUZZER (OFFLINE)")
    print("=" * 80)
    print("Running Part 1: Funnel Simulation across 6 Market Regimes...")
    part1_results = await run_part1_simulations()

    print("Running Part 2: Chaos Fuzzer (10,000 cases, seed=42)...")
    part2_results = await run_part2_chaos_fuzzer()

    elapsed = time.time() - t_start

    # Print Table 1: Conversion Funnel across 6 Regimes
    print("\n" + "=" * 80)
    print("📊 ТАБЛИЦА 1: ВОРОНКА КОНВЕРСИИ ПО 6 РЫНОЧНЫМ РЕЖИМАМ (ДИАГНОСТИКА ДЕДЛОКОВ)")
    print("=" * 80)
    col_fmt = "{:<3} | {:<32} | {:<5} | {:<6} | {:<8} | {:<7} | {:<6} | {:<6} | {:<7} | {:<30}"
    header = col_fmt.format(
        "ID", "Рыночный режим", "Свеч", "Router", "PreDebate", "Retest", "PassRt", "Guard", "RM_App", "Топ-3 причин отсева"
    )
    print(header)
    print("-" * len(header))

    any_deadlock = False
    for r in part1_results:
        status_suffix = " ⚠️ DEADLOCK" if r["deadlock"] else ""
        if r["deadlock"]:
            any_deadlock = True
        print(col_fmt.format(
            r["regime_id"],
            r["regime_name"][:32],
            r["candles"],
            r["router_passed"],
            r["pre_debate_watchlist"],
            r["watchlist_retest_triggered"],
            r["retest_passed_router"],
            r["guard_passed"],
            f"{r['rm_approved']}{status_suffix}",
            r["top3_rejections"][:30]
        ))

    # Print Table 2: 7 Invariants Matrix
    print("\n" + "=" * 80)
    print("🛡️ ТАБЛИЦА 2: МАТРИЦА 7 ЖЁСТКИХ ИНВАРИАНТОВ В ХАОС-ФАЗЗЕРЕ (10 000 КЕЙСОВ)")
    print("=" * 80)
    inv_col_fmt = "{:<3} | {:<38} | {:<9} | {:<9} | {:<8} | {:<30}"
    inv_header = inv_col_fmt.format("№", "Инвариант", "Проверено", "Нарушений", "Статус", "Минимальный контрпример при FAIL")
    print(inv_header)
    print("-" * len(inv_header))

    for k in sorted(part2_results.keys()):
        inv = part2_results[k]
        status = "FAIL ❌" if inv["violations"] > 0 else "PASS ✅"
        cex = inv["counterexample"] or "None (Clean)"
        print(inv_col_fmt.format(
            k,
            inv["name"][:38],
            inv["tested"],
            inv["violations"],
            status,
            cex[:30]
        ))

    print("\n" + "=" * 80)
    print(f"⏱️ ВРЕМЯ ВЫПОЛНЕНИЯ: {elapsed:.2f} сек. (Лимит: 30.00 сек)")
    print(f"🔬 ВСЕГО ПРОВЕРЕНО ОПЕРАЦИЙ В ФАЗЗЕРЕ: {part2_results[1]['tested']:,}")
    print("=" * 80)

    # Print detailed counterexamples if any
    has_fails = any(inv["violations"] > 0 for inv in part2_results.values())
    if has_fails or any_deadlock:
        print("\n🔍 ДЕТАЛЬНЫЙ АНАЛИЗ ОБНАРУЖЕННЫХ ДЕФЕКТОВ / КОНТРПРИМЕРОВ:")
        for k, inv in part2_results.items():
            if inv["violations"] > 0:
                print(f"  • Инвариант {k} [{inv['name']}]: {inv['violations']} нарушений.")
                print(f"    Полный контрпример: {inv['counterexample']}")


if __name__ == "__main__":
    asyncio.run(main())
