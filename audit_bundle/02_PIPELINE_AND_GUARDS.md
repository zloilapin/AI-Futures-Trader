# БЛОК 02: БОЕВОЙ ПАЙПЛАЙН И ДЕТЕРМИНИРОВАННЫЕ ГАРДЫ V1

## FILE: python/core/pipeline.py

```python
import os
import time
import datetime
import asyncio
import math
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional

from core.utils import get_msk_status, _escape_md
from core.config import config
from core.diagnostics import tracker
from core.strategy_router import StrategyRouter, StrategyProfile
from core.models import FinalTradeDecision, FinalRiskDecision, ExecutionResult
from core.deterministic_guard import DeterministicGuard

from agents.universe_agent import UniverseAgent
from agents.scanner_agent import ScannerAgent
from agents.candle_agent import CandleAgent
from agents.order_book_agent import OrderBookAgent
from agents.oi_funding_agent import OIFundingAgent
from agents.news_agent import NewsAgent
from agents.indicator_agent import IndicatorAgent
from agents.bull_agent import BullAgent
from agents.bear_agent import BearAgent
from agents.ceo_agent import CEOAgent
from agents.sentinel_agent import SentinelAgent
from agents.regime_agent import RegimeAgent
from agents.risk_manager import RiskManager
from agents.telegram_agent import TelegramAgent
from agents.reflector_agent import ReflectorAgent
from agents.memory_manager import MemoryManager
from services.market_data_service import MarketDataService
from services.telegram_service import TelegramService
from core.interfaces import BaseTradingService
from core.logger import TradeLogger
from core.data_quality_guard import DataQualityGuard
from core.llm_client import LLMClient

@dataclass
class AgentRegistry:
    universe: UniverseAgent
    scanner: ScannerAgent
    candle: CandleAgent
    orderbook: OrderBookAgent
    oi_funding: OIFundingAgent
    news: NewsAgent
    indicator: IndicatorAgent
    bull: BullAgent
    bear: BearAgent
    ceo: CEOAgent
    sentinel: SentinelAgent
    regime: RegimeAgent
    risk: RiskManager
    telegram: TelegramAgent
    reflector: ReflectorAgent
    memory: MemoryManager

@dataclass
class ServiceRegistry:
    logger: TradeLogger
    fetcher: MarketDataService
    tg_sender: TelegramService
    trading_service: BaseTradingService

async def safe_reflect(reflector_agent, closed_trade, market_data):
    """Fire-and-forget wrapper for ReflectorAgent.reflect() with error isolation."""
    try:
        await reflector_agent.reflect(closed_trade, market_data)
    except Exception as e:
        print(f"⚠️ [Reflector] Ошибка при пост-мортем анализе: {type(e).__name__}: {e}")

def is_risk_free_position(pos: dict) -> bool:
    """Returns True if position has zero open price risk (BE or trailing stop beyond entry)."""
    if not isinstance(pos, dict):
        return False
    state = str(pos.get("protection_state") or pos.get("state") or "").upper()
    if "PENDING" not in state and any(k in state for k in ("BREAK_EVEN", "TRAILING", "TIME_STOP_BE")):
        return True
    plan = pos.get("partial_tp_plan")
    if isinstance(plan, dict) and plan.get("be_activated"):
        return True
    direction = str(pos.get("direction", pos.get("side", ""))).upper()
    try:
        entry = float(pos.get("entry_price") or 0.0)
        sl = float(pos.get("sl_price") or 0.0)
        if entry > 0 and sl > 0:
            if ("LONG" in direction or "BUY" in direction) and sl >= entry:
                return True
            if ("SHORT" in direction or "SELL" in direction) and sl <= entry:
                return True
    except (ValueError, TypeError):
        pass
    return False


class TradingPipeline:
    def __init__(self, agents: AgentRegistry, services: ServiceRegistry, exchange_name: str):
        self.agents = agents
        self.services = services
        self.exchange_name = exchange_name
        self.data_guard = DataQualityGuard(self.services.logger)
        self._cycle_running = False
        self._fast_radar_cooldowns: Dict[str, float] = {}
        self._pullback_watchlist: Dict[str, Dict[str, Any]] = {}
        self._load_pullback_watchlist()
        self._priority_symbol: Optional[str] = None
        self._priority_direction: Optional[str] = None
        self._effective_profile = getattr(config, "TRADING_PROFILE", "BALANCED")
        self._sentinel_lock = asyncio.Lock()
        self._last_sentinel_sync_ts: float = 0.0
        self._macro_leaders_alignment: Dict[str, str] = {}
        self._last_full_scan_ts: float = 0.0
        self._pullback_context: Dict[str, Dict[str, Any]] = {}
        self._execution_lock = asyncio.Lock()
        self._candidate_semaphore = asyncio.Semaphore(3)

    def _load_pullback_watchlist(self):
        """Loads active unexpired pullback candidates from persistent disk store."""
        try:
            from core.state_store import StateStore
            data = StateStore.load("data/memory/pullback_watchlist.json", default={})
            if isinstance(data, dict):
                now = time.time()
                valid = {
                    k: v for k, v in data.items()
                    if isinstance(v, dict) and float(v.get("expires_at", 0.0) or 0.0) > now
                }
                self._pullback_watchlist = valid
                if len(valid) != len(data):
                    StateStore.save("data/memory/pullback_watchlist.json", self._pullback_watchlist)
        except Exception as e:
            if hasattr(self, "services") and hasattr(self.services, "logger") and self.services.logger:
                self.services.logger.warning(f"[Pipeline] Could not load pullback_watchlist.json: {e}")

    def _save_pullback_watchlist(self):
        """Persists pullback watchlist atomically to disk for UI and restart resilience."""
        try:
            from core.state_store import StateStore
            StateStore.save("data/memory/pullback_watchlist.json", self._pullback_watchlist)
        except Exception as e:
            if hasattr(self, "services") and hasattr(self.services, "logger") and self.services.logger:
                self.services.logger.warning(f"[Pipeline] Could not save pullback_watchlist.json: {e}")

    async def fetch_live_price(self, symbol: str, fallback_price: float = 0.0) -> float:
        """
        Queries the freshest live price from the orderbook mid-price or ticker.
        """
        try:
            if hasattr(self.services, "fetcher") and hasattr(self.services.fetcher, "fetch_order_book"):
                ob = await self.services.fetcher.fetch_order_book(symbol)
                if isinstance(ob, dict):
                    best_bid = float(ob.get("best_bid", 0.0) or 0.0)
                    best_ask = float(ob.get("best_ask", 0.0) or 0.0)
                    if best_bid > 0 and best_ask > 0:
                        return round((best_bid + best_ask) / 2.0, 6)
        except Exception:
            pass

        try:
            if hasattr(self.services, "fetcher") and hasattr(self.services.fetcher, "fetch_all_market_data"):
                fresh_md = await self.services.fetcher.fetch_all_market_data(symbol)
                if isinstance(fresh_md, dict):
                    fresh_px = float(fresh_md.get("price_data", {}).get("current_price", 0.0) or 0.0)
                    if fresh_px > 0:
                        return fresh_px
        except Exception:
            pass

        return float(fallback_price)

    @staticmethod
    def evaluate_price_drift(
        symbol: str,
        direction: str,
        snapshot_price: float,
        live_price: float,
        tp_price: float,
        sl_price: float
    ) -> Tuple[bool, float, float, float, str]:
        """
        Execution Price Drift Guard & SL/TP Re-anchoring (delegates to DeterministicGuard).
        """
        return DeterministicGuard.evaluate_price_drift(
            symbol=symbol,
            direction=direction,
            snapshot_price=snapshot_price,
            live_price=live_price,
            tp_price=tp_price,
            sl_price=sl_price
        )

    def _build_deterministic_debate_theses(
        self,
        symbol: str,
        strategy_mode: str,
        direction_bias: str,
        reports: List[Dict[str, Any]],
        key_levels: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        FAST_DEBATE_BYPASS / Predator shortcut:
        Bypasses LLM text essays for Bull/Bear, building compact deterministic theses
        from subordinate analyst reports in 0ms.
        """
        target_dir = str(direction_bias).upper()
        rep_map = {r.get("agent_name", ""): r for r in reports if isinstance(r, dict)}
        ind_r = rep_map.get("Indicator_Agent", {})
        cnd_r = rep_map.get("Candle_Agent", {})
        ob_r = rep_map.get("Order_Book_Agent", {})
        oi_r = rep_map.get("OI_Funding_Agent", {})

        curr_px = float(key_levels.get("current_price", 0.0) or 0.0)
        ema_20 = float(key_levels.get("ema_20", curr_px) or curr_px)
        bb_upper = float(key_levels.get("bb_upper", curr_px * 1.02) or (curr_px * 1.02))
        bb_lower = float(key_levels.get("bb_lower", curr_px * 0.98) or (curr_px * 0.98))
        atr_14 = float(key_levels.get("atr_14", curr_px * 0.015) or (curr_px * 0.015))

        if target_dir == "SHORT":
            bear_args = [
                f"Overbought extreme / upper band rejection: {ind_r.get('reasoning', 'BB upper band retested')}",
                f"Candle pattern exhaustion: {cnd_r.get('reasoning', 'Rejection wick on highs')}",
                f"Order book wall resistance: {ob_r.get('reasoning', 'Ask pressure absorbs bids')}",
                f"Derivatives trap: {oi_r.get('reasoning', 'Longs overcrowded at resistance')}"
            ]
            bull_args = [
                "Momentum reaching exhaustion at resistance band.",
                "Lack of aggressive buy volume to sustain breakout.",
                "High probability of mean reversion toward 20 EMA."
            ]
            bear_verdict = {
                "status": "OK",
                "is_fallback": False,
                "thesis_score": 9,
                "bearish_arguments": bear_args,
                "potential_target": ema_20 if ema_20 > 0 else (curr_px - 2 * atr_14),
                "invalidation_level": bb_upper if bb_upper > curr_px else (curr_px + 1.5 * atr_14),
                "summary": f"Deterministic Bear Thesis: High-probability {strategy_mode} SHORT. Exhaustion at upper band, mean reversion target {ema_20:.2f}."
            }
            bull_verdict = {
                "status": "OK",
                "is_fallback": False,
                "thesis_score": 2,
                "bullish_arguments": bull_args,
                "potential_target": bb_upper,
                "invalidation_level": ema_20,
                "summary": "Deterministic Bull Thesis: Momentum exhausted into resistance. Counter-trend risks elevated."
            }
        else:
            bull_args = [
                f"Oversold extreme / lower band bounce: {ind_r.get('reasoning', 'BB lower band panic exhaustion')}",
                f"Candle pattern absorption: {cnd_r.get('reasoning', 'Lower rejection wick / seller exhaustion')}",
                f"Order book bid absorption: {ob_r.get('reasoning', 'Bid wall supporting price')}",
                f"Derivatives trap: {oi_r.get('reasoning', 'Shorts trapped on panic lows')}"
            ]
            bear_args = [
                "Downtrend momentum exhausted at lower Bollinger boundary.",
                "Panic sellers absorbed by institutional bid liquidity.",
                "High probability of mean reversion relief bounce toward 20 EMA."
            ]
            bull_verdict = {
                "status": "OK",
                "is_fallback": False,
                "thesis_score": 9,
                "bullish_arguments": bull_args,
                "potential_target": ema_20 if ema_20 > 0 else (curr_px + 2 * atr_14),
                "invalidation_level": bb_lower if bb_lower < curr_px else (curr_px - 1.5 * atr_14),
                "summary": f"Deterministic Bull Thesis: High-probability {strategy_mode} LONG. Seller exhaustion at lower band, mean reversion target {ema_20:.2f}."
            }
            bear_verdict = {
                "status": "OK",
                "is_fallback": False,
                "thesis_score": 2,
                "bearish_arguments": bear_args,
                "potential_target": bb_lower,
                "invalidation_level": ema_20,
                "summary": "Deterministic Bear Thesis: Heavy oversold conditions and liquidity sweep limit downside."
            }
        return bull_verdict, bear_verdict

    def apply_pipeline_guards_and_sync(
        self,
        strategy_profile: StrategyProfile,
        ceo_verdict: Dict[str, Any],
        profile: str,
        symbol: str = "",
        market_data: Optional[Dict[str, Any]] = None,
        analyst_reports: Optional[Any] = None
    ) -> FinalTradeDecision:
        """
        Deterministic Guard:
        Enforces Strategy Direction Guards, Volatility Momentum pullback override,
        funding rate protection, analyst quorum validation, and conviction threshold validation.
        Produces an immutable FinalTradeDecision (which also unpacks as a 4-tuple
        (decision, conviction, trade_action, min_conv) for backward compatibility).
        """
        return DeterministicGuard.evaluate(
            strategy_profile=strategy_profile,
            ceo_proposal=ceo_verdict,
            profile=profile,
            risk_manager=self.agents.risk,
            market_data=market_data,
            symbol=symbol,
            logger=self.services.logger,
            analyst_reports=analyst_reports
        )

    def can_apply_profile_uplift(
        self,
        symbol: str,
        candidate_direction: str,
        macro_leaders_state: Dict[str, str],
        macro_regime: str = "",
    ) -> Tuple[bool, str]:
        """
        Проверяет, не идет ли Asset Profile Uplift альткоина вразрез с трендом BTC/ETH,
        и блокирует Uplift до AGGRESSIVE в режиме боковика (RANGE_CHOPPY).
        macro_leaders_state: {"BTC": "BEARISH" | "BULLISH" | "MIXED", "ETH": ...}
        """
        from core.config import config
        if getattr(config, "ANTI_BOT_MODE", False) is True:
            return True, "Anti-Bot Predator Mode: bypass macro leader opposition"

        if macro_regime == "RANGE_CHOPPY":
            return False, "Макро-режим RANGE_CHOPPY (флэт): Uplift до AGGRESSIVE заблокирован"

        base_sym = symbol.split("-")[0].upper()
        # Исключение для самих лидеров и некоррелированного золота
        if base_sym in ("BTC", "ETH", "XAUT", "PAXG"):
            return True, "Leader or non-correlated asset"

        direction = candidate_direction.upper()
        btc_bias = macro_leaders_state.get("BTC", "MIXED").upper()
        eth_bias = macro_leaders_state.get("ETH", "MIXED").upper()

        if direction == "LONG" and ("BEARISH" in (btc_bias, eth_bias)):
            opposing = [k for k, v in (("BTC", btc_bias), ("ETH", eth_bias)) if v == "BEARISH"]
            return False, f"Поводыри ({', '.join(opposing)}) в медвежьем тренде"

        if direction == "SHORT" and ("BULLISH" in (btc_bias, eth_bias)):
            opposing = [k for k, v in (("BTC", btc_bias), ("ETH", eth_bias)) if v == "BULLISH"]
            return False, f"Поводыри ({', '.join(opposing)}) в бычьем тренде"

        return True, "Macro leaders aligned or neutral"

    @staticmethod
    def _clean_mtf_for_llm(mtf: Dict[str, Any]) -> Dict[str, Any]:
        """Strips heavy candle arrays (candles_20) from MTF context to save ~1,500 prompt tokens per LLM call."""
        if not isinstance(mtf, dict):
            return {}
        clean = {
            "trend_15m": mtf.get("trend_15m", "NEUTRAL"),
            "trend_1h": mtf.get("trend_1h", "NEUTRAL"),
            "trend_4h": mtf.get("trend_4h", "NEUTRAL"),
            "mtf_alignment": mtf.get("mtf_alignment", "MIXED_CHOP")
        }
        for tf_key in ["tf_15m", "tf_1h", "tf_4h"]:
            tf = mtf.get(tf_key)
            if isinstance(tf, dict):
                clean[tf_key] = {k: v for k, v in tf.items() if k != "candles_20"}
        return clean

    async def evaluate_candidate(
        self,
        symbol: str,
        cycle_number: int = 1,
        detected_regime: str = "RANGE_CHOPPY",
        profile: str = "BALANCED",
        macro_cache: Optional[Dict[str, Any]] = None,
        portfolio_data: Optional[Dict[str, Any]] = None,
        tracker: Optional[Any] = None,
        scan_summaries: Optional[List[Dict[str, Any]]] = None,
        retest_symbol: Optional[str] = None,
        retest_direction: Optional[str] = None,
        targeted_symbol: Optional[str] = None,
        candidate_sem: Optional[asyncio.Semaphore] = None
    ) -> bool:
        """
        Evaluates a single candidate asset through Stages 2-7.
        Executes concurrently under candidate_sem with atomic execution lock in Stage 5.
        """
        if macro_cache is None:
            macro_cache = {}
        if portfolio_data is None:
            portfolio_data = await self.services.trading_service.get_portfolio_summary()
        if scan_summaries is None:
            scan_summaries = []
        if tracker is None:
            class _DummyTracker:
                def record_scan(self): pass
                def record_rejection(self, *a, **k): pass
                def record_trade(self): pass
                def record_execution_failed(self): pass
            tracker = _DummyTracker()
        if candidate_sem is None:
            candidate_sem = getattr(self, "_candidate_semaphore", None) or asyncio.Semaphore(3)

        async with candidate_sem:
            is_retest = bool(retest_symbol and symbol == retest_symbol)
            retest_failure_logged = False

            def log_retest_failure(reason: str):
                nonlocal retest_failure_logged
                if is_retest and not retest_failure_logged:
                    retest_failure_logged = True
                    msg = f"[PullbackWatchlist] 🛑 Retest failed for {symbol} ({retest_direction or 'RETEST'}): {reason}"
                    self.services.logger.warning(msg)
                    print(f"🛑 [Pullback Watchlist Retest Failed] {symbol}: {reason}")

            # Risk-Free Slot Check: allow up to 4 total if 1+ in BE, but never more than 3 with active risk
            cur_pos_dict = self.services.trading_service.active_positions
            cur_pos_list = list(cur_pos_dict.values()) if isinstance(cur_pos_dict, dict) else (cur_pos_dict or [])
            cur_risk_pos = [p for p in cur_pos_list if not is_risk_free_position(p)]
            cur_be_pos = [p for p in cur_pos_list if is_risk_free_position(p)]
            cur_max_risk = getattr(config, "MAX_CONCURRENT_POSITIONS", 3)
            cur_max_total = getattr(config, "MAX_ACCOUNT_POSITIONS", 4) if len(cur_be_pos) > 0 else cur_max_risk

            if len(cur_pos_list) >= cur_max_total or len(cur_risk_pos) >= cur_max_risk:
                msg = f"⏸️ Достигнут лимит позиций ({len(cur_pos_list)}/{cur_max_total}, с риском: {len(cur_risk_pos)}/{cur_max_risk}). Пропуск новых активов."
                print(msg)
                self.services.logger.info(f"[System_Core] {msg}")
                log_retest_failure(msg)
                return False

            try:
                candidate_id = f"{symbol}:c{cycle_number}_{int(time.time() * 1000)}"

                # BLOCK 05: Pre-Analysis Same-Symbol Active Check
                sym_clean = symbol.upper().replace('/', '-')
                sym_base = sym_clean.split('-')[0].strip()
                active_symbols = set()
                cur_active_bases = set()
                for pos_k, p in (cur_pos_dict.items() if isinstance(cur_pos_dict, dict) else []):
                    p_sym = str(p.get("symbol") or pos_k or "").upper().replace('/', '-') if isinstance(p, dict) else str(pos_k).upper().replace('/', '-')
                    if p_sym:
                        active_symbols.add(p_sym)
                        cur_active_bases.add(p_sym.split('-')[0].strip())
                if sym_clean in active_symbols or sym_base in cur_active_bases:
                    msg = f"🛡️ Позиция по активу {symbol} (база {sym_base}) уже открыта. Пропуск дублирующего анализа."
                    print(msg)
                    self.services.logger.info(f"[System_Core] 🛡️ SAME_SYMBOL_ACTIVE_VETO: {msg}")
                    if hasattr(tracker, "record_rejection"):
                        try:
                            tracker.record_rejection("SAME_SYMBOL_ACTIVE_VETO")
                        except Exception:
                            pass
                    self._record_candidate_snapshot(
                        candidate_id=candidate_id,
                        symbol=symbol,
                        cycle_number=cycle_number,
                        macro_regime=detected_regime if 'detected_regime' in locals() else "UNKNOWN",
                        profile=profile if 'profile' in locals() else "BALANCED",
                        stage="PRE_ANALYSIS_GUARD",
                        final_action="REJECTED",
                        rejection_tag="SAME_SYMBOL_ACTIVE_VETO",
                        rejection_reason=msg
                    )
                    log_retest_failure(f"SAME_SYMBOL_ACTIVE_VETO: {msg}")
                    return False

                print(f"\n🔍 ПОЛНЫЙ АНАЛИЗ (15m, 1H, 4H) NADO DEX: {symbol}" + (" [PULLBACK_RETEST]" if is_retest else ""))
                tracker.record_scan()

                # СТАДИЯ 2: СБОР ДАННЫХ И ПРОВЕРКА СТАТУСА
                self.services.logger.info(f"[Stage 2] Сбор мульти-таймфреймовых данных (15m, 1H, 4H) для {symbol}...")
                try:
                    if symbol in macro_cache and (time.time() - float(macro_cache[symbol].get("price_data", {}).get("timestamp", 0) or 0) < 45):
                        market_data = macro_cache[symbol]
                    else:
                        market_data = await self.services.fetcher.fetch_all_market_data(symbol)

                    # Inject Nado native market limits
                    limits = await self.services.trading_service.get_market_limits(symbol)
                    if "derivatives_data" not in market_data:
                        market_data["derivatives_data"] = {}
                    market_data["derivatives_data"]["strict_metadata"] = True
                    if "size_increment" in limits:
                        market_data["derivatives_data"]["size_increment"] = limits["size_increment"]
                    if "min_notional" in limits and limits["min_notional"] > 0:
                        market_data["derivatives_data"]["min_notional"] = limits["min_notional"]
                    if "min_size" in limits:
                        market_data["derivatives_data"]["min_size"] = limits["min_size"]
                    if "price_increment" in limits and limits["price_increment"] > 0:
                        market_data["derivatives_data"]["price_increment"] = limits["price_increment"]

                    if is_retest:
                        market_data["is_pullback_retest"] = True
                        market_data["entry_trigger_type"] = "WATCHLIST_RETEST"
                        pb_ctx = getattr(self, "_pullback_context", {}).get(symbol, {})
                        if pb_ctx:
                            market_data["invalidation_price"] = pb_ctx.get("invalidation_price", 0.0)
                            market_data["target_pullback_price"] = pb_ctx.get("target_pullback_price", 0.0)
                            market_data["signal_price"] = pb_ctx.get("signal_price", 0.0)
                            market_data["watchlist_metadata"] = {
                                "signal_price": pb_ctx.get("signal_price", 0.0),
                                "target_entry_price": pb_ctx.get("target_pullback_price", 0.0),
                                "invalidation_price": pb_ctx.get("invalidation_price", 0.0),
                                "htf_direction": pb_ctx.get("direction", retest_direction),
                            }
                        if retest_direction:
                            market_data["pullback_retest_direction"] = retest_direction
                            market_data["retest_direction"] = retest_direction
                    else:
                        market_data["entry_trigger_type"] = "REGULAR_SCAN"

                except Exception as e:
                    print(f"❌ Ошибка загрузки данных для {symbol}: {e}. Пропускаем.")
                    scan_summaries.append({"symbol": symbol, "status": "⏭ Пропуск", "reason": str(e)})
                    tracker.record_rejection("FETCH_ERROR")
                    log_retest_failure(f"FetchError: {e}")
                    return False

                # 2.1 DATA QUALITY GUARD (Strict Deterministic VETO)
                try:
                    is_valid, dq_reason = self.data_guard.validate(symbol, market_data)
                except Exception as e:
                    is_valid, dq_reason = False, f"DATA_GUARD_EXCEPTION: {e}"

                if not is_valid:
                    print(f"🛑 Data Quality Guard забраковал данные {symbol}. Причина: {dq_reason}")
                    self.services.logger.warning(f"[System_Core] DATA QUALITY VETO | {symbol} | {dq_reason}")
                    scan_summaries.append({"symbol": symbol, "status": "⛔ DATA INVALID", "reason": dq_reason})
                    tracker.record_rejection("DATA_INVALID")
                    self._record_candidate_snapshot(
                        candidate_id=candidate_id,
                        symbol=symbol,
                        cycle_number=cycle_number,
                        macro_regime=detected_regime,
                        profile=profile,
                        stage="DATA_GUARD",
                        final_action="REJECTED",
                        rejection_tag="DATA_INVALID",
                        rejection_reason=dq_reason,
                        market_data=market_data
                    )
                    log_retest_failure(f"DataQualityGuard: {dq_reason}")
                    return False

                current_price = market_data.get("price_data", {}).get("current_price", 0)

                # 2.5 Scanner Agent (ATR Volatility & Spread Guard)
                self.services.logger.info(f"[Stage 2.5] Scanner Agent проверяет ATR волатильность и спред для {symbol}...")
                scan_result = await self.agents.scanner.analyze(market_data)

                scanner_blocked = not scan_result.get("proceed", True)
                scanner_reason = scan_result.get('reasoning', 'Неизвестная причина')
                if scanner_blocked:
                    print(f"🛑 Scanner Agent пропустил {symbol}. Причина: {scanner_reason}")
                    self.services.logger.info(f"[System_Core] Пропуск {symbol}. Причина: {scanner_reason}")
                    scan_summaries.append({"symbol": symbol, "status": "⛔ СКАН ЗАБЛОКИРОВАН", "reason": scanner_reason})
                    tracker.record_rejection(scan_result.get('status', 'SCANNER_BLOCKED'))
                    self._record_candidate_snapshot(
                        candidate_id=candidate_id,
                        symbol=symbol,
                        cycle_number=cycle_number,
                        macro_regime=detected_regime,
                        profile=profile,
                        stage="SCANNER",
                        final_action="REJECTED",
                        rejection_tag=scan_result.get('status', 'SCANNER_BLOCKED'),
                        rejection_reason=scanner_reason,
                        market_data=market_data
                    )
                    log_retest_failure(f"ScannerAgent: {scanner_reason}")
                    return False

                # СТАДИЯ 3: СИНДИКАТ АНАЛИТИКОВ
                self.services.logger.info(f"[Stage 3] Запуск синдиката аналитиков для {symbol} (Concurrent)...")
                analyst_list = [self.agents.candle, self.agents.orderbook, self.agents.oi_funding, self.agents.news, self.agents.indicator]

                # QW Concurrency: Запуск аналитиков параллельно
                reports = await asyncio.gather(*[agent.analyze(market_data) for agent in analyst_list], return_exceptions=True)

                # Tag each report with agent_name for the deterministic CEO voting engine
                valid_reports = []
                has_critical_error = False

                for agent, report in zip(analyst_list, reports):
                    if isinstance(report, Exception):
                        self.services.logger.error(f"[Stage 3] Ошибка агента {agent.name}: {report}")
                        continue

                    if isinstance(report, dict):
                        if report.get("signal") == "ERROR":
                            self.services.logger.error(f"[Stage 3] Агент {agent.name} вернул статус ERROR. Данные недоступны.")
                            log_retest_failure(f"AnalystSyndicate: Agent {agent.name} returned ERROR")
                            return False
                        report["agent_name"] = agent.name
                        valid_reports.append(report)
                    else:
                        self.services.logger.error(f"[Stage 3] Агент {agent.name} вернул некорректный ответ.")
                        log_retest_failure(f"AnalystSyndicate: Agent {agent.name} returned invalid format")
                        return False

                if len(valid_reports) < 3:
                    has_critical_error = True

                if has_critical_error:
                    msg = f"🛑 Пропуск {symbol}. Причина: Слишком много ошибок агентов (успешно только {len(valid_reports)}/5)."
                    print(msg)
                    self.services.logger.info(f"[System_Core] {msg}")
                    scan_summaries.append({
                        "symbol": symbol,
                        "decision": "HOLD",
                        "conviction": 0,
                        "scanner_status": "✅ OK" if not scanner_blocked else "⚠️ ЗАБЛОКИРОВАН СКАНЕРОМ",
                        "scanner_reason": None if not scanner_blocked else scanner_reason,
                        "risk_approved": False,
                        "risk_reason": f"Fallback: недостаточно успешных аналитиков ({len(valid_reports)}/5)",
                        "ceo_reasoning": "Bypassed (Too many agent errors)",
                        "status": "🛑 ОШИБКА АГЕНТОВ"
                    })
                    tracker.record_rejection("AGENT_ERROR")
                    self._record_candidate_snapshot(
                        candidate_id=candidate_id,
                        symbol=symbol,
                        cycle_number=cycle_number,
                        macro_regime=detected_regime,
                        profile=profile,
                        stage="ANALYST_QUORUM",
                        final_action="REJECTED",
                        rejection_tag="AGENT_ERROR",
                        rejection_reason=f"Insufficient valid analysts ({len(valid_reports)}/5)",
                        analyst_reports=valid_reports,
                        market_data=market_data
                    )
                    log_retest_failure(f"AnalystSyndicate: Insufficient valid analysts ({len(valid_reports)}/5)")
                    return False

                # --- STRATEGY ROUTER ---
                strategy_profile = StrategyRouter.evaluate(
                    symbol, market_data, valid_reports, macro_cache,
                    detected_regime=detected_regime, profile=profile
                )
                has_directional_signal = strategy_profile.has_directional_signal
                strategy_mode = strategy_profile.strategy_mode
                
                if has_directional_signal:
                    self.services.logger.info(f"[System_Core] Strategy Router: {symbol} допущен ({strategy_profile.reasoning})")

                    # Pre-Debate Same-Symbol Active Gate (Save 100% LLM tokens if position already open)
                    active_positions = getattr(self.services.trading_service, "active_positions", {})
                    sym_clean = symbol.upper().replace('/', '-')
                    sym_base = sym_clean.split('-')[0].strip()
                    if isinstance(active_positions, dict):
                        for pos_k, p in active_positions.items():
                            p_sym = str(p.get("symbol") or pos_k or "").upper().replace('/', '-') if isinstance(p, dict) else str(pos_k).upper().replace('/', '-')
                            p_base = p_sym.split('-')[0].strip() if p_sym else ""
                            if sym_clean == p_sym or sym_base == p_base:
                                msg = f"⏸️ Пропуск {symbol}. Позиция по активу {sym_base} уже активна в портфеле. Дебаты LLM пропущены (экономия токенов 100%)."
                                print(msg)
                                self.services.logger.info(f"[System_Core] {msg}")
                                if hasattr(tracker, "record_rejection"):
                                    try:
                                        tracker.record_rejection("SAME_SYMBOL_ACTIVE_VETO")
                                    except Exception:
                                        pass
                                self._record_candidate_snapshot(
                                    candidate_id=candidate_id,
                                    symbol=symbol,
                                    cycle_number=cycle_number,
                                    macro_regime=detected_regime,
                                    profile=profile,
                                    stage="SAME_SYMBOL_ACTIVE_GATE",
                                    final_action="REJECTED",
                                    rejection_tag="SAME_SYMBOL_ACTIVE_VETO",
                                    rejection_reason=f"Position for {symbol} ({sym_base}) already open in active_positions",
                                    strategy_profile=strategy_profile,
                                    analyst_reports=valid_reports,
                                    market_data=market_data
                                )
                                log_retest_failure(f"Already active in positions: {sym_base}")
                                return False

                    # Pre-Debate Directional Cluster Cap Gate (Save 100% LLM tokens when direction slot is full)
                    active_positions = getattr(self.services.trading_service, "active_positions", {})
                    target_dir = str(strategy_profile.direction_bias).upper()
                    if target_dir in ["LONG", "SHORT"] and isinstance(active_positions, dict):
                        seen_bases = set()
                        same_dir_open = 0
                        same_dir_risk = 0
                        for pos_k, p in active_positions.items():
                            if isinstance(p, dict):
                                sym_raw = str(p.get("symbol") or pos_k or "").upper().replace('/', '-')
                                base_ticker = sym_raw.split('-')[0].strip() if sym_raw else ""
                                p_id = p.get("product_id")
                                dedup_key = f"{base_ticker}:{p_id}" if (base_ticker and p_id is not None) else (base_ticker or str(pos_k))

                                if dedup_key in seen_bases:
                                    continue
                                seen_bases.add(dedup_key)

                                p_dir = str(p.get("direction", p.get("side", ""))).upper()
                                if (target_dir == "LONG" and ("LONG" in p_dir or "BUY" in p_dir)) or \
                                   (target_dir == "SHORT" and ("SHORT" in p_dir or "SELL" in p_dir)):
                                    same_dir_open += 1
                                    if not is_risk_free_position(p):
                                        same_dir_risk += 1

                        # INVARIANT 2: Stateful Directional Slot Quarantine on Stop-Out
                        # Single stopout (<= -0.35R) reduces cap from 2 to 1 for 90m (5400s).
                        # Double stopout within rolling 180m freezes direction (cap=0) for 120m (7200s).
                        from core.directional_quarantine import directional_quarantine
                        effective_dir_risk, q_reason = directional_quarantine.get_effective_directional_cap(target_dir, base_cap=2)
                        effective_dir_total = (effective_dir_risk + 1) if (effective_dir_risk > 0 and same_dir_open > same_dir_risk) else effective_dir_risk

                        if effective_dir_risk == 0 or same_dir_open >= effective_dir_total or same_dir_risk >= effective_dir_risk:
                            msg = (
                                f"⏸️ Пропуск {symbol}. Лимит однонаправленных позиций ({same_dir_open}/{effective_dir_total} {target_dir}, "
                                f"с риском: {same_dir_risk}/{effective_dir_risk}) исчерпан ({q_reason}). Дебаты LLM пропущены (экономия токенов 100%)."
                            )
                            print(msg)
                            self.services.logger.info(f"[System_Core] {msg}")

                            scanner_status = "⚠️ ЗАБЛОКИРОВАН СКАНЕРОМ" if scanner_blocked else "✅ OK"
                            scan_summaries.append({
                                "symbol": symbol,
                                "decision": "HOLD",
                                "conviction": 0,
                                "scanner_status": scanner_status,
                                "scanner_reason": scanner_reason if scanner_blocked else None,
                                "risk_approved": False,
                                "risk_reason": f"Pre-Debate Gate: {q_reason} ({same_dir_open}/{effective_dir_total} {target_dir})",
                                "ceo_reasoning": "Bypassed (Pre-Debate Cluster Cap / Directional Quarantine)",
                                "status": "⏸️ ЛИМИТ ПОЗИЦИЙ"
                            })
                            tracker.record_rejection("DIRECTIONAL_CLUSTER_CAP")
                            self._record_candidate_snapshot(
                                candidate_id=candidate_id,
                                symbol=symbol,
                                cycle_number=cycle_number,
                                macro_regime=detected_regime,
                                profile=profile,
                                stage="DIRECTIONAL_CLUSTER_GATE",
                                final_action="REJECTED",
                                rejection_tag="DIRECTIONAL_CLUSTER_CAP",
                                rejection_reason=f"Pre-Debate Gate: {q_reason} ({same_dir_open}/{effective_dir_total} active {target_dir} positions open)",
                                strategy_profile=strategy_profile,
                                analyst_reports=valid_reports,
                                market_data=market_data
                            )
                            log_retest_failure(f"DirectionalClusterCap: {q_reason} ({same_dir_open}/{effective_dir_total} {target_dir})")
                            return False

                if not has_directional_signal:
                    msg = f"⏸️ Пропуск {symbol}. Причина: {strategy_profile.reasoning} Экономим токены."
                    print(msg)
                    self.services.logger.info(f"[System_Core] {msg}")

                    scanner_status = "⚠️ ЗАБЛОКИРОВАН СКАНЕРОМ" if scanner_blocked else "✅ OK"
                    is_anti_chase = (strategy_profile.strategy_mode == "ANTI_CHASE_REENTRY_VETO")
                    is_macro_box = strategy_profile.strategy_mode in ["MACRO_BOX_FLOOR_VETO", "MACRO_BOX_CEILING_VETO"]
                    is_pullback_route = is_anti_chase or is_macro_box or ("WAIT_FOR_PULLBACK" in str(strategy_profile.reasoning))
                    target_pb_dir = str(strategy_profile.direction_bias or "").upper()

                    if (
                        is_pullback_route
                        and target_pb_dir in ["LONG", "SHORT"]
                        and not getattr(config, "ANTI_BOT_MODE", False)
                        and not is_retest
                    ):
                        self.register_pullback_candidate(
                            symbol=symbol,
                            decision=target_pb_dir,
                            current_price=current_price,
                            directional_conf=75,
                            conviction=75,
                            strategy_mode="TREND_FOLLOWING",
                            market_data=market_data,
                            ceo_verdict={"reasoning": strategy_profile.reasoning},
                            strategy_profile=strategy_profile,
                            reason=strategy_profile.reasoning
                        )

                    status_text = "⏳ ОЖИДАНИЕ ОТКАТА" if is_pullback_route else "⏸️ НЕТ СИГНАЛА"
                    rejection_tag = strategy_profile.strategy_mode if is_pullback_route else "NO_SIGNAL"
                    risk_reason = f"Pre-CEO Filter: {strategy_profile.reasoning}" if is_pullback_route else "Pre-CEO Filter: нет направленного консенсуса аналитиков (боковик)"

                    scan_summaries.append({
                        "symbol": symbol,
                        "decision": "HOLD",
                        "conviction": 0,
                        "scanner_status": scanner_status,
                        "scanner_reason": scanner_reason if scanner_blocked else None,
                        "risk_approved": False,
                        "risk_reason": risk_reason,
                        "ceo_reasoning": strategy_profile.reasoning,
                        "status": status_text
                    })
                    tracker.record_rejection(rejection_tag)
                    self._record_candidate_snapshot(
                        candidate_id=candidate_id,
                        symbol=symbol,
                        cycle_number=cycle_number,
                        macro_regime=detected_regime,
                        profile=profile,
                        stage="STRATEGY_ROUTER",
                        final_action="REJECTED",
                        rejection_tag=rejection_tag,
                        rejection_reason=strategy_profile.reasoning,
                        strategy_profile=strategy_profile,
                        analyst_reports=valid_reports,
                        market_data=market_data
                    )
                    log_retest_failure(f"StrategyRouter: {strategy_profile.reasoning}")
                    return False

                # PRE-DEBATE RISK VIABILITY CHECK (Saves ~40k tokens/cycle if trade mathematically cannot pass Risk Manager)
                is_viable = True
                viability_reason = "OK"
                try:
                    if hasattr(self.agents.risk, "is_pre_debate_viable"):
                        pre_check = self.agents.risk.is_pre_debate_viable(portfolio_data, profile_name=profile)
                        if isinstance(pre_check, tuple) and len(pre_check) == 2:
                            is_viable, viability_reason = pre_check
                except Exception as ve:
                    self.services.logger.warning(f"[Pre-Debate Gate] Safe fallback on viability check: {ve}")
                    is_viable, viability_reason = True, "OK"

                if not is_viable:
                    self.services.logger.warning(
                        f"[Pre-Debate Gate] 🛑 Bypassing Stage 4 debates on {symbol}: {viability_reason} Preserving LLM tokens."
                    )
                    self._record_candidate_snapshot(
                        candidate_id=candidate_id,
                        symbol=symbol,
                        cycle_number=cycle_number,
                        macro_regime=detected_regime,
                        profile=profile,
                        stage="PRE_DEBATE_RISK_GATE",
                        final_action="REJECTED",
                        rejection_tag="PRE_RISK_SUPPRESSION",
                        rejection_reason=viability_reason,
                        strategy_profile=strategy_profile,
                        analyst_reports=valid_reports,
                        market_data=market_data
                    )
                    log_retest_failure(f"PreDebateRiskViability: {viability_reason}")
                    return False

                # Candle-Debate Deduplication Gate
                # If this symbol was already debated and resulted in HOLD during the current 15m candle bucket,
                # do NOT re-run Bull/Bear/CEO debate until the candle closes!
                current_candle_bucket = int(time.time() // 900)
                if not hasattr(self, "_candle_debate_history") or self._candle_debate_history is None:
                    self._candle_debate_history = {}
                last_debate = self._candle_debate_history.get(symbol)
                is_targeted = (targeted_symbol is not None and symbol == targeted_symbol)
                if last_debate and last_debate[0] == current_candle_bucket and last_debate[1] == "HOLD" and not is_retest and not is_targeted:
                    msg = f"⏸️ [Candle Debate Lock] {symbol} уже получил вердикт HOLD в текущей 15m свече (bucket {current_candle_bucket}). Дебаты пропущены (экономия токенов 100%)."
                    print(msg)
                    self.services.logger.info(f"[Stage 4] {msg}")
                    log_retest_failure("CandleDebateLock: HOLD in current 15m candle")
                    return False

                # PRE-DEBATE PULLBACK GATE (Saves 70-80% LLM tokens)
                # If trend & structure are confirmed by StrategyRouter, but price is detached from 20 EMA (> 0.5 * ATR_15m),
                # do not launch Stage 4 Bull/Bear/CEO debates!
                # Route candidate directly to PullbackWatchlist for free (0 tokens).
                # Debates will be invoked only when price enters the value zone (20 EMA ± 0.25 * ATR_15m).
                indicators_dict = market_data.get("indicators", {}) or {}
                price_data_dict = market_data.get("price_data", {}) or {}
                curr_px = float(price_data_dict.get("current_price") or indicators_dict.get("current_price") or current_price or 0.0)
                ema_20_gate = float(indicators_dict.get("ema_20") or indicators_dict.get("ema_20_15m") or 0.0)
                atr_14_gate = float(indicators_dict.get("atr_14") or indicators_dict.get("atr_15m") or 0.0)
                target_dir_gate = str(strategy_profile.direction_bias or "").upper()
                is_anti_bot_gate = bool(getattr(config, "ANTI_BOT_MODE", False) or strategy_mode == "MEAN_REVERSION")

                if (
                    not is_retest
                    and not is_anti_bot_gate
                    and target_dir_gate in ["LONG", "SHORT"]
                    and ema_20_gate > 0
                    and atr_14_gate > 0
                ):
                    extension_threshold = 0.50 * atr_14_gate
                    is_extended = False
                    if target_dir_gate == "LONG" and (curr_px - ema_20_gate) > extension_threshold:
                        is_extended = True
                    elif target_dir_gate == "SHORT" and (ema_20_gate - curr_px) > extension_threshold:
                        is_extended = True

                    if is_extended:
                        dist_to_ema = abs(curr_px - ema_20_gate)
                        gate_reason = (
                            f"Pre-Debate Pullback Gate: {symbol} ({target_dir_gate}) оторван от 20 EMA "
                            f"(дистанция ${dist_to_ema:,.2f} > 0.5*ATR ${extension_threshold:,.2f}). "
                            f"Текущая ${curr_px:,.2f}, 20 EMA ${ema_20_gate:,.2f}."
                        )
                        print(f"⏸️ [Pre-Debate Gate] {gate_reason} Дебаты пропущены -> отправлен в Watchlist (0 токенов).")
                        self.services.logger.info(f"[PreDebatePullbackGate] {gate_reason}. Routing to PullbackWatchlist (0 LLM tokens).")

                        self.register_pullback_candidate(
                            symbol=symbol,
                            decision=target_dir_gate,
                            current_price=curr_px,
                            directional_conf=75,
                            conviction=75,
                            strategy_mode="TREND_FOLLOWING",
                            market_data=market_data,
                            ceo_verdict={"reasoning": gate_reason},
                            strategy_profile=strategy_profile,
                            target_pullback_price=ema_20_gate,
                            reason=gate_reason
                        )

                        scanner_status = "⚠️ ЗАБЛОКИРОВАН СКАНЕРОМ" if scanner_blocked else "✅ OK"
                        scan_summaries.append({
                            "symbol": symbol,
                            "decision": "HOLD",
                            "conviction": 0,
                            "scanner_status": scanner_status,
                            "scanner_reason": None if not scanner_blocked else scanner_reason,
                            "risk_approved": False,
                            "risk_reason": gate_reason,
                            "ceo_reasoning": "Pre-Debate Gate: Extended from 20 EMA, waiting for pullback",
                            "status": "⏳ ОЖИДАНИЕ ОТКАТА"
                        })
                        tracker.record_rejection("PRE_DEBATE_PULLBACK_GATE")
                        self._record_candidate_snapshot(
                            candidate_id=candidate_id,
                            symbol=symbol,
                            cycle_number=cycle_number,
                            macro_regime=detected_regime,
                            profile=profile,
                            stage="PRE_DEBATE_PULLBACK_GATE",
                            final_action="REJECTED",
                            rejection_tag="PRE_DEBATE_PULLBACK_GATE",
                            rejection_reason=gate_reason,
                            strategy_profile=strategy_profile,
                            analyst_reports=valid_reports,
                            market_data=market_data
                        )
                        return False

                # СТАДИЯ 4: MULTI-AGENT DEBATE & CEO JUDGEMENT
                self.services.logger.info(f"[Stage 4] Bull and Bear agents debating on {symbol}...")
                
                clean_mtf = self._clean_mtf_for_llm(market_data.get("multi_timeframe", {}))
                indicators_dict = market_data.get("indicators", {}) or {}
                price_data_dict = market_data.get("price_data", {}) or {}
                curr_px = float(price_data_dict.get("current_price") or indicators_dict.get("current_price") or 0.0)

                key_levels = {
                    "current_price": curr_px,
                    "ema_20": float(indicators_dict.get("ema_20") or 0.0),
                    "donchian_high": float(indicators_dict.get("donchian_high") or 0.0),
                    "donchian_low": float(indicators_dict.get("donchian_low") or 0.0),
                    "bb_upper": float(indicators_dict.get("bb_upper") or 0.0),
                    "bb_lower": float(indicators_dict.get("bb_lower") or 0.0),
                    "atr_14": float(indicators_dict.get("atr_14") or 0.0),
                    "swing_high_15m": float(indicators_dict.get("swing_high_15m") or 0.0),
                    "swing_low_15m": float(indicators_dict.get("swing_low_15m") or 0.0),
                    "high_48h": float(indicators_dict.get("high_48h") or 0.0),
                    "low_48h": float(indicators_dict.get("low_48h") or 0.0),
                    "macro_box_pos_pct": float(indicators_dict.get("macro_box_pos_pct") or 50.0),
                    "atr_target_long": round(curr_px + 2.0 * float(indicators_dict.get("atr_14") or 0.0), 4) if curr_px > 0 else 0.0,
                    "atr_target_short": round(curr_px - 2.0 * float(indicators_dict.get("atr_14") or 0.0), 4) if curr_px > 0 else 0.0,
                    "structural_sl_long": round(float(indicators_dict.get("swing_low_15m") or 0.0) - 0.25 * float(indicators_dict.get("atr_14") or 0.0), 4) if float(indicators_dict.get("swing_low_15m") or 0.0) > 0 else round(curr_px - 1.5 * float(indicators_dict.get("atr_14") or 0.0), 4),
                    "structural_sl_short": round(float(indicators_dict.get("swing_high_15m") or 0.0) + 0.25 * float(indicators_dict.get("atr_14") or 0.0), 4) if float(indicators_dict.get("swing_high_15m") or 0.0) > 0 else round(curr_px + 1.5 * float(indicators_dict.get("atr_14") or 0.0), 4),
                }

                debate_payload = {
                    "symbol": symbol,
                    "strategy_mode": strategy_mode,
                    "multi_timeframe_context": clean_mtf,
                    "analyst_reports": valid_reports,
                    "key_levels": key_levels
                }
                
                # Profit Booster #2: Fast deterministic debate bypass for high-conviction Pullback Retests
                pb_ctx_peek = getattr(self, "_pullback_context", {}).get(symbol) if is_retest else None
                saved_conf = float(pb_ctx_peek.get("directional_confidence", 0) or 0) if isinstance(pb_ctx_peek, dict) else 0.0
                is_retest_fast_bypass = (is_retest and saved_conf >= 75.0)

                is_fast_bypass = getattr(config, "FAST_DEBATE_BYPASS", False) is True
                has_sweep = getattr(strategy_profile, "liquidity_sweep", False)
                if not has_sweep:
                    sweeps = market_data.get("indicators", {}).get("liquidity_sweeps", []) or market_data.get("liquidity_sweeps", [])
                    if sweeps:
                        has_sweep = True
                is_predator_sweep = (strategy_mode == "MEAN_REVERSION" and has_sweep)

                if is_fast_bypass or is_predator_sweep or is_retest_fast_bypass:
                    if is_retest_fast_bypass:
                        bypass_tag = f"RETEST_BOOSTER_FAST_SYNTHESIS (Conf: {saved_conf:.0f}%)"
                    elif is_fast_bypass:
                        bypass_tag = "FAST_DEBATE_BYPASS"
                    else:
                        bypass_tag = "PREDATOR_SWEEP_SHORTCUT"
                    self.services.logger.info(
                        f"[Stage 4] ⚡ [{bypass_tag}] Bypassing LLM debate on {symbol} ({strategy_mode} {strategy_profile.direction_bias}). "
                        f"Building deterministic theses in 0ms."
                    )
                    bull_verdict, bear_verdict = self._build_deterministic_debate_theses(
                        symbol=symbol,
                        strategy_mode=strategy_mode,
                        direction_bias=strategy_profile.direction_bias,
                        reports=valid_reports,
                        key_levels=key_levels
                    )
                    bull_status = "OK"
                    bear_status = "OK"
                    debate_status = "COMPLETE"
                    bull_res = bull_verdict
                    bear_res = bear_verdict
                else:
                    # Запускаем Быка и Медведя строго параллельно с изоляцией исключений
                    bull_res, bear_res = await asyncio.gather(
                        self.agents.bull.analyze(debate_payload),
                        self.agents.bear.analyze(debate_payload),
                        return_exceptions=True
                    )
                
                bull_status = "OK"
                if isinstance(bull_res, Exception) or not isinstance(bull_res, dict) or bull_res.get("signal") == "ERROR":
                    self.services.logger.error(f"[Stage 4] Ошибка Bull Agent: {bull_res}")
                    bull_status = "ERROR"
                    bull_verdict = {
                        "status": "ERROR",
                        "is_fallback": True,
                        "error_details": str(bull_res),
                        "thesis_score": 0,
                        "bullish_arguments": ["Бычий тезис недоступен (fallback из-за ошибки LLM)."],
                        "potential_target": 0.0,
                        "invalidation_level": 0.0,
                        "summary": "Fallback bull thesis (error)"
                    }
                else:
                    bull_verdict = bull_res
                    bull_verdict["status"] = "OK"
                    bull_verdict["is_fallback"] = False

                bear_status = "OK"
                if isinstance(bear_res, Exception) or not isinstance(bear_res, dict) or bear_res.get("signal") == "ERROR":
                    self.services.logger.error(f"[Stage 4] Ошибка Bear Agent: {bear_res}")
                    bear_status = "ERROR"
                    bear_verdict = {
                        "status": "ERROR",
                        "is_fallback": True,
                        "error_details": str(bear_res),
                        "thesis_score": 0,
                        "bearish_arguments": ["Медвежий тезис недоступен (fallback из-за ошибки LLM)."],
                        "potential_target": 0.0,
                        "invalidation_level": 0.0,
                        "summary": "Fallback bear thesis (error)"
                    }
                else:
                    bear_verdict = bear_res
                    bear_verdict["status"] = "OK"
                    bear_verdict["is_fallback"] = False

                if bull_status == "OK" and bear_status == "OK":
                    debate_status = "COMPLETE"
                elif bull_status == "ERROR" and bear_status == "ERROR":
                    debate_status = "FAILED"
                elif bull_status == "ERROR":
                    debate_status = "DEGRADED_BULL_FAILED"
                else:
                    debate_status = "DEGRADED_BEAR_FAILED"

                if debate_status != "COMPLETE":
                    self.services.logger.warning(
                        f"[Stage 4] Debate completeness degraded for {symbol}: {debate_status} "
                        f"(Bull: {bull_status}, Bear: {bear_status})"
                    )
                
                bull_summary = str(bull_verdict.get('summary', 'N/A')).strip()
                bear_summary = str(bear_verdict.get('summary', 'N/A')).strip()
                print(f"🐂 Bull Thesis ({bull_status}): {bull_summary}")
                print(f"🐻 Bear Thesis ({bear_status}): {bear_summary}")
                
                self.services.logger.info(f"[Stage 4] CEO Agent (Judge) evaluates the debate and MTF trend for {symbol} (Debate: {debate_status})...")
                historical_context = self.agents.memory.get_recent_context(limit=3, symbol=symbol)
                symbol_lessons = self.agents.reflector.get_lessons(limit=5, symbol=symbol)
                
                # Per-Asset Profile Resolution:
                # If user configured AGGRESSIVE, but macro regime was downgraded to BALANCED due to BTC chop,
                # do NOT penalize an asset that exhibits FULL_ALIGNMENT,
                # UNLESS the candidate direction conflicts with macro market leaders (BTC/ETH) or macro is RANGE_CHOPPY.
                effective_asset_profile = profile
                if getattr(config, "TRADING_PROFILE", "BALANCED") == "AGGRESSIVE" and profile == "BALANCED":
                    asset_mtf_align = market_data.get("multi_timeframe", {}).get("mtf_alignment", "")
                    # Strictly require FULL_ALIGNMENT and reject if macro regime is deep chop (RANGE_CHOPPY)
                    is_anti_bot_asset = bool(getattr(config, "ANTI_BOT_MODE", False) or strategy_mode == "MEAN_REVERSION")
                    if (asset_mtf_align == "FULL_ALIGNMENT" and detected_regime != "RANGE_CHOPPY") or is_anti_bot_asset:
                        cand_dir = getattr(strategy_profile, "direction_bias", "NEUTRAL") or "NEUTRAL"
                        can_uplift, uplift_reason = self.can_apply_profile_uplift(
                            symbol=symbol,
                            candidate_direction=cand_dir,
                            macro_leaders_state=getattr(self, "_macro_leaders_alignment", {}),
                            macro_regime=detected_regime
                        )
                        if can_uplift:
                            effective_asset_profile = "AGGRESSIVE"
                            self.services.logger.info(
                                f"⚡ [Asset Profile Uplift] {symbol} имеет {asset_mtf_align}. "
                                f"Применен профиль AGGRESSIVE вместо макро BALANCED ({uplift_reason})."
                            )
                        else:
                            print(f"🛡️ [Asset Profile Uplift Blocked] {symbol} ({cand_dir}) оставлен на профиле BALANCED: {uplift_reason}.")
                            self.services.logger.info(
                                f"🛡️ [Asset Profile Uplift Blocked] {symbol} ({cand_dir}) оставлен на профиле BALANCED: {uplift_reason}."
                            )

                pb_context = getattr(self, "_pullback_context", {}).pop(symbol, None) if is_retest else None

                ceo_payload = {
                    "symbol": symbol,
                    "strategy_mode": strategy_mode,
                    "direction_bias": strategy_profile.direction_bias,
                    "router_reasoning": strategy_profile.reasoning,
                    "macro_regime": detected_regime,
                    "macro_profile": effective_asset_profile,
                    "multi_timeframe_context": clean_mtf,
                    "bull_thesis": bull_verdict,
                    "bear_thesis": bear_verdict,
                    "bull_status": bull_status,
                    "bear_status": bear_status,
                    "debate_status": debate_status,
                    "subordinate_analyst_reports": valid_reports,
                    "historical_context": historical_context,
                    "past_lessons_learned": symbol_lessons,
                    "indicators": market_data.get("indicators", {}),
                    "news_data": market_data.get("news_data", {}),
                    "price_data": market_data.get("price_data", {}),
                    "derivatives_data": market_data.get("derivatives_data", {}),
                    "market_data": market_data,
                    "current_price": current_price,
                    "is_pullback_retest": is_retest,
                    "pullback_retest_direction": retest_direction if is_retest else None,
                    "pullback_context": pb_context
                }
                ceo_verdict = await self.agents.ceo.analyze(ceo_payload)

                directional_conf = ceo_verdict.get("directional_confidence", ceo_verdict.get("conviction", 0))
                entry_qual = ceo_verdict.get("entry_quality", ceo_verdict.get("conviction", 0))

                # STAGE 4.5: DETERMINISTIC GUARD -> FINAL TRADE DECISION
                final_trade_decision = self.apply_pipeline_guards_and_sync(
                    strategy_profile, ceo_verdict, effective_asset_profile, symbol=symbol, market_data=market_data,
                    analyst_reports=valid_reports
                )
                decision = final_trade_decision.decision
                conviction = final_trade_decision.conviction
                trade_action = final_trade_decision.trade_action
                min_conv = final_trade_decision.min_conviction

                if decision == "HOLD":
                    conv_str = "N/A"
                else:
                    conv_str = f"{conviction}% (DirConf: {directional_conf}%, EntryQuality: {entry_qual}%, Action: {trade_action})"

                print(f"⚖️ Решение CEO [{symbol}]: {decision} (Уверенность: {conv_str})")
                if not hasattr(self, "_candle_debate_history") or self._candle_debate_history is None:
                    self._candle_debate_history = {}
                self._candle_debate_history[symbol] = (int(time.time() // 900), decision)

                # Enrich scan_result with routing info for cycle logs
                scan_result["strategy_mode"] = strategy_mode
                scan_result["direction_bias"] = strategy_profile.direction_bias
                scan_result["router_reasoning"] = strategy_profile.reasoning

                # 1-Per-Candle Breakout Cluster Cap Gate:
                # Disallow opening multiple market breakout positions in the same direction on the same 15m candle.
                # If a BREAKOUT in this direction was already opened in this candle bucket, downgrade second candidate
                # to WAIT_FOR_PULLBACK and route to PullbackWatchlist (0 LLM tokens, protects against whipsaw double loss).
                current_candle_bucket = int(time.time() // 900)
                if strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"] and final_trade_decision.is_actionable and final_trade_decision.trade_action in ["ENTER", "REDUCE_SIZE"]:
                    target_dir = str(final_trade_decision.decision).upper()
                    has_breakout_this_candle = False

                    if hasattr(self, "_breakout_candle_entries") and isinstance(self._breakout_candle_entries, dict):
                        if target_dir in self._breakout_candle_entries.get(current_candle_bucket, set()):
                            has_breakout_this_candle = True

                    active_positions = getattr(self.services.trading_service, "active_positions", {})
                    if not has_breakout_this_candle and isinstance(active_positions, dict):
                        for pos_k, p in active_positions.items():
                            if isinstance(p, dict):
                                p_strat = str(p.get("strategy_mode", "")).upper()
                                p_dir = str(p.get("direction", p.get("side", ""))).upper()
                                p_open = float(p.get("open_time", 0.0) or p.get("timestamp", 0.0) or 0.0)
                                if p_strat in ["BREAKOUT", "VOLATILITY_MOMENTUM"] and int(p_open // 900) == current_candle_bucket:
                                    if (target_dir == "LONG" and ("LONG" in p_dir or "BUY" in p_dir)) or \
                                       (target_dir == "SHORT" and ("SHORT" in p_dir or "SELL" in p_dir)):
                                        has_breakout_this_candle = True
                                        break

                    if has_breakout_this_candle:
                        cap_msg = (
                            f"1-Per-Candle Cluster Cap: в текущей 15m свече (bucket {current_candle_bucket}) уже открыт {target_dir} BREAKOUT. "
                            f"{symbol} перенаправлен в PullbackWatchlist без входа по рынку (защита от дублирования риска)."
                        )
                        print(f"⏸️ [{symbol}] {cap_msg}")
                        if self.services.logger:
                            self.services.logger.info(f"[System_Core] {cap_msg}")
                        import dataclasses
                        final_trade_decision = dataclasses.replace(
                            final_trade_decision,
                            trade_action="WAIT_FOR_PULLBACK",
                            is_actionable=False,
                            guard_status="BLOCKED",
                            guard_reason=cap_msg,
                            rejection_tag="BREAKOUT_CANDLE_CLUSTER_CAP"
                        )

                # Execution Gate: Checks if Deterministic Guard approved candidate as actionable
                if not final_trade_decision.is_actionable:
                    # Регистрация в Pullback Watchlist для непрерывного фонового отслеживания отката (0 LLM токенов)
                    if (
                        final_trade_decision.trade_action == "WAIT_FOR_PULLBACK"
                        and final_trade_decision.decision in ["LONG", "SHORT"]
                        and strategy_mode != "MEAN_REVERSION"
                        and not getattr(config, "ANTI_BOT_MODE", False)
                        and not is_retest
                    ):
                        self.register_pullback_candidate(
                            symbol=symbol,
                            decision=final_trade_decision.decision,
                            current_price=current_price,
                            directional_conf=directional_conf,
                            conviction=conviction,
                            strategy_mode=strategy_mode,
                            market_data=market_data,
                            ceo_verdict=ceo_verdict,
                            strategy_profile=strategy_profile,
                            reason=final_trade_decision.guard_reason,
                            target_pullback_price=final_trade_decision.get("target_pullback_price")
                        )

                    print(f"⏸️ Пропуск {symbol}. {final_trade_decision.guard_reason}")
                    if self.services.logger:
                        self.services.logger.info(
                            f"[DeterministicGuard] ⏸️ {symbol}: {final_trade_decision.guard_reason} "
                            f"({final_trade_decision.rejection_tag or 'GUARD_BLOCKED'})"
                        )
                    scanner_status = "⚠️ ЗАБЛОКИРОВАН СКАНЕРОМ" if scanner_blocked else "✅ OK"
                    status_text = "⏳ ОЖИДАНИЕ ОТКАТА" if final_trade_decision.trade_action == "WAIT_FOR_PULLBACK" else "⏸️ НЕТ СИГНАЛА"
                    asset_summary = {
                        "symbol": symbol,
                        "decision": decision,
                        "conviction": conviction,
                        "scanner_status": scanner_status,
                        "scanner_reason": scanner_reason if scanner_blocked else None,
                        "risk_approved": False,
                        "risk_reason": final_trade_decision.guard_reason,
                        "ceo_reasoning": ceo_verdict.get("reasoning_en", ceo_verdict.get("reasoning", "")),
                        "status": status_text
                    }
                    scan_summaries.append(asset_summary)
                    tracker.record_rejection(final_trade_decision.rejection_tag or "NO_SIGNAL")
                    self._record_candidate_snapshot(
                        candidate_id=candidate_id,
                        symbol=symbol,
                        cycle_number=cycle_number,
                        macro_regime=detected_regime,
                        profile=effective_asset_profile,
                        stage="DETERMINISTIC_GUARD",
                        final_action=final_trade_decision.trade_action,
                        rejection_tag=final_trade_decision.rejection_tag or "GUARD_BLOCKED",
                        rejection_reason=final_trade_decision.guard_reason,
                        strategy_profile=strategy_profile,
                        analyst_reports=valid_reports,
                        debate_info={
                            "bull_status": bull_status,
                            "bear_status": bear_status,
                            "debate_status": debate_status
                        },
                        ceo_verdict=ceo_verdict,
                        final_trade_decision=final_trade_decision,
                        market_data=market_data,
                        min_conviction=min_conv
                    )
                    log_retest_failure(f"DeterministicGuard: {final_trade_decision.guard_reason} ({final_trade_decision.rejection_tag})")
                    return False

                # СТАДИЯ 5: РИСК-МЕНЕДЖМЕНТ И АТОМАРНОЕ ИСПОЛНЕНИЕ
                async with self._execution_lock:
                    # 1. Атомарная проверка лимитов позиций
                    cur_pos_dict = self.services.trading_service.active_positions
                    cur_pos_list = list(cur_pos_dict.values()) if isinstance(cur_pos_dict, dict) else (cur_pos_dict or [])
                    cur_risk_pos = [p for p in cur_pos_list if not is_risk_free_position(p)]
                    cur_be_pos = [p for p in cur_pos_list if is_risk_free_position(p)]
                    cur_max_risk = getattr(config, "MAX_CONCURRENT_POSITIONS", 3)
                    cur_max_total = getattr(config, "MAX_ACCOUNT_POSITIONS", 4) if len(cur_be_pos) > 0 else cur_max_risk

                    if len(cur_pos_list) >= cur_max_total or len(cur_risk_pos) >= cur_max_risk:
                        msg = f"⏸️ Достигнут лимит позиций ({len(cur_pos_list)}/{cur_max_total}, с риском: {len(cur_risk_pos)}/{cur_max_risk}). Вход {symbol} отменен."
                        print(msg)
                        self.services.logger.info(f"[System_Core] {msg}")
                        log_retest_failure(f"AtomicPositionLimit: {msg}")
                        return False

                    # 1.1. Атомарная проверка дублирующей позиции по тому же активу (Same-Symbol Duplicate Guard)
                    sym_clean = symbol.upper().replace('/', '-')
                    sym_base = sym_clean.split('-')[0].strip()
                    for pos_k, p in (cur_pos_dict.items() if isinstance(cur_pos_dict, dict) else []):
                        p_sym = str(p.get("symbol") or pos_k or "").upper().replace('/', '-') if isinstance(p, dict) else str(pos_k).upper().replace('/', '-')
                        p_base = p_sym.split('-')[0].strip() if p_sym else ""
                        if sym_clean == p_sym or sym_base == p_base:
                            msg = f"🛡️ Вход {symbol} отклонен: актив (база {sym_base}) уже открыт в активных позициях Nado."
                            print(msg)
                            self.services.logger.warning(f"[System_Core] 🛡️ SAME_SYMBOL_ACTIVE_VETO: {msg}")
                            if hasattr(tracker, "record_rejection"):
                                try:
                                    tracker.record_rejection("SAME_SYMBOL_ACTIVE_VETO")
                                except Exception:
                                    pass
                            self._record_candidate_snapshot(
                                candidate_id=candidate_id,
                                symbol=symbol,
                                cycle_number=cycle_number,
                                macro_regime=detected_regime,
                                profile=profile,
                                stage="ATOMIC_EXECUTION_LOCK",
                                final_action="REJECTED",
                                rejection_tag="SAME_SYMBOL_ACTIVE_VETO",
                                rejection_reason=msg,
                                strategy_profile=strategy_profile,
                                analyst_reports=valid_reports,
                                debate_info={
                                    "bull_status": bull_status,
                                    "bear_status": bear_status,
                                    "debate_status": debate_status
                                },
                                ceo_verdict=ceo_verdict,
                                final_trade_decision=final_trade_decision,
                                market_data=market_data,
                                min_conviction=min_conv
                            )
                            log_retest_failure(f"AtomicSameSymbolDuplicate: {msg}")
                            return False

                    # 2. Атомарная проверка направленного Cluster Cap
                    target_dir = str(final_trade_decision.decision).upper()
                    if target_dir in ["LONG", "SHORT"] and isinstance(self.services.trading_service.active_positions, dict):
                        same_dir_open = 0
                        same_dir_risk = 0
                        seen_bases = set()
                        for pos_k, p in self.services.trading_service.active_positions.items():
                            if isinstance(p, dict):
                                sym_raw = str(p.get("symbol") or pos_k or "").upper().replace('/', '-')
                                base_ticker = sym_raw.split('-')[0].strip() if sym_raw else ""
                                p_id = p.get("product_id")
                                dedup_key = f"{base_ticker}:{p_id}" if (base_ticker and p_id is not None) else (base_ticker or str(pos_k))
                                if dedup_key in seen_bases:
                                    continue
                                seen_bases.add(dedup_key)
                                p_dir = str(p.get("direction", p.get("side", ""))).upper()
                                if (target_dir == "LONG" and ("LONG" in p_dir or "BUY" in p_dir)) or \
                                   (target_dir == "SHORT" and ("SHORT" in p_dir or "SELL" in p_dir)):
                                    same_dir_open += 1
                                    if not is_risk_free_position(p):
                                        same_dir_risk += 1
                        max_dir_risk = 2
                        max_dir_total = 3 if (same_dir_open > same_dir_risk) else 2
                        if same_dir_open >= max_dir_total or same_dir_risk >= max_dir_risk:
                            msg = f"⏸️ Отмена входа {symbol}: лимит позиций {target_dir} ({same_dir_open}/{max_dir_total}) заполнен."
                            print(msg)
                            self.services.logger.info(f"[System_Core] {msg}")
                            log_retest_failure(f"AtomicDirectionalClusterCap: {msg}")
                            return False

                    self.services.logger.info(f"[Stage 5] Risk Manager (Macro Profile: {profile}, Candidate Profile: {effective_asset_profile}, Regime: {detected_regime}) проверяет параметры сделки для {symbol}...")
                    try:
                        fresh_summary = await self.services.trading_service.get_portfolio_summary()
                        if isinstance(fresh_summary, dict) and fresh_summary:
                            portfolio_data.update(fresh_summary)
                    except Exception as summary_err:
                        self.services.logger.debug(f"[Pipeline] Portfolio summary refresh inside execution lock failed: {summary_err}")

                    portfolio_data["active_positions"] = self.services.trading_service.active_positions
                    portfolio_data["pending_reconciliations"] = getattr(self.services.trading_service, "pending_reconciliations", {})
                    portfolio_data["strict_portfolio_health"] = True
                    risk_verdict = await self.agents.risk.analyze(
                        final_trade_decision, 
                        portfolio_data, 
                        market_data, 
                        effective_profile=effective_asset_profile,
                        macro_regime=detected_regime,
                        strategy_mode=strategy_mode
                    )

                    trade_success = False
                    execution_result = None
                    execution_status = None
                    if risk_verdict.get("approved"):
                        # Execution Price Drift Guard & SL/TP Re-anchoring
                        live_price = await self.fetch_live_price(symbol, current_price)
                        is_drift_ok, re_entry, re_tp, re_sl, drift_msg = self.evaluate_price_drift(
                            symbol=symbol,
                            direction=final_trade_decision.decision,
                            snapshot_price=current_price,
                            live_price=live_price,
                            tp_price=risk_verdict.get("take_profit_price", 0),
                            sl_price=risk_verdict.get("stop_loss_price", 0)
                        )
                        print(drift_msg)
                        self.services.logger.info(f"[PriceDriftGuard] {drift_msg}")

                        if not is_drift_ok:
                            scan_summaries.append({
                                "symbol": symbol,
                                "decision": decision,
                                "conviction": conviction,
                                "scanner_status": "✅ OK",
                                "scanner_reason": None,
                                "risk_approved": False,
                                "risk_reason": drift_msg,
                                "ceo_reasoning": "Vetoed by Price Drift Guard",
                                "status": "🚫 LATE ENTRY CANCELLED"
                            })
                            tracker.record_rejection("PRICE_DRIFT_VETO")
                            self._record_candidate_snapshot(
                                candidate_id=candidate_id,
                                symbol=symbol,
                                cycle_number=cycle_number,
                                macro_regime=detected_regime,
                                profile=effective_asset_profile,
                                stage="PRICE_DRIFT_GATE",
                                final_action="REJECTED",
                                rejection_tag="PRICE_DRIFT_VETO",
                                rejection_reason=drift_msg,
                                strategy_profile=strategy_profile,
                                analyst_reports=valid_reports,
                                debate_info={
                                    "bull_status": bull_status,
                                    "bear_status": bear_status,
                                    "debate_status": debate_status
                                },
                                ceo_verdict=ceo_verdict,
                                final_trade_decision=final_trade_decision,
                                market_data=market_data,
                                min_conviction=min_conv
                            )
                            log_retest_failure(f"PriceDriftGuard: {drift_msg}")
                            return False

                        # Apply re-anchored entry, TP, and SL
                        snapshot_entry = float(risk_verdict.get("entry_price") or current_price)
                        current_price = re_entry
                        risk_verdict["entry_price"] = re_entry
                        risk_verdict["take_profit_price"] = re_tp
                        risk_verdict["stop_loss_price"] = re_sl
                        if risk_verdict.get("limit_price") is not None:
                            old_limit = float(risk_verdict["limit_price"])
                            risk_verdict["limit_price"] = round(old_limit + (re_entry - snapshot_entry), 6)
                        if risk_verdict.get("contracts"):
                            risk_verdict["notional_size_usd"] = round(float(risk_verdict["contracts"]) * re_entry, 2)
                        self.services.logger.info(f"✅ Status: APPROVED BY RISK MANAGER")
                        print(f"💰 Position Amount: ${risk_verdict.get('notional_size_usd', 0):,.2f} ({risk_verdict.get('position_size_pct', 0)}% of portfolio)")
                        print(f"🟢 Take Profit (TP): ${risk_verdict.get('take_profit_price', 0):,.2f} (+{risk_verdict.get('take_profit_pct', 0)}%)")
                        # Автоматическая торговля 24/7 (полностью автономный режим)
                        atr_14_val = float(market_data.get("indicators", {}).get("atr_14", 0) or 0)
                        approved_risk_val = float(risk_verdict.get("approved_risk_usd") or risk_verdict.get("risk_amount_usd") or 0.0)
                        taker_fee_val = float(market_data.get("derivatives_data", {}).get("taker_fee_pct") or 0.0005)
                        try:
                            trade_success = await self.services.trading_service.open_position(
                                symbol=symbol,
                                direction=final_trade_decision.decision,
                                entry_price=current_price,
                                limit_price=risk_verdict.get("limit_price"),
                                notional_usd=risk_verdict.get("notional_size_usd", 0),
                                tp_price=risk_verdict.get("take_profit_price", 0),
                                sl_price=risk_verdict.get("stop_loss_price", 0),
                                leverage=risk_verdict.get("leverage", 10),
                                original_thesis=final_trade_decision.reasoning_en,
                                contracts=risk_verdict.get("contracts", 0.0),
                                atr_value=atr_14_val,
                                max_slippage_pct=risk_verdict.get("expected_slippage_pct"),
                                approved_risk_usd=approved_risk_val,
                                taker_fee_pct=taker_fee_val,
                                planned_risk_usd=float(risk_verdict.get("planned_risk_usd") or approved_risk_val),
                                base_risk_pct=float(risk_verdict.get("base_risk_pct", 0.0)),
                                final_risk_pct=float(risk_verdict.get("final_risk_pct", 0.0)),
                                cohort=risk_verdict.get("cohort", "UNKNOWN"),
                                applied_multipliers=risk_verdict.get("applied_multipliers", {}),
                                funding_rate_hourly=float(risk_verdict.get("funding_rate_hourly", 0.0)),
                                holding_hours=float(risk_verdict.get("holding_hours", 4.0)),
                                slippage_stress_pct=float(risk_verdict.get("slippage_stress_pct", 0.001)),
                                strategy_mode=strategy_mode,
                                macro_regime=detected_regime,
                                entry_quality=float(entry_qual or 0.0),
                                bb_pos_pct=float(market_data.get("indicators", {}).get("bb_position_pct", market_data.get("indicators", {}).get("bb_position", 50.0)) or 50.0),
                                macro_range_score=float(macro_cache.get("regime_verdict", {}).get("range_score", 0.0) or 0.0) if 'macro_cache' in locals() and isinstance(macro_cache, dict) else 0.0,
                                use_software_tpsl=bool(risk_verdict.get("use_software_tpsl") or risk_verdict.get("is_software_tpsl", False)),
                                software_sl_tp_only=bool(risk_verdict.get("software_sl_tp_only") or risk_verdict.get("is_software_tpsl", False))
                            )
                        except Exception as e:
                            self.services.logger.error(f"[Stage 5] Unexpected error placing order on exchange for {symbol}: {e}", exc_info=True)
                            print(f"❌ Критическая ошибка при отправке ордера {symbol}: {e}")
                            trade_success = False

                        if trade_success and strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"]:
                            if not hasattr(self, "_breakout_candle_entries") or self._breakout_candle_entries is None:
                                self._breakout_candle_entries = {}
                            if current_candle_bucket not in self._breakout_candle_entries:
                                self._breakout_candle_entries[current_candle_bucket] = set()
                            self._breakout_candle_entries[current_candle_bucket].add(final_trade_decision.decision)

                        # Propagate rich execution status from trading service if available
                        service_exec_status = getattr(self.services.trading_service, "last_execution_status", None)
                        if isinstance(service_exec_status, str) and service_exec_status:
                            execution_status = service_exec_status

                        actual_fill_price = float(risk_verdict.get("entry_price", current_price) or current_price)
                        if trade_success:
                            self.remove_pullback_candidate(symbol, reason="позиция открыта в пайплайне")
                        if trade_success and hasattr(self.services.trading_service, "active_positions"):
                            active_pos = self.services.trading_service.active_positions.get(symbol)
                            if not active_pos:
                                base_s = symbol.split("-")[0].upper()
                                active_pos = self.services.trading_service.active_positions.get(base_s)
                            if active_pos:
                                active_pos["planned_risk_usd"] = float(risk_verdict.get("planned_risk_usd") or approved_risk_val)
                                active_pos["base_risk_pct"] = float(risk_verdict.get("base_risk_pct", 0.0))
                                active_pos["final_risk_pct"] = float(risk_verdict.get("final_risk_pct", 0.0))
                                active_pos["cohort"] = risk_verdict.get("cohort", "UNKNOWN")
                                active_pos["applied_multipliers"] = risk_verdict.get("applied_multipliers", {})
                                active_pos["strategy_mode"] = str(strategy_mode or "UNKNOWN").upper()
                                active_pos["is_anti_bot"] = bool(getattr(config, "ANTI_BOT_MODE", False) or strategy_mode == "MEAN_REVERSION")
                                active_pos["macro_regime"] = str(detected_regime or "UNKNOWN").upper()
                                active_pos["entry_quality"] = float(entry_qual or 0.0)
                                active_pos["bb_pos_pct"] = float(market_data.get("indicators", {}).get("bb_position_pct", market_data.get("indicators", {}).get("bb_position", 50.0)) or 50.0)
                                active_pos["macro_range_score"] = float(macro_cache.get("regime_verdict", {}).get("range_score", 0.0) or 0.0) if 'macro_cache' in locals() and isinstance(macro_cache, dict) else 0.0
                                if active_pos.get("entry_price"):
                                    actual_fill_price = float(active_pos["entry_price"])
                                    real_notional = float(active_pos.get("notional_usd") or active_pos.get("size_usd") or 0.0)
                                    real_contracts = float(active_pos.get("contracts") or 0.0)
                                    if isinstance(risk_verdict, dict):
                                        risk_verdict["entry_price"] = actual_fill_price
                                        if real_notional > 0:
                                            risk_verdict["notional_size_usd"] = real_notional
                                        if real_contracts > 0:
                                            risk_verdict["contracts"] = real_contracts
                                    tp_p = float(risk_verdict.get("take_profit_price") or 0.0)
                                    sl_p = float(risk_verdict.get("stop_loss_price") or 0.0)
                                    approved_risk = float(risk_verdict.get("approved_risk_usd") or risk_verdict.get("risk_amount_usd") or 0.0)
                                    if actual_fill_price > 0:
                                        if tp_p > 0:
                                            risk_verdict["take_profit_pct"] = round(abs(tp_p - actual_fill_price) / actual_fill_price * 100, 2)
                                        if sl_p > 0:
                                            risk_verdict["stop_loss_pct"] = round(abs(sl_p - actual_fill_price) / actual_fill_price * 100, 2)
                                        if tp_p > 0 and sl_p > 0 and abs(sl_p - actual_fill_price) > 0:
                                            risk_verdict["risk_reward_ratio"] = round(abs(tp_p - actual_fill_price) / abs(sl_p - actual_fill_price), 2)
                                    
                                        # Post-Execution Actual Risk Verification via Unified Loss Calculator
                                        if sl_p > 0 and real_contracts > 0 and actual_fill_price > 0:
                                            from core.risk_calculator import estimate_total_loss, calculate_max_allowed_stress_loss
                                            loss_calc = None
                                            try:
                                                loss_calc = estimate_total_loss(
                                                    contracts=real_contracts,
                                                    fill_price=actual_fill_price,
                                                    sl_price=sl_p,
                                                    taker_fee_pct=taker_fee_val,
                                                    slippage_stress_pct=float(risk_verdict.get("slippage_stress_pct", 0.001)),
                                                    funding_rate_hourly=float(risk_verdict.get("funding_rate_hourly", 0.0)),
                                                    holding_hours=float(risk_verdict.get("holding_hours", 4.0)),
                                                    approved_risk=approved_risk
                                                )
                                                total_actual_loss_usd = loss_calc.total_expected_loss_usd
                                                total_actual_stress_usd = loss_calc.total_stress_loss_usd
                                                max_tolerated_risk = loss_calc.max_tolerated_risk_usd
                                                max_allowed_stress = calculate_max_allowed_stress_loss(approved_risk)
                                            
                                                risk_verdict["approved_risk_usd"] = approved_risk
                                                risk_verdict["actual_risk_usd"] = loss_calc.price_loss_usd
                                                risk_verdict["total_actual_loss_usd"] = total_actual_loss_usd
                                                risk_verdict["total_stress_loss_usd"] = total_actual_stress_usd
                                            except Exception as val_err:
                                                self.services.logger.error(
                                                    f"[Stage 5] 🚨 Fatal risk calculator error during post-fill check: {val_err}. "
                                                    f"Risk budget cannot be established for open position {symbol}. Emergency protecting position."
                                                )
                                                close_success, pnl = await self.services.trading_service.emergency_protect_risk_breach(
                                                    symbol=symbol,
                                                    approved_risk=approved_risk,
                                                    actual_risk=approved_risk
                                                )
                                                trade_success = False
                                                execution_status = "ABORTED_CALC_ERROR" if close_success else "RISK_BREACH_UNRESOLVED"
                                                loss_calc = None
                                        
                                            if loss_calc is not None:
                                                expected_breached = (approved_risk > 0 and total_actual_loss_usd > max_tolerated_risk)
                                                stress_breached = (approved_risk > 0 and total_actual_stress_usd > max_allowed_stress)

                                                if expected_breached or stress_breached:
                                                    breach_type = "EXPECTED_LOSS" if expected_breached else "STRESS_LOSS"
                                                    risk_diff_pct = ((total_actual_loss_usd / approved_risk) - 1.0) * 100 if approved_risk > 0 else 0.0
                                                    fee_disp = getattr(loss_calc, 'fee_loss_usd', 0.0)
                                                    self.services.logger.error(
                                                        f"[Stage 5] 🚨 CRITICAL EXECUTION RISK BREACH ({breach_type}): "
                                                        f"Loss (expected=${total_actual_loss_usd:.2f}, stress=${total_actual_stress_usd:.2f}) "
                                                        f"exceeds approved risk limits (max_exp=${max_tolerated_risk:.2f}, max_stress=${max_allowed_stress:.2f}, "
                                                        f"approved=${approved_risk:.2f}, fee=${fee_disp:.2f}). "
                                                        f"Triggering emergency position protection."
                                                    )
                                                    # Invoke emergency protection
                                                    close_success, pnl = await self.services.trading_service.emergency_protect_risk_breach(
                                                        symbol=symbol,
                                                        approved_risk=approved_risk,
                                                        actual_risk=total_actual_loss_usd
                                                    )
                                                    if close_success:
                                                        self.services.logger.warning(
                                                            f"[Stage 5] 🛡️ Emergency close confirmed for {symbol}. PnL: ${pnl:.2f}. Trade aborted."
                                                        )
                                                        trade_success = False
                                                        execution_status = "ABORTED_RISK_BREACH"
                                                    else:
                                                        self.services.logger.critical(
                                                            f"[Stage 5] ❌ EMERGENCY CLOSE UNCONFIRMED for {symbol}! "
                                                            f"Position marked as RISK_BREACH_UNRESOLVED in state store."
                                                        )
                                                        trade_success = False
                                                        execution_status = "RISK_BREACH_UNRESOLVED"
                                                elif approved_risk > 0 and total_actual_loss_usd > (approved_risk * 1.05):
                                                    risk_diff_pct = ((total_actual_loss_usd / approved_risk) - 1.0) * 100
                                                    self.services.logger.warning(
                                                        f"[Stage 5] ⚠️ EXECUTION RISK WARNING: Total potential loss (${total_actual_loss_usd:.2f}) "
                                                        f"is slightly elevated (+{risk_diff_pct:.1f}%) within acceptable tolerance."
                                                    )
                                                else:
                                                    self.services.logger.info(
                                                        f"[Stage 5] 🛡️ Post-Execution Risk Verified: Total loss ${total_actual_loss_usd:.2f} "
                                                        f"within approved budget ${approved_risk:.2f}."
                                                    )

                        if not execution_status:
                            execution_status = "SUCCESS" if trade_success else "REJECTED_BY_EXCHANGE"
                        elif execution_status == "SUCCESS" and not trade_success:
                            execution_status = "REJECTED_BY_EXCHANGE"

                        execution_result = ExecutionResult(
                            symbol=symbol,
                            status=execution_status,
                            executed_at=time.time(),
                            notional_usd=float(risk_verdict.get("notional_size_usd", 0) or 0),
                            actual_fill_price=actual_fill_price
                        )

                        if isinstance(risk_verdict, dict):
                            risk_verdict["execution_status"] = execution_status
                        elif hasattr(risk_verdict, "execution_status"):
                            import dataclasses
                            risk_verdict = dataclasses.replace(risk_verdict, execution_status=execution_status)

                        if not trade_success:
                            print(f"❌ Ошибка открытия/защиты позиции на бирже для {symbol} (Статус: {execution_status}).")
                            self.services.logger.error(f"❌ Status: {execution_status} ({symbol})")
                            if execution_status == "ABORTED_RISK_BREACH":
                                tracker.record_rejection("RISK_BREACH_ABORT")
                            else:
                                tracker.record_execution_failed()
                        else:
                            tracker.record_trade()

                        self._record_candidate_snapshot(
                            candidate_id=candidate_id,
                            symbol=symbol,
                            cycle_number=cycle_number,
                            macro_regime=detected_regime,
                            profile=effective_asset_profile,
                            stage="EXECUTION",
                            final_action="EXECUTED" if trade_success else "EXECUTION_FAILED",
                            rejection_tag=None if trade_success else (execution_status or "EXECUTION_FAILED"),
                            rejection_reason=None if trade_success else f"Order execution failed: {execution_status}",
                            strategy_profile=strategy_profile,
                            analyst_reports=valid_reports,
                            debate_info={
                                "bull_status": bull_status,
                                "bear_status": bear_status,
                                "debate_status": debate_status
                            },
                            ceo_verdict=ceo_verdict,
                            final_trade_decision=final_trade_decision,
                            risk_verdict=risk_verdict,
                            execution_status=execution_status,
                            trade_success=trade_success,
                            actual_fill_price=actual_fill_price,
                            market_data=market_data,
                            min_conviction=min_conv
                        )
                    else:
                        self.services.logger.log_decision("RiskManager", f"🛡️ Status: VETOED BY RISK MANAGER ({risk_verdict.get('reasoning')})", level="warning")
                        veto_cat = risk_verdict.get("veto_category") or "RISK_VETO"
                        tracker.record_rejection(veto_cat)
                        log_retest_failure(f"RiskManager: {veto_cat} ({risk_verdict.get('reasoning')})")

                        # Register in Pullback Watchlist if Risk Manager routed to WAIT_FOR_PULLBACK
                        # (e.g. DISTANCE_TO_STRUCTURE_VETO or POOR_RISK_REWARD)
                        if (
                            risk_verdict.get("trade_action") == "WAIT_FOR_PULLBACK"
                            and final_trade_decision.decision in ["LONG", "SHORT"]
                            and strategy_mode != "MEAN_REVERSION"
                            and not getattr(config, "ANTI_BOT_MODE", False)
                            and not is_retest
                        ):
                            self.register_pullback_candidate(
                                symbol=symbol,
                                decision=final_trade_decision.decision,
                                current_price=current_price,
                                directional_conf=directional_conf,
                                conviction=conviction,
                                strategy_mode=strategy_mode,
                                market_data=market_data,
                                ceo_verdict=ceo_verdict,
                                strategy_profile=strategy_profile,
                                reason=risk_verdict.get("reasoning", ""),
                                target_pullback_price=risk_verdict.get("target_pullback_price")
                            )

                        execution_result = ExecutionResult(
                            symbol=symbol,
                            status="SKIPPED",
                            executed_at=time.time(),
                            error=f"Vetoed by Risk Manager: {veto_cat}"
                        )
                        self._record_candidate_snapshot(
                            candidate_id=candidate_id,
                            symbol=symbol,
                            cycle_number=cycle_number,
                            macro_regime=detected_regime,
                            profile=effective_asset_profile,
                            stage="RISK_MANAGER",
                            final_action="REJECTED",
                            rejection_tag=veto_cat,
                            rejection_reason=risk_verdict.get("reasoning", ""),
                            strategy_profile=strategy_profile,
                            analyst_reports=valid_reports,
                            debate_info={
                                "bull_status": bull_status,
                                "bear_status": bear_status,
                                "debate_status": debate_status
                            },
                            ceo_verdict=ceo_verdict,
                            final_trade_decision=final_trade_decision,
                            risk_verdict=risk_verdict,
                            market_data=market_data,
                            min_conviction=min_conv
                        )

                # СТАДИЯ 6: ТЕЛЕГРАМ
                # Собираем сводку по активу для отчёта ручного /scan
                scanner_status = "✅ OK"
                if risk_verdict.get("approved"):
                    if trade_success:
                        summary_status = "🚀 СИГНАЛ"
                        summary_risk_reason = risk_verdict.get("reasoning", "")
                    else:
                        summary_status = "❌ ОШИБКА БИРЖИ"
                        summary_risk_reason = f"Ордер отклонён биржей ({execution_status})"
                else:
                    summary_status = "⏳ ОЖИДАНИЕ ОТКАТА" if risk_verdict.get("trade_action") == "WAIT_FOR_PULLBACK" else "⏸️ VETO"
                    summary_risk_reason = risk_verdict.get("reasoning", "")

                asset_summary = {
                    "symbol": symbol,
                    "decision": decision,
                    "conviction": conviction,
                    "scanner_status": scanner_status,
                    "scanner_reason": None,
                    "risk_approved": risk_verdict.get("approved", False),
                    "risk_reason": summary_risk_reason,
                    "ceo_reasoning": f"{ceo_verdict.get('reasoning_en', '')}\n\n{ceo_verdict.get('reasoning_ru', '')}".strip(),
                    "status": summary_status
                }
                scan_summaries.append(asset_summary)

                if risk_verdict.get("approved"):
                    if trade_success:
                        print(f"🚀 СДЕЛКА ИСПОЛНЕНА! Генерация Telegram-уведомления [{symbol}] ({decision}, Уверенность {conviction}%)...")

                        is_ab = bool(getattr(config, "ANTI_BOT_MODE", False) or strategy_mode == "MEAN_REVERSION")
                        final_trade_data = {
                            "symbol": symbol,
                            "strategy_mode": str(strategy_mode or "UNKNOWN").upper(),
                            "is_anti_bot": is_ab,
                            "ceo_verdict": final_trade_decision.to_dict(),
                            "risk_verdict": risk_verdict,
                            "execution_result": execution_result.to_dict() if hasattr(execution_result, "to_dict") else {
                                "status": execution_result.status,
                                "actual_fill_price": execution_result.actual_fill_price,
                                "notional_usd": execution_result.notional_usd,
                                "executed_at": execution_result.executed_at
                            }
                        }
                        tg_response = await self.agents.telegram.analyze(final_trade_data)
                        tg_message = tg_response.get("message", f"Отчет по {symbol}")

                        print(f"\n--- ОТПРАВЛЕНО В TELEGRAM [{symbol}] ---")
                        print(tg_message)
                        print("-----------------------------")

                        pending_id = risk_verdict.get("pending_trade_id")
                        reply_markup = None
                        if pending_id:
                            reply_markup = {
                                "inline_keyboard": [[
                                    {"text": "✅ Одобрить", "callback_data": f"approve_{pending_id}"},
                                    {"text": "❌ Отклонить", "callback_data": f"reject_{pending_id}"}
                                ]]
                            }
                            if hasattr(self.services.trading_service, "pending_trades") and pending_id in self.services.trading_service.pending_trades:
                                self.services.trading_service.pending_trades[pending_id]["tg_message"] = tg_message

                        await self.services.tg_sender.send_message(tg_message, reply_markup=reply_markup)

                        # Транслируем в канал только РЕАЛЬНО исполненные сделки
                        if not pending_id:
                            await self.services.tg_sender.broadcast_to_channel(tg_message)
                    else:
                        # Предупреждение оператору об ошибке исполнения на бирже (НЕ транслируем фантом в канал)
                        if execution_status == "RISK_BREACH_UNRESOLVED":
                            fail_msg = (
                                f"🚨 *КРИТИЧЕСКИЙ СБОЙ / RISK BREACH UNRESOLVED*\n\n"
                                f"🪙 *Asset:* `{symbol}`\n"
                                f"📊 *Decision:* `{decision}` (Conviction: {conviction}%)\n"
                                f"❌ *Status:* Позиция была исполнена с ПРЕВЫШЕНИЕМ РИСКА, но закрытие НЕ подтверждено!\n"
                                f"⚠️ *ВНИМАНИЕ:* Позиция удерживается в active_positions для экстренного вмешательства Sentinel / оператора. Все новые сделки заблокированы!"
                            )
                        elif execution_status == "ABORTED_RISK_BREACH":
                            fail_msg = (
                                f"🛡️ *ПРЕВЫШЕНИЕ РИСКА / ABORTED RISK BREACH*\n\n"
                                f"🪙 *Asset:* `{symbol}`\n"
                                f"📊 *Decision:* `{decision}` (Conviction: {conviction}%)\n"
                                f"⚠️ *Status:* Фактический риск превысил лимит. Позиция успешно АВАРИЙНО ЗАКРЫТА на бирже.\n"
                                f"🛡 *Capital Protected:* Средства защищены от неконтролируемого убытка."
                            )
                        elif execution_status == "ABORTED_PROTECTION_FAILURE":
                            fail_msg = (
                                f"🛡️ *ОТКАЗ ЗАЩИТЫ / ABORTED PROTECTION FAILURE*\n\n"
                                f"🪙 *Asset:* `{symbol}`\n"
                                f"📊 *Decision:* `{decision}` (Conviction: {conviction}%)\n"
                                f"⚠️ *Status:* Ордер исполнился, но стоп-лосс НЕ подтверждён (нативный отклонён биржей, программный мониторинг не подтверждён)!\n"
                                f"🛡 *Capital Protected:* Позиция АВАРИЙНО ЗАКРЫТА на бирже. Торговля без подтверждённого стоп-лосса запрещена!"
                            )
                        elif execution_status == "PENDING_ORDER_RECONCILIATION":
                            fail_msg = (
                                f"⏳ *НЕОПРЕДЕЛЕННОСТЬ ОРДЕРА / ORDER PENDING*\n\n"
                                f"🪙 *Asset:* `{symbol}`\n"
                                f"⚠️ *Status:* Ордер не исполнился вовремя, отмена не подтверждена. Помещен в очередь сверки."
                            )
                        else:
                            fail_msg = (
                                f"⚠️ *ОШИБКА ИСПОЛНЕНИЯ / EXCHANGE ERROR*\n\n"
                                f"🪙 *Asset:* `{symbol}`\n"
                                f"📊 *Decision:* `{decision}` (Conviction: {conviction}%)\n"
                                f"❌ *Status:* Ордер отклонён биржей Nado (`{execution_status}`). Позиция НЕ открыта!\n"
                                f"🛡 *Risk Check:* Одобрен риск-менеджером, но транзакция на бирже отклонена."
                            )
                        print(f"⚠️ [Telegram Alert] Отправка уведомления для {symbol} ({execution_status})...")
                        await self.services.tg_sender.send_message(fail_msg)
                elif risk_verdict.get("pending_trade_id"):
                    pass
                else:
                    print(f"ℹ️ [Telegram] Пропуск отправки для {symbol}. Решение '{decision}' с уверенностью {conviction}% (Фильтр: LONG/SHORT и Уверенность ≥ {min_conv}%).")

                # СТАДИЯ 7: СОХРАНЕНИЕ В ПАМЯТЬ
                cycle_record = {
                    "symbol": symbol,
                    "market_conditions": scan_result,
                    "analysts": valid_reports,
                    "ceo_decision": final_trade_decision.to_dict(),
                    "risk_assessment": risk_verdict.to_dict() if hasattr(risk_verdict, "to_dict") else risk_verdict,
                    "execution_result": execution_result.to_dict() if execution_result else None,
                    "status": "APPROVED" if (risk_verdict.get("approved") and trade_success) else "VETOED"
                }
                self.agents.memory.save_cycle(cycle_record)
                self.services.logger.info(f"[System_Core] Торговый цикл успешно завершен для {symbol}.")

                await asyncio.sleep(1.5)
                if is_retest:
                    if trade_success:
                        self.services.logger.info(f"[PullbackWatchlist] ✅ Retest succeeded for {symbol} ({retest_direction or 'RETEST'}): Order placed on DEX.")
                        print(f"\n✅ [Pullback Watchlist Retest Succeeded] {symbol}: Order placed on DEX.")
                    elif not retest_failure_logged:
                        log_retest_failure(f"Retest ended without order placement ({execution_status or 'Skipped'})")
                return trade_success

            except Exception as e:
                self.services.logger.error(f"[Pipeline] Ошибка обработки символа {symbol}: {type(e).__name__}: {e}", exc_info=True)
                print(f"❌ [Pipeline] Критическая ошибка при обработке {symbol}: {e}. Изолируем и продолжаем...")
                scan_summaries.append({
                    "symbol": symbol,
                    "status": "❌ ОШИБКА ЦИКЛА",
                    "reason": f"{type(e).__name__}: {str(e)[:150]}"
                })
                tracker.record_rejection("SYMBOL_PROCESSING_ERROR")
                log_retest_failure(f"PipelineException: {type(e).__name__}: {e}")
                return False

        # Если сканирование было запрошено вручную через /scan — всегда присылаем подробный отчёт (сводку)

    _evaluate_candidate = evaluate_candidate

    async def run_cycle(self, cycle_number: int, force_scan: bool = False, skip_new_trades: bool = False, targeted_symbol: Optional[str] = None):
        # Fix #5: Prevent overlapping cycles
        if self._cycle_running and not force_scan:
            print("⏸️ [Pipeline] Предыдущий цикл ещё выполняется. Пропуск.")
            return
        self._cycle_running = True
        try:
            await self._run_cycle_inner(cycle_number, force_scan, skip_new_trades, targeted_symbol=targeted_symbol)
        finally:
            self._cycle_running = False

    async def _run_cycle_inner(self, cycle_number: int, force_scan: bool = False, skip_new_trades: bool = False, targeted_symbol: Optional[str] = None):
        LLMClient.reset_cycle_tokens()
        is_rest, time_str = get_msk_status()
        profile = config.TRADING_PROFILE

        print(f"\n" + "="*65)
        print(f"🚀 ТОРГОВЫЙ ЦИКЛ №{cycle_number} ({self.exchange_name}) [{time_str}]")
        print(f"⚙️ ПРОФИЛЬ РИСКА: {profile} | 📐 MULTI-TIMEFRAME (15m + 1H + 4H) АКТИВЕН")
        print("="*65)

        if force_scan:
            print(f"⚡ [ForceScan] Ручной запуск /scan ({time_str}).")

        # 1. Синхронизация и проверка TP/SL открытых позиций ПЕРЕД проверкой кулдауна
        await self.run_sentinel_checks()

        # 2. Проверка Cooldown после серии убытков
        cooldown_until = getattr(self.services.trading_service, "cooldown_until", 0.0)
        now_ts = time.time()
        if now_ts < cooldown_until:
            remain_min = max(1, int((cooldown_until - now_ts) / 60))
            print(f"🛑 [Cooldown] Бот на паузе после 3 убытков подряд. Осталось {remain_min} мин.")
            self.services.logger.info(f"[System_Core] Cooldown active. {remain_min} min remaining.")
            if not force_scan:
                return

        active_pos_dict = self.services.trading_service.active_positions
        active_pos_list = list(active_pos_dict.values()) if isinstance(active_pos_dict, dict) else (active_pos_dict or [])
        risk_positions = [p for p in active_pos_list if not is_risk_free_position(p)]
        be_positions = [p for p in active_pos_list if is_risk_free_position(p)]
        max_risk_cap = getattr(config, "MAX_CONCURRENT_POSITIONS", 3)
        max_total_cap = getattr(config, "MAX_ACCOUNT_POSITIONS", 4) if len(be_positions) > 0 else max_risk_cap

        if (len(active_pos_list) >= max_total_cap or len(risk_positions) >= max_risk_cap) and not force_scan:
            active_symbols = ", ".join(active_pos_dict.keys())
            be_note = f" (в т.ч. в БУ: {len(be_positions)})" if be_positions else ""
            msg = (
                f"⏸️ [Positions Cap] Достигнут лимит позиций ({len(active_pos_list)}/{max_total_cap}{be_note}, активный риск: {len(risk_positions)}/{max_risk_cap}): [{active_symbols}].\n"
                f"Новые сделки заблокированы. Сканирование рынка пропущено (экономия токенов 100%)."
            )
            print(f"\n{msg}\n")
            self.services.logger.info(f"[System_Core] {msg}")
            return

        # СТАДИЯ 0: REGIME DETECTION (Адаптивный профиль риска)
        self.services.logger.info("[Stage 0] Regime Agent определяет фазу рынка (BTC/ETH)...")
        macro_cache = {}
        self._macro_leaders_alignment = {}
        detected_regime = "UNKNOWN"
        detected_profile = "CONSERVATIVE"
        try:
            btc_data = await self.services.fetcher.fetch_all_market_data("BTC-USD")
            eth_data = await self.services.fetcher.fetch_all_market_data("ETH-USD")
            macro_cache["BTC-USD"] = btc_data
            macro_cache["ETH-USD"] = eth_data

            def _extract_leader_bias(data: Dict[str, Any]) -> str:
                if not isinstance(data, dict):
                    return "MIXED"
                mtf = data.get("multi_timeframe", {})
                align = str(mtf.get("mtf_alignment", "")).upper()
                t1h = str(mtf.get("trend_1h", "")).upper()
                t4h = str(mtf.get("trend_4h", "")).upper()
                if "FULL_ALIGNMENT" in align:
                    if t1h == "BEARISH" or t4h == "BEARISH":
                        return "BEARISH"
                    elif t1h == "BULLISH" or t4h == "BULLISH":
                        return "BULLISH"
                if t1h == "BEARISH" and t4h == "BEARISH":
                    return "BEARISH"
                elif t1h == "BULLISH" and t4h == "BULLISH":
                    return "BULLISH"
                return "MIXED"

            self._macro_leaders_alignment["BTC"] = _extract_leader_bias(btc_data)
            self._macro_leaders_alignment["ETH"] = _extract_leader_bias(eth_data)
            
            regime_payload = {
                "btc_data": btc_data,
                "eth_data": eth_data
            }
            regime_verdict = await self.agents.regime.analyze(regime_payload)
            macro_cache["regime_verdict"] = regime_verdict
            
            detected_regime = regime_verdict.get("regime", "UNKNOWN")
            detected_profile = regime_verdict.get("recommended_profile", "CONSERVATIVE")
            regime_reasoning = regime_verdict.get("reasoning_en", "")
            
            # Динамически меняем профиль на этот цикл (но с ограничением сверху)
            original_profile = config.TRADING_PROFILE
            profile_ranks = {"CONSERVATIVE": 1, "BALANCED": 2, "AGGRESSIVE": 3}
            orig_rank = profile_ranks.get(original_profile, 2)
            detected_rank = profile_ranks.get(detected_profile, 1 if detected_regime == "UNKNOWN" else 2)
            
            # Защита: RegimeAgent может только ПОНИЖАТЬ риск во время шторма или при неизвестном режиме
            if detected_regime == "UNKNOWN":
                effective_profile = "CONSERVATIVE"
            elif detected_rank > orig_rank:
                effective_profile = original_profile
                self.services.logger.info(f"[Macro Regime] LLM proposed {detected_profile}, but bounded to {original_profile}.")
            else:
                effective_profile = detected_profile
                
            profile = effective_profile
            self._effective_profile = profile
            
            print(f"🌍 [Macro Regime] Рынок находится в фазе: {detected_regime}")
            print(f"🛡️ [Risk Profile] Профиль риска на этот цикл: {profile}")
            self.services.logger.info(f"[Macro Regime] {detected_regime} -> {profile}. Reason: {regime_reasoning}")

            # --- AUTO_PREDATOR_SWITCH AUTOPILOT (v2.1 Patch: Priority to TREND_FOLLOWING) ---
            if getattr(config, "AUTO_PREDATOR_SWITCH", False) is True:
                trend_score = float(regime_verdict.get("trend_score", 0.0) or 0.0)
                range_score = float(regime_verdict.get("range_score", 0.0) or 0.0)
                vol_score = float(regime_verdict.get("vol_score", 0.0) or 0.0)
                prev_mode = bool(getattr(config, "ANTI_BOT_MODE", False))

                # Включать Хищника ТОЛЬКО в настоящем боковике:
                # 1) Чистый RANGE_CHOPPY, ИЛИ
                # 2) TRANSITION с преобладанием боковика (range_score >= 52.0 и trend_score < 48.0)
                if detected_regime == "RANGE_CHOPPY" or (detected_regime == "TRANSITION" and range_score >= 52.0 and trend_score < 48.0):
                    new_mode = True
                elif detected_regime == "TRENDING" or trend_score >= 50.0:
                    new_mode = False
                else:
                    new_mode = False

                if new_mode != prev_mode:
                    config.ANTI_BOT_MODE = new_mode
                    os.environ["ANTI_BOT_MODE"] = str(new_mode).lower()
                    log_msg = (
                        f"[AutoPredator] 🔄 Режим автоматически переключен -> "
                        f"ANTI_BOT_MODE={new_mode} (Regime={detected_regime}, Trend={trend_score:.1f}, Range={range_score:.1f}, Vol={vol_score:.1f})"
                    )
                    self.services.logger.info(log_msg)
                    print(f"🦈 {log_msg}")
        except Exception as e:
            detected_regime = "UNKNOWN"
            profile = "CONSERVATIVE"
            self._effective_profile = "CONSERVATIVE"
            print(f"⚠️ [Macro Regime] Ошибка при определении режима: {e}. Применён защитный профиль CONSERVATIVE (режим UNKNOWN).")
            self.services.logger.error(f"[Macro Regime] Failed to detect regime: {e}. Failsafe CONSERVATIVE engaged.")

        # Module C: Market Breadth Reversal Check & PullbackWatchlist Direction Purge
        try:
            breadth_shift = self.check_cross_asset_reversal_breadth(macro_cache, macro_regime=detected_regime)
            if breadth_shift in ["BULLISH_RECOVERY", "BEARISH_FLUSH"]:
                purged_symbols = self.purge_watchlist_on_breadth_shift(breadth_shift)
                if purged_symbols:
                    print(f"🧹 [Breadth Squeeze Purge] {breadth_shift}: очищен вотчлист от противоположных сетапов: {', '.join(purged_symbols)}")
                    self.services.logger.info(f"[Breadth Squeeze Purge] {breadth_shift}: purged {len(purged_symbols)} setups from watchlist.")
        except Exception as breadth_err:
            self.services.logger.debug(f"[Pipeline] Breadth check error: {breadth_err}")

        # СТАДИЯ 1: UNIVERSE (Выбор активов)
        target_list = []
        if targeted_symbol:
            if isinstance(targeted_symbol, (list, tuple, set)):
                target_list = [s for s in targeted_symbol if s]
            elif isinstance(targeted_symbol, str):
                target_list = [s.strip() for s in targeted_symbol.split(",") if s.strip()]

        radar_targets = getattr(self, "_radar_target_symbols", None)
        if radar_targets:
            for rt in radar_targets:
                if rt and rt not in target_list:
                    target_list.append(rt)
            self._radar_target_symbols = set()

        if target_list:
            target_str = ", ".join(target_list)
            print(f"🎯 [Targeted Scan] Внеочередной таргетный анализ по сигналу радара: {target_str}")
            self.services.logger.info(f"[Stage 1] Targeted scan strictly on {target_str}")
            selected_assets = list(dict.fromkeys(target_list))
            active_perps = getattr(self, "_universe_active_perps", []) or []
        else:
            now_ts = time.time()
            if not getattr(self, "_universe_cache", None) or (now_ts - getattr(self, "_universe_cache_time", 0) > 3600):
                self.services.logger.info("[Stage 1] Universe Agent сканирует DEX на наличие ликвидных активов...")
                active_perps = []
                try:
                    active_perps = await self.services.fetcher.fetch_active_perps(limit=30)
                    broad_market_data = {
                        "trending_perps": active_perps, 
                        "volume_24h": "high"
                    } 
                    universe_report = await self.agents.universe.analyze(broad_market_data)
                    selected_assets = universe_report.get("selected_pairs", [])
                    self._universe_cache = selected_assets
                    self._universe_cache_time = now_ts
                    self._universe_active_perps = active_perps
                except Exception as e:
                    self.services.logger.error(f"[Stage 1] Ошибка выбора Universe: {e}. Используем резервный список.")
                    selected_assets = getattr(self, "_universe_cache", []) or []
                    active_perps = getattr(self, "_universe_active_perps", []) or []
            else:
                selected_assets = list(self._universe_cache)
                active_perps = getattr(self, "_universe_active_perps", []) or []
                self.services.logger.info(f"[Stage 1] Universe cached (age {(now_ts - self._universe_cache_time)/60:.1f}m/60m): {', '.join(selected_assets)}")

        # Canonical normalization & mapping against active perps
        valid_symbols_map = {}
        if active_perps:
            for p in active_perps:
                sym = p.get("symbol", "")
                if sym:
                    valid_symbols_map[sym.upper()] = sym
                    base = sym.replace('/', '-').split('-')[0].upper()
                    valid_symbols_map[base] = sym
                    valid_symbols_map[f"{base}-USD"] = sym

        normalized_selected = []
        for s in selected_assets:
            if not isinstance(s, str):
                continue
            clean = s.strip().upper()
            base = clean.replace('/', '-').split('-')[0]
            if clean in valid_symbols_map:
                normalized_selected.append(valid_symbols_map[clean])
            elif f"{base}-USD" in valid_symbols_map:
                normalized_selected.append(valid_symbols_map[f"{base}-USD"])
            elif base in valid_symbols_map:
                normalized_selected.append(valid_symbols_map[base])
            elif not active_perps:
                # If active_perps unavailable, ensure standard BASE-USD
                normalized_selected.append(f"{base}-USD")

        selected_assets = list(dict.fromkeys(normalized_selected))

        # Fallback if LLM failed, returned empty, or all selected symbols were invalid
        if not selected_assets:
            if active_perps:
                selected_assets = [p["symbol"] for p in active_perps[:6]]
            else:
                selected_assets = ["BTC-USD", "ETH-USD", "SOL-USD", "XAUT-USD", "QQQ-USD"]
            selected_assets = list(dict.fromkeys(selected_assets))

        self.services.logger.info(f"🎯 Отобраны уникальные валидные активы для сканирования: {', '.join(selected_assets)}")
        portfolio_data = await self.services.trading_service.get_portfolio_summary()

        recent_lessons = self.agents.reflector.get_lessons(limit=5)
        if recent_lessons:
            print(f"🧠 [Memory] Загружено {len(recent_lessons)} уроков из прошлых сделок.")

        any_signal_sent = False
        scan_summaries = []  # Сводка по каждому активу для отчёта ручного /scan

        # QW Quiet Rest disabled: Bot runs 24/7 (48 cycles per day at 30 min intervals)

        # Фильтруем активы: не сканируем то, что уже открыто
        active_bases = {k.replace('/', '-').split('-')[0].upper() for k in self.services.trading_service.active_positions}
        for pos_v in self.services.trading_service.active_positions.values():
            if isinstance(pos_v, dict):
                v_sym = str(pos_v.get("symbol", "")).replace('/', '-').strip().upper()
                if v_sym:
                    active_bases.add(v_sym.split('-')[0].upper())
        selected_assets = [
            s for s in selected_assets 
            if s not in self.services.trading_service.active_positions 
            and s.replace('/', '-').split('-')[0].upper() not in active_bases
        ]

        # Приоритет для актива с подтвержденным откатом (PULLBACK_RETEST)
        retest_symbol = None
        retest_direction = None
        if getattr(self, "_priority_symbol", None):
            pri_sym = self._priority_symbol
            retest_symbol = pri_sym
            retest_direction = getattr(self, "_priority_direction", None)
            self._priority_symbol = None
            self._priority_direction = None
            pri_base = pri_sym.replace('/', '-').split('-')[0].upper()
            if pri_sym in selected_assets:
                selected_assets = [pri_sym] + [s for s in selected_assets if s != pri_sym]
                print(f"🎯 [Pullback Priority] {pri_sym} ({retest_direction or 'RETEST'}) перемещен в начало очереди анализа (PULLBACK_RETEST).")
            elif pri_sym not in self.services.trading_service.active_positions and pri_base not in active_bases:
                selected_assets = [pri_sym] + selected_assets
                print(f"🎯 [Pullback Priority] {pri_sym} ({retest_direction or 'RETEST'}) добавлен первым в очередь анализа (PULLBACK_RETEST).")

        # 🎯 Targeted Pullback Scan:
        # Если пробуждение произошло ради конкретного отката (retest_symbol), и с последнего
        # планового полного обхода вселенной прошло менее 25 минут, изолируем сканирование
        # исключительно этим тикером, экономя 35 000 - 50 000 токенов на остальных монетах.
        now_ts = time.time()
        if retest_symbol and (now_ts - getattr(self, "_last_full_scan_ts", 0.0) < 1500):
            # Point 4 Fix: Retain any other radar-triggered movers (e.g. fast momentum breakout) alongside retest_symbol
            retest_targets = [retest_symbol]
            extra_targets = [s for s in target_list if s != retest_symbol]
            retest_targets.extend(extra_targets)
            selected_assets = list(dict.fromkeys(retest_targets))
            self.services.logger.info(
                f"[System_Core] 🎯 Targeted Scan Mode: проверка {', '.join(selected_assets)} "
                f"(прошло менее 25 мин с полного сканирования, экономия токенов на остальных активах)."
            )
        else:
            self._last_full_scan_ts = now_ts

        # BLOCK 05: Re-filter selected_assets to strictly prevent scanning assets already open in active_positions
        selected_assets = [
            s for s in selected_assets 
            if s not in self.services.trading_service.active_positions 
            and s.replace('/', '-').split('-')[0].upper() not in active_bases
        ]
        self._last_universe_symbols = list(selected_assets)

        # ИТЕРАЦИЯ ПО ВСЕМ АКТИВАМ
        # ИТЕРАЦИЯ ПО ВСЕМ АКТИВАМ (Параллельный анализ кандидатов с Semaphore(3))
        candidate_sem = asyncio.Semaphore(3)
        candidate_tasks = [
            self.evaluate_candidate(
                symbol=sym,
                cycle_number=cycle_number,
                detected_regime=detected_regime,
                profile=profile,
                macro_cache=macro_cache,
                portfolio_data=portfolio_data,
                tracker=tracker,
                scan_summaries=scan_summaries,
                retest_symbol=retest_symbol,
                retest_direction=retest_direction,
                targeted_symbol=targeted_symbol,
                candidate_sem=candidate_sem
            )
            for sym in selected_assets
        ]
        results = await asyncio.gather(*candidate_tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, bool) and r:
                any_signal_sent = True
            elif isinstance(r, Exception):
                self.services.logger.error(f"[Pipeline] Ошибка при параллельном анализе кандидата: {r}", exc_info=True)

        if force_scan:
            assets_list = ", ".join(selected_assets)
            parts = [f"📋 SCAN RESULTS / РЕЗУЛЬТАТЫ СКАНИРОВАНИЯ\n\n🔍 Analyzed / Проанализированы: {assets_list}\n"]

            for item in scan_summaries:
                sym = item.get("symbol", "?")
                status = item.get("status", "?")

                # Если скан заблокирован на самом первом этапе (ScannerAgent)
                if status == "⛔ СКАН ЗАБЛОКИРОВАН":
                    reason = item.get("reason", "")
                    safe_reason = _escape_md(str(reason)[:200])
                    block = f"{'='*28}\n🪙 {sym} — {status}\n"
                    block += f"🔎 Scanner/Сканер: ОТКЛОНЁН\n   > {safe_reason}\n"
                    parts.append(block)
                    continue

                dec = item.get("decision", "N/A")
                conv = item.get("conviction", 0)
                scanner_st = item.get("scanner_status", "")
                scanner_rsn = item.get("scanner_reason")
                risk_ok = item.get("risk_approved", False)
                risk_rsn = item.get("risk_reason", "")
                ceo_rsn = item.get("ceo_reasoning", "")

                block = f"{'='*28}\n🪙 {sym} — {status}\n"
                block += f"📊 CEO: {dec} | Conviction/Уверенность: {conv}%\n"
                block += f"🔎 Scanner/Сканер: {scanner_st}\n"
                if scanner_rsn:
                    safe_rsn = _escape_md(str(scanner_rsn)[:200])
                    block += f"   > {safe_rsn}\n"
                risk_label = "✅ APPROVED / ОДОБРЕН" if risk_ok else "❌ REJECTED / ОТКЛОНЁН"
                block += f"🛡 Risk Manager / Риск-менеджер: {risk_label}\n"
                if not risk_ok and risk_rsn:
                    safe_risk = _escape_md(str(risk_rsn)[:200])
                    block += f"   > {safe_risk}\n"
                if ceo_rsn:
                    safe_ceo = _escape_md(str(ceo_rsn)[:200])
                    block += f"📝 {safe_ceo}\n"
                parts.append(block)

            # Проверяем, была ли одобрена хоть одна монета
            any_approved = any(item.get("risk_approved", False) for item in scan_summaries)
            if not any_approved:
                parts.append("\n💡 Сильных сигналов для входа не обнаружено. Бот продолжает мониторинг.")
            else:
                parts.append("\n🚀 Найден отличный сетап! Ордера отправлены на биржу.")

            scan_reply = "\n".join(parts)
            # Отправляем без Markdown чтобы избежать ошибок парсинга спецсимволов
            await self.services.tg_sender.send_message(scan_reply, parse_mode="")

        tok_stats = LLMClient.get_token_stats()
        print(f"\n=== ТОРГОВЫЙ ЦИКЛ №{cycle_number} УСПЕШНО ЗАВЕРШЕН ===")
        print(f"📊 [РАСХОД ТОКЕНОВ] За цикл: {tok_stats['cycle_tokens']:,} токенов | Всего за сессию: {tok_stats['total_tokens']:,} (Prompt: {tok_stats['total_prompt_tokens']:,}, Output: {tok_stats['total_completion_tokens']:,})")
        self.services.logger.info(f"[Tokens] Cycle #{cycle_number}: {tok_stats['cycle_tokens']:,} | Total Session: {tok_stats['total_tokens']:,}")




    async def run_sentinel_checks(self, is_background: bool = False):
        """
        Independent Stage 1.5 (TP/SL) and 1.6 (Sentinel) execution.
        Protected by singleflight mutex and 5-second debounce.
        """
        # 1. Если это фоновый тик и синхронизация уже идет — сразу пропускаем
        if is_background and self._sentinel_lock.locked():
            if hasattr(self.services.logger, "debug"):
                self.services.logger.debug("[Stage 1.5] Синхронизация уже выполняется основным циклом. Пропуск фонового тика.")
            return

        async with self._sentinel_lock:
            # 2. Защита от повторного запроса (Debounce): если другой поток только что
            # закончил синхронизацию (< 5 сек назад), используем его свежий стейт
            now_mono = time.monotonic()
            if (now_mono - self._last_sentinel_sync_ts) < 5.0:
                if hasattr(self.services.logger, "debug"):
                    self.services.logger.debug("[Stage 1.5] Стейт позиций синхронизирован < 5с назад. Повторный вызов пропущен.")
                return

            try:
                async def safe_reflect(reflector, closed_trd, context):
                    try:
                        await reflector.reflect(closed_trd, context)
                    except Exception as e:
                        self.services.logger.error(f"[ReflectorAgent] Error during background reflection: {e}")

                if hasattr(self.services.trading_service, "sync_with_exchange"):
                    if hasattr(self.services.logger, "debug"):
                        self.services.logger.debug("[Stage 1.5] Синхронизация состояний позиций с биржей...")
                    await self.services.trading_service.sync_with_exchange()

                active_symbols = list(self.services.trading_service.active_positions.keys())
                if active_symbols and hasattr(self.services.logger, "debug"):
                    self.services.logger.debug("[Stage 1.5] Keeper проверяет TP/SL для открытых позиций...")
                for symbol in active_symbols:
                    try:
                        market_data = await self.services.fetcher.fetch_all_market_data(symbol)
                        current_price = market_data.get("price_data", {}).get("current_price", 0)

                        closed_reports = await self.services.trading_service.check_and_update_positions(symbol, current_price)
                        for closed in closed_reports:
                            if hasattr(self.agents, "telegram") and hasattr(self.agents.telegram, "format_position_closed_message"):
                                closed_msg = self.agents.telegram.format_position_closed_message(closed)
                            else:
                                pnl_emoji = "🎉" if closed.get("pnl_usd", 0) >= 0 else "🔻"
                                closed_msg = (
                                    f"{pnl_emoji} *TRADE CLOSED / СДЕЛКА ЗАКРЫТА ({closed['triggered_by']})*\n\n"
                                    f"🪙 *Asset / Монета:* `{closed['symbol']}`\n"
                                    f"📊 *Direction / Направление:* `{closed['direction']}`\n"
                                    f"🎯 *Entry / Вход:* `${closed['entry_price']:,.2f}` ➔ *Exit / Выход:* `${closed['exit_price']:,.2f}`\n"
                                    f"💰 *PnL:* `${closed['pnl_usd']:,.2f}` (ROI: {closed.get('roi_pct', 0):+.2f}%)\n"
                                )
                            print(f"\n--- ЗАКРЫТИЕ ПОЗИЦИИ В TELEGRAM [{symbol}] ---")
                            print(closed_msg)
                            print("--------------------------------------------")
                            await self.services.tg_sender.send_message(closed_msg)
                            await self.services.tg_sender.broadcast_to_channel(closed_msg)
                            pnl_val = float(closed.get("net_pnl_usd", closed.get("pnl_usd", 0.0)) or 0.0)
                            out_tag = "WIN" if pnl_val > 0.001 else ("LOSS" if pnl_val < -0.001 else "BREAK_EVEN")
                            tracker.record_closed_trade(out_tag, pnl_val)
                            if getattr(self.agents.reflector, "enabled", False):
                                asyncio.create_task(safe_reflect(self.agents.reflector, closed, market_data))
                        
                        # СТАДИЯ 1.6: SENTINEL AGENT (PHASE 2) - DETERMINISTIC RISK CONTROL
                        if symbol in self.services.trading_service.active_positions:
                            pos = self.services.trading_service.active_positions[symbol]
                            if hasattr(self.services.logger, "debug"):
                                self.services.logger.debug(f"[Stage 1.6] Sentinel Agent оценивает актуальность SL для {symbol}...")
                            
                            # Fetch ATR (14-period ATR from indicators, fallback to 1% of price)
                            atr_value = market_data.get("indicators", {}).get("atr_14", 0)
                            if atr_value <= 0:
                                atr_value = current_price * 0.01
                                
                            profile_rules = self.agents.risk._get_profile_rules(getattr(self, '_effective_profile', getattr(config, "TRADING_PROFILE", "BALANCED")))
                            
                            sentinel_verdict = await self.agents.sentinel.analyze(pos, market_data, profile_rules, atr_value)
                            
                            new_sl = sentinel_verdict.get("new_sl")
                            new_state = sentinel_verdict.get("state")
                            reasoning = sentinel_verdict.get("reasoning")
                            
                            is_anti_bot_pos = bool(pos.get("strategy_mode") == "MEAN_REVERSION" or pos.get("is_anti_bot"))
                            if is_anti_bot_pos and new_state == "EXTREME_BLOWOUT_DEFENSE":
                                new_sl = None

                            if new_sl:
                                success = await self.services.trading_service.update_stop_loss(symbol, new_sl, new_protection_state=new_state)
                                if success:
                                    msg = (
                                        f"🛡 *SENTINEL UPDATE / ЗАЩИТА ПРИБЫЛИ*\n\n"
                                        f"🪙 *Asset / Монета:* `{symbol}`\n"
                                        f"🔄 *State / Статус:* `{new_state}`\n"
                                        f"🎯 *New SL / Новый стоп:* `${new_sl:.4f}`\n"
                                        f"📝 *Reason:* `{reasoning}`"
                                    )
                                    print(f"🛡 [Sentinel] {symbol} SL updated to {new_sl:.4f} ({new_state})")
                                    await self.services.tg_sender.send_message(msg)
                                
                    except Exception as e:
                        print(f"❌ Ошибка проверки позиции {symbol}: {e}")

                # Manage active copy-trading subscriber positions in background
                try:
                    if hasattr(self.services.trading_service, "dispatch_copy_trade_manage"):
                        await self.services.trading_service.dispatch_copy_trade_manage()
                except Exception as copy_manage_err:
                    if hasattr(self.services.logger, "debug"):
                        self.services.logger.debug(f"[CopyTrading] Sentinel manage check error: {copy_manage_err}")
            finally:
                self._last_sentinel_sync_ts = time.monotonic()

    async def check_fast_market_momentum(self) -> Tuple[bool, str, str]:
        """
        Lightweight deterministic radar (0 LLM tokens).
        Checks top assets for sharp breakdowns, price dumps, or momentum breakouts.
        Returns: (spike_detected, symbol, reason)
        """
        if self._cycle_running:
            return False, "", "Cycle currently running"

        now_ts = time.time()
        core_symbols = ["BTC-USD", "ETH-USD", "SOL-USD", "XAUT-USD", "QQQ-USD"]
        # Expand FastRadar to top selected universe assets (0 LLM token cost)
        universe_symbols = [s for s in getattr(self, "_last_universe_symbols", []) if isinstance(s, str)]
        radar_symbols = list(dict.fromkeys(core_symbols + universe_symbols[:5]))

        # Pre-check active positions and directional cluster counts
        active_positions = getattr(self.services.trading_service, "active_positions", {})
        active_bases = set()
        directional_counts = {"LONG": 0, "SHORT": 0}
        directional_risk_counts = {"LONG": 0, "SHORT": 0}
        if isinstance(active_positions, dict):
            for pos_k, p in active_positions.items():
                if isinstance(p, dict):
                    sym_raw = str(p.get("symbol") or pos_k or "").upper().replace('/', '-')
                    base_t = sym_raw.split('-')[0].strip() if sym_raw else ""
                    if base_t:
                        active_bases.add(base_t)
                    p_dir = str(p.get("direction", p.get("side", ""))).upper()
                    is_rf = is_risk_free_position(p)
                    if "LONG" in p_dir or "BUY" in p_dir:
                        directional_counts["LONG"] += 1
                        if not is_rf:
                            directional_risk_counts["LONG"] += 1
                    elif "SHORT" in p_dir or "SELL" in p_dir:
                        directional_counts["SHORT"] += 1
                        if not is_rf:
                            directional_risk_counts["SHORT"] += 1

        max_directional_risk = 2

        for symbol in radar_symbols:
            base_sym = symbol.split("-")[0].upper()
            # 1. Отсекаем уже открытые активы
            if symbol in active_positions or base_sym in active_bases:
                continue

            if now_ts < self._fast_radar_cooldowns.get(symbol, 0):
                continue

            try:
                ohlcv = await self.services.fetcher.fetch_ohlcv(symbol)
                candles = ohlcv.get("candles_20", []) if isinstance(ohlcv, dict) else []
                if len(candles) < 5:
                    continue

                current_price = float(ohlcv.get("current_price", 0.0) or candles[-1].get("close", 0.0))
                if current_price <= 0:
                    continue

                last_c = candles[-1]
                o1 = float(last_c.get("open", current_price))
                if o1 <= 0:
                    continue

                # 1. Price change in current candle (%)
                delta_pct = ((current_price - o1) / o1) * 100.0

                # 2. Volume Ratio vs recent average (с защитой от эффекта «молодой свечи»)
                hist_vols = [float(c.get("volume", 0.0)) for c in candles[-11:-1]]
                avg_vol = sum(hist_vols) / len(hist_vols) if hist_vols else 0.0

                cur_vol = float(last_c.get("volume", 0.0))
                curr_vol_ratio = (cur_vol / avg_vol) if avg_vol > 0 else 1.0

                prev_c = candles[-2] if len(candles) >= 2 else {}
                prev_vol = float(prev_c.get("volume", 0.0))
                prev_closed_vol_ratio = (prev_vol / avg_vol) if avg_vol > 0 else 1.0

                effective_vol_ratio = max(curr_vol_ratio, prev_closed_vol_ratio)

                # 3. Donchian breakdown / breakout
                lows = [float(c.get("low", 0.0)) for c in candles[-21:-1]]
                highs = [float(c.get("high", 0.0)) for c in candles[-21:-1]]
                donchian_low = min(lows) if lows else 0.0
                donchian_high = max(highs) if highs else 0.0

                from core.config import config
                is_anti_bot = bool(getattr(config, "ANTI_BOT_MODE", False))

                is_breakdown = (donchian_low > 0 and current_price < donchian_low and delta_pct <= -0.5) or (delta_pct <= -1.2) or (delta_pct <= -0.8 and effective_vol_ratio >= 1.8) or (is_anti_bot and delta_pct <= -0.65)
                is_breakout = (donchian_high > 0 and current_price > donchian_high and delta_pct >= 0.5) or (delta_pct >= 1.2) or (delta_pct >= 0.8 and effective_vol_ratio >= 1.8) or (is_anti_bot and delta_pct >= 0.65)

                if not (is_breakdown or is_breakout):
                    continue

                # 4. Определяем направление импульса
                impulse_dir = "SHORT" if is_breakdown else "LONG"

                # 5. Не будим пайплайн, если слоты этого направления заняты (макс 2 с риском, до 3 если 1+ в БУ)
                max_dir_total = 3 if directional_counts.get(impulse_dir, 0) > directional_risk_counts.get(impulse_dir, 0) else 2
                if directional_counts.get(impulse_dir, 0) >= max_dir_total or directional_risk_counts.get(impulse_dir, 0) >= max_directional_risk:
                    continue

                # 5.5. Wash-Volume Rejection (Защита от поинт-фармеров Nado DEX):
                # Если volume_ratio > 2.5, но изменение OI < 0.15% и тело свечи < 0.25 * ATR — фейковый всплеск
                oi_change = float(ohlcv.get("oi_change_pct", 0.0) or (ohlcv.get("derivatives_data") or {}).get("oi_change_pct", 0.0) or 0.0)
                candle_body = abs(float(last_c.get("close", current_price)) - float(last_c.get("open", current_price)))
                radar_atr = float(ohlcv.get("atr_14", 0.0) or (ohlcv.get("indicators") or {}).get("atr_14", 0.0) or 0.0)
                if radar_atr <= 0 and len(candles) >= 14:
                    radar_atr = sum(float(c.get("high", 0.0)) - float(c.get("low", 0.0)) for c in candles[-14:]) / 14.0
                is_wash_volume = (effective_vol_ratio > 2.5) and (abs(oi_change) < 0.15) and (radar_atr > 0 and candle_body < 0.25 * radar_atr)
                if is_wash_volume:
                    if hasattr(self.services.logger, "info"):
                        self.services.logger.info(
                            f"[FastRadar] 🛑 Wash-Volume Rejection for {symbol}: Vol={effective_vol_ratio:.2f}x > 2.5, "
                            f"flat OI ({oi_change:+.2f}%), candle body {candle_body:.4f} < 0.25*ATR. Skipping fakeout."
                        )
                    continue

                # 6. Проверка объема: требуем vol_ratio >= 1.25x (или экстремальный ценовой импульс >= 1.2%)
                is_volume_confirmed = (effective_vol_ratio >= 1.25) or (abs(delta_pct) >= 1.20)
                is_predator_fakeout = is_anti_bot and (abs(delta_pct) >= 0.65)

                if not is_volume_confirmed and not is_predator_fakeout:
                    if hasattr(self.services.logger, "debug"):
                        self.services.logger.debug(
                            f"[FastRadar] Пропуск импульса {symbol} ({delta_pct:+.2f}%): "
                            f"недостаточный объем (Vol={effective_vol_ratio:.2f}x < 1.25x)."
                        )
                    continue

                self._fast_radar_cooldowns[symbol] = now_ts + 600  # 10m cooldown
                if is_predator_fakeout and not is_volume_confirmed:
                    return True, symbol, f"PREDATOR_FAKEOUT_SPIKE (Δ={delta_pct:.2f}%, Vol={effective_vol_ratio:.1f}x)"
                if is_breakdown:
                    return True, symbol, f"MOMENTUM_BREAKDOWN (Δ={delta_pct:.2f}%, Vol={effective_vol_ratio:.1f}x)"
                elif is_breakout:
                    return True, symbol, f"MOMENTUM_BREAKOUT (Δ={delta_pct:.2f}%, Vol={effective_vol_ratio:.1f}x)"
            except Exception as e:
                self.services.logger.debug(f"[FastRadar] Error checking {symbol}: {e}")

        return False, "", ""

    def _record_candidate_snapshot(
        self,
        symbol: str,
        cycle_number: int,
        macro_regime: str,
        profile: str,
        stage: str,
        final_action: str,
        rejection_tag: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        strategy_profile: Optional[Any] = None,
        analyst_reports: Optional[List[Dict[str, Any]]] = None,
        debate_info: Optional[Dict[str, Any]] = None,
        ceo_verdict: Optional[Dict[str, Any]] = None,
        final_trade_decision: Optional[Any] = None,
        risk_verdict: Optional[Dict[str, Any]] = None,
        execution_status: Optional[str] = None,
        trade_success: Optional[bool] = None,
        actual_fill_price: Optional[float] = None,
        market_data: Optional[Dict[str, Any]] = None,
        min_conviction: Optional[int] = None,
        candidate_id: Optional[str] = None
    ):
        """
        Builds and logs a structured Decision Pipeline Snapshot to diagnostics tracker.
        Enables offline replay tests and historical funnel verification (Audit Point 8).
        """
        now_ts = time.time()
        iso_str = datetime.datetime.now(datetime.timezone.utc).isoformat()
        resolved_candidate_id = candidate_id or f"{symbol}:{cycle_number}"
        resolved_min_conv = min_conviction or (getattr(final_trade_decision, "min_conviction", None) if final_trade_decision else None)

        snapshot = {
            "timestamp": now_ts,
            "iso_time": iso_str,
            "candidate_id": resolved_candidate_id,
            "is_fallback_candidate_id": (candidate_id is None),
            "cycle_number": cycle_number,
            "symbol": symbol,
            "macro_regime": macro_regime,
            "trading_profile": profile,
            "stage": stage,
            "final_action": final_action,
            "rejection_tag": rejection_tag,
            "rejection_reason": rejection_reason,
            "min_conviction": resolved_min_conv
        }

        if market_data and isinstance(market_data, dict):
            indicators = market_data.get("indicators") or {}
            price_data = market_data.get("price_data") or {}
            derivatives = market_data.get("derivatives_data") or {}
            def _safe_float(val: Any) -> Optional[float]:
                if val is None:
                    return None
                try:
                    f = float(val)
                    return f if math.isfinite(f) else None
                except (ValueError, TypeError):
                    return None

            # Explicit presence check for current price rather than truthiness (Audit Point 6)
            raw_cur_price = price_data.get("current_price")
            if raw_cur_price is None:
                raw_cur_price = market_data.get("current_price")
            cur_price_val = _safe_float(raw_cur_price)
            if cur_price_val is not None and cur_price_val <= 0.0:
                cur_price_val = None

            raw_dh = indicators.get("donchian_high")
            raw_dl = indicators.get("donchian_low")
            raw_vol = indicators.get("volume_spike_pct")
            raw_atr = indicators.get("atr_pct")
            raw_bb = indicators.get("bb_position_pct") if "bb_position_pct" in indicators else indicators.get("bb_pos")
            raw_ema = indicators.get("ema_20")
            raw_rsi = indicators.get("rsi_14") if indicators.get("rsi_14") is not None else indicators.get("rsi")
            # Preserve genuine 0.0 vs None for missing/unreported funding rate (Audit Point 6)
            raw_funding = derivatives.get("funding_rate_hourly", derivatives.get("funding_rate"))
            funding_val = _safe_float(raw_funding)

            snapshot["market_guard_inputs"] = {
                "current_price": cur_price_val,
                "donchian_high": _safe_float(raw_dh),
                "donchian_low": _safe_float(raw_dl),
                "volume_spike_pct": _safe_float(raw_vol),
                "atr_pct": _safe_float(raw_atr),
                "bb_position_pct": _safe_float(raw_bb),
                "ema_20": _safe_float(raw_ema),
                "rsi_14": _safe_float(raw_rsi),
                "adx_14": _safe_float(indicators.get("adx_14") or indicators.get("adx")),
                "atr_14": _safe_float(indicators.get("atr_14") or indicators.get("atr")),
                "rvol": _safe_float(indicators.get("rvol")),
                "macro_box_pos_pct": _safe_float(indicators.get("macro_box_pos_pct")),
                "low_48h": _safe_float(indicators.get("low_48h")),
                "high_48h": _safe_float(indicators.get("high_48h")),
                "candles_20": (market_data.get("price_data") or {}).get("candles_20") or [],
                "funding_rate": funding_val,
                "is_pullback_retest": bool(market_data.get("is_pullback_retest", False)),
                "multi_timeframe": market_data.get("multi_timeframe") or {},
                "algo_signals": indicators.get("algo_signals") or {},
                "asset_return_24h": _safe_float(indicators.get("asset_return_24h")),
                "rs_divergence": _safe_float(indicators.get("rs_divergence"))
            }
        if strategy_profile:
            snapshot["router"] = {
                "strategy_mode": getattr(strategy_profile, "strategy_mode", None),
                "direction_bias": getattr(strategy_profile, "direction_bias", None),
                "has_directional_signal": getattr(strategy_profile, "has_directional_signal", None),
                "reasoning": getattr(strategy_profile, "reasoning", None)
            }
        if analyst_reports:
            snapshot["analysts"] = {
                r.get("agent_name", f"agent_{i}"): {
                    "signal": r.get("signal"),
                    "confidence": r.get("confidence")
                }
                for i, r in enumerate(analyst_reports) if isinstance(r, dict)
            }
        if debate_info:
            snapshot["debate"] = debate_info
        if ceo_verdict:
            snapshot["ceo"] = {
                "decision": ceo_verdict.get("decision"),
                "conviction": ceo_verdict.get("conviction"),
                "directional_confidence": ceo_verdict.get("directional_confidence"),
                "entry_quality": ceo_verdict.get("entry_quality"),
                "raw_score": ceo_verdict.get("raw_score"),
                "deterministic_score": ceo_verdict.get("deterministic_score"),
                "risk_breakdown": ceo_verdict.get("risk_breakdown", {}),
                "trade_action": ceo_verdict.get("trade_action"),
                "reasoning": ceo_verdict.get("reasoning_en", "")
            }
        if final_trade_decision:
            snapshot["guard"] = {
                "action": getattr(final_trade_decision, "trade_action", None),
                "decision": getattr(final_trade_decision, "decision", None),
                "conviction": getattr(final_trade_decision, "conviction", None),
                "reason": getattr(final_trade_decision, "guard_reason", None),
                "is_actionable": getattr(final_trade_decision, "is_actionable", None),
                "guard_status": getattr(final_trade_decision, "guard_status", None),
                "rejection_tag": getattr(final_trade_decision, "rejection_tag", None)
            }
        if risk_verdict:
            approved_risk_val = float(risk_verdict.get("approved_risk_usd") or risk_verdict.get("risk_amount_usd") or 0.0)
            snapshot["risk"] = {
                "approved": risk_verdict.get("approved"),
                "notional_size_usd": risk_verdict.get("notional_size_usd", 0),
                "cohort": risk_verdict.get("cohort", "UNKNOWN"),
                "leverage": risk_verdict.get("leverage", 10),
                "take_profit_price": risk_verdict.get("take_profit_price", 0),
                "stop_loss_price": risk_verdict.get("stop_loss_price", 0),
                "approved_risk_usd": approved_risk_val,
                "reasoning": risk_verdict.get("reasoning", "")
            }
        if execution_status is not None:
            snapshot["execution"] = {
                "status": execution_status,
                "trade_success": bool(trade_success),
                "fill_price": actual_fill_price
            }
        tracker.record_decision_snapshot(snapshot)

    def register_pullback_candidate(
        self,
        symbol: str,
        decision: str,
        current_price: float,
        directional_conf: int,
        conviction: int,
        strategy_mode: str,
        market_data: Dict[str, Any],
        ceo_verdict: Dict[str, Any],
        strategy_profile: Any,
        reason: str = "",
        ttl_seconds: int = 5400,  # 90 minutes (6 x 15m candles)
        target_pullback_price: Optional[float] = None
    ):
        """
        Registers a high-conviction setup where price is temporarily extended from base (WAIT_FOR_PULLBACK).
        Monitors lightweight live price (0 LLM tokens) in background fast radar loop.
        """
        from core.config import config
        if strategy_mode == "MEAN_REVERSION" or getattr(config, "ANTI_BOT_MODE", False) is True:
            return

        indicators = market_data.get("indicators", {}) if isinstance(market_data, dict) else {}
        ema_20 = float(indicators.get("ema_20") or 0.0)
        atr_14 = float(indicators.get("atr_14") or 0.0)
        swing_high_15m = float(indicators.get("swing_high_15m") or indicators.get("high_48h") or 0.0)
        swing_low_15m = float(indicators.get("swing_low_15m") or indicators.get("low_48h") or 0.0)
        min_pullback_dist = max(0.5 * atr_14, current_price * 0.004) if atr_14 > 0 else (current_price * 0.008)
        inval_dist = 1.2 * atr_14 if atr_14 > 0 else (current_price * 0.015)

        # Mathematical Inverse Solver P* Integration
        if target_pullback_price is None or target_pullback_price <= 0:
            from agents.risk_manager import solve_optimal_pullback_entry, get_normalized_atr_pct
            norm_atr_pct = get_normalized_atr_pct(market_data, current_price)
            max_sl_pct = max(1.25, min(3.50, 1.85 * norm_atr_pct))

            struct_sl = (swing_low_15m - (0.30 * atr_14)) if decision == "LONG" else (swing_high_15m + (0.30 * atr_14))
            tentative_tp_dist = max(atr_14 * 2.5, current_price * 0.035)
            tentative_tp = current_price + tentative_tp_dist if decision == "LONG" else current_price - tentative_tp_dist

            p_star = solve_optimal_pullback_entry(
                direction=decision,
                current_price=current_price,
                structural_sl=struct_sl,
                target_tp=tentative_tp,
                atr_15m=atr_14,
                max_sl_dist_pct=max_sl_pct,
                max_risk_usd=float(getattr(config, "MAX_RISK_PER_TRADE_USD", 2.0) or 2.0),
                min_notional_usd=100.0,
                min_net_rr=1.40,
                taker_fee_pct=0.0005
            )
            if p_star is not None:
                target_pullback_price = p_star
            else:
                if decision == "LONG":
                    target_pullback_price = round(
                        min(ema_20, current_price - min_pullback_dist) if (ema_20 > 0 and ema_20 < current_price) else (current_price - min_pullback_dist),
                        6
                    )
                else:  # SHORT
                    target_pullback_price = round(
                        max(ema_20, current_price + min_pullback_dist) if (ema_20 > current_price) else (current_price + min_pullback_dist),
                        6
                    )

        if decision == "LONG":
            raw_inval = target_pullback_price - inval_dist
            if swing_low_15m > 0:
                invalidation_price = round(min(raw_inval, swing_low_15m - 0.30 * atr_14), 6)
            else:
                invalidation_price = round(raw_inval, 6)
        else:  # SHORT
            raw_inval = target_pullback_price + inval_dist
            if swing_high_15m > 0:
                invalidation_price = round(max(raw_inval, swing_high_15m + 0.30 * atr_14), 6)
            else:
                invalidation_price = round(raw_inval, 6)

        now_ts = time.time()
        import datetime
        added_str = datetime.datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S")
        cand_reason = reason or (ceo_verdict.get("reasoning", "") if isinstance(ceo_verdict, dict) else "")
        self._pullback_watchlist[symbol] = {
            "symbol": symbol,
            "direction": decision,
            "signal_price": current_price,
            "target_pullback_price": target_pullback_price,
            "target_entry": target_pullback_price,
            "invalidation_price": invalidation_price,
            "atr_15m": atr_14,
            "directional_conf": directional_conf,
            "conviction": conviction,
            "strategy_mode": strategy_mode,
            "reason": cand_reason,
            "created_at": now_ts,
            "added_at": added_str,
            "expires_at": now_ts + ttl_seconds,
            "ttl_seconds": ttl_seconds,
            "status": "WATCHING"
        }
        self._save_pullback_watchlist()

        print(f"👁️ [Pullback Watchlist] {symbol} добавлен в мониторинг отката ({decision}): "
              f"Сигнальная цена ${current_price:,.2f} -> Цель отката ~${target_pullback_price:,.2f} "
              f"(Инвалидация: ${invalidation_price:,.2f}, TTL: {int(ttl_seconds/60)} мин)")
        self.services.logger.info(
            f"[PullbackWatchlist] Added {symbol} ({decision}). Signal: {current_price}, "
            f"Target: {target_pullback_price}, Invalidation: {invalidation_price}, TTL: {ttl_seconds}s"
        )

    def remove_pullback_candidate(self, symbol: str, reason: str = "позиция открыта в пайплайне") -> bool:
        """Удаляет актив (по полному и базовому тикеру) из вотчлиста отката."""
        if not symbol or not self._pullback_watchlist:
            return False

        base_target = symbol.split("-")[0].upper()
        keys_to_remove = [
            k for k in self._pullback_watchlist.keys()
            if k.upper() == symbol.upper() or k.split("-")[0].upper() == base_target
        ]

        for k in keys_to_remove:
            self._pullback_watchlist.pop(k, None)
            self.services.logger.info(f"[PullbackWatchlist] 🧹 {k} удален из мониторинга отката ({reason}).")

        if keys_to_remove:
            self._save_pullback_watchlist()
        return bool(keys_to_remove)

    @staticmethod
    def check_cross_asset_reversal_breadth(
        universe_market_data: Dict[str, Any],
        macro_regime: str = ""
    ) -> str:
        """
        Module C: Cross-Asset Breadth Squeeze Detector.
        Evaluates structural reversal breadth across monitored pairs (BTC, ETH, SOL, BNB, ZEC, HYPE, LIT):
        - If BTC-USD AND ETH-USD both exhibit is_bullish_reversal == True (or price > ema_20_15m with bullish momentum),
          OR if >= 4 out of 7 pairs simultaneously trigger is_bullish_reversal == True:
            Returns 'BULLISH_RECOVERY'.
        - Symmetrically, if BTC-USD AND ETH-USD both exhibit is_bearish_reversal == True (or price < ema_20_15m with bearish momentum),
          OR if >= 4 out of 7 pairs trigger is_bearish_reversal == True:
            Returns 'BEARISH_FLUSH'.
        - Otherwise returns 'NEUTRAL'.
        """
        if not universe_market_data or not isinstance(universe_market_data, dict):
            return "NEUTRAL"

        from core.deterministic_guard import DeterministicGuard

        monitored_pairs = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "ZEC-USD", "HYPE-USD", "LIT-USD"]

        pair_data_map = {}
        for target in monitored_pairs:
            base = target.split("-")[0].upper()
            data = (
                universe_market_data.get(target)
                or universe_market_data.get(f"{base}-USD")
                or universe_market_data.get(base)
                or universe_market_data.get(target.lower())
            )
            if isinstance(data, dict):
                pair_data_map[target] = data

        bullish_count = 0
        bearish_count = 0

        pair_states = {}
        for target, data in pair_data_map.items():
            reports = data.get("analyst_reports") or data.get("valid_reports") or data.get("reports")
            rev_state = DeterministicGuard.evaluate_structural_reversal_state(
                symbol_data=data,
                analyst_reports=reports,
                macro_regime=macro_regime
            )
            is_bull = bool(rev_state.get("is_bullish_reversal", False))
            is_bear = bool(rev_state.get("is_bearish_reversal", False))

            # Check price vs ema_20_15m with momentum
            indicators = data.get("indicators") or {}
            cur_p = float((data.get("price_data") or {}).get("current_price") or indicators.get("current_price") or 0.0)
            ema_15m = float(indicators.get("ema_20_15m") or indicators.get("ema_20") or 0.0)
            rsi = float(indicators.get("rsi_15m") or indicators.get("rsi_14") or 50.0)
            c_close = float(indicators.get("last_closed_candle_close", cur_p))
            c_open = float(indicators.get("candle_open", cur_p))

            bull_mom = (cur_p > ema_15m > 0.0) and ((c_close > c_open) or (rsi > 50.0))
            bear_mom = (cur_p < ema_15m and ema_15m > 0.0) and ((c_close < c_open) or (rsi < 50.0))

            pair_states[target] = {
                "is_bull": is_bull,
                "is_bear": is_bear,
                "bull_mom": bull_mom,
                "bear_mom": bear_mom
            }
            if is_bull or bull_mom:
                bullish_count += 1
            if is_bear or bear_mom:
                bearish_count += 1

        btc_state = pair_states.get("BTC-USD", {})
        eth_state = pair_states.get("ETH-USD", {})

        leaders_bullish = bool(
            (btc_state.get("is_bull") or btc_state.get("bull_mom"))
            and (eth_state.get("is_bull") or eth_state.get("bull_mom"))
        )
        leaders_bearish = bool(
            (btc_state.get("is_bear") or btc_state.get("bear_mom"))
            and (eth_state.get("is_bear") or eth_state.get("bear_mom"))
        )

        if leaders_bullish and not leaders_bearish:
            return "BULLISH_RECOVERY"
        elif leaders_bearish and not leaders_bullish:
            return "BEARISH_FLUSH"
        elif bullish_count >= 4 and bearish_count < 4:
            return "BULLISH_RECOVERY"
        elif bearish_count >= 4 and bullish_count < 4:
            return "BEARISH_FLUSH"

        return "NEUTRAL"

    def purge_watchlist_on_breadth_shift(self, breadth_shift: str) -> List[str]:
        """
        Module C: Automatic PullbackWatchlist Directional Purge on Breadth Shift.
        - When market_breadth_shift == 'BULLISH_RECOVERY', purge all SHORT setups from watchlist.
        - When market_breadth_shift == 'BEARISH_FLUSH', purge all LONG setups from watchlist.
        """
        purged = []
        if not self._pullback_watchlist:
            return purged

        shift_clean = str(breadth_shift or "").upper().strip()
        if shift_clean == "BULLISH_RECOVERY":
            for sym, item in list(self._pullback_watchlist.items()):
                if str(item.get("direction", "")).upper() == "SHORT":
                    reason = "Market-wide BULLISH_RECOVERY breadth shift detected (U-turn reversal, not a local pullback)."
                    print(f"🛑 [PullbackWatchlist] Invalidated {sym} (SHORT): {reason}")
                    if hasattr(self, "services") and hasattr(self.services, "logger") and self.services.logger:
                        self.services.logger.info(f"[PullbackWatchlist] Invalidated {sym} (SHORT): {reason}")
                    self._pullback_watchlist.pop(sym, None)
                    purged.append(sym)
        elif shift_clean == "BEARISH_FLUSH":
            for sym, item in list(self._pullback_watchlist.items()):
                if str(item.get("direction", "")).upper() == "LONG":
                    reason = "Market-wide BEARISH_FLUSH breadth shift detected (market-wide dump, not a local pullback)."
                    print(f"🛑 [PullbackWatchlist] Invalidated {sym} (LONG): {reason}")
                    if hasattr(self, "services") and hasattr(self.services, "logger") and self.services.logger:
                        self.services.logger.info(f"[PullbackWatchlist] Invalidated {sym} (LONG): {reason}")
                    self._pullback_watchlist.pop(sym, None)
                    purged.append(sym)

        if purged:
            self._save_pullback_watchlist()
        return purged

    async def check_pullback_watchlist(self) -> Tuple[bool, str, str]:
        """
        Lightweight continuous pullback monitor (0 LLM tokens).
        Executed every 45-60s in background fast radar loop.
        
        Checks watchlist symbols:
        1. Cleans up candidates that are already open in active_positions.
        2. Skips wake-up if directional cluster cap (2/2) for the candidate's direction is full.
        3. Cancels/expires stale signals (> 90 min / 5400s).
        4. Cancels signals if price invalidates thesis (breaks invalidation level).
        5. If pullback occurred (price touched pullback target zone), triggers immediate re-test!
        
        Returns: (triggered: bool, symbol: str, reason: str)
        """
        if not self._pullback_watchlist:
            return False, "", ""

        if self._cycle_running:
            return False, "", "Cycle currently running"

        # Pre-check active positions and directional counts (F-07 Fix: Recognize Risk-Free BE Slots)
        active_positions = getattr(self.services.trading_service, "active_positions", {})
        active_bases = set()
        active_counts = {"LONG": 0, "SHORT": 0}
        from agents.risk_manager import RiskManager

        if isinstance(active_positions, dict):
            for pos_k, p in active_positions.items():
                if isinstance(p, dict):
                    sym_raw = str(p.get("symbol") or pos_k or "").upper().replace('/', '-')
                    base_t = sym_raw.split('-')[0].strip() if sym_raw else ""
                    if base_t:
                        active_bases.add(base_t)
                    # Risk-free position (BE or trailing in profit) does NOT consume capital risk slots
                    if RiskManager.is_risk_free_position(p):
                        continue
                    p_dir = str(p.get("direction", p.get("side", ""))).upper()
                    if "LONG" in p_dir or "BUY" in p_dir:
                        active_counts["LONG"] += 1
                    elif "SHORT" in p_dir or "SELL" in p_dir:
                        active_counts["SHORT"] += 1

        now_ts = time.time()
        symbols_to_delete = []

        for symbol, item in list(self._pullback_watchlist.items()):
            base_sym = symbol.split("-")[0].upper()
            # 0. If position is already open for this asset, remove and skip
            if symbol in active_positions or base_sym in active_bases:
                self.services.logger.info(
                    f"[PullbackWatchlist] 🧹 {symbol} уже находится в активных позициях. Удален из мониторинга."
                )
                symbols_to_delete.append(symbol)
                continue

            # 1. Stale signal check (TTL Expiration)
            if now_ts >= item["expires_at"]:
                elapsed_min = int((now_ts - item["created_at"]) / 60)
                print(f"🗑️ [Pullback Watchlist] Сигнал {symbol} ({item['direction']}) устарел ({elapsed_min} мин >= {int(item['ttl_seconds']/60)} мин). Удален.")
                self.services.logger.info(f"[PullbackWatchlist] Stale signal expired for {symbol}. Removed.")
                symbols_to_delete.append(symbol)
                continue

            direction = item["direction"]

            # 2. Directional Cluster Cap Check: if 2/2 slots for direction already full, do not wake pipeline
            target_dir = str(direction).upper()
            if active_counts.get(target_dir, 0) >= 2:
                # Do not delete yet (thesis might still be active), but do not poll price or wake pipeline
                continue

            # Fetch fresh current price (0 LLM tokens)
            try:
                ohlcv = await self.services.fetcher.fetch_ohlcv(symbol)
                current_price = float(ohlcv.get("current_price", 0.0) or (ohlcv.get("candles_20", [{}])[-1].get("close", 0.0)))
                if current_price <= 0:
                    continue
            except Exception as e:
                self.services.logger.debug(f"[PullbackWatchlist] Error fetching price for {symbol}: {e}")
                continue

            target_price = item["target_pullback_price"]
            inv_price = item["invalidation_price"]

            # 3. Invalidation check
            if direction == "LONG" and current_price < inv_price:
                print(f"🛑 [Pullback Watchlist] Сетап {symbol} (LONG) инвалидирован: цена (${current_price:,.2f}) пробила уровень инвалидации (${inv_price:,.2f}). Удален.")
                self.services.logger.info(f"[PullbackWatchlist] Setup invalidated for {symbol} LONG. Removed.")
                symbols_to_delete.append(symbol)
                continue
            elif direction == "SHORT" and current_price > inv_price:
                print(f"🛑 [Pullback Watchlist] Сетап {symbol} (SHORT) инвалидирован: цена (${current_price:,.2f}) пробила уровень инвалидации (${inv_price:,.2f}). Удален.")
                self.services.logger.info(f"[PullbackWatchlist] Setup invalidated for {symbol} SHORT. Removed.")
                symbols_to_delete.append(symbol)
                continue

            # 3.1 Individual symbol structural reversal invalidation
            try:
                from core.deterministic_guard import DeterministicGuard
                sym_rev = DeterministicGuard.evaluate_structural_reversal_state(
                    symbol_data={"price_data": ohlcv, "current_price": current_price}
                )
                if direction == "SHORT" and sym_rev.get("is_bullish_reversal"):
                    print(f"🛑 [Pullback Watchlist] Сетап {symbol} (SHORT) инвалидирован: обнаружен бычий слом структуры (Bullish CHoCH). Удален.")
                    self.services.logger.info(f"[PullbackWatchlist] Setup invalidated for {symbol} SHORT: Bullish CHoCH detected. Removed.")
                    symbols_to_delete.append(symbol)
                    continue
                elif direction == "LONG" and sym_rev.get("is_bearish_reversal"):
                    print(f"🛑 [Pullback Watchlist] Сетап {symbol} (LONG) инвалидирован: обнаружен медвежий слом структуры (Bearish CHoCH). Удален.")
                    self.services.logger.info(f"[PullbackWatchlist] Setup invalidated for {symbol} LONG: Bearish CHoCH detected. Removed.")
                    symbols_to_delete.append(symbol)
                    continue
            except Exception as rev_err:
                self.services.logger.debug(f"[PullbackWatchlist] Reversal check error for {symbol}: {rev_err}")

            # 4. Pullback check: dynamic corridor target_price ± 0.25 * ATR_15m
            signal_price = float(item.get("signal_price", 0.0) or item.get("initial_price", current_price))
            atr_15m = float(item.get("atr_15m") or item.get("atr_14") or 0.0)
            if atr_15m <= 0:
                atr_15m = current_price * 0.015
            corridor_band = 0.25 * atr_15m
            corridor_low = target_price - corridor_band
            corridor_high = target_price + corridor_band

            # Dynamic entry corridor: target_price ± 0.25 * ATR_15m
            in_corridor = (corridor_low <= current_price <= corridor_high)

            # Fast wick prick detection from latest candle between ticks
            candle = ohlcv.get("candles_20", [{}])[-1] if (isinstance(ohlcv.get("candles_20"), list) and ohlcv.get("candles_20")) else {}
            c_low = float(candle.get("low", current_price) or current_price)
            c_high = float(candle.get("high", current_price) or current_price)

            wick_prick = False
            if direction == "LONG" and (c_low <= corridor_high) and (current_price <= corridor_high + corridor_band) and (current_price >= corridor_low):
                wick_prick = True
            elif direction == "SHORT" and (c_high >= corridor_low) and (current_price >= corridor_low - corridor_band) and (current_price <= corridor_high):
                wick_prick = True

            pullback_hit = in_corridor or wick_prick

            if pullback_hit:
                print(f"\n🎯 [Pullback Watchlist] ОТКАТ ПРОИЗОШЕЛ! {symbol} ({direction}): "
                      f"Текущая цена ${current_price:,.2f} в зоне коридора [${corridor_low:,.2f} - ${corridor_high:,.2f}] "
                      f"(Цель ~${target_price:,.2f} ± 0.25*ATR ${corridor_band:,.2f})!")
                self.services.logger.info(
                    f"[PullbackWatchlist] Pullback confirmed for {symbol} ({direction}) at {current_price}. "
                    f"In corridor [{corridor_low:.4f} - {corridor_high:.4f}] around target {target_price:.4f}. Triggering entry retest."
                )
                symbols_to_delete.append(symbol)
                self._priority_symbol = symbol
                self._priority_direction = direction
                # Store full context for CEO Agent retest memory:
                self._pullback_context[symbol] = {
                    "signal_price": signal_price,
                    "target_pullback_price": target_price,
                    "invalidation_price": inv_price,
                    "direction": direction,
                    "directional_confidence": item.get("directional_confidence") or item.get("conviction") or item.get("original_dir_conf", 80),
                    "created_at": item.get("created_at", now_ts),
                }
                for s in symbols_to_delete:
                    self._pullback_watchlist.pop(s, None)
                self._save_pullback_watchlist()
                return True, symbol, f"PULLBACK_RETEST ({direction} at ${current_price:,.2f}, target was ${target_price:,.2f})"

        if symbols_to_delete:
            for s in symbols_to_delete:
                self._pullback_watchlist.pop(s, None)
            self._save_pullback_watchlist()

        return False, "", ""


Pipeline = TradingPipeline
check_cross_asset_reversal_breadth = TradingPipeline.check_cross_asset_reversal_breadth

```

---

## FILE: python/core/data_quality_guard.py

```python
import time
import math
from typing import Dict, Any, Tuple, Optional
from core.logger import TradeLogger

class DataQualityGuard:
    """
    Deterministic system component that validates raw market data before it reaches the ScannerAgent or AI.
    Ensures that the LLMs never hallucinate on stale, broken, or mathematically impossible data.
    """
    def __init__(self, logger: Optional[TradeLogger] = None):
        self.logger = logger
        
        # TTL Thresholds in seconds
        self.MAX_PRICE_AGE = 60
        self.MAX_ORDER_BOOK_AGE = 60
        self.MAX_OHLCV_AGE = 300
        self.MAX_FUNDING_AGE = 600
        self.MAX_OI_AGE = 600
        
        # Upper sanity bound for funding rate (allow up to 200% for extreme crypto/testnet conditions, reject true API corruptions)
        self.MAX_FUNDING_RATE = 2.0 
        self.EPSILON = 1e-8

    def _safe_float(self, val: Any) -> Optional[float]:
        """Safely parses a value to a finite float, returning None if invalid."""
        if val is None:
            return None
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except (ValueError, TypeError):
            return None

    def _to_timestamp_sec(self, ts: Any) -> Optional[float]:
        """Converts timestamp in seconds or milliseconds to Unix seconds."""
        ts_f = self._safe_float(ts)
        if ts_f is None or ts_f <= 0:
            return None
        # If timestamp is > 1e11, it's in milliseconds (e.g. 1.7e12)
        if ts_f > 1e11:
            return ts_f / 1000.0
        return ts_f

    def validate(self, symbol: str, market_data: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Runs all Data Quality Checks.
        Returns: (is_valid, reason)
        Guaranteed never to raise unhandled exceptions.
        """
        try:
            if not market_data or not isinstance(market_data, dict):
                return False, "EMPTY_MARKET_DATA"
                
            current_time_sec = time.time()

            # 1. Price Freshness & Finite
            price_data = market_data.get("price_data")
            if not isinstance(price_data, dict) or not price_data:
                return False, "MISSING_PRICE_DATA"
                
            current_price = self._safe_float(price_data.get("current_price"))
            if current_price is None or current_price <= 0:
                return False, "INVALID_CURRENT_PRICE"
                
            # Optional price timestamp freshness check
            price_ts = self._to_timestamp_sec(price_data.get("timestamp"))
            if not price_ts:
                candles_20 = price_data.get("candles_20")
                if isinstance(candles_20, list) and candles_20:
                    price_ts = self._to_timestamp_sec(candles_20[-1].get("timestamp"))
            
            if price_ts:
                age_sec = current_time_sec - price_ts
                if age_sec > self.MAX_PRICE_AGE or age_sec < -60:
                    return False, f"STALE_PRICE_DATA (Age: {age_sec:.1f}s)"

            # 2. Order Book Integrity
            orderbook = market_data.get("order_book_data")
            if not isinstance(orderbook, dict) or not orderbook:
                return False, "MISSING_ORDER_BOOK"
                
            best_bid = self._safe_float(orderbook.get("best_bid"))
            best_ask = self._safe_float(orderbook.get("best_ask"))
            
            if best_bid is None or best_bid <= 0:
                return False, "INVALID_BEST_BID"
            if best_ask is None or best_ask <= 0:
                return False, "INVALID_BEST_ASK"
                
            # Allow equal or tiny float difference; strictly ask < bid minus epsilon is crossed
            if best_ask < best_bid - self.EPSILON:
                return False, f"CROSSED_ORDER_BOOK (Bid: {best_bid}, Ask: {best_ask})"

            # 3. OHLCV Integrity & Gaps
            candles_15m = price_data.get("candles_20")
            if not isinstance(candles_15m, list) or not candles_15m:
                return False, "MISSING_OHLCV_DATA"
            if len(candles_15m) < 20:
                return False, f"INSUFFICIENT_CANDLES ({len(candles_15m)} < 20)"
                
            prev_ts_sec = None
            interval_sec = 15 * 60 # 15 minutes
            
            for idx, c in enumerate(candles_15m):
                if not isinstance(c, dict):
                    return False, "NON_DICT_CANDLE_DATA"
                    
                o = self._safe_float(c.get("open"))
                h = self._safe_float(c.get("high"))
                l = self._safe_float(c.get("low"))
                cl = self._safe_float(c.get("close"))
                v = self._safe_float(c.get("volume"))
                ts_sec = self._to_timestamp_sec(c.get("timestamp"))
                
                # Finite & non-null checks
                if None in (o, h, l, cl, v):
                    return False, "NON_FINITE_OHLCV_DATA"
                    
                if o <= 0 or h <= 0 or l <= 0 or cl <= 0 or v < 0:
                    return False, "NEGATIVE_OR_ZERO_OHLCV_DATA"
                    
                # Logic checks with dynamic epsilon tolerance for IEEE-754 float rounding
                cand_eps = max(self.EPSILON, h * 1e-6)
                if (h < l - cand_eps or 
                    h < o - cand_eps or 
                    h < cl - cand_eps or 
                    l > o + cand_eps or 
                    l > cl + cand_eps):
                    return False, f"CORRUPTED_OHLCV_CANDLE_LOGIC (O:{o} H:{h} L:{l} C:{cl})"
                    
                # Gap detection and monotonicity (only if timestamps are provided by exchange)
                if ts_sec is not None:
                    if prev_ts_sec is not None:
                        if ts_sec <= prev_ts_sec:
                            return False, "NON_MONOTONIC_OHLCV_TIMESTAMP"
                            
                        gap_sec = ts_sec - prev_ts_sec
                        # Limit OHLCV_GAP_DETECTED to the last 5 closed candles (candles_15m[-6:])
                        if idx >= len(candles_15m) - 5 and gap_sec > interval_sec * 2.0:
                            return False, f"OHLCV_GAP_DETECTED ({gap_sec:.0f}s)"
                            
                    prev_ts_sec = ts_sec
                
            last_candle_ts = self._to_timestamp_sec(candles_15m[-1].get("timestamp"))
            if last_candle_ts:
                age_sec = current_time_sec - last_candle_ts
                if age_sec > self.MAX_OHLCV_AGE + interval_sec or age_sec < -60:
                    return False, f"STALE_OHLCV_DATA (Age: {age_sec:.1f}s)"

            # 4. Derivatives Sanity (Funding & OI)
            derivs = market_data.get("derivatives_data")
            if not isinstance(derivs, dict) or not derivs:
                return False, "MISSING_DERIVATIVES_DATA"
                
            oi = self._safe_float(derivs.get("open_interest"))
            funding = self._safe_float(derivs.get("funding_rate", derivs.get("funding_rate_decimal")))
            deriv_ts = self._to_timestamp_sec(derivs.get("timestamp"))
            
            # Open Interest: allow 0.0 on testnet / low activity DEX, reject negative
            if oi is not None and oi < 0:
                return False, f"INVALID_OPEN_INTEREST ({oi})"
                    
            # Funding Rate Sanity: reject truly absurd corruptions
            if funding is not None:
                if abs(funding) > self.MAX_FUNDING_RATE:
                    return False, f"FUNDING_RATE_ANOMALY (Value: {funding})"
                    
            if deriv_ts:
                age_sec = current_time_sec - deriv_ts
                if age_sec > self.MAX_FUNDING_AGE or age_sec < -60:
                    return False, f"STALE_DERIVATIVES_DATA (Age: {age_sec:.1f}s)"

            return True, "DATA_VALID"

        except Exception as e:
            if self.logger:
                self.logger.error(f"[DataQualityGuard] Unexpected validation exception on {symbol}: {e}")
            return False, f"VALIDATION_EXCEPTION: {type(e).__name__}: {e}"

```

---

## FILE: python/core/deterministic_guard.py

```python
import math
from typing import Tuple, Dict, Any, Optional
from core.models import FinalTradeDecision
from core.strategy_router import StrategyProfile

class DeterministicGuard:
    @staticmethod
    def evaluate_price_drift(
        symbol: str,
        direction: str,
        snapshot_price: float,
        live_price: float,
        tp_price: float,
        sl_price: float
    ) -> Tuple[bool, float, float, float, str]:
        """
        Execution Price Drift Guard & SL/TP Re-anchoring:
        - For LONG: drift_to_tp_ratio = (live_price - snapshot_price) / (tp_price - snapshot_price)
        - For SHORT: drift_to_tp_ratio = (snapshot_price - live_price) / (snapshot_price - tp_price)
        - If drift_to_tp_ratio > 0.38: Cancel entry (R:R degraded)
        - If drift <= 0.38: Re-anchor SL and TP relative to live_price
        """
        dir_clean = str(direction).upper().strip()
        snapshot_price = float(snapshot_price)
        live_price = float(live_price) if float(live_price) > 0 else snapshot_price
        tp_price = float(tp_price)
        sl_price = float(sl_price)

        if snapshot_price <= 0 or live_price <= 0 or tp_price <= 0:
            return True, live_price, tp_price, sl_price, f"[PriceDriftGuard] Missing prices for {symbol}, proceeding with defaults"

        if dir_clean == "LONG":
            tp_dist = tp_price - snapshot_price
            drift_to_tp_ratio = (live_price - snapshot_price) / tp_dist if tp_dist > 0 else 0.0
        elif dir_clean == "SHORT":
            tp_dist = snapshot_price - tp_price
            drift_to_tp_ratio = (snapshot_price - live_price) / tp_dist if tp_dist > 0 else 0.0
        else:
            return True, live_price, tp_price, sl_price, f"[PriceDriftGuard] Non-directional {direction} for {symbol}"

        if drift_to_tp_ratio > 0.38:
            msg = (
                f"[PriceDriftGuard] 🚫 Отмена запоздалого входа {symbol} ({dir_clean}): "
                f"цена уже прошла {drift_to_tp_ratio*100:.1f}% пути к TP пока шел анализ "
                f"({snapshot_price} -> {live_price}). R:R деградировал."
            )
            return False, snapshot_price, tp_price, sl_price, msg

        # Re-anchor SL and TP relative to live_price:
        # Both SL and TP shift by price_delta so the risk distance abs(new_entry - new_sl)
        # remains identical to the approved risk distance, preserving R:R and approved risk budget.
        price_delta = live_price - snapshot_price
        new_entry = live_price
        new_tp = round(tp_price + price_delta, 6)
        new_sl = round(sl_price + price_delta, 6)

        msg = (
            f"[PriceDriftGuard] ✅ Вход разрешен {symbol} ({dir_clean}): "
            f"дрейф {drift_to_tp_ratio*100:.1f}% <= 38.0%. "
            f"SL/TP перепривязаны к live_price ({live_price}) [TP: {tp_price}->{new_tp}, SL: {sl_price}->{new_sl}]."
        )
        return True, new_entry, new_tp, new_sl, msg

    """
    Deterministic Guard:
    Centralized canonical guard enforcing the immutable trading contract:
    
    StrategyRouter (strategy_mode, direction_bias)
        ↓
    CEO Agent (raw proposal: decision, conviction, trade_action)
        ↓
    Deterministic Guard
        ↓
    FINAL TRADE DECISION (immutable, single source of truth)
        ↓
    RiskManager (evaluates capital & risk: APPROVE or VETO only, never mutates decision)
        ↓
    Execution Gate (executes strictly if approved)
    """

    @staticmethod
    def evaluate_trend_exhaustion(
        direction: str,
        rsi_15m: float,
        rsi_1h: float,
        has_opposing_divergence: bool,
        ema_stretch_atr: float = 0.0,
        bb_pos: Optional[float] = None,
    ) -> dict:
        """
        Проверяет истощение тренда и возвращает статус:
        - ALLOW (полный риск)
        - SCALE_DOWN (множитель 0.5x, макс. плечо 4.0x)
        - VETO (блокировка входа TREND_EXHAUSTION_VETO)
        """
        direction = str(direction or "").upper()

        if direction == "SHORT":
            # 1. Жесткое вето: экстремальное дно или бычья дивергенция в зоне перепроданности / у нижней полосы BB
            if rsi_15m < 24.0 or (has_opposing_divergence and (rsi_15m < 32.0 or (bb_pos is not None and bb_pos <= 15.0))):
                return {
                    "action": "VETO",
                    "reason": f"TREND_EXHAUSTION_VETO: SHORT into extreme oversold (RSI_15m={rsi_15m:.1f}, bb_pos={bb_pos if bb_pos is not None else 'N/A'}, div={has_opposing_divergence})",
                    "risk_mult": 0.0,
                    "max_leverage": 0.0,
                }
            # 2. Мягкое ограничение: перепроданность 15m + подтверждение зрелости тренда на 1H или по ATR
            is_mature_downtrend = (rsi_1h < 36.0) or (ema_stretch_atr > 2.2)
            if rsi_15m < 30.0 and is_mature_downtrend:
                return {
                    "action": "SCALE_DOWN",
                    "reason": f"TREND_EXHAUSTION_SCALE: Mature SHORT (RSI_15m={rsi_15m:.1f}, RSI_1h={rsi_1h:.1f})",
                    "risk_mult": 0.50,
                    "max_leverage": 4.0,
                }

        elif direction == "LONG":
            # 1. Жесткое вето: экстремальная вершина или медвежья дивергенция в зоне перекупленности / у верхней полосы BB
            if rsi_15m > 76.0 or (has_opposing_divergence and (rsi_15m > 68.0 or (bb_pos is not None and bb_pos >= 85.0))):
                return {
                    "action": "VETO",
                    "reason": f"TREND_EXHAUSTION_VETO: LONG into extreme overbought (RSI_15m={rsi_15m:.1f}, bb_pos={bb_pos if bb_pos is not None else 'N/A'}, div={has_opposing_divergence})",
                    "risk_mult": 0.0,
                    "max_leverage": 0.0,
                }
            # 2. Мягкое ограничение: перекупленность 15m + подтверждение зрелости тренда
            is_mature_uptrend = (rsi_1h > 64.0) or (ema_stretch_atr > 2.2)
            if rsi_15m > 70.0 and is_mature_uptrend:
                return {
                    "action": "SCALE_DOWN",
                    "reason": f"TREND_EXHAUSTION_SCALE: Mature LONG (RSI_15m={rsi_15m:.1f}, RSI_1h={rsi_1h:.1f})",
                    "risk_mult": 0.50,
                    "max_leverage": 4.0,
                }

        return {
            "action": "ALLOW",
            "reason": "Trend momentum healthy",
            "risk_mult": 1.0,
            "max_leverage": None,
        }

    @staticmethod
    def evaluate_analyst_quorum(
        direction: str,
        analyst_reports: Optional[Any],
        entry_trigger_type: str = "REGULAR_SCAN",
        market_data: Optional[Dict[str, Any]] = None,
        watchlist_metadata: Optional[Dict[str, Any]] = None
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Deterministic ANALYST_QUORUM_GATE (Systemic Module 01 Upgrade):
        Multi-Timeframe Aware Quorum & Counter-Momentum Divergence Logic.

        For REGULAR_SCAN / IMPULSE_BREAKOUT:
          - Requires LTF + HTF momentum alignment.
          - Vetoes if BOTH Candle_Agent and Indicator_Agent oppose with >= 60% conviction.
          - Standard Quorum: >= 2 technical agents matching >= 60% OR >= 1 matching >= 75% with 0 opposing.

        For WATCHLIST_RETEST:
          - Structural Validity: Validates price has not breached invalidation_price, HTF structure intact.
          - LTF Retracement Tolerance: Retracement momentum is expected; only vetoes on FULL structural breakout
            (Candle >= 72% AND Indicator >= 72% AND OrderBook >= 65% opposing).
          - Retest Quorum: Requires at least 1 technical/microstructure agent confirming absorption/rejection (>= 60%).
        """
        dir_clean = str(direction or "").upper().strip()
        if dir_clean not in ("LONG", "SHORT"):
            return True, None, None

        if not analyst_reports:
            return True, None, None

        reports_map = {}
        if isinstance(analyst_reports, dict):
            for k, v in analyst_reports.items():
                name_key = str((v.get("agent_name") or k) if isinstance(v, dict) else (getattr(v, "agent_name", None) or k)).strip().lower().replace(' ', '_')
                reports_map[name_key] = v
        elif isinstance(analyst_reports, list):
            for idx, r in enumerate(analyst_reports):
                if isinstance(r, dict):
                    name_key = str(r.get("agent_name") or r.get("name") or f"agent_{idx}").strip().lower().replace(' ', '_')
                    reports_map[name_key] = r
                elif hasattr(r, "__dict__") or hasattr(r, "signal"):
                    name_key = str(getattr(r, "agent_name", None) or getattr(r, "name", None) or f"agent_{idx}").strip().lower().replace(' ', '_')
                    reports_map[name_key] = r

        def get_agent_data(alias_list, fallback_idx=None):
            for a in alias_list:
                for k, v in reports_map.items():
                    if a in k:
                        if isinstance(v, dict):
                            sig = str(v.get("signal") or v.get("direction") or "NEUTRAL").upper().strip()
                            try:
                                conf = float(v.get("confidence") or 0.0)
                            except (ValueError, TypeError):
                                conf = 0.0
                        else:
                            sig = str(getattr(v, "signal", None) or getattr(v, "direction", None) or "NEUTRAL").upper().strip()
                            try:
                                conf = float(getattr(v, "confidence", 0.0) or 0.0)
                            except (ValueError, TypeError):
                                conf = 0.0
                        return sig, conf
            if fallback_idx is not None and isinstance(analyst_reports, list) and len(analyst_reports) > fallback_idx:
                r = analyst_reports[fallback_idx]
                if isinstance(r, dict):
                    sig = str(r.get("signal") or r.get("direction") or "NEUTRAL").upper().strip()
                    try:
                        conf = float(r.get("confidence") or 0.0)
                    except (ValueError, TypeError):
                        conf = 0.0
                    return sig, conf
                elif hasattr(r, "__dict__") or hasattr(r, "signal"):
                    sig = str(getattr(r, "signal", None) or getattr(r, "direction", None) or "NEUTRAL").upper().strip()
                    try:
                        conf = float(getattr(r, "confidence", 0.0) or 0.0)
                    except (ValueError, TypeError):
                        conf = 0.0
                    return sig, conf
            return "NEUTRAL", 0.0

        candle_sig, candle_conf = get_agent_data(["candle"], fallback_idx=0)
        ob_sig, ob_conf = get_agent_data(["order_book", "orderbook", "depth"], fallback_idx=1)
        oi_sig, oi_conf = get_agent_data(["oi_funding", "oi", "funding"], fallback_idx=2)
        ind_sig, ind_conf = get_agent_data(["indicator"], fallback_idx=4 if (isinstance(analyst_reports, list) and len(analyst_reports) >= 5) else 3)

        tech_agents_data = [
            ("Candle_Agent", candle_sig, candle_conf),
            ("Order_Book_Agent", ob_sig, ob_conf),
            ("OI_Funding_Agent", oi_sig, oi_conf),
            ("Indicator_Agent", ind_sig, ind_conf)
        ]

        target_matching = "BULLISH" if dir_clean == "LONG" else "BEARISH"
        target_opposing = "BEARISH" if dir_clean == "LONG" else "BULLISH"

        trigger_type_str = str(entry_trigger_type or "REGULAR_SCAN").upper().strip()
        is_watchlist_retest = (trigger_type_str == "WATCHLIST_RETEST")

        # ══════════════════════════════════════════════════════════════════════════
        # BRANCH A: WATCHLIST_RETEST (Mean-Reversion into HTF Trend)
        # ══════════════════════════════════════════════════════════════════════════
        if is_watchlist_retest:
            # 1. Structural Validity Check
            cur_px = 0.0
            if market_data:
                cur_px = float((market_data.get("price_data") or {}).get("current_price") or (market_data.get("indicators") or {}).get("current_price") or 0.0)

            inval_px = 0.0
            if watchlist_metadata:
                inval_px = float(watchlist_metadata.get("invalidation_price") or 0.0)
            elif market_data:
                inval_px = float(market_data.get("invalidation_price") or 0.0)

            if cur_px > 0 and inval_px > 0:
                if dir_clean == "LONG" and cur_px < inval_px:
                    msg = f"WATCHLIST_RETEST_INVALIDATION_VETO: Price ({cur_px:.4f}) breached structural invalidation level ({inval_px:.4f}) for LONG retest."
                    return False, "WATCHLIST_RETEST_INVALIDATION_VETO", msg
                elif dir_clean == "SHORT" and cur_px > inval_px:
                    msg = f"WATCHLIST_RETEST_INVALIDATION_VETO: Price ({cur_px:.4f}) breached structural invalidation level ({inval_px:.4f}) for SHORT retest."
                    return False, "WATCHLIST_RETEST_INVALIDATION_VETO", msg

            # Verify HTF structure remains aligned
            htf_dir = ""
            if watchlist_metadata:
                htf_dir = str(watchlist_metadata.get("htf_direction") or "").upper().strip()
            if not htf_dir and market_data:
                htf_dir = str(market_data.get("htf_direction") or market_data.get("macro_trend") or "").upper().strip()
            if htf_dir in ("LONG", "SHORT", "UPTREND", "DOWNTREND", "BULLISH", "BEARISH"):
                htf_norm = "LONG" if htf_dir in ("LONG", "UPTREND", "BULLISH") else "SHORT"
                if htf_norm != dir_clean:
                    msg = f"WATCHLIST_RETEST_INVALIDATION_VETO: Higher timeframe structure ({htf_dir}) opposes retest direction {dir_clean}."
                    return False, "WATCHLIST_RETEST_INVALIDATION_VETO", msg

            # 2. LTF Retracement Tolerance:
            # Retracement momentum is natural during pullback. Only veto if FULL structural breakout occurs:
            # Candle >= 72% AND Indicator >= 72% AND OrderBook >= 65% opposing.
            candle_breakout = (candle_sig == target_opposing and candle_conf >= 72.0)
            indicator_breakout = (ind_sig == target_opposing and ind_conf >= 72.0)
            ob_breakout = (ob_sig == target_opposing and ob_conf >= 65.0)
            if candle_breakout and indicator_breakout and ob_breakout:
                msg = (
                    f"COUNTER_MOMENTUM_DIVERGENCE_VETO: Full structural breakout against retest detected "
                    f"(Candle {candle_conf:.0f}%, Indicator {ind_conf:.0f}%, OrderBook {ob_conf:.0f}% opposing {dir_clean})."
                )
                return False, "COUNTER_MOMENTUM_DIVERGENCE_VETO", msg

            # 3. Retest Quorum Requirement:
            # Require at least 1 technical or microstructure agent confirming absorption/rejection in trade direction (>= 60%).
            retest_confirmed = any(
                sig == target_matching and conf >= 60.0
                for _, sig, conf in tech_agents_data
            )
            if not retest_confirmed:
                msg = (
                    f"QUORUM_INSUFFICIENT_VETO: Retest quorum not met for {dir_clean}. "
                    f"Requires at least 1 technical or microstructure agent confirming absorption/rejection with >= 60% conviction."
                )
                return False, "QUORUM_INSUFFICIENT_VETO", msg

            return True, None, "Watchlist retest quorum confirmed."

        # ══════════════════════════════════════════════════════════════════════════
        # BRANCH B: REGULAR_SCAN / IMPULSE_BREAKOUT (Momentum Continuation)
        # ══════════════════════════════════════════════════════════════════════════
        # 1. Counter-Momentum Divergence Veto:
        # If BOTH Candle_Agent and Indicator_Agent explicitly oppose CEO direction with conviction > 50%
        candle_opposes = (candle_sig == target_opposing and candle_conf > 50.0)
        indicator_opposes = (ind_sig == target_opposing and ind_conf > 50.0)
        if candle_opposes and indicator_opposes:
            msg = (
                f"COUNTER_MOMENTUM_DIVERGENCE_VETO: Both Candle_Agent ({candle_sig} {candle_conf:.0f}%) "
                f"and Indicator_Agent ({ind_sig} {ind_conf:.0f}%) explicitly oppose proposed {dir_clean} entry."
            )
            return False, "COUNTER_MOMENTUM_DIVERGENCE_VETO", msg

        # 2. Minimum Technical Quorum:
        matching_ge_60 = 0
        matching_ge_75 = 0
        opposing_count = 0
        all_neutral = True

        for name, sig, conf in tech_agents_data:
            if sig == target_matching:
                all_neutral = False
                if conf >= 60.0:
                    matching_ge_60 += 1
                if conf >= 75.0:
                    matching_ge_75 += 1
            elif sig == target_opposing:
                all_neutral = False
                if conf > 50.0:
                    opposing_count += 1
            elif sig == "NEUTRAL" and conf > 50.0:
                all_neutral = False

        has_quorum = (matching_ge_60 >= 2) or (matching_ge_75 >= 1 and opposing_count == 0)
        if not has_quorum:
            if all_neutral:
                msg = f"QUORUM_INSUFFICIENT_VETO: All 4 technical sub-agents are NEUTRAL for proposed {dir_clean}. Apathetic entries strictly prohibited."
            else:
                msg = (
                    f"QUORUM_INSUFFICIENT_VETO: Technical quorum not met for {dir_clean} "
                    f"({matching_ge_60}/4 match with conf>=60%, {opposing_count} opposing). Requires >=2 matching >=60% OR >=1 >=75% with 0 opposing."
                )
            return False, "QUORUM_INSUFFICIENT_VETO", msg

        return True, None, "Analyst quorum confirmed."

    @staticmethod
    def evaluate_structural_reversal_state(
        symbol_data: Dict[str, Any],
        analyst_reports: Optional[Any] = None,
        macro_trend: str = "",
        macro_regime: str = ""
    ) -> Dict[str, Any]:
        """
        Module A: Deterministic Structural Reversal (CHoCH / U-Turn) Detector.
        Evaluates dynamic mean reclaim, structure shift (HL/LH, CHoCH/BOS, box floor/ceiling),
        and analyst reversal consensus symmetrically for Bullish and Bearish reversals.

        Bullish Structural Reversal (BULLISH_CHoCH / Right Side of U-Turn):
          Triggered when at least 2 of 3 structural conditions hold:
          1. Dynamic Mean Reclaim: cur_px > ema_20_15m AND (cur_px > ema_20_1h OR cur_px > vwap).
          2. Structure Shift / Box Floor Rebound: Higher Low (HL) OR break above 15m swing Lower High (CHoCH),
             OR bounce from lower 35% of 48h range with positive momentum (close > open, DI+ > DI-, or RSI_15m > 52).
          3. Analyst Reversal Consensus: >= 2 technical agents BULLISH (conf >= 58%) and outnumber BEARISH.

        Bearish Structural Reversal (BEARISH_CHoCH / Inverse U-Turn):
          Symmetric criteria:
          1. Dynamic Mean Breakdown: cur_px < ema_20_15m AND (cur_px < ema_20_1h OR cur_px < vwap).
          2. Structure Shift / Box Ceiling Rejection: Lower High (LH) OR break below 15m swing Higher Low (CHoCH),
             OR rejection from upper 35% of 48h range with negative momentum (close < open, DI- > DI+, or RSI_15m < 48).
          3. Analyst Reversal Consensus: >= 2 technical agents BEARISH (conf >= 58%) and outnumber BULLISH.
        """
        if not symbol_data or not isinstance(symbol_data, dict):
            return {
                "is_bullish_reversal": False,
                "is_bearish_reversal": False,
                "reversal_direction": "NONE",
                "reversal_reason": "No symbol data provided",
                "conditions_met": {
                    "bullish": {"mean_reclaim": False, "structure_shift": False, "analyst_consensus": False, "count": 0},
                    "bearish": {"mean_breakdown": False, "structure_shift": False, "analyst_consensus": False, "count": 0}
                },
                "metrics": {}
            }

        price_data = (symbol_data.get("price_data") or {}) if isinstance(symbol_data, dict) else {}
        indicators = (symbol_data.get("indicators") or {}) if isinstance(symbol_data, dict) else {}
        mtf = (symbol_data.get("multi_timeframe") or symbol_data.get("mtf") or {}) if isinstance(symbol_data, dict) else {}

        def _safe_float(val: Any, default: float = 0.0) -> float:
            if val is None:
                return default
            try:
                f = float(val)
                return f if math.isfinite(f) else default
            except (ValueError, TypeError):
                return default

        # 1. Current Price
        cur_px = _safe_float(
            price_data.get("current_price")
            or indicators.get("current_price")
            or symbol_data.get("current_price"),
            0.0
        )
        candles = (
            (price_data.get("candles_20") if isinstance(price_data, dict) else None)
            or (price_data.get("candles") if isinstance(price_data, dict) else None)
            or (indicators.get("candles") if isinstance(indicators, dict) else None)
            or ((mtf.get("tf_15m") or {}).get("candles_20") if isinstance(mtf, dict) else None)
            or (symbol_data.get("candles_20") if isinstance(symbol_data, dict) else None)
            or []
        )
        if cur_px <= 0.0 and candles and isinstance(candles[-1], dict):
            cur_px = _safe_float(candles[-1].get("close"), 0.0)

        # 2. EMAs and VWAP
        tf_15m = mtf.get("tf_15m") if isinstance(mtf, dict) else {}
        tf_1h = mtf.get("tf_1h") if isinstance(mtf, dict) else {}

        ema_20_15m = _safe_float(
            indicators.get("ema_20_15m")
            or indicators.get("ema_20")
            or (tf_15m.get("ema_20") if isinstance(tf_15m, dict) else None)
            or symbol_data.get("ema_20_15m")
            or symbol_data.get("ema_20"),
            0.0
        )
        ema_20_1h = _safe_float(
            indicators.get("ema_20_1h")
            or (tf_1h.get("ema_20") if isinstance(tf_1h, dict) else None)
            or symbol_data.get("ema_20_1h"),
            0.0
        )
        vwap = _safe_float(
            indicators.get("vwap")
            or price_data.get("vwap")
            or symbol_data.get("vwap"),
            0.0
        )

        # 3. 48h Box position
        macro_box_pos_pct = indicators.get("macro_box_pos_pct")
        if macro_box_pos_pct is None:
            macro_box_pos_pct = symbol_data.get("macro_box_pos_pct", symbol_data.get("48h_box_position"))
        macro_box_pos = _safe_float(macro_box_pos_pct, 50.0)
        # Normalize if passed as ratio 0..1
        if 0.0 < macro_box_pos <= 1.0:
            macro_box_pos *= 100.0

        # 4. Swings and Extremes
        swing_high_15m = _safe_float(indicators.get("swing_high_15m") or symbol_data.get("swing_high_15m"), 0.0)
        swing_low_15m = _safe_float(indicators.get("swing_low_15m") or symbol_data.get("swing_low_15m"), 0.0)
        if (swing_high_15m <= 0.0 or swing_low_15m <= 0.0) and candles:
            recent_highs = [_safe_float(c.get("high")) for c in candles[-16:] if isinstance(c, dict) and c.get("high")]
            recent_lows = [_safe_float(c.get("low")) for c in candles[-16:] if isinstance(c, dict) and c.get("low")]
            if recent_highs and swing_high_15m <= 0.0:
                swing_high_15m = max(recent_highs)
            if recent_lows and swing_low_15m <= 0.0:
                swing_low_15m = min(recent_lows)

        # 5. Momentum Indicators: RSI, DMI
        rsi_15m = _safe_float(indicators.get("rsi_15m") or indicators.get("rsi_14") or indicators.get("rsi"), 50.0)
        plus_di = _safe_float(indicators.get("plus_di_14") or indicators.get("di_plus"), 0.0)
        minus_di = _safe_float(indicators.get("minus_di_14") or indicators.get("di_minus"), 0.0)

        # 6. Candle checks
        last_candle = None
        if isinstance(candles, list) and len(candles) >= 1:
            last_candle = candles[-1]

        c_open = _safe_float(last_candle.get("open") if isinstance(last_candle, dict) else indicators.get("candle_open"), cur_px)
        c_close = _safe_float(last_candle.get("close") if isinstance(last_candle, dict) else indicators.get("last_closed_candle_close", cur_px), cur_px)

        # Check Higher Low (HL) / Lower High (LH)
        has_hl = bool(indicators.get("higher_low") or indicators.get("hl"))
        has_lh = bool(indicators.get("lower_high") or indicators.get("lh"))
        if not has_hl and len(candles) >= 3:
            lows = [_safe_float(c.get("low")) for c in candles[-5:] if isinstance(c, dict) and c.get("low")]
            if len(lows) >= 2 and lows[-1] > lows[-2]:
                has_hl = True
        if not has_lh and len(candles) >= 3:
            highs = [_safe_float(c.get("high")) for c in candles[-5:] if isinstance(c, dict) and c.get("high")]
            if len(highs) >= 2 and highs[-1] < highs[-2]:
                has_lh = True

        # ══════════════════════════════════════════════════════════════════════════
        # Condition 1: Dynamic Mean Reclaim / Breakdown
        # ══════════════════════════════════════════════════════════════════════════
        cond1_bull = False
        if cur_px > 0.0 and ema_20_15m > 0.0 and cur_px > ema_20_15m:
            if ema_20_1h > 0.0 or vwap > 0.0:
                cond1_bull = (ema_20_1h > 0.0 and cur_px > ema_20_1h) or (vwap > 0.0 and cur_px > vwap)
            else:
                cond1_bull = True

        cond1_bear = False
        if cur_px > 0.0 and ema_20_15m > 0.0 and cur_px < ema_20_15m:
            if ema_20_1h > 0.0 or vwap > 0.0:
                cond1_bear = (ema_20_1h > 0.0 and cur_px < ema_20_1h) or (vwap > 0.0 and cur_px < vwap)
            else:
                cond1_bear = True

        # ══════════════════════════════════════════════════════════════════════════
        # Condition 2: Structure Shift / Box Floor Rebound / Ceiling Rejection
        # ══════════════════════════════════════════════════════════════════════════
        pos_momentum = (c_close > c_open) or (plus_di > minus_di and plus_di > 0.0) or (rsi_15m > 52.0)
        break_choch_bull = (swing_high_15m > 0.0 and cur_px > swing_high_15m)
        box_floor_rebound = (macro_box_pos <= 35.0 or (macro_box_pos >= 20.0 and bool(indicators.get("tested_box_floor")))) and pos_momentum
        cond2_bull = bool(has_hl or break_choch_bull or box_floor_rebound)

        neg_momentum = (c_close < c_open) or (minus_di > plus_di and minus_di > 0.0) or (rsi_15m < 48.0)
        break_choch_bear = (swing_low_15m > 0.0 and cur_px < swing_low_15m)
        box_ceiling_rejection = (macro_box_pos >= 65.0) and neg_momentum
        cond2_bear = bool(has_lh or break_choch_bear or box_ceiling_rejection)

        # ══════════════════════════════════════════════════════════════════════════
        # Condition 3: Analyst Reversal Consensus
        # ══════════════════════════════════════════════════════════════════════════
        rep_source = analyst_reports
        if not rep_source:
            rep_source = symbol_data.get("analyst_reports") or symbol_data.get("valid_reports") or symbol_data.get("reports")

        tech_agents = [
            ("Candle_Agent", ["candle"]),
            ("Order_Book_Agent", ["order_book", "orderbook", "depth"]),
            ("OI_Funding_Agent", ["oi_funding", "oi", "funding"]),
            ("Indicator_Agent", ["indicator"])
        ]

        def _get_agent_info(aliases):
            if not rep_source:
                return "NEUTRAL", 0.0
            if isinstance(rep_source, dict):
                for k, v in rep_source.items():
                    agent_name = str((v.get("agent_name") or k) if isinstance(v, dict) else (getattr(v, "agent_name", None) or k)).lower().replace(' ', '_')
                    if any(a in agent_name for a in aliases):
                        sig = str(v.get("signal") or v.get("direction") or "NEUTRAL").upper().strip() if isinstance(v, dict) else str(getattr(v, "signal", None) or getattr(v, "direction", None) or "NEUTRAL").upper().strip()
                        conf = _safe_float(v.get("confidence") if isinstance(v, dict) else getattr(v, "confidence", 0.0), 0.0)
                        return sig, conf
            elif isinstance(rep_source, list):
                for item in rep_source:
                    agent_name = str((item.get("agent_name") or item.get("name")) if isinstance(item, dict) else (getattr(item, "agent_name", None) or getattr(item, "name", None) or "")).lower().replace(' ', '_')
                    if any(a in agent_name for a in aliases):
                        sig = str(item.get("signal") or item.get("direction") or "NEUTRAL").upper().strip() if isinstance(item, dict) else str(getattr(item, "signal", None) or getattr(item, "direction", None) or "NEUTRAL").upper().strip()
                        conf = _safe_float(item.get("confidence") if isinstance(item, dict) else getattr(item, "confidence", 0.0), 0.0)
                        return sig, conf
            return "NEUTRAL", 0.0

        bulls_58 = 0
        bears_58 = 0
        all_bulls = 0
        all_bears = 0

        for name, aliases in tech_agents:
            sig, conf = _get_agent_info(aliases)
            if sig in ("BULLISH", "LONG", "BUY"):
                if conf > 50.0: all_bulls += 1
                if conf >= 58.0: bulls_58 += 1
            elif sig in ("BEARISH", "SHORT", "SELL"):
                if conf > 50.0: all_bears += 1
                if conf >= 58.0: bears_58 += 1

        cond3_bull = bool(bulls_58 >= 2 and bulls_58 > all_bears)
        cond3_bear = bool(bears_58 >= 2 and bears_58 > all_bulls)

        # ══════════════════════════════════════════════════════════════════════════
        # Aggregation: >= 2 of 3 Conditions
        # ══════════════════════════════════════════════════════════════════════════
        bull_conditions = [cond1_bull, cond2_bull, cond3_bull]
        bear_conditions = [cond1_bear, cond2_bear, cond3_bear]

        bull_count = sum(1 for c in bull_conditions if c)
        bear_count = sum(1 for c in bear_conditions if c)

        is_bullish_reversal = (bull_count >= 2)
        is_bearish_reversal = (bear_count >= 2)

        if is_bullish_reversal and is_bearish_reversal:
            if bull_count > bear_count:
                is_bearish_reversal = False
            elif bear_count > bull_count:
                is_bullish_reversal = False
            else:
                is_bullish_reversal = False
                is_bearish_reversal = False

        reversal_dir = "LONG" if is_bullish_reversal else ("SHORT" if is_bearish_reversal else "NONE")
        reversal_reason = ""
        if is_bullish_reversal:
            reversal_reason = (
                f"Bullish CHoCH / U-Turn Reversal ({bull_count}/3 conditions: "
                f"MeanReclaim={cond1_bull}, StructShift={cond2_bull}, Consensus={cond3_bull} [Bulls={bulls_58} vs Bears={all_bears}])"
            )
        elif is_bearish_reversal:
            reversal_reason = (
                f"Bearish CHoCH / Inverse U-Turn Reversal ({bear_count}/3 conditions: "
                f"MeanBreakdown={cond1_bear}, StructShift={cond2_bear}, Consensus={cond3_bear} [Bears={bears_58} vs Bulls={all_bulls}])"
            )

        return {
            "is_bullish_reversal": is_bullish_reversal,
            "is_bearish_reversal": is_bearish_reversal,
            "reversal_direction": reversal_dir,
            "reversal_reason": reversal_reason,
            "conditions_met": {
                "bullish": {
                    "mean_reclaim": cond1_bull,
                    "structure_shift": cond2_bull,
                    "analyst_consensus": cond3_bull,
                    "count": bull_count
                },
                "bearish": {
                    "mean_breakdown": cond1_bear,
                    "structure_shift": cond2_bear,
                    "analyst_consensus": cond3_bear,
                    "count": bear_count
                }
            },
            "metrics": {
                "current_price": cur_px,
                "ema_20_15m": ema_20_15m,
                "ema_20_1h": ema_20_1h,
                "vwap": vwap,
                "macro_box_pos_pct": macro_box_pos,
                "rsi_15m": rsi_15m,
                "tech_bulls": bulls_58,
                "tech_bears": bears_58
            }
        }

    @staticmethod
    def evaluate(
        strategy_profile: StrategyProfile,
        ceo_proposal: Dict[str, Any],
        profile: str,
        risk_manager: Any,
        market_data: Optional[Dict[str, Any]] = None,
        symbol: str = "",
        logger: Optional[Any] = None,
        analyst_reports: Optional[Any] = None
    ) -> FinalTradeDecision:
        strategy_mode = strategy_profile.strategy_mode
        direction_bias = strategy_profile.direction_bias

        # Get deterministic min_conviction threshold for this profile & strategy mode
        profile_rules = risk_manager._get_profile_rules(profile, strategy_mode)
        try:
            min_conv = int(profile_rules.get("min_conviction", 75))
        except Exception:
            min_conv = 75

        raw_decision = str(ceo_proposal.get("decision", "HOLD")).upper()
        raw_conviction = int(ceo_proposal.get("conviction", 0) or 0)
        raw_trade_action = str(ceo_proposal.get("trade_action", "ENTER" if raw_conviction >= min_conv else "HOLD")).upper()
        dir_conf = int(ceo_proposal.get("directional_confidence", raw_conviction) or 0)
        entry_qual = int(ceo_proposal.get("entry_quality", raw_conviction) or 0)
        reasoning_en = ceo_proposal.get("reasoning_en", ceo_proposal.get("reasoning", ""))
        reasoning_ru = ceo_proposal.get("reasoning_ru", "")

        decision = raw_decision
        conviction = raw_conviction
        trade_action = raw_trade_action
        guard_status = "PASSED"
        guard_reason = "Passed deterministic guard."
        rejection_tag = None

        # 1. Direction Guard: Never allow CEO to reverse specialized setup bias (Breakout / Mean Reversion / Scalping / Reversals)
        if strategy_mode in ["BREAKOUT", "MEAN_REVERSION", "VOLATILITY_MOMENTUM", "REVERSAL_TREND_SHIFT"] and decision in ["LONG", "SHORT"]:
            if decision != direction_bias:
                guard_msg = f"🛡️ [Strategy Guard] Решение CEO {decision} противоречит {strategy_mode} bias ({direction_bias}). Сделка отменена в HOLD для защиты капитала."
                print(guard_msg)
                if logger:
                    logger.warning(f"[Pipeline] {guard_msg}")
                decision = "HOLD"
                conviction = 0
                trade_action = "HOLD"
                guard_status = "BLOCKED"
                rejection_tag = "STRATEGY_GUARD_VETO"
                guard_reason = guard_msg
                reasoning_en = f"{reasoning_en}\n\n{guard_msg}".strip()

        # 1.0 Structural Reversal Veto: Block late-cycle continuation trades into an active reversal
        reversal_state = (market_data or {}).get("structural_reversal")
        if not reversal_state and market_data:
            try:
                reversal_state = DeterministicGuard.evaluate_structural_reversal_state(
                    symbol_data=market_data,
                    analyst_reports=analyst_reports
                )
            except Exception:
                reversal_state = None

        if reversal_state:
            if decision == "SHORT" and reversal_state.get("is_bullish_reversal"):
                guard_msg = (
                    f"STRUCTURAL_REVERSAL_VETO: Локальный слом структуры вверх "
                    f"(Bullish CHoCH / U-Turn Reclaim + бычий перевес аналитиков). Шорт против разворота заблокирован."
                )
                print(guard_msg)
                if logger:
                    logger.warning(f"[Pipeline] {guard_msg}")
                return FinalTradeDecision(
                    symbol=symbol,
                    decision="HOLD",
                    conviction=0,
                    trade_action="HOLD",
                    strategy_mode=strategy_mode,
                    direction_bias=direction_bias,
                    min_conviction=min_conv,
                    is_actionable=False,
                    directional_confidence=0,
                    entry_quality=0,
                    guard_status="BLOCKED",
                    guard_reason=guard_msg,
                    rejection_tag="STRUCTURAL_REVERSAL_VETO",
                    reasoning_en=f"{reasoning_en}\n\n{guard_msg}".strip(),
                    reasoning_ru=reasoning_ru
                )
            elif decision == "LONG" and reversal_state.get("is_bearish_reversal"):
                guard_msg = (
                    f"STRUCTURAL_REVERSAL_VETO: Локальный слом структуры вниз "
                    f"(Bearish CHoCH / U-Turn Breakdown + медвежий перевес аналитиков). Лонг против разворота заблокирован."
                )
                print(guard_msg)
                if logger:
                    logger.warning(f"[Pipeline] {guard_msg}")
                return FinalTradeDecision(
                    symbol=symbol,
                    decision="HOLD",
                    conviction=0,
                    trade_action="HOLD",
                    strategy_mode=strategy_mode,
                    direction_bias=direction_bias,
                    min_conviction=min_conv,
                    is_actionable=False,
                    directional_confidence=0,
                    entry_quality=0,
                    guard_status="BLOCKED",
                    guard_reason=guard_msg,
                    rejection_tag="STRUCTURAL_REVERSAL_VETO",
                    reasoning_en=f"{reasoning_en}\n\n{guard_msg}".strip(),
                    reasoning_ru=reasoning_ru
                )

        # For REVERSAL_TREND_SHIFT, enforce REDUCE_SIZE by default ($1.35 hard cap)
        if strategy_mode == "REVERSAL_TREND_SHIFT" and decision in ["LONG", "SHORT"] and trade_action == "ENTER":
            trade_action = "REDUCE_SIZE"

        # 1.1 Deterministic ANALYST_QUORUM_GATE (Systemic Module 01 Upgrade)
        is_pullback_retest = bool((market_data or {}).get("is_pullback_retest") or (ceo_proposal or {}).get("is_pullback_retest"))
        trigger_type = (
            (market_data or {}).get("entry_trigger_type")
            or ceo_proposal.get("entry_trigger_type")
            or ("WATCHLIST_RETEST" if is_pullback_retest else "REGULAR_SCAN")
        )
        wl_meta = (
            (market_data or {}).get("watchlist_metadata")
            or ceo_proposal.get("watchlist_metadata")
        )

        if decision in ["LONG", "SHORT"] and trade_action in ["ENTER", "REDUCE_SIZE"] and analyst_reports:
            quorum_ok, quorum_tag, quorum_reason = DeterministicGuard.evaluate_analyst_quorum(
                direction=decision,
                analyst_reports=analyst_reports,
                entry_trigger_type=trigger_type,
                market_data=market_data,
                watchlist_metadata=wl_meta
            )
            if not quorum_ok:
                guard_msg = f"🛡️ [Analyst Quorum Gate] {symbol}: {quorum_reason}"
                print(guard_msg)
                if logger:
                    logger.warning(f"[Pipeline] {guard_msg}")
                decision = "HOLD"
                conviction = 0
                trade_action = "HOLD"
                guard_status = "BLOCKED"
                rejection_tag = quorum_tag
                guard_reason = quorum_reason
                reasoning_en = f"{reasoning_en}\n\n{guard_msg}".strip()

        # 2. Volatility Momentum & Breakout: Confirmed impulse breakdown/breakout enters immediately
        # Only true if market indicators genuinely confirm a breakout with volume spike AND strategy mode is BREAKOUT/VOLATILITY_MOMENTUM;
        # Domain Rationale for Volume Thresholds: In crypto derivatives, upside breakouts suffer high rates of bull traps
        # requiring >120% volume expansion, whereas downside breakdowns cascade via liquidations at baseline (>=100%) volume.
        # Never override WAIT_FOR_PULLBACK for TREND_FOLLOWING, PULLBACK, or RELATIVE_MOMENTUM to prevent buying tops/selling bottoms.
        is_confirmed_breakout = False
        breakout_reason = ""
        if strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"] and market_data and decision in ["LONG", "SHORT"]:
            indicators = market_data.get("indicators") or {}
            try:
                donchian_high = float(indicators.get("donchian_high") or 0.0)
                if not math.isfinite(donchian_high): donchian_high = 0.0
            except (ValueError, TypeError):
                donchian_high = 0.0

            try:
                donchian_low = float(indicators.get("donchian_low") or 0.0)
                if not math.isfinite(donchian_low): donchian_low = 0.0
            except (ValueError, TypeError):
                donchian_low = 0.0

            try:
                vol_spike = float(indicators.get("volume_spike_pct") or 0.0)
                if not math.isfinite(vol_spike): vol_spike = 0.0
            except (ValueError, TypeError):
                vol_spike = 0.0

            try:
                cur_price = float((market_data.get("price_data") or {}).get("current_price") or 0.0)
                if not math.isfinite(cur_price): cur_price = 0.0
            except (ValueError, TypeError):
                cur_price = 0.0

            if decision == "LONG" and donchian_high > 0 and cur_price > donchian_high and vol_spike >= 120.0:
                is_confirmed_breakout = True
                breakout_reason = f"пробой Donchian High ({donchian_high}) с объемом {vol_spike:.1f}%"
            elif decision == "SHORT" and donchian_low > 0 and cur_price < donchian_low and vol_spike >= 100.0:
                is_confirmed_breakout = True
                breakout_reason = f"пробой Donchian Low ({donchian_low}) с объемом {vol_spike:.1f}%"

        if is_confirmed_breakout and trade_action == "WAIT_FOR_PULLBACK" and conviction >= min_conv and decision in ["LONG", "SHORT"]:
            # Only override WAIT_FOR_PULLBACK if entry quality is solid (>= 72%) to avoid buying the top of an overextended move
            if entry_qual >= 72:
                trade_action = "ENTER"
                vm_msg = f"Подтвержденный импульс и пробой ({breakout_reason}, EntryQuality={entry_qual}% >= 72%). Вход по стратегии {strategy_mode} без ожидания отката."
                try:
                    print(f"⚡ [Breakout Override] {symbol}: {vm_msg}")
                except (UnicodeEncodeError, Exception):
                    try:
                        print(f"[Breakout Override] {symbol}: {vm_msg.encode('ascii', errors='replace').decode('ascii')}")
                    except Exception:
                        pass
                if logger:
                    logger.info(f"[System_Core] {vm_msg}")
            else:
                vm_msg = f"⏸️ [Breakout Guard] {symbol}: Пробой подтвержден ({breakout_reason}), но EntryQuality ({entry_qual}%) < 72%. Оставляем WAIT_FOR_PULLBACK для защиты от Bull/Bear Trap."
                try:
                    print(f"⏸️ [Breakout Guard] {symbol}: {vm_msg}")
                except Exception:
                    pass
                if logger:
                    logger.info(f"[System_Core] {vm_msg}")

        # 2.4. VOLUME_EXPLOSION Guard Rule: Volume Expansion (>=250.0%)
        # When volume spikes >=250% on high directional confidence (>=75%) and safe RSI (<78 for LONG, >22 for SHORT),
        # market is in explosive expansion where waiting for pullback guarantees a missed trade.
        # Guards: Check for Climax Top / Exhaustion Wick and SL distance cap.
        from core.config import get_tuned_param
        tuned_reduce_floor = get_tuned_param("min_reduce_size_conv", 71.0)

        has_exhaustion_wick = False
        candles_list = (market_data.get("price_data") or {}).get("candles_20") or [] if market_data else []
        cur_px = float((market_data.get("price_data") or {}).get("current_price") or 0.0) if market_data else 0.0
        if cur_px <= 0 and market_data:
            cur_px = float((market_data.get("indicators") or {}).get("current_price") or 0.0)

        if candles_list and cur_px > 0:
            latest_c = candles_list[-1]
            try:
                c_high = float(latest_c.get("high") or cur_px)
                c_low = float(latest_c.get("low") or cur_px)
                c_range = c_high - c_low
                if c_range > 0:
                    c_pos = (cur_px - c_low) / c_range
                    if decision == "LONG" and c_pos < 0.65:
                        has_exhaustion_wick = True
                    elif decision == "SHORT" and c_pos > 0.35:
                        has_exhaustion_wick = True
            except (ValueError, TypeError):
                pass

        # Check structural SL distance cap (max 3.5% to prevent entering at exhausted wick tops)
        sl_px = float(ceo_proposal.get("sl_price") or 0.0)
        if cur_px > 0 and sl_px > 0:
            if abs(cur_px - sl_px) / cur_px > 0.035:
                has_exhaustion_wick = True

        vol_spike_val = float((market_data.get("indicators") or {}).get("volume_spike_pct") or 0.0) if market_data else 0.0
        rsi_val = float((market_data.get("indicators") or {}).get("rsi_14") or 50.0) if market_data else 50.0
        is_rsi_safe = (rsi_val < 78.0) if decision == "LONG" else (rsi_val > 22.0)
        is_volume_explosion = (
            vol_spike_val >= 250.0
            and dir_conf >= max(75.0, float(min_conv))
            and is_rsi_safe
            and not has_exhaustion_wick
        )

        volume_explosion_triggered = False
        if is_volume_explosion and trade_action in ["WAIT_FOR_PULLBACK", "HOLD"] and decision in ["LONG", "SHORT"]:
            trade_action = "REDUCE_SIZE"
            entry_qual = max(float(entry_qual or 0), tuned_reduce_floor)
            conviction = max(float(conviction or 0), tuned_reduce_floor)
            is_actionable = True
            guard_status = "PASSED"
            volume_explosion_triggered = True
            ceo_proposal["volume_explosion_override"] = True
            ceo_proposal["action_size_mult_override"] = 0.50
            ve_msg = (
                f"🚀 [Volume Explosion] {symbol}: Всплеск объема {vol_spike_val:.1f}% (>=250%), "
                f"DirConf={dir_conf}%, RSI={rsi_val:.1f}. Оверрайд WAIT_FOR_PULLBACK -> REDUCE_SIZE (0.5x по рынку)."
            )
            print(ve_msg)
            if logger:
                logger.info(f"[System_Core] {ve_msg}")

        # 2.5. Disputed Arbitration Guard: Never allow full ENTER on disputed setups
        if ceo_proposal.get("disputed_arbitration") and trade_action == "ENTER":
            trade_action = "REDUCE_SIZE"
            da_msg = "⚖️ [Disputed Arbitration] Размер позиции ограничен REDUCE_SIZE из-за арбитражного спора."
            if logger:
                logger.info(f"[System_Core] {da_msg}")

        # 2.6. Pullback Retest Promotion: If pullback setup reached target, promote to ENTER or REDUCE_SIZE
        is_pullback_retest = bool(
            ceo_proposal.get("is_pullback_retest")
            or (market_data and market_data.get("is_pullback_retest"))
            or (strategy_profile and "RETEST" in str(getattr(strategy_profile, "reasoning", "")).upper())
        )
        if is_pullback_retest and trade_action == "WAIT_FOR_PULLBACK" and dir_conf >= min_conv and decision in ["LONG", "SHORT"]:
            effective_eq = max(entry_qual, dir_conf - 10)
            if effective_eq >= 60:
                entry_qual = effective_eq
                trade_action = "REDUCE_SIZE" if entry_qual < min_conv else "ENTER"
                conviction = max(conviction, min_conv)
                retest_msg = f"Откат к целевой зоне подтверждён (PULLBACK_RETEST). Вход по направлению {decision} ({trade_action}, EQ={entry_qual}%) без повторного ожидания."
                print(f"🎯 [Pullback Retest Confirmed] {symbol}: {retest_msg}")
                if logger:
                    logger.info(f"[System_Core] {retest_msg}")

        # 2.7. Debate Completeness Guard: Block regular entries when analytical debate is degraded
        debate_status = ceo_proposal.get("debate_status", "COMPLETE")
        if debate_status in ["DEGRADED_BULL_FAILED", "DEGRADED_BEAR_FAILED", "FAILED"] and decision in ["LONG", "SHORT"]:
            from core.config import config
            is_anti_bot_mr = bool(getattr(config, "ANTI_BOT_MODE", False) or strategy_mode == "MEAN_REVERSION")
            if is_confirmed_breakout:
                bypass_msg = f"⚠️ [Debate Guard Bypass] Неполные дебаты ({debate_status}), но подтверждён механический импульсный прорыв ({breakout_reason}). Вход разрешён по правилу исключения Breakout."
                print(bypass_msg)
                if logger:
                    logger.warning(f"[Pipeline] {bypass_msg}")
                reasoning_en = f"{reasoning_en}\n\n{bypass_msg}".strip()
            elif is_anti_bot_mr:
                bypass_msg = f"🦈 [Debate Guard Bypass] Неполные дебаты ({debate_status}), но активен Anti-Bot Predator Mode ({strategy_mode}). Вход разрешён по правилу институционального перехвата ликвидности."
                print(bypass_msg)
                if logger:
                    logger.warning(f"[Pipeline] {bypass_msg}")
                reasoning_en = f"{reasoning_en}\n\n{bypass_msg}".strip()
            else:
                guard_msg = f"🛡️ [Debate Guard] Дебаты оппонентов неполные ({debate_status}). Вход заблокирован детерминированным гардом (требуется полноценный двусторонний анализ)."
                print(guard_msg)
                if logger:
                    logger.warning(f"[Pipeline] {guard_msg}")
                decision = "HOLD"
                conviction = 0
                trade_action = "HOLD"
                guard_status = "BLOCKED"
                rejection_tag = "INCOMPLETE_DEBATE"
                guard_reason = guard_msg
                reasoning_en = f"{reasoning_en}\n\n{guard_msg}".strip()

        # 3. Actionability, Conviction & Pullback Checks
        is_actionable = True
        if decision not in ["LONG", "SHORT"]:
            is_actionable = False
            guard_status = "HOLD" if not rejection_tag else "BLOCKED"
            rejection_tag = rejection_tag or ceo_proposal.get("hold_category", "CEO_HOLD")
            guard_reason = f"Пропущен из-за решения CEO ({decision})" if not rejection_tag or rejection_tag == "CEO_HOLD" else guard_reason
        elif trade_action == "WAIT_FOR_PULLBACK":
            from core.config import config
            if getattr(config, "ANTI_BOT_MODE", False) and strategy_mode == "MEAN_REVERSION":
                trade_action = "ENTER"
                if entry_qual < 70:
                    entry_qual = 75.0
                conviction = max(float(conviction or 0), float(min_conv))
                if logger:
                    logger.info(f"[System_Core] 🦈 [Anti-Bot] Оверрайд WAIT_FOR_PULLBACK -> ENTER: вход на пике истощения ботов.")
            else:
                is_actionable = False
                guard_status = "PULLBACK_WATCHLIST"
                rejection_tag = "WAIT_FOR_PULLBACK"
                guard_reason = f"WAIT_FOR_PULLBACK: Цена оторвана от базы (Качество входа {entry_qual}% < 70% при уверенности тренда {dir_conf}%). Сетап зарегистрирован в Pullback Watchlist для непрерывного мониторинга отката."
        elif entry_qual < 60:
            # Rule: Не снижать порог с 60% просто ради увеличения числа сделок.
            # Если вход запоздал, правильное действие — дождаться нового сетапа или пропустить сделку, а не принудительно открыть позицию.
            is_actionable = False
            guard_status = "BLOCKED"
            rejection_tag = "POOR_ENTRY_QUALITY"
            guard_reason = f"Низкое качество входа: Entry Quality ({entry_qual}% < 60%). Вход запоздал или несет невыгодный Risk/Reward. Принудительное открытие запрещено."
        else:
            is_retest = bool(
                is_pullback_retest
                or ceo_proposal.get("is_pullback_retest")
                or (market_data and market_data.get("is_pullback_retest"))
                or (strategy_profile and "RETEST" in str(getattr(strategy_profile, "reasoning", "")).upper())
            )

            # Calibrated min_reduce_size_conv with safeguard for PullbackRadar
            from core.config import get_tuned_param
            tuned_min_reduce_conv = get_tuned_param("min_reduce_size_conv", 71.0)
            # Safeguard 1: Confirmed pullbacks retain preferential corridor max(62.0, tuned - 6.0) (e.g. 65.0%)
            effective_reduce_threshold = max(62.0, tuned_min_reduce_conv - 6.0) if is_retest else tuned_min_reduce_conv

            if trade_action == "ENTER" and conviction < min_conv and conviction >= effective_reduce_threshold:
                trade_action = "REDUCE_SIZE"
                clamp_msg = f"Понижение с ENTER до REDUCE_SIZE: уверенность ({conviction}%) ниже min_conv ({min_conv}%), но >= {effective_reduce_threshold:.1f}%."
                if logger:
                    logger.info(f"[System_Core] {clamp_msg}")

            effective_min_conv = min(float(min_conv), effective_reduce_threshold) if (trade_action == "REDUCE_SIZE" or is_retest) else float(min_conv)
            if conviction < effective_min_conv:
                is_actionable = False
                guard_status = "BLOCKED"
                rejection_tag = "LOW_CONFIDENCE"
                guard_reason = f"Пропущен из-за фильтра CEO (Уверенность {conviction}% < {effective_min_conv:.0f}%)"

        # 4. Funding Rate Gate (Deterministic derivative protection)
        if is_actionable and market_data:
            derivatives = market_data.get("derivatives_data") or {}
            funding_rate = float(derivatives.get("funding_rate_hourly") or derivatives.get("funding_rate") or 0.0)
            
            # Contrarian funding bonus: when market crowd pays our trade direction
            if (decision == "LONG" and funding_rate < -0.00005) or (decision == "SHORT" and funding_rate > 0.00005):
                conviction = min(100, conviction + 5)
                if logger:
                    logger.info(f"[System_Core] 💎 Contrarian funding advantage detected ({funding_rate*100:+.4f}%/h). Conviction boosted +5 -> {conviction}%.")

            # Hard funding veto: reject trades paying exorbitant fees (> 0.02%/hr = ~0.48%/day)
            funding_veto_threshold = 0.0002
            if decision == "LONG" and funding_rate > funding_veto_threshold:
                is_actionable = False
                guard_status = "BLOCKED"
                rejection_tag = "FUNDING_VETO"
                guard_reason = f"Фандинг гейт: Запрет LONG при экстремально высоком фандинге ({funding_rate*100:.3f}%/ч). Переплата съест риск."
                print(f"⏸️ Пропуск {symbol}. {guard_reason}")
                if logger:
                    logger.info(f"[System_Core] {guard_reason}")
            elif decision == "SHORT" and funding_rate < -funding_veto_threshold:
                is_actionable = False
                guard_status = "BLOCKED"
                rejection_tag = "FUNDING_VETO"
                guard_reason = f"Фандинг гейт: Запрет SHORT при экстремально отрицательном фандинге ({funding_rate*100:.3f}%/ч). Переплата съест риск."
                print(f"⏸️ Пропуск {symbol}. {guard_reason}")
                if logger:
                    logger.info(f"[System_Core] {guard_reason}")

        # 5. Anti-Whipsaw & Extreme Extension Guard (Prevent 'Shorting the Bottom' / 'Longing the Top')
        if is_actionable and market_data and strategy_mode == "TREND_FOLLOWING":
            indicators = market_data.get("indicators") or {}
            raw_rsi = indicators.get("rsi_14")
            rsi = float(raw_rsi) if raw_rsi is not None else None
            
            raw_bb_pos = indicators.get("bb_position_pct") if "bb_position_pct" in indicators else indicators.get("bb_pos")
            bb_pos = float(raw_bb_pos) if raw_bb_pos is not None else None

            # Multi-timeframe and momentum context to avoid cutting off legitimate trend breakouts / dumps
            mtf_data = market_data.get("multi_timeframe") or {}
            mtf_alignment = mtf_data.get("mtf_alignment", "")
            trend_1h = mtf_data.get("trend_1h", "")
            vol_spike = float(indicators.get("volume_spike_pct") or 0.0)
            algo_signals = indicators.get("algo_signals") or {}
            raw_rsi_div = str(algo_signals.get("rsi_divergence") or "").strip().lower()
            rsi_div = raw_rsi_div.upper()

            trend_15m = mtf_data.get("trend_15m", "")

            # 1H RSI extraction (from mtf_data or nested tf_1h if present)
            raw_rsi_1h = None
            if "rsi_1h" in mtf_data:
                raw_rsi_1h = mtf_data.get("rsi_1h")
            elif "indicators_1h" in mtf_data and isinstance(mtf_data["indicators_1h"], dict):
                raw_rsi_1h = mtf_data["indicators_1h"].get("rsi_14")
            elif "tf_1h" in mtf_data and isinstance(mtf_data["tf_1h"], dict):
                raw_rsi_1h = mtf_data["tf_1h"].get("rsi_14")
            rsi_1h = float(raw_rsi_1h) if raw_rsi_1h is not None else None

            # Price stretch from EMA-20 measured in ATR units
            price_data = market_data.get("price_data") or {}
            curr_px = float(price_data.get("current_price") or indicators.get("current_price") or 0.0)
            ema_20 = float(indicators.get("ema_20") or 0.0)
            atr_14 = float(indicators.get("atr_14") or 0.0)
            ema_stretch_atr = (abs(curr_px - ema_20) / atr_14) if (atr_14 > 0 and ema_20 > 0 and curr_px > 0) else 0.0

            # 5.1 Deterministic Trend Exhaustion Evaluation (Two-Zone Model)
            if rsi is not None and decision in ["LONG", "SHORT"]:
                has_opposing_div = (decision == "SHORT" and raw_rsi_div == "bullish") or (decision == "LONG" and raw_rsi_div == "bearish")
                exhaustion = DeterministicGuard.evaluate_trend_exhaustion(
                    direction=decision,
                    rsi_15m=rsi,
                    rsi_1h=rsi_1h if rsi_1h is not None else (30.0 if (decision == "SHORT" and trend_1h == "BEARISH") else (70.0 if (decision == "LONG" and trend_1h == "BULLISH") else 50.0)),
                    has_opposing_divergence=has_opposing_div,
                    ema_stretch_atr=ema_stretch_atr,
                    bb_pos=bb_pos
                )

                if exhaustion["action"] == "VETO":
                    is_actionable = False
                    guard_status = "BLOCKED"
                    rejection_tag = "TREND_EXHAUSTION_VETO"
                    guard_reason = exhaustion["reason"]
                    try:
                        print(f"⏸️ Пропуск {symbol}. {guard_reason}")
                    except UnicodeEncodeError:
                        pass
                    if logger:
                        logger.info(f"[System_Core] {guard_reason}")

                elif exhaustion["action"] == "SCALE_DOWN" and is_actionable:
                    # Soft Exhaustion: Enforce REDUCE_SIZE and 4x leverage cap without double-penalizing risk
                    if not ceo_proposal.get("disputed_arbitration") and not volume_explosion_triggered:
                        is_actionable = False
                        guard_status = "PULLBACK_WATCHLIST"
                        trade_action = "WAIT_FOR_PULLBACK"
                        rejection_tag = "WAIT_FOR_PULLBACK"
                        guard_reason = f"Истощение тренда (Soft Exhaustion): {exhaustion['reason']} -> Переведено в WAIT_FOR_PULLBACK"
                        if logger:
                            logger.info(f"[System_Core] ⏸️ {guard_reason}")
                    else:
                        trade_action = "REDUCE_SIZE"
                        ceo_proposal["exhaustion_scale"] = True
                        ceo_proposal["max_leverage_override"] = exhaustion.get("max_leverage", 4.0)
                        ceo_proposal["risk_mult_override"] = exhaustion.get("risk_mult", 0.50)
                        if logger:
                            logger.info(f"[System_Core] ⚠️ {exhaustion['reason']} -> Clamped trade_action=REDUCE_SIZE, max_leverage=4.0x")

            # 5.2 Classic Anti-Whipsaw Extension Guard (Prevent counter-trend chops / extreme extensions)
            from core.config import config
            is_anti_bot_mr = bool(getattr(config, "ANTI_BOT_MODE", False) and strategy_mode == "MEAN_REVERSION")
            if is_actionable and not is_anti_bot_mr:
                has_macro_trend = (mtf_alignment == "FULL_ALIGNMENT") or (
                    (mtf_alignment not in ["MIXED_CHOP", "TRANSITION"]) and (dir_conf >= 80)
                )
                is_trend_continuation_short = (
                    (
                        has_macro_trend
                        or (trend_1h == "BEARISH" and vol_spike >= 100.0)
                        or (trend_15m == "BEARISH" and vol_spike >= 150.0)
                    )
                    and (rsi is None or rsi >= 24.0 or (has_macro_trend and rsi >= 20.0))
                )

                is_trend_continuation_long = (
                    (
                        has_macro_trend
                        or (trend_1h == "BULLISH" and vol_spike >= 100.0)
                        or (trend_15m == "BULLISH" and vol_spike >= 150.0)
                    )
                    and (rsi is None or rsi <= 76.0 or (has_macro_trend and rsi <= 80.0))
                )
                
                if decision == "SHORT":
                    # Hard veto on true extreme extension (RSI < 24.0 or (RSI < 32.0 with opposing bullish divergence))
                    is_extreme_short = (rsi is not None and rsi < 24.0) or (rsi is not None and rsi < 32.0 and rsi_div == "BULLISH")
                    is_extended = (rsi is not None and rsi < 35.0) or (bb_pos is not None and bb_pos < 10.0)
                    if (is_extreme_short and not (has_macro_trend and rsi >= 20.0)) or (is_extended and not is_trend_continuation_short and exhaustion.get("action") != "SCALE_DOWN"):
                        is_actionable = False
                        guard_status = "BLOCKED"
                        rejection_tag = "EXTREME_EXTENSION_VETO"
                        rsi_str = f"RSI={rsi:.1f}" if rsi is not None else "RSI=N/A"
                        bb_str = f"bb_pos={bb_pos:.1f}%" if bb_pos is not None else "bb_pos=N/A"
                        guard_reason = f"Анти-распил: Запрет SHORT в перепроданный рынок без подтверждения тренда ({rsi_str}, {bb_str}). Риск отскока слишком высок."
                        try:
                            print(f"⏸️ Пропуск {symbol}. {guard_reason}")
                        except UnicodeEncodeError:
                            pass
                        if logger:
                            logger.info(f"[System_Core] {guard_reason}")
                            
                elif decision == "LONG":
                    # Hard veto on true extreme extension (RSI > 76.0 or (RSI > 68.0 with opposing bearish divergence))
                    is_extreme_long = (rsi is not None and rsi > 76.0) or (rsi is not None and rsi > 68.0 and rsi_div == "BEARISH")
                    is_extended = (rsi is not None and rsi > 65.0) or (bb_pos is not None and bb_pos > 90.0)
                    if (is_extreme_long and not (has_macro_trend and rsi <= 80.0)) or (is_extended and not is_trend_continuation_long and exhaustion.get("action") != "SCALE_DOWN"):
                        is_actionable = False
                        guard_status = "BLOCKED"
                        rejection_tag = "EXTREME_EXTENSION_VETO"
                        rsi_str = f"RSI={rsi:.1f}" if rsi is not None else "RSI=N/A"
                        bb_str = f"bb_pos={bb_pos:.1f}%" if bb_pos is not None else "bb_pos=N/A"
                        guard_reason = f"Анти-распил: Запрет LONG в перекупленный рынок без подтверждения тренда ({rsi_str}, {bb_str}). Риск коррекции слишком высок."
                        try:
                            print(f"⏸️ Пропуск {symbol}. {guard_reason}")
                        except UnicodeEncodeError:
                            pass
                        if logger:
                            logger.info(f"[System_Core] {guard_reason}")

        # 5.2. Climatic Breakout & Overextension Protection: Avoid buying the tip of an overextended wave
        if is_actionable and market_data and strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"]:
            indicators = market_data.get("indicators") or {}
            raw_rsi = indicators.get("rsi_14")
            rsi = float(raw_rsi) if raw_rsi is not None else None
            ema_20 = float(indicators.get("ema_20") or 0.0)
            atr_14 = float(indicators.get("atr_14") or indicators.get("atr") or 0.0)
            bb_pos = float(indicators.get("bb_position_pct", indicators.get("bb_pos", 50.0)) or 50.0)
            cur_px = float((market_data.get("price_data") or {}).get("current_price") or indicators.get("current_price") or 0.0)
            ema_stretch_atr = (abs(cur_px - ema_20) / atr_14) if (atr_14 > 0 and ema_20 > 0 and cur_px > 0) else 0.0

            if decision == "LONG":
                if rsi is not None and rsi > 80.0:
                    trade_action = "WAIT_FOR_PULLBACK"
                    is_actionable = False
                    guard_status = "PULLBACK_WATCHLIST"
                    rejection_tag = "WAIT_FOR_PULLBACK"
                    guard_reason = f"Климатический пробой: RSI={rsi:.1f} > 80. Покупка вершины свечи запрещена. Переведено в WAIT_FOR_PULLBACK."
                elif ema_stretch_atr > 3.2 and (bb_pos > 130.0 or (rsi is not None and rsi > 74.0)):
                    trade_action = "WAIT_FOR_PULLBACK"
                    is_actionable = False
                    guard_status = "PULLBACK_WATCHLIST"
                    rejection_tag = "WAIT_FOR_PULLBACK"
                    guard_reason = (
                        f"Запоздалый пробой (Overextended Breakout): Цена оторвалась от EMA-20 на {ema_stretch_atr:.1f}x ATR (>3.2x) "
                        f"при bb_pos={bb_pos:.1f}%, RSI={(rsi if rsi is not None else 0.0):.1f}. Вход вдогонку запрещен -> WAIT_FOR_PULLBACK."
                    )
                if not is_actionable and logger:
                    logger.info(f"[System_Core] {guard_reason}")
            elif decision == "SHORT":
                if rsi is not None and rsi < 20.0:
                    trade_action = "WAIT_FOR_PULLBACK"
                    is_actionable = False
                    guard_status = "PULLBACK_WATCHLIST"
                    rejection_tag = "WAIT_FOR_PULLBACK"
                    guard_reason = f"Климатический пробой: RSI={rsi:.1f} < 20. Продажа дна паники запрещена. Переведено в WAIT_FOR_PULLBACK."
                elif ema_stretch_atr > 3.2 and (bb_pos < -30.0 or (rsi is not None and rsi < 26.0)):
                    trade_action = "WAIT_FOR_PULLBACK"
                    is_actionable = False
                    guard_status = "PULLBACK_WATCHLIST"
                    rejection_tag = "WAIT_FOR_PULLBACK"
                    guard_reason = (
                        f"Запоздалый пробой (Overextended Breakdown): Цена оторвалась от EMA-20 на {ema_stretch_atr:.1f}x ATR (>3.2x) "
                        f"при bb_pos={bb_pos:.1f}%, RSI={(rsi if rsi is not None else 0.0):.1f}. Вход вдогонку запрещен -> WAIT_FOR_PULLBACK."
                    )
                if not is_actionable and logger:
                    logger.info(f"[System_Core] {guard_reason}")

        # 5.3. Anti-Chase Guard for TREND_FOLLOWING: Prohibit market ENTER on outer third of Bollinger Band
        if is_actionable and market_data and strategy_mode == "TREND_FOLLOWING" and trade_action in ["ENTER", "REDUCE_SIZE"] and not is_pullback_retest:
            indicators = market_data.get("indicators") or {}
            raw_rsi = indicators.get("rsi_14", indicators.get("rsi"))
            rsi_val = float(raw_rsi) if raw_rsi is not None else None
            bb_pos_val = float(indicators.get("bb_position_pct", indicators.get("bb_pos", 50.0)) or 50.0)

            if decision == "SHORT" and bb_pos_val < 30.0 and (rsi_val is not None and rsi_val < 40.0):
                trade_action = "WAIT_FOR_PULLBACK"
                is_actionable = False
                guard_status = "PULLBACK_WATCHLIST"
                rejection_tag = "WAIT_FOR_PULLBACK"
                guard_reason = (
                    f"Anti-Chase Guard: TREND_FOLLOWING SHORT в нижней трети канала Боллинджера "
                    f"(bb_pos={bb_pos_val:.1f}% < 30.0%, RSI={rsi_val:.1f} < 40.0). Вход по рынку запрещен -> WAIT_FOR_PULLBACK к EMA-20."
                )
                if logger:
                    logger.info(f"[System_Core] {guard_reason}")
            elif decision == "LONG" and bb_pos_val > 70.0 and (rsi_val is not None and rsi_val > 60.0):
                trade_action = "WAIT_FOR_PULLBACK"
                is_actionable = False
                guard_status = "PULLBACK_WATCHLIST"
                rejection_tag = "WAIT_FOR_PULLBACK"
                guard_reason = (
                    f"Anti-Chase Guard: TREND_FOLLOWING LONG в верхней трети канала Боллинджера "
                    f"(bb_pos={bb_pos_val:.1f}% > 70.0%, RSI={rsi_val:.1f} > 60.0). Вход по рынку запрещен -> WAIT_FOR_PULLBACK к EMA-20."
                )
                if logger:
                    logger.info(f"[System_Core] {guard_reason}")

        # Anti-Bot Predator Mode: Bypass ANALYST_DISAGREEMENT and COUNTER_ANALYST_VETO for MEAN_REVERSION
        from core.config import config
        is_anti_bot_mr = bool(getattr(config, "ANTI_BOT_MODE", False) or strategy_mode == "MEAN_REVERSION")
        if is_anti_bot_mr:
            if rejection_tag in ["ANALYST_DISAGREEMENT", "COUNTER_ANALYST_VETO"] or ceo_proposal.get("hold_category") in ["ANALYST_DISAGREEMENT", "COUNTER_ANALYST_VETO"]:
                rejection_tag = None
                if decision in ["LONG", "SHORT"]:
                    is_actionable = True
                    guard_status = "PASSED"
                    guard_reason = "Passed deterministic guard (Anti-Bot Predator bypass of analyst disagreement)."

        # ── Step 2.9: Module 03 Systemic Routing (Decoupled C_dir vs Q_loc) ──
        risk_bd = (ceo_proposal.get("risk_breakdown") or {})
        ext_pen = abs(float(risk_bd.get("price_extension", 0.0) or 0.0))
        calc_q_loc = max(0.0, min(100.0, 100.0 - (ext_pen * 4.0)))
        q_loc = float(ceo_proposal.get("location_quality", calc_q_loc) or calc_q_loc)

        if decision in ["LONG", "SHORT"] and not is_anti_bot_mr and not is_pullback_retest and not volume_explosion_triggered:
            if dir_conf < 65:
                # Case 3: Low C_dir < 65% => HOLD (No structural edge, discarded)
                decision = "HOLD"
                trade_action = "HOLD"
                is_actionable = False
                guard_status = "HOLD"
                rejection_tag = "LOW_DIRECTIONAL_CONVICTION"
                guard_reason = f"Directional conviction ({dir_conf}% < 65%) insufficient for directional trade. Routed to HOLD."
            elif q_loc < 60.0:
                # Case 2: High C_dir >= 65% AND Low Q_loc < 60% => WAIT_FOR_PULLBACK
                trade_action = "WAIT_FOR_PULLBACK"
                is_actionable = False
                guard_status = "PULLBACK_WATCHLIST"
                rejection_tag = "WAIT_FOR_PULLBACK"
                guard_reason = f"Location quality ({q_loc:.1f}% < 60%) extended from value. Routed to WAIT_FOR_PULLBACK at calculated P*."

        # ── Step 3: Hard ban on immediate market entry for REDUCE_SIZE / weak conviction / poor quality ──
        # Only signals with ENTER (conviction >= 75%, entry_quality >= 73%) are allowed for immediate market execution.
        if is_actionable and decision in ["LONG", "SHORT"]:
            is_anti_bot_override = bool(getattr(config, "ANTI_BOT_MODE", False) and strategy_mode == "MEAN_REVERSION")
            is_disputed = bool(ceo_proposal.get("disputed_arbitration", False))
            if not is_anti_bot_override and not is_disputed and not is_pullback_retest and not volume_explosion_triggered:
                if trade_action == "REDUCE_SIZE" or (entry_qual < 73.0 and conviction < 75.0):
                    is_actionable = False
                    guard_status = "PULLBACK_WATCHLIST"
                    trade_action = "WAIT_FOR_PULLBACK"
                    rejection_tag = "WAIT_FOR_PULLBACK"
                    guard_reason = (
                        f"WAIT_FOR_PULLBACK: Сигнал {decision} требует подтверждения отката "
                        f"(Conviction={conviction:.0f}% {'< 75%' if conviction < 75.0 else 'OK'}, "
                        f"EntryQuality={entry_qual:.1f}% {'< 73%' if entry_qual < 73.0 else 'OK'}, "
                        f"Action={trade_action}). Немедленный рыночный вход запрещен во избежание открытия на дне/вершине импульса. "
                        f"Сетап зарегистрирован в Pullback Watchlist."
                    )
                    if logger:
                        logger.info(f"[System_Core] ⏸️ {guard_reason}")

        # Synchronize back to ceo_proposal dict for backward compatibility
        if symbol:
            ceo_proposal["symbol"] = symbol
        ceo_proposal["decision"] = decision
        ceo_proposal["conviction"] = conviction
        ceo_proposal["entry_quality"] = entry_qual
        ceo_proposal["directional_confidence"] = dir_conf
        ceo_proposal["trade_action"] = trade_action
        ceo_proposal["is_actionable"] = is_actionable
        ceo_proposal["guard_status"] = guard_status
        ceo_proposal["reasoning_en"] = reasoning_en
        if rejection_tag:
            ceo_proposal["rejection_tag"] = rejection_tag
        if decision == "HOLD":
            if raw_decision == "HOLD":
                guard_status = "HOLD"
                guard_reason = "CEO decided HOLD (No actionable edge)"
                if not rejection_tag:
                    rejection_tag = "CEO_HOLD"
            else:
                guard_status = "BLOCKED"
            ceo_proposal["hold_category"] = rejection_tag or "CEO_HOLD"

        return FinalTradeDecision(
            symbol=symbol,
            decision=decision,
            conviction=conviction,
            trade_action=trade_action,
            strategy_mode=strategy_mode,
            direction_bias=direction_bias,
            min_conviction=min_conv,
            is_actionable=is_actionable,
            guard_status=guard_status,
            guard_reason=guard_reason,
            rejection_tag=rejection_tag,
            directional_confidence=dir_conf,
            entry_quality=entry_qual,
            reasoning_en=reasoning_en,
            reasoning_ru=reasoning_ru,
            raw_ceo_verdict=ceo_proposal,
            conviction_for_risk=float(ceo_proposal.get("conviction_for_risk", conviction) or conviction),
            volume_explosion_override=volume_explosion_triggered,
            action_size_mult_override=0.50 if volume_explosion_triggered else None,
            entry_trigger_type=trigger_type,
            watchlist_metadata=wl_meta,
            target_pullback_price=ceo_proposal.get("target_pullback_price")
        )


DeterministicGuard.validate = DeterministicGuard.evaluate
evaluate_structural_reversal_state = DeterministicGuard.evaluate_structural_reversal_state

```

---

## FILE: python/core/directional_quarantine.py

```python
import time
import os
from typing import Dict, List, Tuple, Optional
from core.state_store import StateStore

class DirectionalQuarantine:
    """
    INVARIANT 2: Stateful Directional Slot Quarantine on Stop-Out.
    Tracks stopouts (realized_r <= -0.35) by direction ('LONG', 'SHORT').
    
    Rules:
    1. Single Stop-Out Slot Quarantine (90 Minutes / 5400s):
       Whenever 1 trade closes with realized_r <= -0.35 in direction D,
       reduce the directional capacity (effective_directional_cap) by 1 (e.g. from 2 to 1).
    2. Double Stop-Out Directional Freeze (120 Minutes / 7200s):
       If 2 trades in direction D close with realized_r <= -0.35 within a rolling 180-minute window (10800s),
       freeze all new entries in direction D (effective_directional_cap = 0) for 120 minutes (7200s).
    """

    STORAGE_FILE = "data/memory/directional_quarantine.json"

    def __init__(self):
        self._stopouts: Dict[str, List[float]] = {"LONG": [], "SHORT": []}
        self._loaded = False

    def _ensure_loaded(self):
        if self._loaded:
            return
        self._loaded = True
        
        # 1. Load persisted quarantine state if present
        data = StateStore.load(self.STORAGE_FILE, default=None)
        if isinstance(data, dict):
            for d in ["LONG", "SHORT"]:
                raw_list = data.get(d, [])
                if isinstance(raw_list, list):
                    self._stopouts[d] = [float(ts) for ts in raw_list if isinstance(ts, (int, float))]
        
        # 2. Backfill from trade_journal.json to guarantee statefulness across cold restarts
        try:
            journal = StateStore.load("data/memory/trade_journal.json", default=[])
            if isinstance(journal, list):
                now = time.time()
                for trade in journal:
                    if not isinstance(trade, dict):
                        continue
                    direction = str(trade.get("direction", "")).upper()
                    if direction not in ["LONG", "SHORT"]:
                        continue
                    realized_r = float(trade.get("realized_r", 0.0) or 0.0)
                    close_ts = float(trade.get("close_time", 0.0) or trade.get("timestamp", 0.0) or 0.0)
                    if realized_r <= -0.35 and close_ts > 0 and (now - close_ts) <= 86400:
                        if close_ts not in self._stopouts[direction]:
                            self._stopouts[direction].append(close_ts)
                            self._stopouts[direction].sort()
        except Exception:
            pass

        self._prune_old()

    def _prune_old(self, max_age_seconds: float = 86400.0, now_ts: Optional[float] = None):
        now = float(now_ts if now_ts is not None else time.time())
        for d in ["LONG", "SHORT"]:
            self._stopouts[d] = [ts for ts in self._stopouts.get(d, []) if (now - ts) <= max_age_seconds]

    def _save(self, now_ts: Optional[float] = None):
        self._prune_old(now_ts=now_ts)
        try:
            StateStore.save(self.STORAGE_FILE, self._stopouts)
        except Exception:
            pass

    def record_stopout(self, direction: str, timestamp: Optional[float] = None, realized_r: float = 0.0):
        """Records a stopout event if realized_r <= -0.35."""
        if realized_r > -0.35:
            return
        self._ensure_loaded()
        dir_up = str(direction).upper()
        if dir_up not in ["LONG", "SHORT"]:
            return
        ts = float(timestamp if timestamp is not None else time.time())
        if ts not in self._stopouts[dir_up]:
            self._stopouts[dir_up].append(ts)
            self._stopouts[dir_up].sort()
            self._save(now_ts=ts)

    def get_effective_directional_cap(
        self,
        direction: str,
        base_cap: int = 2,
        now_ts: Optional[float] = None
    ) -> Tuple[int, str]:
        """
        Calculates the effective directional cap for direction D.
        Returns: (effective_cap, reason_str)
        """
        self._ensure_loaded()
        dir_up = str(direction).upper()
        if dir_up not in ["LONG", "SHORT"]:
            return base_cap, "OK"

        now = float(now_ts if now_ts is not None else time.time())
        # All stopouts in direction D within rolling 180 min (10800s)
        stops_180m = [ts for ts in self._stopouts.get(dir_up, []) if (now - ts) <= 10800.0]
        recent_count = len(stops_180m)
        most_recent_ts = max(stops_180m) if stops_180m else 0.0
        elapsed_since_most_recent = (now - most_recent_ts) if most_recent_ts > 0 else float("inf")

        # 1. Double Stop-Out Directional Freeze (120 Minutes / 7200s)
        if recent_count >= 2 and elapsed_since_most_recent <= 7200.0:
            rem_m = int(max(1, (7200.0 - elapsed_since_most_recent) // 60))
            reason = (
                f"DOUBLE_STOPOUT_FREEZE: {recent_count} stopouts (<= -0.35R) in {dir_up} within 180m. "
                f"All new {dir_up} entries frozen (cap=0, {rem_m}m remaining)."
            )
            return 0, reason

        # 2. Single Stop-Out Slot Quarantine (90 Minutes / 5400s)
        if recent_count >= 1 and elapsed_since_most_recent <= 5400.0:
            rem_m = int(max(1, (5400.0 - elapsed_since_most_recent) // 60))
            effective_cap = max(0, base_cap - 1)
            reason = (
                f"SINGLE_STOPOUT_QUARANTINE: {recent_count} stopout (<= -0.35R) in {dir_up} within 90m. "
                f"{dir_up} cap reduced from {base_cap} to {effective_cap} ({rem_m}m remaining)."
            )
            return effective_cap, reason

        return base_cap, "OK"

    def reset_quarantine(self):
        """Testing utility to clear state."""
        self._stopouts = {"LONG": [], "SHORT": []}
        self._loaded = True
        self._save()

# Global singleton
directional_quarantine = DirectionalQuarantine()

```

---

## FILE: python/core/decision_replay.py

```python
import os
import sys
import json
import time
import math
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from core.models import FinalTradeDecision
from core.deterministic_guard import DeterministicGuard
from core.strategy_router import StrategyProfile
from agents.ceo_agent import normalize_mtf_trend


class MockRiskRules:
    """Mock risk rules provider for offline deterministic replay without exchange dependencies."""
    def _get_profile_rules(self, profile: str, strategy_mode: str) -> Dict[str, Any]:
        thresholds = {
            "CONSERVATIVE": 80,
            "BALANCED": 75,
            "AGGRESSIVE": 70
        }
        min_conv = thresholds.get(profile, 75)
        if strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"]:
            min_conv = max(65, min_conv - 5)
        return {"min_conviction": min_conv}


class CapturedRiskRules:
    """Replays using the exact captured min_conviction threshold from the candidate snapshot."""
    def __init__(self, min_conviction: int = 75):
        self.min_conviction = min_conviction
        self.MIN_CONVICTION_TO_TRADE = min_conviction

    def _get_profile_rules(self, profile: str, strategy_mode: str) -> Dict[str, Any]:
        return {"min_conviction": self.min_conviction}


def _is_valid_positive_finite(val: Any) -> bool:
    if val is None:
        return False
    try:
        f = float(val)
        return math.isfinite(f) and f > 0.0
    except (ValueError, TypeError):
        return False


def _is_valid_nonneg_finite(val: Any) -> bool:
    if val is None:
        return False
    try:
        f = float(val)
        return math.isfinite(f) and f >= 0.0
    except (ValueError, TypeError):
        return False


def _is_valid_finite(val: Any) -> bool:
    if val is None:
        return False
    try:
        f = float(val)
        return math.isfinite(f)
    except (ValueError, TypeError):
        return False


def _validate_donchian_for_direction(mgi: Dict[str, Any], direction: str) -> bool:
    """
    Directional Donchian validation (Audit Point 2):
    - For LONG: donchian_high must be a valid positive finite float.
    - For SHORT: donchian_low must be a valid positive finite float.
    - If both boundaries exist and are positive finite, ensure donchian_high >= donchian_low.
    - For NEUTRAL/HOLD: at least one boundary must be a valid positive finite float.
    """
    if not isinstance(mgi, dict):
        return False
    dh = mgi.get("donchian_high")
    dl = mgi.get("donchian_low")

    if _is_valid_positive_finite(dh) and _is_valid_positive_finite(dl):
        if float(dh) < float(dl):
            return False

    norm_dir = (direction or "").upper()
    if norm_dir == "LONG":
        return _is_valid_positive_finite(dh)
    elif norm_dir == "SHORT":
        return _is_valid_positive_finite(dl)
    else:
        return _is_valid_positive_finite(dh) or _is_valid_positive_finite(dl)


def _validate_mtf_trend_data(mgi: Dict[str, Any]) -> bool:
    """
    Strict MTF trend data validation (Audit Point 3):
    - multi_timeframe must be a non-empty dictionary.
    - Checks actual trend fields: trend_1h and trend_4h (or nested tf_1h.trend / tf_4h.trend).
    - Requires at least one timeframe to normalize to a valid canonical trend state (BULLISH, BEARISH, NEUTRAL).
    - If raw trend strings are provided, they must NOT normalize to None (rejecting 'unknown', 'n/a', garbage).
    - Differentiates NEUTRAL trend (valid market state) from missing/unknown trend data.
    """
    if not isinstance(mgi, dict):
        return False
    mtf = mgi.get("multi_timeframe")
    if not mtf or not isinstance(mtf, dict):
        return False

    tf_1h = mtf.get("tf_1h") if isinstance(mtf.get("tf_1h"), dict) else {}
    tf_4h = mtf.get("tf_4h") if isinstance(mtf.get("tf_4h"), dict) else {}
    t1_raw = (tf_1h.get("trend") if isinstance(tf_1h, dict) else None) or mtf.get("trend_1h")
    t4_raw = (tf_4h.get("trend") if isinstance(tf_4h, dict) else None) or mtf.get("trend_4h")

    norm_1h = normalize_mtf_trend(t1_raw)
    norm_4h = normalize_mtf_trend(t4_raw)

    if t1_raw is not None and norm_1h is None:
        return False
    if t4_raw is not None and norm_4h is None:
        return False

    valid_states = {"BULLISH", "BEARISH", "NEUTRAL"}
    return (norm_1h in valid_states or norm_4h in valid_states)


def _validate_relative_momentum(mgi: Dict[str, Any]) -> bool:
    """
    Strict RELATIVE_MOMENTUM context validation (Audit Point 4):
    Requires volume_spike_pct and at least one relative performance metric
    (rs_divergence vs BTC or asset_return_24h).
    """
    if not isinstance(mgi, dict):
        return False
    has_vol = _is_valid_nonneg_finite(mgi.get("volume_spike_pct"))
    has_rs = _is_valid_finite(mgi.get("rs_divergence")) or _is_valid_finite(mgi.get("asset_return_24h"))
    return has_vol and has_rs


class DecisionReplayEngine:
    """
    Offline telemetry replay and analysis utility for the AI-Futures-Trader decision block.
    Enables audit of the decision funnel, bottleneck identification, and deterministic replay.
    """
    def __init__(self, filepath: str = "data/memory/decision_snapshots.jsonl"):
        self.filepath = filepath

    def load_snapshots(self) -> List[Dict[str, Any]]:
        """Loads and parses all decision snapshots from JSONL log."""
        if not os.path.exists(self.filepath):
            return []
        
        snapshots = []
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        if isinstance(record, dict):
                            snapshots.append(record)
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"⚠️ [ReplayEngine] Error reading {self.filepath}: {e}")
        return snapshots

    def filter_snapshots(
        self,
        snapshots: Optional[List[Dict[str, Any]]] = None,
        symbol: Optional[str] = None,
        stage: Optional[str] = None,
        strategy_mode: Optional[str] = None,
        final_action: Optional[str] = None,
        min_timestamp: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Filters snapshots by various criteria."""
        if snapshots is None:
            snapshots = self.load_snapshots()

        filtered = []
        for s in snapshots:
            if symbol and s.get("symbol", "").upper() != symbol.upper():
                continue
            if stage and s.get("stage", "").upper() != stage.upper():
                continue
            if final_action and s.get("final_action", "").upper() != final_action.upper():
                continue
            if min_timestamp and s.get("timestamp", 0) < min_timestamp:
                continue
            if strategy_mode:
                mode = s.get("router", {}).get("strategy_mode", "")
                if mode.upper() != strategy_mode.upper():
                    continue
            filtered.append(s)
        return filtered

    def compute_funnel(self, snapshots: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Computes aggregate decision funnel metrics deduplicated by candidate_id.
        Prevents multi-stage logging of the same candidate from inflating the denominator (Audit Point 4).
        """
        if snapshots is None:
            snapshots = self.load_snapshots()

        total_records = len(snapshots)
        if total_records == 0:
            return {
                "total_records": 0,
                "total_candidates": 0,
                "stages": {},
                "stage_dropoff": {},
                "actions": {},
                "rejection_tags": {},
                "strategies": {},
                "risk_penalties_avg": {},
                "conversion_rate_pct": 0.0
            }

        # Group snapshots by stable candidate_id
        candidates: Dict[str, List[Dict[str, Any]]] = {}
        for s in snapshots:
            c_id = s.get("candidate_id") or f"{s.get('symbol', 'UNKNOWN')}:{s.get('cycle_number', '0')}"
            if c_id not in candidates:
                candidates[c_id] = []
            candidates[c_id].append(s)

        total_candidates = len(candidates)

        actions = Counter()
        rejection_tags = Counter()
        stage_dropoff = Counter()
        stages_reached = Counter()

        strategies: Dict[str, Dict[str, int]] = {}
        risk_penalty_sums = Counter()
        risk_penalty_counts = 0

        for c_id, snaps in candidates.items():
            # Chronological order
            snaps_sorted = sorted(snaps, key=lambda x: x.get("timestamp", 0))
            terminal_snap = snaps_sorted[-1]

            # Track stages this candidate participated in
            seen_stages = set()
            for s in snaps_sorted:
                st = s.get("stage", "UNKNOWN")
                if st not in seen_stages:
                    stages_reached[st] += 1
                    seen_stages.add(st)

            # Determine terminal candidate outcome
            has_executed = any(s.get("final_action") == "EXECUTED" for s in snaps_sorted)
            if has_executed:
                cand_action = "EXECUTED"
            else:
                cand_action = terminal_snap.get("final_action", "UNKNOWN")

            actions[cand_action] += 1
            if cand_action != "EXECUTED":
                stage_dropoff[terminal_snap.get("stage", "UNKNOWN")] += 1
                if terminal_snap.get("rejection_tag"):
                    rejection_tags[terminal_snap.get("rejection_tag")] += 1

            # Strategy association from latest available router decision
            strat = "UNROUTED"
            for s in reversed(snaps_sorted):
                r_mode = s.get("router", {}).get("strategy_mode")
                if r_mode:
                    strat = r_mode
                    break

            if strat not in strategies:
                strategies[strat] = {"total": 0, "executed": 0, "pullback_wait": 0, "rejected": 0}
            strategies[strat]["total"] += 1
            if cand_action == "EXECUTED":
                strategies[strat]["executed"] += 1
            elif cand_action == "WAIT_FOR_PULLBACK":
                strategies[strat]["pullback_wait"] += 1
            else:
                strategies[strat]["rejected"] += 1

            # Penalties: record from the latest snapshot that has risk_breakdown
            for s in reversed(snaps_sorted):
                breakdown = s.get("ceo", {}).get("risk_breakdown")
                if breakdown and isinstance(breakdown, dict):
                    risk_penalty_counts += 1
                    for cat, val in breakdown.items():
                        if isinstance(val, (int, float)):
                            risk_penalty_sums[cat] += val
                    break

        executed_count = actions.get("EXECUTED", 0)
        conversion_rate = round(executed_count / total_candidates * 100, 2) if total_candidates > 0 else 0.0

        avg_penalties = {}
        if risk_penalty_counts > 0:
            for cat, total_val in risk_penalty_sums.items():
                avg_penalties[cat] = round(total_val / risk_penalty_counts, 2)

        return {
            "total_records": total_records,
            "total_candidates": total_candidates,
            "stages": dict(stages_reached),
            "stage_dropoff": dict(stage_dropoff),
            "actions": dict(actions),
            "rejection_tags": dict(rejection_tags),
            "strategies": strategies,
            "risk_penalties_avg": avg_penalties,
            "conversion_rate_pct": conversion_rate
        }

    def format_report(self, funnel: Dict[str, Any]) -> str:
        """Formats funnel metrics into a readable report."""
        total = funnel.get("total_candidates", 0)
        records = funnel.get("total_records", total)
        if total == 0:
            return "📭 No decision snapshots recorded yet in log."

        lines = [
            "============================================================",
            "📊 DECISION PIPELINE FUNNEL & TELEMETRY REPORT",
            "============================================================",
            f"Total Candidates Scanned: {total}",
            f"Total Telemetry Records:  {records}",
            f"Total Trades Executed:    {funnel.get('actions', {}).get('EXECUTED', 0)} ({funnel.get('conversion_rate_pct', 0.0)}%)",
            f"Waiting for Pullback:     {funnel.get('actions', {}).get('WAIT_FOR_PULLBACK', 0)}",
            f"Rejected / Vetoed:        {funnel.get('actions', {}).get('REJECTED', 0)}",
            f"Execution Failures:       {funnel.get('actions', {}).get('EXECUTION_FAILED', 0)}",
            "",
            "🔻 FUNNEL STAGE DROP-OFF (Where unique candidates exited):",
            "------------------------------------------------------------"
        ]

        stage_order = [
            ("DATA_GUARD", "1. Data Quality Guard"),
            ("SCANNER", "2. Scanner Agent (ATR/Spread)"),
            ("ANALYST_QUORUM", "3. Analyst Quorum (≥3 agents)"),
            ("STRATEGY_ROUTER", "4. Strategy Router Consensus"),
            ("DETERMINISTIC_GUARD", "5. Deterministic Guard"),
            ("SLIPPAGE_GATE", "6. Slippage Gate"),
            ("RISK_MANAGER", "7. Risk Manager Veto"),
            ("EXECUTION", "8. Execution on Exchange")
        ]

        for code, label in stage_order:
            drop_cnt = funnel.get("stage_dropoff", {}).get(code, 0)
            reach_cnt = funnel.get("stages", {}).get(code, 0)
            pct = round(drop_cnt / total * 100, 1) if total > 0 else 0.0
            bar = "█" * int(pct // 5)
            lines.append(f"  {label:<32}: Exited {drop_cnt:>3} ({pct:>5.1f}%) [Reached: {reach_cnt:>3}] {bar}")

        lines.extend([
            "",
            "🏷️ TOP REJECTION TAGS:",
            "------------------------------------------------------------"
        ])
        top_rejections = sorted(funnel.get("rejection_tags", {}).items(), key=lambda x: x[1], reverse=True)[:8]
        if top_rejections:
            for tag, cnt in top_rejections:
                lines.append(f"  • {tag:<30}: {cnt}")
        else:
            lines.append("  (None)")

        lines.extend([
            "",
            "🧭 STRATEGY CONVERSION BREAKDOWN (Unique Candidates):",
            "------------------------------------------------------------"
        ])
        for strat, data in funnel.get("strategies", {}).items():
            s_total = data.get("total", 0)
            s_exec = data.get("executed", 0)
            s_wait = data.get("pullback_wait", 0)
            conv = round(s_exec / s_total * 100, 1) if s_total > 0 else 0.0
            lines.append(f"  • {strat:<22}: {s_total:>3} candidates | Executed: {s_exec:>2} ({conv:>5.1f}%) | Wait: {s_wait:>2}")

        if funnel.get("risk_penalties_avg"):
            lines.extend([
                "",
                "⚖️ CATEGORIZED RISK PENALTIES (Averages for evaluated setups):",
                "------------------------------------------------------------"
            ])
            for cat, avg_val in funnel["risk_penalties_avg"].items():
                lines.append(f"  • {cat:<24}: {avg_val:>6.2f} pts")

        lines.append("============================================================")
        return "\n".join(lines)

    def replay_guard_decision(
        self,
        snapshot: Dict[str, Any],
        risk_manager: Optional[Any] = None,
        strict: bool = False
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Replays DeterministicGuard offline using snapshot input data.
        Verifies if deterministic guard logic produces the exact same decision and action.
        """
        guard_data = snapshot.get("guard")
        if not guard_data:
            return False, "Snapshot has no DeterministicGuard record to replay", {}

        router_data = snapshot.get("router", {})
        strategy_mode = router_data.get("strategy_mode", "TREND_FOLLOWING")
        direction_bias = router_data.get("direction_bias", "NEUTRAL")

        # Mock StrategyProfile
        strat_profile = StrategyProfile(
            has_directional_signal=router_data.get("has_directional_signal", True),
            strategy_mode=strategy_mode,
            direction_bias=direction_bias,
            reasoning=router_data.get("reasoning", "Replay Profile")
        )

        ceo_data = snapshot.get("ceo", {})
        debate_data = snapshot.get("debate", {})
        # Audit Point 1: Replay must use original CEO proposed trade_action, NOT guard_data["action"]!
        original_ceo_trade_action = ceo_data.get("trade_action")
        ceo_trade_action = original_ceo_trade_action or guard_data.get("action", "HOLD")
        raw_conv = ceo_data.get("conviction", 0)
        ceo_proposal = {
            "decision": ceo_data.get("decision", "HOLD"),
            "conviction": raw_conv,
            "directional_confidence": ceo_data.get("directional_confidence", raw_conv),
            "entry_quality": ceo_data.get("entry_quality", raw_conv),
            "trade_action": ceo_trade_action,
            "reasoning_en": ceo_data.get("reasoning", ""),
            "debate_status": debate_data.get("debate_status") or ceo_data.get("debate_status", "COMPLETE"),
            "bull_status": debate_data.get("bull_status") or ceo_data.get("bull_status", "OK"),
            "bear_status": debate_data.get("bear_status") or ceo_data.get("bear_status", "OK"),
            "disputed_arbitration": ceo_data.get("disputed_arbitration", False)
        }

        # Reconstruct market_data from market_guard_inputs if available (Audit Point 6)
        mgi = snapshot.get("market_guard_inputs")
        reconstructed_market_data = None
        if mgi and isinstance(mgi, dict):
            raw_rsi = mgi.get("rsi_14") if mgi.get("rsi_14") is not None else mgi.get("rsi")
            raw_bb = mgi.get("bb_position_pct") if mgi.get("bb_position_pct") is not None else mgi.get("bb_pos")
            price_dict = {"current_price": float(mgi["current_price"]) if _is_valid_positive_finite(mgi.get("current_price")) else 0.0}
            if "candles_20" in mgi and isinstance(mgi["candles_20"], list):
                price_dict["candles_20"] = mgi["candles_20"]

            reconstructed_market_data = {
                "price_data": price_dict,
                "current_price": float(mgi["current_price"]) if _is_valid_positive_finite(mgi.get("current_price")) else 0.0,
                "indicators": {
                    "donchian_high": float(mgi["donchian_high"]) if _is_valid_positive_finite(mgi.get("donchian_high")) else 0.0,
                    "donchian_low": float(mgi["donchian_low"]) if _is_valid_positive_finite(mgi.get("donchian_low")) else 0.0,
                    "volume_spike_pct": float(mgi["volume_spike_pct"]) if _is_valid_nonneg_finite(mgi.get("volume_spike_pct")) else 0.0,
                    "atr_pct": float(mgi["atr_pct"]) if _is_valid_positive_finite(mgi.get("atr_pct")) else 0.0,
                    "atr_14": float(mgi["atr_14"]) if _is_valid_positive_finite(mgi.get("atr_14")) else 0.0,
                    "rvol": float(mgi["rvol"]) if _is_valid_nonneg_finite(mgi.get("rvol")) else 1.0,
                    "macro_box_pos_pct": float(mgi["macro_box_pos_pct"]) if _is_valid_finite(mgi.get("macro_box_pos_pct")) else 50.0,
                    "low_48h": float(mgi["low_48h"]) if _is_valid_positive_finite(mgi.get("low_48h")) else 0.0,
                    "high_48h": float(mgi["high_48h"]) if _is_valid_positive_finite(mgi.get("high_48h")) else 0.0,
                    "bb_position_pct": float(raw_bb) if _is_valid_finite(raw_bb) else None,
                    "ema_20": float(mgi["ema_20"]) if _is_valid_positive_finite(mgi.get("ema_20")) else 0.0,
                    "rsi_14": float(raw_rsi) if _is_valid_finite(raw_rsi) else None,
                    "algo_signals": mgi.get("algo_signals") or {},
                    "asset_return_24h": float(mgi["asset_return_24h"]) if _is_valid_finite(mgi.get("asset_return_24h")) else 0.0,
                    "rs_divergence": float(mgi["rs_divergence"]) if _is_valid_finite(mgi.get("rs_divergence")) else 0.0
                },
                "multi_timeframe": mgi.get("multi_timeframe") or {},
                "derivatives_data": {
                    "funding_rate": float(mgi["funding_rate"]) if _is_valid_finite(mgi.get("funding_rate")) else None
                },
                "is_pullback_retest": bool(mgi.get("is_pullback_retest", False))
            }

        # Candidate target trade direction evaluated by DeterministicGuard (Audit Point 2)
        cand_direction = (ceo_data.get("decision") or router_data.get("direction_bias") or guard_data.get("decision") or "NEUTRAL").upper()

        # Required context and indicator invariants by strategy mode (Audit Points 2, 3, 4)
        REQUIRED_CONTEXT_BY_STRATEGY = {
            "TREND_FOLLOWING": [
                ("multi_timeframe_trend", lambda m, d: _validate_mtf_trend_data(m)),
                ("rsi_or_bb", lambda m, d: _is_valid_finite(m.get("rsi_14")) or _is_valid_finite(m.get("bb_position_pct"))),
            ],
            "BREAKOUT": [
                ("donchian_directional", lambda m, d: _validate_donchian_for_direction(m, d)),
                ("volume_spike_pct", lambda m, d: _is_valid_nonneg_finite(m.get("volume_spike_pct"))),
            ],
            "VOLATILITY_MOMENTUM": [
                ("donchian_directional", lambda m, d: _validate_donchian_for_direction(m, d)),
                ("volume_spike_pct", lambda m, d: _is_valid_nonneg_finite(m.get("volume_spike_pct"))),
            ],
            "MEAN_REVERSION": [
                ("bb_or_rsi", lambda m, d: _is_valid_finite(m.get("bb_position_pct")) or _is_valid_finite(m.get("rsi_14"))),
            ],
            "PULLBACK": [
                (
                    "pullback_context",
                    lambda m, d: bool(m.get("is_pullback_retest")) or (
                        _is_valid_positive_finite(m.get("ema_20")) and _is_valid_positive_finite(m.get("atr_pct"))
                    )
                ),
            ],
            "RELATIVE_MOMENTUM": [
                ("volume_spike_pct", lambda m, d: _is_valid_nonneg_finite(m.get("volume_spike_pct"))),
                ("relative_divergence_or_return", lambda m, d: _validate_relative_momentum(m)),
            ],
        }

        # Strict context completeness validation (Audit Points 1-4)
        if strict:
            if not original_ceo_trade_action:
                return False, "INCOMPLETE_REPLAY: missing original ceo.trade_action in snapshot", {"status": "INCOMPLETE_REPLAY"}
            if not mgi or not isinstance(mgi, dict):
                return False, "INCOMPLETE_REPLAY: missing market_guard_inputs in snapshot", {"status": "INCOMPLETE_REPLAY"}
            if not _is_valid_positive_finite(mgi.get("current_price")):
                return False, "INCOMPLETE_REPLAY: missing valid positive finite current_price in market_guard_inputs", {"status": "INCOMPLETE_REPLAY"}
            if strategy_mode not in REQUIRED_CONTEXT_BY_STRATEGY:
                return False, f"INCOMPLETE_REPLAY: unsupported or unrecognized strategy_mode '{strategy_mode}' in strict replay", {"status": "INCOMPLETE_REPLAY"}

            for rule_name, validator in REQUIRED_CONTEXT_BY_STRATEGY[strategy_mode]:
                if not validator(mgi, cand_direction):
                    return False, f"INCOMPLETE_REPLAY: missing required indicator/context '{rule_name}' for {strategy_mode}", {"status": "INCOMPLETE_REPLAY"}
        elif strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"] and mgi is None:
            return False, "INCOMPLETE_REPLAY: missing market_guard_inputs in snapshot", {"status": "INCOMPLETE_REPLAY"}

        profile = snapshot.get("trading_profile", "BALANCED")
        if risk_manager:
            rm = risk_manager
        elif snapshot.get("min_conviction") is not None:
            rm = CapturedRiskRules(min_conviction=int(snapshot["min_conviction"]))
        else:
            rm = MockRiskRules()

        # Offline evaluate
        replayed_decision: FinalTradeDecision = DeterministicGuard.evaluate(
            strategy_profile=strat_profile,
            ceo_proposal=ceo_proposal,
            profile=profile,
            risk_manager=rm,
            market_data=reconstructed_market_data,
            symbol=snapshot.get("symbol", "")
        )

        orig_action = guard_data.get("action")
        orig_decision = guard_data.get("decision")
        orig_actionable = guard_data.get("is_actionable")
        orig_guard_status = guard_data.get("guard_status")
        orig_rejection_tag = guard_data.get("rejection_tag")

        replayed_action = replayed_decision.trade_action
        replayed_dir = replayed_decision.decision
        replayed_actionable = replayed_decision.is_actionable
        replayed_guard_status = replayed_decision.guard_status
        replayed_rejection_tag = replayed_decision.rejection_tag

        # Audit Point 1: Complete invariant comparison across all guard dimensions
        matches = (
            orig_action == replayed_action and
            orig_decision == replayed_dir and
            (orig_actionable is None or orig_actionable == replayed_actionable) and
            (orig_guard_status is None or orig_guard_status == replayed_guard_status) and
            (orig_rejection_tag is None or orig_rejection_tag == replayed_rejection_tag)
        )
        diff = {
            "original": {
                "decision": orig_decision,
                "action": orig_action,
                "is_actionable": orig_actionable,
                "guard_status": orig_guard_status,
                "rejection_tag": orig_rejection_tag
            },
            "replayed": {
                "decision": replayed_dir,
                "action": replayed_action,
                "is_actionable": replayed_actionable,
                "guard_status": replayed_guard_status,
                "rejection_tag": replayed_rejection_tag
            }
        }
        if not original_ceo_trade_action:
            diff["uncertified_fallback_trade_action"] = True
        msg = "MATCH" if matches else (
            f"MISMATCH: Orig(dir={orig_decision}, act={orig_action}, actable={orig_actionable}, tag={orig_rejection_tag}) vs "
            f"Replayed(dir={replayed_dir}, act={replayed_action}, actable={replayed_actionable}, tag={replayed_rejection_tag})"
        )
        return matches, msg, diff

    def run_guard_replay_audit(
        self,
        snapshots: Optional[List[Dict[str, Any]]] = None,
        strict: Optional[bool] = None
    ) -> Dict[str, Any]:
        """
        Runs replay audit across all snapshots that have Deterministic Guard data (Audit Point 1).

        Modes:
        - strict=True: Enforces strict context completeness across all audited snapshots.
        - strict=False: Permissive legacy replay mode.
        - strict=None (default): Categorized hybrid audit.
          Snapshots with 'market_guard_inputs' are audited under strict=True.
          Legacy snapshots without full inputs are audited under strict=False and
          certified as 'legacy_matches'.

        Returns categorized match statistics and any discrepancies found.
        """
        if snapshots is None:
            snapshots = self.load_snapshots()

        eligible = [s for s in snapshots if "guard" in s and s.get("guard")]
        if not eligible:
            return {
                "total_audited": 0,
                "matches": 0,
                "strict_matches": 0,
                "legacy_matches": 0,
                "incomplete_context": 0,
                "mismatches": 0,
                "match_rate_pct": 100.0,
                "strict_integrity_rate_pct": 100.0,
                "details": []
            }

        strict_matches = 0
        legacy_matches = 0
        incomplete_context = 0
        mismatches = 0
        strict_eligible = 0
        details = []

        for s in eligible:
            has_mgi = bool(s.get("market_guard_inputs") and isinstance(s.get("market_guard_inputs"), dict))

            if strict is True:
                snap_strict = True
            elif strict is False:
                snap_strict = False
            else:
                snap_strict = has_mgi

            if snap_strict:
                strict_eligible += 1

            is_match, msg, diff = self.replay_guard_decision(s, strict=snap_strict)

            if is_match:
                if snap_strict:
                    strict_matches += 1
                else:
                    legacy_matches += 1
            else:
                if "INCOMPLETE_REPLAY" in msg:
                    incomplete_context += 1
                    details.append({
                        "symbol": s.get("symbol"),
                        "timestamp": s.get("timestamp"),
                        "status": "INCOMPLETE_REPLAY",
                        "diff": diff,
                        "reason": msg
                    })
                else:
                    mismatches += 1
                    details.append({
                        "symbol": s.get("symbol"),
                        "timestamp": s.get("timestamp"),
                        "status": "MISMATCH",
                        "diff": diff,
                        "reason": msg
                    })

        total_matches = strict_matches + legacy_matches
        total_count = len(eligible)
        match_rate = round(total_matches / total_count * 100, 2) if total_count > 0 else 100.0
        strict_rate = round(strict_matches / strict_eligible * 100, 2) if strict_eligible > 0 else 100.0

        return {
            "total_audited": total_count,
            "matches": total_matches,
            "strict_matches": strict_matches,
            "legacy_matches": legacy_matches,
            "incomplete_context": incomplete_context,
            "mismatches": mismatches,
            "match_rate_pct": match_rate,
            "strict_integrity_rate_pct": strict_rate,
            "details": details
        }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Decision Pipeline Telemetry & Offline Replay")
    parser.add_argument("--file", default="data/memory/decision_snapshots.jsonl", help="Path to JSONL snapshots")
    parser.add_argument("--symbol", default=None, help="Filter by symbol (e.g. BTC-USD)")
    parser.add_argument("--strategy", default=None, help="Filter by strategy mode")
    parser.add_argument("--action", default=None, help="Filter by final action")
    parser.add_argument("--verify-guard", action="store_true", help="Run deterministic replay verification")
    parser.add_argument("--strict", action="store_true", help="Force strict verification mode on all snapshots")
    parser.add_argument("--limit", type=int, default=10, help="Number of recent records to display")
    args = parser.parse_args()

    engine = DecisionReplayEngine(filepath=args.file)
    snapshots = engine.filter_snapshots(
        symbol=args.symbol,
        strategy_mode=args.strategy,
        final_action=args.action
    )

    funnel = engine.compute_funnel(snapshots)
    print(engine.format_report(funnel))

    if args.verify_guard:
        print("\n🔍 Running Offline Deterministic Guard Replay Audit...")
        audit = engine.run_guard_replay_audit(snapshots, strict=True if args.strict else None)
        print(f"Total Audited:        {audit['total_audited']} setups")
        print(f"  • Strict Verified:    {audit['strict_matches']}")
        print(f"  • Legacy Verified:    {audit['legacy_matches']}")
        print(f"  • Incomplete Context: {audit['incomplete_context']}")
        print(f"  • Logic Mismatches:   {audit['mismatches']}")
        print(f"Overall Match Rate:   {audit['match_rate_pct']}% | Strict Integrity: {audit['strict_integrity_rate_pct']}%")
        if audit["details"]:
            print("⚠️ Discrepancies / Incomplete Context:")
            for d in audit["details"]:
                status_tag = f"[{d.get('status', 'ISSUE')}]"
                print(f"  • {status_tag:<20} {d['symbol']}: {d['reason']}")


if __name__ == "__main__":
    main()

```

---

## FILE: python/core/diagnostics.py

```python
import json
import os
from collections import defaultdict
from typing import Dict, Any

class DiagnosticTracker:
    """
    Tracks and categorizes the reasons for signal rejections (HOLD / VETO) over time.
    Provides a statistical view of the decision funnel and closed trade performance.
    """
    def __init__(self, filepath="data/memory/diagnostics.json"):
        self.filepath = filepath
        self.stats = {
            "total_scans": 0,
            "trades_executed": 0,
            "execution_failed": 0,
            "win_trades": 0,
            "loss_trades": 0,
            "breakeven_trades": 0,
            "total_pnl_usd": 0.0,
            "rejections": defaultdict(int)
        }
        self._load_stats()

    def _load_stats(self):
        from core.state_store import StateStore
        data = StateStore.load(self.filepath)
        if data and isinstance(data, dict):
            self.stats["total_scans"] = data.get("total_scans", 0)
            self.stats["trades_executed"] = data.get("trades_executed", 0)
            self.stats["execution_failed"] = data.get("execution_failed", 0)
            self.stats["win_trades"] = data.get("win_trades", 0)
            self.stats["loss_trades"] = data.get("loss_trades", 0)
            self.stats["breakeven_trades"] = data.get("breakeven_trades", 0)
            self.stats["total_pnl_usd"] = float(data.get("total_pnl_usd", 0.0) or 0.0)
            
            raw_rejections = data.get("rejections", {})
            rejections = defaultdict(int)
            if isinstance(raw_rejections, dict):
                for k, v in raw_rejections.items():
                    norm_k = str(k).strip().replace(' ', '_').upper()
                    try:
                        rejections[norm_k] += int(v)
                    except (ValueError, TypeError):
                        pass
            self.stats["rejections"] = rejections

    def _save_stats(self):
        from core.state_store import StateStore
        save_payload = dict(self.stats)
        save_payload["rejections"] = dict(self.stats["rejections"])
        StateStore.save(self.filepath, save_payload)

    def record_scan(self):
        self.stats["total_scans"] += 1
        self._save_stats()

    def record_rejection(self, category: str):
        cat = str(category or "UNKNOWN").strip().replace(' ', '_').upper()
        self.stats["rejections"][cat] += 1
        self._save_stats()

    def record_trade(self):
        self.stats["trades_executed"] += 1
        self._save_stats()
        
    def record_execution_failed(self):
        self.stats["execution_failed"] += 1
        self._save_stats()

    def record_closed_trade(self, outcome: str, pnl_usd: float = 0.0):
        out = str(outcome or "BREAK_EVEN").strip().upper()
        if out == "WIN" or pnl_usd > 0.001:
            self.stats["win_trades"] = self.stats.get("win_trades", 0) + 1
        elif out == "LOSS" or pnl_usd < -0.001:
            self.stats["loss_trades"] = self.stats.get("loss_trades", 0) + 1
        else:
            self.stats["breakeven_trades"] = self.stats.get("breakeven_trades", 0) + 1

        current_pnl = float(self.stats.get("total_pnl_usd", 0.0) or 0.0)
        self.stats["total_pnl_usd"] = round(current_pnl + float(pnl_usd or 0.0), 4)
        self._save_stats()

    def record_decision_snapshot(self, snapshot: Dict[str, Any], filepath: str = "data/memory/decision_snapshots.jsonl"):
        """
        Appends a unified Decision Pipeline Snapshot to an append-only JSONL log.
        Enables replay tests, offline verification, and strategy-by-strategy funnel analysis.
        """
        if not isinstance(snapshot, dict):
            return
        try:
            from core.state_store import StateStore
            norm_path = StateStore._normalize_path(filepath)
            os.makedirs(os.path.dirname(norm_path), exist_ok=True)
            with open(norm_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
        except Exception as e:
            # Non-blocking telemetry
            print(f"⚠️ [Diagnostics] Failed to write decision snapshot: {e}")

    def get_summary_text(self) -> str:
        s = self.stats
        total = s.get("total_scans", 0)
        trades = s.get("trades_executed", 0)
        fails = s.get("execution_failed", 0)
        wins = s.get("win_trades", 0)
        losses = s.get("loss_trades", 0)
        bes = s.get("breakeven_trades", 0)
        pnl = s.get("total_pnl_usd", 0.0)
        
        closed_total = wins + losses + bes
        win_rate = (wins / closed_total * 100) if closed_total > 0 else 0.0
        
        lines = [
            "📊 *SIGNAL & TRADE STATS*",
            "-----------------------",
            f"Total Scans: {total}",
            f"Trades Executed: {trades} (Failed: {fails})",
            f"Closed Trades: {closed_total} (W: {wins} | L: {losses} | BE: {bes})",
            f"Win Rate: {win_rate:.1f}%",
            f"Realized PnL: ${pnl:+,.2f}",
            "",
            "*Rejected Signals:*",
            "-----------------------"
        ]
        
        expected_categories = [
            "CEO_HOLD",
            "MARKET_CHOPPY",
            "LOW_CONFIDENCE",
            "LOW_RR",
            "SPREAD",
            "SPREAD_TOO_HIGH",
            "MIN_NOTIONAL",
            "MAX_MARGIN",
            "NO_SIGNAL",
            "FETCH_ERROR",
            "AGENT_ERROR",
            "DATA_INVALID",
            "WAIT_FOR_PULLBACK",
            "STRATEGY_GUARD_VETO",
            "SLIPPAGE_VETO"
        ]
        
        all_rejections = {cat: 0 for cat in expected_categories}
        for cat, count in s.get("rejections", {}).items():
            all_rejections[cat] = count
            
        sorted_rejections = sorted(all_rejections.items(), key=lambda item: (-item[1], item[0]))
        
        for category, count in sorted_rejections:
            if count > 0 or category in expected_categories[:6]:
                lines.append(f"`{category.ljust(22)} {count}`")
            
        return "\n".join(lines)

# Global singleton
tracker = DiagnosticTracker()

```

---

## FILE: python/core/bayesian_optimizer.py

```python
import os
import sys

_parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import json
import math
from typing import Dict, List, Any, Tuple
import optuna

# Silence Optuna logs
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASELINE_PARAMS: Dict[str, float] = {
    "chop_range_threshold": 64.0,
    "anti_chop_bb_max": 75.0,
    "min_reduce_size_conv": 60.0,
    "be_activation_r": 0.75,
}


class TradingBayesianOptimizer:
    """
    Bayesian Optimizer (Optuna TPE - Tree-structured Parzen Estimator)
    for walk-forward calibration of deterministic thresholds across StrategyRouter,
    DeterministicGuard, and Sentinel using cross-validated Sortino Expectancy.
    """

    def __init__(
        self,
        journal_path: str = "data/memory/trade_journal.json",
        output_params_path: str = "data/tuned_hyperparams.json",
        n_folds: int = 3,
        max_trades: int = 150
    ):
        self.journal_path = journal_path
        self.output_params_path = output_params_path
        self.n_folds = n_folds
        self.max_trades = max_trades
        self.trades = self._load_trades()

    def _load_trades(self) -> List[Dict[str, Any]]:
        from core.state_store import StateStore
        trades = StateStore.load(self.journal_path, default=[])
        if not isinstance(trades, list):
            return []
        max_limit = getattr(self, "max_trades", 150)
        if max_limit > 0 and len(trades) > max_limit:
            return trades[-max_limit:]
        return trades

    def _split_into_folds(self, records: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Splits trades chronologically into n_folds temporal blocks."""
        n = len(records)
        if n < self.n_folds:
            return [records]
        fold_size = n // self.n_folds
        folds = []
        for i in range(self.n_folds):
            start = i * fold_size
            end = (i + 1) * fold_size if i < self.n_folds - 1 else n
            folds.append(records[start:end])
        return folds

    def simulate_trades(
        self, trades: List[Dict[str, Any]], params: Dict[str, float]
    ) -> Dict[str, Any]:
        """Simulates filtering and Break-Even adjustments on a list of trades."""
        retained: List[float] = []
        filtered_count = 0
        cum_r = 0.0
        peak_r = 0.0
        max_dd_r = 0.0

        for trade in trades:
            range_score = float(trade.get("macro_range_score", 45.0) or 45.0)
            bb_pos = float(trade.get("bb_pos_pct", 50.0) or 50.0)
            entry_qual = float(trade.get("entry_quality", 70.0) or 70.0)
            direction = str(trade.get("direction", "LONG")).upper()
            raw_r = float(trade.get("realized_r", 0.0) or 0.0)
            mfe_r = float(trade.get("max_favorable_excursion_r", max(raw_r, 0.0)) or 0.0)
            cohort = str(trade.get("cohort", "A")).upper()

            # 1. Anti-Chop Gate
            if range_score >= params["chop_range_threshold"]:
                if direction == "LONG" and bb_pos >= params["anti_chop_bb_max"]:
                    filtered_count += 1
                    continue
                if direction == "SHORT" and bb_pos <= (100.0 - params["anti_chop_bb_max"]):
                    filtered_count += 1
                    continue

            # 2. Conviction Gate on reduced size / Cohorts B and D
            if cohort in ["B", "D"] and entry_qual < params["min_reduce_size_conv"]:
                filtered_count += 1
                continue

            # 3. Sentinel Break-Even & 2-Tier Partial TP Simulation
            adj_r = raw_r
            trade_notional = float(trade.get("notional_usd", trade.get("size_usd", 0.0)) or 0.0)
            is_small_pos = (trade_notional > 0.0 and trade_notional < 200.0) or bool(trade.get("small_pos_protect"))
            if mfe_r >= params["be_activation_r"]:
                if is_small_pos:
                    # Small positions (< $200) operate under small_pos_protect without 50% partial TP
                    if raw_r < 0.0:
                        adj_r = 0.05
                    else:
                        adj_r = raw_r
                else:
                    if raw_r < 0.0:
                        # Tier 1 locked in 50% at be_activation_r; remaining 50% exited at BE (+0.05R net fees)
                        adj_r = (0.50 * params["be_activation_r"]) + (0.50 * 0.05)
                    else:
                        # Tier 1 locked in 50% at be_activation_r; remaining 50% ran to raw_r
                        adj_r = (0.50 * params["be_activation_r"]) + (0.50 * raw_r)

            retained.append(adj_r)
            cum_r += adj_r
            peak_r = max(peak_r, cum_r)
            max_dd_r = max(max_dd_r, peak_r - cum_r)

        n = len(retained)
        wins = [r for r in retained if r > 0.15]
        losses = [r for r in retained if r < -0.22]
        scratches = [r for r in retained if -0.22 <= r <= 0.15]

        total_r = sum(retained)
        downside_sq = sum(r ** 2 for r in retained if r < 0.0)
        downside_dev = math.sqrt(downside_sq / n) if (downside_sq > 0 and n > 0) else 0.1

        activity_factor = min(1.0, n / max(1.0, len(trades) * 0.70)) if trades else 1.0
        sortino = (total_r / (downside_dev * math.sqrt(n))) if n > 0 else -10.0
        score = (sortino * activity_factor) - (0.35 * max_dd_r)

        return {
            "total_trades": len(trades),
            "retained_count": n,
            "filtered_count": filtered_count,
            "wins_count": len(wins),
            "losses_count": len(losses),
            "scratches_count": len(scratches),
            "win_rate_pct": round(len(wins) / (len(wins) + len(losses)) * 100, 1) if (len(wins) + len(losses)) > 0 else 0.0,
            "net_r": round(total_r, 4),
            "max_dd_r": round(max_dd_r, 4),
            "avg_r": round(total_r / n, 4) if n > 0 else 0.0,
            "score": round(score, 4)
        }

    def evaluate_cv(self, params: Dict[str, float]) -> Tuple[float, List[float], Dict[str, Any]]:
        """Evaluates parameters across temporal folds with cross-validation penalty."""
        if not self.trades:
            return 0.0, [], {}

        folds = self._split_into_folds(self.trades)
        fold_scores = []
        for f in folds:
            res = self.simulate_trades(f, params)
            fold_scores.append(res["score"])

        mean_score = sum(fold_scores) / len(fold_scores)
        variance = sum((s - mean_score) ** 2 for s in fold_scores) / len(fold_scores)
        std_score = math.sqrt(variance)

        # Objective = Mean - 0.5 * Std (penalizes volatility between temporal blocks)
        objective_value = mean_score - (0.5 * std_score)
        overall_stats = self.simulate_trades(self.trades, params)
        return objective_value, fold_scores, overall_stats

    def objective(self, trial: optuna.Trial) -> float:
        params = {
            "chop_range_threshold": trial.suggest_float("chop_range_threshold", 50.0, 75.0, step=1.0),
            "anti_chop_bb_max": trial.suggest_float("anti_chop_bb_max", 65.0, 90.0, step=1.0),
            "min_reduce_size_conv": trial.suggest_float("min_reduce_size_conv", 58.0, 75.0, step=1.0),
            "be_activation_r": trial.suggest_float("be_activation_r", 1.10, 1.40, step=0.05),
        }
        obj_val, _, _ = self.evaluate_cv(params)
        return obj_val

    @staticmethod
    def check_acceptance_gate(
        tuned_metrics: Dict[str, Any],
        baseline_metrics: Dict[str, Any],
        min_score_delta: float = 0.25,
        min_retained_ratio: float = 0.35,
    ) -> Tuple[bool, str]:
        """
        Acceptance Gate for Walk-Forward Bayesian Calibration.
        Validates whether calibrated hyperparameters provide meaningful, robust
        improvement without excessively starving trade volume.
        """
        total_trades = tuned_metrics.get("total_trades", 0)
        if total_trades <= 0:
            return False, "Total trades is 0; insufficient data for calibration gate."

        retained = tuned_metrics.get("retained_count", 0)
        retained_ratio = retained / total_trades
        if retained_ratio < min_retained_ratio:
            return False, (
                f"Retained trades ratio ({retained_ratio:.1%}) below required minimum {min_retained_ratio:.1%} "
                f"({retained}/{total_trades})."
            )

        tuned_score = tuned_metrics.get("score", -999.0)
        baseline_score = baseline_metrics.get("score", -999.0)
        score_delta = tuned_score - baseline_score
        if score_delta < min_score_delta:
            return False, (
                f"Tuned score improvement ({score_delta:+.4f}) below required minimum +{min_score_delta:.2f} "
                f"(tuned: {tuned_score:.4f}, baseline: {baseline_score:.4f})."
            )

        return True, (
            f"Gate PASSED: Score delta={score_delta:+.4f} >= +{min_score_delta:.2f}, "
            f"Retained={retained_ratio:.1%} >= {min_retained_ratio:.1%}."
        )

    def run_optimization(
        self,
        n_trials: int = 120,
        seed: int = 42,
        enforce_acceptance_gate: bool = True
    ) -> Dict[str, Any]:
        """
        Executes Optuna TPE search over trade journal history.
        Evaluates cross-validated objective and enforces the Acceptance Gate
        before updating active hyperparameter state.
        """
        # Reload latest trades from journal
        self.trades = self._load_trades()

        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=25, multivariate=True)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(self.objective, n_trials=n_trials, show_progress_bar=False)

        best_params = study.best_params
        best_obj, best_folds, tuned_stats = self.evaluate_cv(best_params)
        baseline_obj, baseline_folds, baseline_stats = self.evaluate_cv(BASELINE_PARAMS)

        result_payload = {
            "n_trials": n_trials,
            "baseline_params": BASELINE_PARAMS,
            "best_params": best_params,
            "baseline_metrics": {
                "objective_score": round(baseline_obj, 4),
                "fold_scores": [round(s, 4) for s in baseline_folds],
                **baseline_stats
            },
            "tuned_metrics": {
                "objective_score": round(best_obj, 4),
                "fold_scores": [round(s, 4) for s in best_folds],
                **tuned_stats
            }
        }

        gate_passed = True
        gate_reason = "Acceptance gate bypassed"
        if enforce_acceptance_gate:
            gate_passed, gate_reason = self.check_acceptance_gate(
                tuned_metrics=result_payload["tuned_metrics"],
                baseline_metrics=result_payload["baseline_metrics"]
            )
        result_payload["gate_passed"] = gate_passed
        result_payload["gate_reason"] = gate_reason

        if gate_passed:
            # Save to file atomically and reset in-memory cache
            from core.state_store import StateStore
            StateStore.save(self.output_params_path, result_payload)
            from core.config import reset_tuned_param_cache
            reset_tuned_param_cache()
        else:
            import logging
            logging.getLogger("ai_trader").warning(
                f"[TradingBayesianOptimizer] ⚠️ Recalibration candidate rejected by Acceptance Gate: {gate_reason}. "
                f"Existing parameters retained."
            )

        return result_payload

    @staticmethod
    def format_comparison_table(result: Dict[str, Any]) -> str:
        b_p = result["baseline_params"]
        t_p = result["best_params"]
        b_m = result["baseline_metrics"]
        t_m = result["tuned_metrics"]
        gate_passed = result.get("gate_passed", True)
        gate_reason = result.get("gate_reason", "N/A")

        lines = []
        lines.append("\n" + "=" * 78)
        lines.append("   BAYESIAN OPTIMIZATION REPORT: BASELINE vs OPTUNA TUNED PARAMS")
        lines.append("=" * 78)
        lines.append(f"{'PARAMETER / METRIC':<32} | {'BASELINE':<18} | {'TUNED (OPTUNA)':<18}")
        lines.append("-" * 78)
        lines.append(f"{'chop_range_threshold':<32} | {b_p['chop_range_threshold']:<18.1f} | {t_p['chop_range_threshold']:<18.1f}")
        lines.append(f"{'anti_chop_bb_max':<32} | {b_p['anti_chop_bb_max']:<18.1f} | {t_p['anti_chop_bb_max']:<18.1f}")
        lines.append(f"{'min_reduce_size_conv':<32} | {b_p['min_reduce_size_conv']:<18.1f} | {t_p['min_reduce_size_conv']:<18.1f}")
        lines.append(f"{'be_activation_r':<32} | {b_p['be_activation_r']:<18.2f} | {t_p['be_activation_r']:<18.2f}")
        lines.append("-" * 78)
        lines.append(f"{'Total Trades Retained':<32} | {b_m['retained_count']}/{b_m['total_trades']:<15} | {t_m['retained_count']}/{t_m['total_trades']:<15}")
        lines.append(f"{'Trades Filtered (Skipped)':<32} | {b_m['filtered_count']:<18} | {t_m['filtered_count']:<18}")
        lines.append(f"{'Win / Loss / Scratch':<32} | {b_m['wins_count']}/{b_m['losses_count']}/{b_m['scratches_count']:<18} | {t_m['wins_count']}/{t_m['losses_count']}/{t_m['scratches_count']:<18}")
        lines.append(f"{'Win Rate % (excl. scratch)':<32} | {b_m['win_rate_pct']:<17.1f}% | {t_m['win_rate_pct']:<17.1f}%")
        lines.append(f"{'Net Realized R':<32} | {b_m['net_r']:<+17.2f}R | {t_m['net_r']:<+17.2f}R")
        lines.append(f"{'Max Drawdown (R)':<32} | {b_m['max_dd_r']:<17.2f}R | {t_m['max_dd_r']:<17.2f}R")
        lines.append(f"{'Average R per Trade':<32} | {b_m['avg_r']:<+17.3f}R | {t_m['avg_r']:<+17.3f}R")
        lines.append("-" * 78)
        lines.append(f"{'CV Objective Score':<32} | {b_m['objective_score']:<18.4f} | {t_m['objective_score']:<18.4f}")
        lines.append(f"{'Fold Scores (F1, F2, F3)':<32} | {str(b_m['fold_scores']):<18} | {str(t_m['fold_scores']):<18}")
        lines.append("-" * 78)
        status_str = "ACCEPTED (PASSED)" if gate_passed else "REJECTED (FAILED)"
        lines.append(f"{'Acceptance Gate Status':<32} | {status_str:<39}")
        lines.append(f"{'Gate Evaluation Detail':<32} | {gate_reason:<39}")
        lines.append("=" * 78)
        return "\n".join(lines)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Trading Bayesian Optimizer (Contour 1)")
    parser.add_argument("--trials", type=int, default=120, help="Number of Optuna TPE trials (default: 120)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    optimizer = TradingBayesianOptimizer()
    print(f"[OPTIMIZER] Running Optuna TPE Bayesian Optimization ({args.trials} trials) over {len(optimizer.trades)} trades...")
    result = optimizer.run_optimization(n_trials=args.trials, seed=args.seed)
    print(optimizer.format_comparison_table(result))


if __name__ == "__main__":
    main()

```

---

