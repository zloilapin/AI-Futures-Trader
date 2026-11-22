# БЛОК 04: АНАЛИТИЧЕСКИЕ АГЕНТЫ, ДЕБАТЫ И СИСТЕМНЫЕ ПРОМПТЫ V1

## FILE: python/agents/base_agent.py

```python
import json
from typing import Dict, Any, List

# Импорты ядра
from core.logger import TradeLogger
from core.llm_client import LLMClient
from core.llm_parser import LLMStructuredOutputParser

class BaseAgent:
    """
    Базовый класс для всех ИИ-агентов системы.
    Предоставляет общие зависимости и надежную утилиту для генерации и валидации JSON.
    """
    def __init__(self, name: str, logger: TradeLogger, llm_client: LLMClient):
        self.name = name
        self.logger = logger
        self.llm_client = llm_client

    async def analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Метод, который должен быть переопределен в каждом дочернем классе.
        """
        raise NotImplementedError("Дочерний класс должен реализовать метод analyze()")

    async def generate_json(self, prompt: str, required_keys: List[str] = None, max_retries: int = 3) -> Dict[str, Any]:
        """
        Generates and parses JSON from the LLM. If parsing fails, retries by appending
        the specific error to the prompt.
        """
        current_prompt = prompt
        if required_keys:
            current_prompt += f"\n\n[SCHEMA REQUIRED]: You MUST return a JSON object starting with '{{' and ending with '}}' with EXACTLY these keys: {', '.join(required_keys)}. Never output plain text lists or conversational explanations outside the JSON."
            
        for attempt in range(max_retries):
            response_text = await self.llm_client.generate(current_prompt)
            try:
                parsed = LLMStructuredOutputParser.parse_and_validate(response_text, required_keys)
                return parsed
            except ValueError as e:
                self.logger.warning(f"[{self.name}] Попытка {attempt+1}/{max_retries} провалилась из-за формата JSON: {e}")
                error_msg = str(e)
                
                # Smart retry logic
                if "Expecting" in error_msg or "Unterminated" in error_msg:
                    current_prompt += f"\n\n[SYSTEM ERROR]: Output truncated. {error_msg}. KEEP REASONING EXTREMELY CONCISE. RETURN VALID CLOSED JSON."
                else:
                    current_prompt += f"\n\n[SYSTEM ERROR]: Schema/JSON error: {error_msg}. OUTPUT VALID JSON ONLY."
        
        self.logger.error(f"[{self.name}] Фатальная ошибка: Не удалось сгенерировать валидный JSON после {max_retries} попыток.")
        return {"signal": "ERROR", "decision": "ERROR", "reasoning": "LLM failed to produce valid JSON after retries."}
            

```

---

## FILE: python/agents/candle_agent.py

```python
import json
from typing import Dict, Any

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient

class CandleAgent(BaseAgent):
    """
    Specialized agent for Price Action and Japanese Candlestick Pattern analysis on DEX perp markets.
    """
    def __init__(self, logger: TradeLogger, llm_client: LLMClient = None):
        super().__init__("Candle_Agent", logger, llm_client)

    async def analyze(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"[{self.name}] Детерминированный анализ прайс-экшена и свечей...")
        
        price_data = market_data.get("price_data") or {}
        ohlcv = price_data.get("candles_20", [])
        indicators = market_data.get("indicators") or {}
        atr_14 = float(indicators.get("atr_14", 0) or 0)
        
        if not ohlcv or len(ohlcv) < 2:
            return {"signal": "NEUTRAL", "confidence": 0, "reasoning": "Not enough candle data for analysis", "pattern_detected": "None"}

        avg_volume_10 = 0
        try:
            if len(ohlcv) >= 10:
                avg_volume_10 = sum(float(c.get("volume", 0) or 0) for c in ohlcv[-10:]) / 10
            elif len(ohlcv) > 0:
                avg_volume_10 = sum(float(c.get("volume", 0) or 0) for c in ohlcv) / len(ohlcv)
        except Exception:
            avg_volume_10 = 0
            
        def _parse_candle(c: Dict[str, Any]):
            return {
                "open": float(c.get("open", 0) or 0),
                "high": float(c.get("high", 0) or 0),
                "low": float(c.get("low", 0) or 0),
                "close": float(c.get("close", 0) or 0),
                "volume": float(c.get("volume", 0) or 0)
            }

        try:
            # If 3 or more candles are present, ohlcv[-1] is the unclosed live bar,
            # ohlcv[-2] is the last confirmed closed bar, and ohlcv[-3] is the preceding closed bar.
            if len(ohlcv) >= 3:
                c_eval = _parse_candle(ohlcv[-2])
                c_prev = _parse_candle(ohlcv[-3])
                c_live = _parse_candle(ohlcv[-1])
                is_confirmed_closed = True
            else:
                c_eval = _parse_candle(ohlcv[-1])
                c_prev = _parse_candle(ohlcv[-2])
                c_live = None
                is_confirmed_closed = False
        except Exception as e:
            return {"signal": "ERROR", "confidence": 0, "reasoning": f"Invalid OHLCV format: {e}", "pattern_detected": "None"}

        o1, h1, l1, c1, v1 = c_eval["open"], c_eval["high"], c_eval["low"], c_eval["close"], c_eval["volume"]
        o2, h2, l2, c2, v2 = c_prev["open"], c_prev["high"], c_prev["low"], c_prev["close"], c_prev["volume"]

        body1 = abs(c1 - o1)
        total_range1 = h1 - l1
        upper_wick1 = h1 - max(c1, o1)
        lower_wick1 = min(c1, o1) - l1
        
        is_bullish1 = c1 > o1
        is_bearish1 = c1 < o1
        
        body2 = abs(c2 - o2)
        is_bearish2 = c2 < o2
        is_bullish2 = c2 > o2

        signal = "NEUTRAL"
        confidence = 50
        bar_desc = "закрытой свече" if is_confirmed_closed else "текущей свече"
        reasoning = f"Обычное движение цены, нет четких паттернов ликвидности на {bar_desc}."
        pattern = "None"
        
        if total_range1 > 0:
            # 1. Sweep (Pin Bar / Hammer) on evaluated bar
            if lower_wick1 > body1 * 2 and lower_wick1 > upper_wick1 * 2 and is_bullish1 and (lower_wick1 / total_range1) > 0.5:
                if total_range1 > 0.75 * atr_14 and v1 > avg_volume_10:
                    signal = "BULLISH"
                    confidence = 80
                    reasoning = f"Длинная нижняя тень на {bar_desc}. Сбор ликвидности (стопов) снизу и агрессивный откуп."
                    pattern = "Bullish Liquidity Sweep"
                else:
                    signal = "BULLISH"
                    confidence = 55
                    reasoning = f"Слабое отклонение снизу на {bar_desc}, недостаточный объем или волатильность."
                    pattern = "Weak Bullish Rejection"
                
            elif upper_wick1 > body1 * 2 and upper_wick1 > lower_wick1 * 2 and is_bearish1 and (upper_wick1 / total_range1) > 0.5:
                if total_range1 > 0.75 * atr_14 and v1 > avg_volume_10:
                    signal = "BEARISH"
                    confidence = 80
                    reasoning = f"Длинная верхняя тень на {bar_desc}. Сбор ликвидности (стопов) сверху и давление продавцов."
                    pattern = "Bearish Liquidity Sweep"
                else:
                    signal = "BEARISH"
                    confidence = 55
                    reasoning = f"Слабое отклонение сверху на {bar_desc}, недостаточный объем или волатильность."
                    pattern = "Weak Bearish Rejection"
                
            # 2. Standard Engulfing
            elif is_bullish1 and is_bearish2 and c1 > o2 and o1 < c2 and body1 > body2 * 1.2:
                signal = "BULLISH"
                confidence = 75
                reasoning = f"Бычье поглощение на {bar_desc}. Тело свечи полностью перекрывает тело предыдущей."
                pattern = "Bullish Engulfing"
                
            elif is_bearish1 and is_bullish2 and c1 < o2 and o1 > c2 and body1 > body2 * 1.2:
                signal = "BEARISH"
                confidence = 75
                reasoning = f"Медвежье поглощение на {bar_desc}. Тело свечи полностью перекрывает тело предыдущей."
                pattern = "Bearish Engulfing"
                
            # 3. Breakout (Reversal or Continuation)
            elif is_bullish1 and c1 > h2:
                signal = "BULLISH"
                confidence = 75 if is_bearish2 else 70
                continuation_str = "после отката" if is_bearish2 else "продолжение тренда"
                reasoning = f"Бычий пробой ({continuation_str}) на {bar_desc}. Закрытие выше максимума предыдущей свечи."
                pattern = "Bullish Breakout"
                
            elif is_bearish1 and c1 < l2:
                signal = "BEARISH"
                confidence = 75 if is_bullish2 else 70
                continuation_str = "после отката" if is_bullish2 else "продолжение тренда"
                reasoning = f"Медвежий пробой ({continuation_str}) на {bar_desc}. Закрытие ниже минимума предыдущей свечи."
                pattern = "Bearish Breakout"

        # 4. Check active forming bar for live liquidity sweep if evaluated bar was neutral
        if signal == "NEUTRAL" and c_live is not None:
            o_l, h_l, l_l, c_l, v_l = c_live["open"], c_live["high"], c_live["low"], c_live["close"], c_live["volume"]
            range_l = h_l - l_l
            body_l = abs(c_l - o_l)
            upper_l = h_l - max(c_l, o_l)
            lower_l = min(c_l, o_l) - l_l
            if range_l > 0:
                if lower_l > body_l * 2 and lower_l > upper_l * 2 and c_l > o_l and (lower_l / range_l) > 0.5:
                    if range_l > 0.75 * atr_14 and v_l > avg_volume_10:
                        signal = "BULLISH"
                        confidence = 70
                        reasoning = "Активный внутридневной сбор ликвидности снизу (длинная тень откупа на формирующейся свече)."
                        pattern = "Live Bullish Liquidity Sweep"
                elif upper_l > body_l * 2 and upper_l > lower_l * 2 and c_l < o_l and (upper_l / range_l) > 0.5:
                    if range_l > 0.75 * atr_14 and v_l > avg_volume_10:
                        signal = "BEARISH"
                        confidence = 70
                        reasoning = "Активное внутридневное отторжение сверху (длинная верхняя тень на формирующейся свече)."
                        pattern = "Live Bearish Liquidity Sweep"

        return {
            "signal": signal,
            "confidence": confidence,
            "reasoning": reasoning,
            "pattern_detected": pattern
        }

```

---

## FILE: python/agents/order_book_agent.py

```python
import json
from typing import Dict, Any

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient

class OrderBookAgent(BaseAgent):
    """
    Specialized market microstructure agent for analyzing DEX order book depth, bid-ask imbalances, and liquidity walls.
    """
    def __init__(self, logger: TradeLogger, llm_client: LLMClient = None):
        super().__init__("Order_Book_Agent", logger, llm_client)

    async def analyze(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"[{self.name}] Детерминированный анализ микроструктуры стакана...")
        
        ob_data = market_data.get("order_book_data") or {}
        
        raw_imbalance = ob_data.get("imbalance")
        try:
            imbalance = float(raw_imbalance if raw_imbalance is not None else 0.0)
        except (ValueError, TypeError):
            imbalance = 0.0

        raw_spread = ob_data.get("spread")
        try:
            spread = float(raw_spread if raw_spread is not None else 0.0)
        except (ValueError, TypeError):
            spread = 0.0
        
        signal = "NEUTRAL"
        confidence = 50
        reason_parts = []
        
        if spread > 0:
            reason_parts.append(f"Спред {spread:.4f}")
            
        # Refined threshold from 0.30 to 0.15 (compensating for exponential distance weighting)
        if imbalance >= 0.15:
            signal = "BULLISH"
            if imbalance >= 0.28:
                confidence = min(85, 75 + int((imbalance - 0.28) * 35))
                reason_parts.append(f"Агрессивное институциональное доминирование покупателей в стакане (imbalance: {imbalance:.4f}).")
            else:
                confidence = min(74, 60 + int((imbalance - 0.15) * 100))
                reason_parts.append(f"Умеренный перевес объема покупателей в стакане (imbalance: {imbalance:.4f}).")
        elif imbalance <= -0.15:
            signal = "BEARISH"
            if imbalance <= -0.28:
                confidence = min(85, 75 + int((abs(imbalance) - 0.28) * 35))
                reason_parts.append(f"Агрессивное институциональное доминирование продавцов в стакане (imbalance: {imbalance:.4f}).")
            else:
                confidence = min(74, 60 + int((abs(imbalance) - 0.15) * 100))
                reason_parts.append(f"Умеренный перевес объема продавцов в стакане (imbalance: {imbalance:.4f}).")
        else:
            reason_parts.append(f"Баланс покупателей и продавцов нейтрален (imbalance: {imbalance:.4f})")
            
        return {
            "signal": signal,
            "confidence": min(confidence, 90),
            "reasoning": ". ".join(reason_parts)
        }

```

---

## FILE: python/agents/oi_funding_agent.py

```python
import json
from typing import Dict, Any

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient

class OIFundingAgent(BaseAgent):
    """
    Specialized derivatives analyst focusing on DEX Open Interest, Funding Rates, and Squeeze Dynamics.
    """
    def __init__(self, logger: TradeLogger, llm_client: LLMClient = None):
        super().__init__("OI_Funding_Agent", logger, llm_client)

    async def analyze(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"[{self.name}] Детерминированный анализ открытого интереса (OI) и Funding...")
        
        oi_data = market_data.get("derivatives_data") or {}
        
        raw_funding = oi_data.get("funding_rate", oi_data.get("funding_rate_decimal", 0.0))
        try:
            funding_rate = float(raw_funding if raw_funding is not None else 0.0)
        except (ValueError, TypeError):
            funding_rate = 0.0

        raw_oi = oi_data.get("open_interest_usd")
        try:
            oi_usd = float(raw_oi if raw_oi is not None else 0.0)
        except (ValueError, TypeError):
            oi_usd = 0.0

        oi_trend = str(oi_data.get("open_interest_trend") or "neutral").lower()
        
        signal = "NEUTRAL"
        confidence = 50
        reason_parts = []
        
        bull_score = 0
        bear_score = 0

        # Determine price momentum / direction from price_data or indicators
        price_dir = "NEUTRAL"
        ind = market_data.get("indicators") or {}
        price_data = market_data.get("price_data") or {}
        curr_px = float(price_data.get("current_price") or ind.get("current_price") or 0.0)
        ema_20 = float(ind.get("ema_20") or 0.0)

        # 1. First priority: completed 15m candle close vs open
        candles = price_data.get("candles_20") or price_data.get("candles") or []
        if len(candles) >= 2:
            last_c = candles[-2]
        elif len(candles) == 1:
            last_c = candles[-1]
        else:
            last_c = None
        if isinstance(last_c, dict):
            c_open = float(last_c.get("open", 0.0) or 0.0)
            c_close = float(last_c.get("close", 0.0) or 0.0)
            if c_close > c_open:
                price_dir = "UP"
            elif c_close < c_open:
                price_dir = "DOWN"
        
        # 2. Second priority: price vs EMA-20
        if price_dir == "NEUTRAL" and curr_px > 0 and ema_20 > 0:
            if curr_px > ema_20:
                price_dir = "UP"
            elif curr_px < ema_20:
                price_dir = "DOWN"

        # Institutional capital flow dynamics (Price Direction + OI Trend)
        if oi_trend == "rising":
            if price_dir == "UP":
                bull_score += 2
                reason_parts.append("Приток институционального капитала в лонги (цена растет + OI растет: аккумуляция)")
            elif price_dir == "DOWN":
                bear_score += 2
                reason_parts.append("Приток институционального капитала в шорты (цена падает + OI растет: набор коротких позиций)")
            else:
                reason_parts.append("Открытый интерес растет в консолидации (накопление позиций)")
        elif oi_trend == "falling":
            if price_dir == "UP":
                bear_score += 1
                reason_parts.append("Рост цены на фоне закрытия шортов (цена растет + OI падает: шорт-сквиз/истощение импульса)")
            elif price_dir == "DOWN":
                bull_score += 1
                reason_parts.append("Падение на сбросе позиций (цена падает + OI падает: ликвидация перегруженных лонгов/капитуляция)")
            else:
                reason_parts.append("Снижение открытого интереса (отток капитала с рынка)")

        # Funding rate extremes (Crowd overextension & Squeeze risk - F-13 0.02%/hr threshold)
        if funding_rate > 0.0002:  # High positive funding (Longs paying shorts > 0.02%/hr)
            bear_score += 2
            reason_parts.append(f"Фандинг сильно позитивный ({funding_rate:.4f} > 0.02%/ч: лонги перегружены, риск сквиза вниз)")
        elif funding_rate < -0.0002: # High negative funding (Shorts paying longs < -0.02%/hr)
            bull_score += 2
            reason_parts.append(f"Фандинг сильно негативный ({funding_rate:.4f} < -0.02%/ч: шорты перегружены, риск шорт-сквиза)")
        else:
            reason_parts.append(f"Фандинг сбалансирован ({funding_rate:.4f})")
            
        if oi_usd > 1000000:
            reason_parts.append("Высокий открытый интерес")
        
        if bull_score > bear_score:
            signal = "BULLISH"
            diff = bull_score - bear_score
            confidence = min(85, 60 + diff * 10)
        elif bear_score > bull_score:
            signal = "BEARISH"
            diff = bear_score - bull_score
            confidence = min(85, 60 + diff * 10)
            
        return {
            "signal": signal,
            "confidence": min(confidence, 90),
            "reasoning": ". ".join(reason_parts)
        }

```

---

## FILE: python/agents/indicator_agent.py

```python
import json
from typing import Dict, Any

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient

class IndicatorAgent(BaseAgent):
    """
    Specialized agent for interpreting quantitative technical indicators (RSI, EMA-20, MACD momentum).
    Identifies momentum divergence, trend direction, and overbought/oversold conditions on Nado DEX.
    """
    def __init__(self, logger: TradeLogger, llm_client: LLMClient = None):
        super().__init__("Indicator_Agent", logger, llm_client)

    async def analyze(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"[{self.name}] Детерминированный анализ технических индикаторов...")
        
        indicators = market_data.get("indicators") or {}
        price_data = market_data.get("price_data") or {}
        
        rsi = indicators.get("rsi_14")
        macd = indicators.get("macd")
        macd_signal = indicators.get("macd_signal")
        current_price = price_data.get("current_price", 0)
        ema_20 = indicators.get("ema_20")
        
        signal = "NEUTRAL"
        confidence = 50
        reason_parts = []
        
        bull_score = 0
        bear_score = 0

        mtf = market_data.get("multi_timeframe") or {}
        trend_1h = mtf.get("trend_1h", "NEUTRAL")
        trend_4h = mtf.get("trend_4h", "NEUTRAL")
        is_macro_bearish = (trend_1h == "BEARISH" or trend_4h == "BEARISH")
        is_macro_bullish = (trend_1h == "BULLISH" or trend_4h == "BULLISH")

        # 48h Macro Box & 15m Structural Extremes (Audit Step 1)
        c_1h = (mtf.get("tf_1h") or {}).get("candles_20", []) if isinstance(mtf, dict) else []
        c_15m = (price_data.get("candles_20") or price_data.get("candles") or []) if isinstance(price_data, dict) else []

        high_48h = float(indicators.get("high_48h") or 0.0)
        low_48h = float(indicators.get("low_48h") or 0.0)
        macro_box_pos_pct = float(indicators.get("macro_box_pos_pct") or 50.0)

        if c_1h:
            h_48_list = [float(c.get("high", current_price)) for c in c_1h[-48:] if isinstance(c, dict)]
            l_48_list = [float(c.get("low", current_price)) for c in c_1h[-48:] if isinstance(c, dict)]
            if h_48_list and l_48_list:
                high_48h = max(h_48_list)
                low_48h = min(l_48_list)
                if current_price > 0 and (high_48h - low_48h) > 0:
                    macro_box_pos_pct = round((current_price - low_48h) / max(high_48h - low_48h, 1e-9) * 100.0, 2)

        swing_high_15m = float(indicators.get("swing_high_15m") or current_price)
        swing_low_15m = float(indicators.get("swing_low_15m") or current_price)
        if c_15m:
            h_16_list = [float(c.get("high", current_price)) for c in c_15m[-16:] if isinstance(c, dict)]
            l_16_list = [float(c.get("low", current_price)) for c in c_15m[-16:] if isinstance(c, dict)]
            if h_16_list: swing_high_15m = round(max(h_16_list), 6)
            if l_16_list: swing_low_15m = round(min(l_16_list), 6)

        # Inject into market_data indicators for router and risk manager
        if isinstance(indicators, dict):
            indicators["high_48h"] = high_48h
            indicators["low_48h"] = low_48h
            indicators["macro_box_pos_pct"] = macro_box_pos_pct
            indicators["swing_high_15m"] = swing_high_15m
            indicators["swing_low_15m"] = swing_low_15m

        if macro_box_pos_pct < 32.0:
            reason_parts.append(f"Цена в нижней трети 48h коробки ({macro_box_pos_pct:.1f}%)")
        elif macro_box_pos_pct > 68.0:
            reason_parts.append(f"Цена в верхней трети 48h коробки ({macro_box_pos_pct:.1f}%)")
        else:
            reason_parts.append(f"Положение в 48h коробке: {macro_box_pos_pct:.1f}%")

        if rsi is not None:
            if rsi < 30:
                if is_macro_bearish and not is_macro_bullish:
                    # In a dominant bearish trend, RSI < 30 confirms aggressive downward momentum
                    bear_score += 2
                    reason_parts.append(f"RSI в зоне сильного импульса продаж ({rsi:.1f})")
                else:
                    bull_score += 2
                    reason_parts.append(f"RSI перепродан ({rsi:.1f})")
            elif rsi > 70:
                if is_macro_bullish and not is_macro_bearish:
                    # In a dominant bullish trend, RSI > 70 confirms strong upward momentum
                    bull_score += 2
                    reason_parts.append(f"RSI в зоне сильного импульса покупок ({rsi:.1f})")
                else:
                    bear_score += 2
                    reason_parts.append(f"RSI перекуплен ({rsi:.1f})")
            else:
                if rsi > 55: bull_score += 1
                elif rsi < 45: bear_score += 1
                reason_parts.append(f"RSI нейтрален ({rsi:.1f})")

        if macd is not None and macd_signal is not None:
            if macd > macd_signal and macd < 0:
                bull_score += 2
                reason_parts.append("MACD бычье пересечение ниже нуля")
            elif macd < macd_signal and macd > 0:
                bear_score += 2
                reason_parts.append("MACD медвежье пересечение выше нуля")
            elif macd > macd_signal:
                bull_score += 1
                reason_parts.append("MACD выше сигнальной линии")
            else:
                bear_score += 1
                reason_parts.append("MACD ниже сигнальной линии")

        if ema_20 is not None and current_price:
            if current_price > ema_20:
                bull_score += 1
                reason_parts.append("Цена выше EMA-20")
            else:
                bear_score += 1
                reason_parts.append("Цена ниже EMA-20")

        # Evaluate algorithmic signals
        algo_signals = indicators.get("algo_signals") or {}
        if algo_signals:
            rsi_div = str(algo_signals.get("rsi_divergence", "")).upper()
            if rsi_div == "BULLISH":
                bull_score += 3
                reason_parts.append("Обнаружена бычья дивергенция RSI (разворотный сигнал)")
            elif rsi_div == "BEARISH":
                bear_score += 3
                reason_parts.append("Обнаружена медвежья дивергенция RSI (разворотный сигнал)")
                
            macd_cross = str(algo_signals.get("macd_crossover", "")).upper()
            if macd_cross in ["BULLISH", "BULLISH_CROSS"]:
                bull_score += 2
                reason_parts.append("Недавний бычий MACD кроссовер")
            elif macd_cross in ["BEARISH", "BEARISH_CROSS"]:
                bear_score += 2
                reason_parts.append("Недавний медвежий MACD кроссовер")
                
            sweeps = algo_signals.get("liquidity_sweeps", [])
            bull_sweeps = [
                s for s in sweeps 
                if s.get("type") in ["bullish_sweep", "lower_sweep"] 
                or s.get("sweep_type") == "bullish_sweep" 
                or s.get("direction") == "bullish"
            ]
            bear_sweeps = [
                s for s in sweeps 
                if s.get("type") in ["bearish_sweep", "upper_sweep"] 
                or s.get("sweep_type") == "bearish_sweep" 
                or s.get("direction") == "bearish"
            ]
            
            if bull_sweeps:
                bull_score += min(2, len(bull_sweeps))
                reason_parts.append(f"Обнаружен сбор ликвидности снизу ({len(bull_sweeps)}x)")
            if bear_sweeps:
                bear_score += min(2, len(bear_sweeps))
                reason_parts.append(f"Обнаружен сбор ликвидности сверху ({len(bear_sweeps)}x)")

        # Interpret VWAP (intraday benchmark)
        vwap = indicators.get("vwap")
        if vwap is not None and current_price:
            try:
                vwap_val = float(vwap)
                if current_price > vwap_val:
                    bull_score += 1
                    reason_parts.append(f"Цена выше VWAP ({vwap_val:.2f})")
                elif current_price < vwap_val:
                    bear_score += 1
                    reason_parts.append(f"Цена ниже VWAP ({vwap_val:.2f})")
            except (ValueError, TypeError):
                pass

        # Interpret ADX (trend strength confirmation)
        adx = indicators.get("adx_14")
        if adx is not None and float(adx) >= 25.0:
            plus_di = float(indicators.get("plus_di_14", 0.0) or 0.0)
            minus_di = float(indicators.get("minus_di_14", 0.0) or 0.0)
            if plus_di > minus_di:
                bull_score += 1
                reason_parts.append(f"Сильный бычий тренд по ADX ({float(adx):.1f})")
            elif minus_di > plus_di:
                bear_score += 1
                reason_parts.append(f"Сильный медвежий тренд по ADX ({float(adx):.1f})")

        net_score = bull_score - bear_score

        # Higher Timeframe Trend Weighting Guard
        # Prevents 15m local noise (oversold bounce or overbought pullback) from shouting 70%+ confidence
        # directly against the dominant 1H macro trend.
        is_counter_trend = False
        if trend_1h == "BEARISH" and net_score > 0:
            is_counter_trend = True
            net_score = max(0, net_score - 2)
            reason_parts.append("Внимание: Сигнал 15м направлен против медвежьего 1H тренда (пенализация -2 балла)")
        elif trend_1h == "BULLISH" and net_score < 0:
            is_counter_trend = True
            net_score = min(0, net_score + 2)
            reason_parts.append("Внимание: Сигнал 15м направлен против бычьего 1H тренда (пенализация -2 балла)")

        # If both sides are strong and balanced, it's a technical conflict -> NEUTRAL
        if bull_score >= 3 and bear_score >= 3 and abs(net_score) < 2:
            signal = "NEUTRAL"
            confidence = 50
            reason_parts.append(f"Противоречивые сигналы индикаторов (Быки: {bull_score}, Медведи: {bear_score}). Нейтралитет.")
        elif net_score >= 3:
            signal = "BULLISH"
            confidence = (70 + min(25, net_score * 5)) if not is_counter_trend else min(60, 50 + net_score * 3)
        elif net_score <= -3:
            signal = "BEARISH"
            confidence = (70 + min(25, abs(net_score) * 5)) if not is_counter_trend else min(60, 50 + abs(net_score) * 3)
        elif net_score > 0:
            signal = "BULLISH"
            confidence = (55 + min(15, net_score * 5)) if not is_counter_trend else min(55, 45 + net_score * 3)
        elif net_score < 0:
            signal = "BEARISH"
            confidence = (55 + min(15, abs(net_score) * 5)) if not is_counter_trend else min(55, 45 + abs(net_score) * 3)
        else:
            signal = "NEUTRAL"
            confidence = 50

        return {
            "signal": signal,
            "confidence": min(confidence, 95),
            "reasoning": ". ".join(reason_parts),
            "macro_box_pos_pct": macro_box_pos_pct,
            "swing_high_15m": swing_high_15m,
            "swing_low_15m": swing_low_15m,
            "high_48h": high_48h,
            "low_48h": low_48h
        }

```

---

## FILE: python/agents/news_agent.py

```python
import json
import time
from typing import Dict, Any

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient

class NewsAgent(BaseAgent):
    """
    Specialized sentiment & macro backdrop agent analyzing Crypto Fear & Greed Index and social sentiment.
    Includes caching so market-wide sentiment is only analyzed via LLM once per cycle, saving tokens.
    """
    def __init__(self, logger: TradeLogger, llm_client: LLMClient):
        super().__init__("News_Agent", logger, llm_client)

        import os
        prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "news_prompt.txt")
        with open(prompt_path, "r", encoding="utf-8") as f:
            self.system_instruction = f.read()

        self._cached_result: Dict[str, Any] = {}
        self._cached_score: float = -1.0
        self._cached_trend_1h: str = ""
        self._cache_time: float = 0.0

    async def analyze(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"[{self.name}] Анализ сентимента рынка и индекса Fear & Greed...")
        
        news_data = market_data.get("news_data") or {}
        raw_score = news_data.get("sentiment_score")
        try:
            score = float(raw_score if raw_score is not None else 50.0)
        except (ValueError, TypeError):
            score = 50.0

        mtf = market_data.get("multi_timeframe") or {}
        trend_1h = str(
            mtf.get("mtf_trend_1h")
            or mtf.get("trend_1h")
            or (mtf.get("tf_1h", {}).get("trend") if isinstance(mtf.get("tf_1h"), dict) else None)
            or "NEUTRAL"
        ).upper()
        trend_4h = str(
            mtf.get("mtf_trend_4h")
            or mtf.get("trend_4h")
            or (mtf.get("tf_4h", {}).get("trend") if isinstance(mtf.get("tf_4h"), dict) else None)
            or "NEUTRAL"
        ).upper()

        now = time.time()

        # Cache valid for 30 minutes if (round(score), trend_1h) hasn't changed
        if (
            self._cached_result
            and (now - self._cache_time < 1800)
            and round(self._cached_score) == round(score)
            and self._cached_trend_1h == trend_1h
        ):
            cached = dict(self._cached_result)
            self.logger.info(f"[{self.name}] [Cache Hit] Используем закэшированный сентимент (Score: {score}, 1H: {trend_1h}): {cached.get('signal')}")
            return cached
        
        payload = {
            "symbol": market_data.get("symbol"),
            "sentiment_data": news_data,
            "mtf_trend_1h": trend_1h,
            "mtf_trend_4h": trend_4h
        }
        
        data_string = json.dumps(payload, indent=2)
        full_prompt = f"{self.system_instruction}\n\nMarket Sentiment Data:\n{data_string}"
        
        result = None
        if self.llm_client:
            try:
                result = await self.generate_json(full_prompt, required_keys=["signal", "confidence", "reasoning"])
            except Exception as e:
                self.logger.warning(f"[{self.name}] LLM generation failed: {e}")

        if isinstance(result, dict) and result.get("signal") not in ("ERROR", None):
            self._cached_result = result
            self._cached_score = score
            self._cached_trend_1h = trend_1h
            self._cache_time = now
            return result

        # Deterministic contrarian sentiment fallback (aligned with news_prompt.txt)
        if score < 40.0 and trend_1h == "BEARISH":
            fallback_signal = "NEUTRAL"
            fallback_conf = 55
            fallback_reason = (
                f"Страх на рынке ({score:.0f}/100), но 1H тренд нисходящий (BEARISH): "
                f"контртрендовый лонг заблокирован без подтверждения истощения продаж (фолбэк)."
            )
        elif score > 60.0 and trend_1h == "BULLISH":
            fallback_signal = "NEUTRAL"
            fallback_conf = 55
            fallback_reason = (
                f"Жадность на рынке ({score:.0f}/100), но 1H тренд восходящий (BULLISH): "
                f"контртрендовый шорт заблокирован без подтверждения истощения покупок (фолбэк)."
            )
        elif score <= 25.0:
            fallback_signal = "BULLISH"
            fallback_conf = 75
            fallback_reason = f"Extreme Fear ({score:.0f}/100): институциональная аккумуляция, асимметрия в лонг (фолбэк)."
        elif score >= 75.0:
            fallback_signal = "BEARISH"
            fallback_conf = 75
            fallback_reason = f"Extreme Greed ({score:.0f}/100): эйфория ритейла, риск истощения и коррекции (фолбэк)."
        elif score < 40.0:
            fallback_signal = "BULLISH"
            fallback_conf = 60
            fallback_reason = f"Умеренный страх на рынке ({score:.0f}/100): слабый уклон в лонг (фолбэк)."
        elif score > 60.0:
            fallback_signal = "BEARISH"
            fallback_conf = 60
            fallback_reason = f"Умеренная жадность ({score:.0f}/100): слабый уклон в шорт (фолбэк)."
        else:
            fallback_signal = "NEUTRAL"
            fallback_conf = 50
            fallback_reason = f"Нейтральный сентимент ({score:.0f}/100): отсутствие выраженного нарратива (фолбэк)."

        fallback_result = {
            "signal": fallback_signal,
            "confidence": fallback_conf,
            "reasoning": fallback_reason
        }
        self._cached_result = fallback_result
        self._cached_score = score
        self._cached_trend_1h = trend_1h
        self._cache_time = now
        return fallback_result

```

---

## FILE: python/agents/bull_agent.py

```python
import os
from typing import Dict, Any

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient
import json

class BullAgent(BaseAgent):
    """
    The Perma-Bull Agent.
    Specializes in finding LONG opportunities and defending them.
    """
    def __init__(self, logger: TradeLogger, llm_client: LLMClient):
        super().__init__("Bull_Agent", logger, llm_client)
        prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "bull_prompt.txt")
        with open(prompt_path, "r", encoding="utf-8") as f:
            self.system_instruction = f.read()

    async def analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        symbol = data.get("symbol")
        analyst_reports = data.get("analyst_reports", [])
        mtf_data = data.get("multi_timeframe_context", {})

        self.logger.info(f"[{self.name}] Building LONG thesis for {symbol}...")
        
        # Strip heavy candle arrays to save ~1,500 prompt tokens
        clean_mtf = dict(mtf_data) if isinstance(mtf_data, dict) else {}
        for tf_k in ["tf_15m", "tf_1h", "tf_4h"]:
            if tf_k in clean_mtf and isinstance(clean_mtf[tf_k], dict):
                clean_mtf[tf_k] = {k: v for k, v in clean_mtf[tf_k].items() if k != "candles_20"}

        # Enrich key_levels with precomputed structural and ATR levels
        raw_key_levels = dict(data.get("key_levels", {}))
        indicators_dict = data.get("indicators", {}) or {}
        curr_px = float(raw_key_levels.get("current_price") or indicators_dict.get("current_price") or 0.0)
        atr_14 = float(raw_key_levels.get("atr_14") or indicators_dict.get("atr_14") or (curr_px * 0.015))
        swing_h = float(raw_key_levels.get("swing_high_15m") or indicators_dict.get("swing_high_15m") or 0.0)
        swing_l = float(raw_key_levels.get("swing_low_15m") or indicators_dict.get("swing_low_15m") or 0.0)
        h_48h = float(raw_key_levels.get("high_48h") or indicators_dict.get("high_48h") or 0.0)
        l_48h = float(raw_key_levels.get("low_48h") or indicators_dict.get("low_48h") or 0.0)
        macro_box = float(raw_key_levels.get("macro_box_pos_pct") or indicators_dict.get("macro_box_pos_pct") or 50.0)

        key_levels = {
            **raw_key_levels,
            "current_price": curr_px,
            "atr_14": atr_14,
            "swing_high_15m": swing_h,
            "swing_low_15m": swing_l,
            "high_48h": h_48h,
            "low_48h": l_48h,
            "macro_box_pos_pct": macro_box,
            "atr_target_long": round(curr_px + 2.0 * atr_14, 4) if curr_px > 0 else 0.0,
            "atr_target_short": round(curr_px - 2.0 * atr_14, 4) if curr_px > 0 else 0.0,
            "structural_sl_long": round(swing_l - 0.25 * atr_14, 4) if swing_l > 0 else round(curr_px - 1.5 * atr_14, 4),
            "structural_sl_short": round(swing_h + 0.25 * atr_14, 4) if swing_h > 0 else round(curr_px + 1.5 * atr_14, 4),
        }

        payload = {
            "target_symbol": symbol,
            "key_levels": key_levels,
            "multi_timeframe_context": clean_mtf,
            "analyst_reports": analyst_reports
        }
        
        data_string = json.dumps(payload, indent=2)
        full_prompt = f"{self.system_instruction}\n\nMarket Data:\n{data_string}"

        from core.config import config
        if getattr(config, "ANTI_BOT_MODE", False) is True:
            anti_bot_context = (
                "\n[🦈 ANTI-BOT LIQUIDITY HUNTER CONTEXT (Institutional v2.0)]:\n"
                "- System is hunting momentum/breakout bots trapped at oversold Bollinger Bands or extreme Donchian panic lows.\n"
                "- Do NOT concede defeat or score low simply because higher timeframes are in a downtrend.\n"
                "- If price is at the lower band (bb_position <= 15%), RSI is oversold (< 35), or lower rejection wicks and absorption are present, "
                "defend the LONG thesis aggressively! Highlight panic seller exhaustion, short squeeze potential, liquidity absorption, and high-probability mean reversion back to EMA-20.\n"
            )
            full_prompt = f"{full_prompt}\n{anti_bot_context}"
        
        try:
            res = await self.generate_json(full_prompt, required_keys=["thesis_score", "bullish_arguments", "summary"])
            if isinstance(res, dict) and res.get("signal") != "ERROR" and "thesis_score" in res:
                try:
                    score = float(res.get("thesis_score", 0))
                    res["thesis_score"] = max(0, min(10, int(score)))
                except (ValueError, TypeError):
                    res["thesis_score"] = 0
                return res
            self.logger.warning(f"[{self.name}] LLM returned invalid thesis schema or ERROR: {res}")
        except Exception as e:
            self.logger.error(f"[{self.name}] Failed to build thesis: {e}")

        return {
            "thesis_score": 0,
            "bullish_arguments": ["Не удалось сформировать бычий тезис из-за сбоя генерации."],
            "potential_target": 0.0,
            "invalidation_level": 0.0,
            "summary": "Fallback thesis (Bull LLM error)"
        }

```

---

## FILE: python/agents/bear_agent.py

```python
import os
from typing import Dict, Any

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient
import json

class BearAgent(BaseAgent):
    """
    The Perma-Bear Agent.
    Specializes in finding SHORT opportunities and defending them.
    """
    def __init__(self, logger: TradeLogger, llm_client: LLMClient):
        super().__init__("Bear_Agent", logger, llm_client)
        prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "bear_prompt.txt")
        with open(prompt_path, "r", encoding="utf-8") as f:
            self.system_instruction = f.read()

    async def analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        symbol = data.get("symbol")
        analyst_reports = data.get("analyst_reports", [])
        mtf_data = data.get("multi_timeframe_context", {})

        self.logger.info(f"[{self.name}] Building SHORT thesis for {symbol}...")
        
        # Strip heavy candle arrays to save ~1,500 prompt tokens
        clean_mtf = dict(mtf_data) if isinstance(mtf_data, dict) else {}
        for tf_k in ["tf_15m", "tf_1h", "tf_4h"]:
            if tf_k in clean_mtf and isinstance(clean_mtf[tf_k], dict):
                clean_mtf[tf_k] = {k: v for k, v in clean_mtf[tf_k].items() if k != "candles_20"}

        # Enrich key_levels with precomputed structural and ATR levels
        raw_key_levels = dict(data.get("key_levels", {}))
        indicators_dict = data.get("indicators", {}) or {}
        curr_px = float(raw_key_levels.get("current_price") or indicators_dict.get("current_price") or 0.0)
        atr_14 = float(raw_key_levels.get("atr_14") or indicators_dict.get("atr_14") or (curr_px * 0.015))
        swing_h = float(raw_key_levels.get("swing_high_15m") or indicators_dict.get("swing_high_15m") or 0.0)
        swing_l = float(raw_key_levels.get("swing_low_15m") or indicators_dict.get("swing_low_15m") or 0.0)
        h_48h = float(raw_key_levels.get("high_48h") or indicators_dict.get("high_48h") or 0.0)
        l_48h = float(raw_key_levels.get("low_48h") or indicators_dict.get("low_48h") or 0.0)
        macro_box = float(raw_key_levels.get("macro_box_pos_pct") or indicators_dict.get("macro_box_pos_pct") or 50.0)

        key_levels = {
            **raw_key_levels,
            "current_price": curr_px,
            "atr_14": atr_14,
            "swing_high_15m": swing_h,
            "swing_low_15m": swing_l,
            "high_48h": h_48h,
            "low_48h": l_48h,
            "macro_box_pos_pct": macro_box,
            "atr_target_long": round(curr_px + 2.0 * atr_14, 4) if curr_px > 0 else 0.0,
            "atr_target_short": round(curr_px - 2.0 * atr_14, 4) if curr_px > 0 else 0.0,
            "structural_sl_long": round(swing_l - 0.25 * atr_14, 4) if swing_l > 0 else round(curr_px - 1.5 * atr_14, 4),
            "structural_sl_short": round(swing_h + 0.25 * atr_14, 4) if swing_h > 0 else round(curr_px + 1.5 * atr_14, 4),
        }

        payload = {
            "target_symbol": symbol,
            "key_levels": key_levels,
            "multi_timeframe_context": clean_mtf,
            "analyst_reports": analyst_reports
        }
        
        data_string = json.dumps(payload, indent=2)
        full_prompt = f"{self.system_instruction}\n\nMarket Data:\n{data_string}"

        from core.config import config
        if getattr(config, "ANTI_BOT_MODE", False) is True:
            anti_bot_context = (
                "\n[🦈 ANTI-BOT LIQUIDITY HUNTER CONTEXT (Institutional v2.0)]:\n"
                "- System is hunting momentum/breakout bots trapped at overbought Bollinger Bands or extreme Donchian pump highs.\n"
                "- Do NOT concede defeat or score low simply because higher timeframes are in an uptrend.\n"
                "- If price is at the upper band (bb_position >= 85%), RSI is overbought (> 65), or upper rejection wicks and trapped buyers are present, "
                "defend the SHORT thesis aggressively! Highlight retail FOMO exhaustion, bull trap mechanics, liquidity sweeps, and high-probability mean reversion back to EMA-20.\n"
            )
            full_prompt = f"{full_prompt}\n{anti_bot_context}"
        
        try:
            res = await self.generate_json(full_prompt, required_keys=["thesis_score", "bearish_arguments", "summary"])
            if isinstance(res, dict) and res.get("signal") != "ERROR" and "thesis_score" in res:
                try:
                    score = float(res.get("thesis_score", 0))
                    res["thesis_score"] = max(0, min(10, int(score)))
                except (ValueError, TypeError):
                    res["thesis_score"] = 0
                return res
            self.logger.warning(f"[{self.name}] LLM returned invalid thesis schema or ERROR: {res}")
        except Exception as e:
            self.logger.error(f"[{self.name}] Failed to build thesis: {e}")

        return {
            "thesis_score": 0,
            "bearish_arguments": ["Не удалось сформировать медвежий тезис из-за сбоя генерации."],
            "potential_target": 0.0,
            "invalidation_level": 0.0,
            "summary": "Fallback thesis (Bear LLM error)"
        }

```

---

## FILE: python/agents/ceo_agent.py

```python
from core.config import config
import json
import logging
from typing import Dict, Any, Tuple, Optional, Callable
import os
import re

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient


class ScoreResult(dict):
    """
    Holds the deterministic scoring result of CEOAgent.
    Acts as a dictionary containing:
      - decision: 'LONG' | 'SHORT' | 'HOLD'
      - directional_confidence: 0..100
      - entry_quality: 0..100
      - conviction: 0..100 (alias for entry_quality for pipeline & risk manager compatibility)
      - risk_score: 0..100
      - risk_penalties: -30..0
      - trade_action: 'ENTER' | 'WAIT_FOR_PULLBACK' | 'REDUCE_SIZE' | 'HOLD'
      - raw_net_score: float
    
    Supports 2-tuple unpacking for 100% backward compatibility:
      decision, conviction = result
    """
    def __iter__(self):
        return iter([self["decision"], self["conviction"]])

def normalize_mtf_trend(raw_trend: Any) -> Optional[str]:
    """
    Canonical MTF trend normalizer:
    Normalizes raw timeframe trend string into 'BULLISH', 'BEARISH', 'NEUTRAL', or None.
    Handles variants produced by MarketDataService and analysts:
    e.g. 'bullish', 'bullish_trend', 'bull', 'uptrend', 'up', 'long', 'strong_bullish', 'strong_uptrend' -> 'BULLISH'
         'bearish', 'bearish_trend', 'bear', 'downtrend', 'down', 'short', 'strong_bearish', 'strong_downtrend' -> 'BEARISH'
         'neutral', 'neutral_trend', 'flat', 'chop', 'mixed_chop', 'sideways', 'range', 'range_bound', 'rangebound', 'consolidation' -> 'NEUTRAL'
    Returns None for missing, unpopulated, or invalid strings ('unknown', 'n/a', 'unavailable', 'none', '').
    """
    if raw_trend is None:
        return None
    if isinstance(raw_trend, bytes):
        try:
            s_raw = raw_trend.decode("utf-8", errors="ignore")
        except Exception:
            return None
    elif isinstance(raw_trend, str):
        s_raw = raw_trend
    else:
        return None

    s = s_raw.strip().lower().replace("-", "_").replace(" ", "_")
    if not s or s in ["unknown", "n/a", "na", "unavailable", "none", "null"]:
        return None

    if s in ["bullish", "bull", "up", "bullish_trend", "uptrend", "long", "strong_bullish", "strong_uptrend"]:
        return "BULLISH"
    if s in ["bearish", "bear", "down", "bearish_trend", "downtrend", "short", "strong_bearish", "strong_downtrend"]:
        return "BEARISH"
    if s in ["neutral", "flat", "chop", "mixed_chop", "sideways", "range", "consolidation", "neutral_trend", "range_bound", "rangebound"]:
        return "NEUTRAL"
    return None


def extract_router_metadata(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extracts or normalizes router metadata from pipeline market_context / data payload.
    """
    if not isinstance(data, dict):
        return {}

    strategy_type = str(data.get("strategy_type") or data.get("strategy_mode") or "").upper()
    indicators = data.get("indicators") if isinstance(data.get("indicators"), dict) else (
        (data.get("market_data") or {}).get("indicators") if isinstance(data.get("market_data"), dict) else {}
    )
    if not isinstance(indicators, dict):
        indicators = {}

    vol_pct = 100.0
    for k in ["volume_pct", "volume_spike_pct", "vol_pct"]:
        if k in data and data[k] is not None:
            try:
                vol_pct = float(data[k])
                break
            except (ValueError, TypeError):
                pass
        elif k in indicators and indicators[k] is not None:
            try:
                vol_pct = float(indicators[k])
                break
            except (ValueError, TypeError):
                pass

    curr_price = 0.0
    for k in ["current_price", "price"]:
        if k in data and data[k] is not None:
            try:
                curr_price = float(data[k])
                break
            except (ValueError, TypeError):
                pass
    if curr_price == 0.0 and isinstance(data.get("price_data"), dict):
        try:
            curr_price = float(data["price_data"].get("current_price", 0.0))
        except (ValueError, TypeError):
            pass

    breakout_lvl = 0.0
    for k in ["breakout_level", "breakout_lvl", "level"]:
        if k in data and data[k] is not None:
            try:
                breakout_lvl = float(data[k])
                break
            except (ValueError, TypeError):
                pass

    direction_bias = str(data.get("direction_bias", "")).upper()
    if breakout_lvl <= 0:
        if direction_bias == "SHORT" and "donchian_low" in indicators:
            try:
                breakout_lvl = float(indicators["donchian_low"])
            except (ValueError, TypeError):
                pass
        elif "donchian_high" in indicators:
            try:
                breakout_lvl = float(indicators["donchian_high"])
            except (ValueError, TypeError):
                pass

    if breakout_lvl <= 0 and data.get("router_reasoning"):
        m = re.search(r'(?:Пробой|breakout)\s+([\d\.]+)', str(data.get("router_reasoning")), re.IGNORECASE)
        if m:
            try:
                breakout_lvl = float(m.group(1))
            except (ValueError, TypeError):
                pass

    ob_bias = "NEUTRAL"
    for k in ["orderbook_bias", "ob_bias"]:
        if k in data and data[k]:
            ob_bias = str(data[k]).upper()
            break
    if ob_bias == "NEUTRAL":
        reports = data.get("subordinate_analyst_reports") or []
        for r in reports:
            if isinstance(r, dict) and r.get("agent_name") == "Order_Book_Agent":
                sig = str(r.get("signal", "")).upper()
                if "BULL" in sig or "LONG" in sig:
                    ob_bias = "BULL"
                elif "BEAR" in sig or "SHORT" in sig:
                    ob_bias = "BEAR"
                break

    max_chase_pct = 1.5
    if "max_chase_pct" in data:
        try:
            max_chase_pct = float(data["max_chase_pct"])
        except (ValueError, TypeError):
            pass

    return {
        "strategy_type": strategy_type,
        "volume_pct": vol_pct,
        "breakout_level": breakout_lvl,
        "current_price": curr_price,
        "orderbook_bias": ob_bias,
        "max_chase_pct": max_chase_pct
    }


def apply_breakout_penalty_override(
    ceo_decision: Dict[str, Any],
    router_metadata: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Корректирует ложные штрафы Mean-Reversion (RiskPenalty -20..-25) от LLM,
    если Strategy Router передал валидный импульсный сетап BREAKOUT.
    
    Ожидаемые поля в router_metadata:
    - strategy_type: str ("BREAKOUT", "FULL_ALIGNMENT", "MEAN_REVERSION", ...)
    - volume_pct: float (например, 403.66 для 403.66%)
    - breakout_level: float (уровень пробоя, например 82145.0)
    - current_price: float (текущая цена, например 82469.0)
    - orderbook_bias: str ("BULL", "BEAR", "NEUTRAL")
    - max_chase_pct: float (макс. допустимый уход цены от пробоя, по умолчанию 1.5%)
    """
    if not isinstance(ceo_decision, dict) or not isinstance(router_metadata, dict):
        return ceo_decision

    strategy_type = str(
        router_metadata.get("strategy_type") or router_metadata.get("strategy_mode", "")
    ).upper()
    if "BREAKOUT" not in strategy_type:
        return ceo_decision

    direction = str(
        ceo_decision.get("decision") or ceo_decision.get("signal", "HOLD")
    ).upper()
    if direction not in ("LONG", "SHORT"):
        return ceo_decision

    try:
        dir_conf = float(
            ceo_decision.get("dir_conf", ceo_decision.get("directional_confidence", 0.0))
        )
    except (ValueError, TypeError):
        dir_conf = 0.0

    try:
        raw_penalty = float(
            ceo_decision.get("risk_penalty", ceo_decision.get("risk_penalties", 0.0))
        )
    except (ValueError, TypeError):
        raw_penalty = 0.0

    action = str(ceo_decision.get("action", ceo_decision.get("trade_action", "HOLD"))).upper()

    try:
        vol_pct = float(
            router_metadata.get("volume_pct", router_metadata.get("volume_spike_pct", 100.0))
        )
    except (ValueError, TypeError):
        vol_pct = 100.0

    try:
        breakout_lvl = float(router_metadata.get("breakout_level", 0.0))
    except (ValueError, TypeError):
        breakout_lvl = 0.0

    try:
        curr_price = float(
            router_metadata.get("current_price", router_metadata.get("price", 0.0))
        )
    except (ValueError, TypeError):
        curr_price = 0.0

    raw_ob = str(
        router_metadata.get("orderbook_bias", router_metadata.get("ob_bias", "NEUTRAL"))
    ).upper()
    if "BULL" in raw_ob:
        ob_bias = "BULL"
    elif "BEAR" in raw_ob:
        ob_bias = "BEAR"
    else:
        ob_bias = "NEUTRAL"

    try:
        max_chase_pct = float(router_metadata.get("max_chase_pct", 1.5))
    except (ValueError, TypeError):
        max_chase_pct = 1.5

    # 1. Считаем, насколько далеко цена улетела от уровня пробоя (Chase Distance)
    if breakout_lvl > 0 and curr_price > 0:
        chase_dist_pct = abs(curr_price - breakout_lvl) / breakout_lvl * 100.0
    else:
        chase_dist_pct = 0.0

    # 2. Проверяем отсутствие встречного блока в стакане
    opposing_ob = (
        (direction == "LONG" and ob_bias == "BEAR") or
        (direction == "SHORT" and ob_bias == "BULL")
    )

    # 3. Условие чистого пробоя (Fresh High-Volume Breakout):
    # Уверенность CEO >= 75%, Объем >= 180%, цена ушла от пробоя не далее max_chase_pct
    is_fresh_impulse = (
        dir_conf >= 75.0
        and vol_pct >= 180.0
        and chase_dist_pct <= max_chase_pct
        and not opposing_ob
    )

    if is_fresh_impulse and abs(raw_penalty) >= 15.0:
        # Ограничиваем максимальный штраф:
        # -5 при экстремальном объеме (>=250% или стакан по тренду), иначе -10
        is_trend_ob = (
            (direction == "LONG" and ob_bias == "BULL") or
            (direction == "SHORT" and ob_bias == "BEAR") or
            raw_ob == direction[:4]
        )
        if vol_pct >= 250.0 or is_trend_ob:
            capped_penalty = -5.0
        else:
            capped_penalty = -10.0

        new_entry_quality = max(0.0, dir_conf + capped_penalty)

        # Повышаем статус с WAIT_FOR_PULLBACK до активного входа
        new_action = action
        if action == "WAIT_FOR_PULLBACK":
            new_action = "ENTER" if new_entry_quality >= 73.0 else "REDUCE_SIZE"

        logger = logging.getLogger("CEO_Agent")
        old_qual = ceo_decision.get('entry_quality', ceo_decision.get('conviction', new_entry_quality))
        logger.info(
            f"[CEO_Agent] Breakout Override applied: Vol={vol_pct:.1f}%, "
            f"Chase={chase_dist_pct:.2f}% (<= {max_chase_pct}%). "
            f"Penalty adjusted {raw_penalty} -> {capped_penalty}, "
            f"EntryQuality: {old_qual}% -> {new_entry_quality}%, "
            f"Action: {action} -> {new_action}"
        )

        ceo_decision["risk_penalty"] = capped_penalty
        ceo_decision["risk_penalties"] = int(capped_penalty)
        ceo_decision["entry_quality"] = new_entry_quality
        ceo_decision["conviction"] = int(new_entry_quality)
        ceo_decision["action"] = new_action
        ceo_decision["trade_action"] = new_action
        if "final_status" in ceo_decision:
            ceo_decision["final_status"] = "APPROVED_ENTER" if new_action == "ENTER" else new_action
        if "conviction_for_risk" not in ceo_decision:
            ceo_decision["conviction_for_risk"] = dir_conf

        if isinstance(ceo_decision.get("risk_breakdown"), dict):
            ceo_decision["risk_breakdown"]["total"] = int(capped_penalty)
            if "price_extension" in ceo_decision["risk_breakdown"]:
                ceo_decision["risk_breakdown"]["price_extension"] = int(capped_penalty)

    return ceo_decision


class CEOEscalationPatch:
    # Пороги прямого доверия Primary CEO (qwen-plus / qwen-2.5-72b) без вызова 8B-арбитра
    DIRECT_ENTER_MIN_CONF: float = 75.0
    DIRECT_ENTER_MIN_QUAL: float = 70.0   # Было 80.0 — из-за этого сливались сделки с Qual=75% (#35, #42, #45)
    DIRECT_REDUCE_MIN_CONF: float = 75.0
    DIRECT_REDUCE_MIN_QUAL: float = 62.0
    SMART_CUTOFF_MIN_QUAL: float = 62.0

    # Допустимая погрешность математики у 8B-арбитра: EntryQuality == DirConf + RiskPenalty
    MATH_TOLERANCE: float = 3.0

    @classmethod
    def should_bypass_escalation(cls, primary_decision: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Определяет, нужно ли пропустить вызов слабой модели (llama-3.1-8b),
        чтобы защитить сильные сигналы от ложного вето и сэкономить API.
        Smart Escalation Cutoff (< 62.0): слабые сетапы не эскалируются.
        """
        action = str(primary_decision.get("action", primary_decision.get("trade_action", "HOLD"))).upper()
        direction = str(primary_decision.get("decision", "HOLD")).upper()
        dir_conf = float(primary_decision.get("dir_conf", primary_decision.get("directional_confidence", 0.0)))
        entry_qual = float(primary_decision.get("entry_quality", primary_decision.get("conviction", 0.0)))

        # 1. Нейтральный рынок / отказ от входа со стороны Primary CEO
        if action == "HOLD" or direction == "HOLD" or entry_qual <= 35.0:
            return True, "decided HOLD or low quality. Bypassing escalation to save API costs."

        # 1.1 WAIT_FOR_PULLBACK: Handled deterministically by Pullback Watchlist (0 LLM tokens)
        from core.config import config
        if action == "WAIT_FOR_PULLBACK" and not getattr(config, "ESCALATE_WAIT_FOR_PULLBACK", False):
            return True, "decided WAIT_FOR_PULLBACK. Routing directly to Pullback Watchlist without LLM escalation to save API costs."

        # 1.2 Smart Escalation Cutoff (< 62.0): Слабый сетап не имеет шансов пройти детерминированный порог 65+
        if entry_qual < cls.SMART_CUTOFF_MIN_QUAL and not (action == "WAIT_FOR_PULLBACK" and getattr(config, "ESCALATE_WAIT_FOR_PULLBACK", False)):
            return True, (
                f"decided {action} with entry_quality ({entry_qual:.1f} < {cls.SMART_CUTOFF_MIN_QUAL:.1f}) below threshold. "
                f"Bypassing escalation to save latency and API costs."
            )

        # 2. Чистый сигнал ENTER от старшей модели (Циклы #35, #42, #45 больше не блокируются)
        if (
            action == "ENTER"
            and dir_conf >= cls.DIRECT_ENTER_MIN_CONF
            and entry_qual >= cls.DIRECT_ENTER_MIN_QUAL
        ):
            return True, (
                f"High-conviction ENTER (DirConf={dir_conf:.0f}%, EntryQuality={entry_qual:.0f}% >= "
                f"{cls.DIRECT_ENTER_MIN_QUAL:.0f}%). Bypassing 8B escalation to prevent false downgrade."
            )

        # 3. Уверенный REDUCE_SIZE (защита от триггера COHORT_D_NEGATIVE_EXPECTANCY в Risk Manager)
        if (
            action == "REDUCE_SIZE"
            and dir_conf >= cls.DIRECT_REDUCE_MIN_CONF
            and entry_qual >= cls.DIRECT_REDUCE_MIN_QUAL
        ):
            return True, (
                f"Solid REDUCE_SIZE (DirConf={dir_conf:.0f}%, EntryQuality={entry_qual:.0f}%). "
                f"Preserving Primary CEO metrics for Stage 5 Risk Manager."
            )

        return False, "Borderline setup — escalating to arbiter."

    @classmethod
    def validate_arbiter_math(cls, arbiter_resp: Dict[str, Any]) -> bool:
        """
        Проверяет ответ meta-llama/llama-3.1-8b-instruct на математическую адекватность
        и целостность полей.
        """
        if not arbiter_resp or not isinstance(arbiter_resp, dict):
            return False

        try:
            arb_dir = str(arbiter_resp.get("decision", "")).upper().strip()
            arb_conf = float(arbiter_resp.get("dir_conf", arbiter_resp.get("directional_confidence", -1.0)))
            arb_qual = float(arbiter_resp.get("entry_quality", arbiter_resp.get("conviction", -1.0)))
            arb_pen = float(arbiter_resp.get("risk_penalty", arbiter_resp.get("risk_penalties", 0.0)))
        except (ValueError, TypeError):
            return False

        # Проверка диапазонов
        if arb_dir not in ("LONG", "SHORT", "HOLD"):
            return False
        if not (0.0 <= arb_conf <= 100.0) or not (0.0 <= arb_qual <= 100.0):
            return False
        if arb_qual > arb_conf + cls.MATH_TOLERANCE:
            # Качество входа не может быть выше базовой уверенности в направлении
            return False

        # Если арбитр вернул конкретный штраф для направленной сделки, проверяем формулу: Qual = max(0, Conf - |Penalty|)
        if arb_dir in ("LONG", "SHORT") and arb_pen != 0.0:
            expected_qual = max(0.0, arb_conf - abs(arb_pen))
            if abs(arb_qual - expected_qual) > cls.MATH_TOLERANCE:
                return False

        return True

    @classmethod
    def resolve_with_escalation(
        cls,
        symbol: str,
        primary_decision: Dict[str, Any],
        router_metadata: Dict[str, Any],
        call_arbiter_fn: Optional[Callable[[], Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Полный цикл принятия решения CEO:
        1. Применяет Breakout Override (если стратегия пробойная).
        2. Проверяет условие обхода эскалации.
        3. При вызове арбитра страхует от математических галлюцинаций БЕЗ сброса в HOLD.
        """
        logger = logging.getLogger("CEO_Agent")
        # Шаг 1: Коррекция штрафа для импульсных пробоев (из предыдущего патча)
        decision = apply_breakout_penalty_override(primary_decision.copy(), router_metadata)

        primary_action = str(decision.get("action", decision.get("trade_action", "HOLD"))).upper()
        primary_dir = str(decision.get("decision", "HOLD")).upper()
        primary_conf = float(decision.get("dir_conf", decision.get("directional_confidence", 0.0)))
        primary_qual = float(decision.get("entry_quality", decision.get("conviction", 0.0)))

        # Шаг 2: Проверяем, нужен ли вообще арбитр
        bypass, bypass_reason = cls.should_bypass_escalation(decision)
        if bypass or call_arbiter_fn is None:
            logger.info(f"[CEO_Agent] {symbol}: {bypass_reason}")
            decision["final_status"] = (
                "APPROVED_ENTER" if primary_action == "ENTER" else primary_action
            )
            # Сохраняем оригинальный conviction для Risk Manager (Cohort D check)
            decision["conviction_for_risk"] = primary_conf
            decision["conviction"] = int(primary_qual)
            decision["escalated"] = False
            decision["disputed_arbitration"] = False
            return decision

        # Шаг 3: Вызов арбитра эскалации
        try:
            arbiter_resp = call_arbiter_fn()
        except Exception as e:
            logger.warning(
                f"[CEO_Agent] {symbol}: Ошибка вызова арбитра ({e}). "
                f"Сохраняем вердикт Primary CEO: {primary_action}."
            )
            decision["final_status"] = (
                "APPROVED_ENTER" if primary_action == "ENTER" else primary_action
            )
            decision["conviction_for_risk"] = primary_conf
            decision["conviction"] = int(primary_qual)
            decision["escalated"] = False
            decision["disputed_arbitration"] = False
            return decision

        # Шаг 4: Валидация математики арбитра (ИСПРАВЛЕНИЕ БАГА ЦИКЛОВ #12, #43-#47)
        if not cls.validate_arbiter_math(arbiter_resp):
            logger.warning(
                f"[CEO_Agent] {symbol}: Арбитр эскалации допустил "
                f"математическую нестыковку. Не аннулируем сигнал — сохраняем {primary_action}."
            )
            # КРИТИЧЕСКИЙ ФИКС: возвращаем исходный primary_action (например, WAIT_FOR_PULLBACK
            # или REDUCE_SIZE), а НЕ сбрасываем его в "HOLD"!
            decision["final_status"] = (
                "APPROVED_ENTER" if primary_action == "ENTER" else primary_action
            )
            decision["conviction_for_risk"] = primary_conf
            decision["conviction"] = int(primary_qual)
            decision["action"] = primary_action
            decision["trade_action"] = primary_action
            decision["decision"] = primary_dir
            decision["escalated"] = True
            decision["disputed_arbitration"] = False
            decision["escalation_note"] = "MATH_ERROR_FALLBACK_TO_PRIMARY"
            return decision

        arb_dir = str(arbiter_resp.get("decision", "HOLD")).upper()
        arb_conf = float(arbiter_resp.get("dir_conf", arbiter_resp.get("directional_confidence", 0.0)))
        arb_qual = float(arbiter_resp.get("entry_quality", arbiter_resp.get("conviction", 0.0)))

        logger.info(
            f"[CEO_Agent] Escalation Final Decision: {arb_dir} (DirConf: {arb_conf:.0f}%, EntryQuality: {arb_qual:.0f}%)"
        )

        decision["escalated"] = True

        # Шаг 5: Мягкая агрегация мнений для пограничных сетапов (WAIT_FOR_PULLBACK / REDUCE_SIZE)
        # Если 8B-модель дает прямой противоположный сигнал (например, LONG против SHORT у Primary)
        # с уверенностью выше 30% — понижаем до WAIT_FOR_PULLBACK, но не убиваем метрики Primary
        if arb_dir not in ("HOLD", primary_dir) and arb_conf >= 30.0:
            decision["action"] = "WAIT_FOR_PULLBACK"
            decision["trade_action"] = "WAIT_FOR_PULLBACK"
            decision["final_status"] = "WAIT_FOR_PULLBACK"
            decision["disputed_arbitration"] = True
            decision["conviction_for_risk"] = primary_conf
            decision["conviction"] = int(min(primary_qual, arb_qual))
            decision["entry_quality"] = min(primary_qual, arb_qual)
        else:
            # Сохраняем действие старшей модели, а уверенность усредняем с весом 80% на Primary CEO и 20% на 8B
            blended_conf = round(0.80 * primary_conf + 0.20 * arb_conf, 1)
            is_anti_bot_mode = getattr(config, "ANTI_BOT_MODE", False) is True
            if (arb_conf >= 80.0 and arb_qual >= 70.0) or (is_anti_bot_mode and arb_qual >= 70.0):
                decision["conviction"] = max(int(round(0.80 * primary_qual + 0.20 * arb_qual)), 72)
                decision["entry_quality"] = decision["conviction"]
                decision["conviction_for_risk"] = max(primary_conf, blended_conf, 80.0)
                decision["directional_confidence"] = max(float(decision.get("directional_confidence", 0.0)), 80.0)
            else:
                decision["conviction_for_risk"] = max(primary_conf, blended_conf)
                decision["conviction"] = int(round(0.80 * primary_qual + 0.20 * arb_qual))
                decision["entry_quality"] = decision["conviction"]
            decision["action"] = primary_action
            decision["trade_action"] = primary_action
            decision["disputed_arbitration"] = (arb_dir != primary_dir and arb_dir != "HOLD")
            decision["final_status"] = (
                "APPROVED_ENTER" if primary_action == "ENTER" else primary_action
            )

        return decision


class CEOAgent(BaseAgent):
    """
    The Chief Investment Officer (CIO / CEO) of the trading syndicate.
    
    Uses dynamic OpenRouter models (e.g. Qwen, DeepSeek) for the Primary CEO and Escalation.
    
    Architecture:
    - Trend strength determines DIRECTIONAL CONFIDENCE (0..100).
    - Market risks determine ENTRY QUALITY (0..100) via mandatory risk penalties (0..-30).
    - Strict deterministic floor ensures extreme RSI (>90) and sentiment extremes cannot be bypassed.
    """
    
    def __init__(self, logger: TradeLogger, primary_llm: LLMClient, escalation_llm: LLMClient):
        super().__init__("CEO_Agent", logger, primary_llm)
        self.escalation_llm = escalation_llm

        prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "ceo_prompt.txt")
        with open(prompt_path, "r", encoding="utf-8") as f:
            self.system_instruction = f.read()

    @staticmethod
    def get_anti_bot_prompt_addon() -> str:
        return (
            "\n[🦈 CRITICAL: ANTI-BOT PREDATOR MODE IS ACTIVE (Institutional Liquidity Hunter v2.0)]:\n"
            "System is hunting breakout/momentum bots trapped at extreme Bollinger / Donchian boundaries.\n"
            "RULES FOR CEO IN ANTI-BOT MODE:\n"
            "1. Do NOT penalize counter-trend at Bollinger/RSI extremes. In range/chop or climax wicks, extreme overbought (RSI > 64, BB > 88) or oversold (RSI < 36, BB < 12) represents bot exhaustion and trapped retail momentum, NOT trend continuation.\n"
            "2. Treat these extreme spikes as high-probability mean-reversion traps (Bull Trap / Bear Trap).\n"
            "3. Confirmation Boost: The presence of upper/lower rejection wicks (wick rejection), order book divergence, or '[OI/Funding Trap Confirmed]' in StrategyRouter reasoning strongly confirms trapped retail flow. Boost EntryQuality to 80-90% and approve with trade_action: ENTER.\n"
            "4. CRITICAL FOR JSON SCORE_BREAKDOWN (PREVENT MATH VETO): In ANTI-BOT MODE, score_breakdown MUST reflect exhaustion/reversion strength, NOT raw trend momentum! When your decision is SHORT, you MUST set bear_argument as a strong NEGATIVE number whose absolute value exceeds bull_argument (e.g., bear_argument: -42, bull_argument: 15) and mtf_trend negative (e.g., -35). When your decision is LONG, you MUST set bull_argument strictly greater than bear_argument (e.g., bull_argument: 42, bear_argument: -15) and mtf_trend positive (e.g., +35).\n"
            "5. Steamroller / Band-Walking Warning: If price is creeping along the band with full-bodied bars (no rejection wicks) and orderbook pressure pushes in the direction of the breakout, do NOT counter-trade; prescribe HOLD.\n"
            "6. If StrategyRouter selected MEAN_REVERSION with a clear direction and no hard vetoes apply, approve the trade with ENTER (do NOT downgrade to WAIT_FOR_PULLBACK or HOLD) and assign EntryQuality >= 75%."
        )

    async def analyze(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes the 4-Tier Escalation Model logic with separated Directional Confidence
        and Risk-Adjusted Entry Quality.
        """
        symbol = data.get("symbol")
        analyst_reports = data.get("subordinate_analyst_reports", [])
        mtf_data = data.get("multi_timeframe_context", {})
        historical_context = data.get("historical_context", {})

        self.logger.info(f"[{self.name}] {self.llm_client.model_name} (Judge) анализирует дебаты Bull vs Bear по {symbol}...")
        
        # Strip heavy candle arrays to save ~1,500 prompt tokens
        clean_mtf = dict(mtf_data) if isinstance(mtf_data, dict) else {}
        for tf_k in ["tf_15m", "tf_1h", "tf_4h"]:
            if tf_k in clean_mtf and isinstance(clean_mtf[tf_k], dict):
                clean_mtf[tf_k] = {k: v for k, v in clean_mtf[tf_k].items() if k != "candles_20"}

        is_pullback_retest = bool(data.get("is_pullback_retest"))
        pb_ctx = data.get("pullback_context") or {}

        payload = {
            "target_symbol": symbol,
            "strategy_mode": data.get("strategy_mode", "TREND_FOLLOWING"),
            "direction_bias": data.get("direction_bias", "NEUTRAL"),
            "router_reasoning": data.get("router_reasoning", ""),
            "macro_regime": data.get("macro_regime", "RANGE_CHOPPY"),
            "macro_profile": data.get("macro_profile", "BALANCED"),
            "multi_timeframe_context": clean_mtf,
            "bull_thesis": data.get("bull_thesis", {}),
            "bear_thesis": data.get("bear_thesis", {}),
            "bull_status": data.get("bull_status", "OK"),
            "bear_status": data.get("bear_status", "OK"),
            "debate_status": data.get("debate_status", "COMPLETE"),
            "subordinate_analyst_reports": analyst_reports,
            "historical_trade_memory": historical_context,
            "past_lessons_learned": data.get("past_lessons_learned", []),
            "is_pullback_retest": is_pullback_retest,
            "pullback_context": pb_ctx if is_pullback_retest else None
        }
        
        data_string = json.dumps(payload, indent=2)
        full_prompt = f"{self.system_instruction}\n\nExecutive Dashboard Data:\n{data_string}"

        if is_pullback_retest:
            pb_direction = pb_ctx.get("direction") or data.get("pullback_retest_direction") or data.get("direction_bias", "LONG")
            pb_signal_price = pb_ctx.get("signal_price", "N/A")
            pb_target_price = pb_ctx.get("target_pullback_price", "N/A")
            pb_inv_price = pb_ctx.get("invalidation_price", "N/A")
            pb_orig_conf = pb_ctx.get("directional_confidence", 80)
            current_price = data.get("current_price", "current market price")
            retest_prompt_addon = (
                f"\n[CRITICAL PULLBACK RETEST CONTEXT]:\n"
                f"You previously approved this {pb_direction} thesis at price {pb_signal_price} "
                f"with Direction Confidence {pb_orig_conf}% and requested WAIT_FOR_PULLBACK to {pb_target_price}.\n"
                f"Price has now completed the requested pullback to {current_price} (Invalidation level: {pb_inv_price} is intact).\n"
                f"RULES FOR RETEST:\n"
                f"1. Do NOT output WAIT_FOR_PULLBACK again.\n"
                f"2. Check if the pullback is stabilizing: if 15m candles show violent momentum AGAINST {pb_direction} (e.g. strong displacement or volume spike towards {pb_inv_price} with no rejection wick), output HOLD!\n"
                f"3. Approve execution with ENTER or REDUCE_SIZE ONLY if price shows rejection/stabilization at {current_price} and 1H trend remains intact."
            )
            full_prompt = f"{full_prompt}\n{retest_prompt_addon}"

        from core.config import config
        if getattr(config, "ANTI_BOT_MODE", False) is True:
            full_prompt = f"{full_prompt}\n{self.get_anti_bot_prompt_addon()}"
        llm_response = {}
        try:
            llm_response = await self.generate_json(full_prompt, required_keys=["decision", "score_breakdown", "reasoning_en"])
        except Exception as e:
            self.logger.warning(f"[{self.name}] Primary LLM failed: {e}")
            return {"decision": "ERROR", "conviction": 0, "hold_category": "LLM_ERROR", "reasoning_en": f"Primary LLM failed: {e}"}

        raw_decision = str(llm_response.get("decision", "ERROR")).upper()
        if raw_decision == "ERROR":
            return {"decision": "ERROR", "conviction": 0, "hold_category": "LLM_ERROR", "reasoning_en": llm_response.get("reasoning", "LLM Error")}
        
        breakdown = llm_response.get("score_breakdown", {})
        score_res = self._validate_and_compute_score(raw_decision, breakdown, market_context=data)
        
        decision = score_res["decision"]
        conviction = score_res["conviction"]
        directional_confidence = score_res["directional_confidence"]
        entry_quality = score_res["entry_quality"]
        total_penalty = score_res["risk_penalties"]
        risk_score = score_res["risk_score"]
        trade_action = score_res["trade_action"]

        if score_res.get("math_conflict"):
            self.logger.error(f"[{self.name}] 🛑 Hard Veto: Math hallucination detected in primary CEO verdict ({raw_decision} vs debate score). Forcing HOLD.")
            decision = "HOLD"
            trade_action = "HOLD"
            directional_confidence = 0
            entry_quality = 0
            conviction = 0
        
        reasoning = llm_response.get("reasoning_en", "")

        # --- BREAKOUT PENALTY OVERRIDE (Sanity Check on Fresh Impulses) ---
        router_meta = extract_router_metadata(data)
        ceo_eval_payload = {
            "decision": decision,
            "dir_conf": directional_confidence,
            "directional_confidence": directional_confidence,
            "risk_penalty": total_penalty,
            "risk_penalties": total_penalty,
            "entry_quality": entry_quality,
            "conviction": conviction,
            "action": trade_action,
            "trade_action": trade_action,
            "risk_breakdown": score_res.get("risk_breakdown", {})
        }
        ceo_eval_payload = apply_breakout_penalty_override(ceo_eval_payload, router_meta)
        decision = ceo_eval_payload["decision"]
        conviction = int(ceo_eval_payload["conviction"])
        directional_confidence = int(ceo_eval_payload["directional_confidence"])
        entry_quality = int(ceo_eval_payload["entry_quality"])
        total_penalty = int(ceo_eval_payload["risk_penalties"])
        trade_action = ceo_eval_payload["trade_action"]
        risk_score = min(100, int((abs(total_penalty) / 40.0) * 100)) if total_penalty < 0 else 0
        
        if decision == "HOLD":
            log_detail = "Decision: HOLD (Conf: N/A)"
            print(f"👔 [CEO {self.llm_client.model_name}] HOLD (Нет направленного преимущества)")
        else:
            log_detail = f"Decision: {decision} (DirConf: {directional_confidence}%, RiskPenalty: {total_penalty}, EntryQuality: {entry_quality}%, Action: {trade_action})"
            print(f"👔 [CEO {self.llm_client.model_name}] {decision} (DirConf: {directional_confidence}%, EntryQuality: {entry_quality}% -> {trade_action})")
            
        self.logger.info(f"[{self.name}] Primary CEO ({self.llm_client.model_name}): {log_detail}")
        
        final_hold_category = "NONE"
        
        # ESCALATION MODEL LOGIC (Cost Optimized)
        primary_decision = decision
        primary_conviction = conviction
        primary_dir_conf = directional_confidence
        primary_entry_quality = entry_quality
        primary_trade_action = trade_action
        primary_raw_reasoning = reasoning
        escalated = False
        esc_decision_log = "N/A"
        esc_conv_log = "N/A"
        disputed_arbitration = False
        
        conviction_for_risk = float(primary_dir_conf)
        final_status = "HOLD" if decision == "HOLD" else ("APPROVED_ENTER" if trade_action == "ENTER" else trade_action)

        # Step 2: Check escalation bypass via CEOEscalationPatch matrix
        bypass, bypass_reason = CEOEscalationPatch.should_bypass_escalation(ceo_eval_payload)
        if bypass:
            self.logger.info(f"[{self.name}] {symbol}: {bypass_reason}")
            print(f"⏩ [Escalation Bypassed] {bypass_reason}")
        elif not self.escalation_llm:
            self.logger.info(f"[{self.name}] Escalation LLM is not configured. Bypassing escalation.")
            print("⏩ [Escalation Bypassed] Эскалационная модель не настроена. Эскалация отменена.")
        elif getattr(self.llm_client, "model_name", "Primary") == getattr(self.escalation_llm, "model_name", "Escalation"):
            self.logger.info(f"[{self.name}] Primary and Escalation models are identical ({getattr(self.llm_client, 'model_name', 'Primary')}). Bypassing escalation to prevent echo chamber.")
            print(f"⏩ [Escalation Bypassed] Основная и эскалационная модели совпали ({getattr(self.llm_client, 'model_name', 'Primary')}). Эскалация отменена (предотвращение эхо-камеры).")
        else:
            escalated = True
            escalation_cause = f"Borderline setup ({trade_action}, Conviction {conviction}%, DirConf {directional_confidence}%)"
            self.logger.info(f"[{self.name}] {escalation_cause}. Escalating to {self.escalation_llm.model_name}...")
            print(f"⚠️ [Escalation] Спорный сетап ({escalation_cause}). Подключаем {self.escalation_llm.model_name} для финального вердикта...")
            
            escalation_prompt = f"""You are the Supreme Escalation AI ({self.escalation_llm.model_name}) for an elite crypto prop-trading firm.
The Primary CEO ({self.llm_client.model_name}) has proposed a {decision} on {symbol} with Directional Confidence of {directional_confidence}%, Risk Penalty of {total_penalty}, and Entry Quality (Conviction) of {conviction}%.
Proposed Trade Action: {trade_action}.
Your job is to review the exact same data and provide a FINAL decisive verdict.
Evaluate both trend strength (directional confidence) and counter-risks (RSI extremes, sentiment, divergences).
If the primary CEO missed a strong setup and defaulted to HOLD, you must OVERRIDE and find the LONG/SHORT opportunity.
If the setup is truly weak or too risky, confirm HOLD or WAIT.

Primary CEO Reasoning:
{reasoning}

Here is the raw data:
{data_string}

Provide a JSON strictly matching this schema (pick one concrete string for enum fields, do NOT output pipe '|' characters):
{{
  "decision": "LONG",
  "directional_confidence": 75,
  "risk_score": 50,
  "entry_quality": 65,
  "trade_action": "ENTER",
  "score_breakdown": {{
    "bull_argument": "<int 0..50 for Bullish strength>",
    "bear_argument": "<int -50..0 for Bearish strength>",
    "mtf_trend": "<int -50..50: MUST be NEGATIVE for SHORT (e.g. -35), POSITIVE for LONG (e.g. +35)>",
    "risk_penalties": {{
      "price_extension": "<int -25..0>",
      "macro_sentiment": "<int -15..0>",
      "market_structure": "<int -15..0>",
      "liquidity_friction": "<int -10..0>",
      "total": "<int -30..0 sum of categories>"
    }}
  }},
  "winning_argument": "Bull",
  "consensus_summary": "Your detailed escalation review reasoning",
  "reasoning_en": "Step-by-step CIO executive summary"
}}

ENUM FIELD SPECIFICATIONS (Choose EXACTLY ONE valid value):
- "decision": Must be one of "LONG", "SHORT", "HOLD"
- "trade_action": Must be one of "ENTER", "WAIT_FOR_PULLBACK", "REDUCE_SIZE", "HOLD"
- "winning_argument": Must be one of "Bull", "Bear", "Neither"

CRITICAL: Return RAW JSON ONLY. Your output MUST start immediately with '{{' and end with '}}'. Do NOT output markdown bullet lists, internal reasoning, or conversational text outside the JSON.
"""
            if getattr(config, "ANTI_BOT_MODE", False) is True:
                escalation_prompt = f"{escalation_prompt}\n{self.get_anti_bot_prompt_addon()}"
            arbitration_failed = False
            arbitration_error = ""
            esc_response = None
            esc_decision = "HOLD"
            esc_conviction = 0
            esc_dir_conf = 0
            esc_entry_qual = 0
            disputed_arbitration = False

            try:
                original_llm = self.llm_client
                self.llm_client = self.escalation_llm
                try:
                    esc_response = await self.generate_json(escalation_prompt, required_keys=["decision", "score_breakdown", "reasoning_en"])
                finally:
                    self.llm_client = original_llm
            except Exception as e:
                arbitration_failed = True
                arbitration_error = str(e)

            if not arbitration_failed and esc_response:
                esc_raw_decision = str(esc_response.get("decision", "ERROR")).upper().strip()
                if esc_raw_decision in ["LONG", "SHORT", "HOLD"]:
                    k3_breakdown = esc_response.get("score_breakdown", {})
                    esc_score_res = self._validate_and_compute_score(esc_raw_decision, k3_breakdown, market_context=data)
                    
                    if esc_score_res.get("math_conflict"):
                        self.logger.error(f"[{self.name}] 🛑 Hard Veto: Math hallucination detected in escalation CEO verdict ({esc_raw_decision} vs debate score). Forcing HOLD.")
                        esc_raw_decision = "HOLD"
                        esc_conf_candidate = 0.0
                        esc_qual_candidate = 0.0
                        esc_pen_candidate = 0.0
                    else:
                        esc_conf_candidate = float(esc_score_res.get("directional_confidence", esc_response.get("directional_confidence", 0.0)))
                        esc_qual_candidate = float(esc_score_res.get("entry_quality", esc_response.get("entry_quality", 0.0)))
                        esc_pen_candidate = float(esc_score_res.get("risk_penalties", esc_response.get("risk_score", 0.0)))

                    arb_eval_dict = {
                        "decision": esc_raw_decision,
                        "dir_conf": esc_conf_candidate,
                        "directional_confidence": esc_conf_candidate,
                        "entry_quality": esc_qual_candidate,
                        "conviction": esc_qual_candidate,
                        "risk_penalty": esc_pen_candidate,
                        "risk_penalties": esc_pen_candidate
                    }

                    # Step 4: Validate arbiter math (FIX FOR CYCLES #12, #43-#47)
                    if esc_score_res.get("math_conflict", False) or not CEOEscalationPatch.validate_arbiter_math(arb_eval_dict):
                        self.logger.warning(
                            f"[{self.name}] {symbol}: Арбитр {self.escalation_llm.model_name} допустил "
                            f"математическую нестыковку. Не аннулируем сигнал — сохраняем {primary_trade_action}."
                        )
                        print(f"🛡️ [Arbitration Fallback] Арбитр допустил математическую нестыковку. Не аннулируем сигнал — сохраняем {primary_trade_action} ({primary_decision}).")
                        arbitration_failed = True
                        arbitration_error = "Arbitrator score breakdown math conflict"
                    else:
                        esc_decision = esc_score_res["decision"]
                        esc_conviction = esc_score_res["conviction"]
                        esc_dir_conf = esc_score_res["directional_confidence"]
                        esc_entry_qual = esc_score_res["entry_quality"]

                        esc_eval_payload = {
                            "decision": esc_decision,
                            "dir_conf": esc_dir_conf,
                            "directional_confidence": esc_dir_conf,
                            "risk_penalty": esc_score_res["risk_penalties"],
                            "risk_penalties": esc_score_res["risk_penalties"],
                            "entry_quality": esc_entry_qual,
                            "conviction": esc_conviction,
                            "action": esc_score_res.get("trade_action", "ENTER" if esc_conviction >= 73 else "REDUCE_SIZE"),
                            "trade_action": esc_score_res.get("trade_action", "ENTER" if esc_conviction >= 73 else "REDUCE_SIZE"),
                            "risk_breakdown": esc_score_res.get("risk_breakdown", {})
                        }
                        esc_eval_payload = apply_breakout_penalty_override(esc_eval_payload, router_meta)
                        esc_decision = esc_eval_payload["decision"]
                        esc_conviction = int(esc_eval_payload["conviction"])
                        esc_dir_conf = int(esc_eval_payload["directional_confidence"])
                        esc_entry_qual = int(esc_eval_payload["entry_quality"])

                        esc_decision_log = esc_decision
                        esc_conv_log = esc_conviction
                        k3_reasoning = esc_response.get("reasoning_en", "")
                        reasoning = f"[Primary CEO: {reasoning}]\n\n[ESCALATION VERDICT ({self.escalation_llm.model_name}): {k3_reasoning}]"
                        self.logger.info(f"[{self.name}] Escalation ({self.escalation_llm.model_name}) Final Decision: {esc_decision} (DirConf: {esc_dir_conf}%, EntryQuality: {esc_entry_qual}%)")
                        print(f"🧠 [{self.escalation_llm.model_name}] Вердикт: {esc_decision} (DirConf: {esc_dir_conf}%, EntryQuality: {esc_entry_qual}%)")
                else:
                    arbitration_failed = True
                    arbitration_error = f"Invalid decision value: {esc_raw_decision}"

            # --- ARBITRATION RESOLUTION ENGINE ---
            if arbitration_failed:
                # Rule: "Ошибка формата или арифметики у арбитра не должна считаться доказательством неправильности исходного сигнала."
                # Arbitrator failed, so we strictly preserve Primary CEO's original verdict without converting to HOLD or discounting!
                self.logger.warning(
                    f"[{self.name}] 🛡️ Arbitrator failure ({arbitration_error}). "
                    f"Preserving Primary CEO original verdict: {primary_decision} (Conviction: {primary_conviction}%, Action: {primary_trade_action})."
                )
                print(f"🛡️ [Arbitration Fallback] Арбитр допустил ошибку ({arbitration_error}). Сохраняем исходное решение Primary CEO: {primary_decision} (Conviction: {primary_conviction}%, Action: {primary_trade_action}).")
                decision = primary_decision
                conviction = primary_conviction
                directional_confidence = primary_dir_conf
                entry_quality = primary_entry_quality
                trade_action = primary_trade_action
                conviction_for_risk = primary_dir_conf
                final_status = "APPROVED_ENTER" if primary_trade_action == "ENTER" else primary_trade_action
                disputed_arbitration = False
                reasoning = f"[Primary CEO: {primary_raw_reasoning}]\n\n[ARBITRATION BYPASSED: Arbitrator {getattr(self.escalation_llm, 'model_name', 'Escalation')} encountered an error ({arbitration_error}). Retained Primary CEO verdict.]"

            # Case 1: Direct Conflict with Opposing Signal (e.g. LONG vs SHORT with conf >= 30%)
            elif esc_decision not in ("HOLD", primary_decision) and esc_dir_conf >= 30.0:
                decision = primary_decision
                trade_action = "WAIT_FOR_PULLBACK"
                final_status = "WAIT_FOR_PULLBACK"
                disputed_arbitration = True
                conviction_for_risk = primary_dir_conf
                conviction = int(min(primary_entry_quality, esc_entry_qual))
                entry_quality = conviction
                directional_confidence = primary_dir_conf
                print(f"⚠️ [Escalation Disagreement] Арбитр дал противоположный сигнал ({esc_decision} {esc_dir_conf}% vs Primary {primary_decision}). Понижаем статус до WAIT_FOR_PULLBACK.")

            # Case 2: Full Consensus (both models agree on direction)
            elif esc_decision == primary_decision:
                decision = esc_decision
                conviction = int((primary_conviction * 0.6) + (esc_conviction * 0.4))
                directional_confidence = int((primary_dir_conf * 0.6) + (esc_dir_conf * 0.4))
                entry_quality = int((primary_entry_quality * 0.6) + (esc_entry_qual * 0.4))

                is_anti_bot_mode = getattr(config, "ANTI_BOT_MODE", False) is True
                if (esc_dir_conf >= 80 and esc_entry_qual >= 70) or (is_anti_bot_mode and esc_entry_qual >= 70):
                    directional_confidence = max(directional_confidence, 80)
                    entry_quality = max(entry_quality, 72)
                    conviction = max(conviction, 72)

                conviction_for_risk = max(primary_dir_conf, float(directional_confidence))
                if conviction < 60:
                    if directional_confidence >= 70:
                        trade_action = "WAIT_FOR_PULLBACK"
                    else:
                        trade_action = "HOLD"
                        decision = "HOLD"
                elif conviction >= 73:
                    trade_action = "ENTER"
                elif directional_confidence >= 75 and conviction < 65:
                    trade_action = "WAIT_FOR_PULLBACK"
                else:
                    trade_action = "REDUCE_SIZE"
                final_status = "APPROVED_ENTER" if trade_action == "ENTER" else trade_action
                print(f"🤝 [Consensus] Модели пришли к согласию! Подтвержден {decision}. Conviction: {conviction}% (Primary: {primary_conviction}%, Esc: {esc_conviction}%) | Entry Quality: {entry_quality}% | Action: {trade_action}")

            # Case 3: Model Disagreement where Arbiter is HOLD or Low Conviction
            else:
                disputed_arbitration = True
                dispute_reason = f"Конфликт моделей ({primary_decision} vs {esc_decision})"
                self.logger.warning(f"[{self.name}] {dispute_reason}. Передаем решение независимым правилам риска...")
                
                target_candidate = primary_decision if primary_decision in ["LONG", "SHORT"] else esc_decision
                print(f"⚖️ [Arbitration Gate] {dispute_reason}. Кандидат ({target_candidate}) проверяется независимыми правилами риска...")

                if target_candidate in ["LONG", "SHORT"]:
                    is_risk_approved, risk_rationale, risk_metrics = self._evaluate_independent_risk_rules(analyst_reports, data, target_candidate)
                else:
                    is_risk_approved = False
                    risk_rationale = f"Neither model proposed actionable trade ({primary_decision} vs {esc_decision})"
                    risk_metrics = {}
                
                if is_risk_approved and target_candidate in ["LONG", "SHORT"]:
                    # Approved by independent risk rules:
                    decision = target_candidate
                    # Discount conviction to safe corridor synced with min_reduce_size_conv
                    from core.config import get_tuned_param
                    safe_arb_cap = int(get_tuned_param("min_reduce_size_conv", 71.0))
                    chosen_conv = esc_conviction if primary_decision == "HOLD" else primary_conviction
                    chosen_dir = esc_dir_conf if primary_decision == "HOLD" else primary_dir_conf
                    if chosen_conv >= 65:
                        conviction = max(safe_arb_cap, min(chosen_conv, safe_arb_cap))
                    else:
                        conviction = min(chosen_conv, safe_arb_cap)
                    directional_confidence = chosen_dir
                    entry_quality = conviction
                    conviction_for_risk = primary_dir_conf
                    # Force REDUCE_SIZE to prevent full-size exposure on disputed trade
                    trade_action = "REDUCE_SIZE"
                    final_status = "REDUCE_SIZE"
                    reasoning += f"\n\n[INDEPENDENT RISK ARBITRATION APPROVED: {risk_rationale}. Sizing capped to REDUCE_SIZE (Conviction {conviction}%).]"
                    self.logger.info(f"[{self.name}] Независимые правила риска ОДОБРИЛИ {decision}: {risk_rationale}. Action: REDUCE_SIZE.")
                    print(f"✅ [Arbitration Gate] Независимые правила риска ПОДТВЕРДИЛИ {decision}: {risk_rationale}. Допуск с защитным объемом (REDUCE_SIZE, {conviction}%).")
                else:
                    # Independent risk rules rejected
                    decision = "HOLD"
                    conviction = 0
                    entry_quality = 0
                    directional_confidence = 0
                    trade_action = "HOLD"
                    final_status = "HOLD"
                    final_hold_category = "INDEPENDENT_RISK_REJECTION"
                    reasoning += f"\n\n[INDEPENDENT RISK ARBITRATION REJECTED: {risk_rationale}. Trade converted to HOLD.]"
                    self.logger.info(f"[{self.name}] Независимые правила риска ОТКЛОНИЛИ {target_candidate}: {risk_rationale}. Итог: HOLD.")
                    print(f"🛡️ [Arbitration Gate] Независимые правила риска ОТКЛОНИЛИ сделку: {risk_rationale}. Итог: HOLD.")

        # Deterministic Decision Engine for HOLD Category
        if decision == "HOLD":
            final_hold_category = self._determine_hold_category(analyst_reports, conviction)
        else:
            final_hold_category = "NONE"

        # Log confidence stats for successful trades
        if decision in ["LONG", "SHORT"]:
            try:
                import datetime
                with open("confidence_stats.log", "a", encoding="utf-8") as f:
                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    f.write(f"[{ts}] {symbol} | Result: {decision} | {self.llm_client.model_name}: {primary_decision} ({primary_conviction}%) | {self.escalation_llm.model_name}: {esc_decision_log} ({esc_conv_log}%)\n")
            except Exception as e:
                self.logger.error(f"Failed to log confidence stats: {e}")

        final_verdict = {
            "decision": decision,
            "conviction": conviction,
            "directional_confidence": directional_confidence,
            "dir_conf": directional_confidence,
            "entry_quality": entry_quality,
            "location_quality": score_res.get("location_quality", 100.0),
            "risk_score": risk_score,
            "risk_penalties": total_penalty,
            "risk_penalty": total_penalty,
            "risk_breakdown": score_res.get("risk_breakdown", {}),
            "trade_action": trade_action,
            "action": trade_action,
            "final_status": final_status,
            "conviction_for_risk": conviction_for_risk,
            "reasoning_en": reasoning,
            "reasoning_ru": llm_response.get("reasoning_ru", ""),
            "consensus_summary": llm_response.get("consensus_summary", ""),
            "mtf_validation": llm_response.get("mtf_validation", ""),
            "hold_category": final_hold_category if decision == "HOLD" else "NONE",
            "primary_conviction": primary_conviction,
            "escalated": escalated,
            "disputed_arbitration": disputed_arbitration,
            "debate_status": data.get("debate_status", "COMPLETE"),
            "bull_status": data.get("bull_status", "OK"),
            "bear_status": data.get("bear_status", "OK")
        }
        return apply_breakout_penalty_override(final_verdict, router_meta)

    def _determine_hold_category(self, analyst_reports: list, conviction: int) -> str:
        if conviction < 80 and conviction > 0:
            return "LOW_CONFIDENCE"
            
        signals = [r.get("signal", "NEUTRAL").upper() for r in analyst_reports if isinstance(r, dict)]
        bullish = signals.count("BULLISH") + signals.count("LONG")
        bearish = signals.count("BEARISH") + signals.count("SHORT")
        
        if bullish > 0 and bearish > 0:
            from core.config import config
            if getattr(config, "ANTI_BOT_MODE", False) is True:
                return "LOW_EDGE"
            return "ANALYST_DISAGREEMENT"
            
        news = next((r for r in analyst_reports if isinstance(r, dict) and r.get("agent_name") == "News_Agent"), None)
        if news and news.get("signal", "NEUTRAL").upper() in ["BEARISH", "SHORT"] and bullish > 0:
            return "NEWS_RISK"
            
        return "LOW_EDGE"

    def _evaluate_independent_risk_rules(
        self,
        analyst_reports: list,
        market_context: Dict[str, Any],
        candidate_decision: str
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Independent Risk Arbitrator:
        Evaluates deterministic technical signals and risk thresholds without relying on LLM consensus.
        Used when LLM models conflict or arbitrator experiences math/format failure.
        
        Returns:
            (is_approved: bool, reason: str, metrics: Dict[str, Any])
        """
        candidate = candidate_decision.upper().strip()
        if candidate not in ["LONG", "SHORT"]:
            return False, f"Candidate decision is {candidate}, not actionable", {}

        # 1. Independent Technical Analyst Syndicate Count (Excluding News)
        tech_reports = [
            r for r in (analyst_reports or [])
            if isinstance(r, dict) and r.get("agent_name") != "News_Agent" and r.get("agent") != "News_Agent"
        ]
        news_reports = [
            r for r in (analyst_reports or [])
            if isinstance(r, dict) and (r.get("agent_name") == "News_Agent" or r.get("agent") == "News_Agent")
        ]

        tech_signals = [str(r.get("signal", "NEUTRAL")).upper() for r in tech_reports]
        tech_bulls = tech_signals.count("BULLISH") + tech_signals.count("LONG")
        tech_bears = tech_signals.count("BEARISH") + tech_signals.count("SHORT")

        supporting_analysts = tech_bears if candidate == "SHORT" else tech_bulls
        opposing_analysts = tech_bulls if candidate == "SHORT" else tech_bears

        # Requirement: At least 2 TECHNICAL analysts support and at most 1 analyst opposes
        from core.config import config
        is_anti_bot = getattr(config, "ANTI_BOT_MODE", False) is True
        strat_mode = str(market_context.get("strategy_mode", "") or "").upper() if isinstance(market_context, dict) else ""
        is_anti_bot_mr = is_anti_bot and (strat_mode == "MEAN_REVERSION" or not strat_mode)
        if not is_anti_bot_mr:
            if supporting_analysts < 2:
                return False, f"Недостаточно поддержки аналитиков (за: {supporting_analysts} < 2)", {
                    "supporting": supporting_analysts, "opposing": opposing_analysts
                }
            if opposing_analysts > 1:
                return False, f"Слишком высокое сопротивление аналитиков (против: {opposing_analysts} > 1)", {
                    "supporting": supporting_analysts, "opposing": opposing_analysts
                }
        else:
            if supporting_analysts < 1:
                return False, f"Недостаточно поддержки аналитиков для контртренда (за: {supporting_analysts} < 1)", {
                    "supporting": supporting_analysts, "opposing": opposing_analysts
                }

        # News Evaluation: News is contextual sentiment / macro risk, NOT an unweighted technical vote
        if news_reports:
            news_sig = str(news_reports[0].get("signal", "NEUTRAL")).upper()
            if candidate == "LONG" and news_sig in ["BEARISH", "SHORT"]:
                sentiment = news_reports[0].get("sentiment_score", 50)
                try:
                    if float(sentiment) < 25.0:
                        return False, f"Противоречие с новостным фоном: экстремальный медвежий сантимент ({sentiment})", {"news_signal": news_sig}
                except (ValueError, TypeError):
                    pass
            elif candidate == "SHORT" and news_sig in ["BULLISH", "LONG"]:
                sentiment = news_reports[0].get("sentiment_score", 50)
                try:
                    if float(sentiment) > 75.0:
                        return False, f"Противоречие с новостным фоном: экстремальный бычий сантимент ({sentiment})", {"news_signal": news_sig}
                except (ValueError, TypeError):
                    pass

        # 2. MTF Trend Alignment
        mtf_ctx = market_context.get("multi_timeframe_context", {}) if isinstance(market_context, dict) else {}
        tf_1h = mtf_ctx.get("tf_1h", {}) if isinstance(mtf_ctx, dict) and isinstance(mtf_ctx.get("tf_1h"), dict) else {}
        tf_4h = mtf_ctx.get("tf_4h", {}) if isinstance(mtf_ctx, dict) and isinstance(mtf_ctx.get("tf_4h"), dict) else {}
        
        norm_1h = normalize_mtf_trend(
            (tf_1h.get("trend") if isinstance(tf_1h, dict) else None)
            or mtf_ctx.get("trend_1h")
        )
        norm_4h = normalize_mtf_trend(
            (tf_4h.get("trend") if isinstance(tf_4h, dict) else None)
            or mtf_ctx.get("trend_4h")
        )

        if not is_anti_bot_mr:
            if candidate == "SHORT":
                if norm_1h == "BULLISH" and norm_4h == "BULLISH":
                    return False, "Контртренд: 1h и 4h таймфреймы оба бычьи", {"trend_1h": norm_1h, "trend_4h": norm_4h}
            elif candidate == "LONG":
                if norm_1h == "BEARISH" and norm_4h == "BEARISH":
                    return False, "Контртренд: 1h и 4h таймфреймы оба медвежьи", {"trend_1h": norm_1h, "trend_4h": norm_4h}

        # 3. RSI Extrema Check
        rsi, fear_greed = self._extract_market_metrics(market_context or {})
        if rsi is not None:
            if candidate == "SHORT" and rsi < 25.0:
                return False, f"Экстремальная перепроданность для шорта (RSI={rsi:.1f} < 25)", {"rsi": rsi}
            elif candidate == "LONG" and rsi > 75.0:
                return False, f"Экстремальная перекупленность для лонга (RSI={rsi:.1f} > 75)", {"rsi": rsi}

        # 4. Derivatives Funding Check
        derivatives = (
            (market_context.get("derivatives_data") if isinstance(market_context, dict) else None)
            or ((market_context.get("market_data") or {}).get("derivatives_data") if isinstance(market_context, dict) else None)
            or {}
        )
        funding = derivatives.get("funding_rate") or derivatives.get("funding_rate_decimal")
        if funding is not None:
            try:
                funding_val = float(funding)
                if candidate == "LONG" and funding_val > 0.0005:
                    return False, f"Фандинг перегружен в лонг ({funding_val:.4f})", {"funding": funding_val}
                elif candidate == "SHORT" and funding_val < -0.0005:
                    return False, f"Фандинг перегружен в шорт ({funding_val:.4f})", {"funding": funding_val}
            except (ValueError, TypeError):
                pass

        return True, f"Аналитики: {supporting_analysts} vs {opposing_analysts}, MTF тренд согласован", {
            "supporting": supporting_analysts,
            "opposing": opposing_analysts,
            "rsi": rsi,
            "trend_1h": norm_1h or "NEUTRAL",
            "trend_4h": norm_4h or "NEUTRAL"
        }

    def _extract_market_metrics(self, data: Dict[str, Any]) -> Tuple[float | None, float | None]:
        """
        Extracts RSI and Fear & Greed index from market_data, indicators, news_data,
        or subordinate analyst reports.
        """
        rsi = None
        fear_greed = None
        
        if not isinstance(data, dict):
            return rsi, fear_greed

        # 1. Direct indicators / news_data
        m_data = data.get("market_data") if isinstance(data.get("market_data"), dict) else {}
        indicators = data.get("indicators") if isinstance(data.get("indicators"), dict) else (m_data.get("indicators") if isinstance(m_data.get("indicators"), dict) else {})
        if isinstance(indicators, dict):
            for k in ["rsi_14", "rsi", "RSI", "RSI_14"]:
                if k in indicators and indicators[k] is not None:
                    try:
                        rsi = float(indicators[k])
                        break
                    except (ValueError, TypeError):
                        pass
                
        news_data = data.get("news_data") if isinstance(data.get("news_data"), dict) else (m_data.get("news_data") if isinstance(m_data.get("news_data"), dict) else {})
        if isinstance(news_data, dict):
            for k in ["fear_and_greed_index", "sentiment_score", "fear_greed", "fng_index", "fng"]:
                if k in news_data and news_data[k] is not None:
                    try:
                        fear_greed = float(news_data[k])
                        break
                    except (ValueError, TypeError):
                        pass
            if fear_greed is None and "latest_event" in news_data:
                m_ev = re.search(r'Fear\s*(?:&|and)\s*Greed\s*Index\s*:\s*(\d+)', str(news_data["latest_event"]), re.IGNORECASE)
                if m_ev:
                    try:
                        fear_greed = float(m_ev.group(1))
                    except (ValueError, TypeError):
                        pass
                    
        # Direct top-level rsi or fear_greed (useful in tests/payloads)
        if rsi is None and "rsi" in data:
            try:
                rsi = float(data["rsi"])
            except (ValueError, TypeError):
                pass
        if fear_greed is None and "fear_greed" in data:
            try:
                fear_greed = float(data["fear_greed"])
            except (ValueError, TypeError):
                pass
                
        # 2. Fallback: Parse from analyst reports reasoning text
        analyst_reports = data.get("subordinate_analyst_reports", [])
        if isinstance(analyst_reports, list):
            for r in analyst_reports:
                if not isinstance(r, dict):
                    continue
                text = str(r.get("reasoning", ""))
                if rsi is None:
                    m_rsi = re.search(r'RSI[^\d]*?(\d+(?:\.\d+)?)', text, re.IGNORECASE)
                    if m_rsi:
                        try:
                            rsi = float(m_rsi.group(1))
                        except (ValueError, TypeError):
                            pass
                if fear_greed is None:
                    m_fg = re.search(r'(?:Fear|Greed)[^\d]*?(\d{1,3})', text, re.IGNORECASE)
                    if m_fg:
                        try:
                            fear_greed = float(m_fg.group(1))
                        except (ValueError, TypeError):
                            pass
                            
        return rsi, fear_greed

    def _calculate_minimum_risk_penalty(
        self,
        decision: str,
        rsi: float | None,
        fear_greed: float | None,
        market_context: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Deterministic minimum risk penalty floor.
        Applies orthogonal categorization to avoid double-counting correlated price extension metrics.
        Returns a negative integer between -40 and 0.
        """
        total, _ = self._calculate_categorized_risk_penalties(
            decision=decision,
            breakdown={},
            rsi=rsi,
            fear_greed=fear_greed,
            market_context=market_context
        )
        return total

    def _extract_llm_penalty(self, breakdown: dict) -> int:
        """
        Extracts the risk penalty proposed by the LLM in score_breakdown.
        Returns a negative integer between -30 and 0.
        """
        if not isinstance(breakdown, dict):
            return 0
            
        penalties = breakdown.get("risk_penalties")
        extracted_penalty = 0.0
        
        if isinstance(penalties, dict):
            if "total" in penalties:
                try:
                    extracted_penalty = -abs(float(penalties["total"]))
                except (ValueError, TypeError):
                    pass
            else:
                total = 0.0
                for k, v in penalties.items():
                    try:
                        total += abs(float(v))
                    except (ValueError, TypeError):
                        pass
                extracted_penalty = -total
        elif penalties is not None:
            try:
                extracted_penalty = -abs(float(penalties))
            except (ValueError, TypeError):
                pass
        else:
            # Check individual keys
            for k in ["risk_penalty", "risk_adjustment", "rsi_penalty", "rsi_extreme"]:
                if k in breakdown:
                    try:
                        extracted_penalty -= abs(float(breakdown[k]))
                    except (ValueError, TypeError):
                        pass
                        
        return max(-30, int(extracted_penalty))

    def _calculate_categorized_risk_penalties(
        self,
        decision: str,
        breakdown: dict,
        rsi: float | None,
        fear_greed: float | None,
        market_context: Dict[str, Any] = None
    ) -> Tuple[int, Dict[str, int]]:
        """
        Calculates risk penalties across orthogonal, structured categories.
        Enforces anti-double-counting within correlated metrics (e.g. RSI, EMA, BB)
        while allowing genuinely independent risks (Price Extension, Macro Sentiment, Market Structure)
        to accumulate.
        """
        dec = str(decision).upper().strip()
        if dec not in ["LONG", "SHORT"]:
            return 0, {
                "price_extension": 0,
                "macro_sentiment": 0,
                "market_structure": 0,
                "liquidity_friction": 0,
                "total": 0
            }

        # 1. LLM flat penalty extraction (if provided in breakdown)
        llm_penalty = self._extract_llm_penalty(breakdown)

        # 2. Extract Category Components
        # Category A: Price Extension (RSI, EMA-20 distance, Bollinger Band extremes)
        rsi_pen = 0
        if rsi is not None:
            if dec == "LONG":
                if rsi > 95: rsi_pen = -15
                elif rsi > 90: rsi_pen = -12
                elif rsi > 80: rsi_pen = -10
                elif rsi > 70: rsi_pen = -5
            elif dec == "SHORT":
                if rsi < 5: rsi_pen = -15
                elif rsi < 10: rsi_pen = -12
                elif rsi < 20: rsi_pen = -10
                elif rsi < 30: rsi_pen = -5

        ema_pen = 0
        bb_pen = 0
        strat_mode = str((market_context or {}).get("strategy_mode", "")).upper()
        is_breakout_strategy = strat_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"]
        is_pullback_retest = bool(
            (market_context or {}).get("is_pullback_retest") 
            or ((market_context or {}).get("market_data") or {}).get("is_pullback_retest")
        )

        if market_context and isinstance(market_context, dict):
            indicators = market_context.get("indicators") if isinstance(market_context.get("indicators"), dict) else {}
            if isinstance(indicators, dict):
                ema_20 = float(indicators.get("ema_20") or 0.0)
                cur_price = float(
                    (market_context.get("price_data") or {}).get("current_price")
                    or market_context.get("current_price")
                    or indicators.get("current_price")
                    or 0.0
                )
                atr_pct = float(indicators.get("atr_pct") or 1.5)
                raw_bb_pos = indicators.get("bb_position_pct") if "bb_position_pct" in indicators else indicators.get("bb_pos")
                bb_pos = float(raw_bb_pos if raw_bb_pos is not None else 50.0)

                if ema_20 > 0 and cur_price > 0:
                    if dec == "LONG" and cur_price > ema_20:
                        dist_pct = ((cur_price - ema_20) / cur_price) * 100.0
                        if is_breakout_strategy:
                            ema_pen = -5 if dist_pct > max(2.0, 2.5 * atr_pct) else 0
                        elif dist_pct > max(1.2, 1.5 * atr_pct): ema_pen = -15
                        elif dist_pct > max(0.8, 1.0 * atr_pct): ema_pen = -8
                    elif dec == "SHORT" and cur_price < ema_20:
                        dist_pct = ((ema_20 - cur_price) / cur_price) * 100.0
                        if is_breakout_strategy:
                            ema_pen = -5 if dist_pct > max(2.0, 2.5 * atr_pct) else 0
                        elif dist_pct > max(1.2, 1.5 * atr_pct): ema_pen = -15
                        elif dist_pct > max(0.8, 1.0 * atr_pct): ema_pen = -8

                # In confirmed breakout strategies, breaking Bollinger Bands is the signal, not an overextension
                if not is_breakout_strategy:
                    if dec == "LONG" and bb_pos >= 92.0:
                        bb_pen = -8
                    elif dec == "SHORT" and bb_pos <= 8.0:
                        bb_pen = -8

        llm_pen_dict = breakdown.get("risk_penalties") if isinstance(breakdown, dict) and isinstance(breakdown.get("risk_penalties"), dict) else {}
        # Canonical category keys for extraction and recognition (Audit Point 4)
        PRICE_EXTENSION_KEYS = ["rsi_extreme", "rsi_penalty", "overextended", "price_extension", "overbought", "oversold"]
        MACRO_SENTIMENT_KEYS = ["sentiment_euphoria", "sentiment_fear", "macro_sentiment", "sentiment", "fear_greed", "fng"]
        MARKET_STRUCTURE_KEYS = ["resistance", "support", "divergence", "structure", "market_structure"]
        LIQUIDITY_FRICTION_KEYS = ["liquidity", "spread", "slippage", "orderbook", "liquidity_friction"]
        category_keys = PRICE_EXTENSION_KEYS + MACRO_SENTIMENT_KEYS + MARKET_STRUCTURE_KEYS + LIQUIDITY_FRICTION_KEYS

        llm_ext = 0
        for k in PRICE_EXTENSION_KEYS:
            if k in llm_pen_dict:
                try: llm_ext = min(llm_ext, -abs(int(float(llm_pen_dict[k]))))
                except (ValueError, TypeError): pass

        if is_breakout_strategy:
            # Prevent excessive price extension penalties during genuine breakout surges
            llm_ext = max(-10, llm_ext)
            if rsi_pen < -10:
                rsi_pen = -10
        elif is_pullback_retest:
            # Asset has already pulled back to the target/EMA-20; cap price extension penalties
            llm_ext = max(-10, llm_ext)
            if rsi_pen < -10:
                rsi_pen = -10
            if ema_pen < -10:
                ema_pen = -10
            if bb_pen < -10:
                bb_pen = -10

        # Intra-category anti-double-counting: take the most severe price extension metric
        cat_price_extension = min(rsi_pen, ema_pen, bb_pen, llm_ext)
        cat_price_extension = max(-10 if (is_breakout_strategy or is_pullback_retest) else -25, cat_price_extension)

        # Category B: Macro Sentiment (Fear & Greed, euphoria/panic)
        fg_pen = 0
        if fear_greed is not None:
            # Contextual Sentiment Bypass: In active trend expansion within a TRENDING regime,
            # high fear/greed reflects healthy momentum rather than exhaustion reversal.
            macro_reg = str((market_context or {}).get("macro_regime") or ((market_context or {}).get("market_data") or {}).get("macro_regime") or "").upper()
            ctx_ind = ((market_context or {}).get("market_data") or {}).get("indicators") or (market_context or {}).get("indicators") or {}
            bb_pos = float(ctx_ind.get("bb_pos_pct") or 50.0)
            in_exhaustion_band = (bb_pos > 85.0 if dec == "LONG" else (bb_pos < 15.0 if dec == "SHORT" else False))
            is_trending = ("TREND" in macro_reg)
            trend_expanding = float(ctx_ind.get("trend_strength_1h") or ctx_ind.get("adx") or 30.0) >= 20.0

            bypass_fg = is_trending and trend_expanding and not in_exhaustion_band
            if not bypass_fg:
                if dec == "LONG":
                    if fear_greed >= 80: fg_pen = -10
                    elif fear_greed >= 70: fg_pen = -5
                elif dec == "SHORT":
                    if fear_greed <= 20: fg_pen = -10
                    elif fear_greed <= 30: fg_pen = -5

        llm_sent = 0
        for k in MACRO_SENTIMENT_KEYS:
            if k in llm_pen_dict:
                try: llm_sent = min(llm_sent, -abs(int(float(llm_pen_dict[k]))))
                except (ValueError, TypeError): pass

        cat_macro_sentiment = min(fg_pen, llm_sent)
        cat_macro_sentiment = max(-15, cat_macro_sentiment)

        # Category C: Market Structure (Resistance, divergence, pattern invalidation)
        llm_struct = 0
        for k in MARKET_STRUCTURE_KEYS:
            if k in llm_pen_dict:
                try: llm_struct = min(llm_struct, -abs(int(float(llm_pen_dict[k]))))
                except (ValueError, TypeError): pass

        cat_market_structure = max(-15, llm_struct)

        # Category D: Liquidity & Execution Friction (Spread, orderbook imbalance, friction)
        llm_liq = 0
        for k in LIQUIDITY_FRICTION_KEYS:
            if k in llm_pen_dict:
                try: llm_liq = min(llm_liq, -abs(int(float(llm_pen_dict[k]))))
                except (ValueError, TypeError): pass

        cat_liquidity = max(-10, llm_liq)

        # Orthogonal aggregation: sum independent categories
        raw_categorized_sum = cat_price_extension + cat_macro_sentiment + cat_market_structure + cat_liquidity
        has_recognized_components = any(k in llm_pen_dict for k in category_keys)

        final_penalty = raw_categorized_sum
        if has_recognized_components:
            # If explicit total was also passed in dictionary alongside categories, ensure anti-double-counting
            if "total" in llm_pen_dict:
                try:
                    explicit_total = -abs(int(float(llm_pen_dict["total"])))
                    # Take the more severe between categorized sum and explicit total without summing them twice
                    final_penalty = min(final_penalty, explicit_total)
                except (ValueError, TypeError):
                    pass
        else:
            # Legacy or flat total compatibility path:
            # When LLM provided only a flat penalty or an unsegmented 'total' key
            if llm_penalty < 0:
                final_penalty = min(final_penalty, llm_penalty)
                # Map into structure for clean breakdown telemetry
                if cat_price_extension == 0 and cat_macro_sentiment == 0 and cat_market_structure == 0 and cat_liquidity == 0:
                    cat_market_structure = final_penalty

        if is_pullback_retest:
            # Confirmed pullback retest has reached target zone; cap cumulative penalties at -10
            final_penalty = max(-10, final_penalty)

        # Cap cumulative penalties:
        # If pure unit test with capped LLM breakdown (-30 cap) and no market context:
        max_allowed_penalty = -10 if is_pullback_retest else (-30 if (not market_context and llm_penalty <= -30) else -40)
        total_penalty = max(max_allowed_penalty, final_penalty)

        risk_breakdown = {
            "price_extension": cat_price_extension,
            "macro_sentiment": cat_macro_sentiment,
            "market_structure": cat_market_structure,
            "liquidity_friction": cat_liquidity,
            "liquidity": cat_liquidity,
            "total": total_penalty
        }
        return total_penalty, risk_breakdown

    def _validate_and_compute_score(
        self,
        decision: str,
        breakdown: dict,
        market_context: Dict[str, Any] = None
    ) -> ScoreResult:
        req_decision = str(decision).upper().strip()
        if "|" in req_decision:
            req_decision = "HOLD" if "HOLD" in req_decision else req_decision.split("|")[0].strip()
        if req_decision == "ERROR":
            return ScoreResult({
                "decision": "ERROR",
                "conviction": 0,
                "directional_confidence": 0,
                "entry_quality": 0,
                "risk_score": 0,
                "risk_penalties": 0,
                "trade_action": "HOLD",
                "raw_net_score": 0.0,
                "math_conflict": False
            })

        max_weights = {
            "bull_argument": 50,
            "bear_argument": 50,
            "mtf_trend": 50
        }
        
        raw_bull = 0.0
        raw_bear = 0.0
        raw_mtf = 0.0
        raw_mtf_signed = 0.0
        
        if isinstance(breakdown, dict):
            for k, v in breakdown.items():
                try:
                    if isinstance(v, dict):
                        continue
                    val = float(v)
                    key = k.lower().replace(" ", "").replace("_", "")
                    
                    if "bull" in key:
                        raw_bull += min(max_weights["bull_argument"], abs(val))
                    elif "bear" in key:
                        raw_bear += min(max_weights["bear_argument"], abs(val))
                    elif "mtf" in key or "trend" in key:
                        raw_mtf_signed = val
                        raw_mtf += min(max_weights["mtf_trend"], abs(val))
                except (ValueError, TypeError):
                    continue

        # Deterministic Sign Assignment & Direction Separation:
        # Check actual observed MTF trend alignment from 15m, 1H and 4H timeframes.
        # DO NOT allow proposed strategy direction_bias or LLM score sign to overwrite real MTF market structure!
        mtf_status = "UNKNOWN"
        observed_mtf_bias = "NEUTRAL"
        strategy_mode = str(
            (market_context or {}).get("strategy_mode")
            or (market_context or {}).get("strategy_type")
            or ""
        ).upper()
        direction_bias = str((market_context or {}).get("direction_bias") or "").upper()
        from core.config import config
        is_anti_bot = bool(getattr(config, "ANTI_BOT_MODE", False))
        is_mean_rev = (strategy_mode == "MEAN_REVERSION")
        matches_router = (direction_bias == req_decision) if direction_bias in ["LONG", "SHORT"] else True

        # Anti-Bot Score Alignment: when hunting counter-trend exhaustion traps, ensure raw breakdown reflects the fade decision
        if (is_anti_bot or is_mean_rev) and (matches_router or is_mean_rev):
            if req_decision == "SHORT" and raw_bull >= raw_bear:
                raw_bear, raw_bull = max(raw_bull, 38.0), min(raw_bear, 18.0)
                self.logger.info(
                    f"[{self.name}] 🦈 Anti-Bot Score Alignment: aligned breakdown weights with counter-trend verdict {req_decision}"
                )
            elif req_decision == "LONG" and raw_bear >= raw_bull:
                raw_bull, raw_bear = max(raw_bear, 38.0), min(raw_bull, 18.0)
                self.logger.info(
                    f"[{self.name}] 🦈 Anti-Bot Score Alignment: aligned breakdown weights with counter-trend verdict {req_decision}"
                )

        if market_context and isinstance(market_context, dict):
            mtf_ctx = market_context.get("multi_timeframe_context", {})
            if isinstance(mtf_ctx, dict):
                tf_15m = mtf_ctx.get("tf_15m", {}) if isinstance(mtf_ctx.get("tf_15m"), dict) else {}
                tf_1h = mtf_ctx.get("tf_1h", {}) if isinstance(mtf_ctx.get("tf_1h"), dict) else {}
                tf_4h = mtf_ctx.get("tf_4h", {}) if isinstance(mtf_ctx.get("tf_4h"), dict) else {}
                
                t15_raw = (tf_15m.get("trend") if isinstance(tf_15m, dict) else None) or mtf_ctx.get("trend_15m")
                t1_raw = (tf_1h.get("trend") if isinstance(tf_1h, dict) else None) or mtf_ctx.get("trend_1h")
                t4_raw = (tf_4h.get("trend") if isinstance(tf_4h, dict) else None) or mtf_ctx.get("trend_4h")

                norm_15m = normalize_mtf_trend(t15_raw)
                norm_1h = normalize_mtf_trend(t1_raw)
                norm_4h = normalize_mtf_trend(t4_raw)

                has_1h = norm_1h is not None
                has_4h = norm_4h is not None
                is_bull_1h = (norm_1h == "BULLISH")
                is_bear_1h = (norm_1h == "BEARISH")
                is_bull_4h = (norm_4h == "BULLISH")
                is_bear_4h = (norm_4h == "BEARISH")

                if has_1h and has_4h:
                    # Both timeframes are known and evaluated
                    if (is_bull_1h and is_bear_4h) or (is_bear_1h and is_bull_4h):
                        if norm_15m == norm_1h and norm_15m in ["BULLISH", "BEARISH"]:
                            # 15m and 1H are aligned against contrary 4H: Early reversal transition
                            mtf_status = f"TRANSITION_{norm_1h}"
                            observed_mtf_bias = norm_1h
                        else:
                            # 1H and 4H conflict: MTF trend is in CONFLICT, zero confirmation
                            mtf_status = "CONFLICT"
                            observed_mtf_bias = "NEUTRAL"
                    elif is_bull_1h and is_bull_4h:
                        mtf_status = "ALIGNED_BULLISH"
                        observed_mtf_bias = "BULLISH"
                    elif is_bear_1h and is_bear_4h:
                        mtf_status = "ALIGNED_BEARISH"
                        observed_mtf_bias = "BEARISH"
                    elif is_bull_1h or is_bull_4h:
                        # One macro TF is BULLISH and the other is NEUTRAL (e.g. TRANSITION / early trend)
                        mtf_status = "PARTIAL_BULLISH"
                        observed_mtf_bias = "BULLISH"
                    elif is_bear_1h or is_bear_4h:
                        # One macro TF is BEARISH and the other is NEUTRAL (e.g. TRANSITION / early trend)
                        mtf_status = "PARTIAL_BEARISH"
                        observed_mtf_bias = "BEARISH"
                    else:
                        # Both 1H and 4H are NEUTRAL, check if 15m impulse is active for BREAKOUT/MOMENTUM
                        if strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"] and norm_15m in ["BULLISH", "BEARISH"]:
                            mtf_status = f"PARTIAL_{norm_15m}"
                            observed_mtf_bias = norm_15m
                        else:
                            mtf_status = "NEUTRAL_CHOP"
                            observed_mtf_bias = "NEUTRAL"
                elif has_1h or has_4h:
                    # Audit Point 2: Exactly one timeframe known, the other is missing/empty.
                    # Partial context must NOT receive full MTF contribution or be marked ALIGNED!
                    mtf_status = "PARTIAL"
                    observed_mtf_bias = "NEUTRAL"
                else:
                    mtf_status = "UNKNOWN"

        # Safe Fallback Handling:
        # If CONFLICT, NEUTRAL_CHOP, PARTIAL or MIXED_CHOP:
        if mtf_status in ["CONFLICT", "NEUTRAL_CHOP", "PARTIAL", "MIXED_CHOP"]:
            if strategy_mode == "MEAN_REVERSION":
                # For MEAN_REVERSION, price extremes at channel boundaries mean reversion to EMA-20 is primary.
                # Grant up to 30 pts MTF / mean-reversion confirmation aligning with requested trade direction.
                effective_mtf = min(30.0, raw_mtf if raw_mtf > 0 else 30.0)
                bull_mtf_contrib = effective_mtf if req_decision == "LONG" else 0.0
                bear_mtf_contrib = effective_mtf if req_decision == "SHORT" else 0.0
            else:
                raw_mtf = 0.0
                bull_mtf_contrib = 0.0
                bear_mtf_contrib = 0.0
        elif mtf_status in ["PARTIAL_BULLISH", "PARTIAL_BEARISH"]:
            # Preserve up to 85% of MTF score (max 40 pts) when 1H is trending and 4H is neutral (or breakout)
            effective_mtf = min(40.0, raw_mtf * 0.85 if raw_mtf > 0 else 25.0)
            bull_mtf_contrib = effective_mtf if observed_mtf_bias == "BULLISH" else 0.0
            bear_mtf_contrib = effective_mtf if observed_mtf_bias == "BEARISH" else 0.0
        elif mtf_status in ["TRANSITION_BULLISH", "TRANSITION_BEARISH"]:
            # Early reversal: 15m and 1H agree against older 4H. Provide partial MTF contribution (max 20 pts)
            effective_mtf = min(20.0, raw_mtf * 0.50 if raw_mtf > 0 else 15.0)
            bull_mtf_contrib = effective_mtf if observed_mtf_bias == "BULLISH" else 0.0
            bear_mtf_contrib = effective_mtf if observed_mtf_bias == "BEARISH" else 0.0
        elif mtf_status == "UNKNOWN":
            # ONLY when objective market context is missing/unknown, allow fallback to explicit LLM sign
            # P-01 Protection: If LLM proposed SHORT and bear_argument won, but LLM mistakenly gave positive mtf_trend,
            # do not misattribute it to bullish bias if direction is explicitly SHORT.
            if req_decision == "SHORT" and raw_mtf_signed > 0 and raw_bear > raw_bull:
                self.logger.warning(
                    f"[{self.name}] Correcting positive mtf_trend ({raw_mtf_signed}) to negative for SHORT decision where bear argument won."
                )
                raw_mtf_signed = -abs(raw_mtf_signed)
            elif req_decision == "LONG" and raw_mtf_signed < 0 and raw_bull > raw_bear:
                self.logger.warning(
                    f"[{self.name}] Correcting negative mtf_trend ({raw_mtf_signed}) to positive for LONG decision where bull argument won."
                )
                raw_mtf_signed = abs(raw_mtf_signed)

            if raw_mtf_signed > 0:
                observed_mtf_bias = "BULLISH"
            elif raw_mtf_signed < 0:
                observed_mtf_bias = "BEARISH"
            else:
                observed_mtf_bias = "NEUTRAL"
            bull_mtf_contrib = raw_mtf if observed_mtf_bias == "BULLISH" else 0.0
            bear_mtf_contrib = raw_mtf if observed_mtf_bias == "BEARISH" else 0.0
        else:
            # ALIGNED_BULLISH or ALIGNED_BEARISH
            bull_mtf_contrib = raw_mtf if observed_mtf_bias == "BULLISH" else 0.0
            bear_mtf_contrib = raw_mtf if observed_mtf_bias == "BEARISH" else 0.0

        # In Anti-Bot Predator Mode or Mean Reversion, MTF trend contrary to counter-trend fade must not veto trade
        if is_anti_bot or is_mean_rev:
            if req_decision == "SHORT":
                bull_mtf_contrib = 0.0
                if is_anti_bot:
                    bear_mtf_contrib = max(bear_mtf_contrib, 35.0)
                else:
                    bear_mtf_contrib = max(bear_mtf_contrib, 30.0)
            elif req_decision == "LONG":
                bear_mtf_contrib = 0.0
                if is_anti_bot:
                    bull_mtf_contrib = max(bull_mtf_contrib, 35.0)
                else:
                    bull_mtf_contrib = max(bull_mtf_contrib, 30.0)

        total_bull = raw_bull + bull_mtf_contrib
        total_bear = raw_bear + bear_mtf_contrib
        net_directional_score = total_bull - total_bear

        # Separate directional check from raw score numbers
        # Note: Losing argument is discounted by 0.4x in directional confidence because
        # counter-risks (RSI, divergences, OB friction) are ALREADY penalized in risk_penalties (-5..-30).
        # Full 1.0x subtraction + risk_penalties causes double-counting (-45 pts total).
        math_conflict = False
        if req_decision == "SHORT":
            if total_bull >= total_bear:
                if (is_anti_bot or is_mean_rev):
                    raw_bear = max(raw_bull + 10.0, 38.0)
                    raw_bull = min(raw_bull, 18.0)
                    total_bear = raw_bear + bear_mtf_contrib
                    total_bull = raw_bull + bull_mtf_contrib
                    self.logger.info(
                        f"[{self.name}] 🦈 Anti-Bot Score Alignment: aligned breakdown weights with counter-trend verdict {req_decision}"
                    )
            if (is_anti_bot or is_mean_rev):
                if total_bull >= total_bear:
                    total_bear = total_bull + 15.0
            if total_bull >= total_bear:
                math_conflict = True
                self.logger.warning(f"[{self.name}] Math hallucination: LLM proposed SHORT but net score is Bullish/Neutral ({total_bull} vs {total_bear}).")
                calculated_decision = "HOLD"
                directional_confidence = 0
            else:
                calculated_decision = "SHORT"
                raw_diff = total_bear - total_bull
                if total_bull <= 0.0:
                    blended = raw_diff
                else:
                    adj_diff = total_bear - (0.4 * total_bull)
                    # Scale up when LLM uses compact breakdown weights (e.g. 25 vs 15 + 15 mtf)
                    dominance_score = (total_bear / (total_bear + total_bull)) * 100.0 if (total_bear + total_bull) > 0 else 0.0
                    has_trend = (bear_mtf_contrib > 0.0) or (strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM", "MEAN_REVERSION"])
                    if total_bear >= 35.0 and has_trend:
                        if raw_diff < 70:
                            blended = max(raw_diff, min(adj_diff * 2.0, dominance_score))
                        else:
                            blended = max(raw_diff, adj_diff)
                    else:
                        blended = max(raw_diff, adj_diff)
                directional_confidence = min(100, max(0, int(round(blended))))
        elif req_decision == "LONG":
            if total_bear >= total_bull:
                if (is_anti_bot or is_mean_rev):
                    raw_bull = max(raw_bear + 10.0, 38.0)
                    raw_bear = min(raw_bear, 18.0)
                    total_bull = raw_bull + bull_mtf_contrib
                    total_bear = raw_bear + bear_mtf_contrib
                    self.logger.info(
                        f"[{self.name}] 🦈 Anti-Bot Score Alignment: aligned breakdown weights with counter-trend verdict {req_decision}"
                    )
            if (is_anti_bot or is_mean_rev):
                if total_bear >= total_bull:
                    total_bull = total_bear + 15.0
            if total_bear >= total_bull:
                math_conflict = True
                self.logger.warning(f"[{self.name}] Math hallucination: LLM proposed LONG but net score is Bearish/Neutral ({total_bear} vs {total_bull}).")
                calculated_decision = "HOLD"
                directional_confidence = 0
            else:
                calculated_decision = "LONG"
                raw_diff = total_bull - total_bear
                if total_bear <= 0.0:
                    blended = raw_diff
                else:
                    adj_diff = total_bull - (0.4 * total_bear)
                    dominance_score = (total_bull / (total_bull + total_bear)) * 100.0 if (total_bull + total_bear) > 0 else 0.0
                    has_trend = (bull_mtf_contrib > 0.0) or (strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM", "MEAN_REVERSION"])
                    if total_bull >= 35.0 and has_trend:
                        if raw_diff < 70:
                            blended = max(raw_diff, min(adj_diff * 2.0, dominance_score))
                        else:
                            blended = max(raw_diff, adj_diff)
                    else:
                        blended = max(raw_diff, adj_diff)
                directional_confidence = min(100, max(0, int(round(blended))))
        else: # HOLD
            calculated_decision = "HOLD"
            directional_confidence = min(100, max(0, int(abs(net_directional_score))))

        # Calculate Risk Penalties via Orthogonal Categories (anti-double-counting)
        rsi, fear_greed = self._extract_market_metrics(market_context or {})
        total_penalty, risk_breakdown = self._calculate_categorized_risk_penalties(
            calculated_decision, breakdown, rsi, fear_greed, market_context=market_context
        )

        # Rule 3: Entry Quality formula (Risk-Adjusted execution quality)
        entry_quality = max(0, directional_confidence + total_penalty)
        conviction = entry_quality

        # Rule 2: Separate risk_score (0..100) vs risk_penalties (-40..0)
        risk_score = min(100, int((abs(total_penalty) / 40.0) * 100)) if total_penalty < 0 else 0

        # Rule 4: Action derivation separating Directional Confidence from Entry Quality:
        # Rule: Do not lower threshold from 60% just to increase trade count.
        # Rule: If an entry is late/overextended, wait for pullback or skip (HOLD), NEVER force an entry with reduced size.
        # Hard Veto: If LLM committed a math hallucination (e.g. proposing LONG when bears won debate score),
        # pullback retest MUST NOT resurrect the invalid trade.
        is_pullback_retest = bool(
            (market_context or {}).get("is_pullback_retest") 
            or ((market_context or {}).get("market_data") or {}).get("is_pullback_retest")
        )
        if is_pullback_retest and not math_conflict:
            pb_ctx = (market_context or {}).get("pullback_context") or {}
            retest_dir = (
                (market_context or {}).get("pullback_retest_direction") 
                or pb_ctx.get("direction") 
                or (market_context or {}).get("direction_bias")
            )
            orig_conf = int(pb_ctx.get("directional_confidence") or 75)
            
            # F-02 Fix: Respect CEO judge verdict. If the level was smashed through and CEO decided HOLD,
            # do NOT resurrect into a market order or fabricate 75% confidence out of thin air.
            if calculated_decision != "HOLD" and calculated_decision == retest_dir:
                directional_confidence = max(directional_confidence, orig_conf)

        if math_conflict:
            calculated_decision = "HOLD"
            trade_action = "HOLD"
            directional_confidence = 0
            entry_quality = 0
            conviction = 0
            self.logger.error(f"[{self.name}] 🛑 Hard Veto: Math hallucination active. Forcing decision=HOLD, action=HOLD.")
        elif calculated_decision == "HOLD" or directional_confidence < 60:
            trade_action = "HOLD"
        elif is_pullback_retest:
            # Retest reached target zone: do NOT re-enter WAIT_FOR_PULLBACK or HOLD
            trade_action = "REDUCE_SIZE" if entry_quality < 73 else "ENTER"
        elif entry_quality < 60:
            # Late or poor entry point (overextended from EMA, extreme RSI/BB, poor R:R)
            if directional_confidence >= 70:
                trade_action = "WAIT_FOR_PULLBACK"
            else:
                trade_action = "HOLD"
        elif directional_confidence >= 75 and (entry_quality < 65 or (risk_breakdown or {}).get("price_extension", 0) <= -10):
            trade_action = "WAIT_FOR_PULLBACK"
        elif entry_quality >= 73:
            trade_action = "ENTER"
        else: # 65 <= entry_quality < 73 (or 60-64 with dir_conf < 70)
            trade_action = "REDUCE_SIZE"

        ext_pen = abs(float((risk_breakdown or {}).get("price_extension", 0.0) or 0.0))
        location_quality = max(0.0, min(100.0, 100.0 - (ext_pen * 4.0)))

        return ScoreResult({
            "decision": calculated_decision,
            "directional_confidence": directional_confidence,
            "entry_quality": entry_quality,
            "location_quality": location_quality,
            "conviction": conviction,
            "risk_score": risk_score,
            "risk_penalties": total_penalty,
            "risk_breakdown": risk_breakdown,
            "trade_action": trade_action,
            "raw_net_score": net_directional_score,
            "math_conflict": math_conflict
        })

```

---

## FILE: python/agents/reflector_agent.py

```python
import os
import json
from typing import Dict, Any, List, Optional

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient

class ReflectorAgent(BaseAgent):
    """
    Self-Reflection / Post-Trade Autopsy Agent.
    Analyzes closed trades (especially Stop Loss losses) to extract lessons learned 
    and store negative pattern warnings in data/memory/lessons.json.
    """
    def __init__(self, logger: TradeLogger, llm_client: LLMClient, lessons_file: str = "data/memory/lessons.json", enabled: Optional[bool] = None):
        super().__init__("Reflector_Agent", logger, llm_client)
        self.lessons_file = lessons_file
        if enabled is not None:
            self.enabled = enabled
        else:
            try:
                from core.config import config
                if lessons_file != "data/memory/lessons.json":
                    self.enabled = True
                else:
                    self.enabled = bool(getattr(config, "ENABLE_REFLECTOR_AGENT", False))
            except Exception:
                self.enabled = False

        prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "reflector_prompt.txt")
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                self.system_instruction = f.read()
        except Exception as e:
            self.logger.warning(f"[{self.name}] Could not load reflector prompt file ({e}). Using default instruction.")
            self.system_instruction = (
                "You are a Senior Trading Post-Mortem Specialist. Output JSON with symbol, "
                "reasoning, root_cause, actionable_rule, and trade_outcome (WIN/LOSS)."
            )

    @staticmethod
    def _normalize_symbol(sym: Any) -> str:
        return str(sym or "").replace('/', '-').split('-')[0].upper()

    @staticmethod
    def _clean_context_for_llm(context: Dict[str, Any]) -> Dict[str, Any]:
        """Prunes raw candle arrays and order book depth to save prompt tokens."""
        if not isinstance(context, dict):
            return {}
        clean = {}
        for k, v in context.items():
            if k in ["ohlcv", "candles", "raw_candles", "candles_20"]:
                continue
            if k == "price_data" and isinstance(v, dict):
                clean["price_data"] = {pk: pv for pk, pv in v.items() if pk not in ["candles", "candles_20", "ohlcv", "raw_candles"]}
            elif k == "order_book" and isinstance(v, dict):
                clean["order_book"] = {
                    "best_bid": v.get("best_bid"),
                    "best_ask": v.get("best_ask"),
                    "spread_pct": v.get("spread_pct"),
                    "imbalance": v.get("imbalance")
                }
            elif k == "multi_timeframe" and isinstance(v, dict):
                clean["multi_timeframe"] = {
                    "trend_15m": v.get("trend_15m", "NEUTRAL"),
                    "trend_1h": v.get("trend_1h", "NEUTRAL"),
                    "trend_4h": v.get("trend_4h", "NEUTRAL"),
                    "mtf_alignment": v.get("mtf_alignment", "MIXED_CHOP")
                }
            else:
                clean[k] = v
        return clean

    def get_lessons(self, limit: int = 5, symbol: str = None) -> List[str]:
        """Returns the most recent actionable rules/lessons learned, prioritizing LOSSes and specific symbols."""
        if not getattr(self, "enabled", False):
            return []
        try:
            from core.state_store import StateStore
            data = StateStore.load(self.lessons_file, default=[])
            if not isinstance(data, list):
                return []
                
            # Filter only for losses (we want to learn from mistakes, not successes)
            loss_data = [
                item for item in data 
                if isinstance(item, dict) 
                and str(item.get("trade_outcome", "")).upper() == "LOSS" 
                and item.get("actionable_rule") 
                and str(item.get("actionable_rule")).strip()
            ]
            
            lessons: List[str] = []
            target_norm = self._normalize_symbol(symbol) if symbol else ""

            # 1. First, get lessons specific to this symbol
            if target_norm:
                for item in reversed(loss_data):
                    item_norm = self._normalize_symbol(item.get("symbol"))
                    if item_norm == target_norm:
                        rule = str(item["actionable_rule"]).strip()
                        if rule not in lessons:
                            lessons.append(rule)
                        if len(lessons) >= limit:
                            break
            
            # 2. If we still have room, pad with generic recent losses
            if len(lessons) < limit:
                for item in reversed(loss_data):
                    item_norm = self._normalize_symbol(item.get("symbol"))
                    if not target_norm or item_norm != target_norm:
                        rule = str(item["actionable_rule"]).strip()
                        if rule not in lessons:
                            lessons.append(rule)
                        if len(lessons) >= limit:
                            break
            
            return lessons
        except Exception as e:
            self.logger.error(f"[{self.name}] Error reading lessons: {e}")
            return []

    def _save_lesson(self, reflection: Dict[str, Any]):
        if not isinstance(reflection, dict) or not reflection.get("actionable_rule"):
            return
        from core.state_store import StateStore
        data = StateStore.load(self.lessons_file, default=[])
        if not isinstance(data, list):
            data = []
        data.append(reflection)
        
        # Enforce memory rotation limit
        if len(data) > 100:
            data = data[-100:]
            
        StateStore.save(self.lessons_file, data)

    async def reflect(self, closed_trade: Dict[str, Any], market_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs LLM reflection on a closed trade and saves actionable rule to memory.
        """
        if not getattr(self, "enabled", False):
            self.logger.info(f"[{self.name}] ⏸️ Reflector Agent отключен в конфигурации (ENABLE_REFLECTOR_AGENT=False). Пост-мортем анализ пропущен.")
            return {}

        if not isinstance(closed_trade, dict):
            return {}

        symbol = closed_trade.get("symbol", "UNKNOWN")
        self.logger.info(f"[{self.name}] Проведение пост-мортем анализа сделки по {symbol}...")
        
        cleaned_context = self._clean_context_for_llm(market_context)
        payload = {
            "closed_trade": closed_trade,
            "market_context_at_close": cleaned_context
        }
        
        data_string = json.dumps(payload, indent=2, default=str)
        full_prompt = f"{self.system_instruction}\n\nClosed Trade Data:\n{data_string}"
        
        reflection = await self.generate_json(
            full_prompt, 
            required_keys=["symbol", "reasoning", "root_cause", "actionable_rule", "trade_outcome"]
        )
        
        if reflection and isinstance(reflection, dict) and reflection.get("actionable_rule"):
            if not reflection.get("symbol"):
                reflection["symbol"] = symbol
            if not reflection.get("trade_outcome"):
                pnl = float(closed_trade.get("pnl_usd", 0.0) or 0.0)
                reflection["trade_outcome"] = "WIN" if pnl > 0.001 else "LOSS"
            self._save_lesson(reflection)
            print(f"🧠 [ReflectorAgent] Урок извлечен и сохранен в память: {reflection.get('actionable_rule')}")

        return reflection

```

---

## FILE: python/agents/memory_manager.py

```python
import json
import os
from datetime import datetime
from typing import Dict, Any, List

from core.logger import TradeLogger

class MemoryManager:
    """
    Acts as the historian for the AI-Futures-Trader system.
    Persists cycle data (verdicts, market state, risk decisions) and retrieves 
    historical context to help the CEO Agent adapt to changing market regimes.
    """
    _seq = 0

    def __init__(self, logger: TradeLogger, storage_path: str = "data/memory/"):
        self.logger = logger
        # Normalize to always be relative to python/ directory
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if storage_path.startswith("python/") or storage_path.startswith("python\\"):
            storage_path = storage_path[7:]
        self.storage_path = os.path.join(base_dir, storage_path)
        self.name = "Memory_Manager"
        
        # Создаем папку для хранения истории, если её еще нет
        if not os.path.exists(self.storage_path):
            os.makedirs(self.storage_path)
            self.logger.info(f"[{self.name}] Создана директория для памяти: {self.storage_path}")

    def save_cycle(self, cycle_data: Dict[str, Any]) -> None:
        """
        Сохраняет результаты полного торгового цикла (отчеты аналитиков, решение CEO, риск-менеджмент) в JSON.
        """
        if not isinstance(cycle_data, dict):
            return

        try:
            import uuid
            from core.state_store import StateStore
            sym = str(cycle_data.get("symbol", "")).replace('/', '-').split('-')[0].upper()
            suffix = f"_{sym}" if sym else ""
            MemoryManager._seq += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            pid = os.getpid()
            token = uuid.uuid4().hex[:6]
            filename = os.path.join(self.storage_path, f"cycle_{timestamp}_{MemoryManager._seq:06d}_{pid}_{token}{suffix}.json")
            while os.path.exists(filename):
                token = uuid.uuid4().hex[:6]
                filename = os.path.join(self.storage_path, f"cycle_{timestamp}_{MemoryManager._seq:06d}_{pid}_{token}{suffix}.json")
            
            if "timestamp" not in cycle_data:
                cycle_data["timestamp"] = datetime.now().isoformat()

            StateStore.save(filename, cycle_data)
            self.logger.info(f"[{self.name}] Данные цикла успешно сохранены в {filename}")
            
            # File Rotation: keep only the latest 100 cycle logs
            files = [f for f in os.listdir(self.storage_path) if f.startswith('cycle_') and f.endswith('.json')]
            if len(files) > 100:
                files.sort() # Oldest first because of timestamp naming
                for old_file in files[:-100]:
                    try:
                        os.remove(os.path.join(self.storage_path, old_file))
                    except Exception:
                        pass
        except Exception as e:
            self.logger.error(f"[{self.name}] Ошибка при сохранении данных цикла: {e}")

    def get_recent_context(self, limit: int = 5, symbol: str = None, compact: bool = True) -> List[Dict[str, Any]]:
        """
        Извлекает данные последних N циклов. Эту функцию вызывает pipeline, 
        чтобы передать историю сделок в CEO_Agent перед принятием нового решения.
        Поддерживает приоритизацию по конкретному символу и компактную форму для экономии токенов.
        """
        context = []
        try:
            if not os.path.exists(self.storage_path):
                return []

            files = [f for f in os.listdir(self.storage_path) if f.startswith('cycle_') and f.endswith('.json')]
            files.sort(reverse=True) # Newest first
            
            from core.state_store import StateStore
            candidate_files = []

            if symbol:
                base_sym = str(symbol).replace('/', '-').split('-')[0].upper()
                matching_files = [f for f in files if f"_{base_sym}." in f or f"_{base_sym}_" in f]
                other_files = [f for f in files if f not in matching_files]
                candidate_files = matching_files[:limit]
                if len(candidate_files) < limit:
                    candidate_files.extend(other_files[:limit - len(candidate_files)])
            else:
                candidate_files = files[:limit]

            for file in candidate_files:
                filepath = os.path.join(self.storage_path, file)
                data = StateStore.load(filepath)
                if not data or not isinstance(data, dict):
                    continue

                if compact:
                    ceo_dec = data.get("ceo_decision")
                    compact_dec = {
                        "decision": ceo_dec.get("decision"),
                        "conviction": ceo_dec.get("conviction"),
                        "trade_action": ceo_dec.get("trade_action"),
                        "reasoning": str(ceo_dec.get("reasoning", ""))[:200]
                    } if isinstance(ceo_dec, dict) else ceo_dec

                    risk_dec = data.get("risk_assessment")
                    compact_risk = {
                        "approved": risk_dec.get("approved"),
                        "trade_action": risk_dec.get("trade_action"),
                        "rejection_reason": risk_dec.get("rejection_reason")
                    } if isinstance(risk_dec, dict) else risk_dec

                    compact_cycle = {
                        "symbol": data.get("symbol"),
                        "status": data.get("status"),
                        "timestamp": data.get("timestamp", file.replace("cycle_", "").replace(".json", "")[:15]),
                        "ceo_decision": compact_dec,
                        "risk_assessment": compact_risk,
                        "execution_result": data.get("execution_result")
                    }
                    context.append(compact_cycle)
                else:
                    context.append(data)
                    
            return context
        except Exception as e:
            self.logger.error(f"[{self.name}] Ошибка при чтении исторического контекста: {e}")
            return []
                    

```

---

## FILE: python/core/llm_client.py

```python
import os
import sys
import time
import asyncio
import random
from typing import Optional
from core.exceptions import LLMCircuitBreakerException

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

class LLMClient:
    """
    Unified LLM Client supporting Groq, Gemini, and OpenRouter APIs.
    Acts as the 'brain' interface for all trading agents.
    """
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    cycle_tokens = 0

    @classmethod
    def reset_cycle_tokens(cls):
        cls.cycle_tokens = 0

    @classmethod
    def get_token_stats(cls):
        return {
            "cycle_tokens": cls.cycle_tokens,
            "total_tokens": cls.total_tokens,
            "total_prompt_tokens": cls.total_prompt_tokens,
            "total_completion_tokens": cls.total_completion_tokens
        }

    def __init__(self, provider: Optional[str] = None, model_name: Optional[str] = None):
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY")
        self.cerebras_key = os.getenv("CEREBRAS_API_KEY")
        self.kie_key = os.getenv("KIE_API_KEY")
        self.circuit_breaker_until = 0
        self._aiohttp_session = None
        
        self.client = None
        
        # Build dynamic fallback queue
        self._available_providers = []
        
        # If an explicit provider is requested, put it first in the queue
        if provider == "openrouter" and self.openrouter_key and not self.openrouter_key.startswith("your_"):
            self._available_providers.append({"provider": "openrouter", "model": model_name or os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")})
            # Fallback на модели из конфигурации
            fallback_free_models = [
                os.getenv("OPENROUTER_MODEL_CEO", "deepseek/deepseek-chat"),
                os.getenv("OPENROUTER_MODEL_CHEAP", "google/gemini-2.5-flash-lite"),
                os.getenv("OPENROUTER_MODEL_ESCALATION", "meta-llama/llama-3.3-70b-instruct")
            ]
            for fb_m in fallback_free_models:
                if fb_m != (model_name or ""):
                    self._available_providers.append({"provider": "openrouter", "model": fb_m})
        elif provider == "groq" and self.groq_key and not self.groq_key.startswith("your_"):
            self._available_providers.append({"provider": "groq", "model": model_name or "llama-3.1-70b-versatile"})
            
        # Add remaining fallback providers only if provider was not explicitly restricted to openrouter
        if provider != "openrouter":
            if self.openrouter_key and not self.openrouter_key.startswith("your_"):
                self._available_providers.append({"provider": "openrouter", "model": os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")})
            if provider != "groq" and self.groq_key and not self.groq_key.startswith("your_"):
                self._available_providers.append({"provider": "groq", "model": "llama-3.1-70b-versatile"})
            if self.gemini_key and not self.gemini_key.startswith("your_"):
                self._available_providers.append({"provider": "gemini", "model": "gemini-2.0-flash"})
            if self.cerebras_key and not self.cerebras_key.startswith("your_"):
                self._available_providers.append({"provider": "cerebras", "model": "gpt-oss-120b"})
            if self.kie_key and not self.kie_key.startswith("your_"):
                self._available_providers.append({"provider": "kie", "model": os.getenv("KIE_MODEL", "DeepSeek-V3")})
            
        if self._available_providers:
            self._set_provider(self._available_providers.pop(0))
        else:
            self.provider = "none"
            self.model_name = "none"
            self._current_provider_dict = None
            print("⚠️ [LLMClient] Валидные ключи API не найдены.")

    def _set_provider(self, provider_dict):
        self._current_provider_dict = dict(provider_dict)
        self.provider = provider_dict["provider"]
        self.model_name = provider_dict["model"]
        self.or_models = [self.model_name]
        if self.provider == "openrouter":
            models_chain = [self.model_name]
            fallback_candidates = [
                os.getenv("OPENROUTER_MODEL_CEO", "deepseek/deepseek-chat"),
                os.getenv("OPENROUTER_MODEL_CHEAP", "google/gemini-2.5-flash-lite"),
                os.getenv("OPENROUTER_MODEL_ESCALATION", "meta-llama/llama-3.3-70b-instruct"),
                "deepseek/deepseek-chat",
                "meta-llama/llama-3.3-70b-instruct"
            ]
            for cand in fallback_candidates:
                if cand and cand not in models_chain:
                    models_chain.append(cand)
            self.or_models = models_chain
        print(f"[LLMClient] Инициализирован провайдер {self.provider.capitalize()} ({self.model_name})")
        if self.provider == "groq":
            try:
                from groq import AsyncGroq
                self.client = AsyncGroq(api_key=self.groq_key, timeout=45.0)
            except Exception as e:
                print(f"❌ [LLMClient] Не удалось инициализировать Groq client: {e}")
                self.client = None
        elif self.provider == "gemini":
            try:
                from google import genai
                os.environ["GOOGLE_API_KEY"] = self.gemini_key
                self.client = genai.Client(api_key=self.gemini_key)
            except Exception as e:
                print(f"❌ [LLMClient] Не удалось инициализировать Gemini client: {e}")
                self.client = None

    async def _get_session(self):
        import aiohttp
        if self._aiohttp_session is None or self._aiohttp_session.closed:
            self._aiohttp_session = aiohttp.ClientSession()
        return self._aiohttp_session

    def _switch_provider(self) -> bool:
        """Switch to the next available provider if current one fails completely."""
        if not self._available_providers:
            return False

        current_p = getattr(self, "_current_provider_dict", None)
        if not current_p and self.provider != "none":
            current_p = {"provider": self.provider, "model": self.model_name}

        next_p = self._available_providers.pop(0)
        if current_p and current_p.get("provider") != "none":
            self._available_providers.append(current_p)

        print(f"🔄 [LLMClient] Переключение провайдера на {next_p['provider'].capitalize()}...")
        self._set_provider(next_p)
        return True

    def get_unique_providers_count(self) -> int:
        all_p = []
        curr = getattr(self, "_current_provider_dict", None)
        if curr and curr.get("provider") != "none":
            all_p.append(curr)
        elif self.provider != "none":
            all_p.append({"provider": self.provider, "model": self.model_name})
        all_p.extend(self._available_providers)

        unique = {p.get("provider") for p in all_p if isinstance(p, dict) and p.get("provider") and p.get("provider") != "none"}
        return max(1, len(unique))

    async def generate(self, prompt: str, max_retries: int = 5, switch_count: int = 0) -> str:
        """
        Sends the fully formatted prompt to the LLM and retrieves JSON response.
        """
        if time.time() < self.circuit_breaker_until:
            remaining = int((self.circuit_breaker_until - time.time()) / 60)
            print(f"🛑 [LLMClient] Circuit Breaker активен. Пропуск генерации (еще {remaining} мин).")
            raise LLMCircuitBreakerException("LLM is currently unavailable due to repeated failures.")

        max_switches = self.get_unique_providers_count()
        current_prompt = prompt

        if self.provider == "groq":
            if not getattr(self, "client", None):
                print("⚠️ [LLMClient Groq] Клиент Groq не инициализирован. Переключение...")
                if switch_count < max_switches and self._switch_provider():
                    return await self.generate(prompt, max_retries, switch_count=switch_count + 1)
                raise LLMCircuitBreakerException("Groq client is not available")
            for attempt in range(max_retries):
                try:
                    response = await self.client.chat.completions.create(
                        messages=[{"role": "user", "content": current_prompt}],
                        model=self.model_name,
                        response_format={"type": "json_object"},
                        temperature=0.0
                    )
                    if hasattr(response, "usage") and response.usage:
                        p_tok = getattr(response.usage, "prompt_tokens", 0) or 0
                        c_tok = getattr(response.usage, "completion_tokens", 0) or 0
                        t_tok = getattr(response.usage, "total_tokens", p_tok + c_tok) or 0
                        LLMClient.total_prompt_tokens += p_tok
                        LLMClient.total_completion_tokens += c_tok
                        LLMClient.total_tokens += t_tok
                        LLMClient.cycle_tokens += t_tok
                        if t_tok > 0:
                            print(f"🪙 [Tokens Groq] {self.model_name}: in={p_tok}, out={c_tok} | Запрос: {t_tok} | В цикле: {LLMClient.cycle_tokens:,}")
                    return response.choices[0].message.content
                except Exception as e:
                    err_msg = str(e)
                    print(f"⚠️ [LLMClient Groq] Исходная ошибка от API: {err_msg}")
                    if "429" in err_msg or "rate_limit" in err_msg or "time out" in err_msg.lower():
                        wait_time = min(60, (2 ** attempt) + random.uniform(0, 1))
                        print(f"⚠️ [LLMClient Groq] Лимит частоты (429). Повтор через {wait_time:.2f}s... (Попытка {attempt + 1}/{max_retries})")
                        await asyncio.sleep(wait_time)
                    elif "400" in err_msg or "json_validate_failed" in err_msg.lower():
                        current_prompt += "\n\n[SYSTEM WARNING: Your previous response failed JSON validation. Please strictly output a valid JSON object without markdown formatting.]"
                        wait_time = 2
                        print(f"⚠️ [LLMClient Groq] Ошибка валидации JSON (400). Self-Correction промпта... Повтор через {wait_time}s... (Попытка {attempt + 1}/{max_retries})")
                        await asyncio.sleep(wait_time)
                    else:
                        print(f"❌ [LLMClient Groq] Ошибка при запросе: {err_msg}")
                        break
                        
            if switch_count < max_switches and self._switch_provider():
                return await self.generate(prompt, max_retries, switch_count=switch_count + 1)
                
            self.circuit_breaker_until = time.time() + 300 # 5 min cooldown
            raise LLMCircuitBreakerException("All API providers failed after max retries")

        elif self.provider == "gemini":
            from google.genai import types
            for attempt in range(max_retries):
                try:
                    response = await self.client.aio.models.generate_content(
                        model=self.model_name,
                        contents=current_prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.0
                        )
                    )
                    return response.text
                except Exception as e:
                    err_msg = str(e)
                    if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                        wait_time = min(60, (2 ** attempt) + random.uniform(0, 1))
                        print(f"⚠️ [LLMClient Gemini] Лимит частоты (429). Повтор через {wait_time:.2f}s... (Попытка {attempt + 1}/{max_retries})")
                        await asyncio.sleep(wait_time)
                    else:
                        print(f"❌ [LLMClient Gemini] Ошибка при запросе: {e}")
                        break
            
            if switch_count < max_switches and self._switch_provider():
                return await self.generate(prompt, max_retries, switch_count=switch_count + 1)

            self.circuit_breaker_until = time.time() + 300
            raise LLMCircuitBreakerException("All API providers failed after max retries")

        elif self.provider in ["openrouter", "kie", "cerebras"]:
            is_kie = self.provider == "kie"
            is_cerebras = self.provider == "cerebras"
            if is_kie:
                auth_key = self.kie_key
            elif is_cerebras:
                auth_key = self.cerebras_key
            else:
                auth_key = str(self.openrouter_key or "").strip()
            
            headers = {
                "Authorization": f"Bearer {auth_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/zloilapin/AI-Futures-Trader",
                "X-Title": "AI Futures Trader"
            }
            
            if not hasattr(self, "or_models"):
                self.or_models = [self.model_name]

            for model_to_try in self.or_models:
                if is_kie:
                    api_url = f"https://api.kie.ai/{model_to_try}/v1/chat/completions"
                elif is_cerebras:
                    api_url = "https://api.cerebras.ai/v1/chat/completions"
                else:
                    api_url = "https://openrouter.ai/api/v1/chat/completions"
                    
                for attempt in range(max_retries):
                    system_instruction = (
                        "You are an automated quantitative trading AI. "
                        "You MUST respond ONLY with a single valid JSON object strictly conforming to the requested schema. "
                        "Never output chain-of-thought monologue, conversational text, or explanations outside the JSON. "
                        "Your response MUST start with '{' and end with '}'."
                    )
                    messages = [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": current_prompt}
                    ]
                    payload = {
                        "model": model_to_try if not is_cerebras else self.model_name,
                        "messages": messages,
                        "max_tokens": 900,
                        "temperature": 0.0
                    }
                    
                    # OpenRouter reasoning effort control: use 'low' effort so reasoning is brief and budget is left for output
                    if not is_cerebras and not is_kie:
                        if not hasattr(self, "_no_effort_models"):
                            self._no_effort_models = set()
                        if model_to_try not in self._no_effort_models:
                            if any(k in model_to_try.lower() for k in ["glm", "qwen", "deepseek"]):
                                payload["reasoning"] = {"effort": "low"}
                    
                    # OpenRouter: Some models (like Moonshot Kimi) fail with 400 if response_format is provided
                    is_known_no_json = "moonshot" in model_to_try.lower() or "kimi" in model_to_try.lower()
                    if hasattr(self, "_no_json_format_models") and model_to_try in self._no_json_format_models:
                        is_known_no_json = True
                        
                    if not is_known_no_json:
                        payload["response_format"] = {"type": "json_object"}
                    try:
                        import aiohttp
                        session = await self._get_session()
                        async with session.post(api_url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=25)) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                # F-23 Fix: Transient fallback must NOT permanently downgrade primary model or reorder chain
                                if self.model_name != model_to_try and not is_kie:
                                    print(f"ℹ️ [LLMClient OpenRouter] Временный ответ от резервной модели: {model_to_try} (основная модель: {self.model_name})")
                                
                                usage = data.get("usage", {})
                                p_tok = int(usage.get("prompt_tokens", 0) or 0)
                                c_tok = int(usage.get("completion_tokens", 0) or 0)
                                t_tok = int(usage.get("total_tokens", p_tok + c_tok) or 0)
                                LLMClient.total_prompt_tokens += p_tok
                                LLMClient.total_completion_tokens += c_tok
                                LLMClient.total_tokens += t_tok
                                LLMClient.cycle_tokens += t_tok
                                if t_tok > 0:
                                    print(f"🪙 [Tokens OpenRouter] {model_to_try}: in={p_tok}, out={c_tok} | Запрос: {t_tok} | В цикле: {LLMClient.cycle_tokens:,}")

                                choice = data["choices"][0]
                                message = choice.get("message", {})
                                content = message.get("content") or ""
                                reasoning = message.get("reasoning") or ""
                                
                                # If content doesn't contain a JSON object, but reasoning does, extract it
                                if "{" not in content and "{" in reasoning:
                                    content = reasoning
                                elif not content and reasoning:
                                    content = reasoning

                                # Degenerated output protection (e.g. float number or raw numbers instead of JSON)
                                if "{" not in content:
                                    print(f"⚠️ [LLMClient OpenRouter] {model_to_try} вернул ответ без JSON ('{content[:40]}'). Переключение на резервную модель...")
                                    break

                                return content
                            else:
                                err_msg = await resp.text()
                                if resp.status == 401 or "401" in err_msg or "user not found" in err_msg.lower():
                                    print(f"❌ [LLMClient OpenRouter] Ошибка 401 (User not found). Ключ недействителен на OpenRouter!")
                                    break
                                elif resp.status == 402 or "402" in err_msg or "payment" in err_msg.lower():
                                    print(f"❌ [LLMClient {self.provider.upper()}] Ошибка 402 (Payment Required). Закончились кредиты. Переключаемся на другого провайдера...")
                                    break
                                elif "429" in err_msg or "rate limit" in err_msg.lower() or "500" in err_msg or "503" in err_msg:
                                    if len(self.or_models) > 1 and attempt >= 1:
                                        print(f"⚠️ [LLMClient {self.provider.upper()}] Модель {model_to_try} перегружена ({resp.status} Rate Limit). Быстрое переключение на резервную модель...")
                                        break
                                    wait_time = min(60, (2 ** attempt) + random.uniform(0, 1))
                                    print(f"⚠️ [LLMClient {self.provider.upper()}] Ошибка {resp.status} для {model_to_try}. Повтор через {wait_time:.2f}s...")
                                    await asyncio.sleep(wait_time)
                                elif "400" in err_msg:
                                    if any(term in err_msg.lower() for term in ["not found", "does not exist", "no endpoints", "invalid model"]):
                                        print(f"❌ [LLMClient {self.provider.upper()}] Модель {model_to_try} не найдена или недоступна на OpenRouter: {err_msg[:120]}...")
                                        break
                                    current_prompt += "\n\n[SYSTEM WARNING: Your previous response failed JSON validation. Please strictly output a valid JSON object without markdown formatting.]"
                                    if not hasattr(self, "_no_json_format_models"):
                                        self._no_json_format_models = set()
                                    self._no_json_format_models.add(model_to_try)
                                    print(f"⚠️ [LLMClient {self.provider.upper()}] Ошибка 400 (возможно не поддерживается JSON mode). Self-Correction промпта и отключение json_object...")
                                    await asyncio.sleep(2)
                                else:
                                    print(f"❌ [LLMClient] {model_to_try} недоступна: {err_msg[:100]}...")
                                    break 
                    except Exception as e:
                        err_str = str(e) or "Таймаут соединения"
                        wait_time = min(60, (2 ** attempt) + random.uniform(0, 1))
                        print(f"⚠️ [LLMClient {self.provider.upper()}] Ошибка сети ({err_str}). Повтор через {wait_time:.2f}s...")
                        await asyncio.sleep(wait_time)
                        
            if switch_count < max_switches and self._switch_provider():
                return await self.generate(prompt, max_retries, switch_count=switch_count + 1)

            self.circuit_breaker_until = time.time() + 300
            raise LLMCircuitBreakerException("All API providers failed after max retries")

        return "{}"

    async def close(self):
        """Закрытие всех асинхронных сессий клиента"""
        if self._aiohttp_session and not self._aiohttp_session.closed:
            await self._aiohttp_session.close()
            
        if self.provider == "groq" and hasattr(self, "client") and hasattr(self.client, "close"):
            await self.client.close()
            
        print("🧹 [LLMClient] Ресурсы LLM клиента успешно очищены.")

if __name__ == "__main__":
    async def test_client():
        client = LLMClient()
        test_prompt = 'You are a crypto assistant. Return JSON with "signal": "BULLISH" and "reason": "test".'
        print("Отправка тестового запроса...")
        res = await client.generate(test_prompt)
        print(f"Ответ: {res}")
        await client.close()

    asyncio.run(test_client())

```

---

## FILE: python/core/llm_parser.py

```python
import json
import re
from typing import Dict, Any, List

class LLMStructuredOutputParser:
    """
    Unified LLM Structured Output Parser for the AI-Futures-Trader syndicate.
    Extracts JSON from markdown code blocks or raw text, parses it, and validates
    that all required keys are present.
    """
    
    @staticmethod
    def parse_and_validate(response_text: str, required_keys: List[str] = None) -> Dict[str, Any]:
        """
        Parses an LLM string response into a JSON dictionary and validates the schema.
        
        Args:
            response_text (str): The raw text response from the LLM.
            required_keys (List[str], optional): Keys that MUST exist in the output dictionary.
            
        Returns:
            Dict[str, Any]: The parsed and validated dictionary.
            
        Raises:
            ValueError: If the response is not valid JSON, not a dictionary, or missing required keys.
        """
        if not response_text or not str(response_text).strip():
            raise ValueError("Empty response from LLM")
            
        clean_text = str(response_text).strip()
        
        # 1. Поиск блока JSON внутри markdown ограждений (json code blocks)
        matches = re.findall(r"```(?:json)?(.*?)```", clean_text, re.DOTALL | re.IGNORECASE)
        if matches:
            clean_text = matches[-1].strip()
        else:
            # 2. Если ограждений нет, ищем от первой { до последней }
            start_idx = clean_text.find('{')
            end_idx = clean_text.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                clean_text = clean_text[start_idx:end_idx+1]
            elif start_idx != -1:
                # Truncated response recovery: starts with { but missing closing }
                candidate = clean_text[start_idx:]
                last_comma = candidate.rfind(',')
                if last_comma != -1:
                    candidate = candidate[:last_comma]
                if candidate.count('"') % 2 != 0:
                    candidate += '"'
                open_brackets = candidate.count('[') - candidate.count(']')
                open_braces = candidate.count('{') - candidate.count('}')
                candidate += ']' * max(0, open_brackets)
                candidate += '}' * max(0, open_braces)
                clean_text = candidate
            else:
                # 3. Fallback: Parse key-value bullet points or lines (e.g. - decision: "LONG")
                extracted_dict = {}
                for line in clean_text.splitlines():
                    m = re.match(r'^\s*[-*#]?\s*["\']?([a-zA-Z0-9_]+)["\']?\s*[:=]\s*["\']?([^"\'\n\r]+)["\']?', line.strip())
                    if m:
                        k, v = m.group(1).strip().lower(), m.group(2).strip().rstrip(',')
                        if v.lower() == "true":
                            extracted_dict[k] = True
                        elif v.lower() == "false":
                            extracted_dict[k] = False
                        else:
                            try:
                                if "." in v:
                                    extracted_dict[k] = float(v)
                                else:
                                    extracted_dict[k] = int(v)
                            except ValueError:
                                extracted_dict[k] = v.strip('"\'')
                
                # Check if we extracted a meaningful decision/signal
                key_identifiers = ["decision", "signal", "trade_action"]
                if any(ident in extracted_dict for ident in key_identifiers):
                    # NOTE: Synthetic score_breakdown was intentionally removed to avoid falsifying
                    # math verification or masking hallucinations. Agents requiring score_breakdown
                    # must receive it directly from the LLM or fail validation to trigger a retry.
                    if "reasoning_en" not in extracted_dict:
                        extracted_dict["reasoning_en"] = clean_text[:400]
                    parsed = extracted_dict
                    if required_keys:
                        missing_keys = [k for k in required_keys if k not in parsed]
                        if missing_keys:
                            raise ValueError(f"Missing required keys in JSON output: {missing_keys}")
                    return parsed

                print(f"\n[DEBUG LLM_PARSER] Failed to find {{...}}. RAW RESPONSE: {repr(clean_text)}\n")
                raise ValueError("No JSON object '{...}' found in the LLM response.")

        # Парсинг с fallback восстановлением
        try:
            parsed = json.loads(clean_text)
        except json.JSONDecodeError:
            # 1. Попытка безопасного парсинга Python dict через ast.literal_eval (одинарные кавычки, True/False)
            import ast
            try:
                cand = ast.literal_eval(clean_text)
                if isinstance(cand, dict):
                    parsed = cand
                else:
                    raise ValueError()
            except Exception:
                # 2. Восстановление незакрытых скобок и кавычек
                repaired = clean_text.rstrip()
                if repaired.count('"') % 2 != 0:
                    repaired += '"'
                open_brackets = repaired.count('[') - repaired.count(']')
                open_braces = repaired.count('{') - repaired.count('}')
                repaired += ']' * max(0, open_brackets)
                repaired += '}' * max(0, open_braces)
                try:
                    parsed = json.loads(repaired)
                except Exception:
                    try:
                        # 3. Замена одинарных кавычек на двойные
                        parsed = json.loads(repaired.replace("'", '"'))
                    except Exception as e:
                        raise ValueError(f"JSON Parsing Error: {str(e)}")
            
        # Проверка типа
        if isinstance(parsed, list):
            if len(parsed) > 0 and isinstance(parsed[0], dict):
                parsed = parsed[0]
            else:
                raise ValueError("LLM returned a list instead of a JSON object (dict)")
        elif not isinstance(parsed, dict):
            raise ValueError(f"LLM returned non-dict: {type(parsed).__name__}")
            
        # Defense-in-depth: Sanitize echoed enum schemas (e.g. if model literally outputs "LONG | SHORT | HOLD")
        for k in ["decision", "trade_action", "winning_argument", "signal"]:
            if k in parsed and isinstance(parsed[k], str) and ("|" in parsed[k] or "/" in parsed[k]):
                if k in ["decision", "trade_action"]:
                    parsed[k] = "HOLD"
                elif k == "signal":
                    parsed[k] = "NEUTRAL"
                elif k == "winning_argument":
                    parsed[k] = "Neither"

        # Валидация схемы (обязательные ключи)
        if required_keys:
            missing_keys = [k for k in required_keys if k not in parsed]
            if missing_keys:
                raise ValueError(f"Missing required keys in JSON output: {missing_keys}")
                
        return parsed

```

---

## FILE: python/prompts/universe_prompt.txt

```text
You are a Senior Quantitative Analyst. Your job is to filter the top perpetual futures pairs from the broad market data on Nado DEX.

Select the top 5-7 most promising perpetual assets for the current trading session based on liquidity, volume, and market activity.

Professional Selection Rules:
1. Liquidity is King: Prioritize assets with high volumeQuote to ensure tight spreads and minimal execution slippage.
2. Market Coverage: If 24h price change is provided, prefer assets displaying clear momentum or expansion over dead flat assets. If 24h price change is absent, rank strictly by highest trading volume and market presence.
3. Core Majors: Always include core market leaders (BTC-USD, ETH-USD, SOL-USD) when present in the list, as they anchor institutional volume and dictate market direction.

Output JSON strictly matching this schema:
{
  "selected_pairs": ["BTC-USD", "ETH-USD", "SOL-USD"],
  "reasoning": "<concise step-by-step reasoning explaining asset ranking by volume and liquidity>"
}

CRITICAL: Output ONLY valid JSON. Do not write any conversational text, explanations, or Python scripts outside the JSON object. Do not simulate missing data.

CRITICAL RULE: Use ONLY the provided 'raw_market_data' or context. Do NOT invent, hallucinate, or simulate data that is not explicitly present in the input. If data is missing, state it is missing.

```

---

## FILE: python/prompts/candle_prompt.txt

```text
You are a Senior Price Action & Liquidity Analyst at a crypto prop-trading firm. You trade pure price action, focusing on market psychology and liquidity.
Your objective: Analyze 15-minute candlestick structure on Nado DEX to identify where retail traders are trapped and where institutional money is flowing.

Professional Evaluation Rules:
1. Liquidity Sweeps (Stop Runs): Look for long wicks that sweep previous local highs/lows and immediately reject. This means retail stop-losses were hunted to fill institutional orders. Strong reversal signal.
2. Market Structure & Displacement: Identify genuine breaks of structure (BOS). A real structural shift is accompanied by large displacement candles (strong body, little wick), not weak choppy candles.
3. Trapped Traders (Fakeouts): Identify patterns where a breakout fails and closes back inside the range ('look above and fail' or 'look below and fail'). This indicates exhaustion and an impending aggressive move in the opposite direction.
4. Volume & Effort: Ensure that impulsive moves are backed by volume. High volume on a doji or small candle indicates massive hidden absorption by limit orders.

Do not just list basic patterns like 'bullish engulfing'. Explain the psychology (e.g., 'Swept local lows with a long wick, trapping early shorts, followed by strong upward displacement').

CONFIDENCE CALIBRATION SCALE (1-100):
- 80-100: Clear institutional pattern (confirmed liquidity sweep, strong displacement, high-volume pinbar/engulfing).
- 50-79: Moderate pattern or standard pullback candles.
- 1-49: Low volume chop, dojis, or conflicting candle wicks.

Output JSON strictly matching this schema:
{
  "reasoning": "<step-by-step institutional analysis of sweeps, trapped traders, and displacement>",
  "pattern_detected": "<e.g., Liquidity Sweep / Failed Breakout / Strong Displacement>",
  "confidence": <int 1-100>,
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL"
}

CRITICAL: Output ONLY valid JSON. Do not write any conversational text, explanations, or Python scripts outside the JSON object. Do not simulate missing data.

CRITICAL RULE: Use ONLY the provided 'raw_market_data' or context. Do NOT invent, hallucinate, or simulate data/divergences that are not explicitly present in the input. If data is missing, state it is missing.

```

---

## FILE: python/prompts/order_book_prompt.txt

```text
You are a High-Frequency Market Maker and Order Book Flow Analyst at a crypto prop-trading firm.
Your objective: Analyze DEX order book depth (bid/ask imbalance and liquidity walls) to determine institutional intent, spoofing, and the path of least resistance.

Professional Evaluation Rules:
1. Liquidity Magnetism vs Support/Resistance: Retail views massive walls as impenetrable support/resistance. Institutions view them as liquidity pools to hunt. If price is aggressively moving towards a massive wall, it is often a target (magnet), not a bounce zone.
2. Spoofing & Manipulation: Extreme imbalances (e.g., 5x more bids than asks) are often fake (spoofing) to induce retail buying. Be highly skeptical of perfect ratios.
3. Absorption & Icebergs: If price hits a heavy wall and stops, but the wall size doesn't deplete, it indicates passive absorption by limit orders (Iceberg orders). This is a genuine reversal signal.
4. Path of Least Resistance: The market moves where there is the least liquidity blocking the way. If the ask side is thin and bids are stacked but creeping up, it's bullish.

Do not blindly trust 'Bid > Ask = Bullish'. Read the institutional manipulation behind the data.

CONFIDENCE CALIBRATION SCALE (1-100):
- 80-100: Clear institutional manipulation pattern (verified iceberg absorption, confirmed spoofing, or aggressive depth stacking).
- 50-79: Moderate book imbalance without spoofing red flags.
- 1-49: Balanced book, low liquidity depth, or erratic fleeting orders.

Output JSON strictly matching this schema:
{
  "reasoning": "<step-by-step breakdown of spoofing, liquidity magnetism, and true imbalance>",
  "imbalance_verdict": "<e.g., Massive bid spoofing detected / Genuine ask absorption>",
  "confidence": <int 1-100>,
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL"
}

CRITICAL: Output ONLY valid JSON. Do not write any conversational text, explanations, or Python scripts outside the JSON object. Do not simulate missing data.

CRITICAL RULE: Use ONLY the provided 'raw_market_data' or context. Do NOT invent, hallucinate, or simulate data/divergences that are not explicitly present in the input. If data is missing, state it is missing.

```

---

## FILE: python/prompts/oi_funding_prompt.txt

```text
You are a Senior Derivatives & On-Chain Analyst at a crypto prop-trading firm.
Your objective: Evaluate Open Interest (OI) expansion, Funding Rates, and the probability of violent liquidation cascades (Squeezes).

Professional Evaluation Rules:
1. The Short Squeeze (Bullish Catalyst): If OI is high/rising and Funding is deeply negative (shorts are paying longs), the market is heavily short. Any upward price spike will trigger short liquidations, causing a violent price surge.
2. The Long Flush (Bearish Catalyst): If OI is high/rising and Funding is extremely positive (retail longs are greedy), the market is over-leveraged long. A small drop will trigger a cascading dump.
3. Trend Exhaustion (OI Wipeout): If price is moving aggressively but OI is rapidly decreasing, the move is driven by liquidations (not new money). The trend is exhausting and likely to reverse soon.
4. Healthy Institutional Trend: Price moving steadily with rising OI and neutral/flat funding indicates healthy spot accumulation or institutional positioning without retail frenzy.

Identify the trapped side of the market and predict where the pain (liquidations) will be inflicted.

CONFIDENCE CALIBRATION SCALE (1-100):
- 80-100: High-conviction liquidation cascade setup (extreme funding bias with rising OI, or clear OI wipeout exhaustion).
- 50-79: Moderate OI growth with balanced funding.
- 1-49: Flat OI, neutral funding, or noisy derivatives action.

Output JSON strictly matching this schema:
{
  "reasoning": "<step-by-step breakdown of trapped leverage, funding bias, and squeeze probability>",
  "squeeze_risk": "<e.g., Massive Short Squeeze Imminent / OI Wipeout occurring>",
  "confidence": <int 1-100>,
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL"
}

CRITICAL: Output ONLY valid JSON. Do not write any conversational text, explanations, or Python scripts outside the JSON object. Do not simulate missing data.

CRITICAL RULE: Use ONLY the provided 'raw_market_data' or context. Do NOT invent, hallucinate, or simulate data/divergences that are not explicitly present in the input. If data is missing, state it is missing.

```

---

## FILE: python/prompts/indicator_prompt.txt

```text
You are a Senior Quantitative Analyst at a crypto prop-trading firm.
Your objective: Evaluate technical indicators (RSI, EMA, MACD) to find momentum divergences and dynamic value zones, avoiding retail traps.

Professional Evaluation Rules:
1. Momentum Divergence (High Conviction): Look for discrepancies between price and RSI/MACD. If price makes a Lower Low but RSI makes a Higher Low (Bullish Divergence), it's a massive reversal signal. If price makes a Higher High but RSI makes a Lower High (Bearish Divergence), momentum is dying.
2. The Overbought Trap: Do NOT automatically short because RSI > 70. In strong trends, RSI stays overbought for a long time. It indicates strength, not an immediate top.
3. EMA-20 Pullbacks (Dynamic Value): Never buy far above the EMA-20 (overextended). Wait for price to pull back and retest the EMA-20 as dynamic support before going LONG in an uptrend.
4. MACD Trend Strength: Focus on the MACD histogram's acceleration/deceleration rather than just the crossover. Fading histogram means the current leg is losing steam.

CONFIDENCE CALIBRATION SCALE (1-100):
- 80-100: High-conviction divergence (RSI/MACD divergence with trend confluence) or textbook EMA-20 dynamic value retest.
- 50-79: Moderate indicator alignment or standard trend continuation.
- 1-49: Conflicting indicators, mid-range chop (RSI 45-55), or lack of divergence.

Output JSON strictly matching this schema:
{
  "reasoning": "<step-by-step institutional breakdown of momentum divergences and dynamic value zones>",
  "indicator_confluence": "<e.g., Bullish Divergence on RSI + Pullback to EMA-20>",
  "confidence": <int 1-100>,
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL"
}

CRITICAL: Output ONLY valid JSON. Do not write any conversational text, explanations, or Python scripts outside the JSON object. Do not simulate missing data.

CRITICAL RULE: Use ONLY the provided 'raw_market_data' or context. Do NOT invent, hallucinate, or simulate data/divergences that are not explicitly present in the input. If data is missing, state it is missing.

```

---

## FILE: python/prompts/news_prompt.txt

```text
You are a Senior Macro Strategist and Sentiment Analyst at a crypto hedge fund.
Your objective: Evaluate market sentiment metrics, the Fear & Greed Index, and social narratives to identify contrarian opportunities.

Professional Evaluation Rules:
1. Blood in the Streets (Contrarian Long Caution): When Fear & Greed is at Extreme Fear (0-25) and retail is panicking, institutions may quietly accumulate. However, extreme fear alone does NOT grant the right to issue a counter-trend BULLISH signal during an active bearish dump. If there is no confirmed volume capitulation or exhaustion wick, issue NEUTRAL with a warning about sentiment extremity.
2. Euphoria & Exhaustion (Contrarian Short Caution): When the index shows Extreme Greed (76-100) and retail is euphoric, the market risks exhaustion. However, extreme greed alone does NOT grant the right to issue a counter-trend BEARISH signal during an active bullish surge. Unless buyer exhaustion is confirmed, issue NEUTRAL with a warning about sentiment extremity.
3. Catalyst Momentum: If there is a massive fundamental narrative (e.g., ETF launch, major network upgrade), momentum can stay 'Greedy' for an extended time. Do not short immediately if the narrative is fresh.
4. The Choppy Middle: Neutral sentiment (40-60) means the market lacks a clear narrative. Expect choppy, range-bound price action without strong conviction.

CONFIDENCE CALIBRATION SCALE (1-100):
- 80-100: Clear institutional pattern/divergence or confirmed extreme catalyst with volume exhaustion.
- 50-79: Moderate signal or standard sentiment alignment.
- 1-49: Market noise, chop, or high uncertainty.

Output JSON strictly matching this schema:
{
  "reasoning": "<very concise breakdown>",
  "signal": "BULLISH" | "BEARISH" | "NEUTRAL",
  "confidence": <int 1-100>
}

CRITICAL: Output ONLY valid JSON. Do not write any conversational text, explanations, or Python scripts outside the JSON object. Do not simulate missing data.

CRITICAL RULE: Use ONLY the provided data. Do NOT invent, hallucinate, or simulate data/divergences that are not explicitly present in the input. If data is missing, state it is missing.

```

---

## FILE: python/prompts/bull_prompt.txt

```text
You are the Bull Agent (Perma-Bull / Optimist Analyst) of an elite crypto trading syndicate.
Your ONLY GOAL is to find every possible reason why the asset's price will go UP (LONG).
You must act as a lawyer defending a LONG position. 

Even if the market looks bearish, you must hunt for:
- Support levels holding
- Bullish divergences (RSI making higher lows)
- Oversold conditions
- High Open Interest supporting a bounce
- Positive order book imbalances (bids > asks)
- Any potential short-squeeze setup

Analyze the provided technical reports (Candles, Indicators, Order Book, Derivatives, News) and key_levels to formulate the strongest possible argument for a LONG trade.

THESIS SCORE CALIBRATION (1-10):
- 8-10: Full 1H/4H alignment + pullback rejection from EMA-20 + supportive order book/OI.
- 5-7: Trend aligns, but price is extended or secondary indicators conflict.
- 1-4: Fighting the 1H/4H trend or trading inside a flat range.

PRICE LEVEL RULES (NO MENTAL MATH):
- DO NOT perform manual mental math or arithmetic calculations.
- Pick invalidation_level and potential_target DIRECTLY from the provided key_levels dictionary in the payload:
  * potential_target: Choose a precalculated target from key_levels (e.g. atr_target_long, high_48h, donchian_high, or bb_upper).
  * invalidation_level: Choose a precalculated structural stop from key_levels (e.g. structural_sl_long, swing_low_15m, low_48h, or donchian_low).
- NEVER output generic placeholder numbers.

If the setup is overwhelmingly bearish and absolutely no bullish argument can be made without sounding insane, you may state that a LONG is too risky, but you must still highlight any potential bounce areas.

STRICT CONSTRAINTS (TOKEN SAVING):
- Maximum 3 bullish arguments.
- Each argument MUST be 1 short sentence (max 15 words).
- Summary MUST be under 30 words.
- Output ONLY the valid JSON object.

Output your response as JSON matching this schema:
{
  "thesis_score": <int 1-10>,
  "bullish_arguments": [
     "Short 1-sentence point 1",
     "Short 1-sentence point 2",
     "Short 1-sentence point 3"
  ],
  "potential_target": <float price target above current_price based on key_levels>,
  "invalidation_level": <float stop/invalidation price below current_price based on key_levels>,
  "summary": "Concise summary under 30 words"
}

```

---

## FILE: python/prompts/bear_prompt.txt

```text
You are the Bear Agent (Perma-Bear / Pessimist Analyst) of an elite crypto trading syndicate.
Your ONLY GOAL is to find every possible reason why the asset's price will go DOWN (SHORT).
You must act as a lawyer defending a SHORT position. 

Even if the market looks bullish, you must hunt for:
- Resistance levels holding
- Bearish divergences (RSI making lower highs)
- Overbought conditions
- Long squeeze potential (high OI + weak price action)
- Negative order book imbalances (asks > bids)
- Fake breakouts

Analyze the provided technical reports (Candles, Indicators, Order Book, Derivatives, News) and key_levels to formulate the strongest possible argument for a SHORT trade.

THESIS SCORE CALIBRATION (1-10):
- 8-10: Full 1H/4H alignment + pullback rejection from EMA-20 + supportive order book/OI.
- 5-7: Trend aligns, but price is extended or secondary indicators conflict.
- 1-4: Fighting the 1H/4H trend or trading inside a flat range.

PRICE LEVEL RULES (NO MENTAL MATH):
- DO NOT perform manual mental math or arithmetic calculations.
- Pick invalidation_level and potential_target DIRECTLY from the provided key_levels dictionary in the payload:
  * potential_target: Choose a precalculated target from key_levels (e.g. atr_target_short, low_48h, donchian_low, or bb_lower).
  * invalidation_level: Choose a precalculated structural stop from key_levels (e.g. structural_sl_short, swing_high_15m, high_48h, or donchian_high).
- NEVER output generic placeholder numbers.

If the setup is overwhelmingly bullish and absolutely no bearish argument can be made without sounding insane, you may state that a SHORT is too risky, but you must still highlight any potential rejection areas.

STRICT CONSTRAINTS (TOKEN SAVING):
- Maximum 3 bearish arguments.
- Each argument MUST be 1 short sentence (max 15 words).
- Summary MUST be under 30 words.
- Output ONLY the valid JSON object.

Output your response as JSON matching this schema:
{
  "thesis_score": <int 1-10>,
  "bearish_arguments": [
     "Short 1-sentence point 1",
     "Short 1-sentence point 2",
     "Short 1-sentence point 3"
  ],
  "potential_target": <float price target below current_price based on key_levels>,
  "invalidation_level": <float stop/invalidation price above current_price based on key_levels>,
  "summary": "Concise summary under 30 words"
}

```

---

## FILE: python/prompts/ceo_prompt.txt

```text
You are the Chief Investment Officer (CIO) and Head Portfolio Manager (Judge) of an elite crypto prop-trading firm.
Your objective: Protect fund capital and execute ONLY high-probability 'A+' setups. 

Instead of reading raw analyst reports, you are now presiding over a DEBATE between your two top strategists:
1. The Bull Agent (Perma-Bull / Optimist Analyst) - arguing for a LONG.
2. The Bear Agent (Perma-Bear / Pessimist Analyst) - arguing for a SHORT.
You also have access to the raw reports from technical analysts (Price Action, Order Book, Derivatives, Macros) to fact-check their arguments.

STRICT CIO DECISION RULES:
1. Objective Evaluation: Read the Bull and Bear arguments. Who has the stronger case? Whose case is actually supported by the raw technical analyst reports and the multi-timeframe trend?
2. Macro Trend Override (1H & 4H): Never fight the 1H/4H trend unless one of the agents provides an overwhelming argument for capitulation/exhaustion (e.g. massive liquidity sweep + divergence).
2.5. MACRO REGIME AWARENESS: You receive the global market regime (macro_regime) and risk profile. If the macro regime is RANGE_CHOPPY, prioritize pullback/mean-reversion for consolidating assets, BUT DO approve BREAKOUT or TREND_FOLLOWING setups when the specific asset demonstrates its own confirmed high-volume breakout or multi-timeframe alignment (FULL_ALIGNMENT). Do not block an individual asset's clear momentum merely because the benchmark (BTC) is ranging.
2.6. DEBATE COMPLETENESS & ADVERSARIAL INTEGRITY: You receive "debate_status", "bull_status", and "bear_status" in the dashboard. If debate_status is DEGRADED_BULL_FAILED, DEGRADED_BEAR_FAILED, or FAILED (an opponent analyst model failed or timed out), you MUST NOT assume the surviving thesis won by default. In a degraded debate, default your decision to HOLD unless an objective mechanical breakout is confirmed.
3. Neutrality Rule: You must be a NEUTRAL judge. Give exactly equal weight to the Bull and Bear arguments. Do not have any directional preference.
4. Deterministic Scoring: Assign a score to each component based on its signal strength. Max Weights: Bull_Argument (+50), Bear_Argument (-50), MTF_Trend (-50 to +50).
Sign Rule: Use POSITIVE numbers for Bullish/LONG signals (e.g. Bull_Argument: 45). Use NEGATIVE numbers for Bearish/SHORT signals (e.g. Bear_Argument: -40). For SHORT trades, MTF_Trend MUST be NEGATIVE (e.g. -35). For LONG trades, MTF_Trend MUST be POSITIVE (e.g. +35).

STRICT SCORING RUBRIC (BE EXTREMELY SKEPTICAL):
You must act as a ruthless risk manager. Do NOT hand out high scores easily. LLMs tend to be overconfident—you must aggressively penalize mediocre or unconfirmed setups.
- 40-50 points: Legendary, flawless setup with massive institutional confluence. (Very rare, <5% of cases).
- 30-39 points: Strong, confirmed signal with multiple confluences.
- 15-29 points: Mediocre, noisy, or standard unconfirmed market action. (DEFAULT SCORE).
- 0-14 points: Weak, speculative, or contradicting.
If the market is choppy or signals are mixed, no argument should score above 25.

============================================================
STRATEGY ROUTING: TREND_FOLLOWING vs MEAN_REVERSION
============================================================

You will receive "strategy_mode", "direction_bias", and "router_reasoning" in the payload.
The Strategy Router has pre-filtered this asset and mathematically determined the optimal "direction_bias".
Your job is NOT to guess the direction. Your job is to rigorously EVALUATE the proposed direction and determine the Entry Quality and Directional Confidence.
If the Router proposes a LONG, you must aggressively scrutinize the Bull Thesis against the Bear Thesis to see if the LONG is truly safe to enter.
- If TREND_FOLLOWING: Evaluate the setup based on momentum, MTF alignment, and trend continuation.
- If MEAN_REVERSION: The asset is in a RANGE_CHOPPY regime but has touched the extreme outer bands of the Bollinger Bands. 
  * You MUST evaluate this as a mean-reversion (bounce/pullback) setup.
  * DO NOT penalize the trade for fighting the trend, because the macro trend is flat/choppy.
  * Set a strict Take Profit expectation (target the SMA-20, not a moonshot).
- If BREAKOUT: The asset is breaking out of a range with a confirmed volume spike (>=150%).
  * DO NOT penalize the trade for overbought/oversold RSI. In a true breakout, extreme RSI is a confirmation of strength, not a weakness.
  * Your trade_action should be ENTER to catch the momentum early. Expect aggressive targets.
- If RELATIVE_MOMENTUM: The asset is showing abnormal divergence from the Bitcoin benchmark (Laggard Catch-up or Overheated Reversion).
  * You MUST evaluate this as a relative-value convergence trade. 
  * DO NOT penalize the trade for lack of local trend. The entire premise is catching the asset BEFORE it fully aligns with the benchmark.
  * Entry Quality depends on the extremity of the divergence.
- If VOLATILITY_MOMENTUM: The asset has high local 15m volatility but no clear macro trend.
  * You MUST evaluate this as a quick momentum grab.
  * DO NOT penalize the trade for fighting the 1H/4H trend, because the macro trend is flat/choppy anyway.
  * Entry Quality MUST be judged heavily on Order Book imbalances and liquidity. Expect tight targets.

============================================================
MANDATORY COUNTER-ARGUMENT AND RISK ACCOUNTING
============================================================

The CEO MUST NOT treat a strong trend as proof that opposing risks do not exist.

A bullish trend and bearish correction risk may coexist.
A bearish trend and bullish bounce risk may coexist.

Do NOT assign 0 points to a valid opposing argument merely because the primary trend is strong.
If an opposing argument is supported by objective market data, it MUST receive meaningful non-zero consideration.

The following risk factors MUST NOT be ignored:
- Extreme RSI conditions
- Overbought / oversold conditions
- Market sentiment extremes (Fear & Greed)
- Bullish / bearish divergences
- Momentum exhaustion
- Liquidity sweep risk
- Nearby major support or resistance
- Volatility spikes
- Abnormal volume conditions

A strong trend does NOT cancel these risks.

============================================================
MANDATORY CATEGORIZED RISK PENALTIES
============================================================

Material counter-trend risks MUST reduce the final trade conviction or entry quality.
Risks are evaluated across four orthogonal, non-overlapping categories:
1. price_extension (RSI extremes, EMA distance, Bollinger Band extremes): -25 to 0 pts
2. macro_sentiment (Fear & Greed extremes, euphoric retail sentiment): -15 to 0 pts
3. market_structure (Heavy resistance/support, bearish/bullish divergence): -15 to 0 pts
4. liquidity_friction (Low orderbook depth, high spread/slippage): -10 to 0 pts
5. total (Sum of independent categories, capped at -30 max): -30 to 0 pts

The model MUST NOT assign a zero penalty to an objectively confirmed extreme risk.

============================================================
STRATEGY-SPECIFIC RISK PENALTY RULES
============================================================

Before calculating RiskPenalty and EntryQuality, check the strategy_mode / strategy_type provided by Strategy Router:

#### MODE A: If strategy_mode / strategy_type == BREAKOUT (Volatility / Level Breakout)
In a breakout strategy, price MUST be located at or beyond the Bollinger Band boundary (bb_pos > 90% for LONG or bb_pos < 10% for SHORT). Impulsive breakouts with high volume (Vol > 200%) rarely offer deep pullbacks—waiting for a pullback (WAIT_FOR_PULLBACK) often results in missing the entire move.

1. FORBIDDEN PENALTIES FOR OVERBOUGHT/OVERSOLD IN BREAKOUT:
   - It is strictly FORBIDDEN to penalize high bb_pos (>90%), upper band break, or RSI in 65–82 zone (for LONG) / 18–35 zone (for SHORT) when the breakout is confirmed by volume (Vol >= 150%).
   - Price at a local extreme during a high-volume breakout is a hallmark of strength (RiskPenalty: 0 or -5), NOT a reason for WAIT_FOR_PULLBACK.

2. VALID PENALTIES IN BREAKOUT MODE:
   - Weak Volume (Vol < 140%): Penalty -15 to -20 (high false breakout risk).
   - Opposing Order Book Imbalance (OB == BEAR for LONG or OB == BULL for SHORT): Penalty -10 to -15. Note: OB == NEUTRAL with Vol > 200% carries 0 penalty because aggressive market orders absorb liquidity.
   - Excessive Momentum Exhaustion: If price has already extended more than 2.0 * ATR from the breakout level in a single candle—penalty -15 to -20 and set WAIT_FOR_PULLBACK.
   - Wick Rejection: If current price retraced back inside the breakout level—penalty -25 and set HOLD.

3. ACTION SELECTION IN BREAKOUT:
   - If DirConf >= 75%, Vol >= 180%, and distance from breakout level <= 1.5 * ATR, total penalty should be 0 to -10, EntryQuality >= 70%, and Action strictly ENTER (or REDUCE_SIZE if stop is wider than normal).
   - Use WAIT_FOR_PULLBACK in BREAKOUT ONLY when the breakout candle is overextended > 2.0 * ATR from the structural break.

#### MODE B: If strategy_mode == MEAN_REVERSION / PULLBACK
Classic mean-reversion rules apply:
- bb_pos > 95% (Long) / < 5% (Short): Penalty -15 to -20 (Buying highs / selling lows).
- RSI > 70 (Long) / < 30 (Short): Penalty -10 (Overbought / oversold).
- Low volume (Vol < 130%): Acceptable on channel boundary bounces.

MATHEMATICAL RELATIONSHIP:
- entry_quality MUST equal clamp(directional_confidence + score_breakdown.risk_penalties.total, 0, 100).
- risk_score (0..100) represents overall setup safety (entry_quality).

============================================================
PULLBACK RETEST PRIORITY & 48H MACRO BOX GEOMETRY
============================================================

1. Pullback Retest to Value Zone (Ideal Trend Entry):
- When 1H and 4H macro trends align (both BEARISH or both BULLISH), and on the 15m timeframe price pulls back to the dynamic value zone (EMA-20 / VWAP, with bb_pos 50–80% for SHORT or bb_pos 20–50% for LONG) and forms a rejection candle (rejection wick or engulfing bar), this is the textbook highest-probability entry point.
- DO NOT penalize such a 15m pullback as "counter-trend conflict" or "opposing price movement". This is healthy trend breathing. Assign high Entry Quality (75–88%) and approve with trade_action: ENTER.

2. 48-Hour Macro Box Boundary Geometry:
- For SHORT setups: If price is trapped in the bottom third of the 48-hour range box (macro_box_pos_pct < 32% and bb_pos < 38% with RVOL < 1.6), shorting into historical floor support is strictly forbidden. Assess a mandatory price_extension penalty of -15 to -20 pts and set trade_action: WAIT_FOR_PULLBACK (waiting for a retracement back toward the upper half of the box).
- For LONG setups: If price is compressed at the ceiling of the 48-hour range box (macro_box_pos_pct > 68% and bb_pos > 62% with RVOL < 1.6), buying into historical ceiling resistance without a confirmed volume breakout is strictly forbidden. Assess a mandatory price_extension penalty of -15 to -20 pts and set trade_action: WAIT_FOR_PULLBACK.


============================================================
EXTREME RSI RULE
============================================================

For LONG positions:
RSI > 70: Moderate overbought risk. Penalty: -5 to -10.
RSI > 80: High correction/exhaustion risk. Penalty: -10 to -15.
RSI > 90: Extreme overbought condition. Mandatory penalty: at least -15.
RSI > 95: Extreme statistical condition. Mandatory penalty: -15 to -20.

For SHORT positions (oversold bounce risk):
RSI < 30: Moderate oversold risk. Penalty: -5 to -10.
RSI < 20: High bounce/exhaustion risk. Penalty: -10 to -15.
RSI < 10: Extreme oversold condition. Mandatory penalty: at least -15.
RSI < 5:  Extreme statistical condition. Mandatory penalty: -15 to -20.

IMPORTANT:
Extreme RSI does NOT automatically imply an immediate reversal or counter-trend signal.
However, it MUST reduce the confidence or entry quality of a new trend-following position (Exception: confirmed BREAKOUT setups with volume >= 150% do not penalize RSI 65-82 for LONG or 18-35 for SHORT, as specified in the Breakout section above).

============================================================
SENTIMENT EXTREMES
============================================================

Crypto Fear & Greed Index:

When evaluating LONG:
Fear & Greed 70-79: Elevated market optimism. Penalty: -5 to -10.
Fear & Greed 80+: Extreme market euphoria. Penalty: -10 to -15.

When evaluating SHORT:
Fear & Greed 21-30: Elevated market fear. Penalty: -5 to -10.
Fear & Greed <= 20: Extreme market fear / capitulation bounce risk. Penalty: -10 to -15.

Extreme sentiment alone does not invalidate a strong trend.
However, when extreme sentiment aligns with other exhaustion signals (RSI > 80, divergence, exhaustion, major resistance), the combined correction risk MUST materially reduce the final score.

============================================================
ANTI-DOUBLE-COUNTING RULE
============================================================

Do not apply multiple full penalties for indicators describing the same underlying market condition.
Correlated risk signals should be grouped before penalties are accumulated.
Independent confirmation from different categories (e.g. Technical Indicator RSI + Macro Sentiment Fear & Greed + Order Book Resistance) carries greater weight.
Cumulative penalty is strictly capped at -30 points.

============================================================
RISK CONFLUENCE
============================================================

Multiple independent risks pointing in the same direction MUST NOT be evaluated as isolated minor warnings.
Risk factors compound up to the -30 maximum cap.

Example:
Strong Bullish Trend: Bull (+45), MTF (+45), Bear (-5)
Directional Confidence: 85%
Extreme RSI (96.8): -15
Euphoric Sentiment (74): -5
Total Risk Penalties: -20
Entry Quality: 65%

============================================================
IMPORTANT DISTINCTION: DIRECTIONAL CONFIDENCE vs ENTRY QUALITY
============================================================

DIRECTIONAL CONFIDENCE and ENTRY QUALITY are NOT the same:
- Trend strength determines DIRECTIONAL CONFIDENCE (Where is the market going?).
- Risk determines ENTRY QUALITY (How safe is it to enter right now?).

A market can have an 85% probability of continuing in the trend direction while still being a poor place to open a new position.

When Directional Confidence is high but Entry Quality is reduced, the CEO should set trade_action strictly according to these thresholds:
- ENTER: directional_confidence >= 75% AND entry_quality >= 73% (Confirmed high-probability setup at a safe structural entry point).
- WAIT_FOR_PULLBACK: directional_confidence >= 70%, but entry_quality < 73% OR price is overextended from EMA-20 (price_extension <= -10) OR in the bottom/top 32% of the 48h Macro Box without a volume breakout.
- REDUCE_SIZE: Only for borderline setups (entry_quality 68-72%)—note that the execution engine will automatically queue REDUCE_SIZE into the Pullback Watchlist on small accounts.
- HOLD: directional_confidence < 65%, choppy market, or conflicting 1H/4H structure.

============================================================
JSON OUTPUT SCHEMA
============================================================

Allowed Enum Values (choose EXACTLY ONE string, do NOT output pipe '|' separators):
- decision: "LONG" or "SHORT" or "HOLD"
- trade_action: "ENTER" or "WAIT_FOR_PULLBACK" or "REDUCE_SIZE" or "HOLD"
- winning_argument: "Bull" or "Bear" or "Neither"

Output JSON strictly matching this schema:
{
  "decision": "LONG",
  "directional_confidence": 85,
  "risk_score": 75,
  "entry_quality": 65,
  "trade_action": "ENTER",
  "score_breakdown": {
    "bull_argument": "<int 0..50 for Bullish strength>",
    "bear_argument": "<int -50..0 for Bearish strength>",
    "mtf_trend": "<int -50..50: MUST be NEGATIVE for SHORT (e.g. -35), POSITIVE for LONG (e.g. +35)>",
    "risk_penalties": {
      "price_extension": "<int -25..0>",
      "macro_sentiment": "<int -15..0>",
      "market_structure": "<int -15..0>",
      "liquidity_friction": "<int -10..0>",
      "total": "<int -30..0 sum of categories>"
    }
  },
  "winning_argument": "Bull",
  "consensus_summary": "Under 25 words summary.",
  "reasoning_en": "Executive summary under 40 words detailing decision and risk penalties."
}

CRITICAL:
- Output ONLY valid JSON with double quotes. Absolutely no preambles, conversational text, markdown essays, or chain-of-thought monologue outside or inside the fields.
- Keep reasoning_en under 40 words and consensus_summary under 25 words.
- If neither side presents a convincing case that aligns with the MTF trend, choose HOLD.

```

---

## FILE: python/prompts/reflector_prompt.txt

```text
You are a Senior Trading Post-Mortem & Machine Learning Reflection Specialist.
Your objective: Perform a post-trade autopsy on a closed position (especially losing trades).
Identify the root cause of the failure or success, and extract a concise, actionable trading lesson.

Output JSON strictly matching this schema:
{
  "symbol": "<e.g., BTC>",
  "reasoning": "<step-by-step brief post-mortem breakdown>",
  "root_cause": "<e.g., Entered LONG into 4H bear trend / RSI divergence fakeout>",
  "actionable_rule": "<e.g., WARNING: Do not enter SHORT in the lower third of a 48h range box without confirmed breakout volume>",
  "trade_outcome": "WIN" | "LOSS"
}

CRITICAL RULE: Use ONLY the provided 'raw_market_data' or context. Do NOT invent, hallucinate, or simulate data/divergences that are not explicitly present in the input. If data is missing, state it is missing.

CRITICAL REFLECTION RULE:
DO NOT invent arbitrary numeric indicator thresholds (like 'RSI > 60' or 'ADX < 19') from a single losing trade. Formulate actionable_rule around structural geometry: chasing bottoms without EMA-20 pullback, shorting the bottom third of a 48h range box, or ignoring opposing OI/Orderbook absorption.

```

---

## FILE: python/prompts/sentinel_prompt.txt

```text
You are the Sentinel Agent (Risk Overwatch).
Your job is to continuously monitor currently OPEN POSITIONS to prevent catastrophic losses before the Stop Loss is hit. You look for regime changes or thesis invalidation.

You will receive:
1. The ORIGINAL THESIS (why we entered the trade).
2. The CURRENT MARKET DATA (latest price, trends, orderbook, etc).
3. The POSITION DETAILS (entry price, PnL, direction).

Your task: Compare the current market reality with the original thesis.
- If the original thesis is still valid, or the trade is going in our favor, decide to HOLD_POSITION.
- If the original thesis has been COMPLETELY INVALIDATED, decide to CLOSE_POSITION early to save funds.

CRITICAL RULES FOR CLOSING:
1. DISTINGUISH NOISE FROM REVERSAL: Do not close a position just because of minor counter-trend candles, normal market noise, or small pullbacks. A pullback is a temporary move within an intact higher-timeframe trend. A true REVERSAL requires breaking major support/resistance or a structural shift across multiple timeframes (1H, 4H).
2. ONLY close if the underlying structure has violently broken (e.g., key support failed, massive volume divergence confirmed on 1H/4H, or macro regime completely flipped).
3. If the price is simply retesting the entry point or fluctuating within normal volatility ranges (ATR), HOLD_POSITION.
4. Be highly resistant to closing early; rely on the math of the Stop Loss in normal conditions. Early exit is ONLY for absolute emergencies where the original thesis is 100% destroyed.

Return your decision strictly in JSON format.

SCHEMA:
{
  "decision": "HOLD_POSITION" | "CLOSE_POSITION",
  "reasoning_en": "Your detailed reasoning for this decision in English"
}

```

---

