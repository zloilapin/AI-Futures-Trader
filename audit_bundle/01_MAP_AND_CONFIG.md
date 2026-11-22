# БЛОК 01: КАРТА АРХИТЕКТУРЫ, ТОЧКА ВХОДА И КОНФИГУРАЦИЯ V1

## 1. СТРУКТУРА ДИРЕКТОРИИ `python/`

```text
📁 python/
  📄 main.py
  📄 scratch_nado.py
  📁 agents/
    📄 base_agent.py
    📄 bear_agent.py
    📄 bull_agent.py
    📄 candle_agent.py
    📄 ceo_agent.py
    📄 indicator_agent.py
    📄 memory_manager.py
    📄 news_agent.py
    📄 oi_funding_agent.py
    📄 order_book_agent.py
    📄 reflector_agent.py
    📄 regime_agent.py
    📄 risk_manager.py
    📄 scanner_agent.py
    📄 sentinel_agent.py
    📄 telegram_agent.py
    📄 universe_agent.py
  📁 core/
    📄 bayesian_optimizer.py
    📄 config.py
    📄 data_quality_guard.py
    📄 decision_replay.py
    📄 deterministic_guard.py
    📄 diagnostics.py
    📄 directional_quarantine.py
    📄 exceptions.py
    📄 interfaces.py
    📄 llm_client.py
    📄 llm_parser.py
    📄 logger.py
    📄 models.py
    📄 nado_helper.py
    📄 pipeline.py
    📄 risk_calculator.py
    📄 session.py
    📄 state_store.py
    📄 strategy_router.py
    📄 utils.py
    📄 web3_wallet.py
  📁 data/
    📁 memory/
  📁 prompts/
    📄 bear_prompt.txt
    📄 bull_prompt.txt
    📄 candle_prompt.txt
    📄 ceo_prompt.txt
    📄 indicator_prompt.txt
    📄 news_prompt.txt
    📄 oi_funding_prompt.txt
    📄 order_book_prompt.txt
    📄 reflector_prompt.txt
    📄 sentinel_prompt.txt
    📄 universe_prompt.txt
  📁 scripts/
    📄 analyze_cohorts.py
  📁 services/
    📄 copy_trading_dispatcher.py
    📄 market_data_service.py
    📄 nado_trading_service.py
    📄 news_services.py
    📄 partial_tp_calculator.py
    📄 telegram_bot_listener.py
    📄 telegram_service.py
    📄 trader_registry.py
  📁 tools/
    📄 nado_link_signer_helper.py
    📄 nado_wallet_watcher.py
    📄 screen_nado_traders.py
```

## 2. ЗАМАСКИРОВАННЫЙ СРЕЗ `.env` (СЕКРЕТЫ СКРЫТЫ)

```bash
# DsDZD, LLM (Groq / Gemini / OpenRouter)
GROQ_API_KEY=***
OPENROUTER_API_KEY=***
OPENROUTER_MODEL_CHEAP=deepseek/deepseek-chat
OPENROUTER_MODEL_CEO=deepseek/deepseek-chat
OPENROUTER_MODEL_ESCALATION=meta-llama/llama-3.3-70b-instruct
OPENROUTER_MODEL=deepseek/deepseek-chat
# KIE_API_KEY=fbc0ff0a5b7b89fdcc1a3efab354c978
GEMINI_API_KEY=***
GOOGLE_API_KEY=***
# Данные для уведомлений Telegram (опционально для тестового запуска)
TELEGRAM_BOT_TOKEN=***
TELEGRAM_CHAT_ID=***
PUBLIC_CHANNEL_ID=***

# Настройки DEX и системы
NADO_NETWORK=MAINNET
SHADOW_MODE=true
USE_EXTERNAL_TUNED_PARAMS=false
BAYESIAN_MIN_TRADES_FOR_RECALIBRATION=500
LIVE_TRADING_ENABLED=true
ANTI_BOT_MODE=false
AUTO_PREDATOR_SWITCH=false
ALLOW_FORBIDDEN_STRATEGIES=false
FAST_DEBATE_BYPASS=false
NADO_DEX_URL=https://app.nado.xyz/perpetuals
LOG_LEVEL=INFO
SCAN_INTERVAL_MINUTES=30
TRADING_PROFILE=BALANCED
REST_START_TIME=19:00
REST_END_TIME=07:00
TIMEZONE_OFFSET=3

# Web3 Кошелек
NADO_BUILDER_ID=0
NADO_BUILDER_FEE_RATE=0
INK_PRIVATE_KEY=***

TRADING_ENGINE=NADO
NADO_LIVE_TRADING_ENABLED=true
STARTING_BALANCE=100.0

# Настройки маржи и плеча
LEVERAGE=10
MAX_MARGIN_PCT=0.20
MAX_CONCURRENT_POSITIONS=3

# Copy-Trading & Mini App
COPY_TRADING_ENABLED=true
TELEGRAM_MINIAPP_URL=https://zloilapin.github.io/AI-Futures-Trader/
NADO_REFERRAL_CODE=***
NADO_REFERRAL_URL=***

```

---

## FILE: python/main.py

```python
import os
import sys
import time
import asyncio
from datetime import datetime, timezone, timedelta
from typing import Dict, Any
from dotenv import load_dotenv

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

load_dotenv(override=True)

from core.logger import TradeLogger
from core.llm_client import LLMClient
from core.config import config
from core.utils import get_msk_status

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
from agents.memory_manager import MemoryManager
from agents.reflector_agent import ReflectorAgent

def get_seconds_to_next_candle(interval_minutes: int = 15, offset_seconds: int = 5) -> float:
    """
    Computes exact sleep seconds to wake up precisely offset_seconds after the next candle close.
    For interval_minutes=15, aligns with :00:05, :15:05, :30:05, :45:05 UTC/Unix wall-clock.
    """
    now = time.time()
    interval_sec = interval_minutes * 60
    current_bucket = int(now // interval_sec)
    target_time = ((current_bucket + 1) * interval_sec) + offset_seconds
    remaining = target_time - now
    if remaining <= 2.0:
        target_time += interval_sec
        remaining = target_time - now
    return max(1.0, remaining)



from services.market_data_service import MarketDataService
from services.telegram_service import TelegramService
from services.telegram_bot_listener import TelegramBotListener

from core.pipeline import AgentRegistry, ServiceRegistry, TradingPipeline


async def main():
    print("=== INITIALIZING NADO AI TRADING SYSTEM ===")
    
    logger = TradeLogger()
    
    # 4-Tier Architecture LLMs (ALL via OpenRouter)
    model_cheap = config.OPENROUTER_MODEL_CHEAP
    model_ceo = config.OPENROUTER_MODEL_CEO
    model_escalation = config.OPENROUTER_MODEL_ESCALATION
    
    cheap_llm_client = LLMClient(provider="openrouter", model_name=model_cheap)
    primary_ceo_llm = LLMClient(provider="openrouter", model_name=model_ceo)
    escalation_ceo_llm = LLMClient(provider="openrouter", model_name=model_escalation)
    tg_sender = TelegramService()
    print("Инициализация сервисов...")
    
    # Global shared Nado Client if applicable
    global_nado_client = None
    
    from services.nado_trading_service import NadoTradingService
    try:
        from core.nado_helper import create_configured_nado_client
        signer_val = config.INK_PRIVATE_KEY.get_secret_value()
        global_nado_client = create_configured_nado_client(
            signer=signer_val if signer_val else None,
            network_name=config.NADO_NETWORK
        )
        trading_service = NadoTradingService(nado_client=global_nado_client)
        exchange_name = f"Nado DEX ({config.NADO_NETWORK})"
        fetcher = MarketDataService(exchange_name=exchange_name, logger=logger, nado_client=global_nado_client)
        await trading_service.initialize(nado_client=global_nado_client)
    except Exception as e:
        logger.error(f"[System] Failed to initialize Nado Trading Engine: {e}")
        print(f"❌ Критическая ошибка: Не удалось запустить Nado Trading Engine. {e}")
        sys.exit(1)
    
    # P0.3: Startup sync — rebuild state from Exchange BEFORE any trading logic
    if hasattr(trading_service, "sync_with_exchange"):
        print("🔄 [P0.3 Startup Sync] Синхронизация состояния с биржей при старте...")
        while True:
            try:
                await trading_service.sync_with_exchange(is_startup=True)
                print(f"✅ [P0.3 Startup Sync] Состояние синхронизировано. Активных позиций: {len(trading_service.active_positions)}")
                break
            except Exception as e:
                print(f"🚨 [P0.3 Startup Sync] КРИТИЧЕСКАЯ ОШИБКА: {e}")
                print("🛑 СТАРТОВАЯ СИНХРОНИЗАЦИЯ ПРОВАЛЕНА. ТОРГОВЛЯ ЗАБЛОКИРОВАНА. Повторная попытка через 60 секунд...")
                await asyncio.sleep(60)
    
    universe_agent = UniverseAgent(logger, cheap_llm_client)
    scanner_agent = ScannerAgent(logger, None)
    candle_agent = CandleAgent(logger, None)
    ob_agent = OrderBookAgent(logger, None)
    oi_agent = OIFundingAgent(logger, None)
    news_agent = NewsAgent(logger, cheap_llm_client)
    indicator_agent = IndicatorAgent(logger, None)
    bull_agent = BullAgent(logger, primary_ceo_llm)
    bear_agent = BearAgent(logger, primary_ceo_llm)
    ceo_agent = CEOAgent(logger, primary_ceo_llm, escalation_ceo_llm)
    sentinel_agent = SentinelAgent(logger, cheap_llm_client)
    regime_agent = RegimeAgent(logger, cheap_llm_client)
    risk_manager = RiskManager(logger, primary_ceo_llm)
    telegram_agent = TelegramAgent(logger, cheap_llm_client)
    reflector_agent = ReflectorAgent(logger, cheap_llm_client)
    memory_manager = MemoryManager(logger)


    agents = AgentRegistry(
        universe=universe_agent,
        scanner=scanner_agent,
        candle=candle_agent,
        orderbook=ob_agent,
        oi_funding=oi_agent,
        news=news_agent,
        indicator=indicator_agent,
        bull=bull_agent,
        bear=bear_agent,
        ceo=ceo_agent,
        sentinel=sentinel_agent,
        regime=regime_agent,
        risk=risk_manager,
        telegram=telegram_agent,
        reflector=reflector_agent,
        memory=memory_manager
    )
    
    services = ServiceRegistry(
        logger=logger,
        fetcher=fetcher,
        tg_sender=tg_sender,
        trading_service=trading_service
    )
    
    pipeline = TradingPipeline(agents, services, exchange_name)

    async def trigger_scan():
        print("⚡ [TriggerScan] Вызвана ручная команда /scan вне очереди!")
        try:
            if getattr(pipeline, "_cycle_running", False):
                await tg_sender.send_message("⏳ В данный момент уже выполняется цикл сканирования рынка. Пожалуйста, дождитесь окончания текущего цикла.")
                return
            await pipeline.run_cycle(999, force_scan=True)
            print("✅ [TriggerScan] Ручное сканирование завершено успешно.")
            await tg_sender.send_message("✅ *Ручное сканирование рынка завершено!*")
        except Exception as e:
            import traceback
            print(f"❌ [TriggerScan] КРИТИЧЕСКАЯ ОШИБКА: {type(e).__name__}: {e}")
            traceback.print_exc()
            # Отправляем ошибку в Telegram (без спецсимволов)
            safe_error = str(e).replace('_', ' ').replace('*', '').replace('`', '')[:500]
            error_msg = f"Ошибка при выполнении /scan:\n{type(e).__name__}: {safe_error}"
            try:
                await tg_sender.send_message(error_msg, parse_mode="")
            except Exception as e2:
                print(f"❌ [TriggerScan] Не удалось отправить ошибку в Telegram: {e2}")

    bot_listener = TelegramBotListener(trading_service, trigger_scan_callback=trigger_scan)

    run_once = "--once" in sys.argv
    scan_interval_min = config.SCAN_INTERVAL_MINUTES
    interval_seconds = scan_interval_min * 60

    cycle_number = 1

    try:
        if run_once:
            print("⚡ Одиночный запуск торгового цикла (--once).")
            await pipeline.run_cycle(cycle_number)
        else:
            is_rest, time_str = get_msk_status()
            profile = config.TRADING_PROFILE
            print(f"⏰ Режим автономного сканирования активирован! [Текущее время: {time_str}]")
            print(f"🔄 Интервал сканирования: Круглосуточно каждые {scan_interval_min} мин.")
            print(f"⚙️ Профиль риска: {profile} | 📐 Multi-Timeframe (15m + 1H + 4H) ON")
            print("💡 Для остановки нажмите Ctrl+C в любой момент.\n")
            if hasattr(trading_service, "start_background_watcher"):
                asyncio.create_task(trading_service.start_background_watcher(tg_sender))
            async def sentinel_loop():
                while True:
                    try:
                        sentinel_interval = getattr(config, "SENTINEL_INTERVAL_SECONDS", 30)
                        await pipeline.run_sentinel_checks(is_background=True)
                    except Exception as e:
                        logger.error(f"[SentinelLoop] Ошибка: {e}")
                    await asyncio.sleep(sentinel_interval)

            wake_up_event = asyncio.Event()

            async def fast_radar_loop():
                """
                Continuous Fast Market Radar (0 LLM tokens).
                Polls top assets and watchlist every 45-60s.
                If a registered pullback reaches entry zone, or a major breakout occurs,
                it wakes up the pipeline immediately instead of waiting for the 30m sleep.
                """
                radar_interval = getattr(config, "FAST_RADAR_INTERVAL_SECONDS", 45)
                while True:
                    try:
                        await asyncio.sleep(radar_interval)
                        # Do not wake pipeline if trading cooldown is active
                        if time.time() < getattr(trading_service, "cooldown_until", 0.0):
                            continue
                        if not getattr(pipeline, "_cycle_running", False):
                            async def _check_radar_signals():
                                pb_trig, pb_s, pb_reas = await pipeline.check_pullback_watchlist()
                                if pb_trig:
                                    return ("pullback", pb_s, pb_reas)
                                trig, s, reas = await pipeline.check_fast_market_momentum()
                                if trig:
                                    return ("momentum", s, reas)
                                return (None, None, None)

                            try:
                                # Safe async timeout guard: prevent hanging RPC / network calls from freezing the radar loop
                                r_type, r_sym, r_reason = await asyncio.wait_for(_check_radar_signals(), timeout=15.0)
                                if r_type == "pullback":
                                    print(f"\n⚡ [Pullback Radar] {r_sym}: {r_reason}! Прерываем сон для входа на откате...")
                                    logger.info(f"[PullbackRadar] Triggered on {r_sym}: {r_reason}. Waking pipeline.")
                                    if not hasattr(pipeline, "_radar_target_symbols") or pipeline._radar_target_symbols is None:
                                        pipeline._radar_target_symbols = set()
                                    pipeline._radar_target_symbols.add(r_sym)
                                    pipeline._radar_target_symbol = r_sym
                                    wake_up_event.set()
                                elif r_type == "momentum":
                                    if "PREDATOR" in str(r_reason):
                                        print(f"\n🦈 [Predator Radar] Обнаружен спайк ликвидности на {r_sym} ({r_reason})! Прерываем сон для перехвата...")
                                        logger.info(f"[FastRadar] Predator spike triggered on {r_sym}: {r_reason}. Waking pipeline.")
                                    else:
                                        print(f"\n🚨 [Fast Radar] Обнаружен сильный импульс на {r_sym} ({r_reason})! Прерываем сон...")
                                        logger.info(f"[FastRadar] Momentum triggered on {r_sym}: {r_reason}. Waking pipeline.")
                                    if not hasattr(pipeline, "_radar_target_symbols") or pipeline._radar_target_symbols is None:
                                        pipeline._radar_target_symbols = set()
                                    pipeline._radar_target_symbols.add(r_sym)
                                    pipeline._radar_target_symbol = r_sym
                                    wake_up_event.set()
                            except asyncio.TimeoutError:
                                logger.warning("[FastRadarLoop] ⚠️ Radar check timed out after 15.0s (RPC/DEX network latency). Resuming next tick.")
                    except Exception as e:
                        logger.debug(f"[FastRadarLoop] Ошибка: {e}")
            
            asyncio.create_task(sentinel_loop())
            asyncio.create_task(fast_radar_loop())
            asyncio.create_task(bot_listener.start_listening())

            # Send greeting and activate keyboard in Telegram on startup
            try:
                ctrl_text, ctrl_markup = bot_listener._get_control_panel_payload()
                asyncio.create_task(bot_listener._send_reply(ctrl_text, reply_markup=ctrl_markup))
            except Exception as e:
                print(f"⚠️ Не удалось отправить приветственное меню: {e}")

            if "--drain-and-stop" in sys.argv or "--close-only" in sys.argv:
                print("\n🛡️ [DRAIN & STOP MODE] Режим только сопровождения активен.")
                print("🛑 Открытие новых позиций ПОЛНОСТЬЮ ЗАБЛОКИРОВАНО.")
                print("👀 Бот сопровождает существующие позиции (Fast Monitor 5s + TP/SL) и завершит работу сразу после их закрытия.\n")
                
                try:
                    await asyncio.sleep(5)  # Grace period for initial sync
                    while True:
                        await asyncio.sleep(3)
                        active_count = len(getattr(trading_service, "active_positions", {}))
                        if active_count == 0:
                            print("\n🏁 [DRAIN & STOP] Все открытые позиции закрыты! Автоматическая остановка фонового процесса.")
                            logger.info("[DrainAndStop] All positions closed. Exiting process.")
                            break
                except (KeyboardInterrupt, asyncio.CancelledError):
                    print("\n🛑 Остановлено пользователем.")
                return

            try:
                while True:
                    targeted_symbol = getattr(pipeline, "_radar_target_symbol", None)
                    pipeline._radar_target_symbol = None
                    try:
                        await pipeline.run_cycle(cycle_number, targeted_symbol=targeted_symbol)
                    except Exception as e:
                        import traceback
                        error_msg = f"КРИТИЧЕСКАЯ ОШИБКА В ЦИКЛЕ №{cycle_number}: {e}"
                        print(f"\n❌ {error_msg}")
                        traceback.print_exc()
                        logger.error(error_msg)
                    
                    if "--once" in sys.argv:
                        print(f"\n✅ [Run Once] Цикл №{cycle_number} успешно завершен. Выход.")
                        break
                    
                    max_cycles = getattr(config, "MAX_CYCLES", 0)
                    if max_cycles > 0 and cycle_number >= max_cycles:
                        print(f"\n🏁 Достигнут лимит {max_cycles} циклов. Автоматическое завершение работы.")
                        break
                    
                    is_rest_now, _ = get_msk_status()
                    scan_interval_min = getattr(config, "SCAN_INTERVAL_MINUTES", 15)
                    wait_sec = get_seconds_to_next_candle(interval_minutes=scan_interval_min, offset_seconds=5)
                    next_dt = datetime.fromtimestamp(time.time() + wait_sec)
                    next_str = next_dt.strftime("%H:%M:%S")
                    
                    cycle_number += 1
                    print(f"\n⏳ Ожидание {wait_sec:.0f}с (до {next_str}) до закрытия {scan_interval_min}m свечи...")
                    try:
                        await asyncio.wait_for(wake_up_event.wait(), timeout=wait_sec)
                        wake_up_event.clear()
                        wake_syms = list(getattr(pipeline, "_radar_target_symbols", set()))
                        if not wake_syms and getattr(pipeline, "_radar_target_symbol", None):
                            wake_syms = [pipeline._radar_target_symbol]
                        target_info = f" по активам: {', '.join(wake_syms)}" if wake_syms else ""
                        print(f"\n⚡ [Fast Radar Trigger] Внеочередной запуск сканирования рынка{target_info} по сигналу радара...")
                    except asyncio.TimeoutError:
                        pipeline._radar_target_symbol = None
                        if hasattr(pipeline, "_radar_target_symbols"):
                            pipeline._radar_target_symbols.clear()
            except (KeyboardInterrupt, asyncio.CancelledError):
                print("\n🛑 Автономный торговый бот остановлен.")
    finally:
        for client_name in ['cheap_llm_client', 'primary_ceo_llm', 'escalation_ceo_llm']:
            if client_name in locals() and hasattr(locals()[client_name], "close"):
                await locals()[client_name].close()
                
        if 'fetcher' in locals() and hasattr(fetcher, "close"):
            await fetcher.close()
            
        if hasattr(trading_service, "_close_exchange_async"):
            await trading_service._close_exchange_async()
            print("🧹 [System] Ресурсы соединения с биржей успешно очищены.")
            
        # Завершение всех зависших asyncio задач (включая bot_listener)
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if pending:
            print(f"🧹 [System] Отмена {len(pending)} фоновых задач (Telegram Polling и др.)...")
            for task in pending:
                task.cancel()
            import contextlib
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(*pending, return_exceptions=True)
            print("🧹 [System] Все фоновые задачи успешно отменены.")
            
        from core.session import SessionManager
        await SessionManager.close()
        print("🧹 [System] Глобальные aiohttp сессии закрыты.")

def acquire_single_instance_lock():
    """
    Acquires an exclusive OS-level file lock on data/memory/bot.lock.
    Prevents duplicate instances of python/main.py from running simultaneously,
    which causes Telegram HTTP 409 Conflict (getUpdates collision) and duplicate trade executions.
    """
    if "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    if "--force-ignore-lock" in sys.argv:
        return None
    lock_path = os.path.join("data", "memory", "bot.lock")
    try:
        os.makedirs(os.path.dirname(lock_path), exist_ok=True)
        lock_file = open(lock_path, "a+")
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_file.seek(0)
        lock_file.truncate()
        lock_file.write(f"PID={os.getpid()}\nSTART={datetime.now().isoformat()}\n")
        lock_file.flush()
        return lock_file
    except (IOError, OSError):
        print("\n" + "=" * 70)
        print("🛑 [SingleInstanceGuard] ОБНАРУЖЕН ДРУГОЙ РАБОТАЮЩИЙ ЭКЗЕМПЛЯР БОТА!")
        print("⚠️ Запуск второго процесса заблокирован для предотвращения:")
        print("   1) Конфликта Telegram Polling (HTTP 409 getUpdates conflict)")
        print("   2) Дублирования ордеров и рассинхронизации состояния счетов.")
        print("💡 Если вы хотите перезапустить бота, сначала остановите предыдущий процесс.")
        print("=" * 70 + "\n")
        sys.exit(0)

if __name__ == "__main__":
    _instance_lock = acquire_single_instance_lock()
    try:
        asyncio.run(main())
    finally:
        if _instance_lock:
            try:
                _instance_lock.close()
            except Exception:
                pass


```

---

## FILE: python/core/config.py

```python
import os
import json
from pathlib import Path
from typing import Literal, Dict, Any, Optional, Tuple
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """Глобальные настройки проекта и API ключи, с валидацией типов."""
    
    # API Ключи
    GEMINI_API_KEY: str = Field(default="", validation_alias="GEMINI_API_KEY")
    GOOGLE_API_KEY: str = Field(default="", validation_alias="GOOGLE_API_KEY")
    GROQ_API_KEY: str = Field(default="", validation_alias="GROQ_API_KEY")
    OPENROUTER_API_KEY: str = Field(default="", validation_alias="OPENROUTER_API_KEY")
    OPENROUTER_MODEL: str = Field(default="deepseek/deepseek-chat")
    OPENROUTER_MODEL_CHEAP: str = Field(default="deepseek/deepseek-chat")
    OPENROUTER_MODEL_CEO: str = Field(default="deepseek/deepseek-chat")
    OPENROUTER_MODEL_ESCALATION: str = Field(default="meta-llama/llama-3.3-70b-instruct")
    ESCALATE_WAIT_FOR_PULLBACK: bool = Field(default=False)
    USE_LLM_UNIVERSE: bool = Field(default=False)
    ENABLE_MAKER_LIMIT_ENTRY: bool = Field(default=True)
    ENABLE_DYNAMIC_TP2_RUNNER: bool = Field(default=True)
    KIE_API_KEY: str = Field(default="", validation_alias="KIE_API_KEY")
    KIE_MODEL: str = Field(default="DeepSeek-V3")
    
    # Web3 / Nado
    INK_PRIVATE_KEY: SecretStr = Field(default=SecretStr(""))
    NADO_NETWORK: Literal["TESTNET", "MAINNET"] = Field(default="TESTNET")
    SHADOW_MODE: bool = Field(default=False, description="Simulate execution without sending on-chain transactions")
    ANTI_BOT_MODE: bool = Field(
        default=False,
        description="Predator / Anti-Bot Mode targeting bots at Bollinger/Donchian extremes"
    )
    AUTO_PREDATOR_SWITCH: bool = Field(
        default=True,
        description="Auto-switch ANTI_BOT_MODE based on volatility and regime"
    )
    ALLOW_FORBIDDEN_STRATEGIES: bool = Field(
        default=False,
        description="Allow forbidden regime/strategy combinations (e.g. Trend-Following in Transition, Breakouts in Chop) for research/shadow exploration"
    )
    FAST_DEBATE_BYPASS: bool = Field(
        default=False,
        description="Bypass LLM debate and use deterministic analyst thesis for ultra-fast execution"
    )
    MIN_NOTIONAL_FLOOR_USD: float = Field(
        default=35.0,
        description="Minimum order notional in USD before auto-bumping to exchange CLOB min_size ($104.00). Orders below this are vetoed as micro-dust."
    )
    MIN_NOTIONAL_MAX_BUMP_RISK_PCT: float = Field(
        default=0.038,
        description="Maximum risk as fraction of deposit allowed when bumping small notional to exchange CLOB min_size ($104.00). Defaults to 3.8% (allowing standard SL on small deposits)."
    )
    
    LIVE_TRADING_ENABLED: bool = Field(default=False)
    NADO_LIVE_TRADING_ENABLED: bool = Field(default=False)
    TRADING_ENGINE: str = Field(default="NADO")
    NADO_BUILDER_ID: int = Field(
        default=0,
        ge=0,
        le=65535,
        description="Nado Builder Program ID (0 if not registered/unassigned)"
    )
    NADO_BUILDER_FEE_RATE: int = Field(
        default=0,
        ge=0,
        le=1023,
        description="Nado Builder Fee Rate in tenths of bps (0-1023)"
    )
    
    # Реферальная программа Nado DEX
    NADO_REFERRAL_CODE: str = Field(
        default="ptn3l1u",
        description="Nado DEX Referral Code for 10% fee rebate and affiliate rewards"
    )
    NADO_REFERRAL_URL: str = Field(
        default="https://app.nado.xyz?join=ptn3l1u",
        description="Nado DEX Referral Link with 10% trading fee discount"
    )
    
    # Мульти-аккаунты и Telegram Mini App (Copy-Trading)
    COPY_TRADING_ENABLED: bool = Field(
        default=True,
        description="Enable multi-trader copy trading for connected subscribers (default: True)"
    )
    TELEGRAM_MINIAPP_URL: str = Field(
        default="https://zloilapin.github.io/AI-Futures-Trader/",
        description="Public HTTPS URL for the Telegram Mini App (TMA) LinkSigner frontend"
    )
    
    # Телеграм
    TELEGRAM_BOT_TOKEN: str = Field(default="")
    TELEGRAM_CHAT_ID: str = Field(default="")
    PUBLIC_CHANNEL_ID: str = Field(default="")
    
    # Торговые настройки
    TRADING_PROFILE: Literal["AGGRESSIVE", "BALANCED", "CONSERVATIVE"] = Field(default="BALANCED")
    STARTING_BALANCE: float = Field(default=60.0)
    SCAN_INTERVAL_MINUTES: int = Field(default=15, ge=1)
    MAX_CYCLES: int = Field(default=0, ge=0)
    SENTINEL_INTERVAL_SECONDS: int = Field(default=30, ge=5)
    SENTINEL_COOLDOWN_SECONDS: int = Field(default=600, ge=10)
    FAST_RADAR_INTERVAL_SECONDS: int = Field(default=45, ge=10)
    
    # Настройки Sentinel (Risk Control)
    SENTINEL_BE_ATR: float = Field(default=1.5)
    SENTINEL_TRAIL_ACTIVATION_ATR: float = Field(default=2.5)
    SENTINEL_TRAIL_DISTANCE_ATR: float = Field(default=2.0)
    SENTINEL_MIN_IMPROVE_ATR: float = Field(default=0.25)
    SENTINEL_FAST_POLL_SEC: int = Field(default=5, ge=1)
    
    # Настройки времени сна
    TIMEZONE_OFFSET: int = Field(default=3)
    REST_START_TIME: str = Field(default="19:00")
    REST_END_TIME: str = Field(default="07:00")
    
    # Настройки логирования
    LOG_LEVEL: str = Field(default="INFO")
    
    # Лимиты риск-менеджера
    MAX_CONCURRENT_POSITIONS: int = Field(default=3, ge=1)
    MAX_ACCOUNT_POSITIONS: int = Field(default=4, ge=1)
    
    # Флаг активности Reflector Agent (пост-мортем анализ и инъекция прошлых правил)
    ENABLE_REFLECTOR_AGENT: bool = Field(default=False)
    
    # Режим сетки частичного Take-Profit ("2_TIER" = 50/50 с Б/У на TP1, "4_TIER" = 25/25/25/25, "SINGLE_TIER" = 100%)
    PARTIAL_TP_MODE: Literal["2_TIER", "4_TIER", "SINGLE_TIER"] = Field(default="2_TIER")
    
    # Расширенные лимиты Risk Manager
    MIN_SL_PCT: float = Field(default=0.01)    # 1.0% floor (was 2.5% — dominated ATR for stable coins)
    MIN_TP_PCT: float = Field(default=0.03)    # 3.0% floor (was 7.5%)
    SPREAD_PENALTY_THRESHOLD: float = Field(default=0.4)
    SPREAD_VETO_THRESHOLD: float = Field(default=1.0)
    
    # Блокировка сделок Когорты D (низкая уверенность + REDUCE_SIZE) из-за отрицательного матожидания E(R) < 0
    BLOCK_COHORT_D_TRADES: bool = Field(default=True)

    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8", 
        extra="ignore"
    )

    @property
    def NADO_DEX_URL(self) -> str:
        return "https://testnet.app.nado.xyz/perpetuals" if self.NADO_NETWORK == "TESTNET" else "https://app.nado.xyz/perpetuals"

    @property
    def GEMINI_KEY(self) -> str:
        return self.GEMINI_API_KEY or self.GOOGLE_API_KEY

# Глобальный экземпляр конфига для импорта в другие модули
try:
    config = Settings()
except Exception as e:
    print(f"❌ [Config] Ошибка конфигурации среды: {e}")
    # Fallback for when we're just parsing AST or initializing docs without .env
    config = Settings(_env_file=None)


# ═════════════════════════════════════════════════════════════════════════════
# ⚡ Bayesian Tuned Hyperparameters Loader with Hot-Reload and Invariant Schema Bounds
# ═════════════════════════════════════════════════════════════════════════════

SCHEMA_VERSION: int = 2

PARAMETER_INVARIANTS: Dict[str, Dict[str, Any]] = {
    "half_risk_activation_r": {
        "bounds": (0.50, 0.95),
        "default": 0.75,
        "type": float,
    },
    "be_activation_r": {
        "bounds": (1.10, 1.40),
        "default": 1.15,
        "type": float,
        "relational_check": lambda p: p.get("be_activation_r", 1.15) >= p.get("half_risk_activation_r", 0.75) + 0.35,
        "heal": lambda p: max(p.get("be_activation_r", 1.15), p.get("half_risk_activation_r", 0.75) + 0.35)
    },
    "trail_activation_r": {
        "bounds": (1.40, 2.50),
        "default": 1.50,
        "type": float,
        "relational_check": lambda p: p.get("trail_activation_r", 1.50) >= p.get("be_activation_r", 1.15) + 0.25,
        "heal": lambda p: max(p.get("trail_activation_r", 1.50), p.get("be_activation_r", 1.15) + 0.25)
    },
    "chop_range_threshold": {"bounds": (50.0, 72.0), "default": 59.0, "type": float},
    "anti_chop_bb_max": {"bounds": (68.0, 90.0), "default": 89.0, "type": float},
    "min_reduce_size_conv": {"bounds": (60.0, 75.0), "default": 71.0, "type": float},
    "trailing_atr_mult": {"bounds": (1.50, 3.00), "default": 2.00, "type": float},
    "min_kelly_mult": {"bounds": (0.50, 1.00), "default": 1.00, "type": float},
}

# Hard safety bounds (Safety Clamps) that Optuna / tuned values can never exceed
_SAFETY_BOUNDS: Dict[str, Tuple[float, float]] = {
    k: v["bounds"] for k, v in PARAMETER_INVARIANTS.items()
}

_TUNED_CACHE: Dict[str, Any] = {"mtime": 0.0, "params": {}}


def validate_and_clamp_params(
    params: Dict[str, Any],
    auto_heal_disk: bool = False,
    source_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Centralized Parameter Invariant Validator (Module 04 Guard):
    Clamps parameters to hard [min_val, max_val] bounds and enforces relational invariants:
      1. be_activation_r in [1.10, 1.40] and be_activation_r >= half_risk_activation_r + 0.35
      2. trail_activation_r in [1.40, 2.50] and trail_activation_r >= be_activation_r + 0.25
    If auto_heal_disk is True and violations or schema version mismatches are found, heals disk file.
    """
    if not isinstance(params, dict):
        return {}

    clamped = dict(params)
    modified = False

    # 1. Individual Bounds Clamping
    for key, spec in PARAMETER_INVARIANTS.items():
        if key in clamped:
            try:
                val = float(clamped[key])
                lo, hi = spec["bounds"]
                bounded_val = max(lo, min(hi, val))
                if abs(bounded_val - val) > 1e-6:
                    print(f"⚠️ [ConfigGuard] Clamped parameter '{key}' from {val} to {bounded_val} within bounds [{lo}, {hi}].")
                    clamped[key] = bounded_val
                    modified = True
            except (ValueError, TypeError):
                clamped[key] = spec["default"]
                modified = True

    # 2. Relational Invariants (half_risk -> be -> trail)
    if "half_risk_activation_r" in clamped or "be_activation_r" in clamped or "trail_activation_r" in clamped:
        hr = float(clamped.get("half_risk_activation_r", 0.75))
        lo_hr, hi_hr = PARAMETER_INVARIANTS["half_risk_activation_r"]["bounds"]
        hr = max(lo_hr, min(hi_hr, hr))
        if abs(hr - float(clamped.get("half_risk_activation_r", 0.75))) > 1e-6:
            clamped["half_risk_activation_r"] = hr
            modified = True

        be = float(clamped.get("be_activation_r", 1.15))
        lo_be, hi_be = PARAMETER_INVARIANTS["be_activation_r"]["bounds"]
        be = max(lo_be, min(hi_be, be))
        min_be = hr + 0.35
        if be < min_be:
            be = min_be
            clamped["be_activation_r"] = be
            modified = True
            print(f"⚠️ [ConfigGuard] Healed relational invariant: be_activation_r set to {be:.2f} (>= half_risk {hr:.2f} + 0.35).")
        clamped["be_activation_r"] = be

        tr = float(clamped.get("trail_activation_r", 1.50))
        lo_tr, hi_tr = PARAMETER_INVARIANTS["trail_activation_r"]["bounds"]
        tr = max(lo_tr, min(hi_tr, tr))
        min_tr = be + 0.25
        if tr < min_tr:
            tr = min_tr
            clamped["trail_activation_r"] = tr
            modified = True
            print(f"⚠️ [ConfigGuard] Healed relational invariant: trail_activation_r set to {tr:.2f} (>= be {be:.2f} + 0.25).")
        clamped["trail_activation_r"] = tr

    # 3. Disk Auto-Heal
    if auto_heal_disk and source_path and source_path.exists():
        try:
            raw_text = source_path.read_text(encoding="utf-8")
            raw_json = json.loads(raw_text)
            schema_ver = raw_json.get("schema_version", 1)
            if modified or schema_ver < SCHEMA_VERSION:
                raw_json["schema_version"] = SCHEMA_VERSION
                if "best_params" in raw_json and isinstance(raw_json["best_params"], dict):
                    raw_json["best_params"].update(clamped)
                elif "params" in raw_json and isinstance(raw_json["params"], dict):
                    raw_json["params"].update(clamped)
                else:
                    raw_json["best_params"] = clamped
                source_path.write_text(json.dumps(raw_json, indent=4), encoding="utf-8")
                print(f"✅ [ConfigGuard] Auto-healed parameter schema to v{SCHEMA_VERSION} on disk: {source_path}")
        except Exception as e:
            print(f"⚠️ [ConfigGuard] Error auto-healing {source_path}: {e}")

    return clamped


def _resolve_tuned_path() -> Optional[Path]:
    """Resolves the active path to tuned_hyperparams.json across test overrides and roots."""
    try:
        from core.state_store import StateStore
        if StateStore._base_dir_override:
            normalized = StateStore._normalize_path("data/tuned_hyperparams.json")
            p = Path(normalized)
            return p if p.exists() else None
        normalized = StateStore._normalize_path("data/tuned_hyperparams.json")
        p = Path(normalized)
        if p.exists():
            return p
    except Exception:
        pass

    for candidate in [Path("python/data/tuned_hyperparams.json"), Path("data/tuned_hyperparams.json")]:
        if candidate.exists():
            return candidate
    return None


def reset_tuned_param_cache() -> None:
    """Resets in-memory cached hyperparameters (for test isolation and forced reload)."""
    global _TUNED_CACHE
    _TUNED_CACHE = {"mtime": 0.0, "params": {}}


def get_tuned_param(key: str, default: float) -> float:
    """
    Reads calibrated hyperparameter from tuned_hyperparams.json with hot reloading
    via mtime and strict bounding within PARAMETER_INVARIANTS.
    """
    resolved_path = _resolve_tuned_path()
    if resolved_path is not None and resolved_path.exists():
        try:
            mtime = resolved_path.stat().st_mtime
            if mtime > _TUNED_CACHE.get("mtime", 0.0):
                raw = json.loads(resolved_path.read_text(encoding="utf-8"))
                params = raw.get("best_params") or raw.get("params") or {}
                if isinstance(params, dict):
                    clamped = validate_and_clamp_params(params, auto_heal_disk=True, source_path=resolved_path)
                    _TUNED_CACHE["params"] = clamped
                    _TUNED_CACHE["mtime"] = mtime
        except Exception:
            pass

    val = float(_TUNED_CACHE.get("params", {}).get(key, default))
    if key in _SAFETY_BOUNDS:
        lo, hi = _SAFETY_BOUNDS[key]
        val = max(lo, min(hi, val))
    return val


```

---

## FILE: python/core/models.py

```python
from typing import List, Dict, Any, Optional, Literal, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
import copy
from pydantic import BaseModel, Field

EntryTriggerType = Literal["REGULAR_SCAN", "WATCHLIST_RETEST", "IMPULSE_BREAKOUT"]

def _make_deep_immutable(val: Any) -> Any:
    """Recursively converts mappings and collections into strictly immutable structures."""
    if isinstance(val, (dict, Mapping)):
        return MappingProxyType({k: _make_deep_immutable(v) for k, v in val.items()})
    elif isinstance(val, (list, tuple)):
        return tuple(_make_deep_immutable(v) for v in val)
    return val

def _make_mutable(val: Any) -> Any:
    """Recursively converts immutable structures back into standard python dicts and lists."""
    if isinstance(val, (dict, MappingProxyType, Mapping)):
        return {k: _make_mutable(v) for k, v in val.items()}
    elif isinstance(val, (list, tuple)):
        return [_make_mutable(v) for v in val]
    return val

@dataclass(frozen=True)
class ExecutionResult:
    """
    Decoupled representation of order execution outcome on the exchange.
    Ensures that execution state is accurately preserved without mutating FinalRiskDecision.
    """
    symbol: str
    status: str                     # "SUCCESS" | "REJECTED_BY_EXCHANGE" | "SKIPPED"
    order_id: Optional[str] = None
    executed_at: float = 0.0
    error: Optional[str] = None
    notional_usd: float = 0.0
    actual_fill_price: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "status": self.status,
            "order_id": self.order_id,
            "executed_at": self.executed_at,
            "error": self.error,
            "notional_usd": self.notional_usd,
            "actual_fill_price": self.actual_fill_price,
        }

@dataclass(frozen=True)
class FinalTradeDecision:
    """
    Immutable representation of the final trade decision produced by Deterministic Guard.
    Once evaluated, no component may mutate 'decision'.
    """
    symbol: str
    decision: str                   # "LONG" | "SHORT" | "HOLD"
    conviction: int                 # 0 to 100
    trade_action: str               # "ENTER" | "WAIT_FOR_PULLBACK" | "HOLD" | "REDUCE_SIZE"
    strategy_mode: str              # "TREND_FOLLOWING", "BREAKOUT", "MEAN_REVERSION", etc.
    direction_bias: str             # "LONG" | "SHORT" | "NEUTRAL"
    min_conviction: int             # Profile / mode threshold
    is_actionable: bool             # True only if candidate passed all deterministic guards
    guard_status: str               # "PASSED" | "BLOCKED" | "HOLD"
    guard_reason: str               # Human-readable rationale
    rejection_tag: Optional[str] = None # e.g. "STRATEGY_GUARD_VETO", "LOW_CONFIDENCE", "FUNDING_VETO", "WAIT_FOR_PULLBACK", "CEO_HOLD"
    directional_confidence: int = 0
    entry_quality: int = 0
    reasoning_en: str = ""
    reasoning_ru: str = ""
    raw_ceo_verdict: Mapping[str, Any] = field(default_factory=dict)
    conviction_for_risk: Optional[float] = None
    volume_explosion_override: bool = False
    action_size_mult_override: Optional[float] = None
    entry_trigger_type: EntryTriggerType = "REGULAR_SCAN"
    watchlist_metadata: Optional[Mapping[str, Any]] = None
    target_pullback_price: Optional[float] = None

    def __post_init__(self):
        # Deep defensive conversion of raw_ceo_verdict to guarantee nested immutability
        if self.raw_ceo_verdict:
            object.__setattr__(self, "raw_ceo_verdict", _make_deep_immutable(self.raw_ceo_verdict))
        if self.watchlist_metadata:
            object.__setattr__(self, "watchlist_metadata", _make_deep_immutable(self.watchlist_metadata))

    def get(self, key: str, default: Any = None) -> Any:
        if hasattr(self, key):
            val = getattr(self, key)
            return val if val is not None else default
        if self.raw_ceo_verdict and key in self.raw_ceo_verdict:
            return self.raw_ceo_verdict[key]
        return default

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            val = getattr(self, key)
            if val is not None:
                return val
        if self.raw_ceo_verdict and key in self.raw_ceo_verdict:
            return self.raw_ceo_verdict[key]
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key) or (bool(self.raw_ceo_verdict) and key in self.raw_ceo_verdict)

    def to_dict(self) -> Dict[str, Any]:
        d = _make_mutable(self.raw_ceo_verdict) if self.raw_ceo_verdict else {}
        d.update({
            "symbol": self.symbol,
            "decision": self.decision,
            "conviction": self.conviction,
            "trade_action": self.trade_action,
            "strategy_mode": self.strategy_mode,
            "direction_bias": self.direction_bias,
            "min_conviction": self.min_conviction,
            "is_actionable": self.is_actionable,
            "guard_status": self.guard_status,
            "guard_reason": self.guard_reason,
            "rejection_tag": self.rejection_tag,
            "hold_category": self.rejection_tag if self.decision == "HOLD" else None,
            "directional_confidence": self.directional_confidence,
            "entry_quality": self.entry_quality,
            "conviction_for_risk": self.conviction_for_risk,
            "volume_explosion_override": self.volume_explosion_override,
            "action_size_mult_override": self.action_size_mult_override,
            "entry_trigger_type": self.entry_trigger_type,
            "watchlist_metadata": _make_mutable(self.watchlist_metadata) if self.watchlist_metadata else None,
            "target_pullback_price": self.target_pullback_price,
            "reasoning_en": self.reasoning_en,
            "reasoning_ru": self.reasoning_ru,
        })
        return d

    def __iter__(self):
        """Allows unpacking as (decision, conviction, trade_action, min_conv) for backward compatibility."""
        return iter((self.decision, self.conviction, self.trade_action, self.min_conviction))


@dataclass(frozen=True)
class FinalRiskDecision:
    """
    Immutable representation of the final risk decision produced by RiskManager.
    RiskManager can ONLY APPROVE (approved=True) or VETO (approved=False).
    It never mutates 'decision'.
    """
    approved: bool
    veto_category: Optional[str] = None
    reasoning: str = ""
    trade_action: str = "ENTER"
    risk_amount_usd: float = 0.0
    notional_size_usd: float = 0.0
    margin_usd: float = 0.0
    leverage: float = 1.0
    effective_leverage: float = 1.0
    contracts: float = 0.0
    margin_pct: float = 0.0
    entry_price: float = 0.0
    take_profit_price: float = 0.0
    take_profit_pct: float = 0.0
    stop_loss_price: float = 0.0
    stop_loss_pct: float = 0.0
    risk_reward_ratio: float = 0.0
    liquidation_price: float = 0.0
    position_size_pct: float = 0.0
    execution_status: Optional[str] = None
    pending_trade_id: Optional[str] = None

    def get(self, key: str, default: Any = None) -> Any:
        if hasattr(self, key):
            val = getattr(self, key)
            return val if val is not None else default
        return default

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "approved": self.approved,
            "veto_category": self.veto_category,
            "reasoning": self.reasoning,
            "trade_action": self.trade_action,
            "risk_amount_usd": self.risk_amount_usd,
            "notional_size_usd": self.notional_size_usd,
            "margin_usd": self.margin_usd,
            "leverage": self.leverage,
            "effective_leverage": self.effective_leverage,
            "contracts": self.contracts,
            "margin_pct": self.margin_pct,
            "entry_price": self.entry_price,
            "take_profit_price": self.take_profit_price,
            "take_profit_pct": self.take_profit_pct,
            "stop_loss_price": self.stop_loss_price,
            "stop_loss_pct": self.stop_loss_pct,
            "risk_reward_ratio": self.risk_reward_ratio,
            "liquidation_price": self.liquidation_price,
            "position_size_pct": self.position_size_pct,
            "execution_status": self.execution_status,
            "pending_trade_id": self.pending_trade_id,
        }

class ScoreBreakdown(BaseModel):
    scanner: Optional[float] = None
    candle: Optional[float] = None
    orderbook: Optional[float] = None
    oi_funding: Optional[float] = None
    news: Optional[float] = None
    indicator: Optional[float] = None

class CeoVerdict(BaseModel):
    decision: Literal["LONG", "SHORT", "HOLD"]
    conviction: int = Field(ge=0, le=100)
    reasoning_en: str
    score_breakdown: ScoreBreakdown

class RiskVerdict(BaseModel):
    approved: bool
    notional_size_usd: float = Field(ge=0)
    take_profit_price: float
    stop_loss_price: float
    risk_reward_ratio: float
    reason: str = ""

class Position(BaseModel):
    symbol: str
    direction: Literal["LONG", "SHORT"]
    entry_price: float
    size_usd: float
    tp_price: float
    sl_price: float
    leverage: int
    open_time: float
    
    # Optional fields for nado specific data
    order_id: Optional[str] = None
    tp_order_id: Optional[str] = None
    sl_order_id: Optional[str] = None
    product_id: Optional[int] = None
    highest_pnl_pct: float = 0.0

class ClosedTrade(BaseModel):
    symbol: str
    direction: Literal["LONG", "SHORT"]
    entry_price: float
    close_price: float
    size_usd: float
    leverage: int
    pnl_usd: float
    pnl_pct: float
    open_time: float
    close_time: float
    duration_min: float
    reason: str

```

---

## FILE: python/core/interfaces.py

```python
from abc import ABC, abstractmethod
from typing import Dict, Any, List

class BaseTradingService(ABC):
    """
    Abstract Base Class for all trading services (Nado, Paper).
    Enforces a consistent interface across different execution environments.
    """
    
    @abstractmethod
    async def get_portfolio_summary(self) -> Dict[str, Any]:
        """Returns the current portfolio balance and margin."""
        pass
        
    @abstractmethod
    async def get_active_positions(self) -> List[Dict[str, Any]]:
        """Returns a list of currently active open positions."""
        pass
        
    @abstractmethod
    async def open_position(
        self, 
        symbol: str, 
        direction: str, 
        entry_price: float, 
        size_usd: float, 
        tp_price: float, 
        sl_price: float, 
        leverage: int, 
        original_thesis: str = "", 
        contracts: float = 0.0, 
        atr_value: float = 0.0,
        max_slippage_pct: float = None,
        approved_risk_usd: float = 0.0,
        taker_fee_pct: float = 0.0005
    ) -> bool:
        """Opens a new position on the exchange."""
        pass
        
    @abstractmethod
    async def check_and_update_positions(self, symbol: str, current_price: float) -> List[Dict[str, Any]]:
        """Checks if a position hit TP/SL locally and triggers close if needed. Returns reports of closed trades."""
        pass
        
    @abstractmethod
    async def force_close_position(self, symbol: str, bypass_check: bool = False) -> tuple:
        """Manually closes a position. Returns (success_bool, message_string)."""
        pass
        
    async def emergency_protect_risk_breach(self, symbol: str, approved_risk: float = 0.0, actual_risk: float = 0.0) -> tuple:
        """Emergency handler when post-fill actual risk violates approved risk budget. Returns (success_bool, pnl)."""
        return await self.force_close_position(symbol, bypass_check=True)

    @abstractmethod
    async def sync_with_exchange(self) -> None:
        """Synchronizes local state with exchange state (e.g. dropped orders, manual closes)."""
        pass

```

---

## FILE: python/core/exceptions.py

```python
class LLMCircuitBreakerException(Exception):
    pass

```

---

## FILE: python/core/session.py

```python
import aiohttp
from typing import Optional

class SessionManager:
    """
    Global aiohttp ClientSession manager.
    Prevents socket exhaustion and TIME_WAIT leaks by sharing a single session.
    """
    _session: Optional[aiohttp.ClientSession] = None

    @classmethod
    async def get(cls) -> aiohttp.ClientSession:
        if cls._session is None or cls._session.closed:
            cls._session = aiohttp.ClientSession()
        return cls._session
        
    @classmethod
    async def close(cls):
        if cls._session and not cls._session.closed:
            await cls._session.close()
            cls._session = None

```

---

## FILE: python/core/logger.py

```python
import os
import sys
import json
import threading
import structlog
from datetime import datetime, timezone

class TradeLogger:
    """
    Handles hierarchical logging of agent reasoning and trade decisions.
    Uses structlog for structured JSON lines output.
    """
    def __init__(self, base_dir="logs"):
        self._lock = threading.Lock()
        is_test_env = ("pytest" in sys.modules) or bool(os.environ.get("PYTEST_CURRENT_TEST"))
        if is_test_env and base_dir == "logs":
            self.base_dir = os.path.join("logs", "pytest_sandbox")
        else:
            self.base_dir = base_dir
        
        # Configure structlog for JSON output to files
        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.JSONRenderer(ensure_ascii=False)
            ],
            wrapper_class=structlog.make_filtering_bound_logger(20), # INFO
            context_class=dict,
            logger_factory=structlog.PrintLoggerFactory(),
            cache_logger_on_first_use=False
        )

    def _get_hierarchical_path(self) -> str:
        """
        Ensures the day folder is created strictly inside the month-1 folder.
        If under test environment, writes inside logs/pytest_sandbox directly.
        """
        is_test_env = ("pytest" in sys.modules) or bool(os.environ.get("PYTEST_CURRENT_TEST"))
        if is_test_env:
            path = self.base_dir if "pytest_sandbox" in self.base_dir else os.path.join(self.base_dir, "pytest_sandbox")
            os.makedirs(path, exist_ok=True)
            return path

        now = datetime.now()
        month_folder = f"{now.strftime('%m')}-1"    
        day_folder = now.strftime("%d_%m_%Y")       
        
        path = os.path.join(self.base_dir, month_folder, day_folder)
        os.makedirs(path, exist_ok=True)
        return path

    def log_decision(self, agent_name: str, message: str, **kwargs):
        """
        Appends agent reasoning and decisions to a daily JSONL file.
        """
        log_dir = self._get_hierarchical_path()
        file_path = os.path.join(log_dir, "decisions.jsonl")
        
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "agent": agent_name,
            "message": message,
            **kwargs
        }
        
        with self._lock:
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_data, ensure_ascii=False) + "\n")
            
        try:
            print(f"[{agent_name}] {message}")
        except UnicodeEncodeError:
            try:
                print(f"[{agent_name}] {message}".encode("utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8", errors="replace"))
            except Exception:
                pass

    def info(self, message: str, **kwargs):
        """
        Standard info logging method used across all agents and services.
        Maps to log_decision under the hood with 'System' as the actor.
        """
        self.log_decision("System_Core", message, level="info", **kwargs)

    def error(self, message: str, **kwargs):
        """
        Standard error logging method.
        """
        self.log_decision("System_Error", message, level="error", **kwargs)

    def critical(self, message: str, **kwargs):
        """
        Critical error logging method for urgent safety and risk incidents.
        """
        self.log_decision("System_Critical", message, level="critical", **kwargs)

    def warning(self, message: str, **kwargs):
        """
        Standard warning logging method.
        """
        self.log_decision("System_Warning", message, level="warning", **kwargs)

    def debug(self, message: str, **kwargs):
        """
        Silent debug logging method for routine heartbeats.
        Records to JSONL without console output.
        """
        try:
            log_dir = self._get_hierarchical_path()
            file_path = os.path.join(log_dir, "decisions.jsonl")
            log_data = {
                "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "agent": "System_Core",
                "message": message,
                "level": "debug",
                **kwargs
            }
            with self._lock:
                with open(file_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_data, ensure_ascii=False) + "\n")
        except Exception:
            pass

if __name__ == "__main__":
    logger = TradeLogger()
    logger.info("System initialized for Nado DEX monitoring.")

```

---

## FILE: python/core/state_store.py

```python
import os
import json
import threading
from typing import Dict, Any

class StateStore:
    """
    Centralized JSON State Store with Atomic Writes and Shadow Backup Recovery.
    Prevents file corruption on unexpected crashes by writing to a temporary file
    and replacing the original file atomically.
    Uses re-entrant thread locks (RLock) to prevent race conditions during reads/writes.
    Maintains .bak shadow backups to guarantee disaster recovery if primary file is corrupted.
    """
    _locks: Dict[str, threading.RLock] = {}
    _locks_mutex: threading.RLock = threading.RLock()
    _base_dir_override: Any = None

    @classmethod
    def _normalize_path(cls, filepath: str) -> str:
        if cls._base_dir_override:
            base_dir = cls._base_dir_override
            norm_f = os.path.normpath(filepath)
            if os.path.isabs(filepath):
                if "data" in norm_f:
                    parts = norm_f.split(os.sep + "data" + os.sep)
                    if len(parts) > 1:
                        target = os.path.join(base_dir, "data", parts[-1])
                        os.makedirs(os.path.dirname(target), exist_ok=True)
                        return os.path.normcase(os.path.abspath(target))
                return os.path.normcase(os.path.abspath(filepath))
            if filepath.startswith("python/") or filepath.startswith("python\\"):
                filepath = filepath[7:]
            target = os.path.join(base_dir, filepath)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            return os.path.normcase(os.path.abspath(target))

        if os.path.isabs(filepath):
            return os.path.normcase(os.path.abspath(filepath))
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if filepath.startswith("python/") or filepath.startswith("python\\"):
            filepath = filepath[7:]
        return os.path.normcase(os.path.abspath(os.path.join(base_dir, filepath)))

    @classmethod
    def _get_lock(cls, filepath: str) -> threading.RLock:
        norm_key = cls._normalize_path(filepath)
        with cls._locks_mutex:
            if norm_key not in cls._locks:
                cls._locks[norm_key] = threading.RLock()
            return cls._locks[norm_key]

    @classmethod
    def load(cls, filepath: str, default: Any = None) -> Any:
        if default is None:
            default = {}
        norm_path = cls._normalize_path(filepath)
        if not os.path.exists(norm_path) and not os.path.exists(f"{norm_path}.bak"):
            return default
            
        with cls._get_lock(norm_path):
            # Attempt 1: Load primary file if present and non-empty
            if os.path.exists(norm_path):
                try:
                    with open(norm_path, "r", encoding="utf-8") as f:
                        content = f.read()
                        if content.strip():
                            return json.loads(content)
                        else:
                            print(f"⚠️ [StateStore] Primary file is empty (0 bytes): {norm_path}")
                except Exception as e:
                    print(f"⚠️ [StateStore] Failed to load primary {norm_path}: {e}")

            # Attempt 2: Recover from .bak shadow backup
            bak_path = f"{norm_path}.bak"
            if os.path.exists(bak_path):
                try:
                    with open(bak_path, "r", encoding="utf-8") as f:
                        bak_content = f.read()
                        if bak_content.strip():
                            recovered = json.loads(bak_content)
                            print(f"🛡️ [StateStore] Successfully recovered state from backup: {bak_path}")
                            return recovered
                except Exception as bak_e:
                    print(f"❌ [StateStore] Backup file also corrupt {bak_path}: {bak_e}")

            return default

    @classmethod
    def save(cls, filepath: str, data: Any):
        norm_path = cls._normalize_path(filepath)
        os.makedirs(os.path.dirname(norm_path), exist_ok=True)
        import uuid
        import time
        import shutil
        temp_filepath = f"{norm_path}.{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}.tmp"
        bak_filepath = f"{norm_path}.bak"
        
        with cls._get_lock(norm_path):
            try:
                with open(temp_filepath, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=4, ensure_ascii=False, default=str)
                
                # Update shadow backup before replacing if existing file is non-empty
                if os.path.exists(norm_path):
                    try:
                        if os.path.getsize(norm_path) > 0:
                            shutil.copy2(norm_path, bak_filepath)
                    except Exception:
                        pass

                # Atomic replace with retry loop for Windows file lock contention
                for attempt in range(5):
                    try:
                        os.replace(temp_filepath, norm_path)
                        break
                    except (PermissionError, OSError) as pe:
                        if attempt < 4:
                            time.sleep(0.05 * (attempt + 1))
                        else:
                            # Direct write fallback if os.replace is locked on Windows
                            try:
                                with open(norm_path, "w", encoding="utf-8") as f:
                                    json.dump(data, f, indent=4, ensure_ascii=False, default=str)
                                break
                            except Exception:
                                raise pe
            except Exception as e:
                print(f"❌ [StateStore] Failed to save {norm_path}: {e}")
            finally:
                if os.path.exists(temp_filepath):
                    try:
                        os.remove(temp_filepath)
                    except Exception:
                        pass

```

---

## FILE: python/core/utils.py

```python
import os
from datetime import datetime, timezone, timedelta
from core.config import config

def get_msk_status() -> tuple[bool, str]:
    """
    Checks if current time in MSK (UTC+3) is within quiet rest window.
    Returns (is_rest_period, current_msk_formatted_time).
    """
    offset = config.TIMEZONE_OFFSET
    msk_tz = timezone(timedelta(hours=offset))
    now_msk = datetime.now(msk_tz)
    
    def parse_time(time_str: str, default_h: int, default_m: int):
        try:
            parts = time_str.split(":")
            h, m = int(parts[0]), int(parts[1])
            if h >= 24: h, m = 23, 59
            return h, m
        except:
            return default_h, default_m

    start_h, start_m = parse_time(config.REST_START_TIME, 19, 0)
    end_h, end_m = parse_time(config.REST_END_TIME, 7, 0)
    
    current_mins = now_msk.hour * 60 + now_msk.minute
    start_mins = start_h * 60 + start_m
    end_mins = end_h * 60 + end_m
    
    if start_mins > end_mins:
        is_rest = current_mins >= start_mins or current_mins < end_mins
    else:
        is_rest = start_mins <= current_mins < end_mins
        
    return is_rest, now_msk.strftime("%H:%M:%S") + " MSK"

def _escape_md(text: str) -> str:
    """Escape Markdown special characters for Telegram."""
    for ch in ['_', '*', '`', '[', ']', '(', ')', '~', '>', '#', '+', '-', '=', '|', '{', '}', '.', '!']:
        text = text.replace(ch, f'\\{ch}')
    return text

```

---

