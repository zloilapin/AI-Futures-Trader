"""
M2_SQUEEZE_TAIL Standalone Shadow Runner (E0 Basket, 4H/1D, 0% LLM, Open-Tail).

Runs strictly on fixed UTC 4H bar closes (00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC + 15s)
using .env (secrets) overridden by .env.m2 (BOT_MEMORY_DIR=python/data/memory_m2,
SHADOW_MODE=true, SHADOW_VIRTUAL_EQUITY_USD=120.0, ENABLE_TELEGRAM_LISTENER=false,
TELEGRAM_ALERT_PREFIX=[M2-SHADOW]).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from dotenv import load_dotenv

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def load_m2_environment() -> None:
    """Loads base secrets from .env then overrides with .env.m2."""
    env_main = os.path.join(REPO_ROOT, ".env")
    env_m2 = os.path.join(REPO_ROOT, ".env.m2")
    if os.path.exists(env_main):
        load_dotenv(env_main, override=False)
    if os.path.exists(env_m2):
        load_dotenv(env_m2, override=True)
    os.environ.setdefault("BOT_MEMORY_DIR", "python/data/memory_m2")
    os.environ.setdefault("ENABLE_TELEGRAM_LISTENER", "false")
    os.environ.setdefault("TELEGRAM_ALERT_PREFIX", "[M2-SHADOW]")


if __name__ == "__main__":
    load_m2_environment()

from core.config import config  # noqa: E402
from core.logger import TradeLogger  # noqa: E402
from core.state_store import StateStore  # noqa: E402
from strategies.m2_squeeze_tail import (  # noqa: E402
    E0_SYMBOLS,
    INTERVAL_SEC_1D,
    INTERVAL_SEC_4H,
    M2SignalEngine,
    NADO_E0_FALLBACK_SPECS,
    NADO_MIN_FEE_NOTIONAL_USD,
    compute_chandelier_stop,
    compute_initial_sl,
    compute_m2_1r_order_size,
    drop_unclosed_candles,
)


def setup_m2_logger(log_path: Optional[str] = None) -> logging.Logger:
    """Configures UTF-8 file + stdout logging into logs/m2_bot.log."""
    target_path = log_path or os.path.join(REPO_ROOT, "logs", "m2_bot.log")
    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] [M2] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fmt.converter = time.gmtime

    m2_log = logging.getLogger("m2_bot")
    m2_log.setLevel(logging.INFO)
    m2_log.handlers.clear()
    m2_log.propagate = False

    fh = logging.FileHandler(target_path, encoding="utf-8")
    fh.setFormatter(fmt)
    m2_log.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    m2_log.addHandler(sh)

    # Also capture NadoTradingService logs cleanly in m2_bot.log
    nado_log = logging.getLogger("NadoTradingService")
    if not any(isinstance(h, logging.FileHandler) and os.path.abspath(getattr(h, "baseFilename", "")) == os.path.abspath(target_path) for h in nado_log.handlers):
        nado_log.addHandler(fh)
        nado_log.setLevel(logging.INFO)

    return m2_log


logger = logging.getLogger("m2_bot")

INTERVAL_MIN_4H = 240
INTERVAL_MIN_1D = 1440
FETCH_LIMIT_4H = 250
FETCH_LIMIT_1D = 100
WAKE_BUFFER_SEC = 15
HWM_STATE_FILE = "data/memory/m2_hwm_state.json"


def compute_next_4h_wake_ts(now_ts: float, buffer_sec: int = WAKE_BUFFER_SEC) -> float:
    """Returns next UTC 4H close timestamp + buffer_sec (00:00, 04:00, 08:00, 12:00, 16:00, 20:00)."""
    slot = (int(now_ts) // INTERVAL_SEC_4H) * INTERVAL_SEC_4H + int(buffer_sec)
    if slot <= now_ts:
        slot += INTERVAL_SEC_4H
    return float(slot)


def parse_m2_symbols() -> List[str]:
    raw = str(getattr(config, "M2_SYMBOLS", "") or "")
    syms = [s.strip().upper().replace("/", "-") for s in raw.split(",") if s.strip()]
    out = []
    for s in syms:
        out.append(s if "-" in s else f"{s}-USD")
    return out or list(E0_SYMBOLS)


def get_symbol_spec(trading_service: Any, symbol: str) -> Dict[str, float]:
    """Resolves Nado product precision with validated E0 fallbacks."""
    canonical = symbol if "-" in symbol else f"{symbol}-USD"
    fallback = dict(
        NADO_E0_FALLBACK_SPECS.get(
            canonical,
            {"size_increment": 0.001, "price_increment": 0.01, "min_size": 0.001, "min_notional": 100.0},
        )
    )
    base = canonical.split("-")[0].upper()
    pmap = getattr(trading_service, "product_map", {}) or {}
    pid = pmap.get(canonical) or pmap.get(base)
    if pid is not None and hasattr(trading_service, "_get_market_parameters"):
        try:
            p = trading_service._get_market_parameters(pid)
            p_inc_x18 = float(p.get("price_increment_x18", 0) or 0)
            s_inc = float(p.get("size_increment_base", 0) or 0)
            m_sz = float(p.get("min_size", 0) or 0)
            m_not = float(p.get("min_notional", 0) or 0)
            if p_inc_x18 > 0:
                fallback["price_increment"] = p_inc_x18 / 1e18
            if s_inc > 0:
                fallback["size_increment"] = s_inc
            if m_sz > 0:
                fallback["min_size"] = m_sz
            if m_not > 0:
                fallback["min_notional"] = m_not
        except Exception as e:
            logger.debug(f"Spec lookup fallback for {canonical}: {e}")
    return fallback


async def get_live_mark_price(trading_service: Any, symbol: str, fallback_price: float) -> float:
    """Fetches latest market mid/oracle price from Nado with fallback to last closed 4H close."""
    base = symbol.split("-")[0].upper()
    pmap = getattr(trading_service, "product_map", {}) or {}
    pid = pmap.get(symbol) or pmap.get(base)
    if pid is not None and getattr(trading_service, "client", None) is not None:
        try:
            pdata = await asyncio.wait_for(
                asyncio.to_thread(trading_service.client.market.get_latest_market_price, pid),
                timeout=3.0,
            )
            if pdata is not None and not isinstance(pdata, (bool,)) and type(pdata).__name__ != "MagicMock":
                def _parse_num_x18(val: Any) -> float:
                    if val is None or hasattr(val, "_mock_return_value"):
                        return 0.0
                    try:
                        return float(val) / 1e18
                    except (TypeError, ValueError):
                        return 0.0

                if hasattr(pdata, "ask_x18") and hasattr(pdata, "bid_x18"):
                    ask = _parse_num_x18(pdata.ask_x18)
                    bid = _parse_num_x18(pdata.bid_x18)
                    if ask > 1e-6 and bid > 1e-6:
                        return 0.5 * (ask + bid)
                if hasattr(pdata, "price_x18"):
                    px = _parse_num_x18(pdata.price_x18)
                    if px > 1e-6:
                        return px
                raw_p = getattr(pdata, "price", None)
                if raw_p is not None and not hasattr(raw_p, "_mock_return_value"):
                    try:
                        px = float(raw_p)
                        if px > 1e-6:
                            return px
                    except (TypeError, ValueError):
                        pass
        except Exception as e:
            logger.debug(f"Live price fetch fallback for {symbol}: {e}")

        mcache = getattr(trading_service, "_market_cache", None) or {}
        if pid in mcache:
            raw_oracle = getattr(mcache[pid], "oracle_price_x18", None) or getattr(
                getattr(mcache[pid], "product", None), "oracle_price_x18", None
            )
            if raw_oracle is not None:
                try:
                    op = float(raw_oracle) / 1e18
                    if op > 0:
                        return op
                except (TypeError, ValueError):
                    pass

    return float(fallback_price)


def compute_mtm_equity(trading_service: Any, price_map: Optional[Dict[str, float]] = None) -> Tuple[float, float]:
    """Computes (mtm_equity_usd, cash_equity_usd) for shadow sizing & DD checks."""
    default_eq = float(getattr(config, "SHADOW_VIRTUAL_EQUITY_USD", 120.0) or 120.0)
    try:
        st = trading_service._get_shadow_equity_state()
        cash_eq = float(st.get("current_equity", default_eq))
    except Exception:
        cash_eq = default_eq

    taker_rate = float(getattr(config, "M2_TAKER_FEE_PER_SIDE", 0.00035) or 0.00035)
    unr = 0.0
    pmap = price_map or {}
    for sym_k, pos in (getattr(trading_service, "active_positions", {}) or {}).items():
        if not isinstance(pos, dict) or str(pos.get("strategy_engine") or "").upper() != "M2_SQUEEZE":
            continue
        ep = float(pos.get("entry_price") or 0.0)
        cnt = float(pos.get("contracts") or 0.0)
        if ep <= 0 or cnt <= 0:
            continue
        px = float(pmap.get(sym_k) or pmap.get(pos.get("symbol", "")) or pos.get("current_price") or ep)
        d = str(pos.get("direction") or "LONG").upper()
        diff = (px - ep) if d == "LONG" else (ep - px)
        ent_fee = float(pos.get("entry_fee_usd") or (max(cnt * ep, NADO_MIN_FEE_NOTIONAL_USD) * taker_rate))
        unr += diff * cnt - ent_fee
    return max(0.0, cash_eq + unr), cash_eq


def _load_hwm_state(initial_equity: float) -> Dict[str, Any]:
    data = StateStore.load(HWM_STATE_FILE, default={})
    if not isinstance(data, dict):
        data = {}
    if float(data.get("peak_equity_usd", 0.0) or 0.0) <= 0:
        data["peak_equity_usd"] = float(initial_equity)
    data.setdefault("halted", False)
    data.setdefault("halt_reason", "")
    data.setdefault("last_bar_by_symbol", {})
    return data


def _find_open_position(active_positions: Dict[str, Any], symbol: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    canonical = symbol if "-" in symbol else f"{symbol}-USD"
    base = canonical.split("-")[0].upper()
    for k, v in active_positions.items():
        if not isinstance(v, dict):
            continue
        ps = str(v.get("symbol") or k or "").replace("/", "-").upper()
        pb = ps.split("-")[0].upper()
        if canonical == ps or base == pb or k == symbol:
            return k, v
    return None


async def fetch_e0_candles(
    mds: Any,
    symbols: Sequence[str],
    now_ts: float,
) -> Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Fetches fresh 4H and 1D candles for all requested symbols and filters to closed bars."""
    if hasattr(mds, "_candle_cache") and isinstance(mds._candle_cache, dict):
        mds._candle_cache.clear()

    out: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for sym in symbols:
        try:
            raw_4h, raw_1d = await asyncio.gather(
                mds._fetch_nado_candles(sym, INTERVAL_MIN_4H, limit=FETCH_LIMIT_4H),
                mds._fetch_nado_candles(sym, INTERVAL_MIN_1D, limit=FETCH_LIMIT_1D),
            )
            c4 = drop_unclosed_candles(raw_4h or [], INTERVAL_SEC_4H, now_ts=now_ts)
            c1d = drop_unclosed_candles(raw_1d or [], INTERVAL_SEC_1D, now_ts=now_ts)
            out[sym] = (c4, c1d)
        except Exception as e:
            logger.error(f"Candle fetch error for {sym}: {e}")
            out[sym] = ([], [])
    return out


async def run_m2_tick(
    engine: M2SignalEngine,
    mds: Any,
    trading_service: Any,
    tg_service: Any,
    symbols: Optional[Sequence[str]] = None,
    now_ts: Optional[float] = None,
    evaluate_entries: bool = True,
) -> Dict[str, Any]:
    """
    Executes one deterministic 4H tick:
      1. Fetch fresh 4H & 1D closed candles for E0 + active positions.
      2. Update Chandelier stops on open M2 positions (`update_stop_loss()` + save).
      3. Evaluate HWM drawdown kill-switch (>= M2_MAX_DD_HALT_PCT).
      4. Scan E0 symbols in fixed order, enforce dir cap 2/2 and 1R sizing, and enter open-tail trades.
    """
    cur_now = float(time.time() if now_ts is None else now_ts)
    scan_symbols = list(symbols or parse_m2_symbols())
    dir_cap = int(getattr(config, "M2_DIR_CAP", 2) or 2)
    risk_pct = float(getattr(config, "M2_RISK_PCT", 3.0) or 3.0)
    exec_policy = str(getattr(config, "M2_EXECUTION_POLICY", "NATIVE_ONLY") or "NATIVE_ONLY").strip().upper()
    native_min_notional = float(getattr(config, "M2_MIN_NOTIONAL_USD", 101.0) or 101.0)
    max_dd_halt_pct = float(getattr(config, "M2_MAX_DD_HALT_PCT", 60.0) or 60.0)
    slip_pct = float(getattr(config, "M2_SLIPPAGE_PCT", 0.0005) or 0.0005)
    taker_fee_side = float(getattr(config, "M2_TAKER_FEE_PER_SIDE", 0.00035) or 0.00035)
    initial_eq = float(getattr(config, "SHADOW_VIRTUAL_EQUITY_USD", 120.0) or 120.0)

    # Include any active M2 positions even outside scan_symbols
    all_syms = list(scan_symbols)
    for k, pos in (getattr(trading_service, "active_positions", {}) or {}).items():
        if isinstance(pos, dict) and str(pos.get("strategy_engine") or "").upper() == "M2_SQUEEZE":
            csym = str(pos.get("symbol") or k)
            if csym not in all_syms:
                all_syms.append(csym)

    candles_by_sym = await fetch_e0_candles(mds, all_syms, now_ts=cur_now)
    features_by_sym: Dict[str, Dict[str, Any]] = {}
    specs_by_sym: Dict[str, Dict[str, float]] = {}
    price_map: Dict[str, float] = {}

    for sym in all_syms:
        c4, c1d = candles_by_sym.get(sym, ([], []))
        feat = engine.compute_4h_1d_features(c4, c1d, now_ts=cur_now, already_closed=True)
        features_by_sym[sym] = feat
        specs_by_sym[sym] = get_symbol_spec(trading_service, sym)
        if feat["n4"] > 0:
            price_map[sym] = float(feat["c4"][-1])

    summary: Dict[str, Any] = {
        "timestamp": cur_now,
        "chandelier_updates": 0,
        "entries_opened": [],
        "skips": {},
        "halted": False,
        "dd_pct": 0.0,
    }

    # Step A: Update Chandelier Trailing Stops on all open M2 positions
    active_items = list((getattr(trading_service, "active_positions", {}) or {}).items())
    for pos_key, pos in active_items:
        if not isinstance(pos, dict):
            continue
        if str(pos.get("strategy_engine") or "").upper() != "M2_SQUEEZE":
            continue
        sym = str(pos.get("symbol") or pos_key)
        feat = features_by_sym.get(sym)
        if not feat or feat["n4"] == 0:
            continue
        k_idx = feat["n4"] - 1
        bar_close_ts = int(feat["close_ts_4h"][k_idx])
        h4_val = float(feat["h4"][k_idx])
        l4_val = float(feat["l4"][k_idx])
        atr14_val = float(feat["atr14_4h"][k_idx])
        spec = specs_by_sym.get(sym) or get_symbol_spec(trading_service, sym)
        cur_sl = float(pos.get("sl_price") or 0.0)
        d_str = str(pos.get("direction") or "LONG").upper()

        updated, next_sl, next_hi, next_lo, next_bar_ts = compute_chandelier_stop(
            direction=d_str,
            current_sl=cur_sl,
            bar_high_4h=h4_val,
            bar_low_4h=l4_val,
            atr14_4h=atr14_val,
            price_increment=spec["price_increment"],
            highest_4h_high=pos.get("highest_4h_high"),
            lowest_4h_low=pos.get("lowest_4h_low"),
            open_time=pos.get("open_time"),
            bar_close_ts=bar_close_ts,
            last_chandelier_bar_ts=pos.get("last_chandelier_bar_ts"),
        )
        pos["highest_4h_high"] = next_hi
        pos["lowest_4h_low"] = next_lo
        pos["last_chandelier_bar_ts"] = next_bar_ts
        if math.isfinite(atr14_val) and atr14_val > 0:
            pos["atr14_4h"] = atr14_val

        if updated:
            sl_prot = str(pos.get("sl_protection_mode") or "").upper()
            new_prot_state = "SOFTWARE_TRAILING" if sl_prot == "SOFTWARE_ONLY" else "TRAILING"
            ok = await trading_service.update_stop_loss(
                pos_key,
                next_sl,
                new_protection_state=new_prot_state,
            )
            if ok:
                summary["chandelier_updates"] += 1
                logger.info(
                    f"Chandelier SL trailed for {sym} ({d_str}): {cur_sl:.4f} -> {next_sl:.4f} "
                    f"(ATR14={atr14_val:.4f}, close_ts={bar_close_ts})"
                )
        else:
            if hasattr(trading_service, "_save_positions"):
                trading_service._save_positions()

    # Refresh live mark prices for active positions for MTM equity
    for pos_key, pos in (getattr(trading_service, "active_positions", {}) or {}).items():
        if isinstance(pos, dict) and str(pos.get("strategy_engine") or "").upper() == "M2_SQUEEZE":
            sym = str(pos.get("symbol") or pos_key)
            fb = price_map.get(sym, float(pos.get("current_price") or pos.get("entry_price") or 0.0))
            price_map[sym] = await get_live_mark_price(trading_service, sym, fb)

    # Step B: HWM Drawdown Kill-Switch (>= 60%)
    mtm_eq, cash_eq = compute_mtm_equity(trading_service, price_map)
    hwm_state = _load_hwm_state(initial_eq)
    hwm_state["peak_equity_usd"] = round(max(float(hwm_state["peak_equity_usd"]), initial_eq, cash_eq, mtm_eq), 4)
    peak_eq = float(hwm_state["peak_equity_usd"])
    dd_pct = ((peak_eq - mtm_eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0
    summary["dd_pct"] = round(dd_pct, 2)
    summary["mtm_equity_usd"] = round(mtm_eq, 2)
    summary["cash_equity_usd"] = round(cash_eq, 2)

    if dd_pct >= max_dd_halt_pct:
        was_halted = bool(hwm_state.get("halted", False))
        hwm_state["halted"] = True
        hwm_state["halt_reason"] = f"HWM drawdown {dd_pct:.2f}% >= {max_dd_halt_pct:.2f}% (MTM ${mtm_eq:.2f} vs Peak ${peak_eq:.2f})"
        StateStore.save(HWM_STATE_FILE, hwm_state)
        summary["halted"] = True
        logger.critical(hwm_state["halt_reason"])
        if not was_halted and tg_service is not None:
            try:
                await tg_service.send_message(
                    f"🚨 *M2 KILL-SWITCH HALT*\n"
                    f"DD от HWM: *{dd_pct:.2f}%* (лимит {max_dd_halt_pct:.0f}%)\n"
                    f"MTM Equity: `${mtm_eq:.2f}` | Peak: `${peak_eq:.2f}`\n"
                    f"Новые входы остановлены."
                )
            except Exception as tg_err:
                logger.warning(f"Failed sending HWM halt alert: {tg_err}")
        return summary

    if bool(hwm_state.get("halted", False)):
        summary["halted"] = True
        StateStore.save(HWM_STATE_FILE, hwm_state)
        logger.warning("M2 remains halted from prior HWM DD breach. Skipping entries.")
        return summary

    if not evaluate_entries:
        StateStore.save(HWM_STATE_FILE, hwm_state)
        return summary

    # Step C: Deterministic Scan across E0 Basket
    last_bar_map: Dict[str, int] = dict(hwm_state.get("last_bar_by_symbol") or {})
    for sym in scan_symbols:
        feat = features_by_sym.get(sym)
        if not feat:
            continue
        spec = specs_by_sym[sym]
        sig_res = engine.evaluate_from_features(sym, feat, k=None, price_increment=spec["price_increment"])
        if sig_res.bar_close_ts <= 0:
            summary["skips"][sym] = sig_res.reason
            continue

        if sig_res.bar_close_ts <= int(last_bar_map.get(sym, 0) or 0):
            summary["skips"][sym] = "ALREADY_EVALUATED_BAR"
            continue
        last_bar_map[sym] = sig_res.bar_close_ts

        if _find_open_position(trading_service.active_positions, sym) is not None:
            summary["skips"][sym] = "POSITION_ALREADY_OPEN"
            continue

        if sig_res.signal not in ("LONG", "SHORT"):
            summary["skips"][sym] = sig_res.reason
            continue

        # Enforce Directional Cluster Cap (max 2 concurrent same-dir positions)
        same_dir_cnt = sum(
            1
            for p in (trading_service.active_positions or {}).values()
            if isinstance(p, dict)
            and str(p.get("strategy_engine") or "").upper() == "M2_SQUEEZE"
            and str(p.get("direction") or "").upper() == sig_res.signal
        )
        if same_dir_cnt >= dir_cap:
            summary["skips"][sym] = f"M2_SKIP_DIR_CAP ({same_dir_cnt}/{dir_cap})"
            logger.info(f"{sym} {sig_res.signal} skipped: {summary['skips'][sym]}")
            continue

        raw_px = await get_live_mark_price(trading_service, sym, sig_res.close_4h)
        fill_px = raw_px * (1.0 + slip_pct) if sig_res.signal == "LONG" else raw_px * (1.0 - slip_pct)
        al_sl = compute_initial_sl(sig_res.signal, fill_px, sig_res.atr14_4h, spec["price_increment"])
        if al_sl is None:
            summary["skips"][sym] = "M2_SKIP_INVALID_SL"
            continue

        cur_mtm_eq, _ = compute_mtm_equity(trading_service, price_map)
        sizing, size_reason = compute_m2_1r_order_size(
            execution_policy=exec_policy,
            equity_usd=cur_mtm_eq,
            risk_pct=risk_pct,
            fill_price=fill_px,
            sl_price=al_sl,
            size_increment=spec["size_increment"],
            min_size=spec["min_size"],
            min_notional=spec["min_notional"],
            taker_fee_per_side=taker_fee_side,
            native_min_notional_usd=native_min_notional,
        )
        if sizing is None:
            summary["skips"][sym] = size_reason
            logger.info(f"{sym} {sig_res.signal} skipped: {size_reason} (eq=${cur_mtm_eq:.2f}, fill=${fill_px:.4f}, sl=${al_sl:.4f})")
            continue

        exec_mode = "NATIVE_TPSL" if sizing.tier == "TIER_A_NATIVE" else "HYBRID_SOFTWARE_SL"
        is_sw = sizing.sl_protection_mode == "SOFTWARE_ONLY"
        thesis = (
            f"M2_SQUEEZE_TAIL | 1D EMA21={sig_res.ema21_1d:.2f} (1D_C={sig_res.close_1d:.2f}) | "
            f"4H BB breakout close={sig_res.close_4h:.4f} | ATR14={sig_res.atr14_4h:.4f} | {sizing.tier}"
        )

        opened = await trading_service.open_position(
            symbol=sym,
            direction=sig_res.signal,
            entry_price=fill_px,
            notional_usd=sizing.notional_usd,
            tp_price=None,
            sl_price=al_sl,
            leverage=5,
            original_thesis=thesis,
            contracts=sizing.contracts,
            atr_value=sig_res.atr14_4h,
            approved_risk_usd=sizing.planned_risk_usd,
            planned_risk_usd=sizing.planned_risk_usd,
            taker_fee_pct=taker_fee_side,
            base_risk_pct=risk_pct,
            final_risk_pct=risk_pct,
            cohort=sizing.tier,
            strategy_mode="M2_SQUEEZE_TAIL",
            macro_regime="HTF_1D_EMA21",
            use_software_tpsl=is_sw,
            software_sl_tp_only=is_sw,
            execution_mode=exec_mode,
            entry_type="M2_4H_BREAKOUT",
            strategy_engine="M2_SQUEEZE",
            open_tail=True,
            highest_4h_high=None,
            lowest_4h_low=None,
            last_chandelier_bar_ts=sig_res.bar_close_ts,
            atr14_4h=sig_res.atr14_4h,
            m2_entry_fee_usd=sizing.entry_fee_usd,
            m2_tier=sizing.tier,
        )
        if opened:
            summary["entries_opened"].append(
                {
                    "symbol": sym,
                    "direction": sig_res.signal,
                    "entry_price": round(fill_px, 6),
                    "sl_price": al_sl,
                    "contracts": sizing.contracts,
                    "notional_usd": round(sizing.notional_usd, 2),
                    "planned_risk_usd": round(sizing.planned_risk_usd, 4),
                    "tier": sizing.tier,
                }
            )
            logger.info(
                f"OPENED M2 {sig_res.signal} {sym}: qty={sizing.contracts} @ ${fill_px:.4f} "
                f"(notional=${sizing.notional_usd:.2f}, SL=${al_sl:.4f}, TP=OPEN_TAIL, 1R=${sizing.planned_risk_usd:.2f})"
            )
            if tg_service is not None:
                try:
                    await tg_service.send_message(
                        f"🚀 *M2 OPEN {sig_res.signal}* | `{sym}`\n"
                        f"Entry: `${fill_px:,.4f}` | SL: `${al_sl:,.4f}` | TP: `OPEN_TAIL`\n"
                        f"Size: `{sizing.contracts}` (`${sizing.notional_usd:.2f}`) | 1R Risk: `${sizing.planned_risk_usd:.2f}`\n"
                        f"Mode: `{sizing.tier}`"
                    )
                except Exception as tg_err:
                    logger.warning(f"Failed sending M2 entry alert: {tg_err}")
        else:
            summary["skips"][sym] = f"OPEN_FAILED ({getattr(trading_service, 'last_execution_status', 'UNKNOWN')})"

    hwm_state["last_bar_by_symbol"] = last_bar_map
    hwm_state["last_tick_ts"] = cur_now
    StateStore.save(HWM_STATE_FILE, hwm_state)
    return summary


async def run_daemon(run_once: bool = False) -> None:
    setup_m2_logger()

    if not bool(getattr(config, "SHADOW_MODE", False)):
        raise RuntimeError("run_m2_bot.py is locked to SHADOW_MODE=true for Phase 1.")
    if bool(getattr(config, "ENABLE_TELEGRAM_LISTENER", False)):
        raise RuntimeError("ENABLE_TELEGRAM_LISTENER must be false in M2 bot to prevent HTTP 409 conflict.")

    mem_dir = StateStore.get_memory_dir()
    symbols = parse_m2_symbols()
    logger.info("=" * 72)
    logger.info(
        f"Starting M2_SQUEEZE_TAIL Daemon | SHADOW_MODE={config.SHADOW_MODE} | "
        f"VirtualEquity=${config.SHADOW_VIRTUAL_EQUITY_USD:.2f} | MemoryDir={mem_dir}"
    )
    logger.info(
        f"Policy={config.M2_EXECUTION_POLICY} | Risk={config.M2_RISK_PCT}% | "
        f"DirCap={config.M2_DIR_CAP}/2 | MinNotional=${config.M2_MIN_NOTIONAL_USD:.2f} | "
        f"DDHalt={config.M2_MAX_DD_HALT_PCT}% | Symbols={','.join(symbols)}"
    )

    from core.nado_helper import create_configured_nado_client
    from services.market_data_service import MarketDataService
    from services.nado_trading_service import NadoTradingService
    from services.telegram_service import TelegramService

    signer_val = config.INK_PRIVATE_KEY.get_secret_value()
    nado_client = create_configured_nado_client(
        signer=signer_val if signer_val else None,
        network_name=config.NADO_NETWORK,
    )
    trade_logger = TradeLogger(base_dir=os.path.join(REPO_ROOT, "logs", "m2_decisions"))
    trading_service = NadoTradingService(nado_client=nado_client)
    mds = MarketDataService(exchange_name=f"Nado DEX ({config.NADO_NETWORK})", logger=trade_logger, nado_client=nado_client)
    tg_service = TelegramService()
    engine = M2SignalEngine()

    await trading_service.initialize(nado_client=nado_client)
    if hasattr(trading_service, "sync_with_exchange"):
        await trading_service.sync_with_exchange(is_startup=True)

    # Startup Warmup & Health Check across all E0 pairs
    now_ts = time.time()
    startup_candles = await fetch_e0_candles(mds, symbols, now_ts=now_ts)
    for sym in symbols:
        c4, c1d = startup_candles.get(sym, ([], []))
        feat = engine.compute_4h_1d_features(c4, c1d, now_ts=now_ts, already_closed=True)
        spec = get_symbol_spec(trading_service, sym)
        res = engine.evaluate_from_features(sym, feat, k=None, price_increment=spec["price_increment"])
        close_utc = (
            dt.datetime.fromtimestamp(res.bar_close_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            if res.bar_close_ts > 0
            else "NONE"
        )
        logger.info(
            f"Startup Check {sym}: closed_4H={feat['n4']}, closed_1D={feat['n1d']}, "
            f"last_4H_close={close_utc}, 1D_trend={res.trend_1d}, sq_prev3={res.squeeze_prev3}, status={res.reason}"
        )

    mtm_eq, cash_eq = compute_mtm_equity(trading_service)
    hwm_state = _load_hwm_state(float(config.SHADOW_VIRTUAL_EQUITY_USD))
    logger.info(
        f"Portfolio Ready | Cash=${cash_eq:.2f} | MTM=${mtm_eq:.2f} | Peak=${hwm_state['peak_equity_usd']:.2f} | "
        f"ActiveM2={len(trading_service.active_positions)}"
    )

    try:
        await tg_service.send_message(
            f"🟢 *M2_SQUEEZE_TAIL Shadow Started*\n"
            f"Equity: `${cash_eq:.2f}` | Policy: `{config.M2_EXECUTION_POLICY}` | DirCap: `{config.M2_DIR_CAP}/2`\n"
            f"Pairs: `{', '.join(symbols)}`\n"
            f"Memory: `memory_m2` | Listener: `OFF`"
        )
    except Exception as tg_err:
        logger.warning(f"Startup TG alert failed: {tg_err}")

    if run_once:
        # Only update Chandelier on existing positions & evaluate if within 5 min of a 4H close
        latest_close = max((startup_candles[s][0][-1]["close_timestamp"] if startup_candles[s][0] else 0) for s in symbols)
        near_close = (now_ts - latest_close) <= 300.0
        res_tick = await run_m2_tick(
            engine,
            mds,
            trading_service,
            tg_service,
            symbols=symbols,
            now_ts=now_ts,
            evaluate_entries=near_close,
        )
        logger.info(f"Single tick complete (evaluate_entries={near_close}): {res_tick}")
        return

    while True:
        now_ts = time.time()
        wake_ts = compute_next_4h_wake_ts(now_ts, buffer_sec=WAKE_BUFFER_SEC)
        wake_utc = dt.datetime.fromtimestamp(wake_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        wait_sec = max(1.0, wake_ts - now_ts)
        logger.info(f"Sleeping until next 4H closed-bar check at {wake_utc} ({wait_sec / 60.0:.1f} min)")

        while time.time() < wake_ts:
            rem = wake_ts - time.time()
            await asyncio.sleep(min(30.0, max(0.5, rem)))

        try:
            tick_res = await run_m2_tick(
                engine,
                mds,
                trading_service,
                tg_service,
                symbols=symbols,
                now_ts=time.time(),
                evaluate_entries=True,
            )
            logger.info(
                f"4H Tick Done | MTM=${tick_res.get('mtm_equity_usd', 0):.2f} | "
                f"DD={tick_res.get('dd_pct', 0):.2f}% | "
                f"ChandelierUpdates={tick_res.get('chandelier_updates', 0)} | "
                f"NewEntries={len(tick_res.get('entries_opened', []))} | "
                f"Active={len(trading_service.active_positions)}"
            )
        except Exception as e:
            logger.exception(f"Unhandled error in M2 4H tick: {e}")


if __name__ == "__main__":
    is_once = "--once" in sys.argv
    try:
        asyncio.run(run_daemon(run_once=is_once))
    except KeyboardInterrupt:
        logger.info("M2 daemon interrupted by user.")
