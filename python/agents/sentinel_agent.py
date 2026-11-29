import logging
from typing import Dict, Any, Optional
from core.logger import TradeLogger


def _compute_r_ratchet_floor(
    pos: Dict[str, Any],
    direction: str,
    entry: float,
    highest: float,
    lowest: float,
    planned_r_dist: float,
    mfe_r: float,
) -> tuple[Optional[float], Optional[str], str]:
    """
    Legacy R-Ratchet disabled (Via Negativa): early 0.50R / 1.00R / 1.25R profit locks removed
    so trends can breathe to full TP or LATE_BE.
    """
    return None, None, ""


def _apply_r_ratchet_and_finalize(
    pos: Dict[str, Any],
    direction: str,
    entry: float,
    current_price: float,
    current_sl: float,
    candidate_sl: Optional[float],
    new_state: str,
    reasoning: str,
    effective_min_improve: float,
    planned_r_dist: float,
    highest: float,
    lowest: float,
    mfe_r: float,
) -> Optional[Dict[str, Any]]:
    """
    Applies monotonic SL relocation with geometric side safety (10 bps buffer from live price).
    """
    if candidate_sl is None:
        return None

    if direction == "LONG":
        clamped_candidate = min(candidate_sl, current_price * (1.0 - 0.0010))
        new_sl = max(current_sl, clamped_candidate) if current_sl > 0 else clamped_candidate
        improvement = (new_sl - current_sl) if current_sl > 0 else new_sl
        valid_side = new_sl < current_price
    else:
        clamped_candidate = max(candidate_sl, current_price * (1.0 + 0.0010))
        new_sl = min(current_sl, clamped_candidate) if current_sl > 0 else clamped_candidate
        improvement = (current_sl - new_sl) if current_sl > 0 else new_sl
        valid_side = new_sl > current_price

    if not valid_side:
        return None

    if new_state == "LATE_BE":
        if current_sl == 0 or improvement > 1e-8:
            return {"new_sl": new_sl, "state": new_state, "reasoning": reasoning}
        return None

    min_hysteresis = (
        max(effective_min_improve, 0.15 * planned_r_dist)
        if (bool(pos.get("three_stage_trailing")) and planned_r_dist > 0)
        else effective_min_improve
    )
    if current_sl == 0 or improvement >= min_hysteresis:
        return {"new_sl": new_sl, "state": new_state, "reasoning": reasoning}
    return None


class SentinelAgent:
    """
    Deterministic Execution/Risk Controller for active positions.
    Manages Break-Even and Trailing Stops dynamically based on ATR.
    Replaces the old LLM-based logic.
    """
    def __init__(self, logger: TradeLogger, llm_client=None):
        self.name = "Sentinel_Agent"
        self.logger = logger
        # llm_client kept for signature compatibility with main.py, but unused.

    async def analyze(self, pos: Dict[str, Any], market_data: Dict[str, Any], profile_rules: dict, atr_value: float) -> Dict[str, Any]:
        """
        Evaluates if the SL should be moved to Break-Even or Trailed.
        Enforces monotonic SL (never worsen).
        """
        if not isinstance(pos, dict) or not isinstance(market_data, dict):
            return {"new_sl": None, "state": "PROTECTED", "reasoning": "Invalid position or market data dictionary."}

        current_state = pos.get("protection_state", "PROTECTED")
        try:
            entry = float(pos.get("entry_price", 0.0) or 0.0)
        except (TypeError, ValueError):
            entry = 0.0

        price_dict = market_data.get("price_data", {}) if isinstance(market_data.get("price_data"), dict) else {}
        try:
            current_price = float(price_dict.get("current_price", 0.0) or 0.0)
        except (TypeError, ValueError):
            current_price = 0.0

        try:
            current_sl = float(pos.get("sl_price", 0.0) or 0.0)
        except (TypeError, ValueError):
            current_sl = 0.0

        direction = str(pos.get("direction", "LONG")).upper()

        if entry <= 0 or current_price <= 0:
            return {"new_sl": None, "state": current_state, "reasoning": "Invalid price data."}

        try:
            highest = float(pos.get("highest_price", entry) or entry)
        except (TypeError, ValueError):
            highest = entry

        try:
            lowest = float(pos.get("lowest_price", entry) or entry)
        except (TypeError, ValueError):
            lowest = entry

        # Guarantee extremes consistency with current price and entry
        if direction == "LONG":
            highest = max(highest, entry, current_price)
            pos["highest_price"] = highest
        else:
            lowest = min(lowest, entry, current_price)
            pos["lowest_price"] = lowest

        # Resolve initial 1R reference strictly from immutable initial SL or planned_risk_usd / contracts
        # (never from a trailed SL in BREAK_EVEN/TRAILING/HALF_RISK_LOCK states)
        _raw_init_sl = float(pos.get("initial_sl_price") or pos.get("initial_sl") or pos.get("approved_sl_price") or 0.0)
        if _raw_init_sl > 0:
            if (direction == "LONG" and _raw_init_sl >= entry) or (direction == "SHORT" and _raw_init_sl <= entry):
                _raw_init_sl = 0.0

        cnt = float(pos.get("contracts", 0.0) or pos.get("amount", 0.0) or 0.0)
        p_risk = float(pos.get("planned_risk_usd", 0.0) or pos.get("approved_risk_usd", 0.0) or 0.0)
        _untrailed_states = ("PROTECTED", "SOFTWARE_PROTECTED", "NATIVE_SL_CONFIRMED", "SUBMITTING_PROTECTION")
        if _raw_init_sl <= 0 and not (p_risk > 0 and cnt > 0) and current_sl > 0 and current_state in _untrailed_states:
            if (direction == "LONG" and current_sl < entry) or (direction == "SHORT" and current_sl > entry):
                _raw_init_sl = current_sl

        # Update running Max Favorable Excursion (MFE in R-multiples)
        _mfe_r_basis = abs(entry - _raw_init_sl) if _raw_init_sl > 0 else ((p_risk / cnt) if (p_risk > 0 and cnt > 0) else 0.0)
        if _mfe_r_basis > 0 and entry > 0:
            peak_diff = (highest - entry) if direction == "LONG" else (entry - lowest)
            cur_mfe = round(max(0.0, peak_diff / _mfe_r_basis), 4)
            if cur_mfe > float(pos.get("max_favorable_excursion_r", 0.0) or 0.0):
                pos["max_favorable_excursion_r"] = cur_mfe

        # If position is explicitly flagged as requiring ATR reconciliation, preserve native SL and suspend trailing
        if pos.get("atr_reconciliation_required") and float(pos.get("atr_reference", 0.0) or 0.0) <= 0:
            return {
                "new_sl": None,
                "state": current_state,
                "reasoning": "Позиция требует сверки ATR. Биржевые SL/TP активны, автоматическое подтягивание приостановлено."
            }

        # Use the ATR at the time of entry to prevent shrinking thresholds when volatility drops
        try:
            ref_atr = float(pos.get("atr_reference", 0.0) or 0.0)
        except (TypeError, ValueError):
            ref_atr = 0.0
        eval_atr = ref_atr if ref_atr > 0 else (atr_value if atr_value > 0 else 0.0)

        if eval_atr <= 0 and _raw_init_sl <= 0 and not (p_risk > 0 and cnt > 0):
            return {"new_sl": None, "state": current_state, "reasoning": "Invalid ATR data."}

        if not isinstance(profile_rules, dict):
            profile_rules = {}

        from core.config import config

        # Calculate planned 1R distance from entry to immutable initial SL or planned_risk_usd / contracts
        initial_sl = _raw_init_sl
        if initial_sl > 0:
            planned_r_dist = abs(entry - initial_sl)
        elif p_risk > 0 and cnt > 0:
            planned_r_dist = p_risk / cnt
        elif current_sl > 0 and ((direction == "LONG" and current_sl < entry) or (direction == "SHORT" and current_sl > entry)):
            planned_r_dist = abs(entry - current_sl)
        else:
            planned_r_dist = max(eval_atr * 1.5, entry * 0.01)

        if pos.get("initial_sl") is None and initial_sl > 0:
            pos["initial_sl"] = initial_sl
        if pos.get("initial_sl_price") is None and initial_sl > 0:
            pos["initial_sl_price"] = initial_sl

        # Early R-Ratchet, Time-Stop, Breakout Stagnation, Half-Risk (0.75R), Early BE (1.15R),
        # and Parabolic Trailing are disabled. Keep only optional flag-gated LATE_BE.
        profit_distance = (current_price - entry) if direction == "LONG" else (entry - current_price)
        peak_profit = (highest - entry) if direction == "LONG" else (entry - lowest)
        if planned_r_dist > 0:
            current_r = profit_distance / planned_r_dist
            peak_r = peak_profit / planned_r_dist
        else:
            current_r = 0.0
            peak_r = 0.0
        effective_r = max(current_r, peak_r)
        mfe_r = max(float(pos.get("max_favorable_excursion_r", 0.0) or 0.0), float(effective_r))

        enable_late_be = bool(getattr(config, "ENABLE_LATE_BE", True))
        late_be_mfe_r = float(getattr(config, "LATE_BE_MFE_R", 1.5) or 1.5)
        late_be_lock_r = float(getattr(config, "LATE_BE_LOCK_R", 0.15) or 0.15)

        if not enable_late_be:
            return {
                "new_sl": None,
                "state": current_state,
                "reasoning": "Late Break-Even disabled (ENABLE_LATE_BE=False); initial SL preserved."
            }

        if mfe_r < late_be_mfe_r or planned_r_dist <= 0:
            return {
                "new_sl": None,
                "state": current_state,
                "reasoning": f"MFE={mfe_r:.2f}R < {late_be_mfe_r:.2f}R Late BE trigger; SL untouched."
            }

        target_sl = (entry + (late_be_lock_r * planned_r_dist)) if direction == "LONG" else (entry - (late_be_lock_r * planned_r_dist))
        reason = (
            f"Late Break-Even: MFE={mfe_r:.2f}R >= {late_be_mfe_r:.2f}R. "
            f"SL relocated to +{late_be_lock_r:.2f}R ({target_sl:.4f}) leaving trend room to TP."
        )
        finalized = _apply_r_ratchet_and_finalize(
            pos=pos,
            direction=direction,
            entry=entry,
            current_price=current_price,
            current_sl=current_sl,
            candidate_sl=target_sl,
            new_state="LATE_BE",
            reasoning=reason,
            effective_min_improve=0.0,
            planned_r_dist=planned_r_dist,
            highest=highest,
            lowest=lowest,
            mfe_r=mfe_r,
        )
        if finalized is not None:
            return finalized

        return {"new_sl": None, "state": current_state, "reasoning": "No update required."}


SentinelAgent.evaluate = SentinelAgent.analyze

SentinelAgent.update_trailing_sl = SentinelAgent.analyze
