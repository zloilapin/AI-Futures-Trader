"""
Unified Risk & Loss Calculator for AI Futures Trader.
Centralizes calculation of price risk, round-trip taker trading fees,
slippage stress estimates, and funding cost estimates across RiskManager,
Pipeline, and NadoTradingService.
"""

import math
from dataclasses import dataclass
from typing import Optional, Any

@dataclass
class LossEstimationResult:
    contracts: float
    fill_price: float
    sl_price: float
    price_loss_usd: float
    taker_fee_pct: float
    fee_loss_usd: float
    total_expected_loss_usd: float
    slippage_stress_pct: float
    slippage_stress_usd: float
    funding_loss_usd: float
    total_stress_loss_usd: float
    max_tolerated_risk_usd: float

def validate_finite_positive(name: str, value: Any, allow_zero: bool = False, max_val: Optional[float] = None) -> float:
    """
    Validates that a numeric input is finite, numeric, and meets sign constraints.
    Rejects NaN, Inf, and non-numeric inputs immediately.
    """
    try:
        val = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {name}: non-numeric value {value!r}")
    if not math.isfinite(val):
        raise ValueError(f"Invalid {name}: value must be finite (got {val})")
    if allow_zero:
        if val < 0.0:
            raise ValueError(f"Invalid {name}: value cannot be negative (got {val})")
    else:
        if val <= 0.0:
            raise ValueError(f"Invalid {name}: value must be strictly positive (got {val})")
    if max_val is not None and val > max_val:
        raise ValueError(f"Invalid {name}: value {val} exceeds maximum allowed {max_val}")
    return val

def estimate_total_loss(
    contracts: float,
    fill_price: float,
    sl_price: float,
    taker_fee_pct: float = 0.0005,
    slippage_stress_pct: float = 0.001,
    funding_rate_hourly: float = 0.0,
    holding_hours: float = 4.0,
    approved_risk: Optional[float] = None,
    is_long: Optional[bool] = None
) -> LossEstimationResult:
    """
    Computes a comprehensive loss estimation for an open position hitting its stop-loss.
    
    1. Price Loss: contracts * |fill_price - sl_price|
    2. Fee Loss: contracts * (fill_price + sl_price) * taker_fee_pct (round-trip taker fees)
    3. Slippage Stress: contracts * sl_price * slippage_stress_pct (adverse SL trigger fill)
    4. Funding Cost: contracts * fill_price * |funding_rate_hourly| * holding_hours
    5. Total Expected Loss: Price Loss + Fee Loss
    6. Total Stress Loss: Total Expected Loss + Slippage Stress + Funding Cost
    7. Max Tolerated Risk: (approved_risk or Total Expected Loss) * 1.10 + 0.05
    """
    # Strict validation of all financial parameters (P1-3)
    c = validate_finite_positive("contracts", contracts)
    entry = validate_finite_positive("fill_price", fill_price)
    sl = validate_finite_positive("sl_price", sl_price)
    fee_rate = validate_finite_positive("taker_fee_pct", taker_fee_pct if taker_fee_pct is not None else 0.0005, allow_zero=True, max_val=0.50)
    slip_rate = validate_finite_positive("slippage_stress_pct", slippage_stress_pct if slippage_stress_pct is not None else 0.001, allow_zero=True, max_val=0.50)
    fr_val = float(funding_rate_hourly or 0.0)
    # Determine position side if not explicitly provided:
    # sl < entry -> LONG (stop is below fill)
    # sl > entry -> SHORT (stop is above fill)
    if is_long is None:
        if sl < entry:
            pos_is_long = True
        elif sl > entry:
            pos_is_long = False
        else:
            pos_is_long = None
    else:
        pos_is_long = is_long

    # Calculate adverse funding rate (only add cost when funding works against the position)
    if pos_is_long is True:
        # Long pays funding when rate is positive; receives funding (income) when negative
        adverse_fr = max(0.0, fr_val)
    elif pos_is_long is False:
        # Short pays funding when rate is negative; receives funding (income) when positive
        adverse_fr = max(0.0, -fr_val)
    else:
        adverse_fr = abs(fr_val)

    funding_rate = validate_finite_positive("funding_rate_hourly", adverse_fr, allow_zero=True, max_val=0.20)
    hours = validate_finite_positive("holding_hours", holding_hours if holding_hours is not None else 4.0, allow_zero=True, max_val=720.0)

    # Base price loss
    price_loss = round(c * abs(entry - sl), 4)

    # Round-trip taker fee (entry taker + exit taker).
    # For Tier B (< CLOB_MIN_NOTIONAL_USD), Nado enforces minimum taker fee notional ($100.0) per side.
    from core.config import CLOB_MIN_NOTIONAL_USD, config as _cfg
    _hybrid_enabled = bool(getattr(_cfg, "ENABLE_HYBRID_SUB100", True))
    _entry_notional = c * entry
    _exit_notional = c * sl
    if _hybrid_enabled and 0.0 < _entry_notional < CLOB_MIN_NOTIONAL_USD:
        _entry_fee_notional = max(_entry_notional, 100.0)
        _exit_fee_notional = max(_exit_notional, 100.0)
        fee_loss = round((_entry_fee_notional + _exit_fee_notional) * fee_rate, 4)
    else:
        fee_loss = round(c * (entry + sl) * fee_rate, 4)

    # Slippage stress on stop-loss market execution
    slippage_stress = round(c * sl * slip_rate, 4)

    # Holding funding cost (only adverse funding included)
    funding_loss = round(c * entry * funding_rate * hours, 4)

    # Aggregate figures
    total_expected = round(price_loss + fee_loss, 2)
    total_stress = round(price_loss + fee_loss + slippage_stress + funding_loss, 2)

    if approved_risk is not None and approved_risk > 0:
        base_budget = validate_finite_positive("approved_risk", approved_risk, allow_zero=True)
    else:
        base_budget = total_expected
    max_tolerated = round((base_budget * 1.10) + 0.05, 2)

    return LossEstimationResult(
        contracts=c,
        fill_price=entry,
        sl_price=sl,
        price_loss_usd=round(price_loss, 2),
        taker_fee_pct=fee_rate,
        fee_loss_usd=round(fee_loss, 2),
        total_expected_loss_usd=total_expected,
        slippage_stress_pct=slip_rate,
        slippage_stress_usd=round(slippage_stress, 2),
        funding_loss_usd=round(funding_loss, 2),
        total_stress_loss_usd=total_stress,
        max_tolerated_risk_usd=max_tolerated
    )

def calculate_max_tolerated_risk(approved_risk: float) -> float:
    """
    Uniform threshold formula: 10% relative tolerance + $0.05 dust floor.
    """
    risk = validate_finite_positive("approved_risk", approved_risk or 0.0, allow_zero=True)
    return round((risk * 1.10) + 0.05, 2)


def calculate_max_allowed_stress_loss(approved_risk: float) -> float:
    """
    Uniform stress loss ceiling: 30% relative tolerance + $0.15 dust buffer.
    Ensures identical stress tolerance across RiskManager, pre-dispatch, and fill verification.
    """
    risk = validate_finite_positive("approved_risk", approved_risk or 0.0, allow_zero=True)
    return round((risk * 1.30) + 0.15, 2)


def compute_execution_prices(
    current_price: float,
    direction: str,
    expected_slippage_pct: Optional[float] = None,
    half_spread_pct: float = 0.0,
    base_asset: str = "BTC"
) -> dict:
    """
    Unified price and slippage model across RiskManager, Pipeline, and NadoTradingService.
    Returns:
    - execution_entry: expected fill price for RR and sizing.
    - limit_price: worst-case crossing price for IOC exchange order.
    - slip_buffer: bounded slippage tolerance for exchange order (0.05% to 0.50%).
    - expected_slippage_pct: modelled slippage.
    """
    cp = validate_finite_positive("current_price", current_price)
    dir_upper = (direction or "LONG").strip().upper()

    # Modelled slippage
    if base_asset.upper() in ["BTC", "ETH"]:
        base_slip = 0.001  # 10 bps
    else:
        base_slip = 0.002  # 20 bps

    modelled_slip = max(base_slip, float(half_spread_pct or 0.0))
    if expected_slippage_pct is not None and expected_slippage_pct > 0:
        modelled_slip = max(modelled_slip, float(expected_slippage_pct))

    # Bounded slip_buffer for exchange order
    slip_buffer = min(0.005, max(0.0005, modelled_slip))

    if dir_upper == "LONG":
        execution_entry = round(cp * (1.0 + modelled_slip), 6)
        limit_price = round(cp * (1.0 + slip_buffer), 6)
    else:
        execution_entry = round(cp * (1.0 - modelled_slip), 6)
        limit_price = round(cp * (1.0 - slip_buffer), 6)

    return {
        "execution_entry": execution_entry,
        "limit_price": limit_price,
        "slip_buffer": slip_buffer,
        "expected_slippage_pct": modelled_slip
    }
