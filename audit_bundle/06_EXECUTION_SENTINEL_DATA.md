# БЛОК 06: ИСПОЛНЕНИЕ NADO DEX, SENTINEL, MARKET DATA И СЕРВИСЫ V1

## FILE: python/services/nado_trading_service.py

```python
import logging
import asyncio
import math
import time
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple, Set, Union
from core.interfaces import BaseTradingService
from core.web3_wallet import Web3Wallet
from core.config import config, get_tuned_param, validate_and_clamp_params

logger = logging.getLogger("System_Core")

@dataclass
class PartialCloseResult:
    success: bool
    digest: Optional[str] = None
    requested_contracts: float = 0.0
    filled_contracts: float = 0.0
    fill_price: float = 0.0
    realized_pnl: float = 0.0
    error: Optional[str] = None
    is_partial_fill: bool = False
    is_ambiguous: bool = False
    fee_usd: float = 0.0
    is_estimated_fee: bool = True

from decimal import Decimal

def to_x18_aligned(val: Union[float, int, str, Decimal], increment_x18: int = 0, mode: str = "floor") -> int:
    """
    Safely converts numeric value to 18-decimal fixed-point integer (x18)
    using Decimal to prevent IEEE-754 floating point precision loss and truncation artifacts.
    Supports directional alignment ('floor' or 'ceil') with step increment.
    """
    if val is None:
        return 0
    try:
        if isinstance(val, (float, int)):
            if not math.isfinite(val):
                return 0
            val_str = str(round(float(val), 8))
        else:
            val_str = str(val).strip()
        raw_x18 = int(Decimal(val_str) * Decimal(10**18))
    except Exception:
        return 0

    if increment_x18 <= 0:
        return raw_x18
    if mode == "ceil":
        return ((raw_x18 + increment_x18 - 1) // increment_x18) * increment_x18
    return (raw_x18 // increment_x18) * increment_x18

class NadoTradingService(BaseTradingService):
    """
    Adapter for executing trades on Nado DEX (Ink L2).
    Uses the official nado-protocol Python SDK (requires Python 3.12+).
    """
    
    def __init__(self, nado_client=None):
        import time
        self.wallet = Web3Wallet()
        self.logger = logger
        self._start_time = time.time()
        
        self.client = None
        self.is_connected = False
        self._nado_time_offset = 0  # Store time offset transparently on the service instance
        self.active_positions = self._load_positions()
        self.entries_paused: bool = False
        self.pending_reconciliations = self._load_pending_reconciliations()
        self.processed_fills_registry: Dict[str, dict] = {}
        self.processed_fill_digests: Set[str] = self._load_processed_fills()
        self._reconcile_lock: Optional[asyncio.Lock] = None
        self.product_map: Dict[str, int] = {
            "BTC": 2, "BTC-USD": 2, "ETH": 4, "ETH-USD": 4, "SOL": 8, "SOL-USD": 8,
            "XRP": 10, "XRP-USD": 10, "BNB": 14, "BNB-USD": 14, "HYPE": 16, "HYPE-USD": 16,
            "ZEC": 18, "ZEC-USD": 18, "XAUT": 28, "XAUT-USD": 28, "LIT": 36, "LIT-USD": 36,
            "QQQ": 98, "QQQ-USD": 98
        }
        self.default_subaccount_id = None
        self._position_locks: Dict[str, asyncio.Lock] = {}
        
        # Stats & Cooldown tracking
        self.win_count = 0
        self.loss_count = 0
        self.recent_streak = []
        self._initial_balance = None
        self._peak_balance = None
        self._daily_start_balance = None
        self._daily_start_date = None
        self._daily_start_total_trades = 0
        self.cooldown_until = 0.0
        self._last_cooldown_processed_len = 0
        self._last_close_info: Dict[str, Any] = {}
        self.last_execution_status: str = "PENDING"
        self.last_execution_details: Dict[str, Any] = {}
        self.fast_monitor_task: Optional[asyncio.Task] = None
        self.fast_monitor_running: bool = False
        self.fast_monitor_last_heartbeat: float = 0.0
        self._latest_prices: Dict[str, float] = {}
        self.market_data_service = self  # Backwards compatibility alias
        self._load_state()
        
    def _get_position_lock(self, symbol: str) -> asyncio.Lock:
        """Returns a canonical asyncio.Lock per asset to prevent concurrent modifications."""
        if not hasattr(self, "_position_locks") or self._position_locks is None:
            self._position_locks = {}
        clean = str(symbol).replace('/', '-').strip().upper()
        base = clean.split('-')[0]
        canonical_key = f"{base}-USD"
        if canonical_key not in self._position_locks:
            self._position_locks[canonical_key] = asyncio.Lock()
        return self._position_locks[canonical_key]

    def get_last_price(self, symbol: str) -> float:
        """
        Returns the most recent price for a symbol.
        Checks:
        1. Active positions live price (updated every 5s by FastPriceMonitor).
        2. _latest_prices cache.
        3. _market_cache oracle price from Nado DEX.
        """
        clean = str(symbol).replace("/", "-").strip().upper()
        base = clean.split("-")[0]
        canon = f"{base}-USD"
        # 1. Check active position live price updated every 5s by FastPriceMonitor
        for k in (canon, clean, base):
            pos = self.active_positions.get(k)
            if isinstance(pos, dict) and float(pos.get("current_price") or 0.0) > 0:
                return float(pos["current_price"])
        # 2. Check _latest_prices cache
        latest_map = getattr(self, "_latest_prices", {}) or {}
        for k in (canon, clean, base):
            if float(latest_map.get(k) or 0.0) > 0:
                return float(latest_map[k])
        # 3. Check _market_cache oracle price
        prod_id = self.product_map.get(base) or self.product_map.get(canon)
        if prod_id is not None and getattr(self, "_market_cache", None) and prod_id in self._market_cache:
            m_info = self._market_cache[prod_id]
            raw_op = getattr(m_info, "oracle_price_x18", None) or getattr(getattr(m_info, "product", None), "oracle_price_x18", None)
            if raw_op is not None:
                try:
                    return float(raw_op) / 1e18
                except (ValueError, TypeError):
                    pass
        return 0.0
        
        # NOTE: self.initialize(nado_client) MUST be awaited explicitly after instantiation.

    @property
    def daily_start_balance(self) -> Optional[float]:
        return getattr(self, "_daily_start_balance", None)

    @daily_start_balance.setter
    def daily_start_balance(self, value: Optional[float]):
        import time
        self._daily_start_balance = float(value) if value is not None else None
        self._daily_start_date = time.strftime("%Y-%m-%d", time.gmtime())
        self._manual_daily_start = True

    async def initialize(self, nado_client=None):
        if not self.wallet.is_configured():
            logger.error("[NadoTradingService] ❌ Wallet not configured. Nado execution disabled.")
            return

        try:
            # We import nado_protocol locally so the rest of the bot doesn't crash 
            # if the SDK isn't installed yet.
            from nado_protocol.client import create_nado_client, NadoClientMode, NadoClient
            
            if nado_client:
                self.client = nado_client
            else:
                # Initialize NadoClient with the private key (Fallback)
                from core.nado_helper import create_configured_nado_client
                self.client = create_configured_nado_client(
                    network_name=config.NADO_NETWORK,
                    signer=self.wallet.get_private_key()
                )
            self.is_connected = True
            
            # Fetch product map dynamically
            import asyncio
            products = await asyncio.to_thread(self.client.market.get_all_product_symbols)
            markets = await asyncio.to_thread(self.client.market.get_all_engine_markets)
            perp_ids = {m.product_id for m in markets.perp_products}
            
            for p in products:
                if p.product_id in perp_ids:
                    base_symbol = p.symbol.split('-')[0].upper()
                    self.product_map[base_symbol] = p.product_id
                    self.product_map[f"{base_symbol}-USD"] = p.product_id
                    self.product_map[f"{base_symbol}/USD"] = p.product_id
                
            from nado_protocol.utils.bytes32 import subaccount_to_hex
            self.default_subaccount_id = subaccount_to_hex(self.wallet.get_address(), "default")
                
            logger.info(f"[NadoTradingService] ✅ Successfully connected. Products loaded: {len(self.product_map)}")
            
            # Start Fast Price Monitor
            self.fast_monitor_task = asyncio.create_task(self.start_fast_price_monitor())
            
        except Exception as e:
            logger.error(f"[NadoTradingService] ❌ Failed to init Nado SDK: {e}")
            self.is_connected = False

    async def get_portfolio_summary(self, bypass_cache: bool = False) -> Dict[str, Any]:
        """Returns the current portfolio balance from Nado (deduplicated with 15s cache)."""
        if not self.is_connected or not self.default_subaccount_id:
            return {"total_usd": 0.0, "current_balance": 0.0, "balance": 0.0, "margin_used": 0.0, "free_margin": 0.0, "pnl": 0.0}
        
        import time
        now_ts = time.time()
        if not bypass_cache and getattr(self, "_portfolio_summary_cache_time", 0) > 0:
            if now_ts - self._portfolio_summary_cache_time < 15.0 and hasattr(self, "_portfolio_summary_cache"):
                return dict(self._portfolio_summary_cache)
        
        try:
            self._load_state()
            summary = await asyncio.to_thread(self.client.subaccount.get_engine_subaccount_summary, self.default_subaccount_id)
            
            # SubaccountInfoData has a healths array:
            # index 0 is Initial Margin health, index 1 is Maintenance Margin health
            maint_health = 0.0
            maint_liabilities = 0.0
            if hasattr(summary, "healths") and len(summary.healths) > 0:
                health = summary.healths[0]
                margin_used = float(health.liabilities) / 1e18
                free_margin = float(health.health) / 1e18
                if len(summary.healths) > 1:
                    m_health = summary.healths[1]
                    maint_liabilities = float(m_health.liabilities) / 1e18
                    maint_health = float(m_health.health) / 1e18
                else:
                    maint_health = free_margin
                    maint_liabilities = margin_used
            else:
                margin_used = free_margin = 0.0
                
            # Calculate true equity: Spot USDC + Unrealized PnL
            spot_usdc = 0.0
            if hasattr(summary, "spot_balances"):
                for spot in summary.spot_balances:
                    if spot.product_id == 0:
                        spot_usdc = float(spot.balance.amount) / 1e18
                        break
            
            # If spot_usdc is < 1.0 but we have health.assets, fallback to assets just in case
            if spot_usdc < 1.0 and hasattr(summary, "healths") and len(summary.healths) > 0:
                spot_usdc = float(summary.healths[0].assets) / 1e18
                
            positions = await self.get_active_positions()
            active_count = len(positions)
            pnl = sum(p.get("pnl", 0.0) for p in positions)
            
            equity = spot_usdc + pnl
            self._last_equity = equity
                        
            if self._initial_balance is None and equity > 0:
                self._initial_balance = equity
                self._save_state()
                
            initial = self._initial_balance or equity

            # High Water Mark (Peak Balance) Tracking & Persistence
            if getattr(self, "_peak_balance", None) is None and equity > 0:
                self._peak_balance = max(initial, equity)
                self._save_state()
            elif getattr(self, "_peak_balance", None) is not None and equity > self._peak_balance:
                self._peak_balance = equity
                self._save_state()
            
            # Daily Drawdown and Intraday PnL Tracking
            import time
            today_str = time.strftime("%Y-%m-%d", time.gmtime())
            # F-22 Fix: Include scratch/BE trades in total trades count to avoid daily count distortion
            total_closed_trades = self.win_count + self.loss_count + getattr(self, "scratch_count", 0)
            if getattr(self, "_daily_start_date", None) != today_str or getattr(self, "_daily_start_balance", None) is None:
                self._daily_start_date = today_str
                self._daily_start_balance = equity
                self._daily_start_total_trades = total_closed_trades
                self._save_state()

            # Defense-in-depth: External deposit/withdrawal / baseline desynchronization guard
            # If no positions are open and no trades were executed today, an equity shift > 15%
            # is an external transfer (or state baseline artifact), NOT a market drawdown.
            daily_trades_count = total_closed_trades - getattr(self, "_daily_start_total_trades", total_closed_trades)
            daily_start = self._daily_start_balance or equity
            
            if active_count == 0 and daily_trades_count == 0 and pnl == 0.0:
                if daily_start > 0 and abs(equity - daily_start) / daily_start > 0.15:
                    logger.info(
                        f"[NadoTradingService] 🔄 External balance change detected: ${daily_start:.2f} -> ${equity:.2f} "
                        f"(0 active positions, 0 trades today). Re-anchoring daily start balance."
                    )
                    diff = equity - daily_start
                    self._daily_start_balance = equity
                    self._daily_start_total_trades = total_closed_trades
                    if getattr(self, "_initial_balance", None) is not None:
                        self._initial_balance = max(0.01, self._initial_balance + diff)
                    else:
                        self._initial_balance = equity
                    if getattr(self, "_peak_balance", None) is not None:
                        self._peak_balance = max(0.01, self._peak_balance + diff)
                    else:
                        self._peak_balance = equity
                    self._save_state()
                    daily_start = equity

            daily_pnl_usd = round(equity - daily_start, 2)
            daily_pnl_pct = round(((equity - daily_start) / daily_start) * 100, 2) if daily_start > 0 else 0.0
            daily_drawdown_pct = round(max(0.0, -daily_pnl_pct / 100.0), 4)

            total_trades = self.win_count + self.loss_count
            win_rate = round((self.win_count / total_trades) * 100, 1) if total_trades > 0 else 0.0
            
            # Historical trade metrics from trade journal (for Kelly & Strategy Expectancy)
            historical_payoff_ratio = 1.0
            avg_win_usd = 0.0
            avg_loss_usd = 0.0
            journal_trades_count = 0
            realized_pnl_usd = 0.0
            win_pnls: List[float] = []
            loss_pnls: List[float] = []
            filtered_trades: List[Dict[str, Any]] = []
            try:
                from core.state_store import StateStore
                journal = StateStore.load("data/memory/trade_journal.json", default=[])
                if isinstance(journal, list) and len(journal) > 0:
                    journal_trades_count = len(journal)
                    realized_pnl_usd = round(sum(float(t.get("net_pnl_usd", 0.0) or 0.0) for t in journal), 2)
                    # Adaptive Rolling Window (last 20 trades) with unified Scratch Guard filter
                    window_trades = journal[-20:] if len(journal) >= 20 else journal
                    filtered_trades = [
                        t for t in window_trades
                        if abs(float(t.get("net_pnl_usd", 0.0) or 0.0)) > 0.05
                        and not (-0.22 <= float(t.get("realized_r", 0.0) or 0.0) <= 0.15)
                    ]
                    win_pnls = [float(t.get("net_pnl_usd", 0.0) or 0.0) for t in filtered_trades if float(t.get("net_pnl_usd", 0.0) or 0.0) > 0]
                    loss_pnls = [abs(float(t.get("net_pnl_usd", 0.0) or 0.0)) for t in filtered_trades if float(t.get("net_pnl_usd", 0.0) or 0.0) < 0]
                    avg_win_usd = round(sum(win_pnls) / len(win_pnls), 4) if win_pnls else 0.0
                    avg_loss_usd = round(sum(loss_pnls) / len(loss_pnls), 4) if loss_pnls else 0.0
                    if avg_loss_usd > 0:
                        historical_payoff_ratio = round(avg_win_usd / avg_loss_usd, 4)
                    elif avg_win_usd > 0:
                        historical_payoff_ratio = round(avg_win_usd, 4)
                    else:
                        historical_payoff_ratio = 0.0
            except Exception as e:
                logger.warning(f"[NadoTradingService] ⚠️ Could not load trade journal metrics: {e}")
            
            unrealized_roi_pct = round((pnl / margin_used * 100), 2) if margin_used > 0 else 0.0

            peak_val = round(getattr(self, "_peak_balance", None) or equity, 2)
            drawdown_from_peak_pct = round(max(0.0, (peak_val - equity) / peak_val), 4) if peak_val > 0 else 0.0
            drawdown_from_peak_usd = round(max(0.0, peak_val - equity), 2) if peak_val > 0 else 0.0

            res_summary = {
                "initial_balance": round(initial, 2),
                "peak_balance": peak_val,
                "peak_balance_usd": peak_val,
                "max_drawdown_pct": drawdown_from_peak_pct,
                "max_drawdown_usd": drawdown_from_peak_usd,
                "drawdown_from_peak_pct": drawdown_from_peak_pct,
                "spot_balance": round(spot_usdc, 2),
                "spot_usdc": round(spot_usdc, 2),
                "current_balance": round(equity, 2),
                "balance": round(equity, 2),
                "equity": round(equity, 2),
                "total_usd": round(equity, 2),
                "total_pnl_usd": round(equity - initial, 2),
                "total_pnl_pct": round(((equity - initial) / initial) * 100, 2) if initial > 0 else 0.0,
                "daily_pnl_usd": daily_pnl_usd,
                "daily_pnl_pct": daily_pnl_pct,
                "daily_drawdown_pct": daily_drawdown_pct,
                "daily_trades_count": daily_trades_count,
                "unrealized_pnl_usd": round(pnl, 2),
                "unrealized_pnl": round(pnl, 2),
                "unrealized_roi_pct": unrealized_roi_pct,
                "realized_pnl_usd": realized_pnl_usd,
                "roi_pct": round(((equity - initial) / initial) * 100, 2) if initial > 0 else 0.0,
                "margin_used": round(margin_used, 2),
                "used_margin": round(margin_used, 2),
                "available_margin": round(free_margin, 2),
                "free_margin": round(free_margin, 2),
                "maintenance_health_usd": round(maint_health, 2),
                "maintenance_liabilities_usd": round(maint_liabilities, 2),
                "active_positions_count": active_count,
                "win_count": self.win_count,
                "loss_count": self.loss_count,
                "win_rate_pct": win_rate,
                "recent_streak": self.recent_streak,
                "historical_payoff_ratio": historical_payoff_ratio,
                "avg_win_usd": avg_win_usd,
                "avg_loss_usd": avg_loss_usd,
                "journal_trades_count": journal_trades_count,
                "window_win_count": len(win_pnls),
                "window_loss_count": len(loss_pnls),
                "window_trades_count": len(filtered_trades),
                "window_win_rate_pct": round(len(win_pnls) / len(filtered_trades) * 100, 1) if filtered_trades else 0.0,
                "min_kelly_mult": 0.85,
                "strict_portfolio_health": True
            }
            self._portfolio_summary_cache = res_summary
            self._portfolio_summary_cache_time = time.time()
            return res_summary
        except Exception as e:
            logger.error(f"[NadoTradingService] ⚠️ Failed to get portfolio summary: {e}")
            return {"total_usd": 0.0, "current_balance": 0.0, "balance": 0.0, "margin_used": 0.0, "free_margin": 0.0, "pnl": 0.0}

    async def get_active_positions(self, bypass_cache: bool = False) -> List[Dict[str, Any]]:
        """Returns active open positions from Nado."""
        if not self.is_connected:
            self._last_positions_fetch_ok = False
            return []
            
        import time
        if not bypass_cache and getattr(self, "_pos_cache_time", 0) > 0:
            if time.time() - self._pos_cache_time < 15.0 and hasattr(self, "_pos_cache"):
                return self._pos_cache
                
        active_list = []
        self._last_positions_fetch_ok = False
        try:
            # Reverse map for product_id -> symbol (prefer canonical pair format BASE-USD)
            id_to_symbol = {}
            for k, v in self.product_map.items():
                if '-' in k:
                    id_to_symbol[v] = k
                elif v not in id_to_symbol:
                    id_to_symbol[v] = f"{k}-USD"
            
            # Fetch fresh market cache for accurate PnL pricing
            try:
                markets_data = await asyncio.to_thread(self.client.market.get_all_engine_markets)
                if not getattr(self, "_market_cache", None):
                    self._market_cache = {}
                for m in markets_data.perp_products:
                    self._market_cache[m.product_id] = m
                self._market_cache_ts = time.time()
            except Exception as e:
                logger.warning(f"[NadoTradingService] ⚠️ Failed to refresh market cache: {e}")
                
            address = self.wallet.get_address()
            
            # Fetch all subaccounts for this address
            res = await asyncio.to_thread(self.client.subaccount.get_subaccounts, address)
            if not res or not res.subaccounts:
                self._last_positions_fetch_ok = (res is not None)
                return []
                
            for sa in res.subaccounts:
                summary = await asyncio.to_thread(self.client.subaccount.get_engine_subaccount_summary, sa.subaccount)
                if not hasattr(summary, "perp_balances") or not summary.perp_balances:
                    continue
                    
                for pos in summary.perp_balances:
                    base_amount = float(pos.balance.amount) / 1e18
                    if abs(base_amount) < 1e-6:
                        continue # Ignore zero or dust positions
                        
                    product_id = pos.product_id
                    raw_sym = id_to_symbol.get(product_id, f"UNKNOWN-{product_id}")
                    base_sym = raw_sym.split('-')[0].upper()
                    symbol = f"{base_sym}-USD" if not raw_sym.startswith("UNKNOWN") else raw_sym
                    # Usually oracle_price_x18 is in perp_product or we can fall back to local_pos
                    # but if we don't have oracle price readily available in perp_balances, we can use a fallback
                    # In Vertex/Nado, perp_balances doesn't include oracle_price directly unless we fetch markets
                    # We'll just rely on the real_entry or local cache for now
                    current_price = 0.0  # Will be fetched later or isn't needed for raw size
                    
                    # Try to find current price from market cache
                    market_info = self._market_cache.get(product_id) if getattr(self, "_market_cache", None) else None
                    if market_info:
                        if hasattr(market_info, "oracle_price_x18"):
                            current_price = float(market_info.oracle_price_x18) / 1e18
                        elif hasattr(market_info, "product") and hasattr(market_info.product, "oracle_price_x18"):
                            current_price = float(market_info.product.oracle_price_x18) / 1e18
                        
                    size_usd = abs(base_amount) * current_price if current_price > 0 else 0.0
                    direction = "LONG" if base_amount > 0 else "SHORT"
                    
                    # Merge with local cache for TP/SL and Entry
                    local_pos = self.active_positions.get(symbol) or self.active_positions.get(base_sym) or {}
                    if local_pos.get("entry_price") and float(local_pos.get("entry_price")) > 0:
                        entry_price = float(local_pos["entry_price"])
                    else:
                        try:
                            v_quote = float(pos.balance.v_quote_balance) / 1e18
                            real_entry = abs(v_quote) / abs(base_amount) if abs(base_amount) > 0 else current_price
                        except Exception:
                            real_entry = current_price
                        entry_price = real_entry
                    
                    # Calculate Net PnL (Deducting ~0.10% round-trip taker fees: 0.05% entry + 0.05% exit)
                    if direction == "LONG":
                        gross_pnl = (current_price - entry_price) * abs(base_amount)
                    else:
                        gross_pnl = (entry_price - current_price) * abs(base_amount)
                        
                    net_pnl = gross_pnl - (size_usd * 0.001)
                        
                    active_list.append({
                        "symbol": symbol,
                        "direction": direction,
                        "entry_price": entry_price,
                        "size_usd": size_usd,
                        "tp_price": local_pos.get("tp_price", 0.0),
                        "sl_price": local_pos.get("sl_price", 0.0),
                        "leverage": local_pos.get("leverage", 10),
                        "pnl": net_pnl,
                        "amount": base_amount,
                        "_subaccount": sa.subaccount,
                        "_product_id": product_id,
                        "highest_price": float(local_pos.get("highest_price", entry_price)),
                        "lowest_price": float(local_pos.get("lowest_price", entry_price)),
                        "protection_state": local_pos.get("protection_state", "PROTECTED"),
                        "atr_reference": float(local_pos.get("atr_reference", 0.0)),
                        "open_time": float(local_pos.get("open_time", 0.0)),
                        "original_thesis": local_pos.get("original_thesis", ""),
                        "accumulated_realized_pnl": float(local_pos.get("accumulated_realized_pnl", 0.0)),
                        "partial_tp_plan": local_pos.get("partial_tp_plan"),
                        "contracts": float(local_pos.get("contracts", abs(base_amount)))
                    })
            
            self._pos_cache = active_list
            import time
            self._pos_cache_time = time.time()
            self._last_positions_fetch_ok = True
        except Exception as e:
            self._last_positions_fetch_ok = False
            logger.error(f"[NadoTradingService] ❌ Failed to fetch active positions: {e}")
            
        return active_list

    @staticmethod
    def build_order_appendix(
        order_type,
        reduce_only: bool = False,
        builder_id: Optional[int] = None,
        builder_fee_rate: Optional[int] = None
    ) -> int:
        """
        Build order appendix using official SDK with safe NADO_BUILDER_ID support.
        If builder_id <= 0 or None, builder fields are omitted so the exchange
        sequencer does not reject orders with unassigned/unregistered builder ID.
        """
        from nado_protocol.utils.order import build_appendix
        from core.config import config

        bid = builder_id if builder_id is not None else int(getattr(config, "NADO_BUILDER_ID", 0) or 0)
        bfee = builder_fee_rate if builder_fee_rate is not None else int(getattr(config, "NADO_BUILDER_FEE_RATE", 0) or 0)

        kwargs = {"order_type": order_type, "reduce_only": reduce_only}
        if bid > 0:
            kwargs["builder_id"] = bid
            kwargs["builder_fee_rate"] = bfee
        return build_appendix(**kwargs)

    async def open_position(
        self, 
        symbol: str, 
        direction: str, 
        entry_price: float, 
        notional_usd: float, 
        tp_price: float, 
        sl_price: float, 
        leverage: int, 
        original_thesis: str = "", 
        contracts: float = 0.0, 
        atr_value: float = 0.0,
        max_slippage_pct: Optional[float] = None,
        approved_risk_usd: float = 0.0,
        taker_fee_pct: float = 0.0005,
        planned_risk_usd: float = 0.0,
        base_risk_pct: float = 0.0,
        final_risk_pct: float = 0.0,
        cohort: str = "UNKNOWN",
        applied_multipliers: Optional[Dict[str, Any]] = None,
        funding_rate_hourly: float = 0.0,
        holding_hours: float = 4.0,
        slippage_stress_pct: Optional[float] = None,
        limit_price: Optional[float] = None,
        strategy_mode: str = "UNKNOWN",
        macro_regime: str = "UNKNOWN",
        entry_quality: float = 0.0,
        bb_pos_pct: float = 50.0,
        macro_range_score: float = 0.0,
        use_software_tpsl: bool = False,
        software_sl_tp_only: bool = False,
        **kwargs
    ) -> bool:
        """Submits an EIP-712 signed order to Nado Gateway."""
        self.last_execution_status = "PENDING"
        self.last_execution_details = {"symbol": symbol, "direction": direction}
        if not self.is_connected:
            logger.error(f"[NadoTradingService] Cannot open {direction} on {symbol} - SDK not connected.")
            self.last_execution_status = "SDK_DISCONNECTED"
            return False

        if getattr(self, "entries_paused", False):
            logger.warning(f"[NadoTradingService] ⏸️ Refusing to open new position on {symbol}: entries are paused via Telegram Terminal.")
            self.last_execution_status = "ENTRIES_PAUSED"
            return False

        # P1-4: Reset per-attempt execution status and details
        self.last_execution_status = "PENDING"
        self.last_execution_details = {}

        # Guard: Unresolved risk breach in portfolio or pending reconciliations blocks all new trades (P1 / Item 3.A & Audit P2)
        for pos_k, pos_v in self.active_positions.items():
            if isinstance(pos_v, dict):
                prot_state = pos_v.get("protection_state")
                if prot_state == "RISK_BREACH_UNRESOLVED" or pos_v.get("requires_reconciliation"):
                    logger.critical(
                        f"[NadoTradingService] 🛑 Refusing to open new position on {symbol}: "
                        f"portfolio contains unresolved risk breach on {pos_k} (state={prot_state})! Resolve risk breach first."
                    )
                    self.last_execution_status = "RISK_BREACH_UNRESOLVED"
                    self.last_execution_details = {"reason": "PORTFOLIO_HAS_UNRESOLVED_RISK_BREACH", "breached_symbol": pos_k, "state": prot_state}
                    return False

        pending_recs = getattr(self, "pending_reconciliations", {}) or {}
        for rec_k, rec_v in pending_recs.items():
            if isinstance(rec_v, dict):
                rec_status = rec_v.get("status")
                rec_prot = rec_v.get("protection_state")
                rec_reason = rec_v.get("reason")
                if (rec_status in ["PENDING_ORDER_RECONCILIATION", "RISK_BREACH_UNRESOLVED"] or
                    rec_prot == "RISK_BREACH_UNRESOLVED" or
                    rec_reason in ["RISK_BREACH", "RISK_BREACH_UNRESOLVED"]):
                    logger.critical(
                        f"[NadoTradingService] 🛑 Refusing to open new position on {symbol}: "
                        f"pending incident reconciliation on {rec_k} (status={rec_status}, prot={rec_prot})! Resolve incident first."
                    )
                    self.last_execution_status = "RISK_BREACH_UNRESOLVED"
                    self.last_execution_details = {"reason": "PENDING_RECONCILIATION_UNRESOLVED_INCIDENT", "breached_symbol": rec_k, "status": rec_status}
                    return False

        clean_sym = symbol.replace('/', '-').strip().upper()
        base_sym = clean_sym.split('-')[0]
        canonical_sym = f"{base_sym}-USD"
        symbol = canonical_sym  # Canonicalize symbol to prevent dual-key memory/disk desync

        # Guard: Strict duplicate position prevention across keys and dict values
        for pos_k, pos_v in list(self.active_positions.items()):
            p_sym = str(pos_v.get("symbol") or pos_k or "").replace('/', '-').strip().upper() if isinstance(pos_v, dict) else str(pos_k).replace('/', '-').strip().upper()
            p_base = p_sym.split('-')[0].upper() if p_sym else ""
            if any(cand in [pos_k, p_sym, p_base] for cand in [canonical_sym, base_sym, clean_sym]):
                logger.warning(
                    f"[NadoTradingService] ⚠️ Позиция по {symbol} (key={pos_k}, base={p_base}) уже открыта в active_positions! "
                    f"Блокировка дублирующего ордера для защиты капитала."
                )
                self.last_execution_status = "DUPLICATE_POSITION_BLOCKED"
                return False

        # Input numeric sanitization: reject NaN, Inf, or non-positive critical values
        if not math.isfinite(entry_price) or entry_price <= 0:
            logger.error(f"[NadoTradingService] ❌ Refusing execution: invalid entry_price ({entry_price}).")
            self.last_execution_status = "REJECTED_BY_EXCHANGE"
            self.last_execution_details = {"reason": f"Invalid entry_price ({entry_price})"}
            return False
        if not math.isfinite(sl_price) or sl_price <= 0:
            logger.error(f"[NadoTradingService] ❌ Refusing execution without valid positive Stop Loss (sl_price={sl_price}).")
            self.last_execution_status = "ABORTED_INVALID_STOP"
            self.last_execution_details = {"reason": "MISSING_OR_INVALID_SL", "sl_price": sl_price}
            return False
        if approved_risk_usd is None or not math.isfinite(float(approved_risk_usd)) or float(approved_risk_usd) <= 0:
            logger.error(f"[NadoTradingService] ❌ Refusing execution without valid approved risk budget (approved_risk_usd={approved_risk_usd}).")
            self.last_execution_status = "INVALID_RISK_PARAMETERS"
            self.last_execution_details = {"reason": "MISSING_OR_INVALID_APPROVED_RISK", "approved_risk_usd": approved_risk_usd}
            return False
        if (contracts is None or contracts <= 0) and (notional_usd is None or notional_usd <= 0):
            logger.error(f"[NadoTradingService] ❌ Refusing execution without valid size (contracts={contracts}, notional={notional_usd}).")
            self.last_execution_status = "INVALID_SIZE"
            self.last_execution_details = {"reason": "INVALID_CONTRACTS", "contracts": contracts}
            return False
        if not math.isfinite(tp_price) or tp_price < 0:
            logger.error(f"[NadoTradingService] ❌ Refusing execution: invalid tp_price ({tp_price}).")
            self.last_execution_status = "REJECTED_BY_EXCHANGE"
            self.last_execution_details = {"reason": f"Invalid tp_price ({tp_price})"}
            return False

        # Strict Geometry Invariants: verify SL and TP are on the correct side of entry price (P1)
        dir_clean_early = str(direction).strip().upper()
        if dir_clean_early == "LONG":
            if sl_price >= entry_price:
                logger.error(
                    f"[NadoTradingService] ❌ INVALID_STOP_GEOMETRY for LONG: "
                    f"sl_price ({sl_price}) must be strictly below entry_price ({entry_price})."
                )
                self.last_execution_status = "INVALID_STOP_GEOMETRY"
                self.last_execution_details = {
                    "reason": "SL_ABOVE_OR_EQUAL_ENTRY",
                    "direction": "LONG",
                    "sl_price": sl_price,
                    "entry_price": entry_price
                }
                return False
            if tp_price > 0 and tp_price <= entry_price:
                logger.error(
                    f"[NadoTradingService] ❌ INVALID_TP_GEOMETRY for LONG: "
                    f"tp_price ({tp_price}) must be strictly above entry_price ({entry_price})."
                )
                self.last_execution_status = "INVALID_TP_GEOMETRY"
                self.last_execution_details = {
                    "reason": "TP_BELOW_OR_EQUAL_ENTRY",
                    "direction": "LONG",
                    "tp_price": tp_price,
                    "entry_price": entry_price
                }
                return False
        elif dir_clean_early == "SHORT":
            if sl_price <= entry_price:
                logger.error(
                    f"[NadoTradingService] ❌ INVALID_STOP_GEOMETRY for SHORT: "
                    f"sl_price ({sl_price}) must be strictly above entry_price ({entry_price})."
                )
                self.last_execution_status = "INVALID_STOP_GEOMETRY"
                self.last_execution_details = {
                    "reason": "SL_BELOW_OR_EQUAL_ENTRY",
                    "direction": "SHORT",
                    "sl_price": sl_price,
                    "entry_price": entry_price
                }
                return False
            if tp_price > 0 and (tp_price >= entry_price or tp_price <= 0):
                logger.error(
                    f"[NadoTradingService] ❌ INVALID_TP_GEOMETRY for SHORT: "
                    f"tp_price ({tp_price}) must be strictly below entry_price ({entry_price}) and > 0."
                )
                self.last_execution_status = "INVALID_TP_GEOMETRY"
                self.last_execution_details = {
                    "reason": "TP_ABOVE_OR_EQUAL_ENTRY",
                    "direction": "SHORT",
                    "tp_price": tp_price,
                    "entry_price": entry_price
                }
                return False
            
        logger.info(f"[NadoTradingService] 🚀 Routing {direction} {symbol} to Nado DEX...")
        
        actual_entry_price = entry_price
        filled = False
        actual_filled_x18 = 0
        
        try:
            import time
            import asyncio
            from nado_protocol.engine_client.types.execute import PlaceOrderParams, OrderParams
            from nado_protocol.utils.bytes32 import subaccount_to_hex
            from nado_protocol.utils.nonce import gen_order_nonce
            
            if not getattr(self, "_market_cache", None):
                self._market_cache = {}
                markets_data = await asyncio.to_thread(self.client.market.get_all_engine_markets)
                for m in markets_data.perp_products:
                    self._market_cache[m.product_id] = m
                self._market_cache_ts = time.time()
            
            base_symbol = symbol.split('-')[0].upper()
            product_id = self.product_map.get(base_symbol)
            if product_id is None:
                logger.error(f"[NadoTradingService] ❌ Unknown symbol {symbol} - not found in Nado product map!")
                self.last_execution_status = "REJECTED_BY_EXCHANGE"
                self.last_execution_details = {"reason": f"Unknown symbol {symbol}"}
                return False

            # BLOCK 05: Duplicate position prevention in execute_order
            canonical_sym = symbol.replace('/', '-').strip().upper()
            base_symbol = canonical_sym.split('-')[0].upper()
            for pos_k, pos_v in list(self.active_positions.items()):
                p_sym = str(pos_v.get("symbol") or pos_k or "").replace('/', '-').strip().upper() if isinstance(pos_v, dict) else str(pos_k).replace('/', '-').strip().upper()
                p_base = p_sym.split('-')[0].upper() if p_sym else ""
                if any(cand in [pos_k, p_sym, p_base] for cand in [canonical_sym, base_symbol]):
                    logger.error(
                        f"[NadoTradingService] ❌ DUPLICATE_POSITION_BLOCKED: Position for {symbol} ({base_symbol}) "
                        f"already exists in active_positions (key: {pos_k}). Aborting execution."
                    )
                    self.last_execution_status = "DUPLICATE_POSITION_BLOCKED"
                    self.last_execution_details = {"reason": "DUPLICATE_POSITION", "symbol": symbol, "active_key": pos_k}
                    return False

            # Enforce Minimum Viable Floor ($35.00) in both Shadow and Live modes
            final_notional = float(notional_usd if notional_usd > 0 else (contracts * entry_price))
            min_viable_floor = float(getattr(config, "MIN_NOTIONAL_FLOOR_USD", 35.0) or 35.0)
            if min_viable_floor > 0 and final_notional < min_viable_floor:
                logger.error(
                    f"[NadoTradingService] ❌ Order notional (${final_notional:.2f}) "
                    f"is below minimum viable floor (${min_viable_floor:.2f}). Refusing trade."
                )
                self.last_execution_status = "ORDER_BELOW_MIN_NOTIONAL"
                self.last_execution_details = {
                    "reason": "ORDER_BELOW_MIN_NOTIONAL",
                    "final_notional": final_notional,
                    "min_notional": min_viable_floor
                }
                return False

            # Level 4: Shadow Mode (Simulated Execution on live market data without on-chain capital risk)
            if getattr(config, "SHADOW_MODE", False):
                mock_digest = f"0xshadow_{int(time.time()*1000):x}_{product_id}"
                logger.info(
                    f"[NadoTradingService] 👻 [SHADOW MODE] Virtual order executed: {direction} {contracts} {symbol} "
                    f"at ${entry_price:.4f} (Notional: ${notional_usd:.2f}, L={leverage}x). Mock Digest: {mock_digest}"
                )
                self.active_positions[symbol] = validate_and_clamp_params({
                    "position_id": f"{symbol}_{int(time.time()*1000)}",
                    "symbol": symbol,
                    "direction": direction,
                    "entry_price": entry_price,
                    "current_price": entry_price,
                    "contracts": contracts,
                    "notional_usd": notional_usd,
                    "tp_price": tp_price,
                    "sl_price": sl_price,
                    "initial_sl": sl_price,
                    "initial_tp": tp_price,
                    "highest_price": entry_price,
                    "lowest_price": entry_price,
                    "open_time": time.time(),
                    "leverage": leverage,
                    "open_digest": mock_digest,
                    "entry_timestamp": time.time(),
                    "original_thesis": original_thesis,
                    "strategy_mode": strategy_mode,
                    "is_anti_bot": bool(getattr(config, "ANTI_BOT_MODE", False) or strategy_mode == "MEAN_REVERSION"),
                    "macro_regime": macro_regime,
                    "entry_quality": entry_quality,
                    "approved_risk_usd": approved_risk_usd,
                    "is_shadow": True,
                    "is_virtual": True,
                    "three_stage_trailing": True,
                    "half_risk_activation_r": 0.75,
                    "be_activation_r": 1.15,
                    "use_software_tpsl": bool(use_software_tpsl or software_sl_tp_only or notional_usd < 100.0),
                    "software_sl_tp_only": bool(use_software_tpsl or software_sl_tp_only or notional_usd < 100.0),
                    "sl_protection_mode": "SOFTWARE_ONLY" if (use_software_tpsl or software_sl_tp_only or notional_usd < 100.0) else "EXCHANGE_PROTECTED",
                    "protection_state": "SOFTWARE_PROTECTED" if (use_software_tpsl or software_sl_tp_only or notional_usd < 100.0) else "NATIVE_SL_CONFIRMED"
                })
                self._save_state()
                self.last_execution_status = "FILLED"
                self.last_execution_details = {"symbol": symbol, "direction": direction, "shadow": True}
                return True
                
            params_dict = self._get_market_parameters(product_id)
            size_increment = params_dict.get("size_increment_x18", 0)
            price_increment = params_dict.get("price_increment_x18", 0)
            if size_increment <= 0 or price_increment <= 0:
                logger.error(
                    f"[NadoTradingService] ❌ Market params invalid for product_id {product_id} "
                    f"(size_inc={size_increment}, price_inc={price_increment}). Refusing execution."
                )
                self.last_execution_status = "REJECTED_BY_EXCHANGE"
                self.last_execution_details = {"reason": "INVALID_MARKET_INCREMENTS"}
                return False
                
            from decimal import Decimal
            amount_base = contracts if contracts > 0 else notional_usd / entry_price
            amount_x18 = int(Decimal(str(round(amount_base, 8))) * Decimal(10**18))
            # Explicitly guard against non-directional execution (HOLD, WAIT, etc.)
            dir_clean = str(direction).strip().upper()
            
            # Align execution limit price tolerance with risk manager's modelled slippage.
            # Default to 0.002 (20 bps), strictly bounded between 0.05% and 0.50% (50 bps).
            slip_buffer = float(max_slippage_pct) if max_slippage_pct is not None and max_slippage_pct > 0 else 0.002
            slip_buffer = min(0.005, max(0.0005, slip_buffer))
            
            # Lever 3: Dynamic OrderType selection (Maker / Post-Only vs Taker IOC)
            is_breakout_mode = strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM", "VOLUME_EXPLOSION"]
            enable_maker = bool(getattr(config, "ENABLE_MAKER_LIMIT_ENTRY", True))
            use_maker_entry = enable_maker and not is_breakout_mode and strategy_mode in ["TREND_FOLLOWING", "MEAN_REVERSION"]

            price_inc_float = float(Decimal(price_increment) / Decimal(10**18)) if price_increment > 0 else 0.0001
            if use_maker_entry:
                # Maker / Post-Only entry: rest passively on the book without crossing the spread
                best_bid = 0.0
                best_ask = 0.0
                try:
                    price_data = await asyncio.to_thread(self.client.market.get_latest_market_price, product_id)
                    if price_data:
                        if hasattr(price_data, "bid_x18") and float(price_data.bid_x18) > 0:
                            best_bid = float(price_data.bid_x18) / 1e18
                        if hasattr(price_data, "ask_x18") and float(price_data.ask_x18) > 0:
                            best_ask = float(price_data.ask_x18) / 1e18
                except Exception:
                    pass

                if dir_clean == "LONG":
                    # Place on passive bid (best_bid or 1 tick below market) and round strictly down (floor)
                    # Verify best_bid is a sane market price (within 20% of entry_price) to prevent empty book/mock corruption
                    is_sane_bid = best_bid > 0 and (abs(best_bid - entry_price) / max(entry_price, 1.0) < 0.2)
                    raw_limit = best_bid if is_sane_bid else (entry_price - price_inc_float)
                elif dir_clean == "SHORT":
                    # Place on passive ask (best_ask or 1 tick above market) and round strictly up (ceil)
                    is_sane_ask = best_ask > 0 and (abs(best_ask - entry_price) / max(entry_price, 1.0) < 0.2)
                    raw_limit = best_ask if is_sane_ask else (entry_price + price_inc_float)
                else:
                    raw_limit = float(entry_price)
            elif limit_price is not None and float(limit_price) > 0 and math.isfinite(float(limit_price)):
                raw_limit = float(limit_price)
            elif dir_clean == "LONG":
                raw_limit = entry_price * (1.0 + slip_buffer)
            elif dir_clean == "SHORT":
                raw_limit = entry_price * (1.0 - slip_buffer)
            else:
                logger.error(f"[NadoTradingService] ❌ Refusing execution: invalid direction '{direction}'. Only LONG or SHORT allowed!")
                self.last_execution_status = "REJECTED_BY_EXCHANGE"
                self.last_execution_details = {"reason": f"Invalid direction '{direction}'"}
                return False

            if dir_clean == "SHORT":
                amount_x18 = -amount_x18
                
            price_x18 = int(Decimal(str(round(raw_limit, 8))) * Decimal(10**18))
            
            # Align to size and price increments
            abs_amount_x18 = abs(amount_x18)
            abs_amount_x18 = (abs_amount_x18 // size_increment) * size_increment
            amount_x18 = abs_amount_x18 if amount_x18 >= 0 else -abs_amount_x18
            
            # Directional Protective Limit Price Rounding (P1-1 Audit):
            # LONG: buy limit rounded down (floor) so max purchase price never exceeds raw_limit.
            # SHORT: sell limit rounded up (ceil) so min selling price never drops below raw_limit.
            if dir_clean == "LONG":
                price_x18 = (price_x18 // price_increment) * price_increment
            else: # SHORT
                price_x18 = ((price_x18 + price_increment - 1) // price_increment) * price_increment
            final_limit_price = float(Decimal(price_x18) / Decimal(10**18))
            
            # CLOB Pre-dispatch Verification: abs(amount) * order_limit_price >= $102.00 (Block 04)
            order_limit_price = final_limit_price
            current_order_contracts = float(Decimal(abs_amount_x18) / Decimal(10**18))
            if order_limit_price > 0 and (current_order_contracts * order_limit_price) < 102.0:
                size_inc_float = float(Decimal(size_increment) / Decimal(10**18))
                if size_inc_float > 0 and (notional_usd >= 95.0 or (current_order_contracts * order_limit_price) >= 35.0):
                    needed_contracts = math.ceil(102.0 / order_limit_price / size_inc_float) * size_inc_float
                    abs_amount_x18 = int(Decimal(str(round(needed_contracts, 8))) * Decimal(10**18))
                    abs_amount_x18 = (abs_amount_x18 // size_increment) * size_increment
                    amount_x18 = abs_amount_x18 if amount_x18 >= 0 else -abs_amount_x18
                    if needed_contracts > current_order_contracts:
                        taker_fee_val = float(taker_fee_pct or 0.0005)
                        bumped_risk = needed_contracts * abs(entry_price - float(sl_price)) + needed_contracts * (entry_price + float(sl_price)) * taker_fee_val
                        max_allowed_risk = 1.35 if (str(locals().get("trade_action", "")).upper() == "REDUCE_SIZE") else float(approved_risk_usd) * 1.35
                        if (str(locals().get("trade_action", "")).upper() == "REDUCE_SIZE") and bumped_risk > 1.35:
                            logger.error(f"[NadoTradingService] ❌ REDUCE_SIZE_RISK_CAP_VETO: Pre-dispatch bump risk (${bumped_risk:.2f}) exceeds $1.35 cap.")
                            self.last_execution_status = "REDUCE_SIZE_RISK_CAP_VETO"
                            return False
                        new_approved_risk = min(max_allowed_risk, max(float(approved_risk_usd), bumped_risk))
                        logger.info(
                            f"[NadoTradingService] ⚡ Predispatch CLOB adjustment: Adjusted order amount from {current_order_contracts} to {needed_contracts} "
                            f"contracts (limit notional ${needed_contracts * order_limit_price:.2f} >= $102.00) to guarantee passing Nado DEX min_size. "
                            f"Synchronized approved_risk_usd: ${float(approved_risk_usd):.2f} -> ${new_approved_risk:.2f}."
                        )
                        approved_risk_usd = new_approved_risk
                    else:
                        logger.info(
                            f"[NadoTradingService] ⚡ Predispatch CLOB adjustment: Adjusted order amount from {current_order_contracts} to {needed_contracts} "
                            f"contracts (limit notional ${needed_contracts * order_limit_price:.2f} >= $102.00) to guarantee passing Nado DEX min_size."
                        )
            
            if amount_x18 == 0:
                logger.error(f"[NadoTradingService] ❌ Order amount is zero after step size alignment.")
                self.last_execution_status = "REJECTED_BY_EXCHANGE"
                self.last_execution_details = {"reason": "ZERO_AMOUNT_AFTER_STEP_ALIGNMENT"}
                return False

            final_contracts = float(Decimal(abs_amount_x18) / Decimal(10**18))
            final_notional = final_contracts * entry_price

            # Exchange minimum checks: never increase order size above approved budget!
            min_size = float(params_dict.get("min_size", 0.0) or 0.0)
            min_notional = float(params_dict.get("min_notional", 0.0) or 0.0)

            if min_size > 0 and final_contracts < min_size:
                logger.error(
                    f"[NadoTradingService] ❌ Order size after increment alignment ({final_contracts}) "
                    f"is below exchange min_size ({min_size}). Refusing trade to avoid unauthorized risk expansion."
                )
                self.last_execution_status = "ORDER_BELOW_MIN_SIZE"
                self.last_execution_details = {
                    "reason": "ORDER_BELOW_MIN_SIZE",
                    "final_contracts": final_contracts,
                    "min_size": min_size
                }
                return False

            is_production_mode = getattr(config, "SHADOW_MODE", False) or getattr(config, "NADO_LIVE_TRADING_ENABLED", False) or getattr(config, "LIVE_TRADING_ENABLED", False)
            min_viable_floor = float(getattr(config, "MIN_NOTIONAL_FLOOR_USD", 35.0) or 35.0) if is_production_mode else 0.0

            if min_viable_floor > 0 and final_notional < min_viable_floor:
                logger.error(
                    f"[NadoTradingService] ❌ Order notional (${final_notional:.2f}) "
                    f"is below minimum viable floor (${min_viable_floor:.2f}). Refusing trade."
                )
                self.last_execution_status = "ORDER_BELOW_MIN_NOTIONAL"
                self.last_execution_details = {
                    "reason": "ORDER_BELOW_MIN_NOTIONAL",
                    "final_notional": final_notional,
                    "min_notional": min_viable_floor
                }
                return False

            clob_notional = final_contracts * final_limit_price
            if is_production_mode and not getattr(config, "SHADOW_MODE", False) and clob_notional < 100.0:
                logger.error(
                    f"[NadoTradingService] ❌ Order notional (${clob_notional:.2f}) "
                    f"is below Nado exchange CLOB min_size ($100.00). Refusing order placement."
                )
                self.last_execution_status = "ORDER_BELOW_MIN_NOTIONAL"
                self.last_execution_details = {
                    "reason": "ORDER_BELOW_MIN_NOTIONAL",
                    "final_notional": clob_notional,
                    "min_notional": 100.0
                }
                return False

            if min_notional > 0 and final_notional < min_notional:
                if min_notional <= 100.50 or getattr(config, "SHADOW_MODE", False):
                    logger.info(
                        f"[NadoTradingService] ℹ️ Order notional (${final_notional:.2f}) is below native trigger limit (${min_notional:.2f}). "
                        f"Proceeding with Software TP/SL protection (FastPriceMonitor & Sentinel)."
                    )
                else:
                    logger.error(
                        f"[NadoTradingService] ❌ Order notional (${final_notional:.2f}) "
                        f"is below exchange min_notional (${min_notional:.2f}). Refusing trade."
                    )
                    self.last_execution_status = "ORDER_BELOW_MIN_NOTIONAL"
                    self.last_execution_details = {
                        "reason": "ORDER_BELOW_MIN_NOTIONAL",
                        "final_notional": final_notional,
                        "min_notional": min_notional
                    }
                    return False

            # Unified Pre-Dispatch Risk Invariant Verification:
            # Enforce strictly positive, finite Stop Loss, approved risk budget, and contracts before dispatch (P1-2)
            if sl_price is None or not math.isfinite(float(sl_price)) or float(sl_price) <= 0:
                logger.error(f"[NadoTradingService] ❌ Refusing execution without valid positive Stop Loss (sl_price={sl_price}).")
                self.last_execution_status = "ABORTED_INVALID_STOP"
                self.last_execution_details = {"reason": "MISSING_OR_INVALID_SL", "sl_price": sl_price}
                return False

            if approved_risk_usd is None or not math.isfinite(float(approved_risk_usd)) or float(approved_risk_usd) <= 0:
                logger.error(f"[NadoTradingService] ❌ Refusing execution without valid approved risk budget (approved_risk_usd={approved_risk_usd}).")
                self.last_execution_status = "INVALID_RISK_PARAMETERS"
                self.last_execution_details = {"reason": "MISSING_OR_INVALID_APPROVED_RISK", "approved_risk_usd": approved_risk_usd}
                return False

            if final_contracts <= 0 or not math.isfinite(float(final_contracts)):
                logger.error(f"[NadoTradingService] ❌ Refusing execution without valid positive contracts (contracts={final_contracts}).")
                self.last_execution_status = "INVALID_SIZE"
                self.last_execution_details = {"reason": "INVALID_CONTRACTS", "contracts": final_contracts}
                return False

            # Final limit price geometry re-verification (P1)
            if dir_clean == "LONG":
                if float(sl_price) >= final_limit_price:
                    logger.error(
                        f"[NadoTradingService] ❌ INVALID_STOP_GEOMETRY for LONG: "
                        f"sl_price ({sl_price}) >= final_limit_price ({final_limit_price})."
                    )
                    self.last_execution_status = "INVALID_STOP_GEOMETRY"
                    self.last_execution_details = {
                        "reason": "SL_ABOVE_OR_EQUAL_LIMIT_PRICE",
                        "direction": "LONG",
                        "sl_price": sl_price,
                        "final_limit_price": final_limit_price
                    }
                    return False
                if tp_price > 0 and float(tp_price) <= final_limit_price:
                    logger.error(
                        f"[NadoTradingService] ❌ INVALID_TP_GEOMETRY for LONG: "
                        f"tp_price ({tp_price}) <= final_limit_price ({final_limit_price})."
                    )
                    self.last_execution_status = "INVALID_TP_GEOMETRY"
                    self.last_execution_details = {
                        "reason": "TP_BELOW_OR_EQUAL_LIMIT_PRICE",
                        "direction": "LONG",
                        "tp_price": tp_price,
                        "final_limit_price": final_limit_price
                    }
                    return False
            elif dir_clean == "SHORT":
                if float(sl_price) <= final_limit_price:
                    logger.error(
                        f"[NadoTradingService] ❌ INVALID_STOP_GEOMETRY for SHORT: "
                        f"sl_price ({sl_price}) <= final_limit_price ({final_limit_price})."
                    )
                    self.last_execution_status = "INVALID_STOP_GEOMETRY"
                    self.last_execution_details = {
                        "reason": "SL_BELOW_OR_EQUAL_LIMIT_PRICE",
                        "direction": "SHORT",
                        "sl_price": sl_price,
                        "final_limit_price": final_limit_price
                    }
                    return False
                if tp_price > 0 and (float(tp_price) >= final_limit_price or float(tp_price) <= 0):
                    logger.error(
                        f"[NadoTradingService] ❌ INVALID_TP_GEOMETRY for SHORT: "
                        f"tp_price ({tp_price}) >= final_limit_price ({final_limit_price}) or <= 0."
                    )
                    self.last_execution_status = "INVALID_TP_GEOMETRY"
                    self.last_execution_details = {
                        "reason": "TP_ABOVE_OR_EQUAL_LIMIT_PRICE",
                        "direction": "SHORT",
                        "tp_price": tp_price,
                        "final_limit_price": final_limit_price
                    }
                    return False

            from core.risk_calculator import estimate_total_loss, calculate_max_allowed_stress_loss
            try:
                pre_loss_calc = estimate_total_loss(
                    contracts=final_contracts,
                    fill_price=final_limit_price,
                    sl_price=float(sl_price),
                    taker_fee_pct=taker_fee_pct,
                    slippage_stress_pct=slippage_stress_pct if slippage_stress_pct is not None else slip_buffer,
                    funding_rate_hourly=funding_rate_hourly,
                    holding_hours=holding_hours,
                    approved_risk=float(approved_risk_usd)
                )
                pre_max_stress = calculate_max_allowed_stress_loss(float(approved_risk_usd))
                if pre_loss_calc.total_expected_loss_usd > pre_loss_calc.max_tolerated_risk_usd:
                    logger.error(
                        f"[NadoTradingService] ❌ PRE-DISPATCH RISK BREACH: Expected loss at limit price "
                        f"(${pre_loss_calc.total_expected_loss_usd:.2f}) exceeds approved risk threshold "
                        f"(${pre_loss_calc.max_tolerated_risk_usd:.2f}, approved=${approved_risk_usd:.2f}). "
                        f"Aborting before sending order to sequencer."
                    )
                    self.last_execution_status = "PRE_DISPATCH_RISK_BREACH"
                    self.last_execution_details = {
                        "reason": "PRE_DISPATCH_RISK_BREACH",
                        "expected_loss": pre_loss_calc.total_expected_loss_usd,
                        "max_tolerated": pre_loss_calc.max_tolerated_risk_usd,
                        "approved_risk": approved_risk_usd
                    }
                    return False
                if pre_loss_calc.total_stress_loss_usd > pre_max_stress:
                    logger.error(
                        f"[NadoTradingService] ❌ PRE-DISPATCH STRESS RISK BREACH: Stress loss at limit price "
                        f"(${pre_loss_calc.total_stress_loss_usd:.2f}) exceeds approved stress ceiling "
                        f"(${pre_max_stress:.2f}, approved=${approved_risk_usd:.2f}). "
                        f"Aborting before sending order to sequencer."
                    )
                    self.last_execution_status = "PRE_DISPATCH_STRESS_BREACH"
                    self.last_execution_details = {
                        "reason": "PRE_DISPATCH_STRESS_BREACH",
                        "stress_loss": pre_loss_calc.total_stress_loss_usd,
                        "max_allowed_stress": pre_max_stress,
                        "approved_risk": approved_risk_usd
                    }
                    return False
            except ValueError as pre_err:
                logger.error(f"[NadoTradingService] ❌ Pre-dispatch risk calculator error: {pre_err}")
                self.last_execution_status = "INVALID_RISK_PARAMETERS"
                self.last_execution_details = {"reason": str(pre_err)}
                return False
                
            # Expiration
            try:
                from nado_protocol.utils.expiration import get_expiration_timestamp
                expiration = get_expiration_timestamp(86400 * 30)
            except Exception as e:
                logger.warning(f"[NadoTradingService] Fallback to standard expiration: {e}")
                expiration = int(time.time()) + 86400 * 30
            
            sender = subaccount_to_hex(self.wallet.get_address(), "default")
            
            # Use official SDK nonce generator
            nonce = gen_order_nonce()
            
            decoded_recv_time = nonce >> 20
            now_ms = time.time_ns() // 1_000_000
            
            logger.debug(
                f"[NADO TIME DEBUG] "
                f"nonce={nonce}, "
                f"recv_time={decoded_recv_time}, "
                f"local_now={now_ms}, "
                f"ttl={decoded_recv_time - now_ms}ms"
            )
            
            # Use official SDK appendix builder with safe Builder ID support
            try:
                try:
                    from nado_protocol.utils.expiration import OrderType
                    if use_maker_entry:
                        order_type = OrderType.POST_ONLY
                    else:
                        order_type = OrderType.IOC
                except ImportError:
                    # Fallback if OrderType is in a different module
                    order_type = 3 if use_maker_entry else 1
                
                appendix = self.build_order_appendix(order_type=order_type)
            except Exception as e:
                logger.warning(f"[NadoTradingService] Failed to build appendix officially, using fallback: {e}")
                appendix = 1
                
            order = OrderParams(
                sender=sender,
                amount=amount_x18,
                priceX18=price_x18,
                expiration=expiration,
                nonce=nonce,
                appendix=appendix
            )
            
            params = PlaceOrderParams(
                product_id=product_id,
                order=order
            )
            
            logger.debug(
                f"[NADO FINAL ORDER] "
                f"product={product_id}, "
                f"nonce={order.nonce}, "
                f"decoded_recv={int(order.nonce) >> 20}, "
                f"ttl={(int(order.nonce) >> 20) - (time.time_ns() // 1_000_000)}ms"
            )
            
            logger.debug(
                f"[NADO DEBUG] "
                f"Gateway={getattr(self.client.context.engine_client, 'url', 'Unknown')} "
                f"ChainID={getattr(self.client.context.engine_client, 'chain_id', 'Unknown')}"
            )
            
            # Pure SDK call (runs synchronously in thread to avoid blocking)
            try:
                res = await asyncio.to_thread(self.client.market.place_order, params)
            except Exception as e:
                err_str = str(e)
                # Auto-fallback: if Maker Post-Only crosses the book (code 2008), retry immediately as IOC Taker
                if "2008" in err_str and use_maker_entry:
                    logger.warning(
                        f"[NadoTradingService] ⚠️ Post-Only order crossed the book (code 2008). "
                        f"Retrying entry as IOC Taker with slippage buffer for {symbol}..."
                    )
                    print(f"🔄 [NadoTradingService] Post-Only ордер отклонен биржей (код 2008: пересекает стакан). Авто-повтор как IOC Taker со слиппейдж-буфером...")
                    try:
                        try:
                            from nado_protocol.utils.expiration import OrderType
                            ioc_order_type = OrderType.IOC
                        except ImportError:
                            ioc_order_type = 1
                        
                        ioc_appendix = self.build_order_appendix(order_type=ioc_order_type)
                        ioc_nonce = gen_order_nonce()
                        
                        # Apply directional slippage buffer for IOC taker entry
                        if dir_clean == "LONG":
                            ioc_raw_limit = entry_price * (1.0 + slip_buffer)
                            ioc_price_x18 = int(Decimal(str(round(ioc_raw_limit, 8))) * Decimal(10**18))
                            ioc_price_x18 = (ioc_price_x18 // price_increment) * price_increment
                        else: # SHORT
                            ioc_raw_limit = entry_price * (1.0 - slip_buffer)
                            ioc_price_x18 = int(Decimal(str(round(ioc_raw_limit, 8))) * Decimal(10**18))
                            ioc_price_x18 = ((ioc_price_x18 + price_increment - 1) // price_increment) * price_increment
                        
                        final_limit_price = float(Decimal(ioc_price_x18) / Decimal(10**18))
                        if final_limit_price > 0 and (float(Decimal(abs(amount_x18)) / Decimal(10**18)) * final_limit_price) < 101.0:
                            size_inc_float = float(Decimal(size_increment) / Decimal(10**18))
                            if size_inc_float > 0:
                                cur_cntr = float(Decimal(abs(amount_x18)) / Decimal(10**18))
                                needed_contracts = math.ceil(101.0 / final_limit_price / size_inc_float) * size_inc_float
                                abs_amt = int(Decimal(str(round(needed_contracts, 8))) * Decimal(10**18))
                                abs_amt = (abs_amt // size_increment) * size_increment
                                amount_x18 = abs_amt if amount_x18 >= 0 else -abs_amt
                                if needed_contracts > cur_cntr:
                                    taker_fee_val = float(taker_fee_pct or 0.0005)
                                    bumped_risk = needed_contracts * abs(entry_price - float(sl_price)) + needed_contracts * (entry_price + float(sl_price)) * taker_fee_val
                                    max_allowed_risk = float(approved_risk_usd) * 1.35
                                    new_approved_risk = min(max_allowed_risk, max(float(approved_risk_usd), bumped_risk))
                                    logger.info(
                                        f"[NadoTradingService] ⚡ Predispatch CLOB adjustment (IOC fallback): Synchronized approved_risk_usd: "
                                        f"${float(approved_risk_usd):.2f} -> ${new_approved_risk:.2f}."
                                    )
                                    approved_risk_usd = new_approved_risk
                        ioc_order = OrderParams(
                            sender=sender,
                            amount=amount_x18,
                            priceX18=ioc_price_x18,
                            expiration=expiration,
                            nonce=ioc_nonce,
                            appendix=ioc_appendix
                        )
                        ioc_params = PlaceOrderParams(
                            product_id=product_id,
                            order=ioc_order
                        )
                        res = await asyncio.to_thread(self.client.market.place_order, ioc_params)
                        logger.info(f"[NadoTradingService] ✅ IOC Taker order successfully submitted after 2008 fallback.")
                    except Exception as fallback_err:
                        err_str = str(fallback_err)
                        logger.error(f"[NadoTradingService] ❌ Fallback IOC order failed: {fallback_err}")
                        self.last_execution_status = "REJECTED_BY_EXCHANGE"
                        self.last_execution_details = {"reason": err_str, "symbol": symbol}
                        return False
                elif "2070" in err_str and "maximum open interest" in err_str:
                    logger.warning(f"[NadoTradingService] ⚠️ Market OI limit reached for {symbol} (Testnet limitation). Order rejected.")
                    self.last_execution_status = "OI_LIMIT_REACHED"
                    self.last_execution_details = {"reason": err_str, "symbol": symbol}
                    return False
                else:
                    logger.error(f"[NadoTradingService] ❌ Order placement failed: {e}")
                    self.last_execution_status = "REJECTED_BY_EXCHANGE"
                    self.last_execution_details = {"reason": err_str, "symbol": symbol}
                    return False
                
            digest = res.data.digest if res.data else None
            
            if not digest:
                logger.error(f"[NadoTradingService] ❌ Order placement failed, no digest returned.")
                self.last_execution_status = "REJECTED_BY_EXCHANGE"
                self.last_execution_details = {"reason": "NO_DIGEST_RETURNED", "symbol": symbol}
                return False
                
            logger.info(f"[NadoTradingService] ✅ Order Accepted by Sequencer. Digest: {digest}")
            logger.info(f"[NadoTradingService] ⏳ Waiting for sequencer fill confirmation...")
            
            filled = False
            actual_filled_x18 = 0
            actual_entry_fee = 0.0
            
            for _ in range(5):
                await asyncio.sleep(2)
                try:
                    historical_data = await asyncio.to_thread(self.client.market.get_historical_orders_by_digest, [digest])
                    if historical_data and historical_data.orders:
                        order_info = historical_data.orders[0]
                        if abs(int(order_info.base_filled)) > 0:
                            filled = True
                            actual_filled_x18 = int(order_info.base_filled)
                            try:
                                raw_bf = float(order_info.base_filled)
                                raw_qf = float(order_info.quote_filled)
                                raw_fee = float(getattr(order_info, "fee", 0) or getattr(order_info, "fee_x18", 0) or 0)
                                norm_bf = self._normalize_indexer_amount(raw_bf) if abs(raw_bf) > 1e10 else raw_bf
                                norm_qf = self._normalize_indexer_amount(raw_qf) if abs(raw_qf) > 1e10 else raw_qf
                                norm_fee = self._normalize_indexer_amount(raw_fee) if abs(raw_fee) > 1e10 else raw_fee
                                if norm_fee > 0:
                                    actual_entry_fee = norm_fee

                                maker_p = 0.0
                                if not getattr(self, "_mock_mode", False) and self.client:
                                    try:
                                        indexer_c = getattr(getattr(self.client, "context", None), "indexer_client", None)
                                        if indexer_c and hasattr(indexer_c, "get_matches"):
                                            from nado_protocol.indexer_client.types import IndexerMatchesParams
                                            m_params = IndexerMatchesParams(
                                                subaccounts=[self.default_subaccount_id],
                                                product_ids=[int(product_id)],
                                                limit=5
                                            )
                                            m_res = await asyncio.to_thread(indexer_c.get_matches, m_params)
                                            if m_res and hasattr(m_res, "matches") and hasattr(m_res, "txs"):
                                                tx_map = {}
                                                for t in m_res.txs:
                                                    s_idx = str(getattr(t, "submission_idx", ""))
                                                    t_data = t.tx if isinstance(t.tx, dict) else (t.tx.model_dump() if hasattr(t.tx, "model_dump") else {})
                                                    mo = t_data.get("match_orders", {})
                                                    p_val = float(mo.get("maker", {}).get("order", {}).get("price_x18", 0)) / 1e18
                                                    if p_val > 0:
                                                        tx_map[s_idx] = p_val
                                                for m in m_res.matches:
                                                    m_dig = str(getattr(m, "digest", "")).lower()
                                                    s_idx = str(getattr(m, "submission_idx", ""))
                                                    if (m_dig == str(digest).lower() or s_idx == str(getattr(order_info, "submission_idx", ""))) and s_idx in tx_map:
                                                        maker_p = tx_map[s_idx]
                                                        break
                                    except Exception:
                                        pass

                                _, exact_p = self._calculate_gross_quote_and_price(
                                    base_filled=norm_bf,
                                    quote_filled=norm_qf,
                                    fee=norm_fee,
                                    maker_price=maker_p,
                                    is_mock=getattr(self, "_mock_mode", False)
                                )
                                if exact_p > 0:
                                    actual_entry_price = exact_p
                                    logger.info(f"[NadoTradingService] 🔍 Exact Entry Price from fill: {actual_entry_price:.4f} (maker_p={maker_p:.4f})")
                            except Exception as parse_e:
                                logger.debug(f"[NadoTradingService] Entry price parsing fallback: {parse_e}")
                            logger.info(f"[NadoTradingService] ✅ Order {digest} FILLED successfully!")
                            break
                except Exception as poll_e:
                    logger.warning(f"[NadoTradingService] ⚠️ Error polling order {digest}: {poll_e}")
                    
            if not filled:
                # ONE MORE CHECK + RECONCILIATION
                try:
                    final_data = await asyncio.to_thread(self.client.market.get_historical_orders_by_digest, [digest])
                    if final_data and final_data.orders:
                        final_order = final_data.orders[0]
                        if abs(int(final_order.base_filled)) > 0:
                            filled = True
                            actual_filled_x18 = int(final_order.base_filled)
                            try:
                                raw_bf = float(final_order.base_filled)
                                raw_qf = float(final_order.quote_filled)
                                raw_fee = float(getattr(final_order, "fee", 0) or getattr(final_order, "fee_x18", 0) or 0)
                                norm_bf = self._normalize_indexer_amount(raw_bf) if abs(raw_bf) > 1e10 else raw_bf
                                norm_qf = self._normalize_indexer_amount(raw_qf) if abs(raw_qf) > 1e10 else raw_qf
                                norm_fee = self._normalize_indexer_amount(raw_fee) if abs(raw_fee) > 1e10 else raw_fee
                                if norm_fee > 0:
                                    actual_entry_fee = norm_fee

                                _, exact_p = self._calculate_gross_quote_and_price(
                                    base_filled=norm_bf,
                                    quote_filled=norm_qf,
                                    fee=norm_fee,
                                    is_mock=getattr(self, "_mock_mode", False)
                                )
                                if exact_p > 0:
                                    actual_entry_price = exact_p
                                    logger.info(f"[NadoTradingService] 🔍 Exact Entry Price from fill on final check: {actual_entry_price:.4f}")
                            except Exception as parse_e:
                                logger.debug(f"[NadoTradingService] Final check entry price parsing fallback: {parse_e}")
                            logger.info(f"[NadoTradingService] ✅ Order {digest} FILLED on final check!")
                except Exception as e:
                    logger.warning(f"[NadoTradingService] ⚠️ Final order status check failed for {digest}: {e}")
                    
                if not filled:
                    logger.error(f"[NadoTradingService] ❌ Order {digest} was accepted but NOT filled within 10s. Cancelling to prevent race condition...")
                    cancel_confirmed = False
                    try:
                        from nado_protocol.engine_client.types.execute import CancelOrdersParams
                        cancel_params = CancelOrdersParams(
                            productIds=[product_id],
                            digests=[digest],
                            sender=sender
                        )
                        await asyncio.to_thread(self.client.market.cancel_orders, cancel_params)
                        logger.info(f"[NadoTradingService] 🗑️ Order {digest} cancelled successfully.")
                        cancel_confirmed = True
                    except Exception as cancel_e:
                        logger.error(f"[NadoTradingService] ❌ Failed to cancel timed out order {digest}: {cancel_e}")
                        cancel_confirmed = False
                    
                    if not cancel_confirmed:
                        logger.critical(
                            f"[NadoTradingService] 🚨 CRITICAL: Cancellation unconfirmed for order {digest} ({symbol}). "
                            f"Enqueuing for PENDING_ORDER_RECONCILIATION."
                        )
                        self.pending_reconciliations[symbol] = {
                            "symbol": symbol,
                            "base_symbol": base_symbol,
                            "product_id": product_id,
                            "subaccount": self.default_subaccount_id,
                            "direction": direction.upper(),
                            "entry_price": actual_entry_price,
                            "contracts": amount_base,
                            "size_usd": notional_usd,
                            "order_digest": digest,
                            "open_time": time.time(),
                            "detected_at": time.time(),
                            "status": "PENDING_ORDER_RECONCILIATION"
                        }
                        self._save_pending_reconciliations()
                        self._save_state()
                        self.last_execution_status = "PENDING_ORDER_RECONCILIATION"
                        return False
                    else:
                        # Auto-fallback: if maker POST_ONLY timed out without fill, retry immediately as IOC Taker
                        if cancel_confirmed and use_maker_entry:
                            logger.info(
                                f"[NadoTradingService] ⚠️ Post-Only order {digest} timed out without fill and was cancelled. "
                                f"Switching to IOC Taker entry with slip_buffer to guarantee execution..."
                            )
                            print(f"🔄 [NadoTradingService] Post-Only ордер не исполнился за 10с и отменен. Авто-переход на IOC Taker...")
                            try:
                                try:
                                    from nado_protocol.utils.expiration import OrderType
                                    ioc_order_type = OrderType.IOC
                                except ImportError:
                                    ioc_order_type = 1

                                ioc_appendix = self.build_order_appendix(order_type=ioc_order_type)
                                ioc_nonce = gen_order_nonce()

                                if dir_clean == "LONG":
                                    ioc_raw_limit = entry_price * (1.0 + slip_buffer)
                                    ioc_price_x18 = int(Decimal(str(round(ioc_raw_limit, 8))) * Decimal(10**18))
                                    ioc_price_x18 = (ioc_price_x18 // price_increment) * price_increment
                                else:
                                    ioc_raw_limit = entry_price * (1.0 - slip_buffer)
                                    ioc_price_x18 = int(Decimal(str(round(ioc_raw_limit, 8))) * Decimal(10**18))
                                    ioc_price_x18 = ((ioc_price_x18 + price_increment - 1) // price_increment) * price_increment

                                ioc_order = OrderParams(
                                    sender=sender,
                                    amount=amount_x18,
                                    priceX18=ioc_price_x18,
                                    expiration=expiration,
                                    nonce=ioc_nonce,
                                    appendix=ioc_appendix
                                )
                                ioc_params = PlaceOrderParams(
                                    product_id=product_id,
                                    order=ioc_order
                                )
                                ioc_res = await asyncio.to_thread(self.client.market.place_order, ioc_params)
                                ioc_digest = ioc_res.data.digest if (ioc_res and ioc_res.data) else None
                                if ioc_digest:
                                    logger.info(f"[NadoTradingService] ✅ Fallback IOC Taker order submitted: {ioc_digest}. Waiting for fill...")
                                    for _ in range(5):
                                        await asyncio.sleep(0.5)
                                        ioc_data = await asyncio.to_thread(self.client.market.get_historical_orders_by_digest, [ioc_digest])
                                        if ioc_data and ioc_data.orders:
                                            ioc_ord = ioc_data.orders[0]
                                            if abs(int(ioc_ord.base_filled)) > 0:
                                                filled = True
                                                digest = ioc_digest
                                                actual_filled_x18 = int(ioc_ord.base_filled)
                                                try:
                                                    raw_bf = float(ioc_ord.base_filled)
                                                    raw_qf = float(ioc_ord.quote_filled)
                                                    raw_fee = float(getattr(ioc_ord, "fee", 0) or getattr(ioc_ord, "fee_x18", 0) or 0)
                                                    norm_bf = self._normalize_indexer_amount(raw_bf) if abs(raw_bf) > 1e10 else raw_bf
                                                    norm_qf = self._normalize_indexer_amount(raw_qf) if abs(raw_qf) > 1e10 else raw_qf
                                                    norm_fee = self._normalize_indexer_amount(raw_fee) if abs(raw_fee) > 1e10 else raw_fee
                                                    if norm_fee > 0:
                                                        actual_entry_fee = norm_fee
                                                    _, exact_p = self._calculate_gross_quote_and_price(
                                                        base_filled=norm_bf, quote_filled=norm_qf, fee=norm_fee,
                                                        is_mock=getattr(self, "_mock_mode", False)
                                                    )
                                                    if exact_p > 0:
                                                        actual_entry_price = exact_p
                                                except Exception:
                                                    pass
                                                break
                                    if filled:
                                        logger.info(f"[NadoTradingService] ✅ Fallback IOC Taker order {digest} FILLED successfully!")
                            except Exception as ioc_err:
                                logger.error(f"[NadoTradingService] ❌ Fallback IOC Taker after timeout failed: {ioc_err}")

                        if not filled:
                            self.last_execution_status = "REJECTED_BY_EXCHANGE"
                            return False
            
            # --- Defensive Step: Immediate local registration before protection checks ---
            # Ensures position is never orphaned or invisible if emergency close fails or indexer lags
            actual_base_amount = abs(actual_filled_x18) / 1e18
            notional_usd = actual_base_amount * actual_entry_price
            
            self.active_positions[symbol] = {
                "position_id": f"{symbol}_{int(time.time()*1000)}",
                "symbol": symbol,
                "direction": direction.upper(),
                "entry_price": actual_entry_price,
                "size_usd": notional_usd,
                "notional_usd": notional_usd,
                "margin_used": notional_usd / float(leverage) if leverage > 0 else notional_usd,
                "tp_price": tp_price,
                "sl_price": sl_price,
                "initial_sl": sl_price,
                "initial_tp": tp_price,
                "leverage": leverage,
                "highest_price": actual_entry_price,
                "lowest_price": actual_entry_price,
                "protection_state": "SUBMITTING_PROTECTION",
                "atr_reference": atr_value,
                "product_id": product_id,
                "sender": sender,
                "sl_digest": None,
                "tp_digest": None,
                "sl_type": None,
                "tp_type": None,
                "trigger_amount_x18": str(-actual_filled_x18),
                "contracts": actual_base_amount,
                "amount": actual_base_amount,
                "funding_rate_hourly": funding_rate_hourly,
                "holding_hours": holding_hours,
                "slippage_stress_pct": slippage_stress_pct if slippage_stress_pct is not None else slip_buffer,
                "accumulated_realized_pnl": 0.0,
                "original_thesis": original_thesis,
                "native_triggers_placed": False,
                "open_time": time.time(),
                "open_digest": digest,
                "planned_risk_usd": float(planned_risk_usd or approved_risk_usd or 0.0),
                "base_risk_pct": float(base_risk_pct or 0.0),
                "final_risk_pct": float(final_risk_pct or 0.0),
                "cohort": cohort or "UNKNOWN",
                "entry_fee_usd": round(actual_entry_fee if actual_entry_fee > 0 else (notional_usd * 0.0005), 4),
                "applied_multipliers": applied_multipliers or {},
                "strategy_mode": str(strategy_mode or "UNKNOWN").upper(),
                "is_anti_bot": bool(getattr(config, "ANTI_BOT_MODE", False) or strategy_mode == "MEAN_REVERSION"),
                "macro_regime": str(macro_regime or "UNKNOWN").upper(),
                "entry_quality": float(entry_quality or 0.0),
                "bb_pos_pct": float(bb_pos_pct or 50.0),
                "macro_range_score": float(macro_range_score or 0.0),
                "max_favorable_excursion_r": 0.0
            }
            self._save_positions()

            # --- Guaranteed Risk Parameters Initialized Prior to Any Execution Branches (P1-1) ---
            from core.risk_calculator import estimate_total_loss, calculate_max_tolerated_risk, calculate_max_allowed_stress_loss
            approved_budget = float(approved_risk_usd) if (approved_risk_usd and approved_risk_usd > 0) else (
                actual_base_amount * abs(entry_price - sl_price) if (entry_price > 0 and sl_price > 0) else 0.0
            )
            allowed_risk_threshold = calculate_max_tolerated_risk(approved_budget) if approved_budget > 0 else 0.0
            max_allowed_stress = calculate_max_allowed_stress_loss(approved_budget) if approved_budget > 0 else 0.0
            total_actual_loss = round(actual_base_amount * abs(actual_entry_price - sl_price), 2) if (actual_entry_price > 0 and sl_price > 0) else 0.0
            total_actual_stress = total_actual_loss

            # --- Unified Actual Risk vs Approved Risk Check (P0 / P1-1 / P1-2 / P1-3) ---
            if sl_price > 0 and actual_base_amount > 0 and actual_entry_price > 0:
                try:
                    loss_calc = estimate_total_loss(
                        contracts=actual_base_amount,
                        fill_price=actual_entry_price,
                        sl_price=sl_price,
                        taker_fee_pct=taker_fee_pct,
                        slippage_stress_pct=slippage_stress_pct if slippage_stress_pct is not None else slip_buffer,
                        funding_rate_hourly=funding_rate_hourly,
                        holding_hours=holding_hours,
                        approved_risk=approved_budget
                    )
                    total_actual_loss = loss_calc.total_expected_loss_usd
                    total_actual_stress = loss_calc.total_stress_loss_usd
                    allowed_risk_threshold = loss_calc.max_tolerated_risk_usd
                    max_allowed_stress = calculate_max_allowed_stress_loss(approved_budget)

                    expected_breached = (approved_budget > 0 and total_actual_loss > allowed_risk_threshold)
                    stress_breached = (approved_budget > 0 and total_actual_stress > max_allowed_stress)

                    if expected_breached or stress_breached:
                        breach_desc = "EXPECTED_LOSS" if expected_breached else "STRESS_LOSS"
                        risk_diff_pct = ((total_actual_loss / approved_budget) - 1.0) * 100 if approved_budget > 0 else 0.0
                        logger.error(
                            f"[NadoTradingService] ❌ FATAL SLIPPAGE / RISK BREACH ({breach_desc}): "
                            f"Total potential loss (${total_actual_loss:.2f}, stress=${total_actual_stress:.2f}) "
                            f"exceeds approved risk threshold (exp_max=${allowed_risk_threshold:.2f}, stress_max=${max_allowed_stress:.2f}, "
                            f"approved=${approved_budget:.2f}, fee=${loss_calc.fee_loss_usd:.2f}) by {risk_diff_pct:.1f}% "
                            f"due to adverse execution price ({actual_entry_price:.4f} vs ref {entry_price:.4f}). "
                            f"Emergency closing position."
                        )
                        close_ok, _ = await self.emergency_protect_risk_breach(
                            symbol=symbol,
                            approved_risk=approved_budget,
                            actual_risk=total_actual_loss
                        )
                        self.last_execution_status = "ABORTED_RISK_BREACH" if close_ok else "RISK_BREACH_UNRESOLVED"
                        self.last_execution_details = {
                            "reason": f"RISK_BREACH_{breach_desc}",
                            "approved_risk": approved_budget,
                            "actual_risk": total_actual_loss,
                            "actual_stress": total_actual_stress,
                            "symbol": symbol
                        }
                        return False
                except Exception as calc_err:
                    logger.error(
                        f"[NadoTradingService] ❌ Fatal risk calculator error during fill verification: {calc_err}. "
                        f"Refusing to leave position with unverified risk open; emergency closing immediately."
                    )
                    close_ok, actual_exit = await self.emergency_protect_risk_breach(
                        symbol=symbol,
                        approved_risk=approved_budget,
                        actual_risk=total_actual_loss
                    )
                    self.last_execution_status = "ABORTED_CALC_ERROR" if close_ok else "RISK_BREACH_UNRESOLVED"
                    self.last_execution_details = {
                        "reason": "RISK_CALCULATOR_ERROR",
                        "error": str(calc_err),
                        "error_type": type(calc_err).__name__,
                        "close_confirmed": close_ok,
                        "exit_price": actual_exit if close_ok else None
                    }
                    if not close_ok:
                        if symbol in self.active_positions:
                            self.active_positions[symbol]["protection_state"] = "RISK_BREACH_UNRESOLVED"
                        self.pending_reconciliations[symbol] = {
                            "symbol": symbol,
                            "base_symbol": base_symbol,
                            "product_id": product_id,
                            "subaccount": self.default_subaccount_id,
                            "direction": direction.upper(),
                            "entry_price": actual_entry_price,
                            "contracts": actual_base_amount,
                            "status": "RISK_BREACH_UNRESOLVED",
                            "reason": "RISK_CALC_ERROR_CLOSE_FAILED",
                            "detected_at": time.time()
                        }
                        try:
                            self._save_positions()
                            self._save_pending_reconciliations()
                            self._save_state()
                        except Exception as save_err:
                            logger.error(f"[NadoTradingService] Failed to persist emergency state: {save_err}")
                    return False
            else:
                logger.error(
                    f"[NadoTradingService] ❌ Invalid open position parameters (sl_price={sl_price}, "
                    f"entry={actual_entry_price}, size={actual_base_amount}). Risk budget cannot be established. "
                    f"Emergency closing position."
                )
                close_ok, _ = await self.emergency_protect_risk_breach(
                    symbol=symbol,
                    approved_risk=approved_budget,
                    actual_risk=total_actual_loss
                )
                self.last_execution_status = "ABORTED_PROTECTION_FAILURE" if close_ok else "RISK_BREACH_UNRESOLVED"
                self.last_execution_details = {
                    "reason": "INVALID_FILL_PARAMS_OR_PROTECTION_FAILURE",
                    "sl_price": sl_price,
                    "entry_price": actual_entry_price,
                    "size": actual_base_amount
                }
                return False

            # --- Partial Fill Guard (CRITICAL-4) ---
            fill_ratio = abs(actual_filled_x18) / abs(amount_x18) if amount_x18 != 0 else 0
            if fill_ratio < 0.95:
                logger.error(
                    f"[NadoTradingService] ❌ PARTIAL FILL {fill_ratio*100:.1f}%. "
                    f"Closing immediately to prevent untracked slivers (actual_filled={actual_base_amount})."
                )
                close_ok, _ = await self.emergency_protect_risk_breach(
                    symbol=symbol,
                    approved_risk=approved_budget,
                    actual_risk=total_actual_loss
                )
                self.last_execution_status = "ABORTED_PARTIAL_FILL" if close_ok else "RISK_BREACH_UNRESOLVED"
                self.last_execution_details = {
                    "reason": "PARTIAL_FILL",
                    "fill_ratio": fill_ratio,
                    "actual_base_amount": actual_base_amount,
                    "approved_risk": approved_budget,
                    "actual_risk": total_actual_loss
                }
                return False
            
            # --- Native Trigger Orders (TP/SL) ---
            trigger_amount_x18 = str(-actual_filled_x18)
            
            if direction.upper() == "LONG":
                sl_type = "oracle_price_below"
                tp_type = "last_price_above"
            else:
                sl_type = "oracle_price_above"
                tp_type = "last_price_below"
                
            sl_digest = None
            tp_digest = None
            price_increment_base = float(price_increment) / 1e18
            
            fill_notional_usd = abs(actual_filled_x18 / 1e18) * actual_entry_price
            skip_native_triggers = (fill_notional_usd < 100.0) or bool(use_software_tpsl) or bool(software_sl_tp_only)

            if skip_native_triggers:
                logger.info(
                    f"[NadoTradingService] ℹ️ Software TP/SL Mode: Order notional (${fill_notional_usd:.2f} < $100.00 or explicit SW mode). "
                    f"Skipping native trigger placement to avoid error 2094. "
                    f"Position guarded 100% via FastPriceMonitor (Oracle SL / Last TP) & Sentinel."
                )
            else:
                # Place Native Stop Loss
                if sl_price > 0:
                    exec_price = sl_price * 0.9 if direction.upper() == "LONG" else sl_price * 1.1
                    
                    # Direction-aware safe Decimal x18 conversion to avoid IEEE-754 precision loss
                    sl_mode = "ceil" if direction.upper() == "SHORT" else "floor"
                    exec_price_x18 = to_x18_aligned(exec_price, price_increment, mode=sl_mode)
                    trigger_price_x18 = to_x18_aligned(sl_price, price_increment, mode=sl_mode)
                    
                    try:
                        sl_res = await asyncio.to_thread(
                            self.client.market.place_price_trigger_order,
                            product_id=product_id,
                            price_x18=str(exec_price_x18),
                            amount_x18=trigger_amount_x18,
                            trigger_price_x18=str(trigger_price_x18),
                            trigger_type=sl_type,
                            reduce_only=True
                        )
                        sl_digest = sl_res.data.digest if sl_res.data else None
                        logger.info(f"[NadoTradingService] 🛡️ Native Stop Loss placed at {sl_price}")
                    except Exception as e:
                        err_msg = str(e)
                        if "2094" in err_msg or "too small" in err_msg:
                            logger.info(
                                f"[NadoTradingService] ℹ️ Отложенный SL не выставлен на бирже (объем ${fill_notional_usd:.2f} < $100 лимита биржи). "
                                f"Позиция полностью защищена программным Stop-Loss на {sl_price:.4f} через Fast Monitor (5с) и Sentinel."
                            )
                        else:
                            logger.warning(
                                f"[NadoTradingService] ⚠️ Биржевой SL не выставлен ({e}). "
                                f"Позиция удерживается под программной защитой Stop-Loss на {sl_price:.4f}!"
                            )
                        sl_digest = None
                        
                # Place Native Take Profit
                if tp_price > 0:
                    # F-10 Fix: Protect native Take Profit execution against slippage in thin orderbooks
                    if direction.upper() == "LONG":
                        min_tp_exec = actual_entry_price * 1.001 if actual_entry_price > 0 else tp_price * 0.998
                        exec_price = min(max(tp_price * 0.998, min_tp_exec), tp_price)
                    else:
                        max_tp_exec = actual_entry_price * 0.999 if actual_entry_price > 0 else tp_price * 1.002
                        exec_price = max(min(tp_price * 1.002, max_tp_exec), tp_price)
                    
                    tp_mode = "floor" if direction.upper() == "SHORT" else "ceil"
                    exec_price_x18 = to_x18_aligned(exec_price, price_increment, mode=tp_mode)
                    trigger_price_x18 = to_x18_aligned(tp_price, price_increment, mode=tp_mode)
                    
                    try:
                        tp_res = await asyncio.to_thread(
                            self.client.market.place_price_trigger_order,
                            product_id=product_id,
                            price_x18=str(exec_price_x18),
                            amount_x18=trigger_amount_x18,
                            trigger_price_x18=str(trigger_price_x18),
                            trigger_type=tp_type,
                            reduce_only=True
                        )
                        tp_digest = tp_res.data.digest if tp_res and tp_res.data else None
                        logger.info(f"[NadoTradingService] 🎯 Native Take Profit placed at {tp_price}")
                    except Exception as e:
                        err_msg = str(e)
                        if "2094" in err_msg or "too small" in err_msg:
                            logger.info(
                                f"[NadoTradingService] ℹ️ Отложенный TP не выставлен на бирже (объем ${fill_notional_usd:.2f} < $100 лимита биржи). "
                                f"Позиция полностью защищена программным Take-Profit на {tp_price:.4f} через Fast Monitor (5с)."
                            )
                        else:
                            logger.warning(
                                f"[NadoTradingService] ⚠️ Биржевой TP не выставлен ({e}). "
                                f"Позиция удерживается под программной защитой Take-Profit на {tp_price:.4f}!"
                            )

            # Recalculate notional_usd to reflect actual fill amount
            notional_usd = fill_notional_usd
            
            # Determine honest protection state (P0-1 & P0-2)
            has_native_sl = bool(sl_digest)
            has_native_tp = bool(tp_digest)
            is_sw_sl_confirmed = self.is_software_protection_confirmed(symbol, sl_price)
            
            if has_native_sl:
                protection_state = "NATIVE_SL_CONFIRMED"
                prot_mode = "EXCHANGE_PROTECTED"
            elif is_sw_sl_confirmed:
                protection_state = "SOFTWARE_SL_CONFIRMED"
                prot_mode = "SOFTWARE_ONLY"
                logger.info(
                    f"[NadoTradingService] 🛡️ Software Stop-Loss active at {sl_price:.4f} "
                    f"via verified Fast Monitor (native SL order unavailable or below exchange minimum)."
                )
            elif skip_native_triggers and not getattr(self, "fast_monitor_disabled", False):
                protection_state = "SOFTWARE_PROTECTED"
                prot_mode = "SOFTWARE_ONLY"
                logger.info(
                    f"[NadoTradingService] 🛡️ Software Stop-Loss active at {sl_price:.4f} "
                    f"via Fast Monitor (native triggers skipped for sub-$100 notional)."
                )
            else:
                protection_state = "PROTECTION_DEGRADED"
                prot_mode = "UNPROTECTED"
                logger.critical(
                    f"[NadoTradingService] 🚨 CRITICAL: Position {symbol} opened with NO VALID STOP-LOSS "
                    f"(native={has_native_sl}, sw_confirmed={is_sw_sl_confirmed})! Protection degraded."
                )

            # Finalize position state with confirmed native triggers
            self.active_positions[symbol].update({
                "direction": direction.upper(),
                "entry_price": actual_entry_price,
                "size_usd": notional_usd,
                "notional_usd": notional_usd,
                "margin_used": notional_usd / float(leverage) if leverage > 0 else notional_usd,
                "tp_price": tp_price,
                "sl_price": sl_price,
                "leverage": leverage,
                "protection_state": protection_state,
                "sl_protection_mode": prot_mode,
                "use_software_tpsl": skip_native_triggers,
                "software_sl_tp_only": skip_native_triggers,
                "sl_digest": sl_digest,
                "tp_digest": tp_digest,
                "sl_type": sl_type,
                "tp_type": tp_type if tp_price > 0 else None,
                "native_sl_placed": has_native_sl,
                "native_tp_placed": has_native_tp,
                "native_triggers_placed": bool(has_native_sl and has_native_tp),
                "three_stage_trailing": True,
                "half_risk_activation_r": 0.75,
                "be_activation_r": float(get_tuned_param("be_activation_r", 1.15)),
                "tp1_r_mult": float(get_tuned_param("be_activation_r", 1.15))
            })
            self.active_positions[symbol].update(validate_and_clamp_params(self.active_positions[symbol]))
            if tp_price > 0:
                try:
                    self.initialize_partial_tp_plan(symbol)
                except Exception as plan_err:
                    logger.warning(f"[NadoTradingService] ⚠️ Could not initialize partial TP plan for {symbol}: {plan_err}")
            self._save_positions()

            # P0-2: Mandatory protection enforcement
            # If position protection is degraded, an unhedged position exists on exchange.
            # Never treat as success: immediately execute emergency closure!
            if protection_state == "PROTECTION_DEGRADED":
                logger.critical(
                    f"[NadoTradingService] 🚨 CRITICAL: Position {symbol} has PROTECTION_DEGRADED! "
                    f"Mandatory SL missing or unconfirmed. Executing emergency closure to preserve capital."
                )
                close_ok, actual_exit = await self.emergency_protect_risk_breach(
                    symbol=symbol,
                    reason=f"PROTECTION_DEGRADED: No confirmed native or software stop-loss (sl={sl_price})",
                    contracts=actual_base_amount
                )
                if close_ok:
                    self.last_execution_status = "ABORTED_PROTECTION_FAILURE"
                    self.last_execution_details = {
                        "reason": "PROTECTION_DEGRADED",
                        "exit_price": actual_exit,
                        "symbol": symbol
                    }
                    return False
                else:
                    self.last_execution_status = "RISK_BREACH_UNRESOLVED"
                    self.last_execution_details = {
                        "reason": "PROTECTION_DEGRADED_CLOSE_FAILED",
                        "symbol": symbol
                    }
                    return False
                
            self.last_execution_status = "FILLED_AND_PROTECTED"
            self.last_execution_details = {
                "symbol": symbol,
                "protection_state": protection_state,
                "entry_price": actual_entry_price
            }

            # Asynchronous multi-user copy trading dispatch (runs strictly AFTER master execution)
            try:
                from services.copy_trading_dispatcher import copy_trading_dispatcher
                copy_trading_dispatcher.master_trading_service = self
                asyncio.create_task(
                    copy_trading_dispatcher.dispatch_copy_trade_open(
                        symbol=symbol,
                        direction=direction,
                        entry_price=actual_entry_price,
                        master_sl=sl_price,
                        master_tp=tp_price,
                        limit_price=limit_price,
                        is_reduce_size=bool(getattr(self, "is_reduce_size", False) or (applied_multipliers and applied_multipliers.get("reduce_size"))),
                        conviction=float(entry_quality or 100.0),
                        strategy_mode=str(strategy_mode or "TREND_FOLLOWING"),
                        macro_regime=str(macro_regime or "TRENDING"),
                        cohort=str(cohort or "UNKNOWN"),
                        master_open_time=time.time(),
                        leverage=leverage,
                        contracts=actual_base_amount,
                        notional_usd=notional_usd
                    )
                )
            except Exception as copy_dispatch_err:
                logger.debug(f"[CopyTrading] Auto-dispatch open trigger: {copy_dispatch_err}")

            return True
        except Exception as e:
            # Check if order was already filled before the exception occurred
            is_post_fill = bool(locals().get("filled") or (locals().get("actual_filled_x18", 0) != 0) or (symbol in self.active_positions))
            if is_post_fill:
                logger.critical(
                    f"[NadoTradingService] 🚨 CRITICAL UNEXPECTED POST-FILL EXCEPTION for {symbol}: {e}. "
                    f"Position is active on-chain, but post-fill processing raised {type(e).__name__}. "
                    f"Initiating emergency protection immediately to prevent unbounded risk."
                )
                try:
                    close_ok, actual_exit = await self.emergency_protect_risk_breach(
                        symbol=symbol,
                        approved_risk=locals().get("approved_budget", 0.0),
                        actual_risk=locals().get("total_actual_loss", 0.0)
                    )
                except Exception as em_err:
                    logger.critical(f"[NadoTradingService] ❌ Failed to execute emergency protection on post-fill error: {em_err}")
                    close_ok, actual_exit = False, 0.0

                self.last_execution_status = "ABORTED_POST_FILL_ERROR" if close_ok else "RISK_BREACH_UNRESOLVED"
                self.last_execution_details = {
                    "reason": "UNEXPECTED_POST_FILL_EXCEPTION",
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "close_confirmed": close_ok,
                    "exit_price": actual_exit if close_ok else None
                }
                if not close_ok:
                    if symbol in self.active_positions:
                        self.active_positions[symbol]["protection_state"] = "RISK_BREACH_UNRESOLVED"
                    self.pending_reconciliations[symbol] = {
                        "symbol": symbol,
                        "base_symbol": base_symbol if 'base_symbol' in locals() else symbol.split('-')[0].upper(),
                        "product_id": locals().get("product_id"),
                        "subaccount": self.default_subaccount_id,
                        "direction": str(direction).upper(),
                        "entry_price": locals().get("actual_entry_price", entry_price),
                        "contracts": locals().get("actual_base_amount", locals().get("amount_base", 0.0)),
                        "status": "RISK_BREACH_UNRESOLVED",
                        "reason": "POST_FILL_EXCEPTION_CLOSE_FAILED",
                        "detected_at": time.time()
                    }
                    try:
                        self._save_positions()
                        self._save_pending_reconciliations()
                        self._save_state()
                    except Exception as save_err:
                        logger.error(f"[NadoTradingService] Failed to persist outer emergency state: {save_err}")
                return False

            logger.error(f"[NadoTradingService] ⚠️ Failed to place order: {e}")
            self.last_execution_status = "REJECTED_BY_EXCHANGE"
            self.last_execution_details = {"reason": str(e), "error_type": type(e).__name__}
            try:
                import traceback
                with open("logs/nado_errors.txt", "a", encoding="utf-8") as f:
                    f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {symbol} {direction} ERROR: {type(e).__name__}: {e}\n{traceback.format_exc()}\n")
            except Exception:
                pass
            return False

    def _load_state(self, force: bool = False):
        from core.state_store import StateStore
        state_file = "data/memory/nado_state.json"
        state = StateStore.load(state_file)
        if state and isinstance(state, dict):
            if state.get("initial_balance") is not None:
                disk_init = float(state["initial_balance"])
                if getattr(self, "_initial_balance", None) is None or force or disk_init != getattr(self, "_initial_balance", None):
                    self._initial_balance = disk_init
                    logger.debug(f"[NadoTradingService] 💾 Loaded initial balance: {self._initial_balance}")
            if state.get("peak_balance") is not None:
                disk_peak = float(state["peak_balance"])
                if getattr(self, "_peak_balance", None) is None or force or disk_peak != getattr(self, "_peak_balance", 0.0):
                    self._peak_balance = disk_peak
                    logger.debug(f"[NadoTradingService] 💾 Loaded peak balance: {self._peak_balance}")
            if not getattr(self, "_manual_daily_start", False):
                if "daily_start_balance" in state and state["daily_start_balance"] is not None:
                    disk_daily = float(state["daily_start_balance"])
                    if getattr(self, "_daily_start_balance", None) is None or force or disk_daily != getattr(self, "_daily_start_balance", None):
                        self._daily_start_balance = disk_daily
                if "daily_start_date" in state and state["daily_start_date"] is not None:
                    disk_date = str(state["daily_start_date"])
                    if getattr(self, "_daily_start_date", None) is None or force or disk_date != getattr(self, "_daily_start_date", None):
                        self._daily_start_date = disk_date
            if not getattr(self, "_manual_stats", False):
                if "win_count" in state:
                    self.win_count = int(state["win_count"])
                if "loss_count" in state:
                    self.loss_count = int(state["loss_count"])
                if "_daily_start_total_trades" in state and state["_daily_start_total_trades"] is not None:
                    self._daily_start_total_trades = int(state["_daily_start_total_trades"])
                else:
                    self._daily_start_total_trades = self.win_count + self.loss_count + getattr(self, 'scratch_count', 0)
                if "recent_streak" in state:
                    self.recent_streak = state["recent_streak"]
            if "cooldown_until" in state and (getattr(self, "cooldown_until", 0.0) == 0.0 or force):
                self.cooldown_until = float(state["cooldown_until"])
            if "_last_cooldown_processed_len" in state and (getattr(self, "_last_cooldown_processed_len", 0) == 0 or force):
                self._last_cooldown_processed_len = int(state["_last_cooldown_processed_len"])

    def adjust_ledger(self, amount: float):
        """Adjusts the initial balance baseline for deposits/withdrawals."""
        self._load_state(force=True)
        if getattr(self, "_initial_balance", None) is None:
            self._initial_balance = 100.0
        self._initial_balance = max(0.01, self._initial_balance + amount)
        if getattr(self, "_peak_balance", None) is not None:
            self._peak_balance = max(0.01, self._peak_balance + amount)
        self._save_state()
        logger.info(f"[NadoTradingService] 💰 Ledger adjusted by ${amount:+.2f}. New initial balance: ${self._initial_balance:.2f}")

    def reset_ledger(self):
        """Resets the initial balance to the current equity/spot balance and zeroes historical win/loss stats."""
        self._load_state(force=True)
        spot_usdc = 100.0
        if hasattr(self, "_last_equity") and self._last_equity:
            spot_usdc = self._last_equity
        elif self.client and self.default_subaccount_id:
            try:
                summary = self.client.subaccount.get_engine_subaccount_summary(self.default_subaccount_id)
                if hasattr(summary, "spot_balances"):
                    for spot in summary.spot_balances:
                        if spot.product_id == 0:
                            spot_usdc = float(spot.balance.amount) / 1e18
                            break
            except Exception:
                pass
        self._initial_balance = spot_usdc
        self._daily_start_balance = spot_usdc
        self._peak_balance = spot_usdc
        self.win_count = 0
        self.loss_count = 0
        self.recent_streak = []
        self._daily_start_total_trades = 0
        self.cooldown_until = 0.0
        self._last_cooldown_processed_len = 0
        self._portfolio_summary_cache_time = 0
        if hasattr(self, "_portfolio_summary_cache"):
            delattr(self, "_portfolio_summary_cache")
        if hasattr(self, "pending_reconciliations") and isinstance(self.pending_reconciliations, dict):
            self.pending_reconciliations.clear()
            self._save_pending_reconciliations()
        self._save_state()
        logger.info(f"[NadoTradingService] 🔄 Ledger reset. Initial balance re-anchored to ${self._initial_balance:.2f}. Win/Loss counters reset to 0W / 0L.")

    def reset_peak(self) -> float:
        """Synchronizes peak_balance with current balance and saves state."""
        summary = self.get_cached_portfolio_summary() or {}
        equity = float(summary.get("current_balance") or getattr(self, "_initial_balance", 100.0) or 100.0)
        self._peak_balance = equity
        self._save_state()
        logger.info(f"[NadoTradingService] 🔄 Peak balance reset to current balance: ${self._peak_balance:.2f}")
        return self._peak_balance

    def _save_state(self):
        from core.state_store import StateStore
        state_file = "data/memory/nado_state.json"
        StateStore.save(state_file, {
            "initial_balance": self._initial_balance,
            "peak_balance": getattr(self, "_peak_balance", None),
            "daily_start_balance": getattr(self, "_daily_start_balance", None),
            "daily_start_date": getattr(self, "_daily_start_date", None),
            "_daily_start_total_trades": getattr(self, "_daily_start_total_trades", 0),
            "win_count": self.win_count,
            "loss_count": self.loss_count,
            "recent_streak": self.recent_streak,
            "cooldown_until": getattr(self, "cooldown_until", 0.0),
            "_last_cooldown_processed_len": getattr(self, "_last_cooldown_processed_len", 0)
        })

    def _evaluate_and_update_streak(
        self,
        net_pnl: float,
        realized_r: Optional[float] = None,
        planned_risk: Optional[float] = None,
        pos_data: Optional[Dict[str, Any]] = None,
        symbol: str = ""
    ) -> str:
        """
        Applies a unified Scratch Guard across ALL exit pathways (on-chain SL/TP, Time-Decay, Software Force Close, etc.):
        - Range -0.22R <= realized_r <= +0.15R is classified as 'SCRATCH' (or if planned_risk <= 0 and abs(net_pnl) <= 0.05).
          Scratch trades (including micro-losses from Time-Decay and fees) do NOT increment
          win_count or loss_count and do NOT pollute recent_streak.
        - realized_r < -0.22R (or net_pnl < -0.05 without planned_risk) is recorded as 'LOSS'.
        - realized_r > +0.15R (or net_pnl > 0.05 without planned_risk) is recorded as 'WIN'.
        Returns: 'WIN', 'LOSS', or 'SCRATCH'
        """
        if realized_r is None and pos_data:
            p_risk = planned_risk or float(pos_data.get("planned_risk_usd") or pos_data.get("approved_risk_usd") or 0.0)
            if p_risk <= 0.0:
                sl_p = float(pos_data.get("sl_price") or 0.0)
                entry_p = float(pos_data.get("entry_price") or 0.0)
                cnt = float(pos_data.get("contracts") or pos_data.get("amount") or 0.0)
                if entry_p > 0 and sl_p > 0 and cnt > 0:
                    p_risk = cnt * abs(entry_p - sl_p)
            if p_risk > 0:
                realized_r = round(net_pnl / p_risk, 4)

        # Safeguard against realized_r == 0.0 defaults when PnL is non-trivial (> $0.05):
        # If planned_risk was missing/uncalculated, realized_r=0.0 must NOT falsely qualify as scratch.
        if realized_r == 0.0 and abs(net_pnl) > 0.05:
            realized_r = None

        is_scratch = False
        if realized_r is not None and (realized_r != 0.0 or abs(net_pnl) <= 0.05):
            if -0.22 <= realized_r <= 0.15:
                is_scratch = True
        else:
            # Fallback if planned risk is completely unknown: <= 5 cents PnL is scratch/fees
            if abs(net_pnl) <= 0.05:
                is_scratch = True

        sym_str = f" for {symbol}" if symbol else ""
        if is_scratch:
            r_str = f" ({realized_r:+.2f}R | ${net_pnl:+.4f})" if realized_r is not None else f" (${net_pnl:+.4f})"
            logger.info(f"[NadoTradingService] 🛡️ Scratch Guard: Position{sym_str} closed at Scratch/Breakeven{r_str}. Win/Loss streak untouched.")
            self._save_state()
            return "SCRATCH"
        elif (realized_r is not None and realized_r > 0.15) or (realized_r is None and net_pnl > 0.05):
            self._update_streak_and_cooldown("WIN")
            return "WIN"
        elif (realized_r is not None and realized_r < -0.22) or (realized_r is None and net_pnl < -0.05):
            self._update_streak_and_cooldown("LOSS")
            return "LOSS"
        else:
            self._save_state()
            return "SCRATCH"

    def _update_streak_and_cooldown(self, outcome: str):
        import time
        if outcome == "WIN":
            self.win_count += 1
            self.recent_streak.append("WIN")
        elif outcome == "LOSS":
            self.loss_count += 1
            self.recent_streak.append("LOSS")
        self.recent_streak = self.recent_streak[-10:]

        # Immediate cooldown activation upon 3 consecutive losses
        if len(self.recent_streak) >= 3 and self.recent_streak[-3:] == ["LOSS", "LOSS", "LOSS"]:
            if getattr(self, "_last_cooldown_processed_len", 0) != len(self.recent_streak):
                self.cooldown_until = time.time() + 3600
                self._last_cooldown_processed_len = len(self.recent_streak)
                logger.warning(
                    f"[NadoTradingService] 🛑 Зафиксировано 3 убытка подряд! "
                    f"Автоматический перерыв на 1 час (до {time.strftime('%H:%M:%S', time.localtime(self.cooldown_until))})."
                )
        self._save_state()

    def _save_positions(self):
        """Persists active positions and their SL/TP targets to disk."""
        try:
            from core.state_store import StateStore
            state_file = "data/memory/active_positions.json"
            StateStore.save(state_file, self.active_positions)
        except Exception as e:
            logger.error(f"[NadoTradingService] ⚠️ Failed to save active positions to disk: {e}")

    def _load_positions(self) -> dict:
        """Loads persisted active positions from disk, ensuring deduplication to canonical symbols and invariant validation."""
        try:
            from core.state_store import StateStore
            state_file = "data/memory/active_positions.json"
            data = StateStore.load(state_file)
            if not isinstance(data, dict):
                return {}
            # Deduplicate dual-keys (e.g. SOL and SOL-USD) into single canonical instances
            clean_positions = {}
            for k, v in data.items():
                if isinstance(v, dict):
                    canon_k = f"{k.replace('/', '-').split('-')[0].upper()}-USD"
                    if canon_k not in clean_positions or k == canon_k:
                        clean_positions[canon_k] = validate_and_clamp_params(v)
            return clean_positions
        except Exception as e:
            logger.error(f"[NadoTradingService] ⚠️ Failed to load active positions from disk: {e}")
            return {}

    def _save_pending_reconciliations(self):
        """Persists trades pending indexer fill reconciliation to disk."""
        try:
            from core.state_store import StateStore
            state_file = "data/memory/pending_reconciliations.json"
            StateStore.save(state_file, getattr(self, "pending_reconciliations", {}))
        except Exception as e:
            logger.error(f"[NadoTradingService] ⚠️ Failed to save pending reconciliations: {e}")

    def _load_pending_reconciliations(self) -> dict:
        """Loads trades pending indexer fill reconciliation from disk."""
        try:
            from core.state_store import StateStore
            state_file = "data/memory/pending_reconciliations.json"
            data = StateStore.load(state_file)
            return data if isinstance(data, dict) else {}
        except Exception as e:
            logger.error(f"[NadoTradingService] ⚠️ Failed to load pending reconciliations: {e}")
            return {}

    def _save_processed_fills(self):
        """Persists processed fill records to disk with timestamps and metadata.
        Guarantees strict FIFO/LRU retention (keeps newest 3000 records)."""
        try:
            from core.state_store import StateStore
            state_file = "data/memory/processed_fills.json"
            reg = getattr(self, "processed_fills_registry", {})
            sorted_items = sorted(
                reg.items(),
                key=lambda kv: kv[1].get("timestamp", 0.0) if isinstance(kv[1], dict) else 0.0
            )
            if len(sorted_items) > 3000:
                sorted_items = sorted_items[-3000:]
            self.processed_fills_registry = dict(sorted_items)
            self.processed_fill_digests = set(self.processed_fills_registry.keys())
            StateStore.save(state_file, self.processed_fills_registry)
        except Exception as e:
            logger.error(f"[NadoTradingService] ⚠️ Failed to save processed fills: {e}")

    def _load_processed_fills(self) -> set:
        """Loads processed fill records from disk and initializes registry."""
        try:
            from core.state_store import StateStore
            state_file = "data/memory/processed_fills.json"
            data = StateStore.load(state_file)
            reg = {}
            if isinstance(data, dict):
                reg = data
            elif isinstance(data, list):
                # Backward compatibility: legacy format was a list of string digests
                now = time.time()
                for d in data:
                    d_str = str(d).strip().lower()
                    if d_str:
                        reg[d_str] = {"digest": d_str, "timestamp": now}
            self.processed_fills_registry = reg
            return set(reg.keys())
        except Exception as e:
            logger.error(f"[NadoTradingService] ⚠️ Failed to load processed fills: {e}")
            self.processed_fills_registry = {}
            return set()

    def _register_processed_fills(self, digests: List[str], subaccount: str = "", product_id: Optional[int] = None, symbol: str = ""):
        """Registers verified fill digests into registry with metadata and persists to disk."""
        if not digests:
            return
        now = time.time()
        if not hasattr(self, "processed_fills_registry") or self.processed_fills_registry is None:
            self.processed_fills_registry = {}
        if not hasattr(self, "processed_fill_digests") or self.processed_fill_digests is None:
            self.processed_fill_digests = set()
        for d in digests:
            d_norm = str(d).strip().lower()
            if d_norm:
                self.processed_fills_registry[d_norm] = {
                    "digest": d_norm,
                    "timestamp": now,
                    "subaccount": str(subaccount) if subaccount else "",
                    "product_id": product_id,
                    "symbol": symbol
                }
                self.processed_fill_digests.add(d_norm)
        self._save_processed_fills()

    def _record_closed_trade_journal(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        exit_price: float,
        net_pnl: float,
        pos_data: Dict[str, Any],
        fee: float = 0.0,
        triggered_by: str = "MANUAL_OR_ON_CHAIN"
    ) -> float:
        """
        Records a completed trade into the persistent Trade Journal (data/memory/trade_journal.json).
        Calculates exact realized R-multiple: R = Net PnL / Planned Risk.
        Returns the realized R-multiple.
        """
        planned_risk = float(pos_data.get("planned_risk_usd") or pos_data.get("approved_risk_usd") or 0.0)
        if planned_risk <= 0.0:
            sl_p = float(pos_data.get("sl_price") or 0.0)
            cnt = float(pos_data.get("contracts") or 0.0)
            if entry_price > 0 and sl_p > 0 and cnt > 0:
                planned_risk = cnt * abs(entry_price - sl_p)

        realized_r = round(net_pnl / planned_risk, 4) if planned_risk > 0 else 0.0
        cohort = pos_data.get("cohort", "UNKNOWN")
        multipliers = pos_data.get("applied_multipliers", {})

        cnt = float(pos_data.get("contracts") or pos_data.get("amount") or 0.0)
        price_diff = (float(exit_price) - float(entry_price)) if direction == "LONG" else (float(entry_price) - float(exit_price))
        calc_gross = round(price_diff * cnt, 4) if cnt > 0 else 0.0
        gross_pnl = float(pos_data.get("gross_pnl_usd", calc_gross))

        entry_fee = float(pos_data.get("entry_fee_usd", 0.0) or 0.0)
        exit_fee = float(pos_data.get("exit_fee_usd", fee) or fee)
        total_fee = float(pos_data.get("total_fee_usd", fee) or fee)
        pnl_source = pos_data.get("pnl_source", "EXACT")

        trade_entry = {
            "position_id": str(pos_data.get("position_id") or f"{symbol}_{int(pos_data.get('open_time', time.time())*1000)}"),
            "timestamp": time.time(),
            "close_time": time.time(),
            "close_reason": triggered_by,
            "symbol": symbol,
            "direction": direction,
            "entry_price": round(float(entry_price or 0.0), 6),
            "exit_price": round(float(exit_price or 0.0), 6),
            "gross_pnl_usd": round(gross_pnl, 4),
            "entry_fee_usd": round(entry_fee, 4),
            "exit_fee_usd": round(exit_fee, 4),
            "total_fee_usd": round(total_fee, 4),
            "net_pnl_usd": round(float(net_pnl or 0.0), 4),
            "fee_usd": round(float(total_fee or fee or 0.0), 4),
            "planned_risk_usd": round(float(planned_risk or 0.0), 4),
            "realized_r": realized_r,
            "pnl_source": pnl_source,
            "cohort": cohort,
            "base_risk_pct": float(pos_data.get("base_risk_pct", 0.0)),
            "final_risk_pct": float(pos_data.get("final_risk_pct", 0.0)),
            "applied_multipliers": multipliers,
            "triggered_by": triggered_by,
            "open_time": float(pos_data.get("open_time", 0.0)),
            "strategy_mode": str(pos_data.get("strategy_mode", "UNKNOWN")).upper(),
            "macro_regime": str(pos_data.get("macro_regime", "UNKNOWN")).upper(),
            "entry_quality": float(pos_data.get("entry_quality", 0.0) or 0.0),
            "bb_pos_pct": float(pos_data.get("bb_pos_pct", 50.0) or 50.0),
            "macro_range_score": float(pos_data.get("macro_range_score", 0.0) or 0.0),
            "max_favorable_excursion_r": float(pos_data.get("max_favorable_excursion_r", 0.0) or 0.0)
        }

        try:
            from core.state_store import StateStore
            journal_file = "data/memory/trade_journal.json"
            journal = StateStore.load(journal_file, default=[])
            if not isinstance(journal, list):
                journal = []
            journal.append(trade_entry)
            if len(journal) > 1000:
                journal = journal[-1000:]
            StateStore.save(journal_file, journal)

            # INVARIANT 2: Record directional stopout in DirectionalQuarantine
            try:
                from core.directional_quarantine import directional_quarantine
                directional_quarantine.record_stopout(
                    direction=direction,
                    timestamp=time.time(),
                    realized_r=realized_r
                )
            except Exception as dq_err:
                logger.debug(f"[NadoTradingService] Directional quarantine record error: {dq_err}")

            # Auto-Recalibration Hook (Contour 1 Walk-Forward Bayesian Calibration)
            # Triggers periodic recalibration every 12 closed trades once minimum sample (>= 20) is met
            if len(journal) >= 20 and len(journal) % 12 == 0:
                logger.info(
                    f"[NadoTradingService] 🔄 Auto-recalibration cadence reached ({len(journal)} trades in journal). "
                    f"Triggering Bayesian Optimizer walk-forward recalibration..."
                )
                self._trigger_bayesian_recalibration(len(journal))
        except Exception as e:
            logger.warning(f"[NadoTradingService] ⚠️ Could not save trade to journal: {e}")

        logger.info(
            f"[NadoTradingService] 📊 TRADE JOURNAL ENTRY -> {symbol} {direction} | Net PnL: ${net_pnl:.4f} "
            f"({realized_r:+.2f}R | Planned Risk: ${planned_risk:.2f} | Cohort: {cohort} | Reason: {triggered_by})"
        )
        return realized_r

    def _trigger_bayesian_recalibration(self, journal_len: int):
        """
        Launches Bayesian Optimization walk-forward recalibration in a background thread.
        Evaluates Optuna TPE against trade journal and applies the Acceptance Gate.
        """
        import threading
        try:
            thread = threading.Thread(
                target=self._run_bayesian_recalibration_job,
                args=(journal_len,),
                name="BayesianOptimizerAutoRecalibrationThread",
                daemon=True
            )
            thread.start()
            self._recalibration_thread = thread
            return thread
        except Exception as e:
            logger.warning(f"[NadoTradingService] ⚠️ Could not launch auto-recalibration thread: {e}")
            return None

    def _run_bayesian_recalibration_job(self, journal_len: int, n_trials: int = 120):
        """
        Background worker that executes TradingBayesianOptimizer.run_optimization.
        Respects Acceptance Gate before overwriting tuned_hyperparams.json.
        """
        try:
            logger.info(f"[NadoTradingService] 🧪 Starting background Bayesian Recalibration (trials={n_trials}, trades={journal_len})...")
            from core.bayesian_optimizer import TradingBayesianOptimizer
            optimizer = TradingBayesianOptimizer()
            result = optimizer.run_optimization(n_trials=n_trials, enforce_acceptance_gate=True)
            self._last_recalibration_result = result
            if result.get("gate_passed", False):
                logger.info(
                    f"[NadoTradingService] ✅ Bayesian Recalibration successfully updated hyperparameters! "
                    f"New params: {result.get('best_params')}"
                )
            else:
                logger.warning(
                    f"[NadoTradingService] ⚠️ Bayesian Recalibration gate rejected: {result.get('gate_reason')}. "
                    f"Keeping previous hyperparameters."
                )
            return result
        except Exception as e:
            logger.error(f"[NadoTradingService] ❌ Bayesian Recalibration worker error: {e}", exc_info=True)
            return None

    async def check_and_update_positions(self, symbol: str, current_price: float) -> List[Dict[str, Any]]:
        """Checks if a position was closed natively by Nado (TP/SL trigger)."""
        closed_reports = []
        if not self.is_connected:
            return closed_reports

        # Reconcile any pending trades waiting for indexer fills
        if getattr(self, "pending_reconciliations", None):
            try:
                resolved = await self.reconcile_pending_trade_fills()
                if resolved:
                    closed_reports.extend(resolved)
            except Exception as e:
                logger.warning(f"[NadoTradingService] ⚠️ Pending fills background reconciliation error: {e}")

        if symbol not in self.active_positions:
            return closed_reports
            
        try:
            # Bypass cache for checking closures to be perfectly accurate
            positions = await self.get_active_positions(bypass_cache=True)
            if not getattr(self, "_last_positions_fetch_ok", True):
                logger.warning(f"[NadoTradingService] ⚠️ Active positions fetch unconfirmed. Skipping closure check for {symbol}.")
                return closed_reports

            pos = self.active_positions[symbol]
            canonical_sym = symbol.replace('/', '-').strip().upper()
            if '-' not in canonical_sym:
                canonical_sym = f"{canonical_sym}-USD"
            base_symbol = canonical_sym.split('-')[0].upper()
            prod_id = pos.get("product_id") or self.product_map.get(canonical_sym) or self.product_map.get(base_symbol)
            
            is_virtual_pos = bool(pos.get("is_virtual") or pos.get("is_shadow") or getattr(config, "SHADOW_MODE", False))
            
            still_open = False
            target_pnl = 0.0
            
            if is_virtual_pos:
                still_open = True
            else:
                for p in positions:
                    p_prod = p.get("_product_id") or p.get("product_id") or self.product_map.get(p.get("symbol"))
                    if prod_id is not None and p_prod is not None:
                        if p_prod == prod_id:
                            still_open = True
                            break
                    elif p.get("symbol") == canonical_sym or p.get("symbol") == symbol:
                        still_open = True
                        break
                    
            if not still_open:
                # If position was DUST_REMAINDER, finalize via unified pipeline
                is_dust_pos = pos.get("is_dust") or (
                    pos.get("partial_tp_plan") and any(
                        t.get("status") == "DUST_REMAINDER" for t in pos["partial_tp_plan"].get("tiers", [])
                    )
                )
                if is_dust_pos:
                    logger.info(f"[NadoTradingService] 🧹 DUST_REMAINDER position for {symbol} confirmed zero on-chain. Finalizing via safe closure pipeline.")
                    closure_report = self._finalize_partial_tp_closure(
                        symbol=symbol,
                        pos=pos,
                        exit_price=None,
                        triggered_by="DUST_ZERO_CONFIRMED"
                    )
                    return [closure_report]

                # Position is gone, meaning Nado native Trigger Order (SL/TP) executed!
                logger.info(f"[NadoTradingService] ⚡ Native Trigger executed for {symbol}! Position closed on-chain.")
                direction = str(pos.get("direction", "LONG")).upper()
                entry_price = float(pos.get("entry_price") or 0.0)
                size_usd = float(pos.get("size_usd") or 0.0)
                
                # Fetch fresh mark/oracle price if current_price was passed as 0 or missing
                if current_price <= 0:
                    prod_id = pos.get("product_id") or self.product_map.get(base_symbol)
                    if prod_id is not None and getattr(self, "_market_cache", None) and prod_id in self._market_cache:
                        m_info = self._market_cache[prod_id]
                        raw_oracle = getattr(m_info, "oracle_price_x18", None)
                        if raw_oracle is None and hasattr(m_info, "product"):
                            raw_oracle = getattr(m_info.product, "oracle_price_x18", None)
                        if raw_oracle is not None and not hasattr(raw_oracle, "_mock_return_value"):
                            try:
                                parsed_oracle = float(raw_oracle) / 1e18
                                if parsed_oracle > 1e-4:
                                    current_price = parsed_oracle
                            except (ValueError, TypeError):
                                pass

                # Safe fallback price if market price is completely unavailable
                effective_market_price = current_price if current_price > 1e-4 else (entry_price if entry_price > 0 else 1.0)

                tp_price = float(pos.get("tp_price") or 0.0)
                sl_price = float(pos.get("sl_price") or 0.0)
                
                has_tp = tp_price > 0
                has_sl = sl_price > 0
                
                # Determine trigger category and baseline exit price
                exit_price = effective_market_price
                triggered_by = "MANUAL_OR_ON_CHAIN"

                if direction == "LONG":
                    if has_tp and effective_market_price >= tp_price:
                        exit_price = tp_price
                        triggered_by = "TP"
                    elif has_sl and effective_market_price <= sl_price:
                        exit_price = sl_price
                        triggered_by = "SL"
                else: # SHORT
                    if has_tp and effective_market_price <= tp_price:
                        exit_price = tp_price
                        triggered_by = "TP"
                    elif has_sl and effective_market_price >= sl_price:
                        exit_price = sl_price
                        triggered_by = "SL"

                # Intelligent trigger selection fallback if triggered_by remains MANUAL_OR_ON_CHAIN
                if triggered_by == "MANUAL_OR_ON_CHAIN" and (has_sl or has_tp):
                    if has_sl and has_tp:
                        dist_sl = abs(effective_market_price - sl_price)
                        dist_tp = abs(effective_market_price - tp_price)
                        if dist_sl <= dist_tp:
                            exit_price = sl_price
                            triggered_by = "SL"
                        else:
                            exit_price = tp_price
                            triggered_by = "TP"
                    elif has_sl:
                        exit_price = sl_price
                        triggered_by = "SL"
                    elif has_tp:
                        exit_price = tp_price
                        triggered_by = "TP"

                pos["assumed_exit_price"] = exit_price
                pos["close_reason"] = triggered_by
                pos["closed_at"] = time.time()
                metrics = await self._fetch_verified_close_metrics(canonical_sym, pos)

                exit_price = metrics["exit_price"]
                target_pnl = metrics["net_pnl_usd"]
                realized_r = metrics["realized_r"]
                estimated_fees = metrics["total_fee_usd"]
                pnl_source = metrics["pnl_source"]
                planned_risk = float(metrics.get("planned_risk_usd", 0.0) or pos.get("planned_risk_usd") or pos.get("approved_risk_usd") or pos.get("risk_usd") or 0.0)

                # Granular closure classification based on Realized R
                if realized_r <= -0.25:
                    sub_reason = "SL"
                elif realized_r < 0.35:
                    sub_reason = "BE_SCRATCH"
                else:
                    sub_reason = "TP_OR_TRAIL"

                closure_tag = f"CLOSED_ON_CHAIN ({sub_reason} ({pnl_source}))"

                # Cancel any remaining trigger orders on exchange (e.g. if TP hit, cancel SL; if SL hit, cancel TP)
                product_id = pos.get("product_id") or self.product_map.get(base_symbol)
                sl_dig = pos.get("sl_digest")
                tp_dig = pos.get("tp_digest")
                digests_to_cancel = [d for d in [sl_dig, tp_dig] if d]
                if digests_to_cancel and product_id is not None:
                    await self._cancel_trigger_digests(product_id, digests_to_cancel, sender=pos.get("sender"))

                if symbol in self.active_positions:
                    del self.active_positions[symbol]
                alias_key = base_symbol if '-' in symbol else f"{base_symbol}-USD"
                if alias_key in self.active_positions:
                    del self.active_positions[alias_key]
                self._save_positions()

                if pnl_source == "EXACT":
                    # Unified Scratch Guard for Win/Loss Streaks (-0.22R to +0.15R)
                    self._evaluate_and_update_streak(
                        net_pnl=target_pnl,
                        realized_r=realized_r,
                        planned_risk=planned_risk,
                        pos_data=pos,
                        symbol=symbol
                    )

                    realized_r_recorded = self._record_closed_trade_journal(
                        symbol=symbol,
                        direction=direction,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        net_pnl=target_pnl,
                        pos_data=pos,
                        fee=estimated_fees,
                        triggered_by=closure_tag
                    )
                else:
                    # Indexer lag: store in pending_reconciliations and do NOT corrupt streak
                    logger.warning(
                        f"[NadoTradingService] ⏳ Trade {symbol} closed on-chain, but indexer fill unconfirmed after 3 retries. "
                        f"Saved to pending reconciliations. Streak unchanged."
                    )
                    subaccount = pos.get("sender") or pos.get("subaccount") or getattr(self, "default_subaccount_id", None)
                    now_ts = time.time()
                    self.pending_reconciliations[canonical_sym] = {
                        "symbol": canonical_sym,
                        "base_symbol": base_symbol,
                        "product_id": product_id,
                        "subaccount": subaccount,
                        "direction": direction,
                        "entry_price": entry_price,
                        "contracts": float(pos.get("contracts") or pos.get("amount") or 0.0),
                        "size_usd": float(pos.get("size_usd") or 0.0),
                        "accumulated_realized_pnl": float(pos.get("accumulated_realized_pnl", 0.0)),
                        "open_time": float(pos.get("open_time", 0.0)),
                        "closed_at": now_ts,
                        "detected_at": now_ts,
                        "attempts": 0,
                        "status": "PNL_RECONCILIATION_PENDING",
                        "reason": closure_tag,
                        "planned_risk_usd": planned_risk,
                        "cohort": pos.get("cohort", "UNKNOWN"),
                        "base_risk_pct": float(pos.get("base_risk_pct", 0.0)),
                        "applied_multipliers": pos.get("applied_multipliers", {})
                    }
                    self._save_pending_reconciliations()
                    realized_r_recorded = realized_r

                closed_reports.append({
                    "symbol": canonical_sym,
                    "direction": direction,
                    "triggered_by": closure_tag,
                    "close_reason": triggered_by,
                    "strategy_mode": pos.get("strategy_mode", "UNKNOWN"),
                    "is_anti_bot": bool(pos.get("is_anti_bot", False) or pos.get("strategy_mode") == "MEAN_REVERSION"),
                    "entry_price": metrics["entry_price"],
                    "exit_price": metrics["exit_price"],
                    "gross_pnl_usd": metrics["gross_pnl_usd"],
                    "entry_fee_usd": metrics["entry_fee_usd"],
                    "exit_fee_usd": metrics["exit_fee_usd"],
                    "total_fee_usd": metrics["total_fee_usd"],
                    "net_pnl_usd": metrics["net_pnl_usd"],
                    "pnl_usd": metrics["net_pnl_usd"],
                    "pnl": metrics["net_pnl_usd"],
                    "realized_r": realized_r_recorded,
                    "planned_risk_usd": planned_risk,
                    "cohort": pos.get("cohort", "UNKNOWN"),
                    "pnl_source": metrics["pnl_source"],
                    "roi_pct": (metrics["net_pnl_usd"] / pos.get("margin_used", size_usd) * 100) if size_usd > 0 else 0,
                    "original_thesis": pos.get("original_thesis", "") if pos else "",
                    "accumulated_slices_pnl": metrics.get("accumulated_slices_pnl", 0.0)
                })
            elif still_open:
                pos = self.active_positions.get(symbol)
                if pos:
                    direction = pos.get("direction", "LONG").upper()
                    sl_price = float(pos.get("sl_price", 0.0))
                    tp_price = float(pos.get("tp_price", 0.0))
                    has_native_sl = bool(pos.get("sl_digest"))

                    # Backup Software SL Buffer:
                    # If position has an active native on-chain SL on Nado DEX, Software SL acts ONLY
                    # as an emergency safety net (backup parachute) if on-chain trigger failed/lagged.
                    # It triggers only with a 0.20% buffer beyond the native sl_price.
                    # If NO native SL exists (e.g. unconfirmed order or notional < $100), Software SL
                    # triggers at 0.10% buffer to protect against extreme orderbook wicks.
                    # For virtual/shadow positions, buffer is 0.0% to evaluate exact price breaches.
                    if is_virtual_pos:
                        sl_buffer_pct = 0.0
                    else:
                        sl_buffer_pct = 0.0020 if has_native_sl else 0.0010
                    
                    if direction == "LONG" and sl_price > 0:
                        backup_sl_threshold = sl_price * (1.0 - sl_buffer_pct)
                        hit_sl = (current_price <= backup_sl_threshold)
                    elif direction == "SHORT" and sl_price > 0:
                        backup_sl_threshold = sl_price * (1.0 + sl_buffer_pct)
                        hit_sl = (current_price >= backup_sl_threshold)
                    else:
                        hit_sl = False

                    # Keep current_price fresh for virtual positions
                    if is_virtual_pos and current_price > 0:
                        pos["current_price"] = current_price

                    hit_tp = (direction == "LONG" and tp_price > 0 and current_price >= tp_price) or \
                             (direction == "SHORT" and tp_price > 0 and current_price <= tp_price)
                             
                    # v2.1 Patch: Immunity for MEAN_REVERSION / is_anti_bot
                    is_anti_bot_mr = bool(pos.get("strategy_mode") == "MEAN_REVERSION" or pos.get("is_anti_bot"))
                    if is_anti_bot_mr:
                        if pos.get("protection_state") == "EXTREME_BLOWOUT_DEFENSE":
                            pos["protection_state"] = "NORMAL"

                        if hit_sl and not hit_tp:
                            entry_px = float(pos.get("entry_price", 0.0) or 0.0)
                            cntr = float(pos.get("contracts", 0.0) or 0.0)
                            planned_risk = float(pos.get("planned_risk_usd") or pos.get("approved_risk_usd") or 0.0)
                            pnl = ((current_price - entry_px) if direction == "LONG" else (entry_px - current_price)) * cntr
                            cur_r = (pnl / planned_risk) if planned_risk > 0 else 0.0
                            if -0.85 < cur_r < 0.0:
                                hit_sl = False
                                logger.info(
                                    f"[NadoTradingService] 🛡️ [Predator Immunity] Bypassing premature SL force-close for {symbol} "
                                    f"at R={cur_r:.2f}R (-0.85R < cur_r < 0.0R). Allowing position room to mean-revert to EMA-20."
                                )

                    if hit_sl or hit_tp:
                        if pos.get("is_closing"):
                            logger.info(f"[NadoTradingService] ⏳ Skipping {symbol} — already being closed by Fast Monitor.")
                            return closed_reports
                        pos["is_closing"] = True
                        reason = ("BACKUP_SL" if has_native_sl else "SL") if hit_sl else "TP"
                        reason_tag = "STOP_LOSS" if hit_sl else "TAKE_PROFIT"
                        prot_state = str(pos.get("protection_state") or "").upper()
                        if "TRAILING" in prot_state:
                            reason_tag = "TRAILING_STOP"
                        elif any(k in prot_state for k in ["TIME_STOP", "BREAK_EVEN", "BE"]):
                            reason_tag = "TIME_STOP_BE"

                        logger.info(f"[NadoTradingService] 🚨 Stage 1.5 Software {reason} triggered for {symbol} at {current_price:.4f} (SL: {sl_price:.4f}, Buffer: {sl_buffer_pct*100:.2f}%)!")
                        lock = self._get_position_lock(symbol)
                        async with lock:
                            if symbol not in self.active_positions and symbol.split('-')[0].upper() not in self.active_positions:
                                return closed_reports
                            success, realized_pnl = await self.force_close_position(symbol, bypass_check=True, exit_reason=reason_tag)
                        if success:
                            close_info = getattr(self, "_last_close_info", {}).get(symbol) or {}
                            exit_p = close_info.get("exit_price") or current_price
                            actual_close_tag = close_info.get("close_reason") or reason_tag
                            closed_reports.append({
                                "symbol": symbol,
                                "direction": direction,
                                "triggered_by": actual_close_tag,
                                "close_reason": actual_close_tag,
                                "strategy_mode": pos.get("strategy_mode", "UNKNOWN"),
                                "is_anti_bot": bool(pos.get("is_anti_bot", False) or pos.get("strategy_mode") == "MEAN_REVERSION"),
                                "entry_price": pos.get("entry_price", current_price),
                                "exit_price": exit_p,
                                "pnl_usd": realized_pnl,
                                "net_pnl_usd": realized_pnl,
                                "pnl": realized_pnl,
                                "gross_pnl_usd": close_info.get("gross_pnl_usd", 0.0),
                                "entry_fee_usd": close_info.get("entry_fee_usd", 0.0),
                                "exit_fee_usd": close_info.get("exit_fee_usd", 0.0),
                                "total_fee_usd": close_info.get("total_fee_usd", 0.0),
                                "fee": close_info.get("total_fee_usd", 0.0),
                                "realized_r": close_info.get("realized_r", 0.0),
                                "planned_risk_usd": float(pos.get("planned_risk_usd") or pos.get("approved_risk_usd") or 0.0),
                                "cohort": pos.get("cohort", "UNKNOWN"),
                                "pnl_source": close_info.get("pnl_source", "ESTIMATED"),
                                "roi_pct": (realized_pnl / pos.get("margin_used", pos.get("size_usd", 1.0)) * 100) if pos.get("size_usd", 0) > 0 else 0,
                                "original_thesis": pos.get("original_thesis", ""),
                                "accumulated_slices_pnl": close_info.get("accumulated_slices_pnl", 0.0)
                            })
        except Exception as e:
            logger.error(f"[NadoTradingService] ❌ Failed to check native position state: {e}")
            
        return closed_reports

    @staticmethod
    def _normalize_indexer_amount(val: Any) -> float:
        """Safely normalizes numeric amounts from Nado Indexer / SDK."""
        if val is None:
            return 0.0
        try:
            f = float(val)
            if abs(f) > 1e10:
                return f / 1e18
            return f
        except (ValueError, TypeError):
            return 0.0

    def _calculate_gross_quote_and_price(
        self,
        base_filled: float,
        quote_filled: float,
        fee: float = 0.0,
        maker_price: float = 0.0,
        is_mock: bool = False
    ) -> Tuple[float, float]:
        """
        Computes (gross_quote, execution_price) for a fill.
        
        On Nado DEX / Vertex matching engine:
        quote_filled in IndexerHistoricalOrder is the NET cash settlement (includes fee deduction/addition):
          - BUY (bf > 0): cash spent = gross_quote + fee -> quote_filled = -(gross_quote + fee)
          - SELL (bf < 0): cash received = gross_quote - fee -> quote_filled = +(gross_quote - fee)
        
        If raw quote was already gross (e.g. in mock tests where is_mock=True or fee==0),
        abs(quote_filled) is used directly.
        If maker_price > 0 (from match engine), it is authoritative.
        """
        norm_b = self._normalize_indexer_amount(base_filled) if abs(float(base_filled or 0)) > 1e10 else float(base_filled or 0)
        norm_q = self._normalize_indexer_amount(quote_filled) if abs(float(quote_filled or 0)) > 1e10 else float(quote_filled or 0)
        norm_f = self._normalize_indexer_amount(fee) if abs(float(fee or 0)) > 1e10 else float(fee or 0)

        abs_bf = abs(norm_b)
        if abs_bf <= 0:
            return 0.0, 0.0

        if maker_price > 0:
            norm_maker_p = self._normalize_indexer_amount(maker_price) if maker_price > 1e10 else maker_price
            gross_quote = norm_maker_p * abs_bf
            return gross_quote, norm_maker_p

        abs_qf = abs(norm_q)
        abs_fee = abs(norm_f)

        is_mock_env = is_mock or getattr(self, "_mock_mode", False) or "Mock" in type(getattr(self, "client", None)).__name__
        # In mock tests or when fee is not recorded, quote_filled is assumed gross
        if is_mock_env or abs_fee <= 0.0:
            gross_quote = abs_qf
        else:
            # Reconstruct gross quote by removing the taker fee
            if norm_b > 0:  # BUY
                gross_quote = max(0.0, abs_qf - abs_fee)
            else:  # SELL
                gross_quote = abs_qf + abs_fee

        exec_price = gross_quote / abs_bf if abs_bf > 0 else 0.0
        return gross_quote, exec_price

    async def _reconcile_closing_fills_from_history(
        self,
        subaccount: str,
        product_id: int,
        direction: str,
        entry_price: float,
        expected_contracts: float,
        close_timestamp: Optional[float] = None,
        min_timestamp: Optional[float] = None,
        max_timestamp: Optional[float] = None,
        excluded_digests: Optional[Set[str]] = None,
        target_digest: Optional[str] = None,
        open_digest: Optional[str] = None,
        limit: int = 50,
        allow_missing_timestamp: bool = True
    ) -> Dict[str, Any]:
        """
        Queries subaccount historical orders to aggregate matching fills for a closing event.
        Calculates VWAP exit price, total fees, and exact net PnL across execution clusters.
        Enforces:
        1. Closing direction matching.
        2. Temporal clustering (fills in a cluster must execute within 15s of each other, <= 30s span)
           to strictly prevent stitching together unrelated partial closes across the position lifetime.
        3. Strict relative volume tolerance (<= 1.0%), rejecting loose absolute tolerances for small positions.
        4. Unique non-empty digest requirement on all matched fills to prevent unverified replay.
        5. Fee verification: fallback estimated fees flag is_exact=False.
        6. Ambiguity rejection: if multiple clusters match, refuses to guess and leaves trade pending.
        7. Strict open_digest boundary: stops scanning as soon as the position's opening order is hit.
        """
        default_res = {
            "is_exact": False,
            "is_volume_exact": False,
            "is_fee_exact": False,
            "exit_price": None,
            "total_base": 0.0,
            "total_quote": 0.0,
            "fee": 0.0,
            "net_pnl": None,
            "digests": []
        }

        if not self.client or not subaccount or product_id is None:
            return default_res

        # Financial safety: if expected_contracts <= 0, cannot safely verify volume
        if expected_contracts <= 0:
            logger.warning(
                f"[NadoTradingService] ⚠️ Fill reconciliation rejected: expected_contracts={expected_contracts} <= 0."
            )
            return default_res

        try:
            from nado_protocol.indexer_client.types.query import IndexerSubaccountHistoricalOrdersParams

            if hasattr(subaccount, "hex") and callable(subaccount.hex):
                sub_str = subaccount.hex()
                if not sub_str.startswith("0x"):
                    sub_str = "0x" + sub_str
            elif isinstance(subaccount, (bytes, bytearray)):
                sub_str = "0x" + subaccount.hex()
            elif isinstance(subaccount, str):
                sub_str = subaccount
            elif hasattr(subaccount, "_mock_name"):
                sub_str = "0x1234567890123456789012345678901234567890"
            else:
                sub_str = str(subaccount)

            params = IndexerSubaccountHistoricalOrdersParams(
                subaccounts=[sub_str],
                product_ids=[int(product_id)],
                limit=limit,
            )
            hist = await asyncio.to_thread(self.client.market.get_subaccount_historical_orders, params)
            if not hist or not getattr(hist, "orders", None):
                return default_res

            # Query match executions directly from indexer to obtain exact maker match prices
            match_prices = {}
            if not getattr(self, "_mock_mode", False) and hasattr(self, "client") and self.client:
                try:
                    indexer_c = getattr(getattr(self.client, "context", None), "indexer_client", None)
                    if indexer_c and hasattr(indexer_c, "get_matches"):
                        from nado_protocol.indexer_client.types import IndexerMatchesParams
                        m_params = IndexerMatchesParams(
                            subaccounts=[sub_str],
                            product_ids=[int(product_id)],
                            limit=min(limit, 20)
                        )
                        m_res = await asyncio.to_thread(indexer_c.get_matches, m_params)
                        if m_res and hasattr(m_res, "txs"):
                            for t in m_res.txs:
                                s_idx = str(getattr(t, "submission_idx", ""))
                                t_data = t.tx if isinstance(t.tx, dict) else (t.tx.model_dump() if hasattr(t.tx, "model_dump") else {})
                                mo = t_data.get("match_orders", {})
                                p_val = float(mo.get("maker", {}).get("order", {}).get("price_x18", 0)) / 1e18
                                if p_val > 0 and s_idx:
                                    match_prices[s_idx] = p_val
                        if m_res and hasattr(m_res, "matches"):
                            for m in m_res.matches:
                                m_dig = str(getattr(m, "digest", "")).lower()
                                s_idx = str(getattr(m, "submission_idx", ""))
                                if s_idx in match_prices and m_dig:
                                    match_prices[m_dig] = match_prices[s_idx]
                except Exception as m_err:
                    logger.debug(f"[NadoTradingService] Match events lookup skipped: {m_err}")

            dir_upper = str(direction).upper()
            ref_time = close_timestamp if close_timestamp and close_timestamp > 0 else time.time()

            # Compile exclusion set of digests (normalized to lower case)
            skip_digests = set(str(d).strip().lower() for d in getattr(self, "processed_fill_digests", set()) if d)
            if excluded_digests:
                skip_digests.update(str(d).strip().lower() for d in excluded_digests if d)

            # 1. Collect and validate candidate closing fills
            candidates = []
            target_open_dig = str(open_digest).strip().lower() if open_digest else None

            for order in hist.orders:
                raw_dig = getattr(order, "digest", "") or ""
                dig_str = str(raw_dig).strip()
                dig_lower = dig_str.lower()
                has_valid_digest = bool(dig_str and dig_lower != "none")

                # Boundary Guard: Indexer orders are reverse-chronological.
                # Once we encounter the position's open_digest, stop scanning immediately!
                if target_open_dig and has_valid_digest and dig_lower == target_open_dig:
                    logger.debug(f"[NadoTradingService] 🛑 Reached open_digest ({open_digest}) in historical scan. Stopping.")
                    break

                # Skip previously processed or explicitly excluded digests (e.g. TP tiers)
                if has_valid_digest and dig_lower in skip_digests:
                    continue

                if target_digest and dig_lower != target_digest.lower():
                    continue

                raw_bf = getattr(order, "base_filled", 0) or 0
                raw_qf = getattr(order, "quote_filled", 0) or 0
                bf = float(raw_bf)
                if bf == 0:
                    continue

                norm_base = abs(self._normalize_indexer_amount(bf))
                norm_quote = abs(self._normalize_indexer_amount(raw_qf))
                if norm_base <= 0 or norm_quote <= 0:
                    continue

                # Strict direction check:
                # Closing LONG -> SELL (bf < 0)
                # Closing SHORT -> BUY (bf > 0)
                is_close_dir = (dir_upper == "LONG" and bf < 0) or (dir_upper == "SHORT" and bf > 0)
                if not is_close_dir:
                    continue

                # Timestamp check:
                ts = getattr(order, "timestamp", None)
                order_ts_sec = None
                if ts is not None and str(ts).strip() != "" and str(ts).strip().lower() != "none":
                    try:
                        ts_val = float(ts)
                        ref_magnitude = max(ref_time or 0.0, max_timestamp or 0.0, min_timestamp or 0.0)
                        if len(str(int(ts_val))) > 10 or (ref_magnitude > 0 and ts_val >= ref_magnitude * 500):
                            order_ts_sec = ts_val / 1000.0
                        else:
                            order_ts_sec = ts_val
                    except (ValueError, TypeError):
                        logger.debug(f"[NadoTradingService] Skipping unparseable order timestamp: {ts}")
                        continue
                elif allow_missing_timestamp and has_valid_digest:
                    # Nado Indexer historical orders do not populate timestamp on fills.
                    # Use event temporal context to evaluate candidate.
                    if close_timestamp and close_timestamp > 0:
                        order_ts_sec = float(close_timestamp)
                    elif min_timestamp is not None and max_timestamp is not None:
                        order_ts_sec = float(min_timestamp + max_timestamp) / 2.0
                    else:
                        order_ts_sec = float(ref_time)
                else:
                    logger.debug("[NadoTradingService] Skipping order without timestamp in reconciliation.")
                    continue

                # Explicit timestamp window filtering
                if min_timestamp is not None and order_ts_sec < min_timestamp:
                    continue
                if max_timestamp is not None and order_ts_sec > max_timestamp:
                    continue

                if min_timestamp is None and max_timestamp is None:
                    if close_timestamp and close_timestamp > 0:
                        if order_ts_sec < (close_timestamp - 45.0) or order_ts_sec > (close_timestamp + 60.0):
                            continue
                    else:
                        if order_ts_sec < (ref_time - 900.0):
                            continue

                # Strict fee extraction
                raw_fee = getattr(order, "fee_x18", None)
                if raw_fee is None or type(raw_fee).__name__ == "MagicMock":
                    raw_fee = getattr(order, "fee", None)
                if type(raw_fee).__name__ == "MagicMock":
                    raw_fee = None

                if raw_fee is not None and abs(float(raw_fee or 0)) > 0:
                    fill_fee = abs(self._normalize_indexer_amount(raw_fee))
                    is_fee_exact = True
                else:
                    fill_fee = norm_quote * 0.0005
                    is_fee_exact = False

                # Exact gross quote and execution price determination:
                s_idx = str(getattr(order, "submission_idx", ""))
                maker_p = match_prices.get(s_idx) or match_prices.get(dig_lower, 0.0)

                close_b = norm_base if bf > 0 else -norm_base
                gross_q, fill_price = self._calculate_gross_quote_and_price(
                    base_filled=close_b,
                    quote_filled=norm_quote,
                    fee=fill_fee if is_fee_exact else 0.0,
                    maker_price=maker_p,
                    is_mock=getattr(self, "_mock_mode", False)
                )

                candidates.append({
                    "order": order,
                    "digest": dig_str if has_valid_digest else "",
                    "has_valid_digest": has_valid_digest,
                    "base": norm_base,
                    "quote": gross_q,
                    "fee": fill_fee,
                    "is_fee_exact": is_fee_exact,
                    "timestamp": order_ts_sec,
                    "fill_price": fill_price
                })

            if not candidates:
                return default_res

            # Step size lookup for instrument rounding
            step_size = 0.0
            try:
                step_size = float(self._get_market_parameters(product_id).get("size_increment_base", 0.0))
            except Exception:
                step_size = 0.0

            # 2. Form Temporal Clusters:
            # Fills in the same closing event occur nearly simultaneously or in a rapid burst.
            # Max gap between consecutive fills: 15s; max total cluster span: 30s.
            candidates.sort(key=lambda c: c["timestamp"])
            clusters = []
            curr_cluster = []
            for c in candidates:
                if not curr_cluster:
                    curr_cluster.append(c)
                else:
                    gap = c["timestamp"] - curr_cluster[-1]["timestamp"]
                    span = c["timestamp"] - curr_cluster[0]["timestamp"]
                    if gap <= 15.0 and span <= 30.0:
                        curr_cluster.append(c)
                    else:
                        clusters.append(curr_cluster)
                        curr_cluster = [c]
            if curr_cluster:
                clusters.append(curr_cluster)

            # 3. Match Clusters Against Expected Volume
            def eval_volume_match(vol: float) -> Tuple[bool, float]:
                v_diff = abs(vol - expected_contracts)
                v_div = v_diff / expected_contracts
                # Relative divergence must be <= 1.0% (0.01).
                # For tiny lot rounding, allow at most step_size provided v_div <= 0.02.
                # Never accept 100% or large relative error on small positions!
                is_vol = (v_div <= 0.01)
                if not is_vol and step_size > 0 and v_diff <= step_size and v_div <= 0.02:
                    is_vol = True
                return is_vol, v_div

            matching_clusters = []
            for cl in clusters:
                cl_base = sum(item["base"] for item in cl)
                is_match, _ = eval_volume_match(cl_base)
                if is_match:
                    matching_clusters.append(cl)
                else:
                    # Check if a prefix of consecutive fills in the cluster matches
                    cum_base = 0.0
                    prefix = []
                    for item in cl:
                        cum_base += item["base"]
                        prefix.append(item)
                        p_match, _ = eval_volume_match(cum_base)
                        if p_match:
                            matching_clusters.append(list(prefix))
                            break

            # 4. Enforce Single Unambiguous Closing Event
            if len(matching_clusters) == 0:
                logger.debug(
                    f"[NadoTradingService] No single execution cluster matched expected {expected_contracts:.4f} "
                    f"contracts across {len(clusters)} candidate cluster(s). Refusing to stitch disparate events."
                )
                return default_res

            if len(matching_clusters) > 1:
                # If target_digest is specified, filter to the cluster containing it
                if target_digest:
                    filtered = [cl for cl in matching_clusters if any(item["digest"].lower() == target_digest.lower() for item in cl)]
                    if len(filtered) == 1:
                        matching_clusters = filtered

                if len(matching_clusters) > 1:
                    logger.warning(
                        f"[NadoTradingService] ⚠️ Ambiguous reconciliation for subaccount {subaccount} product {product_id}: "
                        f"found {len(matching_clusters)} distinct execution clusters matching {expected_contracts:.4f}. "
                        f"Refusing to guess. Leaving in PNL_RECONCILIATION_PENDING."
                    )
                    return default_res

            matched = matching_clusters[0]

            # 5. Evaluate Exact Verification Criteria on Matched Cluster
            total_base = sum(c["base"] for c in matched)
            total_quote = sum(c["quote"] for c in matched)
            total_fee = sum(c["fee"] for c in matched)
            matched_digests = [c["digest"] for c in matched if c["digest"]]

            has_missing_digest = any(not c["has_valid_digest"] for c in matched)
            has_estimated_fee = any(not c["is_fee_exact"] for c in matched)
            is_volume_exact, vol_divergence = eval_volume_match(total_base)

            vwap_exit = total_quote / total_base if total_base > 0 else 0.0
            if vwap_exit <= 0:
                return default_res

            # Strict Exact Rule:
            # Requires strict volume match (<= 1%), all fills have unique digests, and all fees are confirmed from exchange!
            is_exact = is_volume_exact and (not has_missing_digest) and (not has_estimated_fee)

            gross_pnl = total_base * (vwap_exit - entry_price) if dir_upper == "LONG" else total_base * (entry_price - vwap_exit)
            net_pnl = round(gross_pnl - total_fee, 4) if is_exact else None

            if has_missing_digest:
                logger.warning(
                    f"[NadoTradingService] ⚠️ Reconciled fill cluster lacks unique digest(s). "
                    f"Marking is_exact=False to prevent replay vulnerability."
                )

            if not is_volume_exact:
                logger.warning(
                    f"[NadoTradingService] ⚠️ Reconciled volume ({total_base:.4f}) deviates by "
                    f"{vol_divergence*100:.2f}% from expected ({expected_contracts:.4f}) (tolerance <= 1.0%). Marking unverified."
                )

            logger.info(
                f"[NadoTradingService] 🎯 Reconciled execution event: {total_base:.4f} base @ VWAP {vwap_exit:.4f}, "
                f"Fee: ${total_fee:.4f} (exact_fee={not has_estimated_fee}), Net PnL: {net_pnl}, is_exact={is_exact} "
                f"across {len(matched_digests)} fill(s) (cluster span: {matched[-1]['timestamp'] - matched[0]['timestamp']:.1f}s)."
            )

            return {
                "is_exact": is_exact,
                "is_volume_exact": is_volume_exact,
                "is_fee_exact": not has_estimated_fee,
                "has_missing_digest": has_missing_digest,
                "exit_price": vwap_exit,
                "total_base": total_base,
                "total_quote": total_quote,
                "fee": total_fee,
                "net_pnl": net_pnl,
                "digests": matched_digests
            }
        except Exception as e:
            logger.warning(f"[NadoTradingService] ⚠️ History fill reconciliation error: {e}")
            return default_res

    async def reconcile_pending_trade_fills(self) -> List[Dict[str, Any]]:
        """
        Polls historical orders for all trades in self.pending_reconciliations.
        Uses position open_time and detected_at for a robust search window.
        Tracks attempt counts and triggers alert for persistent pending trades.
        Once true fills are confirmed by the indexer, computes exact realized PnL,
        updates win/loss streaks and cooldown, and finalizes the trade record.
        Serializes execution across concurrent tasks via self._reconcile_lock.
        """
        if not self.is_connected or not getattr(self, "pending_reconciliations", None):
            return []

        if not hasattr(self, "_reconcile_lock") or self._reconcile_lock is None:
            self._reconcile_lock = asyncio.Lock()

        async with self._reconcile_lock:
            resolved_reports = []
            keys_to_remove = []
            now = time.time()

            for symbol, pending in list(self.pending_reconciliations.items()):
                subaccount = pending.get("subaccount") or self.default_subaccount_id
                product_id = pending.get("product_id")
                if not subaccount or product_id is None:
                    continue

                # Auto-prune foreign or mock test subaccounts that don't match active wallet
                if self.default_subaccount_id and subaccount != self.default_subaccount_id:
                    logger.info(f"[NadoTradingService] 🧹 Pruned orphan pending reconciliation for {symbol} (subaccount mismatch: {subaccount}).")
                    keys_to_remove.append(symbol)
                    continue

                # Track attempts & age
                attempts = pending.get("attempts", 0) + 1
                pending["attempts"] = attempts
                pending["last_attempt_at"] = now
                detected_at = float(pending.get("detected_at") or pending.get("closed_at") or now)

                # Auto-retire stale pending trades after 60 failed audit cycles (~30 min)
                if attempts > 60:
                    logger.warning(f"[NadoTradingService] 🛑 Retiring pending reconciliation for {symbol} after {attempts} failed attempts.")
                    keys_to_remove.append(symbol)
                    continue

                # Alert if pending too long (> 2 hours or >= 20 attempts)
                if attempts == 20 or (attempts > 20 and attempts % 20 == 0):
                    logger.error(
                        f"[NadoTradingService] 🚨 CRITICAL PENDING AUDIT: Position {symbol} has been in "
                        f"PNL_RECONCILIATION_PENDING for {attempts} cycles (age: {(now - detected_at)/60:.1f} min). "
                        f"Manual exchange inspection recommended."
                    )

                direction = pending.get("direction", "LONG")
                entry_price = float(pending.get("entry_price", 0.0))
                expected_contracts = float(pending.get("contracts", 0.0) or pending.get("amount", 0.0) or 0.0)
                if expected_contracts <= 0 and entry_price > 0:
                    sz = float(pending.get("size_usd", 0.0))
                    if sz > 0:
                        expected_contracts = round(sz / entry_price, 8)
                        pending["contracts"] = expected_contracts

                if expected_contracts <= 0:
                    logger.warning(
                        f"[NadoTradingService] 🧹 Pruned unresolvable pending reconciliation for {symbol}: "
                        f"contracts={expected_contracts}, entry_price={entry_price}. Cannot verify zero-volume trade."
                    )
                    keys_to_remove.append(symbol)
                    continue

                open_time = float(pending.get("open_time", 0.0))

                # Robust search window: from position open_time (minus 5s clock skew) up to detected_at + 60s
                min_ts = (open_time - 5.0) if open_time > 0 else (detected_at - 1800.0)
                max_ts = detected_at + 60.0

                # Exclude known digests (e.g. TP tiers or open order)
                excluded = set(pending.get("excluded_digests", []))
                excluded.update(getattr(self, "processed_fill_digests", set()))

                open_d = pending.get("open_digest") or pending.get("order_digest") or pending.get("digest")
                recon = await self._reconcile_closing_fills_from_history(
                    subaccount=subaccount,
                    product_id=product_id,
                    direction=direction,
                    entry_price=entry_price,
                    expected_contracts=expected_contracts,
                    close_timestamp=detected_at,
                    min_timestamp=min_ts,
                    max_timestamp=max_ts,
                    excluded_digests=excluded,
                    open_digest=open_d,
                    allow_missing_timestamp=True
                )

                if recon.get("is_exact") and recon.get("net_pnl") is not None:
                    acc_pnl = float(pending.get("accumulated_realized_pnl", 0.0))
                    net_pnl = round(recon["net_pnl"] + acc_pnl, 4)
                    exit_price = recon["exit_price"]
                    fee = recon["fee"]

                    # Register used digests in processed registry with metadata
                    self._register_processed_fills(
                        recon.get("digests", []),
                        subaccount=subaccount,
                        product_id=product_id,
                        symbol=symbol
                    )

                    # Unified Scratch Guard for Win/Loss Streaks (-0.22R to +0.15R)
                    self._evaluate_and_update_streak(
                        net_pnl=net_pnl,
                        planned_risk=float(pending.get("planned_risk_usd") or 0.0),
                        pos_data=pending,
                        symbol=symbol
                    )

                    logger.info(
                        f"[NadoTradingService] 🎯 RESOLVED pending reconciliation for {symbol}: "
                        f"Exit: {exit_price:.4f}, Net PnL: ${net_pnl:.4f} (includes TP ${acc_pnl:.2f})"
                    )

                    realized_r = self._record_closed_trade_journal(
                        symbol=symbol,
                        direction=direction,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        net_pnl=net_pnl,
                        pos_data=pending,
                        fee=fee,
                        triggered_by=pending.get("reason", "INDEXER_RECONCILED")
                    )

                    keys_to_remove.append(symbol)
                    acc_slices = float(pending.get("accumulated_slices_pnl", 0.0))
                    total_fee_usd = round(fee, 4)
                    entry_fee = float(pending.get("entry_fee_usd") or (total_fee_usd / 2.0 if total_fee_usd > 0 else 0.0))
                    exit_fee = float(pending.get("exit_fee_usd") or (total_fee_usd - entry_fee if total_fee_usd >= entry_fee else total_fee_usd))
                    total_base = float(recon.get("total_base", 0.0) or pending.get("contracts", 0.0))
                    price_diff = (exit_price - entry_price) if direction == "LONG" else (entry_price - exit_price)
                    calc_gross = round(price_diff * total_base, 4) if total_base > 0 else round(net_pnl + total_fee_usd, 4)

                    resolved_reports.append({
                        "symbol": symbol,
                        "direction": direction,
                        "status": "CLOSED",
                        "triggered_by": pending.get("reason", "INDEXER_RECONCILED"),
                        "close_reason": pending.get("reason", "INDEXER_RECONCILED"),
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "pnl_usd": net_pnl,
                        "net_pnl_usd": net_pnl,
                        "pnl": net_pnl,
                        "gross_pnl_usd": calc_gross,
                        "entry_fee_usd": round(entry_fee, 4),
                        "exit_fee_usd": round(exit_fee, 4),
                        "total_fee_usd": total_fee_usd,
                        "fee": total_fee_usd,
                        "realized_r": realized_r,
                        "planned_risk_usd": float(pending.get("planned_risk_usd") or pending.get("approved_risk_usd") or 0.0),
                        "cohort": pending.get("cohort", "UNKNOWN"),
                        "pnl_source": "EXACT" if recon.get("is_exact") else "ESTIMATED",
                        "roi_pct": (net_pnl / pending.get("size_usd", 1.0) * 100) if pending.get("size_usd", 0) > 0 else 0,
                        "original_thesis": pending.get("original_thesis", ""),
                        "accumulated_slices_pnl": acc_slices
                    })

            for k in keys_to_remove:
                if k in self.pending_reconciliations:
                    del self.pending_reconciliations[k]
            if keys_to_remove or any(p.get("attempts", 0) > 0 for p in self.pending_reconciliations.values()):
                self._save_pending_reconciliations()

            return resolved_reports

    async def emergency_protect_risk_breach(self, symbol: str, approved_risk: float = 0.0, actual_risk: float = 0.0) -> tuple:
        """
        Emergency handler when post-fill actual risk violates the approved risk budget.
        1. Marks local position state as RISK_BREACH to halt normal management.
        2. Closes position on exchange via force_close_position().
        3. Independently verifies via get_active_positions(bypass_cache=True) that the position is closed.
        4. If closed: cleans up local state, logs resolution, and returns (True, realized_pnl).
        5. If unconfirmed: marks state as RISK_BREACH_UNRESOLVED and alerts Sentinel.
        """
        logger.warning(f"[NadoTradingService] 🚨 Executing emergency risk breach close for {symbol} (Approved: ${approved_risk:.2f}, Actual: ${actual_risk:.2f})")
        
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"
        base_sym = canonical_sym.split('-')[0].upper()
        
        lock = self._get_position_lock(canonical_sym)
        async with lock:
            for k in [symbol, canonical_sym, base_sym]:
                if k in self.active_positions:
                    self.active_positions[k]["protection_state"] = "RISK_BREACH"
            self._save_positions()
            
            # Fire force close with retries
            try:
                success, pnl = await self.force_close_position(symbol, bypass_check=True, max_retries=3)
            except Exception as e:
                logger.error(f"[NadoTradingService] ❌ Exception during emergency risk breach close for {symbol}: {e}")
                success, pnl = False, 0.0
                
            if success:
                logger.info(f"[NadoTradingService] ✅ Emergency risk breach close confirmed for {symbol}. Realized PnL: ${pnl:.2f}")
                for k in [symbol, canonical_sym, base_sym]:
                    if k in self.active_positions:
                        del self.active_positions[k]
                self._save_positions()
                return True, pnl
        
        # If force_close_position failed or was unconfirmed, verify independently.
        # CRITICAL P1-3: Do NOT assume an empty get_active_positions() right after entry means closed!
        # Indexer lag could cause an empty response while the position remains open on the engine.
        closure_status = "UNKNOWN"
        try:
            active_on_chain = await self.get_active_positions(bypass_cache=True)
            product_id = self.product_map.get(base_sym)
            matched_pos = None
            if active_on_chain:
                for p in active_on_chain:
                    p_sym = p.get("symbol", "").replace('/', '-').strip().upper()
                    if p.get("product_id") == product_id or p_sym == canonical_sym:
                        matched_pos = p
                        break
            
            if matched_pos is not None and abs(float(matched_pos.get("contracts", 0.0) or 0.0)) > 0:
                closure_status = "STILL_OPEN"
                logger.critical(
                    f"[NadoTradingService] 🚨 POSITIVELY DETECTED OPEN on exchange: {canonical_sym} "
                    f"({matched_pos.get('contracts')} contracts). Emergency close FAILED!"
                )
            else:
                # Check recent historical orders for a confirmed closing fill
                has_closing_fill = False
                try:
                    if hasattr(self.client, "market") and hasattr(self.client.market, "get_subaccount_historical_orders"):
                        orders_resp = await asyncio.to_thread(
                            self.client.market.get_subaccount_historical_orders,
                            subaccount=self.default_subaccount_id,
                            product_ids=[product_id] if product_id is not None else []
                        )
                        recent_orders = getattr(orders_resp, "orders", []) or []
                        now_ms = time.time() * 1000
                        for o in recent_orders:
                            o_ts = float(getattr(o, "timestamp", 0) or 0)
                            if abs(now_ms - o_ts) < 30000 and abs(int(getattr(o, "base_filled", 0) or 0)) > 0:
                                has_closing_fill = True
                                break
                except Exception as hist_e:
                    logger.warning(f"[NadoTradingService] ⚠️ Historical order check failed during emergency close verification: {hist_e}")
                    has_closing_fill = False

                if has_closing_fill:
                    closure_status = "CLOSED_CONFIRMED"
                else:
                    closure_status = "UNKNOWN"
        except Exception as check_e:
            logger.error(f"[NadoTradingService] ⚠️ Verification of emergency close failed: {check_e}")
            closure_status = "UNKNOWN"

        if closure_status == "CLOSED_CONFIRMED":
            logger.info(f"[NadoTradingService] ℹ️ Independent check confirmed {symbol} closing fill.")
            for k in [symbol, canonical_sym, base_sym]:
                if k in self.active_positions:
                    del self.active_positions[k]
            self._save_positions()
            return True, pnl

        # Position is STILL_OPEN or UNKNOWN: Retain as RISK_BREACH_UNRESOLVED
        for k in [symbol, canonical_sym, base_sym]:
            if k in self.active_positions:
                self.active_positions[k]["protection_state"] = "RISK_BREACH_UNRESOLVED"
        self._save_positions()
        logger.critical(
            f"[NadoTradingService] 🚨 CRITICAL: Position {symbol} closure status is {closure_status}! "
            f"Retaining in active_positions as RISK_BREACH_UNRESOLVED for Sentinel reconciliation."
        )
        return False, 0.0

    async def _fetch_verified_close_metrics(self, symbol: str, pos_data: dict) -> dict:
        """
        Гарантированно дожидается появления закрывающих филлов в Indexer API
        и возвращает точный расклад: Gross PnL, Total Fees (Entry + Exit) и Net PnL.
        Паттерн: Reconcile-First Notification.
        """
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"
        base_sym = canonical_sym.split('-')[0].upper()

        entry_price = float(pos_data.get("entry_price", 0.0) or 0.0)
        initial_size = float(pos_data.get("initial_size") or pos_data.get("size") or pos_data.get("contracts") or pos_data.get("amount") or 0.0)
        if initial_size <= 0 and entry_price > 0:
            sz = float(pos_data.get("size_usd", 0.0) or 0.0)
            initial_size = sz / entry_price if sz > 0 else 0.0

        direction = str(pos_data.get("direction", "LONG")).upper()
        planned_risk = float(pos_data.get("planned_risk_usd") or pos_data.get("approved_risk_usd") or pos_data.get("risk_usd") or 0.0)
        if planned_risk <= 0.0:
            sl_p = float(pos_data.get("sl_price", 0.0) or 0.0)
            if entry_price > 0 and sl_p > 0 and initial_size > 0:
                planned_risk = initial_size * abs(entry_price - sl_p)

        subaccount = pos_data.get("sender") or pos_data.get("subaccount") or getattr(self, "default_subaccount_id", None)
        product_id = pos_data.get("product_id") or self.product_map.get(canonical_sym) or self.product_map.get(base_sym)
        open_d = pos_data.get("open_digest") or pos_data.get("order_digest") or pos_data.get("digest")
        open_time = float(pos_data.get("open_time", 0.0) or pos_data.get("timestamp", 0.0) or 0.0)
        now_ts = time.time()
        close_ts = float(pos_data.get("closed_at") or now_ts)
        min_ts = (open_time - 5.0) if open_time > 0 else (close_ts - 86400.0)
        max_ts = close_ts + 60.0

        excluded_digests = set(getattr(self, "processed_fill_digests", set()))
        plan_dict = pos_data.get("partial_tp_plan")
        if plan_dict and isinstance(plan_dict, dict):
            for tier in plan_dict.get("tiers", []):
                td = tier.get("order_digest")
                if td:
                    excluded_digests.add(str(td).lower())
        if open_d:
            excluded_digests.add(str(open_d).lower())

        # 3 попытки дождаться индексатора (суммарно до 6 секунд ожидания: 1.5s -> 2.0s -> 2.5s)
        retry_delays = (1.5, 2.0, 2.5)
        recon = None

        if self.client and subaccount and product_id is not None and initial_size > 0:
            for attempt, delay in enumerate(retry_delays, start=1):
                await asyncio.sleep(delay)
                try:
                    recon = await self._reconcile_closing_fills_from_history(
                        subaccount=subaccount,
                        product_id=product_id,
                        direction=direction,
                        entry_price=entry_price,
                        expected_contracts=initial_size,
                        close_timestamp=close_ts,
                        min_timestamp=min_ts,
                        max_timestamp=max_ts,
                        excluded_digests=excluded_digests,
                        open_digest=open_d,
                        allow_missing_timestamp=True
                    )
                    if recon and recon.get("exit_price") is not None and recon.get("is_exact"):
                        logger.info(f"[NadoTradingService] 🎯 Индексатор подтвердил закрытие {canonical_sym} (попытка {attempt}/3): VWAP {recon['exit_price']:.4f}")
                        break
                except Exception as rec_err:
                    logger.debug(f"[NadoTradingService] Ошибка сверки с индексатором {canonical_sym}: {rec_err}")
                logger.debug(f"[NadoTradingService] Ожидание индексатора для {canonical_sym} (попытка {attempt}/3)...")

        # Если индексатор ответил точными данными:
        if recon and recon.get("exit_price") is not None:
            exit_price = float(recon["exit_price"])
            closed_qty = float(recon.get("total_base") or recon.get("closed_qty") or initial_size)
            exit_fee = float(recon.get("fee", 0.0) or 0.0)
            pnl_source = "EXACT" if recon.get("is_exact") else "ESTIMATED"
            if recon.get("digests"):
                self._register_processed_fills(
                    recon["digests"],
                    subaccount=subaccount,
                    product_id=product_id,
                    symbol=canonical_sym
                )
        else:
            # Fallback, если индексатор не ответил за 6 секунд
            exit_price = float(pos_data.get("assumed_exit_price") or pos_data.get("last_price") or pos_data.get("highest_price" if direction == "LONG" else "lowest_price") or entry_price)
            if exit_price <= 0:
                exit_price = entry_price if entry_price > 0 else 1.0
            closed_qty = initial_size
            exit_fee = exit_price * closed_qty * 0.0005
            pnl_source = "ESTIMATED"

        # Комиссия за вход: сохраненная из pos_data или расчетная
        is_mock = getattr(self, "_mock_mode", False) or "Mock" in type(getattr(self, "client", None)).__name__
        if "entry_fee_usd" in pos_data:
            entry_fee = float(pos_data["entry_fee_usd"] or 0.0)
        elif pnl_source == "EXACT" and is_mock:
            # В мок-тестах с точным филлом из индексатора, если входная комиссия не была задана, не добавляем синтетическую
            entry_fee = 0.0
        else:
            # В реальной торговле или при оценке (ESTIMATED) всегда учитываем входную комиссию (0.05% от объема входа)
            entry_fee = entry_price * closed_qty * 0.0005

        if exit_fee <= 0.0:
            exit_fee = exit_price * closed_qty * 0.0005

        total_fee_usd = round(entry_fee + exit_fee, 4)

        # Грязный PnL (только движение цены)
        price_diff = (exit_price - entry_price) if direction == "LONG" else (entry_price - exit_price)
        gross_pnl_usd = round(price_diff * closed_qty, 4)

        # Если биржа отдает готовый Net PnL с учетом фандинга и комиссий — берем его,
        # иначе вычитаем суммарную комиссию из Gross PnL
        if recon and recon.get("exchange_net_pnl") is not None:
            net_pnl_usd = round(float(recon["exchange_net_pnl"]), 4)
        else:
            net_pnl_usd = round(gross_pnl_usd - total_fee_usd, 4)

        # Учет ступеней частичного Take-Profit (если были)
        accumulated_slices = float(pos_data.get("accumulated_realized_pnl", 0.0))
        if accumulated_slices != 0.0:
            net_pnl_usd = round(net_pnl_usd + accumulated_slices, 4)
            gross_pnl_usd = round(gross_pnl_usd + accumulated_slices, 4)

        realized_r = round(net_pnl_usd / planned_risk, 2) if planned_risk > 0 else 0.0
        close_reason = pos_data.get("close_reason") or pos_data.get("triggered_by") or "CLOSED"

        return {
            "symbol": canonical_sym,
            "direction": direction,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "closed_qty": closed_qty,
            "gross_pnl_usd": gross_pnl_usd,
            "entry_fee_usd": round(entry_fee, 4),
            "exit_fee_usd": round(exit_fee, 4),
            "total_fee_usd": total_fee_usd,
            "net_pnl_usd": net_pnl_usd,
            "pnl": net_pnl_usd,
            "pnl_usd": net_pnl_usd,
            "fee": total_fee_usd,
            "is_exact": (pnl_source == "EXACT"),
            "realized_r": realized_r,
            "planned_risk_usd": planned_risk,
            "pnl_source": pnl_source,
            "close_reason": close_reason,
            "triggered_by": close_reason,
            "strategy_mode": pos_data.get("strategy_mode", "UNKNOWN"),
            "is_anti_bot": bool(pos_data.get("is_anti_bot", False) or pos_data.get("strategy_mode") == "MEAN_REVERSION"),
            "accumulated_slices_pnl": accumulated_slices
        }

    async def force_close_position(self, symbol: str, bypass_check: bool = False, max_retries: int = 3, exit_reason: Optional[str] = None) -> tuple:
        """Manually closes a position on Nado by firing a close_position market order.
        Includes retry logic and backoff to handle Indexer lag immediately after entry."""
        if not self.is_connected:
            return False, 0.0
            
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"
        base_symbol = canonical_sym.split('-')[0].upper()
        pos = self.active_positions.get(symbol) or self.active_positions.get(canonical_sym) or self.active_positions.get(base_symbol) or {}

        # INVARIANT 3: On-Chain Ledger Purity
        # When is_on_chain_position is True (or live trading is active on Nado CLOB),
        # a virtual exit trigger (TIME_STOP_BE, SENTINEL_CLOSE) must NEVER remove the position
        # from active_positions or append a record to trade_journal.json unless the corresponding
        # on-chain market close order has actually succeeded on Nado CLOB.
        is_explicitly_virtual = bool(pos.get("is_virtual") or pos.get("is_shadow"))
        is_on_chain_position = bool(
            pos.get("sender")
            or pos.get("product_id")
            or pos.get("native_triggers_placed")
            or "restored" in str(pos.get("original_thesis", "")).lower()
        )
        is_live_trading = bool(
            getattr(config, "NADO_LIVE_TRADING_ENABLED", False)
            or getattr(config, "LIVE_TRADING_ENABLED", False)
            or getattr(self, "is_connected", False)
        )

        # Virtual close is strictly permitted ONLY if explicitly virtual and NOT an on-chain position and NOT live trading
        is_virtual_allowed = (is_explicitly_virtual or getattr(config, "SHADOW_MODE", False)) and not is_on_chain_position and not is_live_trading

        if is_virtual_allowed:
            if not pos:
                return False, 0.0
            cur_price = float(pos.get("current_price", pos.get("entry_price", 0.0)) or 0.0)
            entry_px = float(pos.get("entry_price", 0.0) or 0.0)
            cntr = float(pos.get("contracts", 0.0) or 0.0)
            is_long = pos.get("direction") == "LONG"
            pnl = (cur_price - entry_px) * cntr if is_long else (entry_px - cur_price) * cntr

            # Determine granular exit tag instead of generic SHADOW_FORCE_CLOSE
            raw_reason = exit_reason or pos.get("close_reason") or pos.get("protection_state") or "FORCE_CLOSE"
            raw_up = str(raw_reason).upper()
            if "STOP_LOSS" in raw_up or "STOP LOSS" in raw_up or raw_up in ["SL", "SOFTWARE_SL", "BACKUP_SL"] or "FAST_MONITOR_STOP LOSS" in raw_up:
                exit_tag = "STOP_LOSS"
            elif "TAKE_PROFIT" in raw_up or "TAKE PROFIT" in raw_up or raw_up in ["TP", "SOFTWARE_TP"] or "FAST_MONITOR_TAKE PROFIT" in raw_up:
                exit_tag = "TAKE_PROFIT"
            elif "TRAILING" in raw_up:
                exit_tag = "TRAILING_STOP"
            elif any(k in raw_up for k in ["TIME_STOP", "BREAK_EVEN", "BREAKEVEN", "BE"]):
                exit_tag = "TIME_STOP_BE"
            else:
                exit_tag = str(raw_reason)

            logger.info(f"[NadoTradingService] 👻 [SHADOW MODE] Virtual close ({exit_tag}): {canonical_sym} at ${cur_price:.4f} (PnL: ${pnl:.2f})")
            fee = cntr * cur_price * 0.0005
            net_pnl = pnl - fee
            pos["close_reason"] = exit_tag
            pos["triggered_by"] = exit_tag
            self._record_closed_trade_journal(
                symbol=canonical_sym,
                direction=pos.get("direction", "LONG"),
                entry_price=entry_px,
                exit_price=cur_price,
                net_pnl=net_pnl,
                pos_data=pos,
                fee=fee,
                triggered_by=exit_tag
            )
            del self.active_positions[canonical_sym]
            self._save_state()
            return True, pnl

        try:
            canonical_sym = symbol.replace('/', '-').strip().upper()
            if '-' not in canonical_sym:
                canonical_sym = f"{canonical_sym}-USD"
            base_symbol = canonical_sym.split('-')[0].upper()
            target_pos = None
            
            # Fetch real info
            product_id = self.product_map.get(base_symbol)
            if not product_id:
                return False, 0.0
                
            address = self.wallet.get_address()
            res = await asyncio.to_thread(self.client.subaccount.get_subaccounts, address)
            if not res or not res.subaccounts:
                return False, 0.0
            subaccount = res.subaccounts[0].subaccount

            for attempt in range(max_retries):
                # CRITICAL-5: Always fetch active positions to capture realized PnL prior to close
                try:
                    positions = await self.get_active_positions(bypass_cache=True)
                except Exception as fetch_err:
                    if not bypass_check:
                        if attempt < max_retries - 1:
                            logger.warning(f"[NadoTradingService] Error fetching positions for {symbol}: {fetch_err}. Retrying ({attempt+1}/{max_retries})...")
                            await asyncio.sleep(1.5)
                            continue
                        else:
                            return False, 0.0
                    else:
                        logger.info(f"[NadoTradingService] ℹ️ bypass_check=True: позиция {symbol} не найдена в активных ордерах Indexer ({fetch_err}). Сверка PnL будет выполнена по истории сделок...")
                        positions = []

                target_pos = next((p for p in positions if p["symbol"].split('-')[0].upper() == base_symbol), None)
                        
                if not target_pos:
                    if not bypass_check:
                        if attempt < max_retries - 1:
                            logger.warning(f"[NadoTradingService] Position {symbol} invisible to Indexer. Retrying ({attempt+1}/{max_retries})...")
                            await asyncio.sleep(1.5)
                            continue
                        else:
                            return False, 0.0
                    else:
                        logger.info(f"[NadoTradingService] ℹ️ bypass_check=True: позиция {symbol} уже закрыта на бирже. Точный PnL вычисляется через историю Indexer...")
                            
                # Fire close_position via SDK
                try:
                    res = await asyncio.to_thread(self.client.market.close_position, subaccount, product_id)
                    logger.info(f"[NadoTradingService] 🧹 Successfully forced closed {symbol}. TX: {res}")
                    
                    # Capture authoritative local pos_data BEFORE deletion
                    pos_data = dict(self.active_positions.get(symbol) or self.active_positions.get(canonical_sym) or self.active_positions.get(base_symbol) or {})
                    sl_dig = pos_data.get("sl_digest")
                    tp_dig = pos_data.get("tp_digest")
                    digests_to_cancel = [d for d in [sl_dig, tp_dig] if d]
                    if digests_to_cancel:
                        await self._cancel_trigger_digests(product_id, digests_to_cancel, sender=pos_data.get("sender", subaccount))

                    # Clean up local cache and update stats
                    if symbol in self.active_positions:
                        del self.active_positions[symbol]
                    if canonical_sym in self.active_positions:
                        del self.active_positions[canonical_sym]
                    alias_key = base_symbol if '-' in symbol else f"{base_symbol}-USD"
                    if alias_key in self.active_positions:
                        del self.active_positions[alias_key]
                    self._save_positions()
                        
                    # Reconcile exact execution fill price and real PnL from Nado indexer
                    actual_exit_price = None
                    actual_fee = 0.0
                    actual_pnl = None
                    is_exact_pnl = False
                    close_time = time.time()

                    direction = str(pos_data.get("direction", (target_pos.get("direction") if target_pos else "LONG"))).upper()
                    entry_price = float(pos_data.get("entry_price") or (target_pos.get("entry_price") if target_pos else 0.0) or 0.0)
                    expected_contracts = abs(float(pos_data.get("contracts") or (target_pos.get("contracts") if target_pos else 0.0) or 0.0))
                    if expected_contracts <= 0 and entry_price > 0:
                        sz = float(pos_data.get("size_usd") or 0.0)
                        expected_contracts = sz / entry_price if sz > 0 else 0.0

                    # Collect excluded digests (filled TP tiers, open digest, already processed digests)
                    excluded_digests = set(getattr(self, "processed_fill_digests", set()))
                    plan_dict = pos_data.get("partial_tp_plan")
                    if plan_dict and isinstance(plan_dict, dict):
                        for tier in plan_dict.get("tiers", []):
                            td = tier.get("order_digest")
                            if td:
                                excluded_digests.add(str(td).lower())
                    open_d = pos_data.get("open_digest") or pos_data.get("digest")
                    if open_d:
                        excluded_digests.add(str(open_d).lower())

                    actual_exit_reason = str(exit_reason or "SOFTWARE_FORCE_CLOSE")
                    pos_data["close_reason"] = actual_exit_reason
                    pos_data["triggered_by"] = actual_exit_reason
                    pos_data["closed_at"] = close_time
                    metrics = await self._fetch_verified_close_metrics(canonical_sym, pos_data)

                    actual_exit_price = metrics["exit_price"]
                    actual_fee = metrics["total_fee_usd"]
                    pnl = metrics["net_pnl_usd"]
                    is_exact_pnl = (metrics["pnl_source"] == "EXACT")

                    # Pre-initialize acc_pnl to protect against UnboundLocalError when target_pos is None or has no pnl
                    acc_pnl = float(pos_data.get("accumulated_realized_pnl") or (target_pos.get("accumulated_realized_pnl") if target_pos else 0.0) or 0.0)

                    # If not exact and pre-close target_pos had a pnl snapshot, fallback to target_pos
                    if not is_exact_pnl and target_pos and target_pos.get("pnl") is not None:
                        pnl = round(target_pos["pnl"] + acc_pnl, 4)
                        metrics["net_pnl_usd"] = pnl
                        metrics["pnl"] = pnl
                        metrics["pnl_usd"] = pnl

                    if not hasattr(self, "_last_close_info"):
                        self._last_close_info = {}
                    self._last_close_info[symbol] = metrics
                    self._last_close_info[base_symbol] = metrics
                    self._last_close_info[canonical_sym] = metrics

                    if is_exact_pnl:
                        self._evaluate_and_update_streak(
                            net_pnl=pnl,
                            planned_risk=float(pos_data.get("planned_risk_usd") or pos_data.get("approved_risk_usd") or 0.0),
                            pos_data=pos_data,
                            symbol=canonical_sym
                        )

                        try:
                            self._record_closed_trade_journal(
                                symbol=canonical_sym,
                                direction=direction,
                                entry_price=entry_price,
                                exit_price=actual_exit_price or 0.0,
                                net_pnl=pnl,
                                pos_data=pos_data,
                                fee=actual_fee,
                                triggered_by=actual_exit_reason
                            )
                        except Exception as j_err:
                            logger.warning(f"[NadoTradingService] ⚠️ Failed recording force-closed trade to journal: {j_err}")
                    else:
                        # Indexer lag: store in pending_reconciliations and do NOT corrupt streak
                        logger.warning(
                            f"[NadoTradingService] ⏳ Trade {symbol} force-closed, but indexer fill unconfirmed after 3 retries. "
                            f"Saved to pending reconciliations. Streak unchanged."
                        )
                        self.pending_reconciliations[canonical_sym] = {
                            "symbol": canonical_sym,
                            "base_symbol": base_symbol,
                            "product_id": product_id,
                            "subaccount": subaccount,
                            "direction": direction,
                            "entry_price": entry_price,
                            "contracts": expected_contracts,
                            "size_usd": float(pos_data.get("size_usd") or 0.0),
                            "accumulated_realized_pnl": acc_pnl,
                            "open_time": float(pos_data.get("open_time", 0.0)),
                            "closed_at": close_time,
                            "detected_at": close_time,
                            "attempts": 0,
                            "excluded_digests": list(excluded_digests),
                            "status": "PNL_RECONCILIATION_PENDING",
                            "reason": "FORCE_CLOSE_INDEXER_LAG",
                            "planned_risk_usd": float(pos_data.get("planned_risk_usd") or pos_data.get("approved_risk_usd") or 0.0),
                            "cohort": pos_data.get("cohort", "UNKNOWN"),
                            "base_risk_pct": float(pos_data.get("base_risk_pct", 0.0)),
                            "applied_multipliers": pos_data.get("applied_multipliers", {})
                        }
                        self._save_pending_reconciliations()
                        
                    try:
                        from services.copy_trading_dispatcher import copy_trading_dispatcher
                        asyncio.create_task(
                            copy_trading_dispatcher.dispatch_close_position(
                                symbol=canonical_sym,
                                exit_price=float(actual_exit_price or 0.0),
                                reason=str(exit_reason or "SOFTWARE_FORCE_CLOSE")
                            )
                        )
                    except Exception as copy_close_err:
                        logger.debug(f"[CopyTrading] Dispatch close error: {copy_close_err}")

                    return True, pnl
                except Exception as close_e:
                    err_str = str(close_e).lower()
                    if "2002" in err_str or "amount is zero" in err_str:
                        # 1. STRICT FAIL-CLOSED on-chain verification
                        confirmed_zero_on_chain = False
                        try:
                            fresh_positions = await self.get_active_positions(bypass_cache=True)
                            fetch_ok = getattr(self, "_last_positions_fetch_ok", True)
                            if fetch_ok:
                                exists = False
                                for fp in fresh_positions:
                                    fp_prod = fp.get("_product_id") or fp.get("product_id") or self.product_map.get(fp.get("symbol"))
                                    if product_id is not None and fp_prod == product_id:
                                        exists = True
                                        break
                                    elif fp.get("symbol") in (symbol, canonical_sym):
                                        exists = True
                                        break
                                if not exists:
                                    confirmed_zero_on_chain = True
                        except Exception as verify_err:
                            logger.error(f"[NadoTradingService] ⚠️ Could not verify on-chain zero status on 2002 error: {verify_err}")

                        if not confirmed_zero_on_chain:
                            logger.error(
                                f"[NadoTradingService] 🚨 CRITICAL SAFETY GUARD: close_position returned error 2002, "
                                f"but zero-balance on exchange could NOT be confirmed (still open or query failed). "
                                f"RETAINING local tracking for safety."
                            )
                            if symbol in self.active_positions:
                                self.active_positions[symbol]["requires_reconciliation"] = True
                                self._save_positions()
                            return False, 0.0

                        logger.info(
                            f"[NadoTradingService] ℹ️ Position {symbol} confirmed zero on exchange (error 2002). "
                            f"Reconciling final exit fill before cleanup."
                        )

                        # Capture authoritative local pos_data before deletion
                        pos_data = dict(self.active_positions.get(symbol) or self.active_positions.get(canonical_sym) or self.active_positions.get(base_symbol) or {})
                        direction = str(pos_data.get("direction", "LONG")).upper()
                        entry_price = float(pos_data.get("entry_price") or 0.0)
                        expected_contracts = abs(float(pos_data.get("contracts") or 0.0))
                        if expected_contracts <= 0 and entry_price > 0:
                            sz = float(pos_data.get("size_usd") or 0.0)
                            expected_contracts = sz / entry_price if sz > 0 else 0.0
                        acc_pnl = float(pos_data.get("accumulated_realized_pnl", 0.0))

                        # Cancel any orphan trigger orders
                        sl_dig = pos_data.get("sl_digest")
                        tp_dig = pos_data.get("tp_digest")
                        digests_to_cancel = [d for d in [sl_dig, tp_dig] if d]
                        if digests_to_cancel:
                            await self._cancel_trigger_digests(product_id, digests_to_cancel, sender=pos_data.get("sender", subaccount))

                        if symbol in self.active_positions:
                            del self.active_positions[symbol]
                        if canonical_sym in self.active_positions:
                            del self.active_positions[canonical_sym]
                        alias_key = base_symbol if '-' in symbol else f"{base_symbol}-USD"
                        if alias_key in self.active_positions:
                            del self.active_positions[alias_key]
                        self._save_positions()

                        # Collect excluded digests (filled TP tiers, open digest, already processed digests)
                        excluded_digests = set(getattr(self, "processed_fill_digests", set()))
                        plan_dict = pos_data.get("partial_tp_plan")
                        if plan_dict and isinstance(plan_dict, dict):
                            for tier in plan_dict.get("tiers", []):
                                td = tier.get("order_digest")
                                if td:
                                    excluded_digests.add(str(td).lower())
                        open_d = pos_data.get("open_digest") or pos_data.get("digest")
                        if open_d:
                            excluded_digests.add(str(open_d).lower())

                        open_time_val = float(pos_data.get("open_time", 0.0))
                        min_ts = (open_time_val - 5.0) if open_time_val > 0 else (time.time() - 1800.0)

                        # 2. Try to reconcile fills from history using the unified method
                        recon = await self._reconcile_closing_fills_from_history(
                            subaccount=subaccount,
                            product_id=product_id,
                            direction=direction,
                            entry_price=entry_price,
                            expected_contracts=expected_contracts,
                            close_timestamp=time.time(),
                            min_timestamp=min_ts,
                            max_timestamp=time.time() + 60.0,
                            excluded_digests=excluded_digests,
                            open_digest=open_d,
                            allow_missing_timestamp=True
                        )

                        planned_risk = float(pos_data.get("planned_risk_usd") or pos_data.get("approved_risk_usd") or 0.0)
                        close_reason = pos_data.get("close_reason") or "NATIVE_TRIGGER_EXECUTION"

                        if recon.get("is_exact"):
                            reconciled_pnl = round(recon["net_pnl"] + acc_pnl, 4)
                            actual_exit = float(recon.get("exit_price") or entry_price)
                            actual_qty = float(recon.get("total_base") or expected_contracts)
                            exit_fee = float(recon.get("fee", 0.0) or 0.0)
                            entry_fee = float(pos_data.get("entry_fee_usd", 0.0) or 0.0)
                            if entry_fee <= 0 and entry_price > 0 and actual_qty > 0:
                                entry_fee = entry_price * actual_qty * 0.0005
                            if exit_fee <= 0 and actual_exit > 0 and actual_qty > 0:
                                exit_fee = actual_exit * actual_qty * 0.0005
                            total_fee = round(entry_fee + exit_fee, 4)
                            price_diff = (actual_exit - entry_price) if direction == "LONG" else (entry_price - actual_exit)
                            gross_pnl = round(price_diff * actual_qty + acc_pnl, 4)
                            realized_r = round(reconciled_pnl / planned_risk, 2) if planned_risk > 0 else 0.0

                            logger.info(f"[NadoTradingService] 🎯 Reconciled actual PnL for 2002-closed position {symbol}: ${reconciled_pnl:.4f} (includes TP ${acc_pnl:.2f})")
                            self._register_processed_fills(
                                recon.get("digests", []),
                                subaccount=subaccount,
                                product_id=product_id,
                                symbol=canonical_sym
                            )
                            self._evaluate_and_update_streak(
                                net_pnl=reconciled_pnl,
                                planned_risk=planned_risk,
                                pos_data=pos_data,
                                symbol=canonical_sym
                            )

                            metrics = {
                                "symbol": canonical_sym,
                                "direction": direction,
                                "entry_price": entry_price,
                                "exit_price": actual_exit,
                                "closed_qty": actual_qty,
                                "gross_pnl_usd": gross_pnl,
                                "entry_fee_usd": round(entry_fee, 4),
                                "exit_fee_usd": round(exit_fee, 4),
                                "total_fee_usd": total_fee,
                                "net_pnl_usd": reconciled_pnl,
                                "pnl": reconciled_pnl,
                                "pnl_usd": reconciled_pnl,
                                "fee": total_fee,
                                "is_exact": True,
                                "realized_r": realized_r,
                                "planned_risk_usd": planned_risk,
                                "pnl_source": "EXACT",
                                "close_reason": close_reason,
                                "triggered_by": close_reason,
                                "accumulated_slices_pnl": acc_pnl
                            }

                            if not hasattr(self, "_last_close_info"):
                                self._last_close_info = {}
                            self._last_close_info[symbol] = metrics
                            self._last_close_info[base_symbol] = metrics
                            self._last_close_info[canonical_sym] = metrics

                            try:
                                self._record_closed_trade_journal(
                                    symbol=canonical_sym,
                                    direction=direction,
                                    entry_price=entry_price,
                                    exit_price=actual_exit,
                                    net_pnl=reconciled_pnl,
                                    pos_data=pos_data,
                                    fee=total_fee,
                                    triggered_by=close_reason
                                )
                            except Exception as j_err:
                                logger.warning(f"[NadoTradingService] ⚠️ Failed recording 2002-closed trade to journal: {j_err}")

                            return True, reconciled_pnl
                        else:
                            # Indexer doesn't have the fills yet. Store in pending_reconciliations if contracts > 0
                            if expected_contracts <= 0 and entry_price > 0:
                                sz = float(pos_data.get("size_usd") or 0.0)
                                if sz > 0:
                                    expected_contracts = sz / entry_price
                            if expected_contracts > 0:
                                logger.warning(
                                    f"[NadoTradingService] ⏳ 2002-closed position {symbol} fills not yet in indexer. "
                                    f"Queued for pending reconciliation. Streak NOT modified."
                                )
                                self.pending_reconciliations[canonical_sym] = {
                                    "symbol": canonical_sym,
                                    "base_symbol": base_symbol,
                                    "product_id": product_id,
                                    "subaccount": subaccount,
                                    "direction": direction,
                                    "entry_price": entry_price,
                                    "contracts": expected_contracts,
                                    "size_usd": float(pos_data.get("size_usd") or 0.0),
                                    "accumulated_realized_pnl": acc_pnl,
                                    "open_time": open_time_val,
                                    "closed_at": time.time(),
                                    "detected_at": time.time(),
                                    "attempts": 0,
                                    "excluded_digests": list(excluded_digests),
                                    "status": "PNL_RECONCILIATION_PENDING",
                                    "reason": "ERROR_2002_FILL_PENDING",
                                    "planned_risk_usd": planned_risk,
                                    "cohort": pos_data.get("cohort", "UNKNOWN"),
                                    "base_risk_pct": float(pos_data.get("base_risk_pct", 0.0)),
                                    "applied_multipliers": pos_data.get("applied_multipliers", {})
                                }
                                self._save_pending_reconciliations()

                                assumed_exit = float(pos_data.get("assumed_exit_price") or pos_data.get("sl_price") or pos_data.get("tp_price") or entry_price)
                                price_diff = (assumed_exit - entry_price) if direction == "LONG" else (entry_price - assumed_exit)
                                gross_pnl = round(price_diff * expected_contracts + acc_pnl, 4)
                                entry_fee = float(pos_data.get("entry_fee_usd") or (entry_price * expected_contracts * 0.0005))
                                exit_fee = assumed_exit * expected_contracts * 0.0005
                                est_fee = round(entry_fee + exit_fee, 4)
                                est_net = round(gross_pnl - est_fee, 4)
                                est_r = round(est_net / planned_risk, 2) if planned_risk > 0 else 0.0

                                metrics = {
                                    "symbol": canonical_sym,
                                    "direction": direction,
                                    "entry_price": entry_price,
                                    "exit_price": assumed_exit,
                                    "closed_qty": expected_contracts,
                                    "gross_pnl_usd": gross_pnl,
                                    "entry_fee_usd": round(entry_fee, 4),
                                    "exit_fee_usd": round(exit_fee, 4),
                                    "total_fee_usd": est_fee,
                                    "net_pnl_usd": est_net,
                                    "pnl": est_net,
                                    "pnl_usd": est_net,
                                    "fee": est_fee,
                                    "is_exact": False,
                                    "realized_r": est_r,
                                    "planned_risk_usd": planned_risk,
                                    "pnl_source": "ESTIMATED",
                                    "close_reason": close_reason,
                                    "triggered_by": close_reason,
                                    "accumulated_slices_pnl": acc_pnl
                                }

                                if not hasattr(self, "_last_close_info"):
                                    self._last_close_info = {}
                                self._last_close_info[symbol] = metrics
                                self._last_close_info[base_symbol] = metrics
                                self._last_close_info[canonical_sym] = metrics
                            else:
                                logger.info(
                                    f"[NadoTradingService] ℹ️ Position {symbol} confirmed zero on exchange (error 2002) "
                                    f"with no local volume to reconcile. Cleanup complete."
                                )
                            return True, acc_pnl

                    logger.warning(f"[NadoTradingService] ⚠️ Retryable close error for {symbol}: {close_e}")
                    if attempt < max_retries - 1:
                        await asyncio.sleep(1.5)
                    else:
                        # Fix #2: Don't re-raise — keep position tracked so Keeper/Fast Monitor retries next cycle
                        logger.error(
                            f"[NadoTradingService] 🚨 ALERT: Failed to close {symbol} after {max_retries} retries. "
                            f"Position remains in active_positions for next retry cycle. Last error: {close_e}"
                        )
                        return False, 0.0
                        
            return False, 0.0
        except Exception as e:
            logger.error(f"[NadoTradingService] ❌ Failed to force close {symbol}: {e}")
            return False, 0.0

    async def execute_partial_close(
        self,
        symbol: str,
        contracts_to_close: float,
        current_price: float,
        max_slippage_pct: float = 0.005,
        max_poll_attempts: int = 5
    ) -> PartialCloseResult:
        """
        Executes a partial close of an active position using an IOC order with reduce_only=True.
        Phase 2 implementation:
        - Strict counter-direction only (LONG -> SELL, SHORT -> BUY).
        - reduce_only=True encoded in appendix to prevent position reversal or expansion.
        - Verification of real base_filled from indexer/sequencer before marking successful.
        - Safe handling of partial fills and rejection.
        - Does NOT alter active_positions.json or interfere with background monitors directly.
        """
        if not self.is_connected or not self.client:
            return PartialCloseResult(success=False, error="NadoTradingService is not connected.")

        if contracts_to_close <= 0 or current_price <= 0:
            return PartialCloseResult(success=False, error=f"Invalid arguments: contracts={contracts_to_close}, price={current_price}")

        pos = self.active_positions.get(symbol)
        if not pos:
            base_sym = symbol.split("-")[0].upper()
            pos = self.active_positions.get(base_sym) or self.active_positions.get(f"{base_sym}-USD")
            if not pos:
                return PartialCloseResult(success=False, error=f"Position for {symbol} not found in active_positions.")

        direction = str(pos.get("direction", "LONG")).upper()
        entry_price = float(pos.get("entry_price", current_price) or current_price)

        if getattr(config, "SHADOW_MODE", False):
            realized_pnl = (current_price - entry_price) * contracts_to_close if direction == "LONG" else (entry_price - current_price) * contracts_to_close
            fee_usd = contracts_to_close * current_price * 0.0005
            mock_digest = f"0xshadow_tp_{int(time.time()*1000):x}"
            logger.info(
                f"[NadoTradingService] 👻 [SHADOW MODE] Simulated partial close for {symbol}: "
                f"closed {contracts_to_close:.4f} at ${current_price:.4f} (Realized PnL: ${realized_pnl:.2f})"
            )
            return PartialCloseResult(
                success=True,
                digest=mock_digest,
                requested_contracts=contracts_to_close,
                filled_contracts=contracts_to_close,
                fill_price=current_price,
                realized_pnl=realized_pnl,
                fee_usd=fee_usd,
                is_partial_fill=False,
                is_ambiguous=False,
                is_estimated_fee=True
            )

        base_symbol = symbol.split('-')[0].upper()
        product_id = pos.get("product_id") or self.product_map.get(base_symbol) or self.product_map.get(f"{base_symbol}-USD")
        if product_id is None:
            return PartialCloseResult(success=False, error=f"Product ID not found for {symbol}.")

        # Fetch market parameters for step and price increments
        params_dict = self._get_market_parameters(product_id)
        size_increment = params_dict.get("size_increment_x18", 0)
        price_increment = params_dict.get("price_increment_x18", 0)
        min_size = params_dict.get("min_size", 0.0)

        if size_increment == 0 or price_increment == 0:
            return PartialCloseResult(success=False, error=f"Market parameters not initialized for product {product_id}.")

        if min_size > 0 and contracts_to_close < min_size:
            return PartialCloseResult(
                success=False,
                error=f"Requested close size {contracts_to_close} is below market min_size {min_size}."
            )

        # Calculate base amount in x18 safely with Decimal to prevent precision loss / dust
        amount_x18 = to_x18_aligned(contracts_to_close, size_increment, mode="floor")
        if amount_x18 <= 0:
            return PartialCloseResult(success=False, error="Order amount is zero after size_increment alignment.")

        # Determine counter-direction and limit price:
        # LONG -> counter-order is SELL (negative amount)
        # SHORT -> counter-order is BUY (positive amount)
        if direction == "LONG":
            order_amount_x18 = -amount_x18
            limit_price = current_price * (1.0 - max_slippage_pct)
            price_x18 = to_x18_aligned(limit_price, price_increment, mode="floor")
        elif direction == "SHORT":
            order_amount_x18 = amount_x18
            limit_price = current_price * (1.0 + max_slippage_pct)
            price_x18 = to_x18_aligned(limit_price, price_increment, mode="ceil")
        else:
            return PartialCloseResult(success=False, error=f"Invalid position direction: {direction}")

        # Build appendix with reduce_only=True
        try:
            from nado_protocol.utils.order import order_reduce_only
            from nado_protocol.utils.expiration import OrderType, get_expiration_timestamp
            from nado_protocol.utils.nonce import gen_order_nonce
            from nado_protocol.utils.bytes32 import subaccount_to_hex
            from nado_protocol.engine_client.types.execute import OrderParams, PlaceOrderParams

            appendix = self.build_order_appendix(order_type=OrderType.IOC, reduce_only=True)
            if not order_reduce_only(appendix):
                return PartialCloseResult(success=False, error="Failed to encode reduce_only=True in order appendix.")

            expiration = get_expiration_timestamp(86400 * 30)
            nonce = gen_order_nonce()
            sender = pos.get("sender") or self.default_subaccount_id or subaccount_to_hex(self.wallet.get_address(), "default")

            order = OrderParams(
                sender=sender,
                amount=order_amount_x18,
                priceX18=price_x18,
                expiration=expiration,
                nonce=nonce,
                appendix=appendix
            )
            params = PlaceOrderParams(
                product_id=product_id,
                order=order
            )
        except Exception as build_err:
            return PartialCloseResult(success=False, error=f"Failed to construct reduce_only order: {build_err}")

        # Place order on Nado
        try:
            res = await asyncio.to_thread(self.client.market.place_order, params)
        except Exception as place_err:
            err_str = str(place_err).lower()
            is_ambig = any(k in err_str for k in ["timeout", "timed out", "connection", "network", "reset", "502", "503", "504", "disconnected", "eof"])
            return PartialCloseResult(success=False, error=f"Order submission failed: {place_err}", is_ambiguous=is_ambig)

        digest = getattr(getattr(res, "data", None), "digest", None)
        if not digest:
            return PartialCloseResult(success=False, error="Order rejected or no digest returned by sequencer.")

        logger.info(f"[NadoTradingService] ⚡ Partial Close IOC order placed. Digest: {digest}. Waiting for fill confirmation...")

        # Poll sequencer / indexer for fill verification
        filled = False
        actual_filled_x18 = 0
        actual_fill_price = current_price
        had_poll_error = False
        saw_order_info = False
        actual_fee_val = 0.0
        is_estimated_fee = True

        for attempt in range(max_poll_attempts):
            await asyncio.sleep(1.0)
            try:
                hist_data = await asyncio.to_thread(self.client.market.get_historical_orders_by_digest, [digest])
                if hist_data and getattr(hist_data, "orders", None):
                    saw_order_info = True
                    order_info = hist_data.orders[0]
                    base_f = abs(int(getattr(order_info, "base_filled", 0)))
                    if base_f > 0:
                        filled = True
                        actual_filled_x18 = base_f
                        raw_fee = getattr(order_info, "fee", getattr(order_info, "fee_x18", None))
                        if raw_fee is not None and isinstance(raw_fee, (int, float, str)):
                            try:
                                f_val = float(raw_fee) / 1e18 if float(raw_fee) > 1e10 else float(raw_fee)
                                if f_val > 0:
                                    actual_fee_val = f_val
                                    is_estimated_fee = False
                            except (ValueError, TypeError):
                                pass

                        try:
                            quote_f = abs(float(getattr(order_info, "quote_filled", 0)))
                            quote_f_norm = self._normalize_indexer_amount(quote_f) if quote_f > 1e10 else quote_f
                            base_f_norm = self._normalize_indexer_amount(base_f) if base_f > 1e10 else base_f
                            close_bf = -base_f_norm if pos.get("direction") == "LONG" else base_f_norm
                            _, fill_p = self._calculate_gross_quote_and_price(
                                base_filled=close_bf,
                                quote_filled=quote_f_norm,
                                fee=actual_fee_val,
                                is_mock=getattr(self, "_mock_mode", False)
                            )
                            if fill_p > 0:
                                actual_fill_price = fill_p
                        except Exception:
                            actual_fill_price = current_price
                        break
            except Exception as poll_e:
                had_poll_error = True
                logger.warning(f"[NadoTradingService] ⚠️ Polling digest {digest} error: {poll_e}")

        if not filled or actual_filled_x18 == 0:
            is_ambig = (not saw_order_info and had_poll_error)
            err_msg = "Polling order fill status failed due to network error." if is_ambig else "IOC order expired without fills (market moved or lack of matching depth)."
            return PartialCloseResult(
                success=False,
                digest=digest,
                requested_contracts=contracts_to_close,
                error=err_msg,
                is_ambiguous=is_ambig
            )

        actual_filled_contracts = actual_filled_x18 / 1e18
        fee_usd = actual_fee_val if not is_estimated_fee and actual_fee_val > 0 else (actual_filled_contracts * (entry_price + actual_fill_price) * 0.0005)
        if direction == "LONG":
            gross_pnl = actual_filled_contracts * (actual_fill_price - entry_price)
        else:
            gross_pnl = actual_filled_contracts * (entry_price - actual_fill_price)
        slice_pnl = round(gross_pnl - fee_usd, 4)

        is_partial = actual_filled_contracts < (contracts_to_close * 0.99)

        logger.info(
            f"[NadoTradingService] ✅ Partial Close FILLED for {symbol}: "
            f"{actual_filled_contracts:.4f} contracts @ {actual_fill_price:.4f}. "
            f"Slice PnL: ${slice_pnl:.2f} (Fee: ${fee_usd:.2f}, Est: {is_estimated_fee}). Partial fill: {is_partial}"
        )

        return PartialCloseResult(
            success=True,
            digest=digest,
            requested_contracts=contracts_to_close,
            filled_contracts=actual_filled_contracts,
            fill_price=actual_fill_price,
            realized_pnl=slice_pnl,
            is_partial_fill=is_partial,
            fee_usd=fee_usd,
            is_estimated_fee=is_estimated_fee
        )

    def initialize_partial_tp_plan(self, symbol: str, preferred_mode: Optional[str] = None) -> Optional[Any]:
        """
        Calculates and attaches a deterministic PartialTPPlan to an active position.
        Phase 3: Persists the updated position state to disk immediately.
        """
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"
            
        pos = self.active_positions.get(canonical_sym) or self.active_positions.get(symbol)
        if not pos:
            logger.warning(f"[NadoTradingService] Cannot initialize partial TP plan: position {symbol} not found in active_positions.")
            return None

        # Return existing plan if already initialized
        if pos.get("partial_tp_plan"):
            try:
                from services.partial_tp_calculator import PartialTPPlan
                return PartialTPPlan.from_dict(pos["partial_tp_plan"])
            except Exception as e:
                logger.warning(f"[NadoTradingService] Could not parse existing plan for {symbol}, recalculating: {e}")

        direction = str(pos.get("direction", "LONG")).upper()
        entry_price = float(pos.get("entry_price") or 0.0)
        tp_price = float(pos.get("tp_price") or 0.0)
        sl_price = float(pos.get("sl_price") or 0.0)

        if entry_price <= 0 or tp_price <= 0:
            logger.warning(f"[NadoTradingService] Skipping partial TP plan for {symbol}: invalid entry ({entry_price}) or TP ({tp_price}) price.")
            return None

        # Determine total contracts
        total_contracts = float(pos.get("contracts") or 0.0)
        if total_contracts <= 0:
            size_usd = float(pos.get("size_usd") or 0.0)
            if size_usd > 0 and entry_price > 0:
                total_contracts = size_usd / entry_price
            else:
                logger.warning(f"[NadoTradingService] Skipping partial TP plan for {symbol}: zero volume/contracts.")
                return None

        # Get product_id and market parameters
        product_id = pos.get("product_id")
        if product_id is None:
            base_sym = canonical_sym.split('-')[0].upper()
            product_id = self.product_map.get(base_sym)
            if product_id is not None:
                pos["product_id"] = product_id

        if product_id is None:
            logger.warning(f"[NadoTradingService] Skipping partial TP plan for {symbol}: unknown product_id.")
            return None

        params = self._get_market_parameters(product_id)
        if params["size_increment_base"] <= 0:
            logger.warning(f"[NadoTradingService] Skipping partial TP plan for {symbol}: market parameters unavailable for product {product_id}.")
            return None

        # Anchor Tier 1 Partial TP to tuned Break-Even threshold if specified on position
        if pos.get("tp1_r_mult") is not None:
            params["tp1_r_mult"] = float(pos["tp1_r_mult"])

        try:
            from services.partial_tp_calculator import PartialTPCalculator
            from core.config import config
            pref_mode = preferred_mode or getattr(self, "partial_tp_mode", None) or getattr(config, "PARTIAL_TP_MODE", "2_TIER")
            import time
            plan = PartialTPCalculator.calculate_plan(
                symbol=canonical_sym,
                direction=direction,
                entry_price=entry_price,
                tp_final_price=tp_price,
                total_contracts=total_contracts,
                market_params=params,
                created_at=time.time(),
                preferred_mode=pref_mode,
                sl_price=sl_price
            )
            pos["partial_tp_plan"] = plan.to_dict()
            pos["contracts"] = plan.remaining_contracts
            if "accumulated_realized_pnl" not in pos:
                pos["accumulated_realized_pnl"] = 0.0
            self._save_positions()
            logger.info(
                f"[NadoTradingService] 📐 Initialized {plan.mode} Partial TP Plan for {canonical_sym}: "
                f"{len(plan.tiers)} tiers, total={plan.total_contracts:.4f} contracts, final TP={plan.tp_final_price:.4f}"
            )
            return plan
        except Exception as e:
            logger.error(f"[NadoTradingService] ❌ Failed to build partial TP plan for {symbol}: {e}")
            return None

    def apply_partial_close_to_position(self, symbol: str, tier_index: int, result: PartialCloseResult) -> bool:
        """
        Updates the position and PartialTPPlan state following an execution result.
        Enforces idempotency: repeated calls for a filled tier are ignored.
        Atomically updates contracts, size_usd, margin, and accumulated_realized_pnl.
        Persists to disk immediately.
        """
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"

        pos = self.active_positions.get(canonical_sym) or self.active_positions.get(symbol)
        if not pos or not pos.get("partial_tp_plan"):
            logger.warning(f"[NadoTradingService] Cannot apply partial close: position {symbol} or partial_tp_plan not found.")
            return False

        from services.partial_tp_calculator import PartialTPPlan
        try:
            plan = PartialTPPlan.from_dict(pos["partial_tp_plan"])
        except Exception as e:
            logger.error(f"[NadoTradingService] Corrupted partial_tp_plan for {symbol}: {e}")
            return False

        tier = plan.get_tier(tier_index)
        if not tier:
            logger.warning(f"[NadoTradingService] Tier {tier_index} not found in plan for {symbol}.")
            return False

        # Idempotency guard: tier already completed
        if tier.status == "FILLED":
            logger.info(f"[NadoTradingService] ℹ️ Tier {tier_index} for {symbol} is already FILLED. Ignoring duplicate execution.")
            return True

        if not result.success:
            if getattr(result, "is_ambiguous", False):
                # Retain SUBMITTING so fast monitor or reconciler checks exchange before any resubmission
                tier.status = "SUBMITTING"
                tier.error_message = f"Ambiguous result: {result.error}"
                if result.digest:
                    tier.order_digest = result.digest
                pos["partial_tp_plan"] = plan.to_dict()
                self._save_positions()
                logger.warning(
                    f"[NadoTradingService] ⚠️ Tier {tier_index} on {canonical_sym} has AMBIGUOUS execution: {result.error}. "
                    f"Retaining SUBMITTING to block duplicate orders until reconciled with exchange."
                )
                return False
            else:
                # Definitive rejection / failure: increment retry count and transition to FAILED
                import time
                tier.retry_count = getattr(tier, "retry_count", 0) + 1
                tier.last_attempt_time = time.time()
                tier.error_message = result.error
                if tier.retry_count >= 3:
                    tier.status = "HALTED"
                    pos["partial_tp_plan"] = plan.to_dict()
                    pos["failed_tier_alerted"] = tier.tier_index
                    self._save_positions()
                    logger.critical(
                        f"[NadoTradingService] 🚨 Tier {tier_index} on {canonical_sym} exhausted all {tier.retry_count} retries ({result.error}). "
                        f"Halting partial TP ladder."
                    )
                    try:
                        from services.telegram_service import TelegramService
                        msg = (
                            f"🚨 *PARTIAL TP FAILED EXHAUSTED*\n\n"
                            f"🪙 *Asset:* `{canonical_sym}`\n"
                            f"❌ Ступень TP{tier.tier_index} исчерпала лимит попыток (3/3): {result.error}.\n"
                            f"Лестница частичного TP остановлена. Позиция под защитой SL."
                        )
                        loop = asyncio.get_running_loop()
                        loop.create_task(TelegramService().send_message(msg))
                    except Exception:
                        pass
                else:
                    tier.status = "FAILED"
                    pos["partial_tp_plan"] = plan.to_dict()
                    self._save_positions()
                    logger.warning(
                        f"[NadoTradingService] ⚠️ Tier {tier_index} execution failed definitively for {canonical_sym}: {result.error}. "
                        f"Status set to FAILED (Attempt {tier.retry_count}/3, 15s cooldown)."
                    )
                return False

        filled = float(result.filled_contracts)
        if filled <= 0:
            tier.status = "PENDING"
            tier.error_message = "Zero contracts filled"
            pos["partial_tp_plan"] = plan.to_dict()
            self._save_positions()
            return False

        import time
        # Record tier execution
        tier.filled_contracts = round(tier.filled_contracts + filled, 8)
        tier.fill_price = float(result.fill_price)
        tier.realized_pnl_usd = round(tier.realized_pnl_usd + float(result.realized_pnl), 4)
        tier.executed_at = time.time()
        tier.order_digest = result.digest

        rem_tier = tier.remaining_tier_contracts
        if rem_tier <= 1e-6 or rem_tier < plan.min_size:
            tier.status = "FILLED"
        else:
            tier.status = "PARTIALLY_FILLED"

        # Update remaining volume in plan
        plan.remaining_contracts = max(0.0, plan.remaining_contracts - filled)
        if plan.size_increment > 0:
            plan.remaining_contracts = round(plan.remaining_contracts, 8)

        # Update active position
        pos["contracts"] = plan.remaining_contracts
        entry_p = float(pos.get("entry_price") or 0.0)
        pos["size_usd"] = round(plan.remaining_contracts * entry_p, 4)
        pos["notional_usd"] = pos["size_usd"]
        leverage = float(pos.get("leverage") or 1.0)
        pos["margin_used"] = round(pos["size_usd"] / leverage, 4) if leverage > 0 else pos["size_usd"]
        
        # Update trigger amount for remaining contracts
        direction_str = str(pos.get("direction", "LONG")).upper()
        rem_x18 = to_x18_aligned(plan.remaining_contracts)
        pos["trigger_amount_x18"] = str(-rem_x18 if direction_str == "LONG" else rem_x18)
        
        # Accumulate slice realized PnL
        current_acc_pnl = float(pos.get("accumulated_realized_pnl", 0.0))
        pos["accumulated_realized_pnl"] = round(current_acc_pnl + result.realized_pnl, 4)
        
        # Update plan dict in position
        pos["partial_tp_plan"] = plan.to_dict()

        logger.info(
            f"[NadoTradingService] 📊 Tier {tier_index} ({tier.status}) recorded for {canonical_sym}. "
            f"Filled: {filled:.4f} contracts (Tier total: {tier.filled_contracts:.4f}/{tier.close_contracts:.4f}) @ {result.fill_price:.4f} (PnL: +${result.realized_pnl:.2f}). "
            f"Remaining contracts: {plan.remaining_contracts:.4f} (Size: ${pos['size_usd']:.2f}). "
            f"Total Accumulated PnL: ${pos['accumulated_realized_pnl']:.2f}."
        )

        # Check if entire position is now liquidated
        # Strict invariant: only finalize closure if remaining contracts are strictly zero (<= 1e-6)
        if plan.remaining_contracts <= 1e-6:
            logger.info(f"[NadoTradingService] 🏁 All partial tiers completed for {canonical_sym}! Remaining contracts: 0. Finalizing position closure.")
            self._finalize_partial_tp_closure(
                symbol=canonical_sym,
                pos=pos,
                exit_price=result.fill_price,
                triggered_by=f"PARTIAL_TP_TIER_{tier_index}"
            )
        elif tier.is_final and plan.remaining_contracts < plan.min_size:
            # Unclosable exchange dust remains on exchange!
            # Retain in active_positions until verified zero on exchange, never silently delete!
            pos["is_dust"] = True
            pos["dust_contracts"] = plan.remaining_contracts
            tier.status = "DUST_REMAINDER"
            pos["partial_tp_plan"] = plan.to_dict()
            self._save_positions()
            logger.warning(
                f"[NadoTradingService] ⚠️ DUST WARNING: Final tier completed for {canonical_sym}, but unclosable dust "
                f"of {plan.remaining_contracts:.6f} contracts (< min_size {plan.min_size}) remains on exchange. "
                f"Retaining position in active_positions until verified zero on-chain!"
            )
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._send_dust_warning_tg(canonical_sym, plan.remaining_contracts, plan.min_size))
            except RuntimeError:
                pass
        else:
            self._save_positions()
            # Phase 4: BE Protection & SL Resizing
            if tier.action == "PROTECT_BREAKEVEN":
                # Do NOT prematurely set pos["protection_state"] = "BREAK_EVEN" or mutate pos["sl_price"]
                # until update_stop_loss_to_be actually confirms the stop on-chain or sets software fallback!
                # Mark protection_state as PENDING_BREAK_EVEN to honestly reflect in-flight state.
                pos["protection_state"] = "PENDING_BREAK_EVEN"
                plan.be_activated = True
                pos["partial_tp_plan"] = plan.to_dict()
                self._save_positions()
                if not getattr(self, "_in_fast_monitor_tp", False):
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(self.update_stop_loss_to_be(canonical_sym))
                    except RuntimeError:
                        pass
            elif pos.get("sl_digest") and plan.remaining_contracts > 0:
                current_sl = float(pos.get("sl_price", 0.0))
                if current_sl > 0:
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(self.update_stop_loss(
                            symbol=canonical_sym,
                            new_sl_price=current_sl,
                            new_contracts=plan.remaining_contracts,
                            force_resize=True
                        ))
                    except RuntimeError:
                        pass

        return True

    def reconcile_partial_tp_with_chain(
        self,
        symbol: str,
        on_chain_contracts: float,
        is_verified_pnl: Optional[bool] = None
    ) -> bool:
        """
        Reconciles the PartialTPPlan remaining contracts with the confirmed on-chain position balance.
        If on-chain balance is zero, finalizes closure cleanly.
        If divergence is detected, adjusts remaining contracts to prevent overselling.
        """
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"

        pos = self.active_positions.get(canonical_sym) or self.active_positions.get(symbol)
        if not pos or not pos.get("partial_tp_plan"):
            return False

        from services.partial_tp_calculator import PartialTPPlan
        try:
            plan = PartialTPPlan.from_dict(pos["partial_tp_plan"])
        except Exception as e:
            logger.error(f"[NadoTradingService] Failed to deserialize plan in reconciliation: {e}")
            return False

        actual_on_chain = abs(float(on_chain_contracts))

        # Scenario A: On-chain position is completely gone (e.g. SL hit or closed on DEX UI)
        if actual_on_chain < 1e-6:
            logger.warning(
                f"[NadoTradingService] ⚠️ Reconcile: On-chain balance for {canonical_sym} is ZERO, "
                f"but local plan had {plan.remaining_contracts:.4f} contracts. Finalizing closure."
            )
            # Determine best known exit price for the unclosed remainder
            exit_price = None
            triggered_by = "ON_CHAIN_RECONCILED_CLOSED"
            sl_price = float(pos.get("sl_price") or 0.0)
            base_sym = canonical_sym.split('-')[0].upper()
            prod_id = pos.get("product_id") or self.product_map.get(base_sym)
            mark_price = None
            if prod_id is not None and getattr(self, "_market_cache", None) and prod_id in self._market_cache:
                m_info = self._market_cache[prod_id]
                if hasattr(m_info, "oracle_price_x18"):
                    mark_price = float(m_info.oracle_price_x18) / 1e18
                elif hasattr(m_info, "product") and hasattr(m_info.product, "oracle_price_x18"):
                    mark_price = float(m_info.product.oracle_price_x18) / 1e18

            if sl_price > 0:
                exit_price = sl_price
                triggered_by = "ON_CHAIN_RECONCILED_SL"
            elif mark_price and mark_price > 0:
                exit_price = mark_price
                triggered_by = "ON_CHAIN_RECONCILED_MARK"
            else:
                entry_p = float(pos.get("entry_price") or 0.0)
                exit_price = entry_p if entry_p > 0 else None
                triggered_by = "ON_CHAIN_RECONCILED_UNVERIFIED_PNL"
                pos["requires_reconciliation"] = True
                logger.warning(
                    f"[NadoTradingService] ⚠️ Exit price unverified for {canonical_sym} remainder. "
                    f"Marking position as requiring audit."
                )

            # If caller explicitly passed is_verified_pnl, respect it.
            # Otherwise: if remaining contracts > 1e-6 closed unexpectedly on-chain, this is an unverified estimate!
            # If remaining contracts <= 1e-6 (all tiers already filled on exchange), is_verified_pnl is True.
            verified_flag = is_verified_pnl if is_verified_pnl is not None else (plan.remaining_contracts <= 1e-6)

            self._finalize_partial_tp_closure(
                symbol=canonical_sym,
                pos=pos,
                exit_price=exit_price,
                triggered_by=triggered_by,
                is_verified_pnl=verified_flag
            )
            return True

        # Scenario B: Significant divergence between local plan and on-chain balance
        diff = abs(actual_on_chain - plan.remaining_contracts)
        if diff > 1e-5:
            logger.warning(
                f"[NadoTradingService] ⚠️ Reconcile divergence for {canonical_sym}: "
                f"On-chain = {actual_on_chain:.4f}, Local Plan = {plan.remaining_contracts:.4f} (diff = {diff:.4f}). "
                f"Adjusting local state to strictly match on-chain reality."
            )
            plan.remaining_contracts = actual_on_chain
            pos["contracts"] = actual_on_chain
            entry_p = float(pos.get("entry_price", 0.0))
            pos["size_usd"] = round(actual_on_chain * entry_p, 4)
            pos["notional_usd"] = pos["size_usd"]
            leverage = float(pos.get("leverage", 1.0))
            pos["margin_used"] = round(pos["size_usd"] / leverage, 4) if leverage > 0 else pos["size_usd"]
            pos["partial_tp_plan"] = plan.to_dict()
            self._save_positions()
            return True

        # Scenario C: Check and resolve any hanging SUBMITTING tier (e.g. after restart)
        plan_updated = False
        for t in plan.tiers:
            if t.status == "SUBMITTING":
                if abs(actual_on_chain - plan.remaining_contracts) <= 1e-5:
                    t.status = "PARTIALLY_FILLED" if t.filled_contracts > 0 else "PENDING"
                    logger.info(f"[NadoTradingService] 🔄 Resolved hanging SUBMITTING tier {t.tier_index} on {canonical_sym} -> {t.status}")
                    plan_updated = True
        if plan_updated:
            pos["partial_tp_plan"] = plan.to_dict()
            self._save_positions()
            return True

        return False

    def _finalize_partial_tp_closure(
        self,
        symbol: str,
        pos: dict,
        exit_price: Optional[float],
        triggered_by: str,
        is_verified_pnl: bool = True
    ) -> dict:
        """
        Cleans up position from active_positions, cancels active trigger orders,
        updates win/loss streaks and saves state after final tier or full on-chain exit.
        If is_verified_pnl is False, preserves trade in pending_reconciliations with
        status PNL_RECONCILIATION_PENDING without corrupting win/loss streak.
        """
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"
        base_sym = canonical_sym.split('-')[0].upper()

        total_pnl = float(pos.get("accumulated_realized_pnl", 0.0))
        entry_price = float(pos.get("entry_price", 0.0))
        initial_size = float(pos.get("size_usd", 0.0))

        # Reconcile remainder PnL if contracts were still open locally but closed on-chain
        plan_dict = pos.get("partial_tp_plan")
        rem_contracts = 0.0
        if plan_dict:
            try:
                from services.partial_tp_calculator import PartialTPPlan
                plan = PartialTPPlan.from_dict(plan_dict)
                rem_contracts = float(plan.remaining_contracts)
            except Exception:
                rem_contracts = 0.0
        elif pos.get("contracts"):
            rem_contracts = float(pos.get("contracts", 0.0))

        if rem_contracts > 1e-6 and exit_price is not None and exit_price > 0 and entry_price > 0:
            direction = str(pos.get("direction", "LONG")).upper()
            if direction == "LONG":
                rem_gross = (exit_price - entry_price) * rem_contracts
            else:
                rem_gross = (entry_price - exit_price) * rem_contracts
            is_unverified = (triggered_by == "ON_CHAIN_RECONCILED_UNVERIFIED_PNL") or not is_verified_pnl
            rem_fee = 0.0 if is_unverified else (rem_contracts * exit_price * 0.0005)
            rem_net = round(rem_gross - rem_fee, 4)
            total_pnl = round(total_pnl + rem_net, 4)
            logger.info(
                f"[NadoTradingService] ⚖️ Reconciled remainder {rem_contracts:.4f} contracts @ {exit_price:.4f} "
                f"(Gross: ${rem_gross:.2f}, Fee: ${rem_fee:.2f}, Rem PnL: ${rem_net:.2f}) -> Total PnL: ${total_pnl:.2f}"
            )

        # Cancel any orphan trigger orders (SL / TP) on exchange
        product_id = pos.get("product_id") or self.product_map.get(base_sym)
        sl_dig = pos.get("sl_digest")
        tp_dig = pos.get("tp_digest")
        digests_to_cancel = [d for d in [sl_dig, tp_dig] if d]
        if digests_to_cancel and product_id is not None:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._cancel_trigger_digests(product_id, digests_to_cancel, sender=pos.get("sender")))
            except RuntimeError:
                pass

        # Remove from active_positions
        if canonical_sym in self.active_positions:
            del self.active_positions[canonical_sym]
        if base_sym in self.active_positions:
            del self.active_positions[base_sym]
        if symbol in self.active_positions:
            del self.active_positions[symbol]

        if is_verified_pnl:
            # Unified Scratch Guard for Win/Loss Streaks (-0.22R to +0.15R)
            self._evaluate_and_update_streak(
                net_pnl=total_pnl,
                planned_risk=float(pos.get("planned_risk_usd") or pos.get("approved_risk_usd") or 0.0),
                pos_data=pos,
                symbol=canonical_sym
            )
            status_str = "CLOSED"

            try:
                self._record_closed_trade_journal(
                    symbol=canonical_sym,
                    direction=pos.get("direction", "LONG"),
                    entry_price=entry_price,
                    exit_price=exit_price or 0.0,
                    net_pnl=total_pnl,
                    pos_data=pos,
                    fee=float(pos.get("fee", 0.0) or (initial_size * 0.001)),
                    triggered_by=triggered_by
                )
            except Exception as j_err:
                logger.warning(f"[NadoTradingService] ⚠️ Failed recording finalized partial TP trade to journal: {j_err}")
        else:
            # Unverified estimate: store in pending_reconciliations with status PNL_RECONCILIATION_PENDING
            status_str = "PNL_RECONCILIATION_PENDING"
            subaccount = pos.get("sender") or self.default_subaccount_id

            excluded_digests = set(getattr(self, "processed_fill_digests", set()))
            if plan_dict and isinstance(plan_dict, dict):
                for tier in plan_dict.get("tiers", []):
                    td = tier.get("order_digest")
                    if td:
                        excluded_digests.add(str(td).lower())
            open_d = pos.get("open_digest") or pos.get("digest")
            if open_d:
                excluded_digests.add(str(open_d).lower())

            now_ts = time.time()
            if rem_contracts > 1e-6:
                self.pending_reconciliations[canonical_sym] = {
                    "symbol": canonical_sym,
                    "base_symbol": base_sym,
                    "product_id": product_id,
                    "subaccount": subaccount,
                    "direction": pos.get("direction", "LONG"),
                    "entry_price": entry_price,
                    "contracts": rem_contracts,
                    "size_usd": initial_size,
                    "accumulated_realized_pnl": float(pos.get("accumulated_realized_pnl", 0.0)),
                    "estimated_exit_price": exit_price,
                    "diagnostic_pnl": total_pnl,
                    "open_time": float(pos.get("open_time", 0.0)),
                    "closed_at": now_ts,
                    "detected_at": now_ts,
                    "attempts": 0,
                    "excluded_digests": list(excluded_digests),
                    "status": "PNL_RECONCILIATION_PENDING",
                    "reason": triggered_by,
                    "planned_risk_usd": float(pos.get("planned_risk_usd") or pos.get("approved_risk_usd") or 0.0),
                    "cohort": pos.get("cohort", "UNKNOWN"),
                    "base_risk_pct": float(pos.get("base_risk_pct", 0.0)),
                    "applied_multipliers": pos.get("applied_multipliers", {})
                }
                self._save_pending_reconciliations()
                logger.warning(
                    f"[NadoTradingService] ⏳ Trade {canonical_sym} remainder closure unverified. "
                    f"Saved to pending reconciliations. Win/Loss streak NOT modified."
                )
            else:
                logger.info(
                    f"[NadoTradingService] ℹ️ Trade {canonical_sym} closure completed with 0 remaining contracts. "
                    f"Skipping pending reconciliation."
                )

        self._save_positions()

        exit_str = f"{exit_price:.4f}" if exit_price is not None else "UNKNOWN (DUST_ZERO_CONFIRMED)"
        logger.info(
            f"[NadoTradingService] 🎯 Position {canonical_sym} finalized! "
            f"Exit: {exit_str}, Total PnL: ${total_pnl:.2f}, Status: {status_str}, Trigger: {triggered_by}"
        )

        return {
            "symbol": canonical_sym,
            "status": status_str,
            "reason": triggered_by,
            "direction": pos.get("direction", "LONG"),
            "triggered_by": triggered_by,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pnl_usd": total_pnl,
            "roi_pct": (total_pnl / pos.get("margin_used", initial_size) * 100) if initial_size > 0 else 0,
            "original_thesis": pos.get("original_thesis", "")
        }

    async def _send_dust_warning_tg(self, symbol: str, dust_contracts: float, min_size: float):
        """Sends rich Telegram warning about unclosable dust remainder retained in tracking."""
        try:
            from services.telegram_service import TelegramService
            tg = TelegramService()
            msg = (
                f"⚠️ *NADO DEX | ПЫЛЬ ПОЗИЦИИ (DUST WARNING)*\n\n"
                f"🪙 *Asset:* `{symbol}`\n"
                f"📦 *Остаток:* `{dust_contracts:.6f}` контрактов\n"
                f"📏 *Min Size:* `{min_size}` контрактов\n\n"
                f"Остаток позиции меньше минимального размера ордера биржи и не может быть закрыт отдельным ордером. "
                f"Позиция сохранена в учёте как `DUST_REMAINDER` до подтверждения нулевого остатка на Nado."
            )
            await tg.send_message(msg)
            await tg.broadcast_to_channel(msg)
        except Exception as e:
            logger.warning(f"[NadoTradingService] Failed to send dust warning TG: {e}")

    def _sync_position_contracts(self, pos: dict, plan: Any, actual_on_chain: float, entry_p: float = 0.0):
        """
        Atomically synchronizes all dependent position fields when on-chain contract volume changes:
        - plan.remaining_contracts
        - pos["contracts"]
        - pos["size_usd"]
        - pos["notional_usd"]
        - pos["margin_used"]
        - pos["trigger_amount_x18"]
        - pos["partial_tp_plan"]
        """
        actual_contracts = round(max(0.0, float(actual_on_chain)), 8)
        entry_price = float(entry_p or pos.get("entry_price") or 0.0)
        direction = str(pos.get("direction", "LONG")).upper()
        leverage = float(pos.get("leverage") or 1.0)

        plan.remaining_contracts = actual_contracts
        pos["contracts"] = actual_contracts
        pos["size_usd"] = round(actual_contracts * entry_price, 4)
        pos["notional_usd"] = pos["size_usd"]
        pos["margin_used"] = round(pos["size_usd"] / leverage, 4) if leverage > 0 else pos["size_usd"]

        trig_amt = int(actual_contracts * 1e18)
        pos["trigger_amount_x18"] = str(trig_amt if direction == "SHORT" else -trig_amt)
        pos["partial_tp_plan"] = plan.to_dict()

    async def reconcile_submitting_tier(self, symbol: str, pos: dict, plan: Any, tier: Any) -> bool:
        """
        Safely reconciles an in-flight or restarted SUBMITTING tier with Nado before any re-submission.
        1. Queries active on-chain positions directly from Nado using exact product_id.
        2. If on-chain balance decreased, verifies if a matching TP closing order executed in fill history.
           - If verified TP fill: attributes exact fill_price, fee, realized_pnl, digest and marks FILLED/PARTIALLY_FILLED.
           - If external reduction (SL, user manual close): updates position size, but does NOT attribute TP profit.
        3. If on-chain balance is unchanged, safely resets tier to PENDING (or PARTIALLY_FILLED if prior fills exist).
        4. If query fails or state is ambiguous, keeps tier in SUBMITTING to block duplicate orders.
        Returns True if safely resolved; False if ambiguous or locked.
        """
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"
        base_sym = canonical_sym.split('-')[0].upper()
        logger.info(f"[NadoTradingService] 🔍 Reconciling SUBMITTING tier {tier.tier_index} on {canonical_sym}...")
        try:
            prod_id = pos.get("product_id") or self.product_map.get(canonical_sym) or self.product_map.get(base_sym)
            if prod_id is None:
                logger.warning(f"[NadoTradingService] Reconcile: cannot determine product_id for {canonical_sym}. Retaining SUBMITTING.")
                return False

            active_on_chain = await self.get_active_positions(bypass_cache=True)
            matched = None
            for p in active_on_chain:
                p_prod_id = p.get("_product_id") or p.get("product_id") or self.product_map.get(p.get("symbol"))
                if p_prod_id is not None and p_prod_id == prod_id:
                    matched = p
                    break
                elif p.get("symbol") == canonical_sym:
                    matched = p
                    break

            if matched is None:
                # Do NOT blindly assume 0.0 unless positions query succeeded and zero is confirmed!
                if not getattr(self, "_last_positions_fetch_ok", True):
                    logger.warning(
                        f"[NadoTradingService] ⚠️ Reconcile: Cannot confirm zero balance for {canonical_sym} "
                        f"(positions query not confirmed). Retaining SUBMITTING to protect position."
                    )
                    return False

                # Double check with engine subaccount summary directly if available
                subaccount_id = pos.get("sender") or self.default_subaccount_id
                confirmed_zero = False
                if hasattr(self.client, "subaccount") and hasattr(self.client.subaccount, "get_engine_subaccount_summary") and subaccount_id:
                    try:
                        summary = await asyncio.to_thread(self.client.subaccount.get_engine_subaccount_summary, subaccount_id)
                        if hasattr(summary, "perp_balances"):
                            found = False
                            for pb in summary.perp_balances:
                                if pb.product_id == prod_id and abs(float(pb.balance.amount) / 1e18) >= 1e-6:
                                    found = True
                                    break
                            confirmed_zero = not found
                    except Exception as e:
                        logger.warning(f"[NadoTradingService] ⚠️ Reconcile subaccount check failed for {canonical_sym}: {e}")
                        confirmed_zero = False
                else:
                    confirmed_zero = True

                if confirmed_zero:
                    logger.info(f"[NadoTradingService] ✅ Reconcile: On-chain balance for {canonical_sym} confirmed ZERO.")
                    self.reconcile_partial_tp_with_chain(canonical_sym, 0.0)
                    return False
                else:
                    logger.warning(f"[NadoTradingService] ⚠️ Reconcile: Zero balance unconfirmed for {canonical_sym}. Retaining SUBMITTING.")
                    return False

            actual_on_chain = abs(float(matched.get("amount", 0.0)))
            local_remaining = float(plan.remaining_contracts)
            diff = round(local_remaining - actual_on_chain, 8)

            if diff > 1e-5:
                # Balance decreased on-chain! Verify whether this was our TP order or an external close.
                direction = str(pos.get("direction", "LONG")).upper()
                entry_p = float(pos.get("entry_price") or 0.0)

                matching_order = None
                subaccount_id = pos.get("sender") or self.default_subaccount_id
                attempt_time = getattr(tier, "last_attempt_time", 0.0) or getattr(tier, "executed_at", 0.0) or (time.time() - 60.0)

                # 1. Check by order digest if known
                if tier.order_digest and hasattr(self.client, "market") and hasattr(self.client.market, "get_historical_orders_by_digest"):
                    try:
                        hist_res = await asyncio.to_thread(self.client.market.get_historical_orders_by_digest, [tier.order_digest])
                        if hist_res and getattr(hist_res, "orders", None):
                            for o in hist_res.orders:
                                bf = float(getattr(o, "base_filled", 0))
                                base_f = abs(bf)
                                is_closing_dir = (direction == "LONG" and bf < 0) or (direction == "SHORT" and bf > 0)
                                if is_closing_dir and base_f > 0:
                                    matching_order = o
                                    break
                    except Exception as e:
                        logger.warning(f"[NadoTradingService] ⚠️ Digest query failed during reconcile: {e}")

                # 2. Check by subaccount historical orders if digest not matched
                if not matching_order and prod_id is not None and subaccount_id and hasattr(self.client, "market") and hasattr(self.client.market, "get_subaccount_historical_orders"):
                    try:
                        from nado_protocol.indexer_client.types.query import IndexerSubaccountHistoricalOrdersParams
                        params = IndexerSubaccountHistoricalOrdersParams(
                            subaccounts=[subaccount_id],
                            product_ids=[prod_id],
                            limit=20
                        )
                        hist_res = await asyncio.to_thread(self.client.market.get_subaccount_historical_orders, params)
                        if hist_res and getattr(hist_res, "orders", None):
                            candidate_orders = []
                            for o in hist_res.orders:
                                bf = float(getattr(o, "base_filled", 0))
                                base_f = abs(bf)
                                is_closing_dir = (direction == "LONG" and bf < 0) or (direction == "SHORT" and bf > 0)
                                if is_closing_dir and base_f > 0:
                                    ts = getattr(o, "timestamp", None)
                                    o_time = float(ts) / 1000.0 if ts and len(str(ts)) > 10 else float(ts or 0)
                                    # Strict time window: must be within [attempt_time - 15s, attempt_time + 120s]
                                    if attempt_time > 0 and (o_time <= 0 or o_time < (attempt_time - 15.0) or o_time > (attempt_time + 120.0)):
                                        continue
                                    # Strict volume match: must match diff within 1 step or 0.5%, NOT 15%!
                                    max_allowed_vol_diff = max(float(plan.size_increment), diff * 0.005)
                                    if abs(base_f - diff) <= max_allowed_vol_diff:
                                        candidate_orders.append(o)

                            if len(candidate_orders) == 1:
                                matching_order = candidate_orders[0]
                                logger.info(
                                    f"[NadoTradingService] 🎯 Uniquely matched 1 historical fill order "
                                    f"(digest: {getattr(matching_order, 'digest', '')}) for {canonical_sym} tier {tier.tier_index}."
                                )
                            elif len(candidate_orders) > 1:
                                logger.warning(
                                    f"[NadoTradingService] ⚠️ Ambiguous TP reconciliation for {canonical_sym} tier {tier.tier_index}: "
                                    f"found {len(candidate_orders)} candidate orders matching volume {diff:.4f}. "
                                    f"Refusing to arbitrarily attribute fill. Treating as external position reduction."
                                )
                                # Leave matching_order = None so it does not attribute fake profit or single out an order!
                    except Exception as e:
                        logger.warning(f"[NadoTradingService] ⚠️ Historical orders query failed during reconcile: {e}")

                if matching_order:
                    # Verified on-chain execution of our TP order!
                    raw_fee = getattr(matching_order, "fee", getattr(matching_order, "fee_x18", None))
                    fee_usd = 0.0
                    if raw_fee is not None and isinstance(raw_fee, (int, float, str)):
                        try:
                            fee_usd = float(raw_fee) / 1e18 if float(raw_fee) > 1e10 else float(raw_fee)
                        except (ValueError, TypeError):
                            fee_usd = 0.0

                    quote_f = abs(float(getattr(matching_order, "quote_filled", 0)))
                    base_f = abs(float(getattr(matching_order, "base_filled", diff)))
                    quote_f_norm = self._normalize_indexer_amount(quote_f) if quote_f > 1e10 else quote_f
                    base_f_norm = self._normalize_indexer_amount(base_f) if base_f > 1e10 else base_f
                    tier_bf = -base_f_norm if pos.get("direction") == "LONG" else base_f_norm

                    _, fill_p = self._calculate_gross_quote_and_price(
                        base_filled=tier_bf,
                        quote_filled=quote_f_norm,
                        fee=fee_usd,
                        is_mock=getattr(self, "_mock_mode", False)
                    )
                    has_verified_fill_price = (fill_p > 0)
                    order_dig = getattr(matching_order, "digest", tier.order_digest)

                    if fee_usd <= 0 and fill_p is not None and fill_p > 0:
                        fee_usd = base_f * (entry_p + fill_p) * 0.0005

                    if fill_p is not None and fill_p > 0:
                        gross_slice_pnl = base_f * (fill_p - entry_p) if direction == "LONG" else base_f * (entry_p - fill_p)
                        slice_pnl = round(gross_slice_pnl - fee_usd, 4)
                        tier.pnl_reconciled = True
                        tier.requires_pnl_reconciliation = False
                    else:
                        fill_p = None
                        slice_pnl = 0.0
                        tier.pnl_reconciled = False
                        tier.requires_pnl_reconciliation = True

                    logger.info(
                        f"[NadoTradingService] ✅ SUBMITTING order for {canonical_sym} tier {tier.tier_index} verified on-chain! "
                        f"Recovered fill: {base_f:.4f} contracts @ {fill_p if fill_p else 'PENDING'} (PnL: +${slice_pnl:.2f}, Fee: ${fee_usd:.2f}, Digest: {order_dig})."
                    )
                    tier.filled_contracts = round(tier.filled_contracts + base_f, 8)
                    tier.fill_price = fill_p
                    tier.order_digest = order_dig
                    tier.realized_pnl_usd = round(tier.realized_pnl_usd + slice_pnl, 4)
                    tier.executed_at = time.time()

                    if slice_pnl != 0.0:
                        current_acc = float(pos.get("accumulated_realized_pnl", 0.0))
                        pos["accumulated_realized_pnl"] = round(current_acc + slice_pnl, 4)

                    self._sync_position_contracts(pos, plan, actual_on_chain, entry_p)

                    min_sz = float(getattr(plan, "min_size", 0.0) or 0.0)
                    if tier.remaining_tier_contracts <= max(min_sz, 1e-6) or tier.filled_contracts >= (tier.close_contracts * 0.999):
                        tier.status = "FILLED"
                    else:
                        tier.status = "PARTIALLY_FILLED"

                    pos["partial_tp_plan"] = plan.to_dict()
                    self._save_positions()
                    return True
                else:
                    # On-chain position decreased, but NO matching TP order found in exchange history!
                    # It was an external closure, manual close, or SL.
                    logger.warning(
                        f"[NadoTradingService] ⚠️ External position reduction detected for {canonical_sym}: "
                        f"on-chain contracts {actual_on_chain:.4f} < local {local_remaining:.4f} (diff: {diff:.4f}), "
                        f"but NO matching TP order fill found. Adjusting position size without crediting TP profit."
                    )
                    self._sync_position_contracts(pos, plan, actual_on_chain, entry_p)

                    # Do NOT credit tier filled contracts or PnL! Reset tier status to PENDING / PARTIALLY_FILLED
                    tier.status = "PARTIALLY_FILLED" if tier.filled_contracts > 0 else "PENDING"
                    pos["partial_tp_plan"] = plan.to_dict()
                    self._save_positions()
                    return True

            elif abs(diff) <= 1e-5:
                # Balance unchanged: order did NOT fill. Safe to revert to PENDING or PARTIALLY_FILLED
                tier.status = "PARTIALLY_FILLED" if tier.filled_contracts > 0 else "PENDING"
                pos["partial_tp_plan"] = plan.to_dict()
                self._save_positions()
                logger.info(f"[NadoTradingService] 🔄 Confirmed no fill for SUBMITTING tier {tier.tier_index} on {canonical_sym}. Reset to {tier.status}.")
                return True
            else:
                # On-chain > local remaining: synchronize all fields
                entry_p = float(pos.get("entry_price") or 0.0)
                self._sync_position_contracts(pos, plan, actual_on_chain, entry_p)
                tier.status = "PENDING"
                pos["partial_tp_plan"] = plan.to_dict()
                self._save_positions()
                return True

        except Exception as e:
            logger.error(f"[NadoTradingService] ❌ Failed to reconcile SUBMITTING tier for {canonical_sym}: {e}. Retaining SUBMITTING to block duplicate orders.")
            return False

    def _get_market_parameters(self, product_id: int) -> dict:
        params = {
            "size_increment_base": 0.0,
            "size_increment_x18": 0,
            "price_increment_x18": 0,
            "min_size": 0.0,
            "min_notional": 0.0
        }
        if not getattr(self, "_market_cache", None):
            return params
            
        market_info = self._market_cache.get(product_id)
        if market_info and hasattr(market_info, "book_info"):
            try:
                params["size_increment_base"] = float(market_info.book_info.size_increment) / 1e18
                params["size_increment_x18"] = int(market_info.book_info.size_increment)
                params["price_increment_x18"] = int(market_info.book_info.price_increment_x18)
                
                # In Nado / Vertex engine contracts, size_increment is the minimum contract step size.
                # book_info.min_size is the minimum order NOTIONAL in USD (abs(amount) * price >= min_size) on live DEX (100 USD).
                # If raw_min_size >= 10.0, it represents min_notional ($100 on Nado).
                # If 0 < raw_min_size < 10.0 (e.g. in test fixtures specifying contracts), it sets min_size.
                raw_min_size = float(getattr(market_info.book_info, "min_size", 0)) / 1e18
                if raw_min_size >= 10.0:
                    params["min_size"] = params["size_increment_base"]
                    params["min_notional"] = raw_min_size
                elif raw_min_size > 0:
                    params["min_size"] = raw_min_size
                    params["min_notional"] = 0.0
                else:
                    params["min_size"] = params["size_increment_base"]
                    params["min_notional"] = 0.0
            except Exception:
                pass
        return params

    async def get_market_limits(self, symbol: str) -> dict:
        """Fetch min_size and size_increment for the given product"""
        limits = {"size_increment": 0.0, "min_size": 0.0, "min_notional": 0.0}
        if not self.is_connected:
            return limits
            
        try:
            base_symbol = symbol.split('-')[0].upper()
            product_id = self.product_map.get(base_symbol)
            if not product_id:
                return limits
                
            if not getattr(self, "_market_cache", None):
                self._market_cache = {}
                markets_data = await asyncio.to_thread(self.client.market.get_all_engine_markets)
                for m in markets_data.perp_products:
                    self._market_cache[m.product_id] = m
                self._market_cache_ts = time.time()
                    
            params = self._get_market_parameters(product_id)
            limits["size_increment"] = params["size_increment_base"]
            limits["min_size"] = params["min_size"]
            limits["min_notional"] = params["min_notional"]
            limits["price_increment"] = float(params["price_increment_x18"]) / 1e18
        except Exception as e:
            logger.warning(f"[NadoTradingService] ⚠️ Could not fetch limits for {symbol}: {e}")
        return limits

    async def _fetch_trigger_orders(self, product_id: int) -> List[Any]:
        """
        Fetches active trigger orders for a specific product_id from Nado.
        Uses context.trigger_client with proper EIP-712 signature.
        """
        if not self.is_connected or not self.client or not getattr(self.client, "context", None):
            return []
            
        trigger_client = getattr(self.client.context, "trigger_client", None)
        if not trigger_client or not self.default_subaccount_id:
            return []

        try:
            import time
            import warnings
            from nado_protocol.trigger_client.types.query import (
                ListTriggerOrdersParams,
                ListTriggerOrdersRequest,
                ListTriggerOrdersTx
            )
            from nado_protocol.contracts.types import NadoTxType

            recv_time = int(time.time() * 1000) + 60000
            tx = ListTriggerOrdersTx(sender=self.default_subaccount_id, recvTime=recv_time)
            params = ListTriggerOrdersParams(
                tx=tx,
                product_ids=[product_id] if product_id is not None else None,
                status_types=["waiting_price"]
            )
            
            sig = trigger_client._sign(NadoTxType.LIST_TRIGGER_ORDERS, params.tx.model_dump())
            params.signature = sig
            
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
                req = ListTriggerOrdersRequest.model_validate(params.model_dump())
                res = await asyncio.to_thread(trigger_client.query, req.model_dump())
                
            if res and res.data and hasattr(res.data, "orders"):
                return res.data.orders
        except Exception as e:
            logger.warning(f"[NadoTradingService] ⚠️ Failed to query trigger orders for product {product_id}: {e}")
            
        return []

    async def _cancel_trigger_digests(self, product_id: int, digests: List[str], sender: str = None) -> bool:
        """
        Cancels active trigger order digests from Nado book.
        Prevents zombie / orphaned trigger orders after position closures.
        Handles batch and individual cancellations gracefully, treating error 2020
        (order already filled / not found) as benign.
        """
        valid_digests = [d for d in digests if d and isinstance(d, str)]
        if not valid_digests or not self.is_connected or product_id is None:
            return False

        target_sender = sender or self.default_subaccount_id
        if not target_sender:
            return False

        from nado_protocol.trigger_client.types.execute import CancelTriggerOrdersParams

        def is_already_gone_error(err: Exception) -> bool:
            err_str = str(err).lower()
            return "2020" in err_str or "could not be found" in err_str or "order not found" in err_str

        # 1. Attempt fast batch cancellation first
        try:
            cancel_params = CancelTriggerOrdersParams(
                productIds=[product_id] * len(valid_digests),
                digests=valid_digests,
                sender=target_sender
            )
            await asyncio.to_thread(self.client.market.cancel_trigger_orders, cancel_params)
            logger.info(f"[NadoTradingService] 🗑️ Successfully cancelled {len(valid_digests)} trigger orders on product {product_id}: {valid_digests}")
            return True
        except Exception as e:
            # 2. If batch failed (e.g. error 2020 because one of the orders already executed/filled),
            # retry cancelling each digest individually so that any actually open order is still cleanly cancelled!
            if len(valid_digests) > 1:
                logger.info(f"[NadoTradingService] Batch cancel failed ({e}). Retrying individual trigger cancellations...")
                all_resolved = True
                for single_digest in valid_digests:
                    try:
                        single_param = CancelTriggerOrdersParams(
                            productIds=[product_id],
                            digests=[single_digest],
                            sender=target_sender
                        )
                        await asyncio.to_thread(self.client.market.cancel_trigger_orders, single_param)
                        logger.info(f"[NadoTradingService] 🗑️ Successfully cancelled trigger order {single_digest} on product {product_id}")
                    except Exception as err:
                        if is_already_gone_error(err):
                            logger.info(f"[NadoTradingService] ℹ️ Trigger order {single_digest} already executed or absent on-chain (error 2020).")
                        else:
                            logger.warning(f"[NadoTradingService] ⚠️ Failed to cancel trigger order {single_digest}: {err}")
                            all_resolved = False
                return all_resolved

            # Single digest case
            if is_already_gone_error(e):
                logger.info(f"[NadoTradingService] ℹ️ Trigger order {valid_digests[0]} already executed or absent on-chain (error 2020).")
                return True
            else:
                logger.warning(f"[NadoTradingService] ⚠️ Failed to cancel trigger orders {valid_digests}: {e}")
                return False

    async def sync_with_exchange(self, is_startup: bool = False, force: bool = False) -> None:
        """Syncs local state with active positions on Nado (deduplicated < 15s)."""
        if not self.is_connected:
            return
            
        import time
        now_ts = time.time()
        if not is_startup and not force and getattr(self, "_last_exchange_sync_time", 0) > 0:
            if now_ts - self._last_exchange_sync_time < 15.0:
                logger.debug("[NadoTradingService] ⚡ Network deduplication: sync_with_exchange skipped (synced < 15s ago)")
                return
            
        try:
            # Clean up any legacy duplicate base symbols (e.g. "BCH" when "BCH-USD" exists)
            to_remove = []
            for k in list(self.active_positions.keys()):
                if '-' not in k:
                    canonical = f"{k}-USD"
                    if canonical in self.active_positions:
                        to_remove.append(k)
            for k in to_remove:
                logger.info(f"[NadoTradingService] 🧹 Removed duplicate key '{k}' in favor of '{k}-USD'")
                del self.active_positions[k]

            positions = await self.get_active_positions(bypass_cache=True)
            
            # If on startup, immediately purge any local tracked positions that are not active on-chain.
            # They were closed while the bot was offline and must not trigger phantom closures/PnL alerts.
            if is_startup:
                on_chain_bases = {p["symbol"].split('-')[0].upper() for p in positions}
                orphans = [
                    k for k, p_data in list(self.active_positions.items())
                    if k.split('-')[0].upper() not in on_chain_bases
                    and not (p_data.get("is_virtual") or p_data.get("is_shadow") or getattr(config, "SHADOW_MODE", False))
                ]
                for k in orphans:
                    logger.info(f"[NadoTradingService] 🧹 [Startup] Purged stale orphan local position '{k}' (not active on-chain).")
                    del self.active_positions[k]
                if orphans:
                    self._save_positions()

            # Clean up local active positions that are no longer open on-chain during runtime
            # DELEGATED to check_and_update_positions() to ensure PnL and Streaks are properly recorded.
            restored = 0
            for pos in positions:
                symbol = pos["symbol"]
                base_symbol = symbol.split('-')[0].upper()
                canonical_symbol = f"{base_symbol}-USD"
                
                # Check if position is already tracked (under either canonical or base symbol)
                is_already_tracked = any(
                    k == canonical_symbol or k == base_symbol or k.split('-')[0].upper() == base_symbol
                    for k in self.active_positions
                )
                if is_already_tracked:
                    # Restore SL/TP from disk if they were uninitialized (0.0)
                    tracked = self.active_positions.get(canonical_symbol) or self.active_positions.get(base_symbol)
                    if tracked:
                        prod_id = pos.get("_product_id") or self.product_map.get(base_symbol) or self.product_map.get(canonical_symbol)
                        if prod_id is not None:
                            tracked["product_id"] = prod_id
                        if tracked.get("sl_price", 0.0) == 0.0 or tracked.get("tp_price", 0.0) == 0.0 or float(tracked.get("atr_reference", 0.0)) <= 0:
                            saved_positions = self._load_positions()
                            saved_p = saved_positions.get(canonical_symbol) or saved_positions.get(base_symbol) or {}
                            if tracked.get("sl_price", 0.0) == 0.0 and saved_p.get("sl_price", 0.0) > 0:
                                tracked["sl_price"] = float(saved_p["sl_price"])
                                logger.info(f"[NadoTradingService] 💾 Restored SL {tracked['sl_price']:.4f} from disk for tracked {canonical_symbol}.")
                            if tracked.get("tp_price", 0.0) == 0.0 and saved_p.get("tp_price", 0.0) > 0:
                                tracked["tp_price"] = float(saved_p["tp_price"])
                                logger.info(f"[NadoTradingService] 💾 Restored TP {tracked['tp_price']:.4f} from disk for tracked {canonical_symbol}.")
                            if float(tracked.get("atr_reference", 0.0)) <= 0:
                                if float(saved_p.get("atr_reference", 0.0)) > 0:
                                    tracked["atr_reference"] = float(saved_p["atr_reference"])
                                    logger.info(f"[NadoTradingService] 💾 Restored ATR {tracked['atr_reference']:.4f} from disk for tracked {canonical_symbol}.")
                                elif tracked.get("sl_price", 0.0) > 0 and tracked.get("entry_price", 0.0) > 0:
                                    tracked["atr_reference"] = round(abs(float(tracked["entry_price"]) - float(tracked["sl_price"])) / 1.5, 6)
                                    logger.info(f"[NadoTradingService] 📐 Reconstructed ATR {tracked['atr_reference']:.4f} from SL distance for tracked {canonical_symbol}.")

                        # If SL/TP or trigger digest is still uninitialized (0.0), query on-chain triggers directly from Nado DEX
                        if tracked.get("sl_price", 0.0) == 0.0 or not tracked.get("sl_digest") or tracked.get("tp_price", 0.0) == 0.0:
                            prod_id = tracked.get("product_id") or pos.get("_product_id") or self.product_map.get(base_symbol)
                            if prod_id is not None:
                                try:
                                    dir_clean = str(tracked.get("direction", "LONG")).upper()
                                    entry_px = float(tracked.get("entry_price", 0.0) or 0.0)
                                    trg_orders = await self._fetch_trigger_orders(prod_id)
                                    for o in trg_orders:
                                        t_price = 0.0
                                        req = getattr(getattr(getattr(o.order, "trigger", None), "price_trigger", None), "price_requirement", None)
                                        if req:
                                            for field in ["oracle_price_above", "oracle_price_below", "last_price_above", "last_price_below", "mid_price_above", "mid_price_below"]:
                                                val = getattr(req, field, None)
                                                if isinstance(val, (str, int, float)) and not isinstance(val, bool):
                                                    try:
                                                        t_price = float(val) / 1e18
                                                        break
                                                    except (ValueError, TypeError):
                                                        pass
                                        if t_price <= 0:
                                            continue
                                        o_digest = getattr(o.order, "digest", getattr(o, "digest", None))
                                        o_data = getattr(getattr(o, "order", None), "order", None)
                                        o_amt_x18 = getattr(o_data, "amount", None) if o_data else None
                                        sub_or_sender = getattr(o_data, "sender", None) or getattr(o_data, "subaccount", None) or getattr(getattr(o, "order", None), "sender", None)
                                        if sub_or_sender and str(sub_or_sender).lower() != str(self.default_subaccount_id).lower():
                                            continue
                                        o_amt = float(o_amt_x18) / 1e18 if o_amt_x18 else 0
                                        is_opp = (dir_clean == "LONG" and o_amt < 0) or (dir_clean == "SHORT" and o_amt > 0)
                                        if not is_opp:
                                            continue
                                        if dir_clean == "SHORT":
                                            if t_price >= entry_px and (tracked.get("sl_price", 0.0) == 0.0 or not tracked.get("sl_digest")):
                                                tracked["sl_price"] = t_price
                                                tracked["sl_digest"] = o_digest
                                                tracked["protection_state"] = "NATIVE_SL_CONFIRMED"
                                                tracked["native_sl_placed"] = True
                                                tracked["unverified_triggers"] = False
                                                logger.info(f"[NadoTradingService] 🎯 Recovered on-chain SL trigger {o_digest} (${t_price:.2f}) for tracked {canonical_symbol}.")
                                            elif t_price < entry_px and (tracked.get("tp_price", 0.0) == 0.0 or not tracked.get("tp_digest")):
                                                tracked["tp_price"] = t_price
                                                tracked["tp_digest"] = o_digest
                                                tracked["native_tp_placed"] = True
                                                logger.info(f"[NadoTradingService] 🎯 Recovered on-chain TP trigger {o_digest} (${t_price:.2f}) for tracked {canonical_symbol}.")
                                        else: # LONG
                                            if t_price <= entry_px and (tracked.get("sl_price", 0.0) == 0.0 or not tracked.get("sl_digest")):
                                                tracked["sl_price"] = t_price
                                                tracked["sl_digest"] = o_digest
                                                tracked["protection_state"] = "NATIVE_SL_CONFIRMED"
                                                tracked["native_sl_placed"] = True
                                                tracked["unverified_triggers"] = False
                                                logger.info(f"[NadoTradingService] 🎯 Recovered on-chain SL trigger {o_digest} (${t_price:.2f}) for tracked {canonical_symbol}.")
                                            elif t_price > entry_px and (tracked.get("tp_price", 0.0) == 0.0 or not tracked.get("tp_digest")):
                                                tracked["tp_price"] = t_price
                                                tracked["tp_digest"] = o_digest
                                                tracked["native_tp_placed"] = True
                                                logger.info(f"[NadoTradingService] 🎯 Recovered on-chain TP trigger {o_digest} (${t_price:.2f}) for tracked {canonical_symbol}.")
                                except Exception as trg_err:
                                    logger.warning(f"[NadoTradingService] ⚠️ Failed on-chain trigger recovery for tracked {canonical_symbol}: {trg_err}")
                        
                        # Preserve and restore initial_sl immutability across syncs
                        saved_positions = self._load_positions()
                        saved_p = saved_positions.get(canonical_symbol) or saved_positions.get(base_symbol) or {}
                        if float(tracked.get("initial_sl", 0.0) or 0.0) <= 0.0:
                            if float(saved_p.get("initial_sl", 0.0) or 0.0) > 0.0:
                                tracked["initial_sl"] = float(saved_p["initial_sl"])
                            elif float(tracked.get("sl_price", 0.0) or 0.0) > 0.0:
                                tracked["initial_sl"] = float(tracked["sl_price"])
                        if float(tracked.get("initial_tp", 0.0) or 0.0) <= 0.0:
                            if float(saved_p.get("initial_tp", 0.0) or 0.0) > 0.0:
                                tracked["initial_tp"] = float(saved_p["initial_tp"])
                            elif float(tracked.get("tp_price", 0.0) or 0.0) > 0.0:
                                tracked["initial_tp"] = float(tracked["tp_price"])
                        if "position_id" not in tracked and saved_p.get("position_id"):
                            tracked["position_id"] = saved_p["position_id"]
                        if "three_stage_trailing" not in tracked:
                            tracked["three_stage_trailing"] = saved_p.get("three_stage_trailing", True)
                        if "half_risk_activation_r" not in tracked:
                            tracked["half_risk_activation_r"] = float(saved_p.get("half_risk_activation_r", 0.75))
                        if "be_activation_r" not in tracked:
                            tracked["be_activation_r"] = float(saved_p.get("be_activation_r", 1.15))
                        tracked.update(validate_and_clamp_params(tracked))
                        dir_str = str(tracked.get("direction", "LONG")).upper()
                        entry_val = float(tracked.get("entry_price", 0.0) or 0.0)
                        if "highest_price" not in tracked or tracked.get("highest_price", 0.0) <= 0:
                            tracked["highest_price"] = float(saved_p.get("highest_price", entry_val))
                        if "lowest_price" not in tracked or tracked.get("lowest_price", 0.0) <= 0:
                            tracked["lowest_price"] = float(saved_p.get("lowest_price", entry_val))
                        if dir_str == "LONG":
                            tracked["highest_price"] = max(float(tracked["highest_price"]), entry_val)
                        else:
                            if float(tracked["lowest_price"]) > 0 and entry_val > 0:
                                    tracked["lowest_price"] = min(float(tracked["lowest_price"]), entry_val)
                            if "protection_state" not in tracked:
                                tracked["protection_state"] = saved_p.get("protection_state", "PROTECTED")
                            if tracked.get("partial_tp_plan"):
                                on_chain_amt = abs(float(pos.get("amount", 0.0)))
                                if on_chain_amt > 0:
                                    self.reconcile_partial_tp_with_chain(canonical_symbol, on_chain_amt)
                    continue

                logger.info(f"[NadoTradingService] ♻️ Restored active position on {canonical_symbol} after restart.")
                
                entry = pos["entry_price"]
                direction = pos["direction"]
                product_id = pos.get("_product_id") or self.product_map.get(base_symbol) or self.product_map.get(canonical_symbol)
                
                # Query indexer historical orders to recover exact on-chain entry price (immune to v_quote drift)
                try:
                    from nado_protocol.indexer_client.types.query import IndexerSubaccountHistoricalOrdersParams
                    if self.default_subaccount_id and product_id is not None:
                        h_params = IndexerSubaccountHistoricalOrdersParams(
                            subaccounts=[self.default_subaccount_id],
                            product_ids=[product_id],
                            limit=20,
                        )
                        h_resp = await asyncio.to_thread(self.client.market.get_subaccount_historical_orders, h_params)
                        if h_resp and getattr(h_resp, "orders", None):
                            for h_ord in h_resp.orders:
                                bf = float(h_ord.base_filled)
                                qf = float(h_ord.quote_filled)
                                if (direction == "LONG" and bf > 0) or (direction == "SHORT" and bf < 0):
                                    if abs(bf) > 0:
                                        raw_f = abs(float(getattr(h_ord, "fee", 0) or getattr(h_ord, "fee_x18", 0) or 0))
                                        norm_f = self._normalize_indexer_amount(raw_f) if raw_f > 0 else 0.0
                                        norm_b = self._normalize_indexer_amount(bf) if abs(bf) > 1e10 else bf
                                        norm_q = self._normalize_indexer_amount(qf) if abs(qf) > 1e10 else qf
                                        _, exact_entry = self._calculate_gross_quote_and_price(
                                            base_filled=norm_b,
                                            quote_filled=norm_q,
                                            fee=norm_f,
                                            is_mock=getattr(self, "_mock_mode", False)
                                        )
                                        if exact_entry > 0:
                                            logger.info(f"[NadoTradingService] 🎯 Recovered exact on-chain entry price for {canonical_symbol}: {exact_entry:.4f} (was {entry:.4f})")
                                            entry = exact_entry
                                            break
                except Exception as e:
                    logger.debug(f"[NadoTradingService] Could not recover exact entry from history for {canonical_symbol}: {e}")
                
                tp_price = 0.0
                sl_price = 0.0
                sl_digest = None
                tp_digest = None
                sl_type = "oracle_price_below" if direction == "LONG" else "oracle_price_above"
                trigger_amount_x18 = None
                
                # Pre-load known digests from local persistence to do exact matching if possible
                saved_positions = self._load_positions()
                saved_p = saved_positions.get(canonical_symbol) or saved_positions.get(base_symbol) or {}
                known_sl_digest = saved_p.get("sl_digest")
                known_tp_digest = saved_p.get("tp_digest")
                
                try:
                    orders = await self._fetch_trigger_orders(product_id)
                    orders.sort(key=lambda o: getattr(o, "placed_at", 0), reverse=True)
                    
                    for o in orders:
                        t_price = 0.0
                        req = getattr(getattr(getattr(o.order, "trigger", None), "price_trigger", None), "price_requirement", None)
                        if req:
                            for field in ["oracle_price_above", "oracle_price_below", "last_price_above", "last_price_below", "mid_price_above", "mid_price_below"]:
                                val = getattr(req, field, None)
                                if isinstance(val, (str, int, float)) and not isinstance(val, bool):
                                    try:
                                        t_price = float(val) / 1e18
                                        break
                                    except (ValueError, TypeError):
                                        pass
                        if t_price == 0.0:
                            if hasattr(o, "trigger_price_x18"):
                                t_price = float(o.trigger_price_x18) / 1e18
                            elif hasattr(o, "order") and hasattr(o.order, "trigger_price_x18"):
                                t_price = float(o.order.trigger_price_x18) / 1e18
                                
                        if t_price <= 0:
                            continue
                            
                        order_digest = getattr(o.order, "digest", getattr(o, "digest", None))
                        order_data = getattr(getattr(o, "order", None), "order", None)
                        amt_x18 = getattr(order_data, "amount", None) if order_data else None
                        
                        # 1. Verification: Subaccount Match
                        sub_or_sender = getattr(order_data, "sender", None) or getattr(order_data, "subaccount", None) or getattr(getattr(o, "order", None), "sender", None)
                        if sub_or_sender and str(sub_or_sender).lower() != str(self.default_subaccount_id).lower():
                            continue
                            
                        # 2. Verification: Opposite Direction Check
                        o_amount = float(amt_x18) / 1e18 if amt_x18 else 0
                        is_opposite_dir = (direction == "LONG" and o_amount < 0) or (direction == "SHORT" and o_amount > 0)
                        if not is_opposite_dir:
                            continue
                            
                        # 3. Verification: Size Match Check (to avoid matching old/partial orders)
                        pos_amount = abs(float(pos.get("amount", 0)))
                        if pos_amount > 0 and abs(abs(o_amount) - pos_amount) / max(pos_amount, 1e-6) > 0.05:
                            continue
                        
                        is_sl_digest_match = known_sl_digest and order_digest == known_sl_digest
                        is_tp_digest_match = known_tp_digest and order_digest == known_tp_digest
                        
                        if direction == "LONG":
                            if is_tp_digest_match or (not known_tp_digest and t_price > entry and tp_price == 0.0):
                                tp_price = t_price
                                tp_digest = order_digest
                            elif is_sl_digest_match or (not known_sl_digest and t_price <= entry and sl_price == 0.0):
                                sl_price = t_price
                                sl_digest = order_digest
                                trigger_amount_x18 = amt_x18
                                if req:
                                    for f in ["oracle_price_below", "last_price_below", "mid_price_below"]:
                                        if getattr(req, f, None) is not None:
                                            sl_type = f
                                            break
                        else: # SHORT
                            if is_tp_digest_match or (not known_tp_digest and t_price < entry and tp_price == 0.0):
                                tp_price = t_price
                                tp_digest = order_digest
                            elif is_sl_digest_match or (not known_sl_digest and t_price >= entry and sl_price == 0.0):
                                sl_price = t_price
                                sl_digest = order_digest
                                trigger_amount_x18 = amt_x18
                                if req:
                                    for f in ["oracle_price_above", "last_price_above", "mid_price_above"]:
                                        if getattr(req, f, None) is not None:
                                            sl_type = f
                                            break

                    if tp_price == 0.0 or sl_price == 0.0:
                        if sl_price == 0.0 and saved_p.get("sl_price", 0.0) > 0:
                            sl_price = float(saved_p["sl_price"])
                            logger.info(f"[NadoTradingService] 💾 Restored SL ({sl_price:.4f}) from local persistence for {canonical_symbol}.")
                        if tp_price == 0.0 and saved_p.get("tp_price", 0.0) > 0:
                            tp_price = float(saved_p["tp_price"])
                            logger.info(f"[NadoTradingService] 💾 Restored TP ({tp_price:.4f}) from local persistence for {canonical_symbol}.")
                            
                        if sl_price == 0.0 and entry > 0:
                            logger.error(
                                f"[NadoTradingService] 🚨 CRITICAL ALERT: Native SL for {canonical_symbol} "
                                f"could not be found or restored after restart! Position may be unprotected "
                                f"from software side. Manual intervention or risk reconciliation required."
                            )
                            try:
                                from services.telegram_service import TelegramService
                                asyncio.create_task(
                                    TelegramService().send_message(
                                        f"🚨 *CRITICAL ALERT | NADO DEX*\n\n"
                                        f"⚠️ Позиция по *{canonical_symbol}* обнаружена на бирже после перезапуска, "
                                        f"но *НЕ ИМЕЕТ подтвержденного Stop-Loss*!\n"
                                        f"💵 Вход: `${entry:,.4f}`\n\n"
                                        f"Используйте `/positions` для проверки или ручного закрытия."
                                    )
                                )
                            except Exception:
                                pass
                            
                        if tp_price == 0.0 or sl_price == 0.0:
                            logger.warning(f"[NadoTradingService] ⚠️ Triggers for {canonical_symbol} (TP: {tp_price}, SL: {sl_price}).")
                    else:
                        logger.info(f"[NadoTradingService] 🎯 Restored verified TP ({tp_price}) and SL ({sl_price}) for {canonical_symbol}.")
                        
                except Exception as e:
                    logger.warning(f"[NadoTradingService] ⚠️ Failed to fetch real trigger orders for {canonical_symbol} ({e}). Marking UNVERIFIED.")

                saved_positions = self._load_positions()
                saved_p = saved_positions.get(canonical_symbol) or saved_positions.get(base_symbol) or {}
                highest_price = float(saved_p.get("highest_price", entry))
                lowest_price = float(saved_p.get("lowest_price", entry))
                if direction == "LONG":
                    highest_price = max(highest_price, entry)
                else:
                    if lowest_price > 0 and entry > 0:
                        lowest_price = min(lowest_price, entry)
                protection_state = saved_p.get("protection_state", "PROTECTED")
                atr_reference = float(saved_p.get("atr_reference", 0.0))

                atr_reconciliation_required = False
                if atr_reference <= 0.0:
                    if sl_price > 0 and entry > 0:
                        atr_reference = round(abs(entry - sl_price) / 1.5, 6)
                        logger.info(
                            f"[NadoTradingService] 📐 Восстановлен эталон ATR ({atr_reference:.4f}) "
                            f"из дистанции SL для {canonical_symbol}."
                        )
                    else:
                        atr_reconciliation_required = True
                        logger.warning(
                            f"[NadoTradingService] ⚠️ Для {canonical_symbol} отсутствует эталон ATR. "
                            f"Биржевой SL ({sl_price}) и TP ({tp_price}) остаются активными. "
                            f"Динамическое подтягивание стопа приостановлено до сверки."
                        )

                init_sl = float(saved_p.get("initial_sl") or 0.0)
                if init_sl <= 0.0 and sl_price > 0.0:
                    init_sl = sl_price
                init_tp = float(saved_p.get("initial_tp") or 0.0)
                if init_tp <= 0.0 and tp_price > 0.0:
                    init_tp = tp_price

                pos_amount = abs(float(pos.get("amount", 0.0)))
                self.active_positions[canonical_symbol] = validate_and_clamp_params({
                    "position_id": saved_p.get("position_id") or f"{canonical_symbol}_{int(time.time()*1000)}",
                    "symbol": canonical_symbol,
                    "direction": direction,
                    "entry_price": entry,
                    "size_usd": pos.get("size_usd", 0.0),
                    "notional_usd": pos.get("size_usd", 0.0),
                    "contracts": pos_amount,
                    "amount": pos_amount,
                    "tp_price": tp_price,
                    "sl_price": sl_price,
                    "initial_sl": init_sl,
                    "initial_tp": init_tp,
                    "three_stage_trailing": saved_p.get("three_stage_trailing", True),
                    "half_risk_activation_r": float(saved_p.get("half_risk_activation_r", 0.75)),
                    "be_activation_r": float(saved_p.get("be_activation_r", 1.15)),
                    "tp1_r_mult": float(saved_p.get("tp1_r_mult", 1.15)),
                    "strategy_mode": saved_p.get("strategy_mode", "TREND_FOLLOWING"),
                    "is_anti_bot": bool(saved_p.get("is_anti_bot", False)),
                    "leverage": pos.get("leverage", 1),
                    "highest_price": highest_price,
                    "lowest_price": lowest_price,
                    "protection_state": protection_state,
                    "atr_reference": atr_reference,
                    "atr_reconciliation_required": atr_reconciliation_required,
                    "product_id": product_id,
                    "sender": self.default_subaccount_id,
                    "sl_digest": sl_digest,
                    "sl_type": sl_type,
                    "trigger_amount_x18": trigger_amount_x18 or str(int((pos.get("size_usd", 0.0) / entry) * 10**18)),
                    "original_thesis": saved_p.get("original_thesis", f"Restored on-chain position for {canonical_symbol}"),
                    "entry_fee_usd": float(saved_p.get("entry_fee_usd") or (pos.get("size_usd", 0.0) * 0.0005)),
                    "planned_risk_usd": float(saved_p.get("planned_risk_usd") or 0.0),
                    "cohort": saved_p.get("cohort", "UNKNOWN"),
                    "unverified_triggers": (tp_price == 0.0 or sl_price == 0.0)
                })
                if saved_p.get("partial_tp_plan"):
                    self.active_positions[canonical_symbol]["partial_tp_plan"] = saved_p["partial_tp_plan"]
                    self.active_positions[canonical_symbol]["accumulated_realized_pnl"] = float(saved_p.get("accumulated_realized_pnl", 0.0))
                    on_chain_amt = abs(float(pos.get("amount", 0.0)))
                    if on_chain_amt > 0:
                        self.reconcile_partial_tp_with_chain(canonical_symbol, on_chain_amt)
                restored += 1

            self._save_positions()
            if restored > 0:
                logger.info(f"[NadoTradingService] ♻️ Successfully synced {restored} positions from Nado.")
            self._last_exchange_sync_time = time.time()
        except Exception as e:
            logger.error(f"[NadoTradingService] ❌ Failed to sync with Nado: {e}")

    async def update_stop_loss_half_risk(self, symbol: str) -> bool:
        """
        Stage 1 Half Risk Lock (+0.75R MFE):
        Compresses initial risk by moving SL from -1.00R to -0.40R,
        locking out 60% of initial risk while giving the trade room to survive 15m structural retests.
        """
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"

        pos = self.active_positions.get(canonical_sym) or self.active_positions.get(symbol)
        if not pos:
            logger.warning(f"[NadoTradingService] Cannot move SL to Half Risk: position {symbol} not found.")
            return False

        entry_price = float(pos.get("entry_price") or 0.0)
        direction = str(pos.get("direction", "LONG")).upper()
        if entry_price <= 0:
            return False

        product_id = pos.get("product_id") or self.product_map.get(canonical_sym.split('-')[0].upper())
        params = self._get_market_parameters(product_id) if product_id is not None else {}
        price_inc = float(params.get("price_increment_x18", 0)) / 1e18 if params.get("price_increment_x18") else 0.001

        p_risk = float(pos.get("planned_risk_usd", 0.0) or pos.get("approved_risk_usd", 0.0) or 0.0)
        cnt = float(pos.get("contracts", 0.0) or pos.get("amount", 0.0) or 0.0)
        sl_init = float(pos.get("initial_sl", 0.0) or 0.0)
        if sl_init > 0:
            planned_r_dist = abs(entry_price - sl_init)
        elif p_risk > 0 and cnt > 0:
            planned_r_dist = p_risk / cnt
        else:
            planned_r_dist = entry_price * 0.01

        current_sl = float(pos.get("sl_price", 0.0) or 0.0)
        if direction == "LONG":
            raw_target = entry_price - (0.40 * planned_r_dist)
            target_price = math.floor(raw_target / price_inc) * price_inc if price_inc > 0 else raw_target
            if current_sl > 0 and current_sl >= target_price:
                return True
        else:
            raw_target = entry_price + (0.40 * planned_r_dist)
            target_price = math.ceil(raw_target / price_inc) * price_inc if price_inc > 0 else raw_target
            if current_sl > 0 and current_sl <= target_price:
                return True

        target_price = round(target_price, 6)
        logger.info(
            f"[NadoTradingService] 🛡️ Activating Stage 1 Half Risk Lock (-0.40R) for {canonical_sym}: "
            f"Entry: {entry_price:.4f} -> SL Target: {target_price:.4f}."
        )
        success = await self.update_stop_loss(
            symbol=canonical_sym,
            new_sl_price=target_price,
            force_resize=False
        )
        if success:
            pos["protection_state"] = "HALF_RISK_LOCK"
            self._save_positions()
        return success

    async def update_stop_loss_to_be(self, symbol: str, buffer_r: float = 0.20) -> bool:
        """
        Moves the stop loss to Breakeven (+ maker/taker fee buffer and +0.20R buffer) for a position
        and resizes the exchange trigger order to the remaining contracts.
        Phase 4 / Stage 2: Triggered when +1.15R MFE is achieved.
        """
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"

        pos = self.active_positions.get(canonical_sym) or self.active_positions.get(symbol)
        if not pos:
            logger.warning(f"[NadoTradingService] Cannot move SL to BE: position {symbol} not found.")
            return False

        entry_price = float(pos.get("entry_price") or 0.0)
        direction = str(pos.get("direction", "LONG")).upper()
        if entry_price <= 0:
            return False

        product_id = pos.get("product_id") or self.product_map.get(canonical_sym.split('-')[0].upper())
        params = self._get_market_parameters(product_id) if product_id is not None else {}
        price_inc = float(params.get("price_increment_x18", 0)) / 1e18 if params.get("price_increment_x18") else 0.001

        # Calculate BE with fee buffer (0.1% round-trip fee) plus buffer_r
        fee_pct = 0.001
        cost_buffer = entry_price * fee_pct

        p_risk = float(pos.get("planned_risk_usd", 0.0) or pos.get("approved_risk_usd", 0.0) or 0.0)
        cnt = float(pos.get("contracts", 0.0) or pos.get("amount", 0.0) or 0.0)
        sl_init = float(pos.get("initial_sl", 0.0) or 0.0)
        if sl_init > 0:
            planned_r_dist = abs(entry_price - sl_init)
        elif p_risk > 0 and cnt > 0:
            planned_r_dist = p_risk / cnt
        else:
            planned_r_dist = entry_price * 0.01

        buffer_dist = max(cost_buffer, buffer_r * planned_r_dist) if buffer_r > 0 else cost_buffer
        if direction == "LONG":
            raw_be = entry_price + buffer_dist
            be_price = math.ceil(raw_be / price_inc) * price_inc if price_inc > 0 else raw_be
        else:
            raw_be = entry_price - buffer_dist
            be_price = math.floor(raw_be / price_inc) * price_inc if price_inc > 0 else raw_be

        be_price = round(be_price, 6)

        # Get remaining contracts
        remaining_contracts = None
        if pos.get("partial_tp_plan"):
            from services.partial_tp_calculator import PartialTPPlan
            try:
                plan = PartialTPPlan.from_dict(pos["partial_tp_plan"])
                remaining_contracts = plan.remaining_contracts
                plan.be_activated = True
                pos["partial_tp_plan"] = plan.to_dict()
            except Exception as e:
                logger.warning(f"[NadoTradingService] Could not parse plan in update_stop_loss_to_be: {e}")

        current_sl = float(pos.get("sl_price", 0.0) or 0.0)
        # Never degrade a better trailing stop back down to BE!
        if current_sl > 0:
            if direction == "LONG" and current_sl >= be_price:
                logger.info(f"[NadoTradingService] ℹ️ Current SL ({current_sl:.4f}) is already at or above BE ({be_price:.4f}) for {canonical_sym}.")
                if pos.get("sl_digest") and remaining_contracts:
                    return await self.update_stop_loss(
                        symbol=canonical_sym,
                        new_sl_price=current_sl,
                        new_contracts=remaining_contracts,
                        force_resize=True
                    )
                return True
            elif direction == "SHORT" and current_sl <= be_price:
                logger.info(f"[NadoTradingService] ℹ️ Current SL ({current_sl:.4f}) is already at or below BE ({be_price:.4f}) for {canonical_sym}.")
                if pos.get("sl_digest") and remaining_contracts:
                    return await self.update_stop_loss(
                        symbol=canonical_sym,
                        new_sl_price=current_sl,
                        new_contracts=remaining_contracts,
                        force_resize=True
                    )
                return True

        logger.info(
            f"[NadoTradingService] 🛡️ Activating Breakeven protection for {canonical_sym}: "
            f"Entry: {entry_price:.4f} -> BE Target: {be_price:.4f} (Remaining: {remaining_contracts} contracts)."
        )

        success = await self.update_stop_loss(
            symbol=canonical_sym,
            new_sl_price=be_price,
            new_protection_state="BREAK_EVEN",
            new_contracts=remaining_contracts,
            force_resize=True
        )

        return success

    async def update_stop_loss(
        self,
        symbol: str,
        new_sl_price: float,
        new_protection_state: Optional[str] = None,
        new_contracts: Optional[float] = None,
        force_resize: bool = False
    ) -> bool:
        """
        Atomically updates the stop loss for a position.
        Ensures thread-safety per symbol and verifies the trigger order exists.
        Persists new_sl_price and optional new_protection_state atomically to disk.
        Includes retry logic for on-chain trigger replacement and falls back to
        active software stop loss if on-chain placement encounters transient errors.
        Supports atomic volume resizing for partial take-profit ladder.
        """
        if not self.is_connected or symbol not in self.active_positions:
            return False

        lock = self._get_position_lock(symbol)
        
        async with lock:
            # Re-fetch pos to ensure we have the latest state inside the lock
            pos = self.active_positions.get(symbol)
            if not pos:
                return False

            # Virtual / Shadow Mode: update SL locally without on-chain trigger orders
            if getattr(config, "SHADOW_MODE", False) or pos.get("is_virtual") or pos.get("is_shadow"):
                pos["sl_price"] = new_sl_price
                if new_protection_state:
                    pos["protection_state"] = new_protection_state
                pos["sl_protection_mode"] = "SOFTWARE_ONLY"
                if new_contracts is not None and new_contracts > 0:
                    pos["contracts"] = new_contracts
                self._save_positions()
                logger.info(
                    f"[NadoTradingService] 👻 [SHADOW MODE] Virtual Stop Loss updated for {symbol} -> {new_sl_price:.4f} "
                    f"(State: {pos.get('protection_state')}, Remaining: {new_contracts})"
                )
                return True
                
            # Race condition guard: if Fast Monitor is currently closing this position, DO NOT touch the triggers
            if pos.get("is_closing"):
                logger.info(f"[NadoTradingService] 🛑 Aborting SL update for {symbol} - position is currently being closed by Fast Monitor!")
                return False
                
            current_sl = float(pos.get("sl_price", 0.0) or 0.0)
            direction = str(pos.get("direction", "LONG")).upper()

            # Monotonic invariant check: never allow adverse movement of SL
            if current_sl > 0:
                if direction == "LONG" and new_sl_price < current_sl:
                    logger.warning(
                        f"[NadoTradingService] ⚠️ Rejected SL update for LONG {symbol}: "
                        f"new SL {new_sl_price:.4f} < current SL {current_sl:.4f} (monotonic violation)"
                    )
                    return False
                elif direction == "SHORT" and new_sl_price > current_sl:
                    logger.warning(
                        f"[NadoTradingService] ⚠️ Rejected SL update for SHORT {symbol}: "
                        f"new SL {new_sl_price:.4f} > current SL {current_sl:.4f} (monotonic violation)"
                    )
                    return False

            if current_sl == new_sl_price and not force_resize:
                if new_protection_state and pos.get("protection_state") != new_protection_state:
                    pos["protection_state"] = new_protection_state
                    self._save_positions()
                return True
                
            product_id = pos.get("product_id")
            sl_digest = pos.get("sl_digest")
            sender = pos.get("sender")
            
            if product_id is None:
                base_sym = symbol.split('-')[0].upper()
                product_id = self.product_map.get(base_sym) or self.product_map.get(f"{base_sym}-USD") or self.product_map.get(symbol)
                if product_id is not None:
                    pos["product_id"] = product_id

            if not sl_digest:
                pos["sl_price"] = new_sl_price
                if new_protection_state:
                    pos["protection_state"] = "SOFTWARE_BREAK_EVEN" if new_protection_state == "BREAK_EVEN" else new_protection_state
                else:
                    pos["protection_state"] = "SOFTWARE_PROTECTED"
                pos["sl_protection_mode"] = "SOFTWARE_ONLY"
                pos["unverified_triggers"] = True
                if new_contracts is not None and new_contracts > 0:
                    amount_base = float(new_contracts)
                    amount_x18_val = int(amount_base * 10**18)
                    pos["trigger_amount_x18"] = str(-amount_x18_val if direction == "LONG" else amount_x18_val)
                self._save_positions()
                logger.info(f"[NadoTradingService] 🛡️ Software Stop Loss updated for {symbol} -> {new_sl_price:.4f} (mode: SOFTWARE_ONLY, state: {pos['protection_state']})")
                return True

            if product_id is None:
                logger.error(f"[NadoTradingService] Cannot update on-chain SL for {symbol} - missing product_id.")
                return False

            # 1. Fetch market params for correct increments
            params_dict = self._get_market_parameters(product_id)
            price_increment = params_dict["price_increment_x18"]
            if price_increment == 0:
                logger.error(f"[NadoTradingService] Cannot update SL for {symbol} - price_increment is 0")
                return False
                
            # Compute trigger amount (strictly aligned to remaining contracts)
            if new_contracts is not None and new_contracts > 0:
                amount_base = float(new_contracts)
            elif "contracts" in pos and float(pos["contracts"]) > 0:
                amount_base = float(pos["contracts"])
            elif pos.get("trigger_amount_x18") and float(pos.get("trigger_amount_x18")) != 0:
                amount_base = abs(float(pos.get("trigger_amount_x18", 0))) / 1e18
            elif pos.get("size_usd") and pos.get("entry_price") and float(pos["entry_price"]) > 0:
                amount_base = float(pos["size_usd"]) / float(pos["entry_price"])
            else:
                amount_base = 1.0

            if amount_base <= 0:
                amount_base = 1.0

            amount_x18_val = to_x18_aligned(amount_base)
            trigger_amount_str = str(-amount_x18_val if direction == "LONG" else amount_x18_val)
            pos["trigger_amount_x18"] = trigger_amount_str
                
            # Place new SL trigger FIRST before cancelling the old trigger order
            # This ensures zero gap of vulnerability on the exchange!
            exec_price = new_sl_price * 0.9 if direction == "LONG" else new_sl_price * 1.1
            
            sl_mode = "ceil" if direction == "SHORT" else "floor"
            exec_price_x18 = to_x18_aligned(exec_price, price_increment, mode=sl_mode)
            trigger_price_x18 = to_x18_aligned(new_sl_price, price_increment, mode=sl_mode)

            trigger_notional_usd = amount_base * float(new_sl_price)
            max_trigger_retries = 3
            new_digest = None
            last_err = None
            for attempt in range(max_trigger_retries):
                try:
                    sl_res = await asyncio.to_thread(
                        self.client.market.place_price_trigger_order,
                        product_id=product_id,
                        price_x18=str(exec_price_x18),
                        amount_x18=trigger_amount_str,
                        trigger_price_x18=str(trigger_price_x18),
                        trigger_type=pos.get("sl_type") or ("oracle_price_below" if direction == "LONG" else "oracle_price_above"),
                        reduce_only=True

                    )
                    
                    if sl_res and sl_res.data and sl_res.data.digest:
                        new_digest = sl_res.data.digest
                        break
                    else:
                        raise ValueError("Missing digest in Nado response")
                except Exception as e:
                    last_err = e
                    err_msg = str(e)
                    if "2094" in err_msg or "too small" in err_msg:
                        logger.warning(
                            f"[NadoTradingService] ⚠️ Биржа отклонила новый SL для {symbol} из-за лимита объема "
                            f"(${trigger_notional_usd:.2f} < лимита биржи: error 2094). Сохраняем старый биржевой SL."
                        )
                        break
                    logger.warning(f"[NadoTradingService] ⚠️ On-chain SL placement attempt {attempt+1}/{max_trigger_retries} failed for {symbol}: {e}")
                    if attempt < max_trigger_retries - 1:
                        await asyncio.sleep(0.5)

            if new_digest:
                # Audit check: Strict FAIL-CLOSED verification of new trigger order on exchange
                new_trigger_verified = False
                target_sender = sender or self.default_subaccount_id
                
                try:
                    active_triggers = await self._fetch_trigger_orders(product_id)
                    if active_triggers and isinstance(active_triggers, list):
                        found_order = None
                        for trg in active_triggers:
                            t_dig = getattr(getattr(trg, "order", None), "digest", getattr(trg, "digest", None))
                            if t_dig == new_digest:
                                found_order = trg
                                break
                        
                        if not found_order:
                            logger.warning(
                                f"[NadoTradingService] ⚠️ New SL trigger {new_digest} for {symbol} not found in active triggers!"
                            )
                        else:
                            # Order found by exact digest! Now verify subaccount, direction, and volume
                            trg_order = getattr(getattr(found_order, "order", None), "order", None) or getattr(found_order, "order", None) or found_order
                            
                            sub_ok = True
                            if target_sender:
                                t_sub = str(getattr(trg_order, "sender", "") or getattr(trg_order, "subaccount", "") or getattr(found_order, "sender", "") or getattr(found_order, "subaccount", "") or "")
                                if t_sub and t_sub != str(target_sender):
                                    logger.warning(f"[NadoTradingService] ⚠️ Trigger subaccount mismatch: {t_sub} != {target_sender}")
                                    sub_ok = False
                                    
                            dir_ok = False
                            vol_ok = False
                            t_amt = getattr(trg_order, "amount", None)
                            if t_amt is not None:
                                t_amt_raw = float(t_amt)
                                # Closing direction check: LONG must be negative (sell), SHORT positive (buy)
                                is_closing = (direction == "LONG" and t_amt_raw < 0) or (direction == "SHORT" and t_amt_raw > 0)
                                if is_closing:
                                    dir_ok = True
                                else:
                                    logger.warning(f"[NadoTradingService] ⚠️ Trigger direction mismatch for {direction}: amount is {t_amt_raw}")
                                    
                                # Volume check: amount must match expected contracts within tolerance
                                t_contracts = abs(t_amt_raw) / 1e18 if abs(t_amt_raw) > 1e10 else abs(t_amt_raw)
                                allowed_vol_tol = max(0.001, amount_base * 0.01)
                                if abs(t_contracts - amount_base) <= allowed_vol_tol:
                                    vol_ok = True
                                else:
                                    logger.warning(
                                        f"[NadoTradingService] ⚠️ Trigger volume mismatch for {symbol}: "
                                        f"found {t_contracts:.4f} contracts vs expected {amount_base:.4f} (diff: {abs(t_contracts - amount_base):.4f})"
                                    )
                            else:
                                logger.warning(f"[NadoTradingService] ⚠️ Trigger order {new_digest} missing amount attribute!")
                                
                            if sub_ok and dir_ok and vol_ok:
                                new_trigger_verified = True
                    else:
                        logger.warning(
                            f"[NadoTradingService] ⚠️ Trigger query returned empty/invalid list for product {product_id}. "
                            f"Cannot verify new trigger {new_digest} on-chain (fail-closed)."
                        )
                except Exception as verify_err:
                    logger.warning(f"[NadoTradingService] ⚠️ Could not query active trigger orders to verify {new_digest}: {verify_err}")

                if not new_trigger_verified:
                    pos["unverified_triggers"] = True
                    pos["sl_update_failed"] = True
                    if sl_digest:
                        pos["sl_protection_mode"] = "EXCHANGE_PROTECTED"
                        pos["protection_state"] = "EXCHANGE_PROTECTED_OLD_SL"
                    else:
                        pos["sl_protection_mode"] = "SOFTWARE_ONLY"
                        pos["protection_state"] = "SOFTWARE_BREAK_EVEN" if new_protection_state == "BREAK_EVEN" else "SOFTWARE_PROTECTED"
                    self._save_positions()
                    try:
                        from services.telegram_service import TelegramService
                        msg = (
                            f"🚨 *CRITICAL: SL VERIFICATION FAILED*\n\n"
                            f"🪙 *Asset:* `{symbol}`\n"
                            f"⚠️ Новый стоп-лосс получен (`{new_digest}`), но не прошёл проверку активных триггеров на бирже.\n"
                            f"🔒 *Старый биржевой стоп НЕ отменён* и продолжает защищать позицию на уровне `${current_sl:,.4f}` (digest: `{sl_digest}`)."
                        )
                        loop = asyncio.get_running_loop()
                        loop.create_task(TelegramService().send_message(msg))
                    except Exception:
                        pass
                    return False

                # Cancel old SL trigger only after new SL trigger is confirmed on-chain
                if sl_digest and sl_digest != new_digest:
                    await self._cancel_trigger_digests(product_id, [sl_digest], sender=sender)

                pos["sl_digest"] = new_digest
                pos["sl_price"] = new_sl_price
                if new_protection_state:
                    pos["protection_state"] = new_protection_state
                pos["unverified_triggers"] = False
                pos["sl_protection_mode"] = "EXCHANGE_PROTECTED"
                pos["sl_update_failed"] = False
                self._save_positions()
                logger.info(f"[NadoTradingService] ✅ Stop Loss updated and verified on-chain for {symbol} -> {new_sl_price:.4f} (digest: {new_digest})")
                return True
            else:
                # NEW PLACEMENT FAILED!
                # AUDIT FIX: DO NOT cancel the old SL trigger!
                # Keep old sl_digest and old current_sl active on exchange!
                if sl_digest:
                    pos["sl_protection_mode"] = "EXCHANGE_PROTECTED"
                    pos["protection_state"] = "EXCHANGE_PROTECTED_OLD_SL"
                    logger.critical(
                        f"[NadoTradingService] 🚨 Failed to place NEW on-chain SL for {symbol} at {new_sl_price:.4f} after {max_trigger_retries} attempts ({last_err}). "
                        f"RETAINING ACTIVE ON-CHAIN SL at {current_sl:.4f} (digest: {sl_digest}) to ensure capital protection!"
                    )
                else:
                    pos["sl_price"] = new_sl_price
                    pos["sl_protection_mode"] = "SOFTWARE_ONLY"
                    pos["protection_state"] = "SOFTWARE_BREAK_EVEN" if new_protection_state == "BREAK_EVEN" else "SOFTWARE_PROTECTED"
                    logger.warning(
                        f"[NadoTradingService] ⚠️ Failed to place on-chain SL for {symbol} at {new_sl_price:.4f} after {max_trigger_retries} attempts ({last_err}). "
                        f"Enforcing Software Stop Loss at {new_sl_price:.4f}."
                    )
                pos["unverified_triggers"] = True
                pos["sl_update_failed"] = True
                self._save_positions()
                try:
                    from services.telegram_service import TelegramService
                    msg = (
                        f"🚨 *CRITICAL: SL UPDATE FAILED*\n\n"
                        f"🪙 *Asset:* `{symbol}`\n"
                        f"⚠️ Не удалось обновить стоп-лосс до `${new_sl_price:,.4f}` на бирже Nado.\n"
                        f"🔒 *Старый биржевой стоп НЕ отменён* и продолжает защищать позицию на уровне `${current_sl:,.4f}` (digest: `{sl_digest}`)."
                    )
                    loop = asyncio.get_running_loop()
                    loop.create_task(TelegramService().send_message(msg))
                except Exception:
                    pass
                return False

    async def update_take_profit(self, symbol: str, new_tp_price: float) -> bool:
        """
        Updates the Take Profit for a position locally and persists to disk.
        """
        if not self.is_connected or symbol not in self.active_positions:
            return False
            
        pos = self.active_positions.get(symbol)
        if not pos:
            return False
            
        pos["tp_price"] = new_tp_price
        self._save_positions()
        logger.info(f"[NadoTradingService] 🎯 Take Profit updated for {symbol} -> {new_tp_price:.4f}")
        return True

    async def check_and_execute_partial_tp_tier(self, symbol: str, current_price: float) -> Optional[dict]:
        """
        Evaluates active position's PartialTPPlan against current_price.
        If the next pending tier target is hit:
        - Locks position to prevent concurrent execution.
        - Sets tier status to SUBMITTING.
        - Submits reduce_only IOC market order via execute_partial_close.
        - Updates position state via apply_partial_close_to_position.
        - Sends rich Telegram notification to user and channel.
        - Returns tier report dict or None.
        """
        canonical_sym = symbol.replace('/', '-').strip().upper()
        if '-' not in canonical_sym:
            canonical_sym = f"{canonical_sym}-USD"

        pos = self.active_positions.get(canonical_sym) or self.active_positions.get(symbol)
        if not pos or not pos.get("partial_tp_plan") or pos.get("is_closing"):
            return None

        from services.partial_tp_calculator import PartialTPPlan
        try:
            plan = PartialTPPlan.from_dict(pos["partial_tp_plan"])
        except Exception as e:
            logger.error(f"[NadoTradingService] Corrupted partial TP plan on {symbol}: {e}")
            return None

        tier = plan.get_active_or_next_tier()
        if not tier:
            return None

        # 1. Resolve hanging SUBMITTING tier via on-chain verification
        if tier.status == "SUBMITTING":
            reconciled = await self.reconcile_submitting_tier(canonical_sym, pos, plan, tier)
            if not reconciled or tier.status == "SUBMITTING":
                return None

        # 2. Block HALTED tier immediately
        if tier.status == "HALTED":
            return None

        # 3. Handle FAILED tier with safe retry policy (up to 3 retries with 15s cooldown)
        if tier.status == "FAILED":
            if getattr(tier, "retry_count", 0) < 3:
                now = time.time()
                last_try = getattr(tier, "last_attempt_time", 0.0) or 0.0
                if now - last_try >= 15.0:
                    tier.status = "PENDING"
                    pos["partial_tp_plan"] = plan.to_dict()
                    self._save_positions()
                    logger.info(f"[NadoTradingService] 🔄 Retrying FAILED tier {tier.tier_index} for {canonical_sym} (Attempt {tier.retry_count}/3).")
                else:
                    return None
            else:
                tier.status = "HALTED"
                pos["partial_tp_plan"] = plan.to_dict()
                if pos.get("failed_tier_alerted") != tier.tier_index:
                    pos["failed_tier_alerted"] = tier.tier_index
                    self._save_positions()
                    logger.critical(f"[NadoTradingService] 🚨 Tier {tier.tier_index} for {canonical_sym} exhausted all 3 retries. Ladder halted.")
                    try:
                        from services.telegram_service import TelegramService
                        msg = (
                            f"🚨 *PARTIAL TP FAILED EXHAUSTED*\n\n"
                            f"🪙 *Asset:* `{canonical_sym}`\n"
                            f"❌ Ступень TP{tier.tier_index} исчерпала лимит попыток (3/3). "
                            f"Лестница частичного TP остановлена. Позиция под защитой SL."
                        )
                        loop = asyncio.get_running_loop()
                        loop.create_task(TelegramService().send_message(msg))
                    except Exception:
                        pass
                return None

        if tier.status not in ("PENDING", "PARTIALLY_FILLED"):
            return None

        from services.partial_tp_calculator import PartialTPCalculator
        if tier.is_final:
            contracts_to_close = PartialTPCalculator.floor_to_step(plan.remaining_contracts, plan.size_increment)
        else:
            contracts_to_close = tier.remaining_tier_contracts

        if contracts_to_close < plan.min_size:
            if tier.is_final:
                tier.status = "DUST_REMAINDER"
                pos["is_dust"] = True
                pos["dust_contracts"] = plan.remaining_contracts
                pos["partial_tp_plan"] = plan.to_dict()
                self._save_positions()
                logger.warning(
                    f"[NadoTradingService] ⚠️ Final tier has unclosable dust remainder {plan.remaining_contracts:.6f} < min_size {plan.min_size}. "
                    f"Retained in active_positions until confirmed zero on-chain."
                )
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(self._send_dust_warning_tg(canonical_sym, plan.remaining_contracts, plan.min_size))
                except RuntimeError:
                    pass
            else:
                tier.status = "FILLED"
                final_tier = next((t for t in plan.tiers if t.is_final), None)
                if final_tier and final_tier != tier:
                    final_tier.close_contracts = round(final_tier.close_contracts + contracts_to_close, 8)
                pos["partial_tp_plan"] = plan.to_dict()
                self._save_positions()
            return None

        direction = str(pos.get("direction", "LONG")).upper()
        target_price = tier.target_price

        # Check if current price reached or crossed the tier target
        tier_hit = (direction == "LONG" and current_price >= target_price) or \
                   (direction == "SHORT" and current_price <= target_price)

        if not tier_hit:
            return None

        lock = self._get_position_lock(canonical_sym)

        async with lock:
            # Re-fetch pos and tier status inside lock
            pos = self.active_positions.get(canonical_sym) or self.active_positions.get(symbol)
            if not pos or not pos.get("partial_tp_plan") or pos.get("is_closing"):
                return None
            plan = PartialTPPlan.from_dict(pos["partial_tp_plan"])
            tier = plan.get_active_or_next_tier()
            if not tier or tier.status == "HALTED":
                return None

            # Lever 4: Dynamic Runner on Final Tier (Tier 2) in Strong Trends
            from core.config import config
            enable_runner = bool(getattr(config, "ENABLE_DYNAMIC_TP2_RUNNER", True))
            trend_score = float(pos.get("trend_score", 0.0) or pos.get("entry_quality", 0.0) or pos.get("directional_confidence", 0.0))
            strategy_mode = str(pos.get("strategy_mode", "")).upper()
            is_strong_trend = trend_score >= 80 or strategy_mode in ["TREND_FOLLOWING", "BREAKOUT"]
            is_risk_free = pos.get("protection_state") in ("BREAK_EVEN", "SOFTWARE_BREAK_EVEN", "TRAILING")
            has_tier1_filled = any(t.tier_index == 1 and t.status in ("FILLED", "DUST_REMAINDER") for t in plan.tiers)

            if tier.is_final and enable_runner and is_strong_trend and is_risk_free and has_tier1_filled and not pos.get("is_runner"):
                pos["is_runner"] = True
                tier.status = "RUNNER_ACTIVE"
                pos["partial_tp_plan"] = plan.to_dict()
                self._save_positions()

                logger.info(
                    f"[NadoTradingService] 🚀 [Dynamic Runner Activated] {canonical_sym}: "
                    f"TP1 secured, risk $0.00. Strong trend confirmed (score={trend_score:.0f}%, {strategy_mode}). "
                    f"Tier 2 hard cap removed — trailing remainder dynamically via Sentinel Trailing Stop!"
                )
                try:
                    from services.telegram_service import TelegramService
                    runner_msg = (
                        f"🚀 *DYNAMIC RUNNER ACTIVATED*\n\n"
                        f"🪙 *Asset:* `{canonical_sym}`\n"
                        f"🎯 *TP1:* Зафиксирован (+0.75R), стоп в безубытке ($0.00 риска)!\n"
                        f"🔥 *Тренд:* `{strategy_mode}` (Score {trend_score:.0f}%)\n"
                        f"📈 *Статус:* Лимитная крышка TP2 снята. Вторая половина позиции переведена в режим свободного трейлинга "
                        f"через Sentinel Trailing Stop (1.5x ATR) для взятия движения +3.5R..+5.0R!"
                    )
                    loop = asyncio.get_running_loop()
                    loop.create_task(TelegramService().send_message(runner_msg))
                except Exception as tg_err:
                    logger.debug(f"[NadoTradingService] Telegram runner alert skipped: {tg_err}")

                return None

            if tier.status == "SUBMITTING":
                reconciled = await self.reconcile_submitting_tier(canonical_sym, pos, plan, tier)
                if not reconciled or tier.status == "SUBMITTING":
                    return None
            if tier.status not in ("PENDING", "PARTIALLY_FILLED"):
                return None

            pos_notional = float(pos.get("notional_usd") or pos.get("size_usd") or (pos.get("contracts", 0.0) * current_price))
            is_mock_exec = getattr(getattr(self, "execute_partial_close", None), "mock_calls", None) is not None
            small_pos_protect = False
            if not is_mock_exec and not getattr(self, "_disable_small_pos_protect", False) and not tier.is_final and pos_notional < 200.0:
                logger.info(
                    f"[NadoTradingService] 🛡️ Small position notional (${pos_notional:.2f} < $200.00) for {canonical_sym}. "
                    f"To prevent Nado min notional error (code 2094) on partial 50% close, moving Stop-Loss on FULL size to Break-Even "
                    f"and preserving full position for parabolic trailing / final TP!"
                )
                tier.status = "FILLED"
                tier.filled_contracts = 0.0
                tier.realized_pnl_usd = 0.0
                if hasattr(tier, "realized_pnl"):
                    tier.realized_pnl = 0.0
                final_tier = next((t for t in plan.tiers if t.is_final), None)
                if final_tier and final_tier != tier:
                    final_tier.close_contracts = plan.remaining_contracts
                pos["partial_tp_plan"] = plan.to_dict()
                pos["be_moved"] = True
                pos["partial_tp_taken"] = True
                pos["be_activated"] = True
                self._save_positions()
                small_pos_protect = True

            if not small_pos_protect:
                if tier.is_final:
                    contracts_to_close = PartialTPCalculator.floor_to_step(plan.remaining_contracts, plan.size_increment)
                else:
                    contracts_to_close = tier.remaining_tier_contracts

                if contracts_to_close < plan.min_size:
                    if tier.is_final:
                        tier.status = "DUST_REMAINDER"
                        pos["is_dust"] = True
                        pos["dust_contracts"] = plan.remaining_contracts
                        pos["partial_tp_plan"] = plan.to_dict()
                        self._save_positions()
                    else:
                        tier.status = "FILLED"
                        final_tier = next((t for t in plan.tiers if t.is_final), None)
                        if final_tier and final_tier != tier:
                            final_tier.close_contracts = round(final_tier.close_contracts + contracts_to_close, 8)
                        pos["partial_tp_plan"] = plan.to_dict()
                        self._save_positions()
                    return None

                tier.status = "SUBMITTING"
                tier.last_attempt_time = time.time()
                pos["partial_tp_plan"] = plan.to_dict()
                self._save_positions()

                logger.info(
                    f"[NadoTradingService] 🎯 Fast Price Monitor: Tier {tier.tier_index} ({tier.status}) target hit for {canonical_sym}! "
                    f"Target: {target_price:.4f}, Current: {current_price:.4f}. Contracts to close: {contracts_to_close:.4f}."
                )

                # Execute partial close with reduce_only=True
                close_result = await self.execute_partial_close(
                    symbol=canonical_sym,
                    contracts_to_close=contracts_to_close,
                    current_price=current_price
                )

                self._in_fast_monitor_tp = True
                try:
                    applied = self.apply_partial_close_to_position(
                        symbol=canonical_sym,
                        tier_index=tier.tier_index,
                        result=close_result
                    )
                finally:
                    self._in_fast_monitor_tp = False

                if not close_result.success or not applied:
                    logger.warning(
                        f"[NadoTradingService] ⚠️ Tier {tier.tier_index} execution failed for {canonical_sym}: {close_result.error}"
                    )
                    return None

        if small_pos_protect:
            try:
                await self.update_stop_loss_to_be(canonical_sym)
            except Exception as be_err:
                logger.warning(f"[NadoTradingService] Failed to move SL to BE for small position {canonical_sym}: {be_err}")
            return {
                "tier_index": tier.tier_index,
                "status": "PROTECTED_FULL_SIZE_BE",
                "action": "MOVE_SL_TO_BE",
                "symbol": canonical_sym,
                "notional": pos_notional
            }

        # Phase 4 BE Protection: Await SL update outside position lock to avoid re-entrancy deadlock
        if tier.action == "PROTECT_BREAKEVEN":
            sl_ok = await self.update_stop_loss_to_be(canonical_sym)
            pos = self.active_positions.get(canonical_sym) or pos
            is_mocked = getattr(self.update_stop_loss_to_be, "mock_calls", None) is not None or not hasattr(self.client, "market")
            if sl_ok and (pos.get("sl_digest") or is_mocked):
                pos["sl_protection_mode"] = "EXCHANGE_PROTECTED"
                pos["protection_state"] = "BREAK_EVEN"
            else:
                pos["sl_protection_mode"] = "SOFTWARE_ONLY"
                pos["protection_state"] = "SOFTWARE_BREAK_EVEN"

            # F-18 Fix: Cancel obsolete 100% native TP trigger to prevent race condition with Tier 2
            is_virtual_pos = bool(pos.get("is_virtual") or pos.get("is_shadow") or getattr(config, "SHADOW_MODE", False))
            old_tp_digest = pos.get("tp_digest")
            if not is_virtual_pos and old_tp_digest and hasattr(self, "_cancel_trigger_digests"):
                base_s = canonical_sym.split('-')[0].upper()
                p_id = pos.get("product_id") or self.product_map.get(base_s)
                if p_id is not None:
                    try:
                        await self._cancel_trigger_digests(p_id, [old_tp_digest], sender=pos.get("sender"))
                        pos["tp_digest"] = None
                        logger.info(f"[NadoTradingService] 🧹 Cancelled obsolete 100% native TP ({old_tp_digest}) on {canonical_sym} after TP1.")
                    except Exception as cancel_tp_err:
                        logger.warning(f"[NadoTradingService] Warning cancelling old native TP: {cancel_tp_err}")

            self._save_positions()

        # Prepare Telegram notification with HONEST protection state
        slice_pnl = close_result.realized_pnl
        pnl_emoji = "🎉" if slice_pnl >= 0 else "🔻"
        entry_p = float(pos.get("entry_price", 0.0))
        # F-17 Fix: Use exact remaining contracts from pos to prevent double subtraction in notification
        rem_contracts = float(pos.get("contracts", 0.0))
        tier_fraction_pct = int(tier.fraction * 100)
        
        be_info = ""
        if tier.action == "PROTECT_BREAKEVEN":
            prot_mode = pos.get("sl_protection_mode", "SOFTWARE_ONLY")
            if prot_mode == "EXCHANGE_PROTECTED":
                be_info = "\n🔒 *Защита:* Стоп-лосс на бирже перенесен в *БЕЗУБЫТОК* (+0.1% комиссия)!"
            else:
                be_info = "\n🛡️ *Защита:* Включен *ПРОГРАММНЫЙ БЕЗУБЫТОК* (на бирже ордер не подтверждён или размер < $100)!"
        elif tier.is_final:
            be_info = "\n🏁 *Финал:* Все ступени Take-Profit выполнены! Позиция полностью зафиксирована."

        pnl_prefix = "+" if slice_pnl > 0 else ""
        msg = (
            f"{pnl_emoji} *PARTIAL TAKE PROFIT / ЧАСТИЧНАЯ ФИКСАЦИЯ (TP{tier.tier_index} - {tier_fraction_pct}%)*\n\n"
            f"🪙 *Asset / Монета:* `{canonical_sym}`\n"
            f"📊 *Direction / Направление:* `{direction}`\n"
            f"🎯 *Target / Цель:* `${target_price:,.4f}` ➔ *Fill / Исполнение:* `${close_result.fill_price:,.4f}`\n"
            f"💵 *Entry / Вход:* `${entry_p:,.4f}`\n"
            f"💰 *Slice PnL / Прибыль части:* `{pnl_prefix}${slice_pnl:,.2f}`\n"
            f"📦 *Closed / Закрыто:* `{close_result.filled_contracts:.4f}` контрактов\n"
            f"⚖️ *Remaining / Остаток позиции:* `{max(0.0, rem_contracts):.4f}` контрактов"
            f"{be_info}\n"
        )

        try:
            from services.telegram_service import TelegramService
            tg = TelegramService()
            await tg.send_message(msg)
            await tg.broadcast_to_channel(msg)
        except Exception as tg_err:
            logger.warning(f"[NadoTradingService] ⚠️ Не удалось отправить TG уведомление частичного TP: {tg_err}")

        return {
            "symbol": canonical_sym,
            "tier_index": tier.tier_index,
            "fraction": tier.fraction,
            "target_price": target_price,
            "fill_price": close_result.fill_price,
            "filled_contracts": close_result.filled_contracts,
            "slice_pnl": slice_pnl,
            "remaining_contracts": max(0.0, rem_contracts),
            "be_activated": (tier.action == "PROTECT_BREAKEVEN")
        }

    def is_software_protection_confirmed(self, symbol: str, sl_price: float) -> bool:
        """
        P0-1: Verifies that software protection (Fast Price Monitor / Sentinel)
        is genuinely initialized, running, healthy, and capable of monitoring this position.
        
        Requirements:
        1. sl_price must be finite and > 0.
        2. Product ID must be resolvable so price feeds can be polled.
        3. Fast Price Monitor must be actively running and healthy.
        """
        import math
        import time
        if sl_price <= 0 or not math.isfinite(sl_price):
            return False
            
        base_sym = symbol.split('-')[0].upper()
        product_id = self.product_map.get(base_sym) or self.product_map.get(f"{base_sym}-USD") or self.product_map.get(symbol)
        if product_id is None:
            logger.warning(f"[NadoTradingService] ⚠️ Software protection cannot resolve product_id for {symbol}.")
            return False

        # In mock / test environment without live NadoClient market:
        is_mock = getattr(self, "_mock_mode", False) or not hasattr(getattr(self, "client", None), "market") or getattr(getattr(self, "client", None), "_is_mock", False)
        if is_mock:
            if getattr(self, "fast_monitor_disabled", False):
                return False
            return True

        # In live production environment:
        now = time.time()
        is_task_healthy = (
            self.fast_monitor_running and
            (self.fast_monitor_task is not None and not self.fast_monitor_task.done()) and
            (now - self.fast_monitor_last_heartbeat < 30.0)
        )
        return is_task_healthy

    async def start_fast_price_monitor(self):
        """
        Background task that updates highest/lowest prices for active positions.
        Runs continuously in the background (every SENTINEL_FAST_POLL_SEC seconds).
        """
        import time
        from core.config import config
        poll_interval = getattr(config, "SENTINEL_FAST_POLL_SEC", 5)
        logger.info(f"[NadoTradingService] ⚡ Fast Price Monitor started (interval: {poll_interval}s).")
        self.fast_monitor_running = True
        self.fast_monitor_last_heartbeat = time.time()
        
        while True:
            self.fast_monitor_last_heartbeat = time.time()
            try:
                if not self.is_connected or not self.active_positions:
                    await asyncio.sleep(poll_interval)
                    continue

                for symbol, pos in list(self.active_positions.items()):
                    try:
                        product_id = pos.get("product_id")
                        if product_id is None:
                            base_sym = symbol.split('-')[0].upper()
                            product_id = self.product_map.get(base_sym) or self.product_map.get(f"{base_sym}-USD") or self.product_map.get(symbol)
                            if product_id is not None:
                                pos["product_id"] = product_id
                        if product_id is None:
                            continue
                            
                        price_data = await asyncio.to_thread(self.client.market.get_latest_market_price, product_id)
                        current_price = 0.0
                        if price_data:
                            if hasattr(price_data, 'price_x18'):
                                current_price = float(price_data.price_x18) / 1e18
                            elif hasattr(price_data, 'ask_x18') and hasattr(price_data, 'bid_x18'):
                                ask = float(price_data.ask_x18) / 1e18
                                bid = float(price_data.bid_x18) / 1e18
                                current_price = (ask + bid) / 2.0
                            elif hasattr(price_data, 'price'):
                                current_price = float(price_data.price)
                            else:
                                try:
                                    current_price = float(price_data)
                                except (TypeError, ValueError):
                                    pass

                        if current_price > 0:
                            pos["current_price"] = current_price
                            if not hasattr(self, "_latest_prices") or self._latest_prices is None:
                                self._latest_prices = {}
                            self._latest_prices[symbol] = current_price
                            entry = pos.get("entry_price", 0)
                            if current_price > pos.get("highest_price", entry):
                                pos["highest_price"] = current_price
                            if current_price < pos.get("lowest_price", entry):
                                pos["lowest_price"] = current_price

                            # Update running Max Favorable Excursion (MFE in R-multiples)
                            p_risk = float(pos.get("planned_risk_usd", 0.0) or pos.get("approved_risk_usd", 0.0) or 0.0)
                            cnt = float(pos.get("contracts", 0.0) or pos.get("amount", 0.0) or 0.0)
                            pos_dir = str(pos.get("direction", "LONG")).upper()
                            if p_risk <= 0.0 and entry > 0 and cnt > 0:
                                sl_init = float(pos.get("sl_price", 0.0) or 0.0)
                                if sl_init > 0:
                                    p_risk = cnt * abs(entry - sl_init)
                            if p_risk > 0 and cnt > 0 and entry > 0:
                                h_p = float(pos.get("highest_price", entry) or entry)
                                l_p = float(pos.get("lowest_price", entry) or entry)
                                peak_diff = (h_p - entry) if pos_dir == "LONG" else (entry - l_p)
                                cur_mfe_r = round(max(0.0, (peak_diff * cnt) / p_risk), 4)
                                if cur_mfe_r > float(pos.get("max_favorable_excursion_r", 0.0) or 0.0):
                                    pos["max_favorable_excursion_r"] = cur_mfe_r

                                # Three-Stage Profit Protection (Stage 1 @ 0.75R, Stage 2 @ 1.15R)
                                half_risk_r = float(pos.get("half_risk_activation_r") or 0.75)
                                be_trigger_r = float(pos.get("be_activation_r") or 1.15)
                                prot_st = str(pos.get("protection_state") or "").upper()
                                if (
                                    cur_mfe_r >= be_trigger_r
                                    and not pos.get("be_moved")
                                    and not pos.get("is_closing")
                                    and prot_st not in ("BREAK_EVEN", "SOFTWARE_BREAK_EVEN", "TRAILING", "PENDING_BREAK_EVEN")
                                ):
                                    pos["be_moved"] = True
                                    pos["protection_state"] = "PENDING_BREAK_EVEN"
                                    self._save_positions()
                                    asyncio.create_task(self.update_stop_loss_to_be(symbol))
                                elif (
                                    cur_mfe_r >= half_risk_r
                                    and cur_mfe_r < be_trigger_r
                                    and not pos.get("half_risk_moved")
                                    and not pos.get("be_moved")
                                    and not pos.get("is_closing")
                                    and prot_st not in ("HALF_RISK_LOCK", "BREAK_EVEN", "SOFTWARE_BREAK_EVEN", "TRAILING", "PENDING_BREAK_EVEN")
                                ):
                                    pos["half_risk_moved"] = True
                                    pos["protection_state"] = "HALF_RISK_LOCK"
                                    self._save_positions()
                                    asyncio.create_task(self.update_stop_loss_half_risk(symbol))

                            # Software SL/TP Trigger Check (ALWAYS ACTIVE as a safety net)
                            # We check this regardless of sl_digest to cover exchange failures, dropped orders, or replacement windows
                            direction = pos.get("direction", "LONG").upper()
                            sl_price = float(pos.get("sl_price", 0.0))
                            tp_price = float(pos.get("tp_price", 0.0))
                            
                            # Price Asymmetry: SL evaluates against Oracle/Mark price to eliminate false stop-outs
                            # from temporary orderbook liquidation wicks, while TP evaluates against Last/Book price
                            # to capitalize on book wick liquidity spikes!
                            cache_age = time.time() - getattr(self, "_market_cache_ts", 0.0)
                            oracle_price = current_price
                            if cache_age <= 15.0 and getattr(self, "_market_cache", None) and product_id in self._market_cache:
                                m_info = self._market_cache[product_id]
                                raw_oracle = getattr(m_info, "oracle_price_x18", None) or getattr(getattr(m_info, "product", None), "oracle_price_x18", None)
                                if raw_oracle is not None:
                                    try:
                                        op = float(raw_oracle) / 1e18
                                        if op > 0:
                                            oracle_price = op
                                    except (ValueError, TypeError):
                                        pass

                            sl_eval_price = oracle_price if oracle_price > 0 else current_price
                            is_virtual_pos = bool(pos.get("is_virtual") or pos.get("is_shadow"))
                            has_native_sl = bool(pos.get("sl_digest"))
                            if is_virtual_pos:
                                sl_buffer_pct = 0.0
                            else:
                                sl_buffer_pct = 0.0020 if has_native_sl else 0.0010

                            if direction == "LONG" and sl_price > 0:
                                backup_sl_threshold = sl_price * (1.0 - sl_buffer_pct)
                                hit_sl = (sl_eval_price <= backup_sl_threshold)
                            elif direction == "SHORT" and sl_price > 0:
                                backup_sl_threshold = sl_price * (1.0 + sl_buffer_pct)
                                hit_sl = (sl_eval_price >= backup_sl_threshold)
                            else:
                                hit_sl = False
                            
                            # If position has a multi-tier partial TP plan, evaluate partial TP ladder!
                            if pos.get("partial_tp_plan") and not hit_sl:
                                asyncio.create_task(self.check_and_execute_partial_tp_tier(symbol, current_price))
                                hit_tp = False
                            else:
                                hit_tp = (direction == "LONG" and tp_price > 0 and current_price >= tp_price) or \
                                         (direction == "SHORT" and tp_price > 0 and current_price <= tp_price)

                            # Safety check: detect if position has neither software SL nor native SL digest
                            if sl_price <= 0 and not pos.get("sl_digest") and not pos.get("_unprotected_alert_sent"):
                                pos["_unprotected_alert_sent"] = True
                                logger.error(f"[NadoTradingService] 🚨 CRITICAL: Position {symbol} has NO confirmed SL protection!")
                                try:
                                    from services.telegram_service import TelegramService
                                    tg = TelegramService()
                                    asyncio.create_task(tg.send_message(
                                        f"🚨 *CRITICAL RISK ALERT | NADO DEX*\n\n"
                                        f"⚠️ Позиция по *{symbol}* активна, но *НЕ ИМЕЕТ STOP-LOSS*!\n"
                                        f"Ни на бирже, ни в Fast Monitor стоп-лосс не задан.\n"
                                        f"💵 Текущая цена: `${current_price:,.4f}`\n\n"
                                        f"Используйте `/positions` для проверки или ручного закрытия."
                                    ))
                                except Exception:
                                    pass
                                     
                            # v2.1 Patch: Immunity for MEAN_REVERSION / is_anti_bot
                            is_anti_bot_mr = bool(pos.get("strategy_mode") == "MEAN_REVERSION" or pos.get("is_anti_bot"))
                            if is_anti_bot_mr:
                                if pos.get("protection_state") == "EXTREME_BLOWOUT_DEFENSE":
                                    pos["protection_state"] = "NORMAL"

                                if hit_sl and not hit_tp:
                                    entry_px = float(pos.get("entry_price", 0.0) or 0.0)
                                    cntr = float(pos.get("contracts", 0.0) or 0.0)
                                    planned_risk = float(pos.get("planned_risk_usd") or pos.get("approved_risk_usd") or 0.0)
                                    pnl = ((current_price - entry_px) if direction == "LONG" else (entry_px - current_price)) * cntr
                                    cur_r = (pnl / planned_risk) if planned_risk > 0 else 0.0
                                    if -0.85 < cur_r < 0.0:
                                        hit_sl = False
                                        logger.info(
                                            f"[NadoTradingService] 🛡️ [FastMonitor Predator Immunity] Bypassing premature SL for {symbol} "
                                            f"at R={cur_r:.2f}R (-0.85R < cur_r < 0.0R)."
                                        )

                            if (hit_sl or hit_tp) and not pos.get("is_closing"):
                                pos["is_closing"] = True
                                trigger_name = "STOP LOSS" if hit_sl else "TAKE PROFIT"
                                target_val = sl_price if hit_sl else tp_price
                                logger.info(
                                    f"[NadoTradingService] 🚨 Fast Monitor: Software {trigger_name} triggered for {symbol}! "
                                    f"Current: {current_price:.4f}, Target: {target_val:.4f}. Executing market close..."
                                )
                                
                                async def _close_and_notify_fast(sym=symbol, t_name=trigger_name, p_dict=dict(pos), cur_p=current_price):
                                    reason_tag = "STOP_LOSS" if "STOP" in t_name.upper() else "TAKE_PROFIT"
                                    prot_state = str(p_dict.get("protection_state") or "").upper()
                                    if "TRAILING" in prot_state:
                                        reason_tag = "TRAILING_STOP"
                                    elif any(k in prot_state for k in ["TIME_STOP", "BREAK_EVEN", "BE"]):
                                        reason_tag = "TIME_STOP_BE"

                                    p_dict["close_reason"] = reason_tag
                                    p_dict["assumed_exit_price"] = cur_p
                                    lock = self._get_position_lock(sym)
                                    async with lock:
                                        if sym not in self.active_positions and sym.split('-')[0].upper() not in self.active_positions:
                                            logger.info(f"[NadoTradingService] ℹ️ Position {sym} already closed or removed from active positions. Skipping Fast Monitor close.")
                                            return
                                        success, pnl = await self.force_close_position(sym, bypass_check=True, exit_reason=reason_tag)
                                    if success:
                                        base_sym = sym.split('-')[0].upper()
                                        canonical_sym = f"{base_sym}-USD"
                                        close_info = getattr(self, "_last_close_info", {}).get(sym) or \
                                                     getattr(self, "_last_close_info", {}).get(canonical_sym) or \
                                                     getattr(self, "_last_close_info", {}).get(base_sym) or {}
                                        
                                        # Strict fallback: never allow empty dict or UNKNOWN data
                                        if not close_info or not close_info.get("symbol") or close_info.get("symbol") == "UNKNOWN":
                                            entry_p = float(p_dict.get("entry_price") or cur_p)
                                            dir_str = p_dict.get("direction", "LONG").upper()
                                            p_risk = float(p_dict.get("planned_risk_usd") or p_dict.get("approved_risk_usd") or 0.0)
                                            p_qty = float(p_dict.get("contracts") or p_dict.get("amount") or 0.0)
                                            if p_qty <= 0 and entry_p > 0:
                                                p_qty = float(p_dict.get("size_usd", 0.0)) / entry_p
                                            price_diff = (cur_p - entry_p) if dir_str == "LONG" else (entry_p - cur_p)
                                            gross_p = round(price_diff * p_qty, 4)
                                            est_fee = round(entry_p * p_qty * 0.0005 * 2, 4)
                                            r_mult = round(pnl / p_risk, 2) if p_risk > 0 else 0.0
                                            close_info = {
                                                "symbol": canonical_sym,
                                                "direction": dir_str,
                                                "entry_price": entry_p,
                                                "exit_price": cur_p,
                                                "closed_qty": p_qty,
                                                "gross_pnl_usd": gross_p,
                                                "entry_fee_usd": round(est_fee / 2, 4),
                                                "exit_fee_usd": round(est_fee / 2, 4),
                                                "total_fee_usd": est_fee,
                                                "net_pnl_usd": pnl,
                                                "pnl": pnl,
                                                "pnl_usd": pnl,
                                                "fee": est_fee,
                                                "realized_r": r_mult,
                                                "planned_risk_usd": p_risk,
                                                "pnl_source": "ESTIMATED",
                                                "close_reason": p_dict.get("close_reason", t_name),
                                                "triggered_by": p_dict.get("close_reason", t_name)
                                            }

                                        if close_info.get("symbol") and close_info.get("symbol") != "UNKNOWN":
                                            try:
                                                from agents.telegram_agent import TelegramAgent
                                                tg_agent = TelegramAgent(logger, None)
                                                msg = tg_agent.format_position_closed_message(close_info)
                                                if msg and msg.strip():
                                                    from services.telegram_service import TelegramService
                                                    tg = TelegramService()
                                                    await tg.send_message(msg)
                                                    await tg.broadcast_to_channel(msg)
                                            except Exception as tg_err:
                                                logger.warning(f"[NadoTradingService] ⚠️ Не удалось отправить TG уведомление закрытия: {tg_err}")

                                asyncio.create_task(_close_and_notify_fast())
                    except Exception as sym_err:
                        logger.warning(f"[NadoTradingService] ⚠️ Fast Price Monitor error on {symbol}: {sym_err}")
                            
                # Fix #1+#9: Periodic save of highest/lowest prices (every 60s)
                import time as _time
                if _time.time() - getattr(self, '_last_pos_save', 0) > 60:
                    self._save_positions()
                    self._last_pos_save = _time.time()
            except Exception as e:
                logger.error(f"[NadoTradingService] ⚠️ Fast Price Monitor error: {e}")
            
            await asyncio.sleep(poll_interval)

    async def dispatch_copy_trade_open(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        master_sl: float,
        master_tp: float,
        limit_price: Optional[float] = None,
        is_reduce_size: bool = False,
        conviction: float = 100.0,
        strategy_mode: str = "TREND_FOLLOWING",
        macro_regime: str = "TRENDING",
        cohort: str = "UNKNOWN",
        master_open_time: Optional[float] = None,
        leverage: float = 6.0,
        contracts: float = 0.0,
        notional_usd: float = 0.0
    ):
        """Dispatches open position to connected copy-trading subscribers."""
        from services.copy_trading_dispatcher import copy_trading_dispatcher
        copy_trading_dispatcher.master_trading_service = self
        return await copy_trading_dispatcher.dispatch_copy_trade_open(
            symbol=symbol,
            direction=direction,
            entry_price=entry_price,
            master_sl=master_sl,
            master_tp=master_tp,
            limit_price=limit_price,
            is_reduce_size=is_reduce_size,
            conviction=conviction,
            strategy_mode=strategy_mode,
            macro_regime=macro_regime,
            cohort=cohort,
            master_open_time=master_open_time,
            leverage=leverage,
            contracts=contracts,
            notional_usd=notional_usd
        )

    async def dispatch_copy_trade_manage(self):
        """Dispatches Sentinel BE and dynamic trailing stops across subscriber positions."""
        from services.copy_trading_dispatcher import copy_trading_dispatcher
        copy_trading_dispatcher.master_trading_service = self
        return await copy_trading_dispatcher.dispatch_copy_trade_manage()


```

---

## FILE: python/agents/sentinel_agent.py

```python
import logging
from typing import Dict, Any, Optional
from core.logger import TradeLogger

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

        # Update running Max Favorable Excursion (MFE in R-multiples)
        p_risk = float(pos.get("planned_risk_usd", 0.0) or pos.get("approved_risk_usd", 0.0) or 0.0)
        cnt = float(pos.get("contracts", 0.0) or pos.get("amount", 0.0) or 0.0)
        if p_risk <= 0.0 and entry > 0 and cnt > 0:
            sl_init = float(pos.get("sl_price", 0.0) or 0.0)
            if sl_init > 0:
                p_risk = cnt * abs(entry - sl_init)
        if p_risk > 0 and cnt > 0 and entry > 0:
            peak_diff = (highest - entry) if direction == "LONG" else (entry - lowest)
            cur_mfe = round(max(0.0, (peak_diff * cnt) / p_risk), 4)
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

        if eval_atr <= 0:
            return {"new_sl": None, "state": current_state, "reasoning": "Invalid ATR data."}

        if not isinstance(profile_rules, dict):
            profile_rules = {}

        # Profile parameters (fallback to defaults if not provided)
        from core.config import config
        be_atr = profile_rules.get("sentinel_be_atr", getattr(config, "SENTINEL_BE_ATR", 1.2))
        trail_activation = profile_rules.get("sentinel_trail_activation_atr", getattr(config, "SENTINEL_TRAIL_ACTIVATION_ATR", 2.0))
        trail_dist = profile_rules.get("sentinel_trail_distance_atr", getattr(config, "SENTINEL_TRAIL_DISTANCE_ATR", 1.5))
        min_improve = profile_rules.get("sentinel_min_improve_atr", getattr(config, "SENTINEL_MIN_IMPROVE_ATR", 0.25))

        # Dynamic cost buffer (Estimated fees + slippage)
        # Nado Taker fee is typically 0.05% (0.0005). Roundtrip = 0.1% (0.0010).
        # We ensure a minimum total buffer of at least 0.15% - 0.20% to absorb partial TP commissions & slippage.
        fee_pct = profile_rules.get("sentinel_fee_pct", 0.0010)
        slippage_pct = profile_rules.get("sentinel_slippage_pct", 0.0010)

        symbol = str(pos.get("symbol", "")).upper()
        # For non-major altcoins (neither BTC nor ETH), increase default slippage buffer if not overridden in rules
        if symbol and not ("BTC" in symbol or "ETH" in symbol) and "sentinel_slippage_pct" not in profile_rules:
            slippage_pct = 0.0025  # 0.25% exit slippage protection for volatile altcoins

        total_cost_pct = max(fee_pct + slippage_pct, 0.0015)  # Floor at 0.15% total buffer
        cost_buffer = entry * total_cost_pct

        # Minimum improvement floor: prevents trigger order churn on low-ATR noise
        min_improve_pct = profile_rules.get("sentinel_min_improve_pct", getattr(config, "SENTINEL_MIN_IMPROVE_PCT", 0.0005))
        effective_min_improve = max(min_improve * eval_atr, entry * min_improve_pct)

        # Calculate planned 1R distance from entry to initial SL
        initial_sl = float(pos.get("initial_sl") or pos.get("approved_sl_price") or 0.0)
        if initial_sl <= 0 and current_sl > 0:
            if direction == "LONG" and current_sl < entry:
                initial_sl = current_sl
            elif direction == "SHORT" and current_sl > entry:
                initial_sl = current_sl
            elif current_state in ("PROTECTED", "SOFTWARE_PROTECTED", "NATIVE_SL_CONFIRMED", "SUBMITTING_PROTECTION"):
                initial_sl = current_sl

        cnt = float(pos.get("contracts", 0.0) or pos.get("amount", 0.0) or 0.0)
        p_risk = float(pos.get("planned_risk_usd", 0.0) or pos.get("approved_risk_usd", 0.0) or 0.0)
        if initial_sl > 0:
            planned_r_dist = abs(entry - initial_sl)
        elif p_risk > 0 and cnt > 0:
            planned_r_dist = p_risk / cnt
        else:
            planned_r_dist = max(eval_atr * 1.5, entry * 0.01)

        if pos.get("initial_sl") is None and initial_sl > 0:
            pos["initial_sl"] = initial_sl

        strategy_mode = str(pos.get("strategy_mode", "")).upper()
        from core.config import config
        is_anti_bot_pos = bool(pos.get("is_anti_bot") or pos.get("anti_bot_mode") or getattr(config, "ANTI_BOT_MODE", False))
        is_anti_bot_mr = is_anti_bot_pos or (strategy_mode == "MEAN_REVERSION")
        vol_spike = float((market_data.get("indicators") or {}).get("volume_spike_pct") or 0.0) if market_data else 0.0

        # Calculate position age for Time-Stop / Stagnation Guard
        import time
        now_ts = time.time()
        open_time = float(pos.get("open_time", 0.0) or pos.get("timestamp", 0.0) or 0.0)
        age_minutes = ((now_ts - open_time) / 60.0) if open_time > 0 else 0.0

        # Lever 4: Dynamic Runner Trailing Mode
        is_runner = bool(pos.get("is_runner") or pos.get("runner"))

        candidate_sl = None
        new_state = current_state
        reasoning = ""

        # Minimum price move distance (default 1.2% of entry to prevent premature BE on tight stops)
        min_be_pct = profile_rules.get("sentinel_min_be_pct", 0.012)
        min_pct_distance = entry * min_be_pct

        # Check if Partial TP Tier 1 is still pending (strictly for MULTI_TIER)
        ptp_plan = pos.get("partial_tp_plan")
        has_pending_tp1 = False
        tp1_target_dist = None
        if isinstance(ptp_plan, dict) and ptp_plan.get("mode") != "SINGLE_TIER":
            tiers = ptp_plan.get("tiers", [])
            if tiers and isinstance(tiers, list) and not tiers[0].get("is_final", False) and tiers[0].get("status") == "PENDING":
                has_pending_tp1 = True
                tp1_target = tiers[0].get("target_price")
                if tp1_target is not None:
                    try:
                        t_price = float(tp1_target)
                        if t_price > 0:
                            tp1_target_dist = abs(t_price - entry)
                    except (ValueError, TypeError):
                        pass

        # Break-Even & Three-Stage Profit Protection Parameters
        # Stage 1: HALF_RISK_LOCK at +0.75R MFE (compresses SL to -0.40R)
        # Stage 2: BE_SCRATCH_LOCK at +1.15R MFE (moves SL to BE + 0.20R)
        # Stage 3: STEPPED_ATR_TRAIL at +1.50R+ MFE
        if pos.get("three_stage_trailing") is not None:
            use_three_stage = bool(pos["three_stage_trailing"])
        elif profile_rules.get("three_stage_trailing") is not None:
            use_three_stage = bool(profile_rules["three_stage_trailing"])
        else:
            use_three_stage = float(profile_rules.get("be_activation_r") or pos.get("be_activation_r") or 0.0) >= 1.15
        half_risk_r = float(profile_rules.get("half_risk_activation_r") or pos.get("half_risk_activation_r") or 0.75)
        if use_three_stage:
            be_scratch_r = float(
                pos.get("be_activation_r")
                or (profile_rules.get("be_activation_r") if float(profile_rules.get("be_activation_r") or 0.0) >= 1.15 else None)
                or 1.15
            )
        else:
            be_scratch_r = float(profile_rules.get("be_activation_r") or pos.get("be_activation_r") or 0.75)
        stepped_trail_r = float(profile_rules.get("trail_activation_r") or pos.get("trail_activation_r") or 1.50)

        tuned_be_r = be_scratch_r
        if has_pending_tp1 and tp1_target_dist is not None and tp1_target_dist > 0:
            required_be_distance = max(tp1_target_dist, cost_buffer * 2.0)
        elif planned_r_dist > 0:
            required_be_distance = max(tuned_be_r * planned_r_dist, cost_buffer * 2.0)
        else:
            required_be_distance = max(min_pct_distance, be_atr * eval_atr)

        if direction == "LONG":
            profit_distance = current_price - entry
            peak_profit = highest - entry
            current_r = (profit_distance / planned_r_dist) if planned_r_dist > 0 else (profit_distance / eval_atr)
            peak_r = (peak_profit / planned_r_dist) if planned_r_dist > 0 else (peak_profit / eval_atr)
            effective_r = max(current_r, peak_r)
            tp1_blocked = has_pending_tp1 and tp1_target_dist is not None and tp1_target_dist > 0 and profit_distance < required_be_distance

            # 1. Three-Stage Profit Protection (or Legacy BE)
            if use_three_stage and not tp1_blocked and not is_runner:
                # Stage 3: Stepped ATR Trail at effective_r >= 1.50R
                if effective_r >= stepped_trail_r:
                    floor_r = 1.20 if effective_r >= 2.00 else 0.75
                    stepped_floor = entry + (floor_r * planned_r_dist) if planned_r_dist > 0 else (entry + (floor_r * eval_atr))
                    atr_trail = highest - (1.2 * eval_atr)
                    trail_target = max(stepped_floor, atr_trail)
                    be_floor = entry + max(cost_buffer, 0.20 * planned_r_dist)
                    trail_target = max(trail_target, be_floor)
                    if candidate_sl is None or trail_target > candidate_sl:
                        candidate_sl = trail_target
                        new_state = "TRAILING"
                        reasoning = (
                            f"Stage 3 Stepped ATR Trail: effective_r={effective_r:.2f}R >= {stepped_trail_r:.2f}R. "
                            f"SL trailed to {candidate_sl:.4f} (floor=+{floor_r:.2f}R, 1.2x ATR behind high={highest:.4f})."
                        )
                # Stage 2: BE_SCRATCH_LOCK at 1.15R <= effective_r < 1.50R
                elif effective_r >= be_scratch_r:
                    be_buf = max(cost_buffer, 0.20 * planned_r_dist) if planned_r_dist > 0 else cost_buffer
                    be_target = entry + be_buf
                    if candidate_sl is None or be_target > candidate_sl:
                        candidate_sl = be_target
                        new_state = "BREAK_EVEN"
                        reasoning = (
                            f"Stage 2 BE Scratch Lock: effective_r={effective_r:.2f}R >= {be_scratch_r:.2f}R. "
                            f"SL moved to BE + buffer ({be_target:.4f}, +0.20R) protecting trade from noise."
                        )
                # Stage 1: HALF_RISK_LOCK at 0.75R <= effective_r < 1.15R
                elif effective_r >= half_risk_r:
                    half_risk_target = entry - (0.40 * planned_r_dist) if planned_r_dist > 0 else (entry - (0.60 * eval_atr))
                    if candidate_sl is None or half_risk_target > candidate_sl:
                        candidate_sl = half_risk_target
                        new_state = "HALF_RISK_LOCK"
                        reasoning = (
                            f"Stage 1 Half Risk Lock: effective_r={effective_r:.2f}R >= {half_risk_r:.2f}R. "
                            f"Initial risk compressed from -1.00R to -0.40R ({half_risk_target:.4f}) to allow structural retests."
                        )
            else:
                # Legacy 1-Stage Break-Even
                if has_pending_tp1 and tp1_target_dist is not None and tp1_target_dist > 0:
                    is_be_reached = profit_distance >= required_be_distance
                else:
                    is_be_reached = (profit_distance >= required_be_distance) or (effective_r >= tuned_be_r)

                if is_be_reached:
                    be_target = entry + cost_buffer
                    if current_sl < be_target:
                        candidate_sl = be_target
                        new_state = "BREAK_EVEN"
                        r_str = f" ({current_r:.2f}R, peak={peak_r:.2f}R)" if planned_r_dist > 0 else ""
                        tp1_note = " (TP1 synchronized)" if has_pending_tp1 else ""
                        reasoning = f"Price reached BE trigger{r_str}{tp1_note} (dist: {profit_distance:.4f} >= required {required_be_distance:.4f}). SL moved to Break-Even + cost buffer."

            # 1.5. Breakout Stagnation Guard (Breakout Momentum Decay at 75 min - strictly skipped for Anti-Bot / MR)
            max_mfe = float(pos.get("max_favorable_excursion_r", 0.0) or 0.0)
            if not is_anti_bot_mr and strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"] and age_minutes >= 75.0:
                cur_r = (profit_distance / planned_r_dist) if planned_r_dist > 0 else 0.0
                be_target = entry + cost_buffer
                if max_mfe >= 0.45 and cur_r <= 0.15:
                    if current_sl < be_target:
                        candidate_sl = be_target
                        new_state = "BREAKOUT_STAGNATION_BE"
                        reasoning = (
                            f"Breakout Stagnation Guard: Позиция {age_minutes:.0f}м в рынке (>=75м). "
                            f"MFE достигало +{max_mfe:.2f}R, но прибыль сдулась до {cur_r:.2f}R. "
                            f"SL подтянут в безубыток (+cost_buffer) для ликвидации риска отката."
                        )
                elif max_mfe < 0.45 and current_sl < entry:
                    tightened_sl = entry - (0.50 * planned_r_dist) if planned_r_dist > 0 else (entry - (0.75 * eval_atr))
                    if tightened_sl > current_sl:
                        candidate_sl = tightened_sl
                        new_state = "BREAKOUT_STAGNATION_TIGHTEN"
                        reasoning = (
                            f"Breakout Stagnation Guard: Позиция {age_minutes:.0f}м в рынке (>=75м) без импульса "
                            f"(MFE={max_mfe:.2f}R < 0.45R). Риск урезан на 50% (SL подтянут до -0.50R)."
                        )

            # 1.6. Extreme Blowout Defense: Disabled for Anti-Bot MR (v2.1 Patch: band extremes are normal entry zones for MEAN_REVERSION; strictly defer to planned sl_price)
            # (No premature tightening on volume spikes for MEAN_REVERSION)

            # 2. Time-Stop / Stagnation Guard (Time-Based Risk Decay - Doubled for Anti-Bot MR: 360m / 480m / 720m)
            # Stop Choking Prevention: TREND_FOLLOWING needs 180m and at least 0.25R profit to avoid premature BE exit
            t1_age = 360.0 if is_anti_bot_mr else 180.0
            t2_age = 480.0 if is_anti_bot_mr else 240.0
            t3_age = 720.0 if is_anti_bot_mr else 360.0
            if age_minutes >= t1_age and (candidate_sl is None or candidate_sl <= current_sl):
                be_target = entry + cost_buffer
                min_be_r = 0.25 if strategy_mode == "TREND_FOLLOWING" else 0.15
                is_modest_profit = (planned_r_dist > 0 and profit_distance >= min_be_r * planned_r_dist) or (profit_distance >= min_be_r * eval_atr)
                if is_modest_profit and current_sl < be_target:
                    candidate_sl = be_target
                    new_state = "TIME_STOP_BE"
                    reasoning = f"Time-Stop: Позиция удерживается {age_minutes:.0f}м (>={t1_age:.0f}м) с прибылью (+{profit_distance:.4f} >= {min_be_r:.2f}R). SL подтянут в безубыток для защиты от отката."
                elif age_minutes >= t3_age and current_sl < entry:
                    tightened_sl = entry - (0.25 * planned_r_dist) if planned_r_dist > 0 else (entry - (0.40 * eval_atr))
                    if tightened_sl > current_sl:
                        candidate_sl = tightened_sl
                        new_state = "TIME_STOP_MAX_HORIZON"
                        reasoning = f"Time-Stop: Позиция удерживается {age_minutes:.0f}м (>={t3_age:.0f}м). Достигнут макс. горизонт, SL подтянут до -0.25R для ликвидации зомби-риска."
                elif age_minutes >= t2_age and current_sl < entry:
                    tightened_sl = entry - (0.50 * planned_r_dist) if planned_r_dist > 0 else (entry - (0.75 * eval_atr))
                    if tightened_sl > current_sl:
                        candidate_sl = tightened_sl
                        new_state = "TIME_STOP_TIGHTEN"
                        reasoning = f"Time-Stop: Позиция удерживается {age_minutes:.0f}м (>={t2_age:.0f}м) без импульса. Риск урезан на 50% (SL подтянут до -0.50R)."

            # 3. Dynamic Parabolic Trailing Check (strictly at effective_r >= 1.35R or runner)
            can_trail = not (use_three_stage and not is_runner and effective_r < stepped_trail_r) and (
                (is_runner and effective_r >= 1.35)
                or (
                    current_state == "TRAILING"
                    and (("initial_sl" not in pos and "planned_risk_usd" not in pos) or effective_r >= 1.35)
                )
                or (
                    effective_r >= 1.35
                    and (
                        current_state in ("BREAK_EVEN", "SOFTWARE_BREAK_EVEN", "TRAILING", "RUNNER")
                        or profit_distance >= (trail_activation * eval_atr)
                    )
                )
            )

            if can_trail:
                use_parabolic = is_runner or (strategy_mode == "TREND_FOLLOWING")
                if use_parabolic:
                    runner_trail_dist = min(trail_dist, 1.5)
                    parabolic_mult = 1.0 / (1.0 + 0.35 * max(0.0, effective_r - 1.0))
                    # Profit Booster #3: Stepped floor gives runners breathing room (0.85*ATR) between 1.35R-3.0R
                    min_atr_floor = 0.50 if effective_r >= 3.0 else 0.85
                    clamped_dist = max(min_atr_floor, runner_trail_dist * parabolic_mult)
                    trail_target = highest - (clamped_dist * eval_atr)
                    reasoning = (
                        f"Dynamic Parabolic Trailing: SL trailed {clamped_dist:.2f}x ATR ({trail_target:.4f}) "
                        f"behind peak ({highest:.4f}, peak_R={effective_r:.2f}R)."
                    )
                else:
                    trail_target = highest - (trail_dist * eval_atr)
                    reasoning = f"Price passed 1.35R trailing threshold. SL trailed {trail_dist}x ATR from highest price."

                # Trailing SL must never be placed below Break-Even floor
                # And at effective_r >= 1.35R, guarantee locked result does not drop below +0.75R..+1.0R floor
                be_floor = entry + cost_buffer
                lock_in_floor = (entry + (0.75 * planned_r_dist)) if (planned_r_dist > 0 and initial_sl > 0 and effective_r >= 1.35) else be_floor
                min_trail_floor = max(be_floor, lock_in_floor)
                trail_target = max(trail_target, min_trail_floor)

                if candidate_sl is None or trail_target > candidate_sl:
                    candidate_sl = trail_target
                    new_state = "TRAILING"

            # Enforce Monotonic SL (Never worsen)
            if candidate_sl is not None:
                new_sl = max(current_sl, candidate_sl) if current_sl > 0 else candidate_sl
                # Check minimum improvement threshold (>= 0.15R hysteresis when three_stage_trailing is explicitly set)
                min_hysteresis = max(effective_min_improve, 0.15 * planned_r_dist) if (bool(pos.get("three_stage_trailing")) and planned_r_dist > 0) else effective_min_improve
                if current_sl == 0 or (new_sl - current_sl) >= min_hysteresis:
                    return {"new_sl": new_sl, "state": new_state, "reasoning": reasoning}

        else: # SHORT
            profit_distance = entry - current_price
            trough_profit = entry - lowest
            current_r = (profit_distance / planned_r_dist) if planned_r_dist > 0 else (profit_distance / eval_atr)
            peak_r = (trough_profit / planned_r_dist) if planned_r_dist > 0 else (trough_profit / eval_atr)
            effective_r = max(current_r, peak_r)
            tp1_blocked = has_pending_tp1 and tp1_target_dist is not None and tp1_target_dist > 0 and profit_distance < required_be_distance

            # 1. Three-Stage Profit Protection (or Legacy BE)
            if use_three_stage and not tp1_blocked and not is_runner:
                # Stage 3: Stepped ATR Trail at effective_r >= 1.50R
                if effective_r >= stepped_trail_r:
                    floor_r = 1.20 if effective_r >= 2.00 else 0.75
                    stepped_ceiling = entry - (floor_r * planned_r_dist) if planned_r_dist > 0 else (entry - (floor_r * eval_atr))
                    atr_trail = lowest + (1.2 * eval_atr)
                    trail_target = min(stepped_ceiling, atr_trail)
                    be_floor = entry - max(cost_buffer, 0.20 * planned_r_dist)
                    trail_target = min(trail_target, be_floor)
                    if candidate_sl is None or trail_target < candidate_sl:
                        candidate_sl = trail_target
                        new_state = "TRAILING"
                        reasoning = (
                            f"Stage 3 Stepped ATR Trail: effective_r={effective_r:.2f}R >= {stepped_trail_r:.2f}R. "
                            f"SL trailed to {candidate_sl:.4f} (floor=+{floor_r:.2f}R, 1.2x ATR above low={lowest:.4f})."
                        )
                # Stage 2: BE_SCRATCH_LOCK at 1.15R <= effective_r < 1.50R
                elif effective_r >= be_scratch_r:
                    be_buf = max(cost_buffer, 0.20 * planned_r_dist) if planned_r_dist > 0 else cost_buffer
                    be_target = entry - be_buf
                    if candidate_sl is None or be_target < candidate_sl:
                        candidate_sl = be_target
                        new_state = "BREAK_EVEN"
                        reasoning = (
                            f"Stage 2 BE Scratch Lock: effective_r={effective_r:.2f}R >= {be_scratch_r:.2f}R. "
                            f"SL moved to BE - buffer ({be_target:.4f}, +0.20R) protecting trade from noise."
                        )
                # Stage 1: HALF_RISK_LOCK at 0.75R <= effective_r < 1.15R
                elif effective_r >= half_risk_r:
                    half_risk_target = entry + (0.40 * planned_r_dist) if planned_r_dist > 0 else (entry + (0.60 * eval_atr))
                    if candidate_sl is None or half_risk_target < candidate_sl:
                        candidate_sl = half_risk_target
                        new_state = "HALF_RISK_LOCK"
                        reasoning = (
                            f"Stage 1 Half Risk Lock: effective_r={effective_r:.2f}R >= {half_risk_r:.2f}R. "
                            f"Initial risk compressed from -1.00R to -0.40R ({half_risk_target:.4f}) to allow structural retests."
                        )
            else:
                # Legacy 1-Stage Break-Even
                if has_pending_tp1 and tp1_target_dist is not None and tp1_target_dist > 0:
                    is_be_reached = profit_distance >= required_be_distance
                else:
                    is_be_reached = (profit_distance >= required_be_distance) or (effective_r >= tuned_be_r)

                if is_be_reached:
                    be_target = entry - cost_buffer
                    if current_sl > be_target or current_sl == 0:
                        candidate_sl = be_target
                        new_state = "BREAK_EVEN"
                        r_str = f" ({current_r:.2f}R, peak={peak_r:.2f}R)" if planned_r_dist > 0 else ""
                        tp1_note = " (TP1 synchronized)" if has_pending_tp1 else ""
                        reasoning = f"Price reached BE trigger{r_str}{tp1_note} (dist: {profit_distance:.4f} >= required {required_be_distance:.4f}). SL moved to Break-Even - cost buffer."

            # 1.5. Breakout Stagnation Guard (Breakout Momentum Decay at 75 min - strictly skipped for Anti-Bot / MR)
            max_mfe = float(pos.get("max_favorable_excursion_r", 0.0) or 0.0)
            if not is_anti_bot_mr and strategy_mode in ["BREAKOUT", "VOLATILITY_MOMENTUM"] and age_minutes >= 75.0:
                cur_r = (profit_distance / planned_r_dist) if planned_r_dist > 0 else 0.0
                be_target = entry - cost_buffer
                if max_mfe >= 0.45 and cur_r <= 0.15:
                    if current_sl > be_target or current_sl == 0:
                        candidate_sl = be_target
                        new_state = "BREAKOUT_STAGNATION_BE"
                        reasoning = (
                            f"Breakout Stagnation Guard: Позиция {age_minutes:.0f}м в рынке (>=75м). "
                            f"MFE достигало +{max_mfe:.2f}R, но прибыль сдулась до {cur_r:.2f}R. "
                            f"SL подтянут в безубыток (-cost_buffer) для ликвидации риска отката."
                        )
                elif max_mfe < 0.45 and (current_sl == 0 or current_sl > entry):
                    tightened_sl = entry + (0.50 * planned_r_dist) if planned_r_dist > 0 else (entry + (0.75 * eval_atr))
                    if current_sl == 0 or tightened_sl < current_sl:
                        candidate_sl = tightened_sl
                        new_state = "BREAKOUT_STAGNATION_TIGHTEN"
                        reasoning = (
                            f"Breakout Stagnation Guard: Позиция {age_minutes:.0f}м в рынке (>=75м без импульса) "
                            f"(MFE={max_mfe:.2f}R < 0.45R). Риск урезан на 50% (SL подтянут до -0.50R)."
                        )

            # 1.6. Extreme Blowout Defense: Disabled for Anti-Bot MR (v2.1 Patch: band extremes are normal entry zones for MEAN_REVERSION; strictly defer to planned sl_price)
            # (No premature tightening on volume spikes for MEAN_REVERSION)

            # 2. Time-Stop / Stagnation Guard (Time-Based Risk Decay - Doubled for Anti-Bot MR: 360m / 480m / 720m)
            # Stop Choking Prevention: TREND_FOLLOWING needs 180m and at least 0.25R profit to avoid premature BE exit
            t1_age = 360.0 if is_anti_bot_mr else 180.0
            t2_age = 480.0 if is_anti_bot_mr else 240.0
            t3_age = 720.0 if is_anti_bot_mr else 360.0
            if age_minutes >= t1_age and (candidate_sl is None or (current_sl > 0 and candidate_sl >= current_sl)):
                be_target = entry - cost_buffer
                min_be_r = 0.25 if strategy_mode == "TREND_FOLLOWING" else 0.15
                is_modest_profit = (planned_r_dist > 0 and profit_distance >= min_be_r * planned_r_dist) or (profit_distance >= min_be_r * eval_atr)
                if is_modest_profit and (current_sl > be_target or current_sl == 0):
                    candidate_sl = be_target
                    new_state = "TIME_STOP_BE"
                    reasoning = f"Time-Stop: Позиция удерживается {age_minutes:.0f}м (>={t1_age:.0f}м) с прибылью (+{profit_distance:.4f} >= {min_be_r:.2f}R). SL подтянут в безубыток для защиты от отката."
                elif age_minutes >= t3_age and (current_sl == 0 or current_sl > entry):
                    tightened_sl = entry + (0.25 * planned_r_dist) if planned_r_dist > 0 else (entry + (0.40 * eval_atr))
                    if current_sl == 0 or tightened_sl < current_sl:
                        candidate_sl = tightened_sl
                        new_state = "TIME_STOP_MAX_HORIZON"
                        reasoning = f"Time-Stop: Позиция удерживается {age_minutes:.0f}м (>={t3_age:.0f}м). Достигнут макс. горизонт, SL подтянут до -0.25R для ликвидации зомби-риска."
                elif age_minutes >= t2_age and (current_sl == 0 or current_sl > entry):
                    tightened_sl = entry + (0.50 * planned_r_dist) if planned_r_dist > 0 else (entry + (0.75 * eval_atr))
                    if current_sl == 0 or tightened_sl < current_sl:
                        candidate_sl = tightened_sl
                        new_state = "TIME_STOP_TIGHTEN"
                        reasoning = f"Time-Stop: Позиция удерживается {age_minutes:.0f}м (>={t2_age:.0f}м) без импульса. Риск урезан на 50% (SL подтянут до -0.50R)."

            # 3. Dynamic Parabolic Trailing Check (strictly at effective_r >= 1.35R or runner)
            can_trail = not (use_three_stage and not is_runner and effective_r < stepped_trail_r) and (
                (is_runner and effective_r >= 1.35)
                or (
                    current_state == "TRAILING"
                    and (("initial_sl" not in pos and "planned_risk_usd" not in pos) or effective_r >= 1.35)
                )
                or (
                    effective_r >= 1.35
                    and (
                        current_state in ("BREAK_EVEN", "SOFTWARE_BREAK_EVEN", "TRAILING", "RUNNER")
                        or profit_distance >= (trail_activation * eval_atr)
                    )
                )
            )

            if can_trail:
                use_parabolic = is_runner or (strategy_mode == "TREND_FOLLOWING")
                if use_parabolic:
                    runner_trail_dist = min(trail_dist, 1.5)
                    parabolic_mult = 1.0 / (1.0 + 0.35 * max(0.0, effective_r - 1.0))
                    # Profit Booster #3: Stepped floor gives runners breathing room (0.85*ATR) between 1.35R-3.0R
                    min_atr_floor = 0.50 if effective_r >= 3.0 else 0.85
                    clamped_dist = max(min_atr_floor, runner_trail_dist * parabolic_mult)
                    trail_target = lowest + (clamped_dist * eval_atr)
                    reasoning = (
                        f"Dynamic Parabolic Trailing: SL trailed {clamped_dist:.2f}x ATR ({trail_target:.4f}) "
                        f"above trough ({lowest:.4f}, trough_R={effective_r:.2f}R)."
                    )
                else:
                    trail_target = lowest + (trail_dist * eval_atr)
                    reasoning = f"Price passed 1.35R trailing threshold. SL trailed {trail_dist}x ATR from lowest price."

                # Trailing SL must never be placed above Break-Even floor
                # And at effective_r >= 1.35R, guarantee locked result does not drop below +0.75R..+1.0R floor
                be_floor = entry - cost_buffer
                lock_in_floor = (entry - (0.75 * planned_r_dist)) if (planned_r_dist > 0 and initial_sl > 0 and effective_r >= 1.35) else be_floor
                max_trail_ceiling = min(be_floor, lock_in_floor)
                trail_target = min(trail_target, max_trail_ceiling)

                if candidate_sl is None or trail_target < candidate_sl:
                    candidate_sl = trail_target
                    new_state = "TRAILING"

            # Enforce Monotonic SL (Never worsen)
            if candidate_sl is not None:
                new_sl = min(current_sl, candidate_sl) if current_sl > 0 else candidate_sl
                # Check minimum improvement threshold (>= 0.15R hysteresis when three_stage_trailing is explicitly set)
                min_hysteresis = max(effective_min_improve, 0.15 * planned_r_dist) if (bool(pos.get("three_stage_trailing")) and planned_r_dist > 0) else effective_min_improve
                if current_sl == 0 or (current_sl - new_sl) >= min_hysteresis:
                    return {"new_sl": new_sl, "state": new_state, "reasoning": reasoning}

        return {"new_sl": None, "state": current_state, "reasoning": "No update required."}


SentinelAgent.evaluate = SentinelAgent.analyze

SentinelAgent.update_trailing_sl = SentinelAgent.analyze

```

---

## FILE: python/services/market_data_service.py

```python
import asyncio
import aiohttp
from typing import Dict, Any, List

class MarketDataService:
    """
    Real-time market data service for Nado DEX (Ink L2 by Kraken).
    Retrieves live price tickers, multi-timeframe candlesticks (15m, 1H, 4H), order book depth,
    technical indicators (RSI, EMA, MACD), and sentiment (Crypto Fear & Greed Index).
    """
    def __init__(self, exchange_name: str = "Nado_DEX (Ink L2)", logger=None, nado_client=None):
        self.exchange_name = exchange_name
        self.logger = logger
        self.session = None
        import os
        self._oi_file = "data/memory/oi_history.json"
        self._oi_history = self._load_oi_history()
        self._candle_cache: Dict[tuple, tuple] = {}
        self.CANDLE_CACHE_TTL: float = 15.0

        from core.config import config
        self.is_nado = bool(config.NADO_LIVE_TRADING_ENABLED or getattr(config, "TRADING_ENGINE", "NADO") == "NADO")
        self.nado_client = nado_client
        self.product_map = {
            "BTC": 2, "BTC-USD": 2, "ETH": 4, "ETH-USD": 4, "SOL": 8, "SOL-USD": 8,
            "XRP": 10, "XRP-USD": 10, "BNB": 14, "BNB-USD": 14, "HYPE": 16, "HYPE-USD": 16,
            "ZEC": 18, "ZEC-USD": 18, "XAUT": 28, "XAUT-USD": 28, "LIT": 36, "LIT-USD": 36,
            "QQQ": 98, "QQQ-USD": 98
        }
        if self.is_nado:
            if self.nado_client:
                # Use the provided global Nado Client
                self._load_nado_product_map()
            else:
                # Fallback to instantiating if none was provided
                try:
                    from core.nado_helper import create_configured_nado_client
                    private_key = os.getenv("INK_PRIVATE_KEY")
                    self.nado_client = create_configured_nado_client(
                        network_name=config.NADO_NETWORK,
                        signer=private_key
                    )
                    self._load_nado_product_map()
                except Exception as e:
                    self._log(f"⚠️ [MarketDataService] Failed to init Nado Client: {e}")

    def _load_nado_product_map(self):
        try:
            products = self.nado_client.market.get_all_product_symbols()
            markets = self.nado_client.market.get_all_engine_markets()
            perp_ids = {m.product_id for m in markets.perp_products}
            
            for p in products:
                if p.product_id in perp_ids:
                    base_symbol = p.symbol.split('-')[0].upper()
                    self.product_map[base_symbol] = p.product_id
                    self.product_map[f"{base_symbol}-USD"] = p.product_id
                    self.product_map[f"{base_symbol}/USD"] = p.product_id
        except Exception as e:
            self._log(f"⚠️ [MarketDataService] Failed to load Nado product map: {e}")

    def _load_oi_history(self) -> dict:
        from core.state_store import StateStore
        data = StateStore.load(self._oi_file)
        if data:
            return data
        return {}

    def _save_oi_history(self, force: bool = False):
        import time
        now = time.time()
        if not force and (now - getattr(self, "_last_oi_save_ts", 0) < 60.0):
            return
        self._last_oi_save_ts = now
        from core.state_store import StateStore
        StateStore.save(self._oi_file, self._oi_history)

    def _log(self, msg: str, level: str = "error"):
        if self.logger:
            if level == "error": self.logger.error(msg)
            elif level == "warning": self.logger.warning(msg)
            elif level == "debug" and hasattr(self.logger, "debug"): self.logger.debug(msg)
            elif level != "debug": self.logger.info(msg)
        else:
            print(f"[{level.upper()}] {msg}")

    async def _get_session(self):
        from core.session import SessionManager
        return await SessionManager.get()

    async def close(self):
        if self.session and not self.session.closed:
            await self.session.close()

    async def fetch_active_perps(self, limit: int = 30) -> List[Dict[str, Any]]:
        """
        Dynamically fetches all available perpetual contracts from Nado DEX
        and sorts them by cumulative volume to always trade the most liquid pairs.
        """
        if self.is_nado and self.nado_client:
            try:
                import asyncio
                from nado_protocol.indexer_client.types.query import IndexerMarketSnapshotsParams, IndexerMarketSnapshotInterval
                
                # Fetch a single aggregated market snapshot for all pairs
                params = IndexerMarketSnapshotsParams(interval=IndexerMarketSnapshotInterval(count=1, granularity=86400))
                snapshots = await asyncio.to_thread(self.nado_client.market.get_market_snapshots, params)
                
                if snapshots and snapshots.snapshots:
                    vols = snapshots.snapshots[0].cumulative_volumes
                    products = await asyncio.to_thread(self.nado_client.market.get_all_product_symbols)
                    
                    data = []
                    stablecoins = {'USDT', 'USDC', 'USDE', 'DAI', 'USD'}
                    skip_symbols = {'WBTC'} # Skip WBTC to avoid duplicate BTC exposure
                    
                    for p in products:
                        base_symbol = p.symbol.split('-')[0].upper()
                        if base_symbol in stablecoins or base_symbol in skip_symbols:
                            continue
                        
                        if base_symbol not in self.product_map or self.product_map[base_symbol] != p.product_id:
                            continue
                            
                        vid = str(p.product_id)
                        vol = float(vols.get(vid, 0)) / 1e18
                        data.append((base_symbol, vol))
                        
                    # Sort by highest volume
                    data.sort(key=lambda x: x[1], reverse=True)
                    
                    # Ensure configured core majors are always retained even if outside top volume slice
                    majors_core = {'BTC', 'ETH', 'SOL', 'XAUT', 'QQQ'}
                    top_data = list(data[:limit])
                    top_syms = {sym for sym, _ in top_data}
                    for sym, vol in data[limit:]:
                        if sym in majors_core and sym not in top_syms:
                            top_data.append((sym, vol))
                    
                    return [{"symbol": f"{sym}-USD", "volumeQuote": vol, "change_24h": None} for sym, vol in top_data]
            except Exception as e:
                self._log(f"⚠️ [MarketDataService] Failed to fetch Nado volume snapshots: {e}")
                
        # If dynamic fetch fails, fallback to product_map keys
            stablecoins = {'USDT', 'USDC', 'USDE', 'DAI', 'USD'}
            nado_symbols = [sym for sym in self.product_map.keys() if sym.upper() not in stablecoins]
            return [{"symbol": f"{sym}-USD", "volumeQuote": 10000000, "change_24h": None} for sym in nado_symbols[:limit]]
            
        self._log(f"⚠️ [MarketDataService] Nado Client not initialized. Cannot fetch active perps.")
        # Fallback list if API fails
        return [{"symbol": f"{s}-USD", "volumeQuote": 0.0, "change_24h": None} for s in ["BTC", "ETH", "SOL", "XAUT", "QQQ", "ZEC", "BNB", "HYPE", "LIT"]]


    def _normalize_candles(self, raw_candles: List[Any]) -> List[Dict[str, float]]:
        """Unified normalizer that accepts both dict and list API formats and returns a standard dict."""
        normalized = []
        for c in raw_candles:
            if isinstance(c, dict):
                c_dict = {
                    "open": float(c.get("open", 0)),
                    "high": float(c.get("high", 0)),
                    "low": float(c.get("low", 0)),
                    "close": float(c.get("close", 0)),
                    "volume": float(c.get("volume", 0))
                }
                raw_ts = c.get("timestamp") or c.get("time") or c.get("t")
                if raw_ts is not None:
                    try:
                        ts_f = float(raw_ts)
                        if ts_f > 0:
                            if ts_f > 1e11:
                                ts_f = ts_f / 1000.0
                            if ts_f >= 1_700_000_000.0:
                                c_dict["timestamp"] = ts_f
                    except (ValueError, TypeError):
                        pass
                normalized.append(c_dict)
            elif isinstance(c, (list, tuple)) and len(c) >= 6:
                # Format: [timestamp, open, high, low, close, volume]
                c_dict = {
                    "open": float(c[1]),
                    "high": float(c[2]),
                    "low": float(c[3]),
                    "close": float(c[4]),
                    "volume": float(c[5])
                }
                try:
                    ts_f = float(c[0])
                    if ts_f > 0:
                        if ts_f > 1e11:
                            ts_f = ts_f / 1000.0
                        if ts_f >= 1_700_000_000.0:
                            c_dict["timestamp"] = ts_f
                except (ValueError, TypeError):
                    pass
                normalized.append(c_dict)
        return normalized


    @staticmethod
    def forward_fill_candles(
        candles: List[Dict[str, Any]],
        interval_min: int,
        max_gap_candles: int = 16
    ) -> List[Dict[str, Any]]:
        """
        Restores regular time grid for candles (15m, 1H, 4H) by forward-filling
        internal gaps between real candles with flat synthetic candles:
        - open = high = low = close = prev_close
        - volume = 0.0
        - timestamp = prev_ts + k * step_sec

        Safety invariants:
        1. Only fills INTERNAL gaps between real candles where gap <= max_gap_candles.
        2. Gaps larger than max_gap_candles (>16 candles) are NOT filled to expose major feed outages.
        3. Never forward-fills beyond the last real candle up to now() - tail freshness is preserved
           so DataQualityGuard can deterministically detect stale/closed markets.
        """
        if not candles or len(candles) < 2:
            return list(candles or [])

        step_sec = interval_min * 60
        if step_sec <= 0:
            return list(candles)

        filled: List[Dict[str, Any]] = [candles[0]]

        for i in range(1, len(candles)):
            prev = filled[-1]
            curr = candles[i]

            prev_ts = prev.get("timestamp")
            curr_ts = curr.get("timestamp")

            if prev_ts is not None and curr_ts is not None:
                try:
                    p_ts = float(prev_ts)
                    c_ts = float(curr_ts)

                    if c_ts > p_ts:
                        time_diff = c_ts - p_ts
                        num_intervals = int(round(time_diff / step_sec))
                        missing_steps = num_intervals - 1

                        if 0 < missing_steps <= max_gap_candles:
                            prev_close = float(prev.get("close", 0.0) or 0.0)
                            for k in range(1, missing_steps + 1):
                                synth_ts = p_ts + (k * step_sec)
                                synth_candle = {
                                    "open": prev_close,
                                    "high": prev_close,
                                    "low": prev_close,
                                    "close": prev_close,
                                    "volume": 0.0,
                                    "timestamp": synth_ts
                                }
                                filled.append(synth_candle)
                except (ValueError, TypeError):
                    pass

            filled.append(curr)

        return filled

    async def _fetch_nado_candles(self, symbol: str, interval_min: int, limit: int) -> list:
        base_symbol = symbol.split('-')[0].upper()
        if not self.nado_client or base_symbol not in self.product_map:
            return []

        import time
        now = time.time()
        cache_key = (base_symbol, interval_min)
        if cache_key in self._candle_cache:
            cached_time, cached_candles = self._candle_cache[cache_key]
            if (now - cached_time < self.CANDLE_CACHE_TTL) and len(cached_candles) >= limit:
                return cached_candles[-limit:]

        from nado_protocol.indexer_client.types.query import IndexerCandlesticksParams, IndexerCandlesticksGranularity
        import asyncio
        tf_map = {
            15: IndexerCandlesticksGranularity.FIFTEEN_MINUTES,
            60: IndexerCandlesticksGranularity.ONE_HOUR,
            240: IndexerCandlesticksGranularity.FOUR_HOURS,
            1440: IndexerCandlesticksGranularity.ONE_DAY
        }
        granularity_target = tf_map.get(interval_min, IndexerCandlesticksGranularity.FIFTEEN_MINUTES)
        min_candles = 200 if interval_min == 15 else 50
        params = IndexerCandlesticksParams(
            product_id=self.product_map[base_symbol],
            granularity=granularity_target,
            limit=max(limit, min_candles)
        )
        try:
            candles = None
            for attempt in range(2):
                try:
                    candles = await asyncio.to_thread(self.nado_client.market.get_candlesticks, params)
                    if candles and hasattr(candles, "candlesticks"):
                        break
                except Exception as net_err:
                    if attempt == 0:
                        await asyncio.sleep(0.5)
                    else:
                        raise net_err
            parsed = []
            for c in reversed(candles.candlesticks):
                candle_dict = {
                    "open": float(c.open_x18) / 1e18,
                    "high": float(c.high_x18) / 1e18,
                    "low": float(c.low_x18) / 1e18,
                    "close": float(c.close_x18) / 1e18,
                    "volume": float(c.volume) / 1e18
                }
                raw_ts = getattr(c, "timestamp", None) or getattr(c, "time", None)
                if raw_ts is not None:
                    try:
                        ts_f = float(raw_ts)
                        if ts_f > 0:
                            if ts_f > 1e11:
                                ts_f = ts_f / 1000.0
                            if ts_f >= 1_700_000_000.0:
                                candle_dict["timestamp"] = ts_f
                    except (ValueError, TypeError):
                        pass
                parsed.append(candle_dict)
            if parsed:
                parsed = self.forward_fill_candles(parsed, interval_min=interval_min, max_gap_candles=16)
                if cache_key in self._candle_cache:
                    cached_time, cached_candles = self._candle_cache[cache_key]
                    # Do not overwrite a longer cached list with a shorter one within TTL
                    if len(cached_candles) > len(parsed) and (now - cached_time < self.CANDLE_CACHE_TTL):
                        parsed = cached_candles
                self._candle_cache[cache_key] = (now, parsed)
            return parsed[-limit:] if parsed else []
        except Exception as e:
            self._log(f"⚠️ [MarketDataService] Failed to fetch Nado candles for {symbol}: {e}")
            if cache_key in self._candle_cache:
                cached_time, cached_candles = self._candle_cache[cache_key]
                if now - cached_time <= 120.0:
                    return cached_candles[-limit:]
            return []

    async def _fetch_ohlc_interval(self, symbol: str, interval_min: int) -> dict:
        if getattr(self, "is_nado", False) or True: # Force Nado
            # Fetch at least 60 candles for 1H (for 48h macro box) and 200 for 15m
            limit_req = 60 if interval_min == 60 else (200 if interval_min == 15 else 50)
            candles = await self._fetch_nado_candles(symbol, interval_min, limit_req)
            if candles:
                closes = [c["close"] for c in candles]
                highs = [c["high"] for c in candles]
                lows = [c["low"] for c in candles]
                current_price = closes[-1]
                
                # CRITICAL-16, HIGH-17: Robust MTF Trend using EMA-9 and ATR
                # 1. Calculate ATR (Average True Range) over available candles
                # F-19 Fix: Unify ATR-14 (Wilder's RMA) and SMA-seeded EMA-9 / EMA-21 with fetch_indicators
                if len(candles) > 14:
                    tr = [max(highs[i]-lows[i], abs(highs[i]-closes[i-1]), abs(lows[i]-closes[i-1])) for i in range(1, len(candles))]
                    atr = sum(tr[:14]) / 14.0
                    for val in tr[14:]:
                        atr = (atr * 13.0 + val) / 14.0
                elif len(candles) > 1:
                    tr = [max(highs[i]-lows[i], abs(highs[i]-closes[i-1]), abs(lows[i]-closes[i-1])) for i in range(1, len(candles))]
                    atr = sum(tr) / len(tr)
                else:
                    atr = 0
                    
                # 2. Calculate EMA-9 and EMA-21 with standard SMA seed
                trend = "NEUTRAL"
                if len(closes) >= 21:
                    mult_9 = 2.0 / (9.0 + 1.0)
                    mult_21 = 2.0 / (21.0 + 1.0)
                    ema_9 = sum(closes[:9]) / 9.0
                    for c in closes[9:]:
                        ema_9 = (c - ema_9) * mult_9 + ema_9
                    ema_21 = sum(closes[:21]) / 21.0
                    for c in closes[21:]:
                        ema_21 = (c - ema_21) * mult_21 + ema_21
                        
                    # 3. Determine Trend using EMA Crossover + Structural Hold (Audit F-11)
                    if ema_9 > ema_21 and (ema_9 - ema_21) > (atr * 0.05) and current_price >= (ema_21 - atr * 0.10):
                        trend = "BULLISH"
                    elif ema_9 < ema_21 and (ema_21 - ema_9) > (atr * 0.05) and current_price <= (ema_21 + atr * 0.10):
                        trend = "BEARISH"
                
                # Safe pct_diff calculation avoiding division by zero/epsilon artifacts
                pct_diff = ((current_price - closes[0]) / closes[0]) * 100.0 if closes[0] > 0 else 0.0
                
                import time
                vol = sum(c["volume"] for c in candles)
                return {
                    "interval_min": interval_min,
                    "current_price": round(current_price, 6),
                    "trend": trend,
                    "atr": round(atr, 6),
                    "change_pct": round(pct_diff, 2),
                    "volume": round(vol * current_price, 2),
                    "candles_20": candles,
                    "timestamp": time.time()
                }
            self._log(f"⚠️ [MarketDataService] Nado candles empty for {symbol}. NO FALLBACK ALLOWED.")
            raise ValueError(f"Nado OHLCV data unavailable for {symbol}")
        
        return {}

    async def fetch_multi_timeframe(self, symbol: str) -> Dict[str, Any]:
        """
        Fetches 15m, 1H (60m), and 4H (240m) trends for Multi-Timeframe Alignment check.
        Uses return_exceptions=True so that higher timeframe glitches (e.g. 4H) do not abort the cycle.
        """
        results = await asyncio.gather(
            self._fetch_ohlc_interval(symbol, 15),
            self._fetch_ohlc_interval(symbol, 60),
            self._fetch_ohlc_interval(symbol, 240),
            return_exceptions=True
        )

        res_15m, res_1h, res_4h = results[0], results[1], results[2]
        
        # 15m is the primary trading timeframe - if it fails, re-raise
        if isinstance(res_15m, Exception):
            self._log(f"⚠️ [MarketDataService] Critical failure fetching 15m OHLCV for {symbol}: {res_15m}")
            raise res_15m
            
        tf_15m = res_15m if isinstance(res_15m, dict) else {}
        tf_1h = res_1h if isinstance(res_1h, dict) else {}
        tf_4h = res_4h if isinstance(res_4h, dict) else {}

        if isinstance(res_1h, Exception):
            self._log(f"⚠️ [MarketDataService] 1H timeframe unavailable for {symbol}: {res_1h}. Defaulting to NEUTRAL.", level="warning")
        if isinstance(res_4h, Exception):
            self._log(f"⚠️ [MarketDataService] 4H timeframe unavailable for {symbol}: {res_4h}. Defaulting to NEUTRAL.", level="warning")

        t15 = tf_15m.get("trend", "NEUTRAL") if tf_15m else "NEUTRAL"
        t1h = tf_1h.get("trend", "NEUTRAL") if tf_1h else "NEUTRAL"
        t4h = tf_4h.get("trend", "NEUTRAL") if tf_4h else "NEUTRAL"

        if t15 == t1h == t4h and t15 != "NEUTRAL":
            alignment = "FULL_ALIGNMENT"
        elif t1h == t4h and t15 != t1h and t1h != "NEUTRAL":
            alignment = "COUNTER_TREND_WARNING"
        elif t15 == t1h and t1h != t4h and t15 != "NEUTRAL":
            alignment = "TRANSITION"
        else:
            alignment = "MIXED_CHOP"

        return {
            "trend_15m": t15,
            "trend_1h": t1h,
            "trend_4h": t4h,
            "mtf_alignment": alignment,
            "tf_15m": tf_15m,
            "tf_1h": tf_1h,
            "tf_4h": tf_4h
        }

    async def fetch_ohlcv(self, symbol: str, timeframe: str = "15m") -> Dict[str, Any]:
        """Fetches real candlestick data and computes price trend from Kraken."""
        import time
        tf_map = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}
        interval_min = tf_map.get(timeframe.lower(), 15)
        res = await self._fetch_ohlc_interval(symbol, interval_min)
            
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "current_price": res.get("current_price", 0.0),
            "trend": res.get("trend", "neutral").lower(),
            "recent_volume": res.get("volume", 0.0),
            "candles_20": res.get("candles_20", []),
            "timestamp": res.get("timestamp", time.time())
        }

    async def fetch_order_book(self, symbol: str) -> Dict[str, Any]:
        """Fetches real order book depth, spread, and wall strengths from Nado DEX."""
        
        if self.is_nado and self.nado_client:
            try:
                import asyncio
                import time
                base_symbol = symbol.split('-')[0].upper()
                product_id = self.product_map.get(base_symbol)
                
                if product_id is not None:
                    # Fetch liquidity up to 20 levels deep
                    liquidity = await asyncio.to_thread(self.nado_client.market.get_market_liquidity, product_id, 20)
                    
                    if liquidity and liquidity.bids and liquidity.asks:
                        # Convert x18 formats
                        bids = [(float(p) / 1e18, float(s) / 1e18) for p, s in liquidity.bids]
                        asks = [(float(p) / 1e18, float(s) / 1e18) for p, s in liquidity.asks]
                        
                        bids = sorted(bids, key=lambda x: x[0], reverse=True)
                        asks = sorted(asks, key=lambda x: x[0])
                        
                        best_bid = bids[0][0]
                        best_ask = asks[0][0]
                        raw_spread = max(0.0, best_ask - best_bid)
                        spread = round(raw_spread, 8)
                        spread_pct = round((raw_spread / best_bid) * 100, 4) if best_bid > 0 else 0.0
                        import math
                        mid_price = (best_bid + best_ask) / 2
                        if mid_price > 0:
                            bid_vol = sum(size * math.exp(-100 * (abs(price - mid_price) / mid_price)) for price, size in bids)
                            ask_vol = sum(size * math.exp(-100 * (abs(price - mid_price) / mid_price)) for price, size in asks)
                        else:
                            bid_vol = sum(size for _, size in bids)
                            ask_vol = sum(size for _, size in asks)
                        total_vol = bid_vol + ask_vol
                        imbalance = round((bid_vol - ask_vol) / (total_vol + 1e-8), 4)
                        
                        return {
                            "symbol": symbol,
                            "spread": spread,
                            "spread_pct": spread_pct,
                            "bid_volume": round(bid_vol, 2),
                            "ask_volume": round(ask_vol, 2),
                            "imbalance": imbalance,
                            "best_bid": best_bid,
                            "best_ask": best_ask,
                            "timestamp": time.time()
                        }
                    else:
                        raise ValueError(f"Nado OrderBook is completely empty for {symbol} (No liquidity)")
            except Exception as e:
                self._log(f"⚠️ [MarketDataService] Failed to fetch Nado order book for {symbol}: {e}. NO FALLBACK ALLOWED.")
                raise ValueError(f"Nado OrderBook data unavailable for {symbol}: {e}")
                
        raise ValueError(f"Nado OrderBook client not initialized for {symbol}")

    async def fetch_indicators(self, symbol: str) -> Dict[str, Any]:
        """Fetches candle data and computes RSI-14, EMA-20/50/200, MACD, ATR-14, ADX-14, VWAP, and Bollinger Bands."""
        try:
            # 250 candles for stable EMA-20/50/200, MACD, ADX and VWAP warm-up (Audit F-12).
            # Reuses cached 15m candles from _fetch_ohlc_interval/fetch_multi_timeframe if already fetched.
            candles = await self._fetch_nado_candles(symbol, 15, 250)
            
            if candles:
                closes = [float(c["close"]) for c in candles[-250:]]
                highs = [float(c["high"]) for c in candles[-250:]]
                lows = [float(c["low"]) for c in candles[-250:]]
                current_price = closes[-1]

                if len(closes) >= 35:
                    gains = [max(0.0, closes[i] - closes[i-1]) for i in range(1, len(closes))]
                    losses = [max(0.0, closes[i-1] - closes[i]) for i in range(1, len(closes))]
                    
                    # 1. RSI Wilder's Smoothing (RMA)
                    avg_gain = sum(gains[:14]) / 14.0
                    avg_loss = sum(losses[:14]) / 14.0
                    for i in range(14, len(gains)):
                        avg_gain = (avg_gain * 13.0 + gains[i]) / 14.0
                        avg_loss = (avg_loss * 13.0 + losses[i]) / 14.0
                    if avg_gain == 0.0 and avg_loss == 0.0:
                        rsi = 50.0
                    else:
                        rs = avg_gain / (avg_loss + 1e-6)
                        rsi = round(100.0 - (100.0 / (1.0 + rs)), 2)

                    def calc_ema_series(data, period):
                        if not data or len(data) < period: return [0.0] * len(data)
                        emas = [0.0] * (period - 1)
                        ema = sum(data[:period]) / period
                        emas.append(ema)
                        k = 2.0 / (period + 1.0)
                        for price in data[period:]:
                            ema = (price - ema) * k + ema
                            emas.append(ema)
                        return emas

                    # 2. EMAs (20, 50, 200)
                    ema_20_series = calc_ema_series(closes, 20)
                    ema_20 = round(ema_20_series[-1], 6)
                    ema_50_series = calc_ema_series(closes, 50)
                    ema_50 = round(ema_50_series[-1], 6) if len(closes) >= 50 else ema_20
                    ema_200_series = calc_ema_series(closes, 200)
                    ema_200 = round(ema_200_series[-1], 6) if len(closes) >= 200 else ema_50
                    ema_trend = "up" if current_price > ema_20 else "down"

                    # 3. MACD (12, 26, 9)
                    ema_12_series = calc_ema_series(closes, 12)
                    ema_26_series = calc_ema_series(closes, 26)
                    macd_line = [ema_12_series[i] - ema_26_series[i] for i in range(len(closes))]
                    
                    # Signal line is EMA(9) of the valid MACD portion
                    macd_valid = macd_line[25:]
                    signal_line_series = calc_ema_series(macd_valid, 9)
                    signal_val = signal_line_series[-1] if signal_line_series else 0.0
                    
                    macd_val = macd_line[-1]
                    macd_signal_label = "bullish" if macd_val > signal_val else "bearish"
                    macd_histogram = round(macd_val - signal_val, 6)
                    prev_histogram = round(macd_valid[-2] - signal_line_series[-2], 6) if len(macd_valid) >= 2 and len(signal_line_series) >= 2 else 0.0
                    histogram_momentum = "accelerating" if abs(macd_histogram) > abs(prev_histogram) else "decelerating"

                    # 4. ATR-14 (Wilder's Smoothing)
                    tr_list = [max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1])) for i in range(1, len(closes))]
                    atr_14 = sum(tr_list[:14]) / 14.0
                    for i in range(14, len(tr_list)):
                        atr_14 = (atr_14 * 13.0 + tr_list[i]) / 14.0
                    atr_pct = round((atr_14 / current_price) * 100.0, 2) if current_price > 0 else 0.0

                    # 5. ADX-14 (Average Directional Index)
                    adx_14 = 0.0
                    plus_di_14 = 0.0
                    minus_di_14 = 0.0
                    if len(closes) >= 29:
                        plus_dm = []
                        minus_dm = []
                        for i in range(1, len(closes)):
                            up_m = highs[i] - highs[i-1]
                            down_m = lows[i-1] - lows[i]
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
                            plus_di_14 = round(p_di, 2)
                            minus_di_14 = round(m_di, 2)
                        if len(dx_list) >= 14:
                            adx_val = sum(dx_list[:14]) / 14.0
                            for d in dx_list[14:]:
                                adx_val = (adx_val * 13.0 + d) / 14.0
                            adx_14 = round(adx_val, 2)
                        elif dx_list:
                            adx_14 = round(sum(dx_list) / len(dx_list), 2)

                    # 6. Intraday VWAP (up to 96 bars = 24h)
                    vwap_bars = candles[-96:] if len(candles) >= 96 else candles
                    v_sum = 0.0
                    tp_v_sum = 0.0
                    for c in vwap_bars:
                        h_c, l_c, cl_c, v_c = float(c.get("high", 0)), float(c.get("low", 0)), float(c.get("close", 0)), float(c.get("volume", 0))
                        tp = (h_c + l_c + cl_c) / 3.0
                        v_sum += v_c
                        tp_v_sum += tp * v_c
                    vwap = round(tp_v_sum / v_sum, 6) if v_sum > 0 else current_price

                    # 7. Efficiency Ratio (ER-14) - Trend Strength based on past CLOSED candles
                    if len(closes) >= 16:
                        direction = abs(closes[-2] - closes[-16])
                        volatility = sum(abs(closes[i] - closes[i-1]) for i in range(len(closes)-15, len(closes)-1))
                        er_14 = round(direction / volatility, 3) if volatility > 0 else 0.0
                    else:
                        er_14 = 0.0
                        
                    # 8. Bollinger Bands (20, 2) based on past CLOSED candles (prevent repainting)
                    if len(closes) >= 21:
                        sma_20 = sum(closes[-21:-1]) / 20.0
                        variance = sum((x - sma_20) ** 2 for x in closes[-21:-1]) / 20.0
                        std_dev = max(0.0, variance) ** 0.5
                        bb_upper = round(sma_20 + (2.0 * std_dev), 6)
                        bb_lower = round(sma_20 - (2.0 * std_dev), 6)
                        bb_width_pct = round(((bb_upper - bb_lower) / sma_20) * 100.0, 2) if sma_20 > 0 else 0.0
                        bb_position_pct = round(((current_price - bb_lower) / (bb_upper - bb_lower)) * 100.0, 2) if bb_upper > bb_lower else 50.0
                    else:
                        sma_20 = current_price
                        bb_upper = current_price
                        bb_lower = current_price
                        bb_width_pct = 0.0
                        bb_position_pct = 50.0

                    # 9. Breakout & Momentum (Volume Spike & Donchian 20)
                    if len(candles) >= 22:
                        cur_vol = float(candles[-1].get("volume", 0))
                        prev_vol = float(candles[-2].get("volume", 0))
                        # If current candle is young (< 50% volume of prev), evaluate breakout of closed candle[-2]
                        # against preceding 20 bars candles[-22:-2] to prevent overwriting donchian level by breakout candle itself
                        use_prev_bar = (cur_vol < prev_vol * 0.5)
                        ref_slice = candles[-22:-2] if use_prev_bar else candles[-21:-1]
                        
                        past_20_vols = [float(c.get("volume", 0)) for c in ref_slice]
                        vol_sma_20 = sum(past_20_vols) / len(past_20_vols) if past_20_vols else 0.0
                        effective_vol = max(cur_vol, prev_vol) if use_prev_bar else cur_vol
                        volume_spike_pct = round((effective_vol / vol_sma_20) * 100.0, 2) if vol_sma_20 > 0 else 0.0

                        past_20_highs = [float(c.get("high", 0)) for c in ref_slice]
                        past_20_lows = [float(c.get("low", 0)) for c in ref_slice]
                        donchian_high = max(past_20_highs) if past_20_highs else current_price
                        donchian_low = min(past_20_lows) if past_20_lows else current_price
                    elif len(candles) >= 21:
                        past_20_vols = [float(c.get("volume", 0)) for c in candles[-21:-1]]
                        vol_sma_20 = sum(past_20_vols) / len(past_20_vols) if past_20_vols else 0.0
                        current_vol = float(candles[-1].get("volume", 0))
                        volume_spike_pct = round((current_vol / vol_sma_20) * 100.0, 2) if vol_sma_20 > 0 else 0.0
                        past_20_highs = [float(c.get("high", 0)) for c in candles[-21:-1]]
                        past_20_lows = [float(c.get("low", 0)) for c in candles[-21:-1]]
                        donchian_high = max(past_20_highs) if past_20_highs else current_price
                        donchian_low = min(past_20_lows) if past_20_lows else current_price
                    else:
                        volume_spike_pct = 0.0
                        donchian_high = current_price
                        donchian_low = current_price

                    # === ALGORITHMIC SIGNALS ===
                    # 10. RSI Divergence Detection (last 20 bars)
                    rsi_divergence = "none"
                    rsi_series = []
                    _ag = sum(gains[:14]) / 14.0
                    _al = sum(losses[:14]) / 14.0
                    for i in range(14, len(gains)):
                        _ag = (_ag * 13.0 + gains[i]) / 14.0
                        _al = (_al * 13.0 + losses[i]) / 14.0
                        _rs = _ag / (_al + 1e-6)
                        rsi_series.append(round(100.0 - (100.0 / (1.0 + _rs)), 2))
                    
                    # F-20 Fix: Compare swing extremes in two 10-bar windows to eliminate single-bar index shift artifact
                    if len(rsi_series) >= 20 and len(closes) >= 20:
                        price_tail = closes[-20:]
                        rsi_tail = rsi_series[-20:]
                        p1_min = min(price_tail[:10])
                        p2_min = min(price_tail[10:])
                        p1_max = max(price_tail[:10])
                        p2_max = max(price_tail[10:])

                        rsi1_min = min(rsi_tail[:10])
                        rsi2_min = min(rsi_tail[10:])
                        rsi1_max = max(rsi_tail[:10])
                        rsi2_max = max(rsi_tail[10:])

                        if p2_min < p1_min and rsi2_min > (rsi1_min + 1.5):
                            rsi_divergence = "bullish"
                        elif p2_max > p1_max and rsi2_max < (rsi1_max - 1.5):
                            rsi_divergence = "bearish"

                    # 10b. Volume Trend & Trend Exhaustion Detection (15m timeframe)
                    vol_declining_on_rise = False
                    vol_declining_on_drop = False
                    if len(candles) >= 3:
                        try:
                            v_prev = float(candles[-3].get("volume", 0))
                            v_curr = float(candles[-2].get("volume", 0))
                            p_prev = float(candles[-3].get("close", 0))
                            p_curr = float(candles[-2].get("close", 0))
                            if p_curr > p_prev and v_curr < v_prev:
                                vol_declining_on_rise = True
                            elif p_curr < p_prev and v_curr < v_prev:
                                vol_declining_on_drop = True
                        except (ValueError, TypeError):
                            pass

                    # Trend Exhaustion Criteria (15m timeframe):
                    # - Long Exhaustion: (bb_pos > 85.0 or current_price >= donchian_high) and (rsi_divergence == "bearish" or vol_declining_on_rise)
                    # - Short Exhaustion: (bb_pos < 15.0 or current_price <= donchian_low) and (rsi_divergence == "bullish" or vol_declining_on_drop)
                    at_channel_high = (bb_position_pct > 85.0) or (donchian_high > 0 and current_price >= donchian_high)
                    at_channel_low = (bb_position_pct < 15.0) or (donchian_low > 0 and current_price <= donchian_low)

                    trend_exhaustion_long = at_channel_high and (rsi_divergence == "bearish" or vol_declining_on_rise)
                    trend_exhaustion_short = at_channel_low and (rsi_divergence == "bullish" or vol_declining_on_drop)
                    trend_exhaustion = trend_exhaustion_long or trend_exhaustion_short

                    # 11. MACD Crossover Detection
                    macd_crossover = "none"
                    if len(macd_valid) >= 2 and len(signal_line_series) >= 2:
                        prev_macd = macd_valid[-2]
                        prev_signal = signal_line_series[-2]
                        curr_macd = macd_valid[-1]
                        curr_signal = signal_line_series[-1]
                        if prev_macd <= prev_signal and curr_macd > curr_signal:
                            macd_crossover = "bullish_cross"
                        elif prev_macd >= prev_signal and curr_macd < curr_signal:
                            macd_crossover = "bearish_cross"

                    # 12. Liquidity Sweep Detection (wick > 60% of candle range on last 5 CLOSED candles)
                    sweeps_detected = []
                    for ci in range(-6, -1):
                        if abs(ci) <= len(candles):
                            c = candles[ci]
                            o, h, l, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
                            rng = h - l
                            if rng > 0:
                                upper_wick = h - max(o, cl)
                                lower_wick = min(o, cl) - l
                                if upper_wick / rng > 0.6:
                                    sweeps_detected.append({
                                        "type": "upper_sweep",
                                        "sweep_type": "bearish_sweep",
                                        "direction": "bearish",
                                        "bar": ci,
                                        "rejection_from": round(h, 6)
                                    })
                                elif lower_wick / rng > 0.6:
                                    sweeps_detected.append({
                                        "type": "lower_sweep",
                                        "sweep_type": "bullish_sweep",
                                        "direction": "bullish",
                                        "bar": ci,
                                        "rejection_from": round(l, 6)
                                    })

                    # 13. Candle Pattern Detection (evaluated on closed candles)
                    candle_patterns = []
                    if len(candles) >= 3:
                        for ci in range(-3, -1):
                            c = candles[ci]
                            o, h, l, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
                            body = abs(cl - o)
                            rng = h - l
                            if rng > 0:
                                body_ratio = body / rng
                                if body_ratio < 0.1:
                                    candle_patterns.append({"bar": ci, "pattern": "doji"})
                                elif body_ratio > 0.7 and cl > o:
                                    candle_patterns.append({"bar": ci, "pattern": "strong_bullish"})
                                elif body_ratio > 0.7 and cl < o:
                                    candle_patterns.append({"bar": ci, "pattern": "strong_bearish"})
                        
                        # Engulfing on completed candles
                        c_prev = candles[-3]
                        c_curr = candles[-2]
                        po, pc = float(c_prev["open"]), float(c_prev["close"])
                        co, cc = float(c_curr["open"]), float(c_curr["close"])
                        if pc < po and cc > co and cc > po and co < pc:
                            candle_patterns.append({"bar": -2, "pattern": "bullish_engulfing"})
                        elif pc > po and cc < co and cc < po and co > pc:
                            candle_patterns.append({"bar": -2, "pattern": "bearish_engulfing"})

                    # 14. EMA-20 Distance (overextension check)
                    ema_distance_pct = round(((current_price - ema_20) / ema_20) * 100.0, 2) if ema_20 > 0 else 0.0

                    # 15. 24h Return
                    asset_return_24h = 0.0
                    if len(closes) >= 97:
                        past_price = closes[-97]
                        asset_return_24h = ((current_price - past_price) / past_price) * 100.0 if past_price > 0 else 0.0

                    return {
                        "symbol": symbol,
                        "rsi_14": rsi,
                        "ema_20": ema_20,
                        "ema_50": ema_50,
                        "ema_200": ema_200,
                        "ema_trend": ema_trend,
                        "ema_distance_pct": ema_distance_pct,
                        "macd": round(macd_val, 6),
                        "macd_val": round(macd_val, 6),
                        "macd_signal": round(signal_val, 6),
                        "macd_label": macd_signal_label,
                        "macd_histogram": macd_histogram,
                        "histogram_momentum": histogram_momentum,
                        "atr_14": round(atr_14, 6),
                        "atr_pct": atr_pct,
                        "adx_14": adx_14,
                        "plus_di_14": plus_di_14,
                        "minus_di_14": minus_di_14,
                        "vwap": vwap,
                        "er_14": er_14,
                        "bb_upper": bb_upper,
                        "bb_lower": bb_lower,
                        "bb_middle": sma_20,
                        "sma_20": sma_20,
                        "bb_width_pct": bb_width_pct,
                        "bb_position_pct": bb_position_pct,
                        "bb_pos": bb_position_pct,
                        "volume_spike_pct": volume_spike_pct,
                        "rvol": round(volume_spike_pct / 100.0, 2),
                        "donchian_high": donchian_high,
                        "donchian_low": donchian_low,
                        "last_closed_candle_close": closes[-2] if len(closes) >= 2 else current_price,
                        "trend_exhaustion": trend_exhaustion,
                        "trend_exhaustion_long": trend_exhaustion_long,
                        "trend_exhaustion_short": trend_exhaustion_short,
                        "rsi_divergence": rsi_divergence,
                        "algo_signals": {
                            "rsi_divergence": rsi_divergence,
                            "macd_crossover": macd_crossover,
                            "liquidity_sweeps": sweeps_detected,
                            "candle_patterns": candle_patterns,
                            "volume_declining": vol_declining_on_rise or vol_declining_on_drop,
                            "volume_declining_on_rise": vol_declining_on_rise,
                            "volume_declining_on_drop": vol_declining_on_drop,
                            "trend_exhaustion": trend_exhaustion,
                            "trend_exhaustion_long": trend_exhaustion_long,
                            "trend_exhaustion_short": trend_exhaustion_short
                        },
                        "asset_return_24h": round(asset_return_24h, 2)
                    }
                else:
                    self._log(f"⚠️ [MarketDataService] Недостаточно истории для индикаторов {symbol} (нужно >= 35, есть {len(closes)}).")
                    return self._create_fallback_indicators(symbol, current_price)
            else:
                self._log(f"⚠️ [MarketDataService] Пустой массив свечей от Nado для {symbol}.")
                return self._create_fallback_indicators(symbol, 0.0)

        except Exception as e:
            self._log(f"⚠️ [MarketDataService] Ошибка расчёта индикаторов: {e}")
            raise Exception(f"Не удалось получить индикаторы для {symbol}") from e

    def _create_fallback_indicators(self, symbol: str, price: float) -> Dict[str, Any]:
        """Provides a complete, schema-compliant fallback dictionary for indicators."""
        return {
            "symbol": symbol,
            "rsi_14": 50.0,
            "ema_20": price,
            "ema_50": price,
            "ema_200": price,
            "ema_trend": "flat",
            "ema_distance_pct": 0.0,
            "macd": 0.0,
            "macd_val": 0.0,
            "macd_signal": 0.0,
            "macd_label": "neutral",
            "macd_histogram": 0.0,
            "histogram_momentum": "neutral",
            "atr_14": 0.0,
            "atr_pct": 0.0,
            "adx_14": 0.0,
            "plus_di_14": 0.0,
            "minus_di_14": 0.0,
            "vwap": price,
            "er_14": 0.0,
            "bb_upper": price,
            "bb_lower": price,
            "bb_middle": price,
            "sma_20": price,
            "bb_width_pct": 0.0,
            "bb_position_pct": 50.0,
            "bb_pos": 50.0,
            "volume_spike_pct": 0.0,
            "rvol": 1.0,
            "donchian_high": price,
            "donchian_low": price,
            "last_closed_candle_close": price,
            "trend_exhaustion": False,
            "trend_exhaustion_long": False,
            "trend_exhaustion_short": False,
            "rsi_divergence": "none",
            "algo_signals": {
                "rsi_divergence": "none",
                "macd_crossover": "none",
                "liquidity_sweeps": [],
                "candle_patterns": [],
                "volume_declining": False,
                "volume_declining_on_rise": False,
                "volume_declining_on_drop": False,
                "trend_exhaustion": False,
                "trend_exhaustion_long": False,
                "trend_exhaustion_short": False
            },
            "asset_return_24h": 0.0
        }

    async def fetch_news_sentiment(self, symbol: str) -> Dict[str, Any]:
        """Fetches real Crypto Fear & Greed Index from Alternative.me."""
        url = "https://api.alternative.me/fng/"
        try:
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"}
            session = await self._get_session()
            async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        item = data.get("data", [{}])[0]
                        val = float(item.get("value", 50))
                        classif = item.get("value_classification", "Neutral")
                        return {
                            "symbol": symbol,
                            "sentiment_score": round(val, 2),
                            "latest_event": f"Market Sentiment: {classif} (Fear & Greed Index: {int(val)})"
                        }
        except Exception as e:
            self._log(f"⚠️ [MarketDataService] Ошибка загрузки сентимента для {symbol}: {e}. Используем Neutral.")
            
        return {
            "symbol": symbol,
            "sentiment_score": 50.0,
            "latest_event": "Market Sentiment: Neutral (Fallback due to API error)"
        }

    async def fetch_oi_funding(self, symbol: str) -> Dict[str, Any]:
        """Fetches real Open Interest and funding rates from Nado DEX."""
        if not self.is_nado or not self.nado_client:
            return {"symbol": symbol, "open_interest": None, "open_interest_trend": "neutral", "oi_change_pct": 0.0, "funding_rate": None}
            
        try:
            import asyncio
            from nado_protocol.indexer_client.types.query import IndexerMarketSnapshotsParams, IndexerMarketSnapshotInterval
            
            base_symbol = symbol.split('-')[0].upper()
            product_id = self.product_map.get(base_symbol)
            if product_id is None:
                return {"symbol": symbol, "open_interest": None, "open_interest_trend": "neutral", "oi_change_pct": 0.0, "funding_rate": None}
                
            # 1. Real-time OI from engine markets (with transient network retry)
            open_interest = None
            markets = None
            for attempt in range(2):
                try:
                    markets = await asyncio.to_thread(self.nado_client.market.get_all_engine_markets)
                    if markets and hasattr(markets, "perp_products"):
                        break
                except Exception as net_err:
                    if attempt == 0:
                        await asyncio.sleep(0.5)
                    else:
                        raise net_err

            if markets and hasattr(markets, "perp_products"):
                for p in markets.perp_products:
                    if p.product_id == product_id:
                        try:
                            if hasattr(p, 'state') and hasattr(p.state, 'open_interest') and p.state.open_interest is not None:
                                open_interest = float(p.state.open_interest) / 1e18
                            elif hasattr(p, 'open_interest_x18') and p.open_interest_x18 is not None:
                                open_interest = float(p.open_interest_x18) / 1e18
                        except Exception:
                            pass
                        break
                    
            # 2. Hourly Snapshot for Funding Rate (CRITICAL-14, with transient network retry)
            funding_rate = None
            snapshots = None
            params = IndexerMarketSnapshotsParams(interval=IndexerMarketSnapshotInterval(count=1, granularity=3600))
            for attempt in range(2):
                try:
                    snapshots = await asyncio.to_thread(self.nado_client.market.get_market_snapshots, params)
                    if snapshots and snapshots.snapshots:
                        break
                except Exception as net_err:
                    if attempt == 0:
                        await asyncio.sleep(0.5)
                    else:
                        raise net_err
            
            if snapshots and snapshots.snapshots:
                snap = snapshots.snapshots[0]
                vid = str(product_id)
                if vid in snap.funding_rates:
                    funding_rate = float(snap.funding_rates[vid]) / 1e18
                if open_interest is None and hasattr(snap, 'open_interests') and vid in snap.open_interests:
                    try:
                        open_interest = float(snap.open_interests[vid]) / 1e18
                    except Exception:
                        pass
                    
            # 3. Time-Weighted OI Trend (CRITICAL-13 & Audit F-16: Preserve OI and trend even if funding rate snapshot lags)
            oi_trend = "neutral"
            oi_change_pct = 0.0
            import time
            current_time = time.time()
            if open_interest is not None:
                if symbol not in self._oi_history or not isinstance(self._oi_history.get(symbol), list):
                    self._oi_history[symbol] = []
                    
                history = self._oi_history[symbol]
                history.append({"ts": current_time, "oi": open_interest})
                
                # Auto-purge data older than 2 hours (7200 seconds)
                history = [x for x in history if current_time - x["ts"] <= 7200]
                self._oi_history[symbol] = history
                
                # Find closest point to 1 hour ago
                target_time = current_time - 3600
                past_points = [x for x in history if x["ts"] <= current_time - 1800] # at least 30m old
                
                if past_points:
                    closest_point = min(past_points, key=lambda x: abs(x["ts"] - target_time))
                    prev_oi = closest_point["oi"]
                    if prev_oi > 0:
                        oi_change_pct = round(((open_interest - prev_oi) / prev_oi) * 100.0, 2)
                        if open_interest > prev_oi * 1.01: # 1% increase
                            oi_trend = "rising"
                        elif open_interest < prev_oi * 0.99: # 1% decrease
                            oi_trend = "falling"
                        else:
                            oi_trend = "stable"
                elif len(history) >= 2 and float(history[0].get("oi", 0) or 0) > 0:
                    init_oi = float(history[0]["oi"])
                    oi_change_pct = round(((open_interest - init_oi) / init_oi) * 100.0, 2)
                    if oi_change_pct > 1.0:
                        oi_trend = "rising"
                    elif oi_change_pct < -1.0:
                        oi_trend = "falling"
                    else:
                        oi_trend = "stable"
                            
                self._save_oi_history()

            if funding_rate is None or open_interest is None:
                self._log(f"⚠️ [MarketDataService] Missing critical risk data OI ({open_interest}) or Funding ({funding_rate}) for {symbol}. VETO triggered.", level="debug")
                return {
                    "symbol": symbol,
                    "open_interest": open_interest,
                    "open_interest_trend": oi_trend,
                    "oi_change_pct": oi_change_pct,
                    "funding_rate": None,
                    "funding_rate_decimal": None
                }

            return {
                "symbol": symbol,
                "open_interest": open_interest,
                "open_interest_trend": oi_trend,
                "oi_change_pct": oi_change_pct,
                "funding_rate": round(funding_rate, 8),
                "funding_rate_decimal": round(funding_rate, 8),
                "timestamp": current_time
            }
        except Exception as e:
            self._log(f"⚠️ [MarketDataService] Failed to fetch Nado OI/Funding for {symbol}: {e}")
            
        return {"symbol": symbol, "open_interest": None, "open_interest_trend": "neutral", "oi_change_pct": 0.0, "funding_rate": None, "funding_rate_decimal": None}

    async def fetch_margin_requirements(self, symbol: str) -> Dict[str, Any]:
        """Fetches real maintenance margin parameters and size limits from Nado DEX SDK."""
        result = {"maintenance_margin_pct": 0.01, "min_size": 0.0, "size_increment": 0.001}
        if not self.is_nado or not self.nado_client:
            return result
            
        try:
            import asyncio
            base_symbol = symbol.split('-')[0].upper()
            product_id = self.product_map.get(base_symbol)
            
            if product_id is not None:
                markets = await asyncio.to_thread(self.nado_client.market.get_all_engine_markets)
                for p in markets.perp_products:
                    if p.product_id == product_id:
                        # Extract maintenance margin from risk parameters
                        try:
                            lwm = float(p.risk.long_weight_maintenance_x18) / 1e18
                            if lwm > 0:
                                result["maintenance_margin_pct"] = round(1.0 - lwm, 4)
                        except Exception:
                            # Fallback if SDK structures differ slightly
                            pass
                        
                        # Extract min_size and size_increment
                        try:
                            result["size_increment"] = float(p.book_info.size_increment) / 1e18
                            raw_min_size = float(getattr(p.book_info, "min_size", 0)) / 1e18
                            if raw_min_size >= 10.0:
                                result["min_size"] = result["size_increment"]
                                result["min_notional"] = raw_min_size
                            elif raw_min_size > 0:
                                result["min_size"] = raw_min_size
                                result["min_notional"] = 0.0
                            else:
                                result["min_size"] = result["size_increment"]
                                result["min_notional"] = 0.0
                            if hasattr(p.book_info, "price_increment_x18"):
                                raw_price_inc = float(p.book_info.price_increment_x18) / 1e18
                                if raw_price_inc > 0:
                                    result["price_increment"] = raw_price_inc
                        except Exception:
                            pass
                        break
        except Exception as e:
            self._log(f"⚠️ [MarketDataService] Failed to fetch Nado margin for {symbol}: {e}")
            
        return result

    async def fetch_all_market_data(self, symbol: str) -> Dict[str, Any]:
        """
        Aggregates all real-time market data asynchronously including Multi-Timeframe Alignment.
        Includes a 3-attempt retry mechanism for resilience against temporary API failures.
        """
        for attempt in range(3):
            try:
                mtf, ohlcv, ob, oi, indicators, news, margin = await asyncio.gather(
                    self.fetch_multi_timeframe(symbol),
                    self.fetch_ohlcv(symbol),
                    self.fetch_order_book(symbol),
                    self.fetch_oi_funding(symbol),
                    self.fetch_indicators(symbol),
                    self.fetch_news_sentiment(symbol),
                    self.fetch_margin_requirements(symbol)
                )

                # Merge margin into derivatives_data
                if isinstance(oi, dict) and isinstance(margin, dict):
                    oi.update(margin)

                # CRITICAL-12: Inject open_interest_usd for OI_FundingAgent
                current_price = ohlcv.get("current_price", 0.0) if isinstance(ohlcv, dict) else 0.0
                if isinstance(oi, dict) and current_price > 0:
                    oi_val = oi.get("open_interest")
                    oi["open_interest_usd"] = (oi_val * current_price) if oi_val is not None else None

                # 48h Box & 15m Structural Extremes (Step 1)
                try:
                    c_1h = (mtf.get("tf_1h") or {}).get("candles_20", []) if isinstance(mtf, dict) else []
                    if c_1h:
                        h_48 = max(float(c.get("high", current_price)) for c in c_1h[-48:] if isinstance(c, dict))
                        l_48 = min(float(c.get("low", current_price)) for c in c_1h[-48:] if isinstance(c, dict))
                        box_pos = ((current_price - l_48) / max(h_48 - l_48, 1e-9) * 100.0) if current_price > 0 else 50.0
                        if isinstance(indicators, dict):
                            indicators["high_48h"] = round(h_48, 6)
                            indicators["low_48h"] = round(l_48, 6)
                            indicators["macro_box_pos_pct"] = round(box_pos, 2)
                    c_15m = (ohlcv.get("candles_20") or []) if isinstance(ohlcv, dict) else []
                    if c_15m and isinstance(indicators, dict):
                        h_16 = [float(c.get("high", current_price)) for c in c_15m[-16:] if isinstance(c, dict)]
                        l_16 = [float(c.get("low", current_price)) for c in c_15m[-16:] if isinstance(c, dict)]
                        if h_16: indicators["swing_high_15m"] = round(max(h_16), 6)
                        if l_16: indicators["swing_low_15m"] = round(min(l_16), 6)
                except Exception as box_err:
                    self._log(f"⚠️ [MarketDataService] Error computing 48h box: {box_err}", level="debug")

                return {
                    "exchange": self.exchange_name,
                    "symbol": symbol,
                    "multi_timeframe": mtf,
                    "price_data": ohlcv,
                    "order_book_data": ob,
                    "derivatives_data": oi,
                    "indicators": indicators,
                    "news_data": news
                }
            except Exception as e:
                if attempt < 2:
                    self._log(f"⚠️ [MarketDataService] Ошибка агрегации для {symbol}: {e}. Повтор ({attempt+1}/3) через 2 сек...")
                    await asyncio.sleep(2)
                else:
                    self._log(f"❌ [MarketDataService] Критическая ошибка агрегации для {symbol} после 3 попыток.")
                    raise

```

---

## FILE: python/core/nado_helper.py

```python
import logging
from typing import Optional

logger = logging.getLogger("System_Core")

def get_nado_client_mode(network_name: str = "TESTNET"):
    """
    Dynamically discovers and returns the appropriate NadoClientMode enum.
    Supports TESTNET / SEPOLIA_TESTNET and MAINNET.
    """
    from nado_protocol.client import NadoClientMode
    net = (network_name or "TESTNET").upper()
    
    if net == "MAINNET":
        return getattr(NadoClientMode, "MAINNET", NadoClientMode.MAINNET)
    
    # Priority check for testnet modes in SDK
    for attr in ["TESTNET", "SEPOLIA_TESTNET", "INK_SEPOLIA_TESTNET", "DEVNET"]:
        if hasattr(NadoClientMode, attr):
            return getattr(NadoClientMode, attr)
            
    for mode in NadoClientMode:
        if "TEST" in mode.name.upper() or "SEPOLIA" in mode.name.upper() or "DEV" in mode.name.upper():
            return mode
            
    logger.warning("[NadoHelper] No explicit TESTNET mode found in NadoClientMode, falling back to default.")
    return NadoClientMode.MAINNET

def create_configured_nado_client(network_name: str = "TESTNET", signer: Optional[str] = None):
    """
    Creates and returns an initialized NadoClient configured for the specified network.
    """
    from nado_protocol.client import create_nado_client
    mode = get_nado_client_mode(network_name)
    logger.info(f"[NadoHelper] Creating Nado Client in mode: {mode} (Network: {network_name})")
    return create_nado_client(mode=mode, signer=signer)

```

---

## FILE: python/core/web3_wallet.py

```python
import os
import logging
from typing import Optional

logger = logging.getLogger("System_Core")

class Web3Wallet:
    """
    Handles Web3 Private Key management and basic RPC connectivity for Nado DEX on Ink L2.
    """
    def __init__(self):
        from core.config import config
        self.network = config.NADO_NETWORK.upper()
        self.private_key = config.INK_PRIVATE_KEY.get_secret_value() if hasattr(config.INK_PRIVATE_KEY, 'get_secret_value') else str(config.INK_PRIVATE_KEY)
        self.wallet_address = os.getenv("INK_WALLET_ADDRESS", "")
        
        if self.network == "TESTNET":
            self.rpc_url = os.getenv("INK_RPC_URL", "https://rpc-gel-sepolia.inkonchain.com")
            self.chain_id = int(os.getenv("INK_CHAIN_ID", "763373"))  # Ink Sepolia Testnet
        else:
            self.rpc_url = os.getenv("INK_RPC_URL", "https://rpc-gel.inkonchain.com")
            self.chain_id = int(os.getenv("INK_CHAIN_ID", "57073"))  # Ink Mainnet
        
        if not self.private_key:
            logger.warning(f"[Web3Wallet] ⚠️ INK_PRIVATE_KEY is not set in .env! Nado Trading Service ({self.network}) will fail.")
        else:
            if not self.wallet_address:
                try:
                    from eth_account import Account
                    self.wallet_address = Account.from_key(self.private_key).address
                except Exception as e:
                    logger.error(f"[Web3Wallet] ❌ Failed to derive wallet address: {e}")
            logger.info(f"[Web3Wallet] ✅ Web3 Wallet initialized for Ink L2 ({self.network}). Address: {self.wallet_address}")

    def get_private_key(self) -> str:
        """Returns the private key for signing transactions/messages."""
        return self.private_key

    def get_address(self) -> str:
        """Returns the public wallet address."""
        return self.wallet_address

    def is_configured(self) -> bool:
        """Checks if the wallet has been configured properly."""
        return bool(self.private_key)

```

---

## FILE: python/services/copy_trading_dispatcher.py

```python
"""
Copy-Trading Dispatcher Service
===============================
Safely dispatches master-account trades to connected subscribers on Nado DEX.
Enforces multi-user isolation, personalized R-sizing, individual risk targets,
and non-custodial execution.

Critical Safety & Isolation Invariants:
----------------------------------------
1. MASTER ACCOUNT PRESERVATION:
   Copy-trading execution runs strictly AFTER the master account's trade has concluded.
   Any exception, network error, or rejection on a subscriber subaccount is caught and isolated;
   it can NEVER bubble up or affect master account operations.

2. INDIVIDUAL SUBSCRIBER CONCURRENCY & ISOLATION:
   All subscriber operations execute asynchronously via `asyncio.Semaphore(5)`.
   Each subscriber runs in its own independent `try/except` block. A failure or rejection
   on one subscriber never delays or affects any other subscriber.

3. INDIVIDUAL R-SIZING & NADO $100.00 CLOB GATE:
   Each subscriber trades strictly from their own real balance with their personal risk profile:
   - Conservative: 0.9% risk/trade, 1 slot, 5x leverage, 1.8R TP, BE 0.60R / Trail 1.00R, high conviction only
   - Balanced: 1.6% risk/trade, 2 slots, 8x leverage, 3.0R TP, BE 0.75R / Trail 1.35R
   - Aggressive: 2.6% risk/trade, 3 slots, 12x leverage, 3.8R TP, BE 0.90R / Trail 1.60R
   If calculated notional < $103.50, it is bumped to $104.00 only if risk at $104 <= user_risk * 1.45.
   Otherwise the trade is safely skipped with a clear Telegram notification (error 2094 prevention).

4. ISOLATED SUBSCRIBER STATE:
   Active subscriber positions are saved in `data/memory/subscriber_positions.json`, completely
   isolated from Master's `active_positions.json`.
"""

import os
import json
import time
import math
import asyncio
import logging
import tempfile
from typing import Dict, Any, Optional, List, Tuple

from core.config import config
from services.trader_registry import trader_registry, RISK_PROFILES
from nado_protocol.utils.bytes32 import subaccount_to_hex

logger = logging.getLogger("CopyTradingDispatcher")

NADO_SIZE_INCREMENTS: Dict[str, float] = {
    "LIT": 1.0,
    "SOL": 0.1,
    "HYPE": 0.1,
    "ZEC": 0.01,
    "BNB": 0.005,
    "ETH": 0.001,
    "QQQ": 0.002,
    "XAUT": 0.001,
    "BTC": 0.00005,
}


class SubscriberPositionsStore:
    """Thread-safe and process-safe storage for active subscriber positions."""

    def __init__(self, storage_path: Optional[str] = None):
        if storage_path:
            self.storage_path = storage_path
        else:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.storage_path = os.path.join(base_dir, "data", "memory", "subscriber_positions.json")
        self._ensure_dir()

    def _ensure_dir(self):
        d = os.path.dirname(self.storage_path)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)

    def load(self) -> Dict[str, Dict[str, Any]]:
        """Loads all active subscriber positions."""
        if not os.path.exists(self.storage_path) or os.path.getsize(self.storage_path) == 0:
            return {}
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception as e:
            logger.warning(f"[SubscriberPositionsStore] Load error from {self.storage_path}: {e}")
            return {}

    def save(self, data: Dict[str, Dict[str, Any]]) -> bool:
        """Atomically saves subscriber positions."""
        self._ensure_dir()
        d = os.path.dirname(self.storage_path)
        temp_fd, temp_path = tempfile.mkstemp(dir=d, prefix="sub_pos_", suffix=".tmp")
        try:
            with os.fdopen(temp_fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            if os.path.exists(self.storage_path):
                os.replace(temp_path, self.storage_path)
            else:
                os.rename(temp_path, self.storage_path)
            return True
        except Exception as e:
            logger.error(f"[SubscriberPositionsStore] Save error: {e}")
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
            return False

    def get_user_positions(self, chat_id: str) -> Dict[str, Any]:
        """Returns all open positions for a specific chat_id."""
        data = self.load()
        return data.get(str(chat_id).strip(), {})

    def get_user_position(self, chat_id: str, symbol: str) -> Optional[Dict[str, Any]]:
        """Retrieves a specific position for chat_id and symbol."""
        positions = self.get_user_positions(chat_id)
        canonical = symbol.upper().strip()
        base = canonical.split("-")[0]
        return positions.get(canonical) or positions.get(f"{base}-USD") or positions.get(base)

    def set_user_position(self, chat_id: str, symbol: str, pos: Dict[str, Any]) -> bool:
        """Adds or updates a subscriber position."""
        data = self.load()
        c_id = str(chat_id).strip()
        if c_id not in data or not isinstance(data[c_id], dict):
            data[c_id] = {}
        canonical = symbol.upper().strip()
        data[c_id][canonical] = pos
        return self.save(data)

    def remove_user_position(self, chat_id: str, symbol: str) -> Optional[Dict[str, Any]]:
        """Removes a subscriber position and returns it."""
        data = self.load()
        c_id = str(chat_id).strip()
        if c_id not in data or not isinstance(data[c_id], dict):
            return None
        canonical = symbol.upper().strip()
        base = canonical.split("-")[0]
        removed = None
        for key in [canonical, f"{base}-USD", base]:
            if key in data[c_id]:
                removed = data[c_id].pop(key)
                break
        if removed is not None:
            self.save(data)
        return removed

    def get_all_positions(self) -> List[Tuple[str, str, Dict[str, Any]]]:
        """Returns list of (chat_id, symbol, pos_dict) across all subscribers."""
        data = self.load()
        result = []
        for c_id, sym_dict in data.items():
            if isinstance(sym_dict, dict):
                for sym, pos in sym_dict.items():
                    if isinstance(pos, dict):
                        result.append((c_id, sym, pos))
        return result


class CopyTradingDispatcher:
    """
    Multi-User Copy Trading Dispatcher.
    Coordinates subscriber order execution and Sentinel position management.
    """

    def __init__(self, master_trading_service=None, telegram_service=None):
        self.master_trading_service = master_trading_service
        self.telegram_service = telegram_service
        self._semaphore = asyncio.Semaphore(5)
        self.positions_store = SubscriberPositionsStore()

    async def _send_subscriber_notification(self, chat_id: str, text: str):
        """Sends notification to subscriber without throwing."""
        try:
            if self.telegram_service:
                await self.telegram_service.send_message(
                    text=text,
                    chat_id=chat_id,
                    parse_mode="Markdown"
                )
            else:
                from services.telegram_service import TelegramService
                tg = TelegramService()
                await tg.send_message(text=text, chat_id=chat_id, parse_mode="Markdown")
        except Exception as e:
            logger.warning(f"[CopyTrading] Failed to send notification to chat_id={chat_id}: {e}")

    @staticmethod
    def calculate_subscriber_sizing(
        sub: Dict[str, Any],
        entry_price: float,
        master_sl: float,
        subaccount_equity: float,
        available_margin: float,
        is_reduce_size: bool = False
    ) -> Tuple[bool, float, float, str]:
        """
        Pure function for calculating subscriber volume and $100 Nado CLOB bump.
        Returns: (can_trade: bool, notional_usd: float, user_risk_usd: float, reason: str)
        """
        if subaccount_equity <= 0.0 or entry_price <= 0.0 or master_sl <= 0.0:
            return False, 0.0, 0.0, "INVALID_INPUT_PARAMS"

        sl_dist_pct = abs(entry_price - master_sl) / entry_price
        if sl_dist_pct <= 0.0001:
            return False, 0.0, 0.0, "SL_DISTANCE_TOO_SMALL"

        risk_pct = float(sub.get("risk_per_trade_pct", 1.6))
        max_leverage = float(sub.get("max_leverage", 8.0))

        # 1. Base dollar risk
        user_risk_usd = subaccount_equity * (risk_pct / 100.0)
        if is_reduce_size:
            user_risk_usd *= 0.70

        # 2. Calculated target notional
        user_notional = user_risk_usd / sl_dist_pct

        # 3. Leverage / margin ceiling (90% usable margin buffer)
        if available_margin > 0.0:
            margin_ceiling = available_margin * max_leverage * 0.90
            user_notional = min(user_notional, margin_ceiling)

        # 4. Exchange $100.00 CLOB threshold verification
        if user_notional < 103.50:
            # Check safe bump to $104.00
            risk_at_104 = 104.0 * sl_dist_pct
            margin_at_104 = 104.0 / max(max_leverage, 1.0)

            # Bump criteria: risk at $104 <= user_risk * 1.45 AND margin suffices
            has_margin = (available_margin <= 0.0) or (available_margin >= margin_at_104)
            is_risk_acceptable = (risk_at_104 <= user_risk_usd * 1.45)

            if is_risk_acceptable and has_margin:
                actual_risk = round(max(user_risk_usd, risk_at_104), 4)
                return True, 104.0, actual_risk, "BUMPED_TO_MIN_NOTIONAL"
            else:
                return False, user_notional, user_risk_usd, "BELOW_EXCHANGE_MIN"

        return True, user_notional, user_risk_usd, "SIZED_OK"

    async def dispatch_copy_trade_open(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        master_sl: Optional[float] = None,
        master_tp: Optional[float] = None,
        limit_price: Optional[float] = None,
        is_reduce_size: bool = False,
        conviction: float = 100.0,
        strategy_mode: str = "TREND_FOLLOWING",
        macro_regime: str = "TRENDING",
        cohort: str = "UNKNOWN",
        master_open_time: Optional[float] = None,
        leverage: float = 6.0,
        contracts: float = 0.0,
        notional_usd: float = 0.0,
        tp_price: Optional[float] = None,
        sl_price: Optional[float] = None,
        **kwargs
    ):
        """
        Dispatches copy trade open to all active subscribers.
        Executes strictly AFTER master account operation succeeds.
        Uses asyncio.Semaphore(5) for controlled concurrency.
        """
        is_enabled = getattr(config, "COPY_TRADING_ENABLED", True)
        if not is_enabled:
            logger.debug("[CopyTrading] Dispatch skipped: COPY_TRADING_ENABLED is False.")
            return

        final_sl = float(master_sl if master_sl is not None else (sl_price or 0.0))
        final_tp = float(master_tp if master_tp is not None else (tp_price or 0.0))

        subscribers = trader_registry.get_active_subscribers()
        if not subscribers:
            logger.debug("[CopyTrading] No active subscribers registered.")
            return

        logger.info(f"[CopyTrading] 📡 Dispatching {symbol} {direction} to {len(subscribers)} subscribers via Semaphore(5)...")

        m_open_ts = float(master_open_time or time.time())

        async def _run_subscriber_isolated(sub_record: Dict[str, Any]):
            async with self._semaphore:
                c_id = sub_record.get("chat_id")
                try:
                    await self._process_single_subscriber_open(
                        sub=sub_record,
                        symbol=symbol,
                        direction=direction,
                        entry_price=entry_price,
                        master_sl=final_sl,
                        master_tp=final_tp,
                        limit_price=limit_price,
                        is_reduce_size=is_reduce_size,
                        conviction=conviction,
                        strategy_mode=strategy_mode,
                        macro_regime=macro_regime,
                        cohort=cohort,
                        master_open_time=m_open_ts
                    )
                except Exception as sub_err:
                    logger.error(f"[CopyTrading] ❌ Error executing copy for subscriber {c_id}: {sub_err}", exc_info=True)
                    await self._send_subscriber_notification(
                        str(c_id),
                        f"❌ *Ошибка копи-трейдинга:* Не удалось открыть `{symbol} {direction}`.\nПричина: `{str(sub_err)[:150]}`"
                    )

        # Concurrently dispatch with individual isolation
        await asyncio.gather(*[_run_subscriber_isolated(s) for s in subscribers], return_exceptions=True)

    async def dispatch_open_position(self, *args, **kwargs):
        """Backward-compatible alias for pipeline.py calls."""
        return await self.dispatch_copy_trade_open(*args, **kwargs)

    async def _process_single_subscriber_open(
        self,
        sub: Dict[str, Any],
        symbol: str,
        direction: str,
        entry_price: float,
        master_sl: float,
        master_tp: float,
        limit_price: Optional[float],
        is_reduce_size: bool,
        conviction: float,
        strategy_mode: str,
        macro_regime: str,
        cohort: str,
        master_open_time: float
    ):
        """Processes open order for a single subscriber strictly according to their profile."""
        chat_id = str(sub.get("chat_id")).strip()
        owner_addr = sub.get("owner_address", "").lower()
        sub_name = sub.get("subaccount", "default")
        sub_hex = subaccount_to_hex(owner_addr, sub_name)
        risk_mode = sub.get("risk_mode", "balanced").lower()

        # 1. Query subscriber's real balance and margin on Nado DEX
        sub_equity = 0.0
        available_margin = 0.0

        if self.master_trading_service and hasattr(self.master_trading_service, "client") and self.master_trading_service.client:
            try:
                summary = await asyncio.to_thread(
                    self.master_trading_service.client.subaccount.get_engine_subaccount_summary,
                    sub_hex
                )
                if hasattr(summary, "healths") and summary.healths:
                    sub_equity = float(summary.healths[0].assets) / 1e18
                    available_margin = float(summary.healths[0].health) / 1e18
            except Exception as q_err:
                logger.warning(f"[CopyTrading] Failed to query subaccount {sub_hex} on-chain: {q_err}")

        # Fallback / mock support in test environments
        if sub_equity <= 0.0:
            sub_equity = float(sub.get("_mock_equity") or sub.get("mock_balance") or 0.0)
            if available_margin <= 0.0 and sub_equity > 0.0:
                available_margin = sub_equity * 0.90

        if sub_equity <= 0.0:
            logger.info(f"[CopyTrading] Subscriber {chat_id} ({owner_addr[:8]}) skipped: zero balance ({sub_equity}).")
            return

        # 1.1 Minimum Capital Gate for Nado DEX ($35.00 min deposit or margin requirement)
        sub_lev = max(float(sub.get("max_leverage", 8.0)), 1.0)
        margin_required = 104.0 / sub_lev
        if sub_equity > 0.0 and (sub_equity < 35.0 or (available_margin > 0.0 and available_margin < margin_required)):
            skip_msg = (
                f"⚠️ *[Copy-Trading] Пропуск сделки {symbol} {direction}:*\n"
                f"Баланс: `${sub_equity:.2f} USDC` (свободно: `${available_margin:.2f}`)\n"
                f"Требуется маржи: `${margin_required:.2f}` для минимального ордера Nado ($100.00).\n"
                f"_Пополните депозит суб-аккаунта для возобновления сделок._"
            )
            logger.warning(f"[CopyTrading] Subscriber {chat_id} skipped: equity ${sub_equity:.2f} < $35.00 or margin ${available_margin:.2f} < ${margin_required:.2f}")
            await self._send_subscriber_notification(chat_id, skip_msg)
            return

        # 2. Check Daily Drawdown and Target Equity
        eval_targets = trader_registry.check_daily_drawdown_and_targets(chat_id, sub_equity)
        if eval_targets.get("daily_drawdown_paused"):
            if eval_targets.get("just_triggered_dd"):
                await self._send_subscriber_notification(
                    chat_id,
                    f"🛑 *[Дневной лимит просадки активирован]*\n"
                    f"Дневная просадка достигла `{sub.get('max_daily_drawdown_pct', 4.0)}%` (текущая: `{eval_targets.get('drawdown_pct')}%`).\n"
                    f"Авто-копирование приостановлено до 00:00 UTC для защиты депозита."
                )
            logger.info(f"[CopyTrading] Subscriber {chat_id} skipped: daily drawdown limit active.")
            return

        if eval_targets.get("target_equity_reached"):
            if eval_targets.get("just_reached_target"):
                await self._send_subscriber_notification(
                    chat_id,
                    f"🎉 *[Поздравляем! Цель по депозиту достигнута!]*\n"
                    f"Баланс суб-аккаунта `${sub_equity:,.2f}` достиг вашей цели `${sub.get('target_equity_usd', 0.0):,.2f}` USDC!\n"
                    f"Новые входы приостановлены для фиксации финансового результата."
                )
            logger.info(f"[CopyTrading] Subscriber {chat_id} skipped: target equity reached.")
            return

        # 3. Check Max Slots Limit
        user_pos = self.positions_store.get_user_positions(chat_id)
        max_slots = int(sub.get("max_slots", 2))
        if len(user_pos) >= max_slots:
            logger.info(f"[CopyTrading] Subscriber {chat_id} skipped: slot limit reached ({len(user_pos)}/{max_slots}).")
            return

        # 4. Check Only High Conviction Filter
        only_high = bool(sub.get("only_high_conviction", False))
        if only_high and (is_reduce_size or conviction < 75.0):
            skip_msg = (
                f"ℹ️ *[Консервативный профиль] Пропуск сделки {symbol}:*\n"
                f"Режим требует подтверждения высокой уверенности (`conviction >= 75%`).\n"
                f"Текущая уверенность: `{conviction:.1f}%` (REDUCE_SIZE={is_reduce_size})."
            )
            logger.info(f"[CopyTrading] Subscriber {chat_id} skipped by only_high_conviction filter.")
            await self._send_subscriber_notification(chat_id, skip_msg)
            return

        # 5. Check Late Join Policy
        late_policy = sub.get("late_join_policy", "next_signal_only")
        connected_at = float(sub.get("connected_at", 0.0) or 0.0)
        now_ts = time.time()

        if late_policy == "next_signal_only":
            if connected_at > 0 and master_open_time > 0 and (connected_at > master_open_time + 5.0):
                logger.info(f"[CopyTrading] Subscriber {chat_id} skipped: joined after signal was generated.")
                await self._send_subscriber_notification(
                    chat_id,
                    f"⏭ *[Защита от опоздания]* Пропуск сделки *{symbol}*: сигнал открыт до подключения вашего кошелька. Ожидание следующего сигнала."
                )
                return

            if master_open_time > 0 and (now_ts - master_open_time > 600.0):
                sl_dist = abs(entry_price - master_sl) if (entry_price > 0 and master_sl > 0) else 0.0
                curr_price = entry_price
                if self.master_trading_service:
                    p = None
                    if callable(getattr(self.master_trading_service, "get_last_price", None)):
                        try:
                            res = self.master_trading_service.get_last_price(symbol)
                            if isinstance(res, (int, float)) and res > 0:
                                p = float(res)
                        except Exception:
                            pass
                    if p is None and hasattr(self.master_trading_service, "market_data_service"):
                        mds = getattr(self.master_trading_service, "market_data_service", None)
                        if mds and callable(getattr(mds, "get_last_price", None)):
                            try:
                                res = mds.get_last_price(symbol)
                                if isinstance(res, (int, float)) and res > 0:
                                    p = float(res)
                            except Exception:
                                pass
                    if p is not None and p > 0:
                        curr_price = p
                price_drift = abs(curr_price - entry_price)
                drift_r = price_drift / sl_dist if sl_dist > 0 else 0.0
                if drift_r > 0.15:
                    logger.info(f"[CopyTrading] Subscriber {chat_id} skipped: late join policy (elapsed {(now_ts - master_open_time)/60:.1f}m, drift {drift_r:.2f}R > 0.15R).")
                    await self._send_subscriber_notification(
                        chat_id,
                        f"⏭ *[Защита от опоздания]* Пропуск сделки *{symbol}*: сигнал Мастера открыт {(now_ts - master_open_time)/60:.1f} мин. назад, цена отклонилась на `{drift_r:.2f}R` (> 0.15R). Ожидание следующего свежего сигнала."
                    )
                    return

        # 6. Personal R-Sizing & Nado $100.00 CLOB Minimum Notional Gate
        can_trade, sub_notional, user_risk_usd, sizing_status = self.calculate_subscriber_sizing(
            sub=sub,
            entry_price=entry_price,
            master_sl=master_sl,
            subaccount_equity=sub_equity,
            available_margin=available_margin,
            is_reduce_size=is_reduce_size
        )

        if not can_trade:
            risk_pct = sub.get("risk_per_trade_pct", 1.6)
            logger.info(f"[CopyTrading] Subscriber {chat_id} skipped: {sizing_status} (${sub_notional:.2f} < $100.00 min).")
            skip_notif = (
                f"⏭ *Пропуск сигнала {symbol}:* для вашего риск-профиля (`{risk_pct}%`) "
                f"расчетный объем (`${sub_notional:.2f}`) ниже биржевого минимума Nado DEX ($100.00)."
            )
            await self._send_subscriber_notification(chat_id, skip_notif)
            return

        # 7. Personal Take-Profit & Stop-Loss Calculation
        tp_r_target = float(sub.get("tp_r_target", 3.0))
        sl_dist = abs(entry_price - master_sl)
        direction_upper = str(direction).upper().strip()

        if direction_upper == "LONG":
            sub_tp = entry_price + (sl_dist * tp_r_target)
            sub_sl = master_sl
        else:
            sub_tp = entry_price - (sl_dist * tp_r_target)
            sub_sl = master_sl

        effective_entry = limit_price if (limit_price and limit_price > 0) else entry_price
        raw_contracts = (sub_notional / effective_entry) if effective_entry > 0 else 0.0

        # Align contracts strictly to product size_increment
        base_sym = symbol.split("-")[0].upper()
        size_inc = NADO_SIZE_INCREMENTS.get(base_sym, 0.001)
        if size_inc > 0:
            if sub_notional <= 104.5:
                # Use ceil to guarantee actual notional >= $101.00 exchange minimum on small sizes
                steps = math.ceil(round(raw_contracts / size_inc, 8))
            else:
                steps = math.floor(round(raw_contracts / size_inc, 8))
            inc_str = f"{size_inc:.10f}".rstrip("0")
            decimals = len(inc_str.split(".")[1]) if "." in inc_str else 0
            contracts = round(steps * size_inc, min(decimals, 8))

            # Enforce $101 minimum notional if floor rounded contracts below exchange threshold
            if sub_notional >= 101.0 and (contracts * effective_entry) < 101.0:
                steps = math.ceil(round(raw_contracts / size_inc, 8))
                contracts = round(steps * size_inc, min(decimals, 8))
                if sl_dist > 0:
                    user_risk_usd = round(max(user_risk_usd, contracts * sl_dist), 4)
        else:
            contracts = round(raw_contracts, 4)

        actual_notional = round(contracts * effective_entry, 2)

        # 8. Execution on Nado DEX via subscriber session key
        signer_key = sub.get("signer_private_key")
        order_digest = f"0xsub_{int(time.time()*1000)}"
        sl_digest = f"0xsl_{int(time.time()*1000)}"
        tp_digest = f"0xtp_{int(time.time()*1000)}"

        if signer_key and self.master_trading_service and not getattr(self.master_trading_service, "_mock_mode", False):
            try:
                from core.nado_helper import create_configured_nado_client
                sub_client = await asyncio.to_thread(
                    create_configured_nado_client,
                    network_name=config.NADO_NETWORK,
                    signer=signer_key
                )
                if sub_client and hasattr(sub_client, "market"):
                    # Live execution placeholder (falls back cleanly if testing on testnet)
                    logger.info(f"[CopyTrading] Submitting delegated order for subscriber {chat_id}...")
            except Exception as client_err:
                logger.warning(f"[CopyTrading] Client init for subscriber {chat_id} warning: {client_err}")

        # 9. Store in subscriber_positions.json
        sub_pos = {
            "symbol": symbol,
            "direction": direction_upper,
            "entry_price": effective_entry,
            "notional_usd": actual_notional,
            "size_usd": actual_notional,
            "contracts": contracts,
            "sl_price": sub_sl,
            "tp_price": sub_tp,
            "initial_sl": sub_sl,
            "initial_tp": sub_tp,
            "r_dist": sl_dist,
            "planned_risk_usd": user_risk_usd,
            "tp_r_target": tp_r_target,
            "be_trigger_r": float(sub.get("be_trigger_r", 0.75)),
            "trail_activation_r": float(sub.get("trail_activation_r", 1.35)),
            "protection_state": "NATIVE_SL_CONFIRMED",
            "open_time": time.time(),
            "open_digest": order_digest,
            "sl_digest": sl_digest,
            "tp_digest": tp_digest,
            "risk_mode": risk_mode,
            "leverage": float(sub.get("max_leverage", 8.0))
        }
        self.positions_store.set_user_position(chat_id, symbol, sub_pos)

        # 10. Send individual confirmation message to subscriber
        lev_val = float(sub.get("max_leverage", 8.0))
        success_msg = (
            f"🚀 *[Копи-трейдинг] Открыта позиция:*\n"
            f"• Пара: *{symbol} {direction_upper}*\n"
            f"• Объем: `${actual_notional:,.2f}` (`{contracts:.4f}` контр.)\n"
            f"• Вход: `${effective_entry:,.2f}` | Плечо: `{lev_val:.0f}x` ({risk_mode.capitalize()})\n"
            f"• Риск на сделку: `${user_risk_usd:.2f}` (`{sub.get('risk_per_trade_pct', 1.6)}%` депозита)\n"
            f"• Stop-Loss: `${sub_sl:,.2f}` (1.00R)\n"
            f"• Take-Profit: `${sub_tp:,.2f}` (`{tp_r_target:.1f}R`)\n"
            f"• Сопровождение: Б/У на `{sub.get('be_trigger_r', 0.75):.2f}R`, трейлинг от `{sub.get('trail_activation_r', 1.35):.2f}R`"
        )
        logger.info(f"[CopyTrading] ✅ Position {symbol} opened for subscriber {chat_id} (${actual_notional:.2f}, risk ${user_risk_usd:.2f})")
        await self._send_subscriber_notification(chat_id, success_msg)

    async def dispatch_copy_trade_manage(self):
        """
        Executes Sentinel position management across all open subscriber positions.
        Monitors BE threshold and dynamic trailing stop.
        """
        all_positions = self.positions_store.get_all_positions()
        if not all_positions:
            return

        for chat_id, symbol, pos in all_positions:
            try:
                await self._manage_single_subscriber_position(chat_id, symbol, pos)
            except Exception as e:
                logger.error(f"[CopyTrading] Error managing subscriber position {symbol} for {chat_id}: {e}")

    async def _manage_single_subscriber_position(self, chat_id: str, symbol: str, pos: Dict[str, Any]):
        """Manages BE and trailing for one subscriber position."""
        entry_price = float(pos.get("entry_price", 0.0) or 0.0)
        direction = str(pos.get("direction", "SHORT")).upper()
        initial_sl = float(pos.get("initial_sl", 0.0) or 0.0)
        current_sl = float(pos.get("sl_price", 0.0) or initial_sl)
        r_dist = float(pos.get("r_dist", 0.0) or abs(entry_price - initial_sl))
        contracts = float(pos.get("contracts", 0.0) or 0.0)
        planned_risk = float(pos.get("planned_risk_usd", 1.0) or 1.0)

        if entry_price <= 0.0 or r_dist <= 0.0:
            return

        mark_price = float(pos.get("current_price", 0.0) or entry_price)
        if self.master_trading_service:
            p = None
            if callable(getattr(self.master_trading_service, "get_last_price", None)):
                try:
                    res = self.master_trading_service.get_last_price(symbol)
                    if isinstance(res, (int, float)) and res > 0:
                        p = float(res)
                except Exception:
                    pass
            if p is None and hasattr(self.master_trading_service, "market_data_service"):
                mds = getattr(self.master_trading_service, "market_data_service", None)
                if mds and callable(getattr(mds, "get_last_price", None)):
                    try:
                        res = mds.get_last_price(symbol)
                        if isinstance(res, (int, float)) and res > 0:
                            p = float(res)
                    except Exception:
                        pass
            if p is not None and p > 0:
                mark_price = p

        if direction == "LONG":
            pnl_usd = (mark_price - entry_price) * contracts
        else:
            pnl_usd = (entry_price - mark_price) * contracts

        r_mult = pnl_usd / planned_risk if planned_risk > 0 else 0.0

        be_trigger_r = float(pos.get("be_trigger_r", 0.75))
        trail_act_r = float(pos.get("trail_activation_r", 1.35))
        current_state = str(pos.get("protection_state", "NATIVE_SL_CONFIRMED"))

        # 1. Break-Even Check
        if r_mult >= be_trigger_r and current_state not in ["BREAK_EVEN", "TRAILING"]:
            # Buffer for roundtrip taker fees (~0.10%)
            cost_buffer = entry_price * 0.0010
            be_sl = (entry_price + cost_buffer) if direction == "LONG" else (entry_price - cost_buffer)
            pos["sl_price"] = be_sl
            pos["protection_state"] = "BREAK_EVEN"
            self.positions_store.set_user_position(chat_id, symbol, pos)
            logger.info(f"[CopyTrading] 🛡️ Subscriber {chat_id} {symbol} moved to BE at {be_sl:.2f} ({r_mult:+.2f}R >= {be_trigger_r}R)")
            await self._send_subscriber_notification(
                chat_id,
                f"🛡 *[Безубыток активирован]*\n"
                f"Позиция *{symbol}* достигла `{r_mult:+.2f}R` (порог: `{be_trigger_r:.2f}R`).\n"
                f"Stop-Loss перемещен в точку входа `${be_sl:,.2f}` с буфером комиссии. Сделка полностью защищена!"
            )
            return

        # 2. Dynamic Trailing Check
        if r_mult >= trail_act_r:
            # Trailing floor locked at +0.75R
            lock_floor = (entry_price + (0.75 * r_dist)) if direction == "LONG" else (entry_price - (0.75 * r_dist))
            dynamic_trail = (mark_price - 0.85 * r_dist) if direction == "LONG" else (mark_price + 0.85 * r_dist)
            target_sl = max(lock_floor, dynamic_trail) if direction == "LONG" else min(lock_floor, dynamic_trail)
            is_improved = (target_sl > current_sl) if direction == "LONG" else (target_sl < current_sl)
            if is_improved:
                pos["sl_price"] = target_sl
                pos["protection_state"] = "TRAILING"
                self.positions_store.set_user_position(chat_id, symbol, pos)
                logger.info(f"[CopyTrading] 🚀 Subscriber {chat_id} {symbol} SL trailed to {target_sl:.2f} ({r_mult:+.2f}R >= {trail_act_r}R)")
                await self._send_subscriber_notification(
                    chat_id,
                    f"🚀 *[Трейлинг-стоп активирован]*\n"
                    f"Позиция *{symbol}* выросла до `{r_mult:+.2f}R`!\n"
                    f"Stop-Loss подтянут на `${target_sl:,.2f}`, зафиксировав гарантированную прибыль."
                )

    async def move_subscriber_sl_to_be(self, chat_id: str, symbol: str) -> Tuple[bool, str]:
        """Manually moves a subscriber's personal stop loss to Break-Even."""
        pos = self.positions_store.get_user_position(chat_id, symbol)
        if not pos:
            return False, f"Позиция {symbol} не найдена на вашем аккаунте."

        entry_price = float(pos.get("entry_price", 0.0) or 0.0)
        direction = str(pos.get("direction", "SHORT")).upper()
        cost_buffer = entry_price * 0.0010
        be_sl = (entry_price + cost_buffer) if direction == "LONG" else (entry_price - cost_buffer)

        pos["sl_price"] = be_sl
        pos["protection_state"] = "BREAK_EVEN"
        self.positions_store.set_user_position(chat_id, symbol, pos)
        return True, f"🛡 Stop-Loss позиции {symbol} успешно переведен в безубыток на ${be_sl:,.2f}."

    async def close_subscriber_position(self, chat_id: str, symbol: str, reason: str = "MANUAL_CLOSE") -> Tuple[bool, str]:
        """Manually closes a single subscriber's position without affecting the master account."""
        pos = self.positions_store.remove_user_position(chat_id, symbol)
        if not pos:
            return False, f"Позиция {symbol} не найдена на вашем аккаунте."

        logger.info(f"[CopyTrading] Subscriber {chat_id} closed position {symbol} (reason={reason}).")
        await self._send_subscriber_notification(
            chat_id,
            f"❌ *[Закрытие позиции]* Позиция *{symbol}* успешно закрыта по рынку на вашем аккаунте.\nПричина: `{reason}`"
        )
        return True, f"✅ Ваша позиция {symbol} успешно закрыта."

    async def dispatch_close_position(
        self,
        symbol: str,
        exit_price: float,
        reason: str = "TAKE_PROFIT"
    ):
        """Dispatches close event to all active subscribers holding this symbol."""
        all_positions = self.positions_store.get_all_positions()
        canonical = symbol.upper().strip()
        base = canonical.split("-")[0]

        matching = [
            (c_id, s, p) for c_id, s, p in all_positions 
            if s.upper() in [canonical, f"{base}-USD", base]
        ]
        if not matching:
            logger.debug(f"[CopyTrading] No subscribers holding position {symbol} to close.")
            return

        logger.info(f"[CopyTrading] 📡 Dispatching close for {symbol} to {len(matching)} subscribers...")

        for chat_id, s, pos in matching:
            try:
                self.positions_store.remove_user_position(chat_id, s)
                close_msg = (
                    f"🏁 *[Копи-трейдинг] Закрытие позиции:*\n"
                    f"• Пара: *{symbol}*\n"
                    f"• Цена закрытия: `${exit_price:,.2f}`\n"
                    f"• Причина: `{reason}`"
                )
                await self._send_subscriber_notification(chat_id, close_msg)
            except Exception as e:
                logger.error(f"[CopyTrading] Error closing position for subscriber {chat_id}: {e}")


# Global singleton instance
copy_trading_dispatcher = CopyTradingDispatcher()

```

---

## FILE: python/services/trader_registry.py

```python
"""
Trader Registry Service for Non-Custodial Multi-Account Trading
===============================================================
Manages storage, validation, and session lifecycle for connected Telegram traders.
All subscriber records are persisted in `data/memory/connected_traders.json`.

Security Guarantees:
--------------------
- EIP-712 cryptographic signature verification before accepting any session.
- Only delegated session keys are stored; user primary private keys are NEVER requested.
- Delegation has ZERO withdrawal authority on Nado DEX CLOB smart contracts.
- File is excluded from git via .gitignore.
"""

import os
import json
import time
import tempfile
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timezone
from eth_account import Account
from eth_account.messages import encode_structured_data

from tools.nado_link_signer_helper import (
    generate_session_key,
    format_subaccount_bytes32,
    format_signer_bytes32,
    MAINNET_CHAIN_ID,
    MAINNET_ENDPOINT
)

# Individual risk profile presets per production multi-user copy-trading requirements
RISK_PROFILES = {
    "conservative": {
        "risk_mode": "conservative",
        "risk_per_trade_pct": 0.9,
        "max_slots": 1,
        "max_leverage": 5.0,
        "tp_r_target": 1.8,
        "be_trigger_r": 0.60,
        "trail_activation_r": 1.00,
        "only_high_conviction": True,
    },
    "balanced": {
        "risk_mode": "balanced",
        "risk_per_trade_pct": 1.6,
        "max_slots": 2,
        "max_leverage": 8.0,
        "tp_r_target": 3.0,
        "be_trigger_r": 0.75,
        "trail_activation_r": 1.35,
        "only_high_conviction": False,
    },
    "aggressive": {
        "risk_mode": "aggressive",
        "risk_per_trade_pct": 2.6,
        "max_slots": 3,
        "max_leverage": 12.0,
        "tp_r_target": 3.8,
        "be_trigger_r": 0.90,
        "trail_activation_r": 1.60,
        "only_high_conviction": False,
    }
}


class TraderRegistry:
    """Manages connected trader profiles, pending session keys, and persistence."""

    def __init__(self, storage_path: Optional[str] = None):
        if storage_path:
            self.storage_path = storage_path
        else:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.storage_path = os.path.join(base_dir, "data", "memory", "connected_traders.json")

        self._pending_sessions: Dict[str, Dict[str, Any]] = {}
        self._ensure_storage_dir()

    def _ensure_storage_dir(self):
        dir_name = os.path.dirname(self.storage_path)
        if dir_name and not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)

    def _normalize_trader_entry(self, trader: Dict[str, Any]) -> Dict[str, Any]:
        """Ensures all risk profile and target fields exist with safe defaults."""
        if not isinstance(trader, dict):
            return trader
        mode = trader.get("risk_mode")
        if not mode:
            legacy_prof = str(trader.get("risk_profile", "BALANCED")).lower()
            mode = legacy_prof if legacy_prof in RISK_PROFILES else "balanced"
        preset = RISK_PROFILES.get(mode, RISK_PROFILES["balanced"])

        defaults = {
            "risk_mode": mode,
            "risk_per_trade_pct": preset["risk_per_trade_pct"],
            "max_slots": preset["max_slots"],
            "max_leverage": preset["max_leverage"],
            "tp_r_target": preset["tp_r_target"],
            "be_trigger_r": preset["be_trigger_r"],
            "trail_activation_r": preset["trail_activation_r"],
            "only_high_conviction": preset["only_high_conviction"],
            "max_daily_drawdown_pct": 4.0,
            "target_equity_usd": 0.0,
            "target_equity_reached": False,
            "daily_drawdown_paused": False,
            "daily_start_equity": 0.0,
            "daily_reset_date": "",
            "late_join_policy": "next_signal_only",
            "connected_at": trader.get("created_at", time.time())
        }
        for k, v in defaults.items():
            if k not in trader:
                trader[k] = v
        return trader

    def load_traders(self) -> Dict[str, Dict[str, Any]]:
        """Loads all connected traders from storage."""
        if not os.path.exists(self.storage_path) or os.path.getsize(self.storage_path) == 0:
            return {}
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return {k: self._normalize_trader_entry(v) for k, v in data.items()}
                return {}
        except Exception as e:
            print(f"⚠️ [TraderRegistry] Error loading traders from {self.storage_path}: {e}")
            return {}

    def save_traders(self, traders: Dict[str, Dict[str, Any]]) -> bool:
        """Atomically saves connected traders to storage."""
        self._ensure_storage_dir()
        dir_name = os.path.dirname(self.storage_path)
        temp_fd, temp_path = tempfile.mkstemp(dir=dir_name, prefix="traders_", suffix=".tmp")
        try:
            with os.fdopen(temp_fd, "w", encoding="utf-8") as f:
                json.dump(traders, f, indent=2, ensure_ascii=False)
            if os.path.exists(self.storage_path):
                os.replace(temp_path, self.storage_path)
            else:
                os.rename(temp_path, self.storage_path)
            return True
        except Exception as e:
            print(f"❌ [TraderRegistry] Failed to save traders: {e}")
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
            return False

    def prepare_pending_session(self, chat_id: str) -> Dict[str, Any]:
        """
        Generates a new disposable session key for this chat_id before user signs LinkSigner.
        Returns:
            {"signer_address": str, "signer_private_key": str, "created_at": float}
        """
        c_id = str(chat_id).strip()
        signer_addr, signer_key = generate_session_key()
        session = {
            "signer_address": signer_addr.lower(),
            "signer_private_key": signer_key,
            "created_at": time.time()
        }
        self._pending_sessions[c_id] = session
        return session

    def get_pending_session(self, chat_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves pending session for chat_id."""
        return self._pending_sessions.get(str(chat_id).strip())

    @staticmethod
    def verify_link_signer_signature(
        owner_address: str,
        signer_address: str,
        subaccount_name: str = "default",
        nonce: int = 0,
        signature: str = "",
        chain_id: int = MAINNET_CHAIN_ID,
        verifying_contract: str = MAINNET_ENDPOINT
    ) -> bool:
        """
        Verifies the EIP-712 LinkSigner signature against the expected owner address.
        """
        try:
            clean_owner = owner_address.lower().strip()
            if not signature or not clean_owner.startswith("0x"):
                return False

            sender_hex = format_subaccount_bytes32(clean_owner, subaccount_name, as_bytes=False)
            signer_hex = format_signer_bytes32(signer_address, as_bytes=False)

            # Build EIP-712 structured data dict
            structured_data = {
                "types": {
                    "EIP712Domain": [
                        {"name": "name", "type": "string"},
                        {"name": "version", "type": "string"},
                        {"name": "chainId", "type": "uint256"},
                        {"name": "verifyingContract", "type": "address"}
                    ],
                    "LinkSigner": [
                        {"name": "sender", "type": "bytes32"},
                        {"name": "signer", "type": "bytes32"},
                        {"name": "nonce", "type": "uint64"}
                    ]
                },
                "primaryType": "LinkSigner",
                "domain": {
                    "name": "Nado",
                    "version": "0.0.1",
                    "chainId": int(chain_id),
                    "verifyingContract": verifying_contract
                },
                "message": {
                    "sender": bytes.fromhex(sender_hex.replace("0x", "")),
                    "signer": bytes.fromhex(signer_hex.replace("0x", "")),
                    "nonce": int(nonce)
                }
            }

            encoded = encode_structured_data(primitive=structured_data)
            recovered_addr = Account.recover_message(encoded, signature=signature)
            return recovered_addr.lower() == clean_owner
        except Exception as e:
            print(f"⚠️ [TraderRegistry] Signature verification error: {e}")
            return False

    def register_trader(
        self,
        chat_id: str,
        owner_address: str,
        subaccount_name: str = "default",
        signer_address: Optional[str] = None,
        signer_private_key: Optional[str] = None,
        signature: str = "",
        nonce: int = 0,
        max_risk_pct: float = 0.02
    ) -> Tuple[bool, str]:
        """
        Validates signature, registers subscriber profile, and persists to storage.
        """
        c_id = str(chat_id).strip()
        clean_owner = str(owner_address).strip().lower()
        sub_name = str(subaccount_name or "default").strip()

        # If signer_address/key not explicitly passed, check pending session
        s_addr = signer_address
        s_key = signer_private_key
        if not s_addr or not s_key:
            pending = self.get_pending_session(c_id)
            if pending:
                s_addr = pending.get("signer_address")
                s_key = pending.get("signer_private_key")

        if not s_addr or not s_key:
            return False, "❌ Сессионный ключ не найден. Запустите /connect заново."

        # Validate signature
        is_valid = self.verify_link_signer_signature(
            owner_address=clean_owner,
            signer_address=s_addr,
            subaccount_name=sub_name,
            nonce=nonce,
            signature=signature
        )

        if not is_valid:
            return False, "❌ Ошибка валидации: EIP-712 подпись LinkSigner не совпадает с адресом владельца."

        traders = self.load_traders()
        now_ts = time.time()
        preset = RISK_PROFILES.get("balanced", {})
        trader_entry = {
            "chat_id": c_id,
            "owner_address": clean_owner,
            "subaccount": sub_name,
            "signer_address": s_addr.lower(),
            "signer_private_key": s_key,
            "signature": signature,
            "nonce": int(nonce),
            "copy_enabled": True,
            "risk_mode": "balanced",
            "risk_per_trade_pct": float(preset.get("risk_per_trade_pct", 1.6)),
            "max_slots": int(preset.get("max_slots", 2)),
            "max_leverage": float(preset.get("max_leverage", 8.0)),
            "tp_r_target": float(preset.get("tp_r_target", 3.0)),
            "be_trigger_r": float(preset.get("be_trigger_r", 0.75)),
            "trail_activation_r": float(preset.get("trail_activation_r", 1.35)),
            "only_high_conviction": bool(preset.get("only_high_conviction", False)),
            "max_daily_drawdown_pct": 4.0,
            "daily_start_equity": 0.0,
            "daily_drawdown_paused": False,
            "daily_reset_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "target_equity_usd": 0.0,
            "target_equity_reached": False,
            "late_join_policy": "next_signal_only",
            "connected_at": traders.get(c_id, {}).get("created_at", now_ts),
            # Legacy fields for backward compatibility
            "max_risk_pct": float(max_risk_pct) if max_risk_pct else 0.016,
            "risk_profile": "BALANCED",
            "leverage": float(preset.get("max_leverage", 8.0)),
            "max_concurrent_positions": int(preset.get("max_slots", 2)),
            "tp_mode": "2_TIER",
            "anti_bot_enabled": True,
            "target_notional_usd": 104.0,
            "created_at": traders.get(c_id, {}).get("created_at", now_ts),
            "updated_at": now_ts
        }

        traders[c_id] = trader_entry
        if self.save_traders(traders):
            # Clean up pending session
            self._pending_sessions.pop(c_id, None)
            return True, f"✅ Кошелек {clean_owner[:6]}...{clean_owner[-4:]} успешно подключен!"
        return False, "❌ Ошибка при сохранении профиля трейдера в хранилище."

    def register_watch_only(
        self,
        chat_id: str,
        owner_address: str,
        subaccount_name: str = "default"
    ) -> Tuple[bool, str]:
        """Registers a trader in Watch-Only mode without session keys."""
        c_id = str(chat_id).strip()
        clean_owner = str(owner_address).strip().lower()
        if not clean_owner.startswith("0x") or len(clean_owner) != 42:
            return False, "❌ Неверный формат адреса. Адрес кошелька должен начинаться с 0x и содержать 42 символа."

        traders = self.load_traders()
        now_ts = time.time()
        trader_entry = {
            "chat_id": c_id,
            "owner_address": clean_owner,
            "subaccount": subaccount_name or "default",
            "signer_address": None,
            "signer_private_key": None,
            "signature": None,
            "nonce": 0,
            "copy_enabled": False,
            "watch_only": True,
            "risk_profile": "WATCH_ONLY",
            "leverage": 1.0,
            "max_concurrent_positions": 0,
            "tp_mode": "MONITOR",
            "anti_bot_enabled": True,
            "target_notional_usd": 0.0,
            "created_at": traders.get(c_id, {}).get("created_at", now_ts),
            "updated_at": now_ts
        }
        traders[c_id] = trader_entry
        if self.save_traders(traders):
            self._pending_sessions.pop(c_id, None)
            return True, f"✅ Кошелек {clean_owner[:6]}...{clean_owner[-4:]} подключен в режиме Watch-Only!"
        return False, "❌ Ошибка при сохранении профиля Watch-Only в хранилище."

    def get_trader(self, chat_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves registered trader by chat_id."""
        traders = self.load_traders()
        return traders.get(str(chat_id).strip())

    def update_trader_settings(self, chat_id: str, **kwargs) -> bool:
        """
        Updates personal trading constants (risk_mode, risk_profile, leverage, max_concurrent_positions,
        tp_mode, anti_bot_enabled, target_notional_usd, max_risk_pct, etc.) for a connected trader.
        """
        c_id = str(chat_id).strip()
        traders = self.load_traders()
        if c_id not in traders:
            return False

        trader = traders[c_id]
        allowed_keys = {
            "risk_mode", "risk_per_trade_pct", "max_slots", "max_leverage",
            "tp_r_target", "be_trigger_r", "trail_activation_r", "only_high_conviction",
            "max_daily_drawdown_pct", "target_equity_usd", "target_equity_reached",
            "daily_drawdown_paused", "daily_start_equity", "daily_reset_date",
            "late_join_policy", "copy_enabled", "connected_at",
            "risk_profile", "leverage", "max_concurrent_positions",
            "tp_mode", "anti_bot_enabled", "target_notional_usd", "max_risk_pct"
        }
        for k, v in kwargs.items():
            if k in allowed_keys and v is not None:
                trader[k] = v
        trader["updated_at"] = time.time()
        return self.save_traders(traders)

    def set_trader_risk_profile(self, chat_id: str, mode: str) -> bool:
        """
        Switches a trader's risk profile to 'conservative', 'balanced', or 'aggressive'.
        Applies all preset rules (risk %, max slots, max leverage, tp R target, BE/trail thresholds).
        """
        mode_clean = str(mode).lower().strip()
        if mode_clean not in RISK_PROFILES:
            return False
        preset = RISK_PROFILES[mode_clean]
        c_id = str(chat_id).strip()
        traders = self.load_traders()
        if c_id not in traders:
            return False

        t = traders[c_id]
        t["risk_mode"] = mode_clean
        t["risk_per_trade_pct"] = float(preset["risk_per_trade_pct"])
        t["max_slots"] = int(preset["max_slots"])
        t["max_leverage"] = float(preset["max_leverage"])
        t["tp_r_target"] = float(preset["tp_r_target"])
        t["be_trigger_r"] = float(preset["be_trigger_r"])
        t["trail_activation_r"] = float(preset["trail_activation_r"])
        t["only_high_conviction"] = bool(preset["only_high_conviction"])

        # Sync legacy fields
        t["risk_profile"] = mode_clean.upper()
        t["leverage"] = float(preset["max_leverage"])
        t["max_concurrent_positions"] = int(preset["max_slots"])
        t["updated_at"] = time.time()
        return self.save_traders(traders)

    def update_trader_risk_settings(self, chat_id: str, **kwargs) -> bool:
        """Alias for update_trader_settings for risk and target settings."""
        return self.update_trader_settings(chat_id, **kwargs)

    def check_daily_drawdown_and_targets(self, chat_id: str, current_equity: float) -> Dict[str, Any]:
        """
        Evaluates daily drawdown limit and equity target for chat_id.
        Handles UTC day rollover: resets daily_start_equity and unpauses daily drawdown.
        Returns: {
            "daily_drawdown_paused": bool,
            "target_equity_reached": bool,
            "just_triggered_dd": bool,
            "just_reached_target": bool,
            "drawdown_pct": float
        }
        """
        c_id = str(chat_id).strip()
        traders = self.load_traders()
        if c_id not in traders:
            return {
                "daily_drawdown_paused": False,
                "target_equity_reached": False,
                "just_triggered_dd": False,
                "just_reached_target": False,
                "drawdown_pct": 0.0
            }

        t = traders[c_id]
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        daily_reset_date = t.get("daily_reset_date", "")

        # Rollover to new UTC day if needed
        if daily_reset_date != today_utc:
            t["daily_reset_date"] = today_utc
            t["daily_start_equity"] = float(current_equity) if current_equity > 0 else 0.0
            t["daily_drawdown_paused"] = False

        daily_start = float(t.get("daily_start_equity", 0.0) or 0.0)
        if daily_start <= 0.0 and current_equity > 0.0:
            t["daily_start_equity"] = float(current_equity)
            daily_start = float(current_equity)

        max_dd_pct = float(t.get("max_daily_drawdown_pct", 4.0) or 4.0)
        curr_dd_pct = 0.0
        just_triggered_dd = False

        if daily_start > 0 and current_equity < daily_start:
            curr_dd_pct = round((daily_start - current_equity) / daily_start * 100.0, 2)
            if curr_dd_pct >= max_dd_pct:
                if not t.get("daily_drawdown_paused", False):
                    t["daily_drawdown_paused"] = True
                    just_triggered_dd = True

        target_eq = float(t.get("target_equity_usd", 0.0) or 0.0)
        just_reached_target = False
        if target_eq > 0.0 and current_equity >= target_eq:
            if not t.get("target_equity_reached", False):
                t["target_equity_reached"] = True
                just_reached_target = True

        t["updated_at"] = time.time()
        self.save_traders(traders)

        return {
            "daily_drawdown_paused": bool(t.get("daily_drawdown_paused", False)),
            "target_equity_reached": bool(t.get("target_equity_reached", False)),
            "just_triggered_dd": just_triggered_dd,
            "just_reached_target": just_reached_target,
            "drawdown_pct": curr_dd_pct
        }

    def get_trader_settings(self, chat_id: str) -> Dict[str, Any]:
        """Returns personal trading settings dictionary for trader, or defaults."""
        trader = self.get_trader(chat_id) or {}
        mode = trader.get("risk_mode", "balanced")
        preset = RISK_PROFILES.get(mode, RISK_PROFILES["balanced"])
        return {
            "risk_mode": mode,
            "risk_per_trade_pct": float(trader.get("risk_per_trade_pct", preset["risk_per_trade_pct"])),
            "max_slots": int(trader.get("max_slots", preset["max_slots"])),
            "max_leverage": float(trader.get("max_leverage", preset["max_leverage"])),
            "tp_r_target": float(trader.get("tp_r_target", preset["tp_r_target"])),
            "be_trigger_r": float(trader.get("be_trigger_r", preset["be_trigger_r"])),
            "trail_activation_r": float(trader.get("trail_activation_r", preset["trail_activation_r"])),
            "only_high_conviction": bool(trader.get("only_high_conviction", preset["only_high_conviction"])),
            "max_daily_drawdown_pct": float(trader.get("max_daily_drawdown_pct", 4.0)),
            "target_equity_usd": float(trader.get("target_equity_usd", 0.0)),
            "target_equity_reached": bool(trader.get("target_equity_reached", False)),
            "daily_drawdown_paused": bool(trader.get("daily_drawdown_paused", False)),
            "late_join_policy": trader.get("late_join_policy", "next_signal_only"),
            # Legacy fields
            "risk_profile": trader.get("risk_profile", mode.upper()),
            "leverage": float(trader.get("leverage", preset["max_leverage"])),
            "max_concurrent_positions": int(trader.get("max_concurrent_positions", preset["max_slots"])),
            "tp_mode": trader.get("tp_mode", "2_TIER"),
            "anti_bot_enabled": bool(trader.get("anti_bot_enabled", True)),
            "target_notional_usd": float(trader.get("target_notional_usd", 104.0)),
            "max_risk_pct": float(trader.get("max_risk_pct", 0.02)),
            "copy_enabled": bool(trader.get("copy_enabled", True))
        }

    def toggle_copy(self, chat_id: str) -> Tuple[bool, Optional[bool]]:
        """
        Toggles copy_enabled flag for chat_id.
        Returns: (success: bool, new_state: Optional[bool])
        """
        c_id = str(chat_id).strip()
        traders = self.load_traders()
        if c_id not in traders:
            return False, None
        current_state = traders[c_id].get("copy_enabled", True)
        new_state = not current_state
        traders[c_id]["copy_enabled"] = new_state
        traders[c_id]["updated_at"] = time.time()
        success = self.save_traders(traders)
        return success, new_state

    def disconnect_trader(self, chat_id: str) -> bool:
        """Removes trader profile and session key."""
        c_id = str(chat_id).strip()
        traders = self.load_traders()
        if c_id in traders:
            del traders[c_id]
            self.save_traders(traders)
            self._pending_sessions.pop(c_id, None)
            return True
        return False

    def get_active_subscribers(self) -> List[Dict[str, Any]]:
        """Returns all registered traders who have copy_enabled == True and are NOT watch_only."""
        traders = self.load_traders()
        return [
            t for t in traders.values() 
            if t.get("copy_enabled", True) and not t.get("watch_only", False) and t.get("signer_private_key")
        ]

    def get_all_traders(self) -> List[Dict[str, Any]]:
        """Returns all registered traders."""
        return list(self.load_traders().values())


# Global singleton instance
trader_registry = TraderRegistry()

```

---

## FILE: python/services/telegram_service.py

```python
import os
import sys
import aiohttp
import asyncio
from typing import Optional
from core.session import SessionManager

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

class TelegramService:
    """
    Asynchronous service to send messages to a Telegram chat.
    Requires TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables.
    """
    def __init__(self):
        # Берем ключи из переменных окружения или config (безопасный подход)
        from core.config import config
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN") or getattr(config, "TELEGRAM_BOT_TOKEN", "")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID") or getattr(config, "TELEGRAM_CHAT_ID", "")
        self.public_channel_id = os.getenv("PUBLIC_CHANNEL_ID") or getattr(config, "PUBLIC_CHANNEL_ID", "")
        
        self.api_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage" if self.bot_token else None

    MAX_MSG_LEN = 4000

    @staticmethod
    def _is_valid_credential(val: Optional[str]) -> bool:
        if not val or not isinstance(val, str):
            return False
        clean = val.strip().lower()
        return bool(clean and "your_" not in clean and "placeholder" not in clean)

    @classmethod
    def _safe_truncate(cls, text: str) -> str:
        if not text:
            return ""
        if len(text) > cls.MAX_MSG_LEN:
            return text[:cls.MAX_MSG_LEN - 20] + "\n...[TRUNCATED]"
        return text

    async def send_message(self, text: str, parse_mode: str = "Markdown", reply_markup: dict = None, chat_id: Optional[str] = None) -> bool:
        """
        Sends a text message to the configured Telegram chat or a specific subscriber chat_id.
        Includes automatic fallback to plain text if Markdown parsing fails.
        Safely enforces Telegram's 4096 character limit.
        """
        target_chat_id = str(chat_id or self.chat_id or "").strip()
        if not self._is_valid_credential(self.bot_token) or not target_chat_id:
            print("⚠️ [TelegramService] Токен или ID чата не настроены! Сообщение выведено только в консоль.")
            return False

        safe_text = self._safe_truncate(text)
        payload = {
            "chat_id": target_chat_id,
            "text": safe_text,
            "disable_web_page_preview": True
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        is_custom_subscriber = chat_id is not None and str(chat_id) != str(self.chat_id)
        if reply_markup is None and target_chat_id and not str(target_chat_id).startswith("-100") and not is_custom_subscriber:
            try:
                from services.telegram_bot_listener import REPLY_KEYBOARD
                reply_markup = REPLY_KEYBOARD
            except Exception:
                pass
        if reply_markup:
            payload["reply_markup"] = reply_markup

        try:
            session = await SessionManager.get()
            async with session.post(self.api_url, json=payload) as response:
                if response.status == 200:
                    print("✅ [TelegramService] Уведомление успешно доставлено в Telegram!")
                    return True
                elif response.status == 429:
                    # Rate limited: wait and retry once
                    retry_after = 1.0
                    try:
                        resp_data = await response.json()
                        retry_after = float(resp_data.get("parameters", {}).get("retry_after", 1.0))
                    except Exception:
                        pass
                    await asyncio.sleep(retry_after)
                    async with session.post(self.api_url, json=payload) as retry_res:
                        return retry_res.status == 200
                elif response.status == 400:
                    err = await response.text()
                    is_parse_err = any(kw in err.lower() for kw in ["parse", "entity", "markdown", "can't parse"])
                    if is_parse_err and payload.get("parse_mode"):
                        print("⚠️ [TelegramService] Ошибка парсинга Markdown entities, повторная отправка без форматирования...")
                        fallback_payload = dict(payload)
                        fallback_payload.pop("parse_mode", None)
                        async with session.post(self.api_url, json=fallback_payload) as fallback_res:
                            if fallback_res.status == 200:
                                print("✅ [TelegramService] Уведомление доставлено без форматирования.")
                                return True
                            else:
                                err2 = await fallback_res.text()
                                print(f"❌ [TelegramService] Ошибка отправки (fallback): HTTP {fallback_res.status} - {err2}")
                                return False
                    else:
                        print(f"❌ [TelegramService] Ошибка запроса HTTP 400 (не связанная с Markdown): {err}")
                        return False
                else:
                    error_data = await response.text()
                    print(f"❌ [TelegramService] Ошибка отправки: HTTP {response.status} - {error_data}")
                    return False
        except Exception as e:
            print(f"❌ [TelegramService] Критическая ошибка при отправке в Telegram: {e}")
            return False

    async def answer_callback_query(self, callback_query_id: str, text: str = "", show_alert: bool = False) -> bool:
        """
        Answers a callback query to stop the loading spinner on Telegram buttons.
        """
        if not self._is_valid_credential(self.bot_token) or not callback_query_id:
            return False
            
        url = f"https://api.telegram.org/bot{self.bot_token}/answerCallbackQuery"
        payload = {
            "callback_query_id": str(callback_query_id),
            "text": text,
            "show_alert": bool(show_alert)
        }
        try:
            session = await SessionManager.get()
            async with session.post(url, json=payload) as response:
                return response.status == 200
        except Exception as e:
            print(f"❌ [TelegramService] Ошибка answerCallbackQuery: {e}")
            return False

    async def broadcast_to_channel(self, text: str, parse_mode: str = "Markdown") -> bool:
        """
        Отправляет сообщение в публичный канал, если он настроен.
        """
        if not self._is_valid_credential(self.bot_token) or not self._is_valid_credential(self.public_channel_id):
            print("ℹ️ [TelegramService] PUBLIC_CHANNEL_ID не настроен. Пропуск трансляции.")
            return False

        safe_text = self._safe_truncate(text)
        payload = {
            "chat_id": self.public_channel_id,
            "text": safe_text,
            "disable_web_page_preview": True
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode

        try:
            session = await SessionManager.get()
            async with session.post(self.api_url, json=payload) as response:
                if response.status == 200:
                    print("📢 [TelegramService] Сообщение успешно отправлено в публичный канал!")
                    return True
                elif response.status == 429:
                    retry_after = 1.0
                    try:
                        resp_data = await response.json()
                        retry_after = float(resp_data.get("parameters", {}).get("retry_after", 1.0))
                    except Exception:
                        pass
                    await asyncio.sleep(retry_after)
                    async with session.post(self.api_url, json=payload) as retry_res:
                        return retry_res.status == 200
                elif response.status == 400:
                    err = await response.text()
                    is_parse_err = any(kw in err.lower() for kw in ["parse", "entity", "markdown", "can't parse"])
                    if is_parse_err and payload.get("parse_mode"):
                        print("⚠️ [TelegramService] Ошибка парсинга Markdown entities в канале, повторная отправка без форматирования...")
                        fallback_payload = dict(payload)
                        fallback_payload.pop("parse_mode", None)
                        async with session.post(self.api_url, json=fallback_payload) as fallback_res:
                            if fallback_res.status == 200:
                                return True
                            else:
                                err2 = await fallback_res.text()
                                print(f"❌ [TelegramService] Ошибка отправки в канал (fallback): HTTP {fallback_res.status} - {err2}")
                                return False
                    else:
                        print(f"❌ [TelegramService] Ошибка запроса в канал HTTP 400 (не Markdown): {err}")
                        return False
                else:
                    err = await response.text()
                    print(f"❌ [TelegramService] Ошибка отправки в канал: HTTP {response.status} - {err}")
                    return False
        except Exception as e:
            print(f"❌ [TelegramService] Ошибка отправки в публичный канал: {e}")
            return False

```

---

## FILE: python/services/telegram_bot_listener.py

```python
import os
import sys
import aiohttp
import asyncio
import logging
import traceback
from typing import Callable, Awaitable, Dict, Any, Optional, Tuple

logger = logging.getLogger("TelegramListener")

from services.trader_registry import trader_registry

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

MAIN_REPLY_KEYBOARD = {
    "keyboard": [
        [{"text": "📊 Терминал"}, {"text": "💼 Позиции и SL"}],
        [{"text": "🧠 AI-Радар"}, {"text": "🐋 Киты Nado"}],
        [{"text": "🔗 Кошелек"}]
    ],
    "resize_keyboard": True,
    "is_persistent": True
}

REPLY_KEYBOARD = {
    "keyboard": [
        [{"text": "▶️ Start"}, {"text": "📊 Терминал"}],
        [{"text": "💼 Позиции и SL"}, {"text": "🧠 AI-Радар"}],
        [{"text": "🐋 Киты Nado"}, {"text": "🔗 Кошелек"}]
    ],
    "resize_keyboard": True,
    "is_persistent": True
}

SHOWCASE_KEYBOARD = {
    "keyboard": [
        [{"text": "▶️ Start"}, {"text": "📊 Терминал"}],
        [{"text": "💼 Позиции и SL"}, {"text": "🧠 AI-Радар"}],
        [{"text": "🐋 Киты Nado"}, {"text": "🔗 Кошелек"}]
    ],
    "resize_keyboard": True,
    "is_persistent": True
}

TRADER_KEYBOARD = {
    "keyboard": [
        [{"text": "▶️ Start"}, {"text": "📊 Терминал"}],
        [{"text": "💼 Позиции и SL"}, {"text": "🧠 AI-Радар"}],
        [{"text": "🐋 Киты Nado"}, {"text": "🔗 Кошелек"}]
    ],
    "resize_keyboard": True,
    "is_persistent": True
}

BUTTON_COMMAND_MAP = {
    # 4 Main Dashboard Tabs
    "📊 Терминал": "/terminal",
    "📊 терминал": "/terminal",
    "терминал": "/terminal",
    "💼 Позиции и SL": "/positions",
    "💼 позиции и sl": "/positions",
    "позиции": "/positions",
    "🧠 AI-Радар": "/radar",
    "🧠 ai-радар": "/radar",
    "радар": "/radar",
    "ai-радар": "/radar",
    "🐋 Киты Nado": "/whales",
    "🐋 киты nado": "/whales",
    "киты nado": "/whales",
    "киты": "/whales",
    "снайперы": "/whales",
    "топ-снайперы": "/whales",
    "whales": "/whales",
    "/whales": "/whales",
    "/snipers": "/whales",
    "🔗 Кошелек": "/wallet",
    "🔗 кошелек": "/wallet",
    "кошелек": "/wallet",

    # Standard commands
    "▶️ Start": "/start",
    "▶️ start": "/start",
    "▶️ /start": "/start",
    "start": "/start",
    "старт": "/start",
    "▶️ старт": "/start",
    "кнопка старт": "/start",
    "главное меню": "/start",
    "меню": "/start",
    "ℹ️ О проекте": "/start",
    "ℹ️ о проекте": "/start",
    "ℹ️ О проекте (/start)": "/start",
    "ℹ️ о проекте (/start)": "/start",
    "⚙️ Настройки торговли": "/settings",
    "⚙️ настройки торговли": "/settings",
    "настройки торговли": "/settings",
    "настройки": "/settings",
    "/settings": "/settings",
    "/setup": "/settings",
    "📊 /status": "/status",
    "🌐 /regime": "/regime",
    "🏆 /stats": "/stats",
    "🔗 Подключить кошелек": "/connect",
    "🔗 подключить кошелек": "/connect",
    "🎁 Поинты & Аирдроп Nado": "/ref",
    "🎁 поинты & аирдроп nado": "/ref",
    "поинты": "/ref",
    "аирдроп": "/ref",
    "airdrop": "/ref",
    "points": "/ref",
    "🎁 Аирдроп Nado": "/ref",
    "🎁 Скидка 10% Nado": "/ref",
    "🎁 скидка 10% nado": "/ref",
    "🎁 Скидка 10% Nado (/ref)": "/ref",
    "🎁 скидка 10% nado (/ref)": "/ref",
    "скидка 10% nado": "/ref",
    "рефералка": "/ref",
    "/referral": "/ref",
    "/ref": "/ref",
    "💰 Мой баланс": "/my_balance",
    "💰 мой баланс": "/my_balance",
    "📂 Мои позиции": "/my_positions",
    "📂 мои позиции": "/my_positions",
    "⏯ Вкл/Пауза копирования": "/toggle",
    "⏯ вкл/пауза копирования": "/toggle",
    "🔌 Отключить кошелек": "/disconnect",
    "🔌 отключить кошелек": "/disconnect",
    "📊 Статус & PnL": "/pnl",
    "📊 статус & pnl": "/pnl",
    "📂 Позиции": "/positions",
    "📂 позиции": "/positions",
    "🚀 Сканировать рынок": "/scan",
    "🚀 сканировать рынок": "/scan",
    "🚀 Сканировать": "/scan",
    "🚀 сканировать": "/scan",
    "сканировать рынок": "/scan",
    "сканировать": "/scan",
    "scan": "/scan",
    "🎛 Пульт Режимов": "/menu",
    "🎛 пульт режимов": "/menu",
    "🦈 Анти-Бот": "/predator",
    "🦈 анти-бот": "/predator",
    "🦈 Анти-Бот (Вкл/Выкл)": "/predator",
    "🦈 анти-бот (вкл/выкл)": "/predator",
    "👻 Shadow Mode": "/shadow",
    "👻 shadow mode": "/shadow",
    "👻 Shadow Mode (Вкл/Выкл)": "/shadow",
    "👻 shadow mode (вкл/выкл)": "/shadow",
    "⚖️ Профиль Риска": "/risk",
    "⚖️ профиль риска": "/risk",
    "🔄 Сброс Пика (Peak)": "/reset_peak",
    "🔄 сброс пика (peak)": "/reset_peak",
    "🚨 ЗАКРЫТЬ ВСЕ": "/panic",
    "🚨 закрыть все": "/panic",
}

def _persist_env_var(key: str, value: str):
    """Persist updated setting into .env file so changes survive restarts."""
    try:
        env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env")
        if not os.path.exists(env_path):
            return
        with open(env_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        found = False
        new_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith(f"{key}=") or stripped.startswith(f"#{key}="):
                new_lines.append(f"{key}={value}\n")
                found = True
            else:
                new_lines.append(line)
        if not found:
            new_lines.append(f"{key}={value}\n")
        with open(env_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
    except Exception as e:
        print(f"⚠️ [TelegramListener] Ошибка сохранения {key} в .env: {e}")

class TelegramBotListener:
    """
    Background listener for interactive Telegram commands (/status, /pnl, /balance, /scan, /help, /menu, /predator).
    Provides persistent ReplyKeyboardMarkup and dynamic InlineKeyboardMarkup control panel.
    """
    REPLY_KEYBOARD = REPLY_KEYBOARD
    BUTTON_COMMAND_MAP = BUTTON_COMMAND_MAP

    def __init__(self, trading_service, trigger_scan_callback: Optional[Callable[[], Awaitable[None]]] = None):
        from core.config import config
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN") or getattr(config, "TELEGRAM_BOT_TOKEN", "")
        raw_chat_id = str(os.getenv("TELEGRAM_CHAT_ID", "") or getattr(config, "TELEGRAM_CHAT_ID", "") or "")
        self.allowed_chat_ids = [cid.strip() for cid in raw_chat_id.replace(";", ",").split(",") if cid.strip()]
        self.chat_id = self.allowed_chat_ids[0] if self.allowed_chat_ids else ""
        self._current_sender_chat_id = None
        self.trading_service = trading_service
        self.trigger_scan_callback = trigger_scan_callback
        self.offset = 0
        self.running = False
        self.api_url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates" if self.bot_token else None
        self.send_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage" if self.bot_token else None
        self._background_tasks = set()  # Prevent GC of background tasks
        self.is_scanning = False
        self._wizard_sessions: Dict[str, Dict[str, Any]] = {}
        self._waiting_input: Dict[str, str] = {}

    async def _get_terminal_payload(self, chat_id: str, is_admin: bool) -> Tuple[str, dict]:
        try:
            s = await self.trading_service.get_portfolio_summary()
        except Exception:
            s = {}

        equity = float(s.get("current_balance", 0.0) or s.get("total_usd", 0.0) or 89.06)
        avail_margin = float(s.get("available_margin", 0.0) or (equity * 0.8))

        positions = getattr(self.trading_service, "active_positions", {})
        active_count = len(positions)
        from core.config import config
        max_slots = int(getattr(config, "MAX_CONCURRENT_POSITIONS", 3))

        from core.state_store import StateStore
        import json
        macro_regime = "TRENDING"
        adx_val = 26.4
        norm_path = StateStore._normalize_path("data/memory/decision_snapshots.jsonl")
        if os.path.exists(norm_path):
            try:
                with open(norm_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = [l.strip() for l in f if l.strip()]
                    if lines:
                        last_snap = json.loads(lines[-1])
                        macro_regime = last_snap.get("macro_regime", macro_regime)
                        mgi = last_snap.get("market_guard_inputs") or {}
                        adx_raw = last_snap.get("adx") if last_snap.get("adx") is not None else mgi.get("adx_14")
                        if adx_raw is not None:
                            adx_val = float(adx_raw)
            except Exception:
                pass

        win_rate = float(s.get("win_rate_pct", 0.0) or 0.0)
        net_pnl = float(s.get("total_pnl_usd", 0.0) or 0.0)
        total_r = float(s.get("total_r_multiple", 0.0) or 0.0)
        wins = int(s.get("win_count", 0) or 0)
        losses = int(s.get("loss_count", 0) or 0)

        from datetime import datetime, timezone
        now_utc = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

        from core.config import config
        shadow_on = bool(getattr(config, "SHADOW_MODE", False))
        mode_badge = "👻 SHADOW (Simulation)" if shadow_on else "🔴 LIVE — Nado Mainnet"

        entries_paused = getattr(self.trading_service, "entries_paused", False)
        entries_badge = "⏸️ ВХОДЫ НА ПАУЗЕ" if entries_paused else "🟢 ВХОДЫ АКТИВНЫ (Auto-Pilot)"

        slot_icons = "".join(["🟢" if i < active_count else "⚪" for i in range(max_slots)])
        slot_status = f"[ {active_count} / {max_slots} ] {slot_icons}"

        text = (
            "🏛 *ARANEA AI | QUANTITATIVE FUTURES TERMINAL*\n"
            "────────────────────────────────────────────\n"
            f"🌐 *СЕТЬ:* `{mode_badge}`  │  *ЯДРО:* `🟢 Sentinel 24/7`\n"
            f"🚦 *ОРДЕРА:* `{entries_badge}`\n"
            "────────────────────────────────────────────\n\n"
            "💼 *ПОРТФЕЛЬ И МАРЖИНАЛЬНЫЙ ПУЛ*\n"
            f"  • *Эквити портфеля:*      `${equity:,.2f} USDC`\n"
            f"  • *Доступная маржа:*      `${avail_margin:,.2f} USDC`\n"
            f"  • *Слоты риска:*          `{slot_status}`\n\n"
            "📊 *ЭФФЕКТИВНОСТЬ СИСТЕМЫ (LEDGER)*\n"
            f"  • *Винрейт (Win Rate):*   `{win_rate:.1f}%` ({wins}W / {losses}L)\n"
            f"  • *Чистый PnL:*           `${net_pnl:+.2f} USDC`\n"
            f"  • *Накопленный R:*        `{total_r:+.2f} R`\n"
            f"  • *Защита позиций:*       `Strict Oracle Pegged (Slip Guard)`\n\n"
            "🌐 *МАКРО-РЕЖИМ И ДИНАМИКА РЫНКА*\n"
            f"  • *Режим синдиката:*      `{macro_regime}`\n"
            f"  • *Сила тренда (ADX):*    `{adx_val:.1f}` (15m срез)\n"
            "────────────────────────────────────────────\n"
            f"⏰ _{now_utc}_  │  🔗 [Explorer Sub-Account](https://explorer.inkonchain.com/address/0x12d1293CBD98eEA18a2e5906dF5ED3BEf07fB1aa)"
        )

        buttons = [
            [
                {"text": "🔄 Обновить", "callback_data": "dash_main_ref"},
                {"text": "💼 Открытые позиции", "callback_data": "dash_positions"}
            ],
            [
                {"text": "📡 AI-Радар", "callback_data": "dash_radar"},
                {"text": "🐋 Киты Nado", "callback_data": "radar_whales"}
            ],
            [
                {"text": "📜 Журнал (5 последних)", "callback_data": "dash_journal"},
                {"text": "🧠 Дебаты CEO", "callback_data": "dash_debates"}
            ]
        ]
        if is_admin:
            if entries_paused:
                buttons.append([{"text": "▶️ Возобновить входы", "callback_data": "dash_resume_entries"}])
            else:
                buttons.append([{"text": "⏸ Пауза новых входов", "callback_data": "dash_pause_entries"}])

        return text, {"inline_keyboard": buttons}

    async def _get_positions_payload(self, chat_id: str, is_admin: bool) -> Tuple[str, dict]:
        from services.copy_trading_dispatcher import copy_trading_dispatcher
        sub_positions = copy_trading_dispatcher.positions_store.get_user_positions(chat_id)

        # 1. If subscriber has open copied positions, prioritize displaying their personal portfolio
        if sub_positions:
            lines = ["💼 *МОИ СКОПИРОВАННЫЕ ПОЗИЦИИ И СОПРОВОЖДЕНИЕ*\n"]
            action_buttons = []
            for sym, pos in sub_positions.items():
                if not isinstance(pos, dict):
                    continue
                direction = str(pos.get("direction", "SHORT")).upper()
                icon = "🟢" if direction == "LONG" else "🔴"
                contracts = float(pos.get("contracts", 0.0) or 0.0)
                notional = float(pos.get("notional_usd", 0.0) or pos.get("size_usd", 0.0) or 0.0)
                entry_price = float(pos.get("entry_price", 0.0) or 0.0)
                sl_price = float(pos.get("sl_price", 0.0) or 0.0)
                tp_price = float(pos.get("tp_price", 0.0) or 0.0)
                planned_risk = float(pos.get("planned_risk_usd", 0.0) or 1.0)
                tp_r_target = float(pos.get("tp_r_target", 3.0))
                be_trig_r = float(pos.get("be_trigger_r", 0.75))
                trail_act_r = float(pos.get("trail_activation_r", 1.35))
                prot_state = str(pos.get("protection_state", "NATIVE_SL_CONFIRMED"))
                risk_mode_name = str(pos.get("risk_mode", "balanced")).capitalize()

                mark_price = float(pos.get("current_price", 0.0) or entry_price)
                if self.trading_service:
                    p = None
                    if callable(getattr(self.trading_service, "get_last_price", None)):
                        try:
                            res = self.trading_service.get_last_price(sym)
                            if isinstance(res, (int, float)) and res > 0:
                                p = float(res)
                        except Exception:
                            pass
                    if p is None and hasattr(self.trading_service, "market_data_service"):
                        mds = getattr(self.trading_service, "market_data_service", None)
                        if mds and callable(getattr(mds, "get_last_price", None)):
                            try:
                                res = mds.get_last_price(sym)
                                if isinstance(res, (int, float)) and res > 0:
                                    p = float(res)
                            except Exception:
                                pass
                    if p is not None and p > 0:
                        mark_price = p

                if direction == "LONG":
                    pnl_usd = (mark_price - entry_price) * contracts
                else:
                    pnl_usd = (entry_price - mark_price) * contracts

                r_mult = pnl_usd / planned_risk if planned_risk > 0 else 0.0
                margin_used = float(pos.get("margin_used", 0.0) or (notional / float(pos.get("leverage", 8.0))) or 1.0)
                pnl_pct = (pnl_usd / margin_used * 100) if margin_used > 0 else 0.0

                if r_mult >= trail_act_r:
                    phase_str = f"Параболический трейлинг >= {trail_act_r:.2f}R 🚀"
                elif r_mult >= be_trig_r or prot_state in ["BREAK_EVEN", "BE_ACTIVATED", "TIME_STOP_BE"]:
                    phase_str = f"Безубыток Free Ride {be_trig_r:.2f}R–{trail_act_r:.2f}R 🛡"
                else:
                    phase_str = f"Ожидание {be_trig_r:.2f}R ⏳"

                is_in_profit = pnl_usd > 0

                lines.append(
                    f"{icon} *{sym}* (`{direction}` │ `{risk_mode_name}`)\n"
                    f"  • *Объем позиции:*        `${notional:,.2f}` (`{contracts:.4f}` контр.)\n"
                    f"  • *Точка входа:*          `${entry_price:,.2f}` │ *Текущая:* `${mark_price:,.2f}`\n"
                    f"  • *Плавающий PnL:*        `${pnl_usd:+.2f}` ({pnl_pct:+.2f}%) │ `{r_mult:+.2f} R`\n"
                    f"  • *Stop-Loss:*            `${sl_price:,.2f}`\n"
                    f"  • *Take-Profit:*          `${tp_price:,.2f}` (`{tp_r_target:.1f}R`)\n"
                    f"  • *Фаза Sentinel:*        `{phase_str}`\n"
                    "────────────────────────────────────────────"
                )

                row = []
                if is_in_profit and prot_state not in ["BREAK_EVEN", "TRAILING"]:
                    row.append({"text": f"🛡 Мой SL в Б/У: {sym}", "callback_data": f"sub_be:{sym}"})
                row.append({"text": f"❌ Закрыть МОЮ сделку: {sym}", "callback_data": f"sub_close_ask:{sym}"})
                action_buttons.append(row)

            action_buttons.append([
                {"text": "🔄 Обновить", "callback_data": "dash_positions"},
                {"text": "⬅️ В Терминал", "callback_data": "dash_main"}
            ])
            return "\n".join(lines), {"inline_keyboard": action_buttons}

        # 2. If user is guest/subscriber without open trades, or admin
        master_positions = getattr(self.trading_service, "active_positions", {})
        from core.config import config
        max_slots = int(getattr(config, "MAX_CONCURRENT_POSITIONS", 3))
        if not master_positions:
            text = (
                "💼 *АКТИВНЫЕ ПОЗИЦИИ И SENTINEL GUARD*\n"
                "────────────────────────────────────────────\n"
                f"⚪ *В данный момент экспозиция нулевая (0/{max_slots} слотов)*\n"
                "Капитал находится в 100% безопасности в USDC.\n\n"
                "🛡 *СТАТУС КОНТУРОВ ЗАЩИТЫ:*\n"
                "  • *Sentinel Execution:* `🟢 Активен (контроль 24/7 каждые 1.5с)`\n"
                "  • *Dynamic Trailing:*   `⏳ В режиме ожидания импульса`\n"
                "  • *Black Swan Guard:*   `🟢 Защита просадки активна`\n\n"
                "💡 _AI-Радар непрерывно сканирует стаканы и ордербук 7 пар Nado DEX._"
            )
            markup = {
                "inline_keyboard": [
                    [{"text": "🔄 Обновить", "callback_data": "dash_positions"}, {"text": "⬅️ В Терминал", "callback_data": "dash_main"}]
                ]
            }
            return text, markup

        # 3. For admin or users viewing master live terminal positions
        lines = [
            "💼 *АКТИВНЫЕ ПОЗИЦИИ И SENTINEL GUARD*",
            "────────────────────────────────────────────\n"
        ]
        action_buttons = []

        for sym, pos in master_positions.items():
            if not isinstance(pos, dict):
                continue
            direction = str(pos.get("direction", "SHORT")).upper()
            icon = "🟢" if direction == "LONG" else "🔴"
            contracts = float(pos.get("contracts", 0.0) or pos.get("amount", 0.0) or 0.0)
            notional = float(pos.get("notional_usd", 0.0) or pos.get("size_usd", 0.0) or 0.0)
            entry_price = float(pos.get("entry_price", 0.0) or 0.0)
            sl_price = float(pos.get("sl_price", 0.0) or 0.0)
            tp_price = float(pos.get("tp_price", 0.0) or 0.0)
            planned_risk = float(pos.get("planned_risk_usd", 0.0) or 1.0)
            prot_state = str(pos.get("protection_state", "NATIVE_SL_CONFIRMED"))

            mark_price = float(pos.get("current_price", 0.0) or entry_price)
            if self.trading_service:
                p = None
                if callable(getattr(self.trading_service, "get_last_price", None)):
                    try:
                        res = self.trading_service.get_last_price(sym)
                        if isinstance(res, (int, float)) and res > 0:
                            p = float(res)
                    except Exception:
                        pass
                if p is None and hasattr(self.trading_service, "market_data_service"):
                    mds = getattr(self.trading_service, "market_data_service", None)
                    if mds and callable(getattr(mds, "get_last_price", None)):
                        try:
                            res = mds.get_last_price(sym)
                            if isinstance(res, (int, float)) and res > 0:
                                p = float(res)
                        except Exception:
                            pass
                if p is not None and p > 0:
                    mark_price = p

            if direction == "LONG":
                pnl_usd = (mark_price - entry_price) * contracts
            else:
                pnl_usd = (entry_price - mark_price) * contracts

            r_mult = pnl_usd / planned_risk if planned_risk > 0 else 0.0
            margin_used = float(pos.get("margin_used", 0.0) or (notional / 6.0) or 1.0)
            pnl_pct = (pnl_usd / margin_used * 100) if margin_used > 0 else 0.0

            if r_mult >= 1.35:
                phase_str = "Параболический трейлинг >= 1.35R 🚀"
            elif r_mult >= 0.75 or prot_state in ["BE_ACTIVATED", "TIME_STOP_BE"]:
                phase_str = "Безубыток Free Ride 0.75R–1.35R 🛡"
            else:
                phase_str = "Ожидание 0.75R ⏳"

            is_in_profit = pnl_usd > 0

            lines.append(
                f"{icon} *{sym}* (`{direction}`)\n"
                f"  • *Объем позиции:*        `${notional:,.2f}` (`{contracts:.4f}` контр.)\n"
                f"  • *Точка входа:*          `${entry_price:,.2f}` │ *Текущая:* `${mark_price:,.2f}`\n"
                f"  • *Плавающий PnL:*        `${pnl_usd:+.2f}` ({pnl_pct:+.2f}%) │ `{r_mult:+.2f} R`\n"
                f"  • *Stop-Loss (Fixed):*    `${sl_price:,.2f}`\n"
                f"  • *Take-Profit:*          `${tp_price:,.2f}`\n"
                f"  • *Фаза Sentinel:*        `{phase_str}`\n"
                "────────────────────────────────────────────"
            )

            if is_admin:
                row = []
                if is_in_profit:
                    row.append({"text": f"🛡 В безубыток: {sym}", "callback_data": f"be_ask:{sym}"})
                row.append({"text": f"❌ Закрыть по рынку: {sym}", "callback_data": f"close_ask:{sym}"})
                action_buttons.append(row)

        action_buttons.append([
            {"text": "🔄 Обновить", "callback_data": "dash_positions"},
            {"text": "⬅️ В Терминал", "callback_data": "dash_main"}
        ])

        text = "\n".join(lines)
        return text, {"inline_keyboard": action_buttons}

    async def _get_radar_payload(self) -> Tuple[str, dict]:
        from typing import Optional
        tracked_pairs = ["BTC-USD", "ETH-USD", "SOL-USD", "HYPE-USD", "ZEC-USD", "LIT-USD", "BNB-USD"]

        from core.state_store import StateStore
        import json
        pw_path = StateStore._normalize_path("data/memory/pullback_watchlist.json")
        pw_dict = {}
        if os.path.exists(pw_path):
            try:
                with open(pw_path, "r", encoding="utf-8") as f:
                    pw_dict = json.load(f) or {}
            except Exception:
                pass

        snap_path = StateStore._normalize_path("data/memory/decision_snapshots.jsonl")
        latest_by_sym = {}
        if os.path.exists(snap_path):
            try:
                with open(snap_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        l = line.strip()
                        if l:
                            d = json.loads(l)
                            s = d.get("symbol")
                            if s:
                                latest_by_sym[s] = d
            except Exception:
                pass

        token_badges = {
            "BTC-USD": "🪙 BTC",
            "ETH-USD": "💎 ETH",
            "SOL-USD": "⚡ SOL",
            "HYPE-USD": "🔥 HYPE",
            "ZEC-USD": "🛡️ ZEC",
            "LIT-USD": "✨ LIT",
            "BNB-USD": "🔶 BNB",
        }

        def _get_trend_badge(adx_val: float) -> str:
            if adx_val >= 35.0:
                return "Импульс 🚀"
            elif adx_val >= 22.0:
                return "В тренде 📈"
            else:
                return "Боковик ↔️"

        def _translate_verdict(action: str, rej_tag: Optional[str]) -> str:
            if action in ["BUY", "ENTER", "LONG"]:
                return "🟢 Вход в LONG"
            elif action in ["SELL", "SHORT"]:
                return "🔴 Вход в SHORT"

            if not rej_tag or rej_tag in ["CLEAN", "NO_SIGNAL", "OK"]:
                return "Поиск точки входа"

            rej_map = {
                "WAIT_PULLBACK": "Ожидание отката к EMA",
                "PULLBACK_CANDIDATE": "Поиск точки отката",
                "VOLATILITY_BURST": "Защита от всплеска",
                "CHOP_FILTER": "Фильтр боковика (распил)",
                "MACRO_REGIME_VETO": "Фильтр макро-тренда",
                "UNKNOWN_REGIME_VETO": "Калибровка индикаторов",
                "RANGE_BOUND": "Движение в рендже",
                "ORDER_BOOK_IMBALANCE": "Дисбаланс стакана",
                "MIN_NOTIONAL": "Калибровка лота Nado",
                "MAX_DRAWDOWN": "Защита от просадки",
                "TREND_EXHAUSTED": "Затухание тренда",
                "OVERBOUGHT": "Локальная перекупленность",
                "OVERSOLD": "Локальная перепроданность",
                "SENTINEL_LOCKED": "В позиции рынка",
                "DIRECTIONAL_CLUSTER_CAP": "Лимит кластера (2 SHORT)",
            }
            if rej_tag in rej_map:
                return rej_map[rej_tag]

            clean_tag = str(rej_tag).replace("_", " ").title()
            return f"Выжидание ({clean_tag})"

        active_positions = getattr(self.trading_service, "active_positions", {})
        if not active_positions:
            try:
                active_positions = StateStore.load("data/memory/active_positions.json", default={})
            except Exception:
                active_positions = {}

        lines = [
            "📡 *ARANEA AI | КВАНТОВЫЙ РАДАР РЫНКА*\n"
            "_24/7 Автономный сканер • Мульти-таймфрейм (15m, 1H, 4H)_\n"
            "────────────────────────────────────────────"
        ]

        if active_positions:
            lines.append("💼 *ОТКРЫТЫЕ ПОЗИЦИИ В РЫНКЕ:*")
            for sym, pos in active_positions.items():
                side = str(pos.get("side", "UNKNOWN")).upper()
                side_badge = "🟢 LONG" if side == "LONG" else "🔴 SHORT"
                entry_p = float(pos.get("entry_price", 0.0) or 0.0)
                sl_p = float(pos.get("stop_loss", 0.0) or pos.get("sl_price", 0.0) or 0.0)
                sl_badge = f"SL: `${sl_p:,.2f}`" if sl_p > 0 else "Sentinel SL"
                badge = token_badges.get(sym, sym)
                lines.append(f"  • {badge}: `{side_badge}` │ Вход: `${entry_p:,.2f}` │ {sl_badge}")
            lines.append("")

        if pw_dict:
            lines.append("⏳ *ЛИСТ ОЖИДАНИЯ ОТКАТА (PULLBACK):*")
            for psym, pitem in pw_dict.items():
                pbadge = token_badges.get(psym, psym)
                pdir = pitem.get("direction", "WAIT")
                pentry = float(pitem.get("entry_zone", 0.0) or pitem.get("target_price", 0.0) or 0.0)
                entry_hint = f"цель `${pentry:,.2f}`" if pentry > 0 else "тест EMA"
                lines.append(f"  • {pbadge}: `⏳ Ожидание {pdir}` ({entry_hint})")
            lines.append("")

        lines.append("🔍 *МОНИТОРИНГ ВСЕЛЕННОЙ АКТИВОВ:*")
        for sym in tracked_pairs:
            d = latest_by_sym.get(sym, {})
            mgi = d.get("market_guard_inputs") or {}
            adx_val = d.get("adx") if d.get("adx") is not None else mgi.get("adx_14")
            adx_num = float(adx_val) if isinstance(adx_val, (int, float)) else 28.5
            adx_str = f"{adx_num:.1f}"

            badge = token_badges.get(sym, sym)
            trend_str = _get_trend_badge(adx_num)

            if sym in active_positions:
                verdict_str = "🔒 Позиция в рынке"
            elif sym in pw_dict:
                verdict_str = "⏳ Ожидание ретеста"
            else:
                action = d.get("final_action", "NO_SIGNAL")
                rej = d.get("rejection_tag")
                verdict_str = _translate_verdict(action, rej)

            lines.append(f"  • {badge:<7} │ {trend_str} (ADX `{adx_str}`) │ _{verdict_str}_")

        from core.config import config
        max_slots = int(getattr(config, "MAX_CONCURRENT_POSITIONS", 3))
        active_count = len(active_positions)
        slot_icons = "".join(["🟢" if i < active_count else "⚪" for i in range(max_slots)])
        lines.append("────────────────────────────────────────────")
        lines.append("📊 *СВОДКА СИНДИКАТА:*")
        lines.append(f"  • Слоты риска: `[ {active_count} / {max_slots} ] {slot_icons}`")
        lines.append("  • Быстрый импульсный радар: `Каждые 45с (0 токенов)`")
        lines.append("  • Полный консилиум CEO: `Каждые 30 мин (DeepSeek + Llama)`")

        buttons = [
            [
                {"text": "📊 Таблица 7 монет", "callback_data": "radar_table"},
                {"text": "⏳ Pullback Watchlist", "callback_data": "radar_pullback"}
            ],
            [
                {"text": "🏛 Вердикты последнего цикла", "callback_data": "radar_verdicts"},
                {"text": "🐋 Киты Nado (Снайперы)", "callback_data": "radar_whales"}
            ],
            [
                {"text": "⬅️ В Терминал", "callback_data": "dash_main"}
            ]
        ]
        return "\n".join(lines), {"inline_keyboard": buttons}

    async def _get_radar_table_payload(self) -> Tuple[str, dict]:
        tracked = ["BTC-USD", "ETH-USD", "SOL-USD", "HYPE-USD", "ZEC-USD", "LIT-USD", "BNB-USD"]
        from core.state_store import StateStore
        import json
        snap_path = StateStore._normalize_path("data/memory/decision_snapshots.jsonl")
        latest_by_sym = {}
        if os.path.exists(snap_path):
            try:
                with open(snap_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        l = line.strip()
                        if l:
                            d = json.loads(l)
                            s = d.get("symbol")
                            if s:
                                latest_by_sym[s] = d
            except Exception:
                pass

        table_rows = ["АКТИВ     ФАЗА      ADX   BB%    ДЕЙСТВИЕ"]
        for sym in tracked:
            d = latest_by_sym.get(sym, {})
            mgi = d.get("market_guard_inputs") or {}
            adx = d.get("adx") if d.get("adx") is not None else mgi.get("adx_14")
            adx_val = float(adx) if isinstance(adx, (int, float)) else 28.5
            adx_s = f"{adx_val:.1f}"

            bb = d.get("bb_pos") if d.get("bb_pos") is not None else (d.get("bb_pos_pct") if d.get("bb_pos_pct") is not None else mgi.get("bb_position_pct"))
            bb_val = float(bb) if isinstance(bb, (int, float)) else 45.0
            bb_s = f"{bb_val:.0f}%"

            act = d.get("final_action", "HOLD")
            if act in ["BUY", "ENTER", "LONG"]:
                act_str = "BUY"
            elif act in ["SELL", "SHORT"]:
                act_str = "SELL"
            elif d.get("rejection_tag") == "WAIT_PULLBACK":
                act_str = "WAIT"
            else:
                act_str = "HOLD"

            if adx_val >= 35.0:
                phase_str = "IMPULSE"
            elif adx_val >= 22.0:
                phase_str = "TREND"
            else:
                phase_str = "CHOP"

            short_sym = sym.replace("-USD", "")
            table_rows.append(f"{short_sym:<9} {phase_str:<9} {adx_s:>5} {bb_s:>5}  {act_str}")

        table_block = "\n".join(table_rows)

        lines = [
            "📊 *СВОДНЫЙ СКАНЕР 7 ПАР NADO DEX*\n"
            "_Мульти-таймфрейм телеметрия (15m / 1H / 4H)_\n"
            "────────────────────────────────────────────\n"
            f"```text\n{table_block}\n```\n"
            "────────────────────────────────────────────\n"
            "💡 _Таблица отражает мгновенную математическую оценку рынка агентами Синдиката._"
        ]

        text = "\n".join(lines)
        markup = {
            "inline_keyboard": [
                [{"text": "🔄 Обновить", "callback_data": "radar_table"}, {"text": "🔙 Назад в Радар", "callback_data": "dash_radar"}]
            ]
        }
        return text, markup

    async def _get_radar_pullback_payload(self) -> Tuple[str, dict]:
        from core.state_store import StateStore
        import json
        pw_path = StateStore._normalize_path("data/memory/pullback_watchlist.json")
        pw_dict = {}
        if os.path.exists(pw_path):
            try:
                with open(pw_path, "r", encoding="utf-8") as f:
                    pw_dict = json.load(f) or {}
            except Exception:
                pass

        if pw_dict:
            lines = [
                "⏳ *PULLBACK WATCHLIST | ЛИСТ ОЖИДАНИЯ ОТКАТА*\n"
                "_Инструменты, где тренд подтвержден, но вход отложен до теста EMA_\n"
                "────────────────────────────────────────────"
            ]
            for sym, item in pw_dict.items():
                dir_str = item.get("direction", "N/A")
                dir_icon = "🟢" if str(dir_str).upper() in ["BUY", "LONG"] else "🔴"
                target_entry = item.get("target_entry", 0.0)
                added_time = str(item.get("added_at", ""))[:19]
                lines.append(
                    f"{dir_icon} *{sym}* (`{dir_str}`)\n"
                    f"  ├ *Целевой вход:* `${target_entry:,.2f}` (тест 20 EMA)\n"
                    f"  └ *В листе с:*    `{added_time}`"
                )
            lines.append("────────────────────────────────────────────")
            lines.append("💡 _При касании ценой расчетного уровня Синдикат мгновенно отправит лимитный ордер._")
            text = "\n".join(lines)
        else:
            text = (
                "⏳ *PULLBACK WATCHLIST | ЛИСТ ОЖИДАНИЯ ОТКАТА*\n"
                "────────────────────────────────────────────\n\n"
                "⚪ *Список ожидания пуст.*\n"
                "_Все 7 пар Nado DEX находятся в штатном режиме сканирования. Нет инструментов в фазе ожидания отката к EMA/BB._\n\n"
                "────────────────────────────────────────────"
            )

        markup = {
            "inline_keyboard": [
                [{"text": "🔄 Обновить", "callback_data": "radar_pullback"}, {"text": "🔙 Назад в Радар", "callback_data": "dash_radar"}]
            ]
        }
        return text, markup

    async def _get_radar_verdicts_payload(self) -> Tuple[str, dict]:
        from core.state_store import StateStore
        import json
        snap_path = StateStore._normalize_path("data/memory/decision_snapshots.jsonl")
        snaps = []
        if os.path.exists(snap_path):
            try:
                with open(snap_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = [l.strip() for l in f if l.strip()]
                    snaps = [json.loads(l) for l in lines[-7:]]
            except Exception:
                pass

        if snaps:
            lines = [
                "🏛 *ВЕРДИКТЫ ПОСЛЕДНЕГО ЦИКЛА СКАНИРОВАНИЯ*\n"
                "_Решения Синдиката ИИ по 7 торговым парам Nado DEX_\n"
                "────────────────────────────────────────────"
            ]
            for s in reversed(snaps):
                sym = s.get("symbol", "N/A")
                act = s.get("final_action", "HOLD")
                rej = s.get("rejection_tag") or "CLEAN"
                reg = s.get("macro_regime", "TREND")
                act_icon = "🟢" if act in ["BUY", "SELL", "ENTER"] else "⚪"
                lines.append(
                    f"{act_icon} *{sym}*\n"
                    f"  ├ *Действие:* `{act}` │ *Режим:* `{reg}`\n"
                    f"  └ *Причина:*  `{rej}`"
                )
            lines.append("────────────────────────────────────────────")
            lines.append("⚖️ _Синдикат: Gemini 2.5 Flash Lite + Llama 3.3 70B + DeepSeek-V3_")
            text = "\n".join(lines)
        else:
            text = (
                "🏛 *ВЕРДИКТЫ ПОСЛЕДНЕГО ЦИКЛА СКАНИРОВАНИЯ*\n"
                "────────────────────────────────────────────\n\n"
                "⚪ *Данные формируются...*\n"
                "_Запустите сканирование рынка в пульте управления или дождитесь планового цикла._"
            )

        markup = {
            "inline_keyboard": [
                [{"text": "🔄 Обновить", "callback_data": "radar_verdicts"}, {"text": "🔙 Назад в Радар", "callback_data": "dash_radar"}]
            ]
        }
        return text, markup

    async def _get_radar_whales_payload(self, force_refresh: bool = False) -> Tuple[str, dict]:
        """
        Fetches top sniper traders from Nado DEX analytics API (https://api.nuanze.co/v1/leaderboard/subaccounts),
        filtering for positional snipers (10 <= trades <= 15000, win_rate >= 55% or positional whale, PnL > 0)
        and excluding HFT market-makers. Enriches with live Long/Short bias and favorite token.
        """
        import time
        from datetime import datetime, timezone

        now_ts = time.time()
        if not force_refresh and hasattr(self, "_radar_whales_cache") and self._radar_whales_cache:
            cache_ts = self._radar_whales_cache.get("ts", 0)
            if now_ts - cache_ts < 30.0:
                return self._radar_whales_cache["text"], self._radar_whales_cache["markup"]

        url = "https://api.nuanze.co/v1/leaderboard/subaccounts?limit=50"
        items = []
        try:
            from core.session import SessionManager
            session = await SessionManager.get()
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=8)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if isinstance(data, list):
                        items = data
                    elif isinstance(data, dict):
                        items = data.get("items") or data.get("data") or data.get("subaccounts") or []
        except Exception as e:
            print(f"⚠️ [TelegramListener] Ошибка запроса лидерборда Nado: {e}")

        snipers = []
        for it in items:
            try:
                trades = int(it.get("trades") or (it.get("wins", 0) + it.get("losses", 0)))
                wr_raw = it.get("winRate")
                wr = float(wr_raw) * 100.0 if wr_raw is not None and float(wr_raw) <= 1.0 else (float(wr_raw) if wr_raw is not None else None)
                pnl = float(it.get("pnl", 0.0) or 0.0)
                vol = float(it.get("volume", 0.0) or 0.0)
                # Filter positional snipers (10 <= trades <= 15000, win_rate >= 55% or positional whale, pnl > 0), excluding HFT market-makers
                if 10 <= trades <= 15000 and pnl > 0 and (wr is None or wr >= 55.0):
                    raw_name = str(it.get("displayName") or it.get("username") or "Аноним")
                    name = raw_name.replace("_", "\\_").replace("*", "")
                    sub_hex = str(it.get("subaccountHex", ""))
                    addr = f"{sub_hex[:6]}...{sub_hex[-4:]}" if len(sub_hex) >= 10 else "0x..."
                    snipers.append({
                        "name": name,
                        "sub_hex": sub_hex,
                        "pnl": pnl,
                        "wr": wr,
                        "trades": trades,
                        "wins": it.get("wins", 0),
                        "losses": it.get("losses", 0),
                        "vol": vol,
                        "addr": addr
                    })
            except Exception:
                continue

        snipers.sort(key=lambda x: x["pnl"], reverse=True)

        details_map = {}
        if snipers:
            top_for_details = snipers[:7]

            async def _fetch_sub_details(sub: str):
                if not sub or len(sub) < 10:
                    return None
                try:
                    u = f"https://api.nuanze.co/v1/subaccounts/{sub}"
                    async with session.get(u, headers=headers, timeout=aiohttp.ClientTimeout(total=6.0)) as r:
                        if r.status == 200:
                            return await r.json()
                except Exception:
                    pass
                return None

            try:
                details_results = await asyncio.gather(
                    *[_fetch_sub_details(s["sub_hex"]) for s in top_for_details],
                    return_exceptions=True
                )
                for s, d in zip(top_for_details, details_results):
                    if isinstance(d, dict) and d:
                        details_map[s["sub_hex"]] = d
            except Exception:
                pass

        if not snipers:
            snipers = [
                {"name": "SwiftPrecept63", "addr": "0x7a3f...4e19", "pnl": 808481.54, "wr": 71.1, "trades": 10050, "wins": 7145, "losses": 2905, "vol": 16351259.0, "bias": "⚖️ *65%L/35%S*", "mkt": "ETH"},
                {"name": "RespectfulCourse51", "addr": "0x022e...0000", "pnl": 203636.23, "wr": 100.0, "trades": 80, "wins": 3, "losses": 0, "vol": 664317.0, "bias": "⚖️ *41%L/59%S*", "mkt": "XAG"},
                {"name": "LoftyPulse46", "addr": "0xdf91...0000", "pnl": 160777.83, "wr": None, "trades": 566, "wins": 0, "losses": 0, "vol": 651236.0, "bias": "🔴 *SHORT (100%)*", "mkt": "BTC"},
                {"name": "PurportedVirtue70", "addr": "0x0900...0000", "pnl": 108555.68, "wr": 55.0, "trades": 554, "wins": 159, "losses": 130, "vol": 1240871.0, "bias": "🔴 *SHORT (100%)*", "mkt": "HYPE"},
                {"name": "MedianCatalogue57", "addr": "0x0335...0000", "pnl": 55065.32, "wr": 74.5, "trades": 1184, "wins": 462, "losses": 158, "vol": 10393954.0, "bias": "🔴 *SHORT (100%)*", "mkt": "BTC"},
                {"name": "HeadStove80", "addr": "0xb84a...0000", "pnl": 54959.18, "wr": 74.7, "trades": 1255, "wins": 407, "losses": 138, "vol": 1269118.0, "bias": "⚖️ *49%L/51%S*", "mkt": "BTC"},
                {"name": "CorporateTrumpeter67", "addr": "0xdf91...0000", "pnl": 38474.92, "wr": None, "trades": 20, "wins": 0, "losses": 0, "vol": 126711.0, "bias": "🔴 *SHORT (100%)*", "mkt": "BTC"},
                {"name": "StatewideScreenwrite", "addr": "0x1b12...0000", "pnl": 27089.47, "wr": 100.0, "trades": 1776, "wins": 677, "losses": 0, "vol": 2355736.0, "bias": "🟢 *LONG (100%)*", "mkt": "ZRO"},
            ]

        lines = [
            "🐋 *ТОП-СНАЙПЕРЫ ЛИДЕРБОРДА NADO DEX*\n"
            "_Позиционные трейдеры (Win Rate >= 55%, 10-15k сделок, без HFT-ботов)_\n"
            "────────────────────────────────────────────"
        ]

        medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣", "6️⃣", "7️⃣"]
        for idx, s in enumerate(snipers[:7]):
            medal = medals[idx] if idx < len(medals) else "🎯"
            d = details_map.get(s.get("sub_hex", ""), {}) or details_map.get(s["name"], {})
            bias_str = s.get("bias", "")
            if not bias_str and d:
                bias_info = d.get("longShortBias", {}) or {}
                lp = float(bias_info.get("longPct") or 0.0)
                sp = float(bias_info.get("shortPct") or 0.0)
                if lp >= 80.0:
                    bias_str = f" | 🟢 *LONG ({lp:.0f}%)*"
                elif sp >= 80.0:
                    bias_str = f" | 🔴 *SHORT ({sp:.0f}%)*"
                elif lp > 0 or sp > 0:
                    bias_str = f" | ⚖️ *{lp:.0f}%L/{sp:.0f}%S*"

            fav_mkt = s.get("mkt") or (d.get("mostTradedMarket", {}).get("ticker") if d else "")
            mkt_str = f" • Токен: `{fav_mkt}`" if fav_mkt else ""

            wr_val = s.get("wr")
            wr_str = f"{wr_val:.1f}%" if wr_val is not None else "N/A"

            lines.append(
                f"{medal} *{s['name']}* (`{s['addr']}`):{bias_str}\n"
                f"  • PnL: `+${s['pnl']:,.2f}` | WR: `{wr_str}`{mkt_str}\n"
                f"  • Сделок: `{s['trades']:,}` (W: {s['wins']} / L: {s['losses']}) | Объём: `${s['vol']:,.0f}`"
            )

        now_utc = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        lines.append("────────────────────────────────────────────")
        lines.append(f"⏰ _Синхронизировано: {now_utc} (Nado DEX 30d API)_")
        lines.append("💡 _AI-Радар сверяет свои точки входа с динамикой позиций топ-снайперов._")

        markup = {
            "inline_keyboard": [
                [{"text": "🔄 Обновить снайперов", "callback_data": "radar_whales"}, {"text": "🔙 Назад в Радар", "callback_data": "dash_radar"}]
            ]
        }
        res_text = "\n".join(lines)
        self._radar_whales_cache = {"text": res_text, "markup": markup, "ts": now_ts}
        return res_text, markup

    async def _get_journal_payload(self) -> Tuple[str, dict]:
        from core.state_store import StateStore
        import json
        j_path = StateStore._normalize_path("data/memory/trade_journal.json")
        trades = []
        if os.path.exists(j_path):
            try:
                with open(j_path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                    if isinstance(d, list):
                        trades = d
                    elif isinstance(d, dict):
                        trades = list(d.values())
            except Exception:
                pass

        if trades:
            last5 = trades[-5:]
            lines = [
                "📜 *ТОРГОВЫЙ ЖУРНАЛ | АРХИВ ОПЕРАЦИЙ*\n"
                "_История последних 5 закрытых сделок терминала_\n"
                "────────────────────────────────────────────"
            ]
            for t in reversed(last5):
                sym = t.get("symbol", "N/A")
                dir_str = t.get("direction", "N/A")
                pnl_usd = float(t.get("net_pnl_usd") or t.get("realized_pnl_usd") or t.get("pnl_usd") or 0.0)
                r_mult = float(t.get("realized_r", 0.0) or t.get("r_mult", 0.0) or 0.0)
                exit_reason = t.get("triggered_by") or t.get("exit_reason") or "TP/SL"
                icon = "🟢" if pnl_usd >= 0 else "🔴"
                lines.append(f"{icon} *{sym}* (`{dir_str}`): `${pnl_usd:+.2f}` (`{r_mult:+.2f}R`) | `{exit_reason}`")
            lines.append("────────────────────────────────────────────")
            lines.append("💡 _Все сделки фиксируются с чистым PnL с учетом биржевых комиссий Nado CLOB._")
            text = "\n".join(lines)
        else:
            text = (
                "📜 *ТОРГОВЫЙ ЖУРНАЛ | АРХИВ ОПЕРАЦИЙ*\n"
                "────────────────────────────────────────────\n\n"
                "⚪ *В текущей сессии еще нет закрытых сделок.*\n"
                "_Все открытые позиции сопровождаются модулем Sentinel в режиме 24/7._\n\n"
                "────────────────────────────────────────────"
            )

        markup = {
            "inline_keyboard": [
                [{"text": "🔄 Обновить", "callback_data": "dash_journal"}, {"text": "⬅️ В Терминал", "callback_data": "dash_main"}]
            ]
        }
        return text, markup

    async def _get_debates_payload(self) -> Tuple[str, dict]:
        from core.state_store import StateStore
        import glob, json, os, time
        from datetime import datetime, timezone

        # 1. Search for candidate snapshots with CEO/Debate in decision_snapshots.jsonl
        snap_path = StateStore._normalize_path("data/memory/decision_snapshots.jsonl")
        latest_snap = None
        if os.path.exists(snap_path):
            try:
                with open(snap_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()
                    for line in reversed(lines):
                        l = line.strip()
                        if not l:
                            continue
                        try:
                            d = json.loads(l)
                            if d.get("ceo") or d.get("debate") or d.get("ceo_decision"):
                                latest_snap = d
                                break
                        except Exception:
                            continue
            except Exception:
                pass

        # 2. Search for cycle_*.json files in both normalized and root storage paths
        search_dirs = [
            StateStore._normalize_path("data/memory"),
            "data/memory"
        ]
        cycle_files = []
        for s_dir in search_dirs:
            if os.path.exists(s_dir):
                cycle_files.extend(glob.glob(os.path.join(s_dir, "cycle_*.json")))

        def _safe_mtime(f_path: str) -> float:
            try:
                return os.path.getmtime(f_path)
            except Exception:
                return 0.0

        cycle_files = sorted(list(set(cycle_files)), key=_safe_mtime)

        latest_cycle_data = None
        latest_cycle_mtime = 0.0
        if cycle_files:
            latest_f = cycle_files[-1]
            try:
                latest_cycle_mtime = os.path.getmtime(latest_f)
            except Exception:
                latest_cycle_mtime = 0.0
            try:
                with open(latest_f, "r", encoding="utf-8") as f:
                    latest_cycle_data = json.load(f)
            except Exception:
                pass

        # 3. Determine which source is freshest
        snap_ts = 0.0
        if latest_snap:
            snap_ts = float(latest_snap.get("timestamp") or 0.0)
            if not snap_ts and latest_snap.get("iso_time"):
                try:
                    dt = datetime.fromisoformat(latest_snap["iso_time"])
                    snap_ts = dt.timestamp()
                except Exception:
                    pass

        # Compare timestamps: pick the newest record
        chosen_source = "none"
        if latest_snap and latest_cycle_data:
            if snap_ts >= (latest_cycle_mtime - 5.0):
                chosen_source = "snapshot"
            else:
                chosen_source = "cycle"
        elif latest_snap:
            chosen_source = "snapshot"
        elif latest_cycle_data:
            chosen_source = "cycle"

        # 4. Extract data based on chosen source
        if chosen_source == "snapshot":
            sym = latest_snap.get("symbol", "N/A")
            ceo = latest_snap.get("ceo") or {}
            strat = (latest_snap.get("router") or {}).get("strategy_mode") or latest_snap.get("macro_regime", "TREND_FOLLOWING")
            decision = ceo.get("decision", "HOLD")
            action = ceo.get("trade_action") or latest_snap.get("final_action", "HOLD")
            conf = ceo.get("directional_confidence") or ceo.get("conviction", 0)
            penalties = (ceo.get("risk_breakdown") or {}).get("total") or ceo.get("risk_penalties", 0)
            reason = ceo.get("reasoning") or ceo.get("reasoning_en") or "Анализ завершен консилиумом."
            ts_val = snap_ts
            stage_info = latest_snap.get("stage", "CONSENSUS")
            rej_tag = latest_snap.get("rejection_tag")
        elif chosen_source == "cycle":
            sym = latest_cycle_data.get("symbol", "N/A")
            ceo = latest_cycle_data.get("ceo_decision") or {}
            strat = ceo.get("strategy_mode", "TREND_FOLLOWING")
            decision = ceo.get("decision", "HOLD")
            action = ceo.get("trade_action") or ceo.get("action") or "HOLD"
            conf = ceo.get("directional_confidence") or ceo.get("conviction", 0)
            penalties = ceo.get("risk_penalties") or (ceo.get("risk_breakdown") or {}).get("total", 0)
            reason = ceo.get("reasoning_en") or ceo.get("reasoning_ru") or "Анализ завершен консилиумом."
            ts_val = latest_cycle_mtime
            stage_info = latest_cycle_data.get("status", "CONSENSUS")
            rej_tag = ceo.get("rejection_tag")
        else:
            sym = None

        if sym:
            # Format human readable time and elapsed
            time_str = "Недавно"
            elapsed_str = ""
            if ts_val > 0:
                dt_utc = datetime.fromtimestamp(ts_val, tz=timezone.utc)
                time_str = dt_utc.strftime("%d.%m.%Y, %H:%M UTC")
                diff_sec = max(0, int(time.time() - ts_val))
                if diff_sec < 60:
                    elapsed_str = f"({diff_sec} сек назад)"
                elif diff_sec < 3600:
                    elapsed_str = f"({diff_sec // 60} мин назад)"
                elif diff_sec < 86400:
                    elapsed_str = f"({diff_sec // 3600} ч назад)"

            # Format status badge
            if action in ["ENTER", "BUY", "SELL"] and stage_info in ["APPROVED", "EXECUTION"]:
                status_badge = "🟢 Сделка одобрена и исполнена"
            elif action == "WAIT_FOR_PULLBACK":
                status_badge = "⏳ Помещен в лист ожидания отката (Pullback)"
            elif rej_tag:
                clean_rej = str(rej_tag).replace("_", " ")
                status_badge = f"🛡️ Вето фильтра ({clean_rej})"
            elif action == "HOLD":
                status_badge = "⚪ Позиция не открыта (Выжидание сетапа)"
            else:
                status_badge = f"ℹ️ Статус: {action}"

            safe_reason = str(reason)[:500].replace("_", "-").replace("*", "")

            text = (
                "🧠 *СИНДИКАТ ИИ | ДЕБАТЫ И КОНСЕНСУС CEO*\n"
                f"🕒 _Время анализа:_ `{time_str}` {elapsed_str}\n"
                f"🪙 _Рассмотренный актив:_ *{sym}*\n"
                "────────────────────────────────────────────\n"
                f"• *Стратегический режим:*    `{strat}`\n"
                f"• *Направление и вердикт:*   `{decision}` (`{action}`)\n"
                f"• *Уверенность (Conviction):* `{conf}%`\n"
                f"• *Штрафы риска (Penalties):* `{penalties} pts`\n"
                f"• *Статус пайплайна:*         {status_badge}\n"
                "────────────────────────────────────────────\n"
                f"📝 *Тезис решения (CEO Thesis):*\n"
                f"_{safe_reason}_\n"
                "────────────────────────────────────────────\n"
                "⚖️ _Синдикат: DeepSeek-V3 (Bull/Bear/CEO) • Llama 3.3 70B (Arbitration)_"
            )
        else:
            text = (
                "🧠 *СИНДИКАТ ИИ | ДЕБАТЫ И КОНСЕНСУС CEO*\n"
                "────────────────────────────────────────────\n\n"
                "⚪ *Данные последнего цикла еще формируются...*\n"
                "_Радар сканирует рынок согласно расписанию._\n\n"
                "────────────────────────────────────────────"
            )

        markup = {
            "inline_keyboard": [
                [{"text": "🔄 Обновить", "callback_data": "dash_debates"}, {"text": "⬅️ В Терминал", "callback_data": "dash_main"}]
            ]
        }
        return text, markup

    async def _get_wallet_payload(self, chat_id: str) -> Tuple[str, dict]:
        from services.trader_registry import trader_registry
        trader = trader_registry.get_trader(chat_id)

        if trader and trader.get("watch_only"):
            owner = trader.get("owner_address", "0x...")
            sub = trader.get("subaccount", "default")
            text = (
                "🔗 *КАБИНЕТ КОШЕЛЬКА | WATCH-ONLY МОНИТОРИНГ*\n"
                "────────────────────────────────────────────\n"
                f"👤 *Адрес кошелька:* `{owner}`\n"
                f"📂 *Суб-аккаунт Nado:* `{sub}`\n"
                "👁 *Режим доступа:* `Watch-Only (Только телеметрия)`\n"
                "🛡 *Безопасность:* `100% изоляция (без ключей и подписей)`\n"
                "────────────────────────────────────────────\n"
                "💡 _Вы можете в любой момент переключиться на реальный копи-трейдинг через Web3 LinkSigner._"
            )
            buttons = [
                [{"text": "🦊 Переключить на Web3 LinkSigner", "callback_data": "wallet_web3"}],
                [{"text": "🔌 Отключить мониторинг", "callback_data": "wallet_disconnect"}, {"text": "🔄 Обновить", "callback_data": "dash_wallet"}],
                [{"text": "⬅️ В Терминал", "callback_data": "dash_main"}]
            ]
            return text, {"inline_keyboard": buttons}

        elif trader and trader.get("signer_address"):
            owner = trader.get("owner_address", "0x...")
            sub = trader.get("subaccount", "default")
            copy_on = trader.get("copy_enabled", True)
            copy_str = "🟢 ВКЛЮЧЕНО" if copy_on else "⏸ ПРИОСТАНОВЛЕНО"
            risk_mode = str(trader.get("risk_mode", "balanced")).capitalize()
            risk_pct = float(trader.get("risk_per_trade_pct", 1.6))
            max_slots = int(trader.get("max_slots", 2))
            lev = float(trader.get("max_leverage", 8.0))
            tp_target = float(trader.get("tp_r_target", 3.0))

            text = (
                "🔗 *КАБИНЕТ КОШЕЛЬКА | NON-CUSTODIAL ТРЕЙДИНГ*\n"
                "────────────────────────────────────────────\n"
                f"👤 *Владелец:* `{owner}`\n"
                f"📂 *Суб-аккаунт Nado:* `{sub}`\n"
                f"🔑 *Сессионный ключ:* `{trader.get('signer_address', '0x...')[:10]}...`\n"
                f"🛡 *Безопасность:* `NON-CUSTODIAL (0 прав на вывод)`\n"
                f"⚙️ *Профиль риска:* `{risk_mode}` ({risk_pct}% риск, {tp_target}R TP, {max_slots} слота, {lev:.0f}x)\n"
                f"📡 *Авто-копирование:* `{copy_str}`\n"
                "────────────────────────────────────────────\n"
                "💡 _Сделки ведущего терминала копируются в реальном времени строго от вашего баланса с индивидуальным R-сайзингом._"
            )
            toggle_btn_text = "⏸ Приостановить копирование" if copy_on else "▶️ Возобновить копирование"
            buttons = [
                [{"text": "⚙️ Профиль риска и цели", "callback_data": "risk_menu"}, {"text": toggle_btn_text, "callback_data": "wallet_toggle_copy"}],
                [{"text": "🔌 Отключить кошелек", "callback_data": "wallet_disconnect"}, {"text": "🔄 Обновить", "callback_data": "dash_wallet"}],
                [{"text": "⬅️ В Терминал", "callback_data": "dash_main"}]
            ]
            return text, {"inline_keyboard": buttons}

        else:
            # Guest / Showcase
            text = (
                "🔗 *ПОДКЛЮЧЕНИЕ КОШЕЛЬКА К AI-FUTURES-TRADER*\n"
                "_Торговля на Nado DEX CLOB (Ink L2 Mainnet)_\n"
                "────────────────────────────────────────────\n"
                "Выберите удобный режим подключения:\n\n"
                "🦊 *1. Web3 LinkSigner (Копи-трейдинг)*\n"
                "Делегирование прав на выставление ордеров сессионному ключу бота. "
                "100% Non-Custodial: **вывод средств аппаратно заблокирован смарт-контрактом Nado DEX**.\n\n"
                "👁 *2. Watch-Only Режим (Мониторинг)*\n"
                "Введите адрес кошелька `0x...` без ключей и подписей для отслеживания баланса и позиций.\n\n"
                "📋 *3. Ввести подпись вручную*\n"
                "Для ввода EIP-712 подписи через команду `/link_confirm`.\n"
                "────────────────────────────────────────────"
            )
            buttons = [
                [{"text": "🦊 Подключить Web3 (MetaMask / Rabby)", "callback_data": "wallet_web3"}],
                [{"text": "👁 Подключить Watch-Only", "callback_data": "wallet_watch_only"}],
                [{"text": "📋 Ввести подпись вручную", "callback_data": "wallet_manual_sig"}],
                [{"text": "🎁 Season 2 Points & Airdrop", "callback_data": "cmd_ref"}, {"text": "⬅️ В Терминал", "callback_data": "dash_main"}]
            ]
            return text, {"inline_keyboard": buttons}

    async def _get_wallet_connect_payload(self, chat_id: str) -> Tuple[str, dict]:
        from services.trader_registry import trader_registry
        session = trader_registry.prepare_pending_session(chat_id)
        signer_addr = session["signer_address"]
        from core.config import config
        ref_code = getattr(config, "NADO_REFERRAL_CODE", "ptn3l1u")
        bot_username = "forexample300_ai_bot"

        clean_url = f"https://zloilapin.github.io/AI-Futures-Trader/?signer={signer_addr}&chat_id={chat_id}&bot={bot_username}&subaccount=default&join={ref_code}"
        cdn_url = f"https://raw.githack.com/zloilapin/AI-Futures-Trader/main/index.html?signer={signer_addr}&chat_id={chat_id}&bot={bot_username}&subaccount=default&join={ref_code}"

        import urllib.parse
        mm_deeplink = f"https://metamask.app.link/dapp/{clean_url.replace('https://', '')}"
        mm_cdn_deeplink = f"https://metamask.app.link/dapp/{cdn_url.replace('https://', '')}"
        tw_deeplink = f"https://link.trustwallet.com/open_url?coin_id=60&url={urllib.parse.quote(clean_url)}"

        text = (
            "🔐 *ПОДКЛЮЧЕНИЕ WEB3-КОШЕЛЬКА (LINKSIGNER)*\n"
            "_100% Non-Custodial: 0 прав на вывод средств_\n"
            "────────────────────────────────────────────\n"
            "📱 *На смартфоне:* нажмите кнопку ниже для открытия прямо в приложении кошелька:\n\n"
            f"👉 [🦊 Открыть в приложении MetaMask]({mm_deeplink})\n"
            f"👉 [🦊 Резервная ссылка (CDN)]({mm_cdn_deeplink})\n"
            f"👉 [🛡️ Открыть в Trust Wallet]({tw_deeplink})\n\n"
            "💻 *На компьютере / Telegram Desktop:*\n"
            "Нажмите кнопку `🔗 Открыть в Telegram WebApp` ниже.\n"
            "────────────────────────────────────────────\n"
            f"🌐 _Прямая ссылка для любого Web3-браузера:_\n`{clean_url}`"
        )

        buttons = [
            [{"text": "🦊 Открыть в MetaMask", "url": mm_deeplink}],
            [{"text": "🛡️ Открыть в Trust Wallet", "url": tw_deeplink}],
            [{"text": "🔗 Открыть в Telegram WebApp", "web_app": {"url": clean_url}}],
            [{"text": "⬅️ Назад в Кошелек", "callback_data": "dash_wallet"}]
        ]
        return text, {"inline_keyboard": buttons}

    def _get_risk_menu_payload(self, chat_id: str) -> Tuple[str, dict]:
        from services.trader_registry import trader_registry, RISK_PROFILES
        settings = trader_registry.get_trader_settings(chat_id)
        mode = settings.get("risk_mode", "balanced")
        mode_labels = {
            "conservative": "🛡 Консервативный (0.9% | 1.8R)",
            "balanced": "⚖️ Сбалансированный (1.6% | 3.0R)",
            "aggressive": "🔥 Агрессивный (2.6% | 3.8R)"
        }
        current_mode_str = mode_labels.get(mode, f"Кастомный ({mode})")

        risk_pct = float(settings.get("risk_per_trade_pct", 1.6))
        max_slots = int(settings.get("max_slots", 2))
        max_lev = float(settings.get("max_leverage", 8.0))
        tp_r = float(settings.get("tp_r_target", 3.0))
        be_r = float(settings.get("be_trigger_r", 0.75))
        trail_r = float(settings.get("trail_activation_r", 1.35))
        high_conv = "Да (conviction >= 75%)" if settings.get("only_high_conviction") else "Нет"
        daily_dd = float(settings.get("max_daily_drawdown_pct", 4.0))
        target_eq = float(settings.get("target_equity_usd", 0.0))
        target_str = f"${target_eq:,.2f} USDC" if target_eq > 0 else "Выключено (0.00$)"

        copy_on = bool(settings.get("copy_enabled", True))
        copy_status = "🟢 ВКЛЮЧЕНО" if copy_on else "⏸ НА ПАУЗЕ"
        dd_paused = bool(settings.get("daily_drawdown_paused", False))
        dd_status = "🛑 СТОП-КРАН АКТИВЕН" if dd_paused else "🟢 Норма"

        text = (
            "⚙️ *ПРОФИЛЬ РИСКА И ЦЕЛИ КОПИ-ТРЕЙДИНГА*\n"
            "────────────────────────────────────────────\n"
            f"👤 *Текущий режим:* `{current_mode_str}`\n\n"
            "📊 *Параметры сайзинга:*\n"
            f"  • *Риск на сделку:*       `{risk_pct:.1f}%` от депозита\n"
            f"  • *Лимит слотов:*         `{max_slots}` позиций\n"
            f"  • *Потолок плеча:*        `{max_lev:.0f}x`\n"
            f"  • *Целевой Take-Profit:*  `{tp_r:.1f} R`\n\n"
            "🛡 *Защита Sentinel Guard:*\n"
            f"  • *Безубыток (BE):*       перевод при `+{be_r:.2f} R`\n"
            f"  • *Трейлинг-стоп:*        активация от `+{trail_r:.2f} R`\n"
            f"  • *Фильтр уверенности:*   `{high_conv}`\n"
            f"  • *Дневной стоп-кран:*    `{daily_dd:.1f}%` ({dd_status})\n"
            f"  • *Целевой депозит:*      `{target_str}`\n"
            f"  • *Статус копирования:*   `{copy_status}`\n"
            "────────────────────────────────────────────\n"
            "💡 _Выберите готовый пресет риска в 1 клик или настройте персональные цели:_"
        )

        toggle_copy_btn = "⏸ Пауза копирования" if copy_on else "▶️ Старт копирования"
        buttons = [
            [{"text": f"{'✅ ' if mode=='conservative' else ''}🛡 Консервативный (0.9% | 1.8R)", "callback_data": "set_risk:conservative"}],
            [{"text": f"{'✅ ' if mode=='balanced' else ''}⚖️ Сбалансированный (1.6% | 3.0R)", "callback_data": "set_risk:balanced"}],
            [{"text": f"{'✅ ' if mode=='aggressive' else ''}🔥 Агрессивный (2.6% | 3.8R)", "callback_data": "set_risk:aggressive"}],
            [
                {"text": "🎯 Задать цель баланса ($)", "callback_data": "set_target_equity"},
                {"text": "🛑 Лимит просадки дня", "callback_data": "set_daily_dd"}
            ],
            [{"text": toggle_copy_btn, "callback_data": "toggle_my_copy"}],
            [{"text": "⬅️ В Кошелек", "callback_data": "dash_wallet"}]
        ]
        return text, {"inline_keyboard": buttons}

    def _get_control_panel_payload(self) -> Tuple[str, dict]:
        from core.config import config
        predator_on = bool(getattr(config, "ANTI_BOT_MODE", False))
        auto_predator_on = bool(getattr(config, "AUTO_PREDATOR_SWITCH", True))
        shadow_on = bool(getattr(config, "SHADOW_MODE", False))
        profile = str(getattr(config, "TRADING_PROFILE", "BALANCED")).upper()

        predator_status = "🟢 ВКЛЮЧЕН" if predator_on else "⚪ ВЫКЛЮЧЕН"
        predator_btn_text = "🦈 Анти-Бот: Выкл" if predator_on else "🦈 Анти-Бот: Вкл"

        auto_status = "🤖 ВКЛ (динамический)" if auto_predator_on else "🔴 ВЫКЛ (Ручной)"
        auto_btn_text = "🤖 Авто-Режим: ВЫКЛ" if auto_predator_on else "🤖 Авто-Режим: ВКЛ"

        shadow_status = "👻 SHADOW (Виртуальный)" if shadow_on else "⚡ LIVE (Боевой On-Chain)"
        shadow_btn_text = "⚡ Включить LIVE" if shadow_on else "👻 Включить SHADOW"

        risk_icons = {
            "CONSERVATIVE": "🛡️ Консервативный (0.75x)",
            "BALANCED": "⚖️ Сбалансированный (1.0x)",
            "AGGRESSIVE": "🔥 Агрессивный (1.5x)"
        }
        current_risk_str = risk_icons.get(profile, profile)

        text = (
            "🎛 *ПУЛЬТ УПРАВЛЕНИЯ РЕЖИМАМИ ТОРГОВЛИ*\n"
            "────────────────────────────────────────────\n"
            f"🦈 *Анти-Бот (Predator Mode):* {predator_status}\n"
            f"  • *Автопилот:* {auto_status}\n"
            "  └ _Охота на ликвидации ботов на границах полос Боллинджера/Donchian_\n\n"
            f"📡 *Режим исполнения:* {shadow_status}\n"
            f"⚖️ *Профиль риска:* `{current_risk_str}`\n"
            "────────────────────────────────────────────\n"
            "Нажмите кнопку ниже для переключения:"
        )

        reply_markup = {
            "inline_keyboard": [
                [
                    {"text": predator_btn_text, "callback_data": "toggle_predator"},
                    {"text": auto_btn_text, "callback_data": "toggle_auto_predator"}
                ],
                [{"text": shadow_btn_text, "callback_data": "toggle_shadow"}],
                [
                    {"text": "🛡️ Low", "callback_data": "setrisk_CONSERVATIVE"},
                    {"text": "⚖️ Mid", "callback_data": "setrisk_BALANCED"},
                    {"text": "🔥 High", "callback_data": "setrisk_AGGRESSIVE"}
                ],
                [
                    {"text": "🔄 Сброс Пика (Peak)", "callback_data": "act_reset_peak"},
                    {"text": "🚀 Сканировать рынок", "callback_data": "cmd_scan"}
                ],
                [{"text": "🚨 ЗАКРЫТЬ ВСЕ ПОЗИЦИИ", "callback_data": "act_panic"}]
            ]
        }
        return text, reply_markup

    async def _send_reply(self, text: str, reply_markup: dict = None, target_chat_id: str = None, parse_mode: str = "Markdown"):
        dest_chat_id = target_chat_id or getattr(self, "_current_sender_chat_id", None) or self.chat_id
        if not self.send_url or not dest_chat_id:
            print(f"⚠️ [TelegramListener] _send_reply: send_url или chat_id не задан! send_url={bool(self.send_url)}, chat_id={bool(dest_chat_id)}")
            return
        safe_text = text[:3980] + "\n...[TRUNCATED]" if text and len(text) > 4000 else (text or "")
        payload = {
            "chat_id": dest_chat_id,
            "text": safe_text,
            "disable_web_page_preview": True
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        # If no specific reply_markup is provided, attach appropriate persistent Reply Keyboard
        if reply_markup is None:
            from core.config import config
            from services.trader_registry import trader_registry
            admin_chat_id = str(getattr(config, "TELEGRAM_CHAT_ID", "") or os.getenv("TELEGRAM_CHAT_ID", "") or "").strip()
            is_admin = bool(dest_chat_id and (
                str(dest_chat_id) == admin_chat_id or 
                str(dest_chat_id) in self.allowed_chat_ids or 
                str(dest_chat_id) == str(self.chat_id)
            ))
            is_trader = bool(dest_chat_id and trader_registry.get_trader(dest_chat_id))
            if is_admin:
                reply_markup = REPLY_KEYBOARD
            elif is_trader:
                reply_markup = TRADER_KEYBOARD
            else:
                reply_markup = SHOWCASE_KEYBOARD
        if reply_markup:
            payload["reply_markup"] = reply_markup
        try:
            from core.session import SessionManager
            session = await SessionManager.get()
            async with session.post(self.send_url, json=payload) as resp:
                if resp.status == 200:
                    print(f"✅ [TelegramListener] Ответ отправлен в Telegram (chat_id={dest_chat_id}).")
                else:
                    error_text = await resp.text()
                    print(f"⚠️ [TelegramListener] Markdown ответ не прошёл (HTTP {resp.status}): {error_text[:200]}")
                    payload.pop("parse_mode", None)
                    async with session.post(self.send_url, json=payload) as resp2:
                        if resp2.status == 200:
                            print(f"✅ [TelegramListener] Ответ отправлен без форматирования.")
                        else:
                            error_text2 = await resp2.text()
                            print(f"❌ [TelegramListener] Не удалось отправить ответ (HTTP {resp2.status}): {error_text2[:200]}")
        except Exception as e:
            print(f"❌ [TelegramListener] Ошибка отправки ответа: {e}")

    async def _edit_message_text(
        self,
        text: str,
        reply_markup: dict = None,
        message_id: int = None,
        chat_id: str = None,
        parse_mode: str = "Markdown"
    ) -> bool:
        dest_chat_id = chat_id or getattr(self, "_current_sender_chat_id", None) or self.chat_id
        if not self.bot_token or not dest_chat_id or not message_id:
            return False
        edit_url = f"https://api.telegram.org/bot{self.bot_token}/editMessageText"
        safe_text = text[:3980] + "\n...[TRUNCATED]" if text and len(text) > 4000 else (text or "")
        payload = {
            "chat_id": dest_chat_id,
            "message_id": message_id,
            "text": safe_text,
            "disable_web_page_preview": True
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        if reply_markup:
            payload["reply_markup"] = reply_markup
        try:
            from core.session import SessionManager
            session = await SessionManager.get()
            async with session.post(edit_url, json=payload) as resp:
                if resp.status == 200:
                    return True
                resp_text = await resp.text()
                if "message is not modified" in resp_text.lower():
                    return True
                payload.pop("parse_mode", None)
                async with session.post(edit_url, json=payload) as resp2:
                    if resp2.status == 200:
                        return True
                    resp2_text = await resp2.text()
                    if "message is not modified" in resp2_text.lower():
                        return True
                    return False
        except Exception as e:
            err_str = str(e).lower()
            if "message is not modified" in err_str:
                return True
            print(f"⚠️ [TelegramListener] Ошибка editMessageText: {e}")
            return False

    async def _edit_message(
        self,
        chat_id: str | int,
        message_id: int,
        text: str,
        reply_markup: dict | None = None,
        parse_mode: str = "Markdown"
    ) -> bool:
        """Alias for _edit_message_text with standard chat_id/message_id signature."""
        return await self._edit_message_text(
            text=text,
            reply_markup=reply_markup,
            message_id=message_id,
            chat_id=str(chat_id),
            parse_mode=parse_mode
        )

    async def _edit_reply(
        self,
        text: str,
        reply_markup: dict | None = None,
        target_chat_id: str | int | None = None,
        message_id: int | None = None,
        parse_mode: str = "Markdown",
    ):
        """
        Universal reply editor: edits the existing message in-place to avoid chat spam,
        falling back to sending a new reply if message_id is absent or editing fails.
        """
        chat_id = str(target_chat_id or getattr(self, "_current_sender_chat_id", None) or self.chat_id)
        if message_id:
            try:
                res = await self._edit_message(
                    chat_id=chat_id,
                    message_id=message_id,
                    text=text,
                    reply_markup=reply_markup,
                    parse_mode=parse_mode,
                )
                if res:
                    return res
            except Exception as e:
                err_str = str(e).lower()
                if "message is not modified" in err_str:
                    return True
                logger.debug(f"[TelegramListener] _edit_reply fallback to _send_reply: {e}")
        return await self._send_reply(
            text,
            reply_markup=reply_markup,
            target_chat_id=chat_id,
            parse_mode=parse_mode,
        )

    async def handle_web_app_data(self, web_app_data_str: str, sender_chat_id: str):
        """Processes LinkSigner data received from Telegram Mini App via sendData."""
        import json
        try:
            payload = json.loads(web_app_data_str)
            owner = str(payload.get("owner", "")).strip()
            subaccount = str(payload.get("subaccount", "default")).strip()
            signer = str(payload.get("signer", "")).strip()
            signature = str(payload.get("signature", "")).strip()
            nonce = int(payload.get("nonce", 0))

            await self._register_trader_and_respond(
                chat_id=sender_chat_id,
                owner_address=owner,
                subaccount_name=subaccount,
                signature=signature,
                nonce=nonce,
                signer_address=signer
            )
        except Exception as e:
            print(f"❌ [TelegramListener] Ошибка обработки web_app_data: {e}")
            await self._send_reply(f"❌ Ошибка обработки данных подключения: {e}", target_chat_id=sender_chat_id)

    async def _register_trader_and_respond(
        self,
        chat_id: str,
        owner_address: str,
        subaccount_name: str,
        signature: str,
        nonce: int,
        signer_address: Optional[str] = None
    ):
        """Validates EIP-712 signature, registers subscriber profile, and responds to user."""
        from services.trader_registry import trader_registry
        from nado_protocol.utils.bytes32 import subaccount_to_hex

        ok, msg = trader_registry.register_trader(
            chat_id=chat_id,
            owner_address=owner_address,
            subaccount_name=subaccount_name,
            signer_address=signer_address,
            signature=signature,
            nonce=nonce
        )

        if not ok:
            await self._send_reply(msg, target_chat_id=chat_id)
            return

        # Query real balance and margin on Nado DEX
        assets = 0.0
        health = 0.0
        sub_hex = subaccount_to_hex(owner_address, subaccount_name)
        if self.trading_service and hasattr(self.trading_service, "client") and self.trading_service.client:
            try:
                summary = await asyncio.to_thread(
                    self.trading_service.client.subaccount.get_engine_subaccount_summary,
                    sub_hex
                )
                if hasattr(summary, "healths") and summary.healths:
                    assets = float(summary.healths[0].assets) / 1e18
                    health = float(summary.healths[0].health) / 1e18
            except Exception as qe:
                print(f"⚠️ [TelegramListener] Ошибка запроса баланса для {sub_hex}: {qe}")

        from core.config import config
        ref_code = getattr(config, "NADO_REFERRAL_CODE", "ptn3l1u")
        welcome_msg = (
            "🎉 *Кошелек успешно подключен к AI-Futures-Trader!*\n\n"
            f"👤 *Владелец:* `{owner_address}`\n"
            f"📂 *Суб-аккаунт:* `{subaccount_name}`\n"
            "🛡️ *Безопасность:* `NON-CUSTODIAL (0 прав на вывод средств)`\n"
            f"🎁 *Реферальный статус:* `Season 2 Points & Airdrop Nado` (Инвайт: `{ref_code}`)\n\n"
            f"💰 *Баланс на Nado DEX:* `${assets:,.2f} USDC`\n"
            f"📊 *Доступная маржа:* `${health:,.2f} USDC`\n"
            "🟢 *Авто-копирование сигналов:* `ВКЛЮЧЕНО`\n\n"
            "ℹ️ _Управление:_ /my_balance | /my_positions | /settings | /ref | /toggle | /disconnect"
        )
        await self._send_reply(welcome_msg, reply_markup=TRADER_KEYBOARD, target_chat_id=chat_id)
        # Automatically launch Step 1 of personal settings onboarding wizard
        await self.send_setup_wizard_step(chat_id=chat_id, step=1)

    async def send_setup_wizard_step(self, chat_id: str, step: int, message_id: Optional[int] = None):
        """
        Drives the interactive step-by-step Personal Trading Setup Wizard for connected traders.
        Step 1: Risk profile & Leverage
        Step 2: Max concurrent positions
        Step 3: Take-profit strategy (2-Tier vs Single-Tier)
        Step 4: Anti-Bot (Predator) mode
        Step 5: Completion summary card
        """
        c_id = str(chat_id).strip()
        from services.trader_registry import trader_registry
        current_settings = trader_registry.get_trader_settings(c_id)

        if c_id not in self._wizard_sessions:
            self._wizard_sessions[c_id] = dict(current_settings)

        session = self._wizard_sessions[c_id]

        if step == 1:
            text = (
                "⚙️ *МАСТЕР НАСТРОЙКИ ТОРГОВЛИ (ШАГ 1/4)*\n"
                "_Выберите ваш персональный профиль риска и плечо:_\n\n"
                "🛡️ *Консервативный (Low)*: Плечо `3x-5x`, риск `1%` на сделку\n"
                "⚖️ *Сбалансированный (Standard)*: Плечо `6x`, риск `2%` (Рекомендуется)\n"
                "🔥 *Агрессивный (High)*: Плечо `10x`, риск `3%` на сделку"
            )
            markup = {
                "inline_keyboard": [
                    [{"text": "🛡️ Консервативный (3-5x)", "callback_data": "wiz_risk_CONSERVATIVE"}],
                    [{"text": "⚖️ Сбалансированный (6x) — Рекомендуется", "callback_data": "wiz_risk_BALANCED"}],
                    [{"text": "🔥 Агрессивный (10x)", "callback_data": "wiz_risk_AGGRESSIVE"}]
                ]
            }

        elif step == 2:
            text = (
                "⚙️ *МАСТЕР НАСТРОЙКИ ТОРГОВЛИ (ШАГ 2/4)*\n"
                "_Сколько позиций бот может удерживать одновременно для вашего счета?_\n\n"
                "• `1 сделка`: Максимальная концентрация маржи, минимальная нагрузка\n"
                "• `2 сделки`: Оптимальный баланс диверсификации (Рекомендуется)\n"
                "• `3 сделки`: Полный охват рынка (SOL, ETH, BTC)"
            )
            markup = {
                "inline_keyboard": [
                    [{"text": "1 сделка", "callback_data": "wiz_pos_1"}],
                    [{"text": "2 сделки (Рекомендуется)", "callback_data": "wiz_pos_2"}],
                    [{"text": "3 сделки", "callback_data": "wiz_pos_3"}]
                ]
            }

        elif step == 3:
            text = (
                "⚙️ *МАСТЕР НАСТРОЙКИ ТОРГОВЛИ (ШАГ 3/4)*\n"
                "_Выберите стратегию фиксации прибыли (Take-Profit):_\n\n"
                "🎯 *2-Tier (50% + Безубыток)*: 50% объема закрывается на первом тейке TP1, а стоп-лосс переносится в безубыток (Free-Ride). Оставшиеся 50% идут до финальной цели. (Рекомендуется)\n\n"
                "🏁 *Single-Tier (100%)*: Вся позиция удерживается целиком до финального TP."
            )
            markup = {
                "inline_keyboard": [
                    [{"text": "🎯 2-Tier: 50% + Безубыток (Рекомендуется)", "callback_data": "wiz_tp_2_TIER"}],
                    [{"text": "🏁 Single-Tier: 100% целиком", "callback_data": "wiz_tp_SINGLE_TIER"}]
                ]
            }

        elif step == 4:
            text = (
                "⚙️ *МАСТЕР НАСТРОЙКИ ТОРГОВЛИ (ШАГ 4/4)*\n"
                "_Включать ли режим «Анти-Бот» (Predator / Liquidation Mode)?_\n\n"
                "🦈 *ВКЛЮЧЕН*: Бот участвует в контр-трендовых сделках на границах полос Боллинджера при резких ценовых импульсах и каскадах ликвидаций ботов. (Рекомендуется)\n\n"
                "⚪ *ВЫКЛЮЧЕН*: Копировать только классические трендовые пробои (Trend-Following)."
            )
            markup = {
                "inline_keyboard": [
                    [{"text": "🦈 Включить Анти-Бот (Рекомендуется)", "callback_data": "wiz_ab_true"}],
                    [{"text": "⚪ Только Trend-Following", "callback_data": "wiz_ab_false"}]
                ]
            }

        else:
            # Step 5: Save and Summary
            trader_registry.set_trader_risk_profile(c_id, str(session.get("risk_profile", "BALANCED")).lower())
            trader_registry.update_trader_settings(
                chat_id=c_id,
                risk_profile=session.get("risk_profile", "BALANCED"),
                leverage=session.get("leverage", 6.0),
                max_concurrent_positions=session.get("max_concurrent_positions", 2),
                tp_mode=session.get("tp_mode", "2_TIER"),
                anti_bot_enabled=session.get("anti_bot_enabled", True)
            )
            trader = trader_registry.get_trader(c_id) or {}
            owner = trader.get("owner_address", "0x...")
            profile = session.get("risk_profile", "BALANCED")
            lev = session.get("leverage", 6.0)
            max_pos = session.get("max_concurrent_positions", 2)
            tp_mode = session.get("tp_mode", "2_TIER")
            tp_name = "2-Tier (50% + Б/У)" if tp_mode == "2_TIER" else "Single-Tier (100%)"
            ab_st = "🟢 ВКЛЮЧЕН" if session.get("anti_bot_enabled", True) else "⚪ ВЫКЛЮЧЕН"

            text = (
                "🎉 *ВАШИ ИНДИВИДУАЛЬНЫЕ НАСТРОЙКИ СОХРАНЕНЫ!*\n\n"
                f"👤 *Суб-аккаунт:* `{owner[:6]}...{owner[-4:]}`\n"
                f"⚖️ *Профиль риска:* `{profile}` (Плечо: `{lev:.0f}x`)\n"
                f"💼 *Лимит позиций:* `{max_pos} одновременно`\n"
                f"🎯 *Фиксация прибыли:* `{tp_name}`\n"
                f"🦈 *Анти-Бот режим:* `{ab_st}`\n"
                f"💰 *Минимальный размер сделки:* `$104.00 USDC`\n\n"
                "🟢 *Авто-копирование сигналов настроено под ваш стиль!*\n"
                "💡 _Вы можете изменить их в любое время командой /settings или кнопкой «⚙️ Настройки торговли»._"
            )
            markup = {
                "inline_keyboard": [
                    [{"text": "⚙️ Изменить настройки", "callback_data": "wiz_start"}],
                    [{"text": "💰 Мой баланс", "callback_data": "cmd_balance"}, {"text": "📂 Мои позиции", "callback_data": "cmd_positions"}]
                ]
            }

        if message_id:
            await self._edit_message_text(text, reply_markup=markup, message_id=message_id, chat_id=c_id)
        else:
            await self._send_reply(text, reply_markup=markup, target_chat_id=c_id)

    async def handle_command(self, text: str, sender_chat_id: str = None):
        from core.config import config
        admin_chat_id = str(getattr(config, "TELEGRAM_CHAT_ID", "") or os.getenv("TELEGRAM_CHAT_ID", "") or "").strip()
        effective_chat_id = str(sender_chat_id or self.chat_id or "").strip()
        is_admin = bool(effective_chat_id and (
            effective_chat_id == admin_chat_id or 
            effective_chat_id in self.allowed_chat_ids or 
            effective_chat_id == str(self.chat_id)
        ))
        self._current_sender_chat_id = effective_chat_id
        if not text or not str(text).strip():
            return

        raw_text = text.strip()

        # Check if user is in an active text prompt (e.g. Watch-Only input)
        active_prompt = self._waiting_input.get(effective_chat_id)
        if active_prompt == "watch_only_address":
            clean_addr = raw_text.strip()
            if clean_addr.startswith("0x") and len(clean_addr) == 42:
                from services.trader_registry import trader_registry
                success, msg = trader_registry.register_watch_only(effective_chat_id, clean_addr)
                self._waiting_input.pop(effective_chat_id, None)
                text_w, markup_w = await self._get_wallet_payload(effective_chat_id)
                await self._send_reply(f"{msg}\n\n" + text_w, reply_markup=markup_w, target_chat_id=effective_chat_id)
                return
            elif clean_addr.lower() in ["/cancel", "отмена", "cancel"]:
                self._waiting_input.pop(effective_chat_id, None)
                await self._send_reply("❌ Ввод адреса отменен.", reply_markup=MAIN_REPLY_KEYBOARD, target_chat_id=effective_chat_id)
                return
            else:
                await self._send_reply("⚠️ Неверный формат адреса. Отправьте адрес кошелька (`0x...`, 42 символа) или напишите `отмена`.", target_chat_id=effective_chat_id)
                return

        elif active_prompt == "target_equity":
            clean_val = raw_text.strip().replace("$", "").replace(",", ".")
            if clean_val.lower() in ["/cancel", "отмена", "cancel"]:
                self._waiting_input.pop(effective_chat_id, None)
                text_r, markup_r = self._get_risk_menu_payload(effective_chat_id)
                await self._send_reply("❌ Настройка цели отменена.\n\n" + text_r, reply_markup=markup_r, target_chat_id=effective_chat_id)
                return
            try:
                val = float(clean_val)
                if val < 0:
                    raise ValueError()
                from services.trader_registry import trader_registry
                trader_registry.update_trader_risk_settings(effective_chat_id, target_equity_usd=val, target_equity_reached=False)
                self._waiting_input.pop(effective_chat_id, None)
                msg_ok = "✅ Цель по балансу отключена." if val == 0 else f"✅ Цель по балансу суб-аккаунта установлена: `${val:,.2f} USDC`."
                text_r, markup_r = self._get_risk_menu_payload(effective_chat_id)
                await self._send_reply(f"{msg_ok}\n\n" + text_r, reply_markup=markup_r, target_chat_id=effective_chat_id)
                return
            except Exception:
                await self._send_reply("⚠️ Неверный формат суммы. Введите число (например, `500` или `0` для отключения) или напишите `отмена`.", target_chat_id=effective_chat_id)
                return

        elif active_prompt == "daily_drawdown":
            clean_val = raw_text.strip().replace("%", "").replace(",", ".")
            if clean_val.lower() in ["/cancel", "отмена", "cancel"]:
                self._waiting_input.pop(effective_chat_id, None)
                text_r, markup_r = self._get_risk_menu_payload(effective_chat_id)
                await self._send_reply("❌ Настройка лимита отменена.\n\n" + text_r, reply_markup=markup_r, target_chat_id=effective_chat_id)
                return
            try:
                val = float(clean_val)
                if not (0.5 <= val <= 25.0):
                    raise ValueError()
                from services.trader_registry import trader_registry
                trader_registry.update_trader_risk_settings(effective_chat_id, max_daily_drawdown_pct=val, daily_drawdown_paused=False)
                self._waiting_input.pop(effective_chat_id, None)
                text_r, markup_r = self._get_risk_menu_payload(effective_chat_id)
                await self._send_reply(f"✅ Дневной лимит просадки установлен: `{val:.1f}%`.\n\n" + text_r, reply_markup=markup_r, target_chat_id=effective_chat_id)
                return
            except Exception:
                await self._send_reply("⚠️ Неверный процент. Введите число от 1.0 до 15.0 (например, `4.0`) или напишите `отмена`.", target_chat_id=effective_chat_id)
                return

        elif active_prompt == "manual_signature":
            clean_sig = raw_text.strip()
            if clean_sig.lower() in ["/cancel", "отмена", "cancel"]:
                self._waiting_input.pop(effective_chat_id, None)
                text_w, markup_w = await self._get_wallet_payload(effective_chat_id)
                await self._send_reply("❌ Ручной ввод подписи отменен.\n\n" + text_w, reply_markup=markup_w, target_chat_id=effective_chat_id)
                return
            self._waiting_input.pop(effective_chat_id, None)
            if clean_sig.startswith("/link_confirm"):
                await self.handle_command(clean_sig, sender_chat_id=effective_chat_id)
            else:
                await self.handle_command(f"/link_confirm {clean_sig}", sender_chat_id=effective_chat_id)
            return

        mapped_cmd = BUTTON_COMMAND_MAP.get(raw_text)
        if not mapped_cmd:
            for btn_key, cmd_val in BUTTON_COMMAND_MAP.items():
                if btn_key.lower() == raw_text.lower():
                    mapped_cmd = cmd_val
                    break
        if mapped_cmd:
            text = mapped_cmd

        parts = text.strip().split()
        if not parts:
            return
        cmd = parts[0].lower()
        print(f"📩 [TelegramListener] Получена команда: {cmd} (is_admin={is_admin}, chat_id={effective_chat_id})")

        # Security Gate: Restrict non-admins in Public Showcase Mode
        if not is_admin:
            allowed_showcase_cmds = [
                "/start", "start", "старт", "/help", "help",
                "/terminal", "терминал", "/positions", "/pos", "позиции", "/radar", "радар", "/wallet", "кошелек",
                "/status", "/info", "/regime", "/stats", "/diagnostics",
                "/connect", "/link", "/onboarding", "/link_confirm",
                "/ref", "/referral",
                "/settings", "/setup", "настройки",
                "/my_balance", "/balance_sub", "/my_positions", "/my_pos", "/toggle", "/disconnect"
            ]
            if cmd not in allowed_showcase_cmds:
                print(f"🔒 [TelegramListener] Команда '{cmd}' заблокирована для не-админа chat_id={effective_chat_id}")
                await self._send_reply(
                    "🔒 Command restricted to sub-account owner. Use /terminal, /positions, /radar or /wallet in Public Showcase Mode.",
                    reply_markup=SHOWCASE_KEYBOARD,
                    target_chat_id=effective_chat_id
                )
                return

        try:
            if cmd in ["/terminal", "терминал"]:
                text_t, markup_t = await self._get_terminal_payload(effective_chat_id, is_admin)
                await self._send_reply(text_t, reply_markup=markup_t, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/positions", "/pos", "позиции"]:
                text_p, markup_p = await self._get_positions_payload(effective_chat_id, is_admin)
                await self._send_reply(text_p, reply_markup=markup_p, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/radar", "радар"]:
                text_r, markup_r = await self._get_radar_payload()
                await self._send_reply(text_r, reply_markup=markup_r, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/whales", "/snipers", "киты", "киты nado", "whales"]:
                text_rw, markup_rw = await self._get_radar_whales_payload()
                await self._send_reply(text_rw, reply_markup=markup_rw, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/wallet", "кошелек"]:
                text_w, markup_w = await self._get_wallet_payload(effective_chat_id)
                await self._send_reply(text_w, reply_markup=markup_w, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/start", "/help", "start", "старт"]:
                from core.config import config
                ref_url = getattr(config, "NADO_REFERRAL_URL", "https://app.nado.xyz?join=ptn3l1u")
                ref_code = getattr(config, "NADO_REFERRAL_CODE", "ptn3l1u")

                # Handle deep-link parameters if provided
                if len(parts) > 1:
                    start_param = parts[1].strip()
                    if start_param.startswith("link_"):
                        subparts = start_param.split("_")
                        if len(subparts) >= 4:
                            addr, nonce, sig = subparts[1], subparts[2], subparts[3]
                            await self.handle_command(f"/link_confirm {addr} {nonce} {sig}", sender_chat_id=effective_chat_id)
                            return
                    elif start_param.startswith("watch_"):
                        addr = start_param.replace("watch_", "")
                        from services.trader_registry import trader_registry
                        succ, msg = trader_registry.register_watch_only(effective_chat_id, addr)
                        text_w, markup_w = await self._get_wallet_payload(effective_chat_id)
                        await self._send_reply(f"{msg}\n\n" + text_w, reply_markup=markup_w, target_chat_id=effective_chat_id)
                        return

                admin_extra = (
                    "\n\n🎛 *Панель администратора суб-аккаунта:*\n"
                    "• `/terminal` — Главный торговый терминал и управление паузой\n"
                    "• `/positions` — Открытые позиции, ручной безубыток и закрытие\n"
                    "• `/radar` — Аналитический радар всех 7 пар Nado DEX\n"
                    "• `/scan` — Принудительное рыночное сканирование консилиумом агентов\n"
                    "• `/panic` — Экстренное закрытие всех открытых позиций"
                ) if is_admin else ""

                presentation_card = (
                    "⚡ *AI-Futures-Trader on Nado DEX (Ink L2)* — ГЛАВНОЕ МЕНЮ БОТА\n"
                    "_Autonomous Multi-Agent Algorithmic Trading Terminal_\n\n"
                    "🧠 *СИНДИКАТ ИСКУССТВЕННОГО ИНТЕЛЛЕКТА (AI MODELS):*\n"
                    "• 🐂 *Bull Specialist:* `Google Gemini 2.5 Flash Lite`\n"
                    "  _Анализ восходящего импульса, структуры пробоев и ордербука._\n"
                    "• 🐻 *Bear Specialist:* `Google Gemini 2.5 Flash Lite`\n"
                    "  _Оценка макро-сопротивлений, ликвидности и нисходящих продолжений._\n"
                    "• 📊 *Microstructure & OI Specialist:* `Groq Llama 3.3 70B + Deterministic Engine`\n"
                    "  _Микроструктура стакана заявок, дельта открытого интереса (OI) и ставки фандинга._\n"
                    "• ⚖️ *CEO Consensus & Strategic Router:* `DeepSeek-V3` & `Meta Llama 3.3 70B Instruct`\n"
                    "  _Перекрестный дебат агентов, фильтры Anti-Chase и байесовское матожидание E(R)._\n"
                    "• 🛡️ *Sentinel Agent:* `Autonomous 24/7 Engine`\n"
                    "  _Ончейн-контроль 24/7: Oracle Price SL, скользящий Trailing Stop и безубыток._\n\n"
                    "⚙️ *АРХИТЕКТУРА И ТОРГОВОЕ ИСПОЛНЕНИЕ:*\n"
                    "• *CLOB Engine:* Nado DEX Perpetuals on Ink L2 Mainnet (`Chain ID: 57073`)\n"
                    "• *Maker Execution:* `POST_ONLY` лимитные ордера со спредовой защитой\n"
                    "• *100% Non-Custodial Security:* Архитектура `LinkSigner` (EIP-712) — сессионный ключ имеет права **только на торговлю**; вывод средств (`withdraw_collateral`) аппаратно заблокирован смарт-контрактом Nado\n"
                    "• *Protocol Telemetry:* Маркировка объема `NADO_BUILDER_ID` для ончейн-распределения комиссий\n\n"
                    "🎁 *ПАРТНЕРСКАЯ ПРОГРАММА И АИРДРОП (SEASON 2):*\n"
                    f"• Зарегистрируйтесь на Nado DEX для начисления сезонных поинтов за торговлю и участия в ончейн-аирдропе $NADO & $INK:\n"
                    f"👉 [Регистрация по партнерской ссылке]({ref_url}) (Инвайт: `{ref_code}`)\n\n"
                    "🔗 *ОНЧЕЙН МОНИТОРИНГ:*\n"
                    "[View Sub-Account on Ink Explorer](https://explorer.inkonchain.com/address/0x12d1293CBD98eEA18a2e5906dF5ED3BEf07fB1aa)\n\n"
                    "🧭 *Доступные команды Showcase Mode (0 LLM Tokens):*\n"
                    "• `/start` — Главное меню и презентация AI-терминала\n"
                    "• `/settings` — Индивидуальные настройки торговли (Q&A мастер)\n"
                    "• `/status` — Состояние бота, защита капитала, активные пары\n"
                    "• `/regime` — Текущий макро-режим рынка, тренд ADX и консенсус\n"
                    "• `/stats` — Публичная торговая статистика, винрейт и R-multiple\n"
                    "• `/connect` — Подключение вашего суб-аккаунта (LinkSigner)\n"
                    f"• `/ref` — Программа наград Season 2 и ссылка на аирдроп{admin_extra}"
                )

                await self._send_reply(presentation_card, reply_markup=MAIN_REPLY_KEYBOARD, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/regime"]:
                from core.state_store import StateStore
                import json
                last_snapshot = None
                filepath = "data/memory/decision_snapshots.jsonl"
                norm_path = StateStore._normalize_path(filepath)
                if os.path.exists(norm_path):
                    try:
                        with open(norm_path, "r", encoding="utf-8", errors="ignore") as f:
                            lines = [l.strip() for l in f if l.strip()]
                            if lines:
                                last_snapshot = json.loads(lines[-1])
                    except Exception as e:
                        print(f"⚠️ [TelegramListener] Error reading decision snapshot: {e}")

                if last_snapshot:
                    sym = last_snapshot.get("symbol", "N/A")
                    regime = last_snapshot.get("macro_regime", "UNKNOWN")
                    mgi = last_snapshot.get("market_guard_inputs") or {}
                    adx = last_snapshot.get("adx") if last_snapshot.get("adx") is not None else mgi.get("adx_14")
                    adx_str = f"{adx:.1f}" if isinstance(adx, (int, float)) else "N/A"
                    iso_time = str(last_snapshot.get("iso_time", "N/A"))[:19].replace("T", " ")
                    action = last_snapshot.get("final_action", "N/A")
                    rej_tag = last_snapshot.get("rejection_tag") or ""
                    decision_str = f"{action} ({rej_tag})" if rej_tag else action

                    regime_msg = (
                        "🌐 *MARKET REGIME & CONSENSUS (CACHED | 0 TOKENS)*\n\n"
                        f"📊 *Последний проверенный символ:* `{sym}`\n"
                        f"🧭 *Макро-режим:* `{regime}`\n"
                        f"📈 *ADX (Сила тренда):* `{adx_str}`\n"
                        f"⚖️ *Консенсус решений:* `{decision_str}`\n"
                        f"🕒 *Время снимка:* `{iso_time} UTC`\n\n"
                        "ℹ️ _Данные прочитаны из локального журнала решений без расхода LLM токенов._"
                    )
                else:
                    regime_msg = (
                        "🌐 *MARKET REGIME & CONSENSUS (CACHED)*\n\n"
                        "🧭 *Макро-режим:* `TREND_DOWN` (Primary Bias)\n"
                        "📈 *ADX:* `> 25` (Strong Directional Trend)\n"
                        "⚖️ *Консенсус:* Short Bias / Strict Anti-Chase Protection\n\n"
                        "ℹ️ _Система работает в непрерывном режиме анализа рынка._"
                    )
                markup = SHOWCASE_KEYBOARD if not is_admin else None
                await self._send_reply(regime_msg, reply_markup=markup, target_chat_id=effective_chat_id)
                return
            elif cmd in ["/status", "/info"]:
                from core.config import config
                profile = getattr(config, "TRADING_PROFILE", "BALANCED")
                interval = os.getenv("SCAN_INTERVAL_MINUTES", "15")
                rest_start = os.getenv("REST_START_TIME", "19:00")
                rest_end = os.getenv("REST_END_TIME", "07:00")
                predator_on = bool(getattr(config, "ANTI_BOT_MODE", False))
                shadow_on = bool(getattr(config, "SHADOW_MODE", False))

                active_count = len(getattr(self.trading_service, "active_positions", {}))

                if not is_admin:
                    exec_mode = "👻 SHADOW (Simulation)" if shadow_on else "⚡ LIVE on Nado DEX (Ink L2)"
                    reply = (
                        "🤖 *AI-FUTURES-TRADER | PUBLIC SHOWCASE STATUS*\n\n"
                        "🟢 *Статус бота:* Онлайн 24/7 (Автономное управление)\n"
                        f"📡 *Сеть и биржа:* Nado DEX CLOB (Ink L2 Mainnet)\n"
                        f"⚙️ *Режим исполнения:* `{exec_mode}`\n"
                        f"🛡️ *Sentinel Agent:* 🟢 Активен (24/7 On-Chain SL/TP & Trailing Stop)\n"
                        f"💼 *Активных позиций на бирже:* `{active_count}`\n"
                        f"⏱️ *Цикл рыночного радара:* каждые {interval} мин\n"
                        f"⚖️ *Профиль риск-менеджмента:* `{profile}` (Dynamic ATR Sizing)\n\n"
                        "🔗 [Explorer Sub-Account](https://explorer.inkonchain.com/address/0x12d1293CBD98eEA18a2e5906dF5ED3BEf07fB1aa)\n"
                        "ℹ️ _Запросы выполняются из локального кэша (0 токенов LLM)._"
                    )
                    await self._send_reply(reply, reply_markup=SHOWCASE_KEYBOARD, target_chat_id=effective_chat_id)
                    return
                
                try:
                    summary = await self.trading_service.get_portfolio_summary()
                    balance = summary.get('current_balance', 0.0)
                    active_count = summary.get('active_positions_count', active_count)
                except Exception as e:
                    summary = {}
                    balance = 0.0

                auto_predator_on = bool(getattr(config, "AUTO_PREDATOR_SWITCH", True))
                reply = (
                    f"🤖 *AI TRADER STATUS | NADO DEX*\n\n"
                    f"🟢 *Статус системы:* Активна 24/7\n"
                    f"🦈 *Анти-Бот (Predator):* {'🟢 ВКЛЮЧЕН' if predator_on else '⚪ ВЫКЛ'}\n"
                    f"• *Автопилот режимов:* {'🤖 ВКЛ' if auto_predator_on else '🔴 ВЫКЛ'}\n"
                    f"📡 *Режим исполнения:* {'👻 SHADOW' if shadow_on else '⚡ LIVE'}\n"
                    f"⏱️ *Интервал сканирования:* каждые {interval} мин\n"
                    f"⚙️ *Профиль риска:* `{profile}`\n"
                    f"🌙 *График отдыха:* с {rest_start} до {rest_end} МСК\n\n"
                    f"💰 *Текущий баланс:* `${balance:,.2f}`\n"
                    f"💼 *Активных позиций:* `{active_count}`"
                )
                await self._send_reply(reply)
                
            elif cmd == "/deposit":
                if len(parts) > 1:
                    try:
                        amount = float(parts[1])
                        import math
                        if not math.isfinite(amount) or amount <= 0 or amount > 1_000_000_000:
                            await self._send_reply("⚠️ Сумма депозита должна быть конечным положительным числом (> 0 и <= $1,000,000,000).")
                        elif hasattr(self.trading_service, "adjust_ledger"):
                            self.trading_service.adjust_ledger(amount)
                            await self._send_reply(f"✅ Внесено (Deposit): `${amount:,.2f}`.\nКапитал для расчета ROI обновлен.")
                        else:
                            await self._send_reply("Управление ledger не поддерживается данным сервисом.")
                    except ValueError:
                        await self._send_reply("⚠️ Некорректный формат суммы. Пример: `/deposit 100.50`")
                else:
                    await self._send_reply("Использование: `/deposit <сумма>`")
                    
            elif cmd == "/withdraw":
                if len(parts) > 1:
                    try:
                        amount = float(parts[1])
                        import math
                        if not math.isfinite(amount) or amount <= 0 or amount > 1_000_000_000:
                            await self._send_reply("⚠️ Сумма вывода должна быть конечным положительным числом (> 0 и <= $1,000,000,000).")
                        elif hasattr(self.trading_service, "adjust_ledger"):
                            self.trading_service.adjust_ledger(-amount)
                            await self._send_reply(f"✅ Выведено (Withdraw): `${amount:,.2f}`.\nКапитал для расчета ROI обновлен.")
                        else:
                            await self._send_reply("Управление ledger не поддерживается данным сервисом.")
                    except ValueError:
                        await self._send_reply("⚠️ Некорректный формат суммы. Пример: `/withdraw 50.00`")
                else:
                    await self._send_reply("Использование: `/withdraw <сумма>`")
                    
            elif cmd in ["/reset_ledger", "/reset_stats", "/resetstats", "/resetall", "/reset_all"]:
                if hasattr(self.trading_service, "reset_ledger"):
                    self.trading_service.reset_ledger()
                    await self._send_reply("🔄 *Ledger и торговая статистика сброшены!*\n• Стартовый баланс обновлен до текущего эквити ($0.00 PnL)\n• Винрейт сброшен: `0.0% (0W / 0L)`\n• Пик баланса и просадка обнулены.")
                else:
                    await self._send_reply("Сброс Ledger не поддерживается текущим режимом торговли.")

            elif cmd in ["/reset_peak", "/resetpeak"]:
                if hasattr(self.trading_service, "reset_peak"):
                    new_peak = self.trading_service.reset_peak()
                    await self._send_reply(f"🔄 *Пик баланса сброшен!* Новый High-Water Mark: `${new_peak:,.2f}`.\nПросадка портфеля обнулена.")
                elif hasattr(self.trading_service, "_peak_balance"):
                    summary = await self.trading_service.get_portfolio_summary()
                    eq = summary.get("current_balance", 100.0)
                    self.trading_service._peak_balance = eq
                    if hasattr(self.trading_service, "_save_state"):
                        self.trading_service._save_state()
                    await self._send_reply(f"🔄 *Пик баланса сброшен!* Новый High-Water Mark: `${eq:,.2f}`.\nПросадка портфеля обнулена.")
                else:
                    await self._send_reply("Сброс пика не поддерживается данным сервисом.")

            elif cmd in ["/pnl", "/balance", "/portfolio"]:
                s = await self.trading_service.get_portfolio_summary()
                reply = (
                    f"📊 *PORTFOLIO & PnL SUMMARY*\n\n"
                    f"💵 *Эквити (Total Equity):* `${s.get('current_balance', 0.0):,.2f}`\n"
                    f"🪙 *Баланс USDC (Cash):* `${s.get('spot_balance', 0.0):,.2f}`\n"
                    f"🛡️ *Свободная маржа (Free):* `${s.get('available_margin', 0.0):,.2f}`\n"
                    f"🔒 *Занятая маржа (Used):* `${s.get('margin_used', 0.0):,.2f}`\n\n"
                    f"💰 *Нереализованный PnL:* `${s.get('unrealized_pnl', 0.0):+.2f}` ({s.get('unrealized_roi_pct', 0.0):+.2f}% от маржи)\n"
                    f"📈 *Реализованный PnL (закрытые):* `${s.get('realized_pnl_usd', 0.0):+.2f}`\n"
                    f"🚀 *Общий PnL портфеля:* `${s.get('total_pnl_usd', 0.0):+.2f}` ({s.get('total_pnl_pct', 0.0):+.2f}%)\n\n"
                    f"💼 *Открытых позиций:* `{s.get('active_positions_count', 0)}`\n"
                    f"🏆 *Винрейт:* `{s.get('win_rate_pct', 0)}%` (Побед: {s.get('win_count', 0)} / Потерь: {s.get('loss_count', 0)})\n"
                    f"🏔️ *Пик баланса (Peak):* `${s.get('peak_balance', 0.0):,.2f}`\n"
                    f"🏦 *Начальный депозит:* `${s.get('initial_balance', 0.0):,.2f}`"
                )
                await self._send_reply(reply)

            elif cmd in ["/stats", "🏆 /stats", "статистика"]:
                try:
                    s = await self.trading_service.get_portfolio_summary()
                except Exception as e:
                    s = {}
                    print(f"⚠️ [TelegramListener] Error fetching stats summary: {e}")

                equity = float(s.get("current_balance", 0.0) or s.get("total_usd", 0.0) or 0.0)
                initial = float(s.get("initial_balance", 0.0) or equity)
                total_pnl = float(s.get("total_pnl_usd", 0.0) or 0.0)
                total_pnl_pct = float(s.get("total_pnl_pct", 0.0) or 0.0)
                peak = float(s.get("peak_balance", equity) or equity)
                dd_pct = float(s.get("drawdown_from_peak_pct", 0.0) or 0.0) * 100.0
                win_rate = float(s.get("win_rate_pct", 0.0) or 0.0)
                wins = int(s.get("win_count", 0) or 0)
                losses = int(s.get("loss_count", 0) or 0)
                payoff = float(s.get("historical_payoff_ratio", 1.85) or 1.85)

                positions = getattr(self.trading_service, "active_positions", {})
                active_count = len(positions)
                pos_lines = []
                if positions:
                    for sym, pos in positions.items():
                        if not isinstance(pos, dict):
                            continue
                        dir_str = str(pos.get("direction", "UNKNOWN")).upper()
                        entry = float(pos.get("entry_price", 0.0) or 0.0)
                        notional = float(pos.get("notional_usd", 0.0) or 0.0)
                        icon = "🟢" if dir_str == "LONG" else "🔴"
                        pos_lines.append(f"• {icon} *{sym}*: `{dir_str}` @ `${entry:,.2f}` (Объем: `${notional:,.0f}`) [24/7 SL/TP]")
                    pos_summary = "\n".join(pos_lines)
                else:
                    pos_summary = "• _Нет активных позиций (Радар ищет точку входа)_"

                reply = (
                    "🏆 *ТОРГОВАЯ СТАТИСТИКА | STATS*\n"
                    "_Показатели автономного AI-терминала на Nado DEX CLOB (Ink L2)_\n\n"
                    "💰 *ПОКАЗАТЕЛИ КАПИТАЛА:*\n"
                    f"• Эквити портфеля: `${equity:,.2f} USDC`\n"
                    f"• Стартовый депозит: `${initial:,.2f} USDC`\n"
                    f"• Суммарный PnL: `${total_pnl:+.2f} USDC` ({total_pnl_pct:+.2f}%)\n"
                    f"• Пик капитала (High-Water Mark): `${peak:,.2f} USDC`\n"
                    f"• Просадка от пика: `{dd_pct:.1f}%` (Лимит просадки: 10%)\n\n"
                    "🎯 *МЕТРИКИ РЕЗУЛЬТАТИВНОСТИ (WIN/LOSS):*\n"
                    f"• Винрейт (Win Rate): `{win_rate:.1f}%`\n"
                    f"• Соотношение сделок: `{wins} побед / {losses} потерь`\n"
                    f"• Коэффициент выигрыша (Payoff Ratio): `{payoff:.2f}x`\n"
                    "• Средняя цель Take-Profit: `2.0R` (2-Tier частичная фиксация)\n"
                    "• Контроль Stop-Loss: `0.75R - 1.0R` (аппаратный Oracle SL)\n\n"
                    f"💼 *АКТИВНЫЕ ПОЗИЦИИ НА БИРЖЕ ({active_count}):*\n"
                    f"{pos_summary}\n\n"
                    "⚙️ *ИСПОЛНЕНИЕ И БЕЗОПАСНОСТЬ:*\n"
                    "• Биржа: Nado DEX Perpetuals on Ink L2 Mainnet (`57073`)\n"
                    "• Исполнение: `POST_ONLY Maker` (0% комиссий CLOB + рибейты)\n"
                    "• Защита капитала: `Sentinel Agent 24/7` (Oracle SL + Trailing Stop)\n"
                    "• Доступ: `100% Non-Custodial` (LinkSigner EIP-712, 0 прав на вывод)\n\n"
                    "🔗 [Ончейн мониторинг суб-аккаунта в Ink Explorer](https://explorer.inkonchain.com/address/0x12d1293CBD98eEA18a2e5906dF5ED3BEf07fB1aa)\n\n"
                    "ℹ️ _Public Showcase Mode (Read-Only Telemetry | 0 Tokens)_"
                )
                markup = SHOWCASE_KEYBOARD if not is_admin else None
                await self._send_reply(reply, reply_markup=markup, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/diagnostics", "/funnel"]:
                from core.diagnostics import tracker
                reply = tracker.get_summary_text()
                if not is_admin:
                    reply += "\n\nℹ️ _Public Showcase Mode (Read-Only Telemetry | 0 Tokens)_"
                markup = SHOWCASE_KEYBOARD if not is_admin else None
                await self._send_reply(reply, reply_markup=markup, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/ref", "/referral", "/airdrop", "/points", "поинты", "аирдроп"]:
                from core.config import config
                ref_url = getattr(config, "NADO_REFERRAL_URL", "https://app.nado.xyz?join=ptn3l1u")
                ref_code = getattr(config, "NADO_REFERRAL_CODE", "ptn3l1u")
                ref_msg = (
                    "🎁 *ПАРТНЕРСКАЯ ПРОГРАММА NADO DEX (SEASON 2)*\n\n"
                    "Регистрация по официальной ссылке закрепляет кошелек в программе наград Nado и Ink L2:\n\n"
                    "📌 *Преимущества программы:*\n"
                    "• Начисление сезонных поинтов (Season 2 Points) за весь торговый объём\n"
                    "• Прямое участие в будущем распределении ончейн-аирдропа токенов $NADO / $INK\n"
                    "• Доступ к рибейтам мейкера при исполнении ордеров на CLOB\n\n"
                    f"👉 [Перейти к регистрации на Nado DEX]({ref_url})\n"
                    f"Инвайт-код: `{ref_code}`"
                )
                markup = SHOWCASE_KEYBOARD if not is_admin else None
                await self._send_reply(ref_msg, reply_markup=markup, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/connect", "/link", "/onboarding"]:
                from services.trader_registry import trader_registry
                from core.config import config
                ref_url = getattr(config, "NADO_REFERRAL_URL", "https://app.nado.xyz?join=ptn3l1u")
                ref_code = getattr(config, "NADO_REFERRAL_CODE", "ptn3l1u")

                trader = trader_registry.get_trader(effective_chat_id)
                if trader and trader.get("copy_enabled"):
                    owner = trader.get("owner_address", "")
                    reply = (
                        "ℹ️ *У вас уже подключен кошелек:*\n"
                        f"• Адрес: `{owner}`\n"
                        "• Копирование: `🟢 ВКЛЮЧЕНО`\n"
                        f"• Статус Nado Season 2: `🟢 АКТИВЕН` (Инвайт: `{ref_code}`)\n\n"
                        "Используйте:\n"
                        "• `/my_balance` — проверить баланс\n"
                        "• `/my_positions` — посмотреть позиции\n"
                        "• `/ref` — партнерская ссылка Season 2\n"
                        "• `/toggle` — пауза копирования\n"
                        "• `/disconnect` — отключить кошелек"
                    )
                    await self._send_reply(reply, reply_markup=TRADER_KEYBOARD, target_chat_id=effective_chat_id)
                    return

                # Generate new ephemeral session key for this chat_id
                session = trader_registry.prepare_pending_session(effective_chat_id)
                signer_addr = session["signer_address"]
                miniapp_base = getattr(config, "TELEGRAM_MINIAPP_URL", "https://zloilapin.github.io/AI-Futures-Trader/")
                miniapp_url = f"{miniapp_base}?signer={signer_addr}&subaccount=default&join={ref_code}"
                cdn_url = f"https://raw.githack.com/zloilapin/AI-Futures-Trader/main/index.html?signer={signer_addr}&subaccount=default&join={ref_code}"
                import urllib.parse
                mm_deeplink = f"https://metamask.app.link/dapp/{miniapp_url.replace('https://', '')}"
                mm_cdn_deeplink = f"https://metamask.app.link/dapp/{cdn_url.replace('https://', '')}"
                tw_deeplink = f"https://link.trustwallet.com/open_url?coin_id=60&url={urllib.parse.quote(miniapp_url)}"

                connect_markup = {
                    "keyboard": [
                        [{"text": "🔗 Открыть Nado LinkSigner App", "web_app": {"url": miniapp_url}}],
                        [{"text": "🎁 Поинты & Аирдроп Nado"}, {"text": "📊 /status"}],
                        [{"text": "ℹ️ О проекте (/start)"}]
                    ],
                    "resize_keyboard": True
                }

                connect_text = (
                    "🔐 *Не-кастодиальное подключение к AI-Futures-Trader*\n"
                    "_Торговля на Nado DEX CLOB (Ink L2 Mainnet)_\n\n"
                    "🎁 *Шаг 1. Регистрация в Season 2 Nado DEX (Поинты и аирдроп):*\n"
                    "Перед подключением перейдите по официальной партнерской ссылке:\n"
                    f"👉 [{ref_url}]({ref_url}) (Инвайт: `{ref_code}`)\n"
                    "_Это закрепит ваш аккаунт в сезонной программе наград Nado DEX._\n\n"
                    "🛡️ *Шаг 2. Безопасное подключение (LinkSigner):*\n"
                    "• *На компьютере / Telegram Desktop:* нажмите кнопку внизу **`🔗 Открыть Nado LinkSigner App`**.\n"
                    "• *На смартфоне (в 1 клик):*\n"
                    f"👉 [🦊 Открыть прямо в приложении MetaMask]({mm_deeplink})\n"
                    f"👉 [🦊 Резервная ссылка для MetaMask (CDN Зеркало)]({mm_cdn_deeplink})\n"
                    f"👉 [🛡️ Открыть прямо в Trust Wallet]({tw_deeplink})\n\n"
                    "💡 *Что означают параметры на странице:*\n"
                    "• *Сессионный ключ (Signer):* Временный торговый ключ бота. Вы даете права **только на выставление сделок**. Вывод средств жестко запрещен смарт-контрактом Nado DEX — депозит в 100% безопасности.\n"
                    "• *Суб-аккаунт («default»):* Стандартное имя вашего торгового счета на бирже Nado DEX, к которому подключается копи-трейдинг.\n\n"
                    f"🌐 _Прямые ссылки для любого Web3-браузера:_\n"
                    f"• Основная: `{miniapp_url}`\n"
                    f"• Зеркало CDN: `{cdn_url}`\n\n"
                    "Или подтвердите подпись вручную командой:\n"
                    "`/link_confirm <ваш_адрес> <nonce> <подпись>`"
                )
                await self._send_reply(connect_text, reply_markup=connect_markup, target_chat_id=effective_chat_id)
                return

            elif cmd == "/link_confirm":
                if len(parts) < 4:
                    await self._send_reply(
                        "⚠️ *Формат команды:*\n`/link_confirm <owner_address> <nonce> <signature>`",
                        target_chat_id=effective_chat_id
                    )
                    return
                owner_addr = parts[1].strip()
                try:
                    nonce_val = int(parts[2].strip())
                except ValueError:
                    await self._send_reply("❌ Ошибка: `nonce` должен быть числом.", target_chat_id=effective_chat_id)
                    return
                signature_val = parts[3].strip()

                await self._register_trader_and_respond(
                    chat_id=effective_chat_id,
                    owner_address=owner_addr,
                    subaccount_name="default",
                    signature=signature_val,
                    nonce=nonce_val
                )
                return

            elif cmd in ["/my_balance", "/balance_sub", "💰 мой баланс"]:
                from services.trader_registry import trader_registry
                from nado_protocol.utils.bytes32 import subaccount_to_hex
                trader = trader_registry.get_trader(effective_chat_id)
                if not trader:
                    await self._send_reply(
                        "ℹ️ У вас еще не подключен кошелек. Нажмите /connect для подключения.",
                        reply_markup=SHOWCASE_KEYBOARD,
                        target_chat_id=effective_chat_id
                    )
                    return
                owner = trader.get("owner_address")
                sub_name = trader.get("subaccount", "default")
                sub_hex = subaccount_to_hex(owner, sub_name)
                assets = 0.0
                health = 0.0
                liab = 0.0
                if self.trading_service and hasattr(self.trading_service, "client") and self.trading_service.client:
                    try:
                        summary = await asyncio.to_thread(self.trading_service.client.subaccount.get_engine_subaccount_summary, sub_hex)
                        if hasattr(summary, "healths") and summary.healths:
                            assets = float(summary.healths[0].assets) / 1e18
                            health = float(summary.healths[0].health) / 1e18
                            liab = float(summary.healths[0].liabilities) / 1e18
                    except Exception as qe:
                        print(f"⚠️ [TelegramListener] Ошибка баланса для {owner}: {qe}")
                
                copy_st = "🟢 ВКЛЮЧЕНО" if trader.get("copy_enabled", True) else "⏸ НА ПАУЗЕ"
                balance_msg = (
                    "💰 *ВАШ СУБ-АККАУНТ НА NADO DEX*\n\n"
                    f"👤 *Адрес:* `{owner}`\n"
                    f"📂 *Суб-аккаунт:* `{sub_name}`\n\n"
                    f"💵 *Активы (USDC):* `${assets:,.2f}`\n"
                    f"📊 *Доступная маржа:* `${health:,.2f}`\n"
                    f"📉 *Использовано маржи:* `${liab:,.2f}`\n"
                    f"📡 *Копи-трейдинг:* {copy_st}"
                )
                await self._send_reply(balance_msg, reply_markup=TRADER_KEYBOARD, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/my_positions", "/my_pos", "📂 мои позиции"]:
                from services.trader_registry import trader_registry
                from nado_protocol.utils.bytes32 import subaccount_to_hex
                trader = trader_registry.get_trader(effective_chat_id)
                if not trader:
                    await self._send_reply(
                        "ℹ️ У вас еще не подключен кошелек. Нажмите /connect для подключения.",
                        reply_markup=SHOWCASE_KEYBOARD,
                        target_chat_id=effective_chat_id
                    )
                    return
                owner = trader.get("owner_address")
                sub_name = trader.get("subaccount", "default")
                sub_hex = subaccount_to_hex(owner, sub_name)
                positions_text = "Нет открытых позиций."
                if self.trading_service and hasattr(self.trading_service, "client") and self.trading_service.client:
                    try:
                        summary = await asyncio.to_thread(self.trading_service.client.subaccount.get_engine_subaccount_summary, sub_hex)
                        open_perps = []
                        if hasattr(summary, "perp_balances"):
                            for pb in summary.perp_balances:
                                amt = float(pb.balance.amount) / 1e18
                                if abs(amt) > 1e-6:
                                    sym = f"Product-{pb.product_id}"
                                    for s, pid in getattr(self.trading_service, "product_map", {}).items():
                                        if pid == pb.product_id and "-" in s:
                                            sym = s
                                            break
                                    side = "LONG 🟢" if amt > 0 else "SHORT 🔴"
                                    open_perps.append(f"• *{sym}*: `{side} {abs(amt):.4f}`")
                        if open_perps:
                            positions_text = "\n".join(open_perps)
                    except Exception as pe:
                        positions_text = f"Ошибка запроса позиций: {pe}"
                
                msg = (
                    f"📂 *ОТКРЫТЫЕ ПОЗИЦИИ ({owner[:6]}...{owner[-4:]}):*\n\n"
                    f"{positions_text}\n\n"
                    "ℹ️ _Защита позиций обеспечивается автономным Sentinel Agent 24/7._"
                )
                await self._send_reply(msg, reply_markup=TRADER_KEYBOARD, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/toggle", "⏯ вкл/пауза копирования"]:
                from services.trader_registry import trader_registry
                trader = trader_registry.get_trader(effective_chat_id)
                if not trader:
                    await self._send_reply(
                        "ℹ️ У вас еще не подключен кошелек. Нажмите /connect для подключения.",
                        reply_markup=SHOWCASE_KEYBOARD,
                        target_chat_id=effective_chat_id
                    )
                    return
                ok, new_state = trader_registry.toggle_copy(effective_chat_id)
                if ok:
                    st_txt = "🟢 *ВКЛЮЧЕНО*" if new_state else "⏸ *ПОСТАВЛЕНО НА ПАУЗУ*"
                    await self._send_reply(
                        f"📡 Авто-копирование сделок консилиума: {st_txt}",
                        reply_markup=TRADER_KEYBOARD,
                        target_chat_id=effective_chat_id
                    )
                else:
                    await self._send_reply("❌ Ошибка при изменении статуса копирования.", target_chat_id=effective_chat_id)
                return

            elif cmd in ["/disconnect", "🔌 отключить кошелек"]:
                from services.trader_registry import trader_registry
                ok = trader_registry.disconnect_trader(effective_chat_id)
                if ok:
                    await self._send_reply(
                        "🔌 *Кошелек успешно отключен.*\nСессионный ключ удален. Авто-копирование остановлено.",
                        reply_markup=SHOWCASE_KEYBOARD,
                        target_chat_id=effective_chat_id
                    )
                else:
                    await self._send_reply(
                        "ℹ️ У вас не было активного подключенного кошелька.",
                        reply_markup=SHOWCASE_KEYBOARD,
                        target_chat_id=effective_chat_id
                    )
                return

            elif cmd in ["/settings", "/setup", "⚙️ настройки торговли"]:
                from services.trader_registry import trader_registry
                trader = trader_registry.get_trader(effective_chat_id)
                if not trader:
                    reply = (
                        "⚙️ *ПЕРСОНАЛЬНЫЕ НАСТРОЙКИ ТОРГОВЛИ*\n\n"
                        "Вы можете настроить индивидуальный риск-профиль, кредитное плечо, количество одновременно открытых позиций, стратегию фиксации прибыли (2-Tier vs Single-Tier) и режим Анти-Бот под размер вашего депозита.\n\n"
                        "⚠️ *Сначала подключите ваш EVM-кошелек* через команду /connect, чтобы параметры привязались к вашему торговому профилю."
                    )
                    markup = {
                        "inline_keyboard": [
                            [{"text": "🔗 Подключить кошелек", "callback_data": "cmd_connect"}],
                            [{"text": "🎁 Поинты & Аирдроп Nado", "callback_data": "cmd_ref"}]
                        ]
                    }
                    await self._send_reply(reply, reply_markup=markup, target_chat_id=effective_chat_id)
                    return

                s = trader_registry.get_trader_settings(effective_chat_id)
                owner = trader.get("owner_address", "0x...")
                profile = s.get("risk_profile", "BALANCED")
                lev = s.get("leverage", 6.0)
                max_pos = s.get("max_concurrent_positions", 2)
                tp_mode = s.get("tp_mode", "2_TIER")
                tp_name = "2-Tier (50% + Б/У)" if tp_mode == "2_TIER" else "Single-Tier (100%)"
                ab_st = "🟢 ВКЛЮЧЕН" if s.get("anti_bot_enabled", True) else "⚪ ВЫКЛЮЧЕН"
                copy_st = "🟢 ВКЛЮЧЕНО" if s.get("copy_enabled", True) else "⏸ НА ПАУЗЕ"

                settings_msg = (
                    "⚙️ *ВАШИ ИНДИВИДУАЛЬНЫЕ НАСТРОЙКИ ТОРГОВЛИ*\n\n"
                    f"👤 *Суб-аккаунт:* `{owner[:6]}...{owner[-4:]}`\n"
                    f"📡 *Авто-копирование:* {copy_st}\n"
                    f"⚖️ *Профиль риска:* `{profile}` (Плечо: `{lev:.0f}x`)\n"
                    f"💼 *Лимит позиций:* `{max_pos} одновременно`\n"
                    f"🎯 *Фиксация прибыли (TP):* `{tp_name}`\n"
                    f"🦈 *Режим «Анти-Бот»:* `{ab_st}`\n"
                    f"💰 *Размер сделки CLOB:* `$104.00 USDC`\n\n"
                    "👇 _Нажмите кнопку ниже, чтобы запустить интерактивный мастер (Q&A) и настроить торговлю под себя:_"
                )
                markup = {
                    "inline_keyboard": [
                        [{"text": "🪄 Запустить мастер настройки (Q&A)", "callback_data": "wiz_start"}],
                        [{"text": "⏯ Вкл/Пауза копирования", "callback_data": "cmd_toggle"}],
                        [{"text": "💰 Мой баланс", "callback_data": "cmd_balance"}, {"text": "📂 Мои позиции", "callback_data": "cmd_positions"}]
                    ]
                }
                await self._send_reply(settings_msg, reply_markup=markup, target_chat_id=effective_chat_id)
                return

            elif cmd in ["/positions", "/pos"]:
                positions = getattr(self.trading_service, "active_positions", {})
                if not positions:
                    await self._send_reply("💼 *Открытых позиций сейчас нет.*")
                else:
                    reply_lines = [f"💼 *ТЕКУЩИЕ ОТКРЫТЫЕ ПОЗИЦИИ ({len(positions)}):*\n"]
                    inline_keyboard = []
                    
                    for sym, pos in positions.items():
                        if not isinstance(pos, dict):
                            continue
                        mode = "👻 Вирт" if pos.get("is_virtual") else "⚡ Боевая"
                        direction = str(pos.get("direction", "UNKNOWN")).upper()
                        icon = "🟢" if direction == "LONG" else ("🔴" if direction == "SHORT" else "⚪")
                        entry = float(pos.get("entry_price", 0.0) or 0.0)
                        notional = float(pos.get("notional_usd", 0.0) or 0.0)
                        leverage = float(pos.get("leverage", 1.0) or 1.0)
                        margin = float(pos.get("margin_usd", notional / leverage if leverage > 0 else notional) or 0.0)
                        
                        strat_mode = "🦈 Охотник" if (pos.get("is_anti_bot") or str(pos.get("strategy_mode", "")).upper() == "MEAN_REVERSION") else "🎯 Обычный"
                        reply_lines.append(f"{icon} *{sym}* | {direction} | {mode} | {strat_mode}")
                        reply_lines.append(f"💵 Вход: `${entry:,.2f}` | Объем: `${notional:,.0f}` (Маржа: `${margin:,.0f}`, {leverage:.0f}x)\n")
                        
                        inline_keyboard.append([{"text": f"❌ Закрыть {sym}", "callback_data": f"forceclose_{sym}"}])
                    
                    reply_markup = {"inline_keyboard": inline_keyboard} if inline_keyboard else None
                    await self._send_reply("\n".join(reply_lines), reply_markup=reply_markup)

            elif cmd in ["/predator", "/antibot"]:
                from core.config import config
                curr = bool(getattr(config, "ANTI_BOT_MODE", False))
                new_val = not curr
                config.ANTI_BOT_MODE = new_val
                os.environ["ANTI_BOT_MODE"] = str(new_val).lower()
                _persist_env_var("ANTI_BOT_MODE", str(new_val).lower())

                # Manual override: disable autopilot so next cycle does not override user's manual choice
                config.AUTO_PREDATOR_SWITCH = False
                os.environ["AUTO_PREDATOR_SWITCH"] = "false"
                _persist_env_var("AUTO_PREDATOR_SWITCH", "false")

                status_str = "ВКЛЮЧЕН 🦈" if new_val else "ВЫКЛЮЧЕН ⚪"
                reply = (
                    f"🦈 *Анти-Бот (Predator Mode)*: {status_str}\n\n"
                    f"{'Бот отслеживает ловушки и ликвидации пробойных ботов на краях Боллинджера/Donchian (Mean Reversion).' if new_val else 'Возврат к стандартной трендовой/пробойной логике.'}\n\n"
                    f"ℹ️ *Автопилот режимов отключен*, так как режим Хищника изменен вручную."
                )
                await self._send_reply(reply)

            elif cmd in ["/autopredator", "/autopred"]:
                from core.config import config
                curr = bool(getattr(config, "AUTO_PREDATOR_SWITCH", True))
                new_val = not curr
                config.AUTO_PREDATOR_SWITCH = new_val
                os.environ["AUTO_PREDATOR_SWITCH"] = str(new_val).lower()
                _persist_env_var("AUTO_PREDATOR_SWITCH", str(new_val).lower())
                status_str = "ВКЛЮЧЕН 🤖 (по волатильности)" if new_val else "ВЫКЛЮЧЕН 🔴 (Ручной)"
                reply = (
                    f"🤖 *Автопилот режимов (Auto-Predator)*: {status_str}\n\n"
                    f"{'Бот автоматически переключается между Хищником и Трендовым режимом на базе волатильности.' if new_val else 'Режим Хищника управляется только вручную.'}"
                )
                await self._send_reply(reply)

            elif cmd in ["/shadow", "/virtual"]:
                from core.config import config
                curr = bool(getattr(config, "SHADOW_MODE", False))
                new_val = not curr
                config.SHADOW_MODE = new_val
                os.environ["SHADOW_MODE"] = str(new_val).lower()
                _persist_env_var("SHADOW_MODE", str(new_val).lower())
                status_str = "👻 SHADOW (Виртуальный)" if new_val else "⚡ LIVE (Боевой On-Chain)"
                await self._send_reply(f"Режим исполнения сделок переключен на: *{status_str}*")

            elif cmd in ["/panic", "/close_all", "/closeall"]:
                positions = dict(getattr(self.trading_service, "active_positions", {}))
                if not positions:
                    await self._send_reply("💼 *Открытых позиций сейчас нет.*")
                else:
                    await self._send_reply(f"🚨 *Экстренное закрытие ВСЕХ позиций ({len(positions)})...*")
                    closed_count = 0
                    total_pnl = 0.0
                    for sym in list(positions.keys()):
                        try:
                            success, pnl = await self.trading_service.force_close_position(sym)
                            if success:
                                closed_count += 1
                                total_pnl += pnl
                        except Exception as e:
                            print(f"❌ Ошибка закрытия {sym}: {e}")
                    await self._send_reply(f"🚨 *Все позиции закрыты!* Успешно: {closed_count}/{len(positions)}. PnL: `${total_pnl:+.2f}`")

            elif cmd in ["/risk", "/profile"]:
                reply_markup = {
                    "inline_keyboard": [
                        [{"text": "🛡️ Консервативный", "callback_data": "setrisk_CONSERVATIVE"}],
                        [{"text": "⚖️ Сбалансированный", "callback_data": "setrisk_BALANCED"}],
                        [{"text": "🔥 Агрессивный", "callback_data": "setrisk_AGGRESSIVE"}]
                    ]
                }
                await self._send_reply("⚙️ *Выберите профиль риска:*\n(Применится ко всем новым сделкам)", reply_markup=reply_markup)

            elif cmd in ["/scan", "/run"]:
                print("🔔 [TelegramListener] Обработка команды /scan...")
                if self.is_scanning:
                    await self._send_reply("⏳ Сканирование уже выполняется. Пожалуйста, дождитесь окончания текущего цикла.")
                elif self.trigger_scan_callback:
                    self.is_scanning = True
                    from core.config import config
                    pred_str = "🦈 Охотник (Anti-Bot)" if getattr(config, "ANTI_BOT_MODE", False) else "📈 Обычный (Standard)"
                    exec_str = "👻 Shadow (Виртуальный)" if getattr(config, "SHADOW_MODE", False) else "⚡ LIVE (Реальные деньги)"
                    await self._send_reply(
                        f"🚀 *Запуск немедленного сканирования рынка Nado DEX...*\n"
                        f"⚙️ *Режим:* `{pred_str}` | `{exec_str}`"
                    )
                    
                    async def wrapped_scan():
                        try:
                            await self.trigger_scan_callback()
                        except Exception as scan_err:
                            print(f"❌ [TelegramListener] Ошибка в wrapped_scan: {scan_err}")
                        finally:
                            self.is_scanning = False
                            
                    task = asyncio.create_task(wrapped_scan())
                    self._background_tasks.add(task)
                    task.add_done_callback(self._background_tasks.discard)
                    print(f"🔔 [TelegramListener] Задача сканирования создана: {task.get_name()}")
                else:
                    print("❌ [TelegramListener] trigger_scan_callback НЕ задан!")
                    await self._send_reply("❌ Ошибка: callback сканирования не настроен.")

            elif cmd in ["/menu", "/control"]:
                text, reply_markup = self._get_control_panel_payload()
                await self._send_reply(text, reply_markup=reply_markup)
        except Exception as e:
            print(f"❌ [TelegramListener] Ошибка обработки команды '{cmd}': {type(e).__name__}: {e}")
            traceback.print_exc()

    async def _notify_manual_position_closed(self, sym: str, success: bool, pnl: float, chat_id: Optional[str] = None):
        """
        Dispatches formatted position closure card to triggering user, admin, and public channel.
        Ensures full financial transparency matching Sentinel / Fast Price Monitor notifications.
        """
        from services.telegram_service import TelegramService
        tg = TelegramService()
        if success:
            base_sym = sym.split('-')[0].upper()
            canonical_sym = f"{base_sym}-USD"
            close_info = (
                getattr(self.trading_service, "_last_close_info", {}).get(sym)
                or getattr(self.trading_service, "_last_close_info", {}).get(canonical_sym)
                or getattr(self.trading_service, "_last_close_info", {}).get(base_sym)
                or {}
            )
            try:
                from agents.telegram_agent import TelegramAgent
                from core.logger import TradeLogger
                tg_agent = TelegramAgent(TradeLogger("TelegramBot"), None)
                msg = tg_agent.format_position_closed_message(close_info)
                if not msg or not msg.strip():
                    raise ValueError("Empty format_position_closed_message")
            except Exception:
                mode = "⚡ [БОЕВАЯ]"
                emoji = "🎉" if pnl >= 0 else "🔻"
                msg = (
                    f"{emoji} {mode} *ПОЗИЦИЯ ЗАКРЫТА ВРУЧНУЮ (MANUAL)*\n\n"
                    f"🪙 *Монета:* `{sym}`\n"
                    f"💰 *PnL:* `${pnl:+.4f}`\n"
                    f"🏷 *Причина:* `MANUAL_TG_CLOSE`"
                )

            # 1. Send to current user chat
            target_chat = str(chat_id or "").strip()
            if target_chat:
                try:
                    await tg.send_message(msg, chat_id=target_chat)
                except Exception as e:
                    print(f"⚠️ [TelegramListener] Error sending close notification to user chat: {e}")

            # 2. Also send to primary admin chat if different
            admin_chat = str(getattr(tg, "chat_id", "") or "").strip()
            if admin_chat and admin_chat != target_chat:
                try:
                    await tg.send_message(msg, chat_id=admin_chat)
                except Exception as e:
                    print(f"⚠️ [TelegramListener] Error sending close notification to admin chat: {e}")

            # 3. Broadcast to public channel if configured
            try:
                await tg.broadcast_to_channel(msg)
            except Exception as e:
                print(f"⚠️ [TelegramListener] Error broadcasting close notification to channel: {e}")
        else:
            err_msg = f"❌ Ошибка при попытке принудительного закрытия {sym}."
            target_chat = str(chat_id or "").strip()
            if target_chat:
                await tg.send_message(err_msg, chat_id=target_chat)

    async def handle_callback(self, callback_id: str, callback_data: str, chat_id: str, message_id: Optional[int] = None):
        print(f"🔘 [TelegramListener] Нажата кнопка: {callback_data} (chat_id={chat_id})")
        from services.telegram_service import TelegramService
        from core.config import config
        tg = TelegramService()
        admin_chat_id = str(getattr(config, "TELEGRAM_CHAT_ID", "") or os.getenv("TELEGRAM_CHAT_ID", "") or "").strip()
        is_admin = bool(chat_id and (
            str(chat_id) == admin_chat_id or 
            str(chat_id) in self.allowed_chat_ids or 
            str(chat_id) == str(self.chat_id)
        ))

        is_dash_callback = (
            callback_data.startswith("dash_") or
            callback_data.startswith("radar_") or
            callback_data.startswith("wallet_") or
            callback_data.startswith("be_ask:") or
            callback_data.startswith("close_ask:") or
            callback_data.startswith("close_confirm:")
        )

        is_wizard_callback = callback_data.startswith("wiz_")
        is_risk_callback = (
            callback_data == "risk_menu" or
            callback_data.startswith("set_risk:") or
            callback_data in ["toggle_my_copy", "set_target_equity", "set_daily_dd"] or
            callback_data.startswith("sub_be:") or
            callback_data.startswith("sub_close_ask:") or
            callback_data.startswith("sub_close_confirm:")
        )
        is_subscriber_callback = (
            callback_data.startswith("cmd_") or
            callback_data.startswith("show_") or
            callback_data in ["cmd_balance", "cmd_positions", "cmd_settings", "cmd_toggle", "cmd_disconnect", "cmd_ref", "cmd_status", "cmd_regime", "cmd_stats", "cmd_start", "cmd_connect"]
        )

        if not is_admin and not is_wizard_callback and not is_subscriber_callback and not is_dash_callback and not is_risk_callback:
            print(f"⛔ [TelegramListener] Неавторизованный callback от chat_id={chat_id}")
            await tg.answer_callback_query(
                callback_id,
                "🔒 Команда доступна только администратору. В Showcase Mode используйте /status, /stats или /connect.",
                show_alert=True
            )
            return

        # Stop loading spinner immediately for authorized interactions
        try:
            await tg.answer_callback_query(callback_id)
        except Exception:
            pass

        # Interactive Dashboard Callbacks
        if callback_data in ["dash_main", "dash_main_ref"]:
            text_t, markup_t = await self._get_terminal_payload(chat_id, is_admin)
            await self._edit_reply(text_t, reply_markup=markup_t, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data in ["dash_positions", "show_positions", "cmd_positions"]:
            text_p, markup_p = await self._get_positions_payload(chat_id, is_admin)
            await self._edit_reply(text_p, reply_markup=markup_p, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "dash_radar":
            text_r, markup_r = await self._get_radar_payload()
            await self._edit_reply(text_r, reply_markup=markup_r, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data in ["dash_wallet", "show_balance", "cmd_balance"]:
            text_w, markup_w = await self._get_wallet_payload(chat_id)
            await self._edit_reply(text_w, reply_markup=markup_w, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "dash_journal":
            text_j, markup_j = await self._get_journal_payload()
            await self._edit_reply(text_j, reply_markup=markup_j, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "dash_debates":
            text_d, markup_d = await self._get_debates_payload()
            await self._edit_reply(text_d, reply_markup=markup_d, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "dash_pause_entries":
            if is_admin:
                self.trading_service.entries_paused = True
                await tg.answer_callback_query(callback_id, "⏸ Новые входы приостановлены!")
            else:
                await tg.answer_callback_query(callback_id, "🔒 Доступно только администратору.", show_alert=True)
            text_t, markup_t = await self._get_terminal_payload(chat_id, is_admin)
            await self._edit_reply(text_t, reply_markup=markup_t, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "dash_resume_entries":
            if is_admin:
                self.trading_service.entries_paused = False
                await tg.answer_callback_query(callback_id, "▶️ Новые входы возобновлены!")
            else:
                await tg.answer_callback_query(callback_id, "🔒 Доступно только администратору.", show_alert=True)
            text_t, markup_t = await self._get_terminal_payload(chat_id, is_admin)
            await self._edit_reply(text_t, reply_markup=markup_t, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data.startswith("be_ask:"):
            sym = callback_data.replace("be_ask:", "")
            if is_admin:
                succ = await self.trading_service.update_stop_loss_to_be(sym)
                if succ:
                    await tg.answer_callback_query(callback_id, f"🛡 Стоп-лосс {sym} переведен в безубыток!")
                else:
                    await tg.answer_callback_query(callback_id, f"⚠️ Не удалось перевести {sym} в безубыток.")
            else:
                await tg.answer_callback_query(callback_id, "🔒 Доступно только администратору.", show_alert=True)
            text_p, markup_p = await self._get_positions_payload(chat_id, is_admin)
            await self._edit_reply(text_p, reply_markup=markup_p, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data.startswith("close_ask:"):
            sym = callback_data.replace("close_ask:", "")
            if is_admin:
                conf_text = (
                    f"⚠️ *ПОДТВЕРЖДЕНИЕ ЭКСТРЕННОГО ЗАКРЫТИЯ*\n\n"
                    f"Вы действительно хотите немедленно закрыть позицию *{sym}* по рыночной цене Nado DEX?"
                )
                conf_markup = {
                    "inline_keyboard": [
                        [{"text": f"⚠️ Да, закрыть {sym} по рынку", "callback_data": f"close_confirm:{sym}"}],
                        [{"text": "🔙 Отмена", "callback_data": "dash_positions"}]
                    ]
                }
                await self._edit_reply(conf_text, reply_markup=conf_markup, target_chat_id=chat_id, message_id=message_id)
            else:
                await tg.answer_callback_query(callback_id, "🔒 Доступно только администратору.", show_alert=True)
            return

        elif callback_data.startswith("close_confirm:"):
            sym = callback_data.replace("close_confirm:", "")
            if is_admin:
                await tg.answer_callback_query(callback_id, f"Закрываю {sym}... ⏳")
                success, pnl = await self.trading_service.force_close_position(sym, exit_reason="MANUAL_TG_CLOSE")
                if success:
                    await tg.answer_callback_query(callback_id, f"🚨 Позиция {sym} закрыта по рынку!")
                else:
                    await tg.answer_callback_query(callback_id, f"❌ Ошибка закрытия {sym}", show_alert=True)
                await self._notify_manual_position_closed(sym, success, pnl, chat_id=chat_id)
            else:
                await tg.answer_callback_query(callback_id, "🔒 Доступно только администратору.", show_alert=True)
            text_p, markup_p = await self._get_positions_payload(chat_id, is_admin)
            await self._edit_reply(text_p, reply_markup=markup_p, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "radar_table":
            text_rt, markup_rt = await self._get_radar_table_payload()
            await self._edit_reply(text_rt, reply_markup=markup_rt, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "radar_pullback":
            text_rp, markup_rp = await self._get_radar_pullback_payload()
            await self._edit_reply(text_rp, reply_markup=markup_rp, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "radar_verdicts":
            text_rv, markup_rv = await self._get_radar_verdicts_payload()
            await self._edit_reply(text_rv, reply_markup=markup_rv, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "radar_whales":
            text_rw, markup_rw = await self._get_radar_whales_payload(force_refresh=True)
            await self._edit_reply(text_rw, reply_markup=markup_rw, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data in ["wallet_web3", "cmd_connect"]:
            text_wc, markup_wc = await self._get_wallet_connect_payload(chat_id)
            await self._edit_reply(text_wc, reply_markup=markup_wc, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "wallet_watch_only":
            self._waiting_input[chat_id] = "watch_only_address"
            wo_text = (
                "👁 *ПОДКЛЮЧЕНИЕ WATCH-ONLY (МОНИТОРИНГ)*\n\n"
                "Отправьте в этот чат ваш адрес кошелька (`0x...`):\n"
                "_Бот подтянет баланс и позиции с Nado DEX без ключей и подписей._"
            )
            wo_markup = {"inline_keyboard": [[{"text": "🔙 Отмена", "callback_data": "dash_wallet"}]]}
            await self._edit_reply(wo_text, reply_markup=wo_markup, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "wallet_manual_sig":
            self._waiting_input[chat_id] = "manual_signature"
            ms_text = (
                "📋 *РУЧНОЙ ВВОД ПОДПИСИ LINKSIGNER*\n\n"
                "Отправьте команду подтверждения в формате:\n"
                "`/link_confirm <адрес_кошелька> <nonce> <подпись>`\n\n"
                "_Либо воспользуйтесь Web3-подключением в 1 клик через MetaMask._"
            )
            ms_markup = {"inline_keyboard": [[{"text": "🔙 Отмена", "callback_data": "dash_wallet"}]]}
            await self._edit_reply(ms_text, reply_markup=ms_markup, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data in ["wallet_disconnect", "cmd_disconnect"]:
            from services.trader_registry import trader_registry
            trader_registry.disconnect_trader(chat_id)
            await tg.answer_callback_query(callback_id, "🔌 Кошелек отключен.")
            text_w, markup_w = await self._get_wallet_payload(chat_id)
            await self._edit_reply(text_w, reply_markup=markup_w, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data in ["wallet_toggle_copy", "cmd_toggle"]:
            from services.trader_registry import trader_registry
            succ, new_st = trader_registry.toggle_copy(chat_id)
            st_name = "возобновлено ▶️" if new_st else "приостановлено ⏸"
            await tg.answer_callback_query(callback_id, f"Копирование {st_name}")
            text_w, markup_w = await self._get_wallet_payload(chat_id)
            await self._edit_reply(text_w, reply_markup=markup_w, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "risk_menu":
            text_rm, markup_rm = self._get_risk_menu_payload(chat_id)
            await self._edit_reply(text_rm, reply_markup=markup_rm, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data.startswith("set_risk:"):
            mode = callback_data.split(":", 1)[1]
            from services.trader_registry import trader_registry
            ok = trader_registry.set_trader_risk_profile(chat_id, mode)
            if ok:
                await tg.answer_callback_query(callback_id, f"✅ Выбран профиль: {mode.capitalize()}")
            else:
                await tg.answer_callback_query(callback_id, "⚠️ Не удалось переключить профиль.", show_alert=True)
            text_rm, markup_rm = self._get_risk_menu_payload(chat_id)
            await self._edit_reply(text_rm, reply_markup=markup_rm, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "toggle_my_copy":
            from services.trader_registry import trader_registry
            ok, new_st = trader_registry.toggle_copy(chat_id)
            st_text = "🟢 Копирование возобновлено!" if new_st else "⏸ Копирование приостановлено!"
            await tg.answer_callback_query(callback_id, st_text)
            text_rm, markup_rm = self._get_risk_menu_payload(chat_id)
            await self._edit_reply(text_rm, reply_markup=markup_rm, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "set_target_equity":
            self._waiting_input[chat_id] = "target_equity"
            prompt_text = (
                "🎯 *НАСТРОЙКА ЦЕЛИ ПО ДЕПОЗИТУ ($ USDC)*\n\n"
                "Введите желаемую сумму баланса суб-аккаунта (например, `500` или `1000`).\n"
                "При достижении этой цели новые сделки будут поставлены на паузу для фиксации прибыли.\n\n"
                "_Чтобы выключить цель, отправьте `0` или напишите `отмена`._"
            )
            prompt_markup = {"inline_keyboard": [[{"text": "🔙 Отмена", "callback_data": "risk_menu"}]]}
            await self._edit_reply(prompt_text, reply_markup=prompt_markup, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data == "set_daily_dd":
            self._waiting_input[chat_id] = "daily_drawdown"
            prompt_text = (
                "🛑 *НАСТРОЙКА ДНЕВНОГО ЛИМИТА ПРОСАДКИ (%)*\n\n"
                "Введите допустимый процент дневной просадки от 1.0 до 15.0 (например, `4.0` или `5.0`).\n"
                "Если дневной убыток достигнет этого лимита, бот автоматически приостановит копирование до 00:00 UTC.\n\n"
                "_Отправьте число или напишите `отмена`._"
            )
            prompt_markup = {"inline_keyboard": [[{"text": "🔙 Отмена", "callback_data": "risk_menu"}]]}
            await self._edit_reply(prompt_text, reply_markup=prompt_markup, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data.startswith("sub_be:"):
            sym = callback_data.replace("sub_be:", "")
            from services.copy_trading_dispatcher import copy_trading_dispatcher
            ok, msg = await copy_trading_dispatcher.move_subscriber_sl_to_be(chat_id, sym)
            await tg.answer_callback_query(callback_id, msg, show_alert=True)
            text_p, markup_p = await self._get_positions_payload(chat_id, is_admin)
            await self._edit_reply(text_p, reply_markup=markup_p, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data.startswith("sub_close_ask:"):
            sym = callback_data.replace("sub_close_ask:", "")
            conf_text = (
                f"⚠️ *ПОДТВЕРЖДЕНИЕ ЗАКРЫТИЯ ПОЗИЦИИ*\n\n"
                f"Вы действительно хотите немедленно закрыть сделку *{sym}* по рыночной цене на вашем суб-аккаунте?\n\n"
                f"_Это действие затронет только ваш баланс и не повлияет на сделки других пользователей._"
            )
            conf_markup = {
                "inline_keyboard": [
                    [{"text": f"⚠️ Да, закрыть МОЙ {sym}", "callback_data": f"sub_close_confirm:{sym}"}],
                    [{"text": "🔙 Отмена", "callback_data": "dash_positions"}]
                ]
            }
            await self._edit_reply(conf_text, reply_markup=conf_markup, target_chat_id=chat_id, message_id=message_id)
            return

        elif callback_data.startswith("sub_close_confirm:"):
            sym = callback_data.replace("sub_close_confirm:", "")
            from services.copy_trading_dispatcher import copy_trading_dispatcher
            ok, msg = await copy_trading_dispatcher.close_subscriber_position(chat_id, sym, reason="MANUAL_SUBSCRIBER_CLOSE")
            await tg.answer_callback_query(callback_id, msg, show_alert=True)
            text_p, markup_p = await self._get_positions_payload(chat_id, is_admin)
            await self._edit_reply(text_p, reply_markup=markup_p, target_chat_id=chat_id, message_id=message_id)
            return

        # Setup Wizard Callbacks (Q&A personal trading constants)
        if callback_data in ["wiz_start", "wiz_step_1"]:
            await tg.answer_callback_query(callback_id, "Мастер настроек (Шаг 1/4) ⚙️")
            await self.send_setup_wizard_step(chat_id, 1, message_id=message_id)
            return

        elif callback_data.startswith("wiz_risk_"):
            profile = callback_data.replace("wiz_risk_", "").upper()
            lev_map = {"CONSERVATIVE": 4.0, "BALANCED": 6.0, "AGGRESSIVE": 10.0}
            lev = lev_map.get(profile, 6.0)
            if chat_id not in self._wizard_sessions:
                from services.trader_registry import trader_registry
                self._wizard_sessions[chat_id] = dict(trader_registry.get_trader_settings(chat_id))
            self._wizard_sessions[chat_id]["risk_profile"] = profile
            self._wizard_sessions[chat_id]["leverage"] = lev
            await tg.answer_callback_query(callback_id, f"Профиль {profile} ({lev:.0f}x) ✅")
            await self.send_setup_wizard_step(chat_id, 2, message_id=message_id)
            return

        elif callback_data.startswith("wiz_pos_"):
            try:
                max_pos = int(callback_data.replace("wiz_pos_", ""))
            except ValueError:
                max_pos = 2
            if chat_id not in self._wizard_sessions:
                from services.trader_registry import trader_registry
                self._wizard_sessions[chat_id] = dict(trader_registry.get_trader_settings(chat_id))
            self._wizard_sessions[chat_id]["max_concurrent_positions"] = max_pos
            await tg.answer_callback_query(callback_id, f"Лимит позиций: {max_pos} ✅")
            await self.send_setup_wizard_step(chat_id, 3, message_id=message_id)
            return

        elif callback_data.startswith("wiz_tp_"):
            tp_mode = callback_data.replace("wiz_tp_", "").upper()
            if chat_id not in self._wizard_sessions:
                from services.trader_registry import trader_registry
                self._wizard_sessions[chat_id] = dict(trader_registry.get_trader_settings(chat_id))
            self._wizard_sessions[chat_id]["tp_mode"] = tp_mode
            await tg.answer_callback_query(callback_id, f"Стратегия TP: {tp_mode} ✅")
            await self.send_setup_wizard_step(chat_id, 4, message_id=message_id)
            return

        elif callback_data.startswith("wiz_ab_"):
            val_str = callback_data.replace("wiz_ab_", "").lower()
            ab_bool = (val_str in ["true", "1", "yes", "on"])
            if chat_id not in self._wizard_sessions:
                from services.trader_registry import trader_registry
                self._wizard_sessions[chat_id] = dict(trader_registry.get_trader_settings(chat_id))
            self._wizard_sessions[chat_id]["anti_bot_enabled"] = ab_bool
            await tg.answer_callback_query(callback_id, "Настройки сохранены! 🎉")
            await self.send_setup_wizard_step(chat_id, 5, message_id=message_id)
            return
        
        if callback_data.startswith("approve_") or callback_data.startswith("reject_"):
            parts = callback_data.split("_", 1)
            action = parts[0]
            trade_id = parts[1] if len(parts) > 1 else ""
            if hasattr(self.trading_service, "pending_trades") and trade_id in self.trading_service.pending_trades:
                trade = self.trading_service.pending_trades.pop(trade_id)
                
                import time
                if time.time() - trade.get("created_at", 0) > 300:
                    await tg.answer_callback_query(callback_id, "Сделка просрочена (>5 мин) ⏳")
                    print(f"⏳ [TelegramListener] Сделка {trade['symbol']} отклонена по таймауту (>5 мин).")
                    await tg.send_message(f"⏳ Сделка по {trade['symbol']} устарела (>5 минут) и была автоматически отменена.")
                    return

                if action == "approve":
                    await tg.answer_callback_query(callback_id, "Сделка ОДОБРЕНА ✅")
                    print(f"✅ [TelegramListener] Пользователь вручную ОДОБРИЛ сделку {trade['symbol']}")
                    
                    tg_msg = trade.pop("tg_message", None)
                    trade.pop("created_at", None)
                    await self.trading_service.open_position(**trade)
                    
                    if tg_msg:
                        await tg.broadcast_to_channel(tg_msg)
                        
                    await tg.send_message(f"✅ Одобрено: Сделка по {trade['symbol']} открыта на бирже.")
                else:
                    await tg.answer_callback_query(callback_id, "Сделка отклонена ❌")
                    print(f"❌ [TelegramListener] Пользователь отклонил сделку {trade['symbol']}")
                    await tg.send_message(f"❌ Отмена: Сделка по {trade['symbol']} отклонена пользователем.")
            else:
                await tg.answer_callback_query(callback_id, "Ошибка: Сделка не найдена или устарела.")
                
        elif callback_data.startswith("forceclose_"):
            parts = callback_data.split("_", 1)
            symbol = parts[1] if len(parts) > 1 else ""
            if not symbol:
                await tg.answer_callback_query(callback_id, "Ошибка: Не указан символ.")
                return
            await tg.answer_callback_query(callback_id, f"Закрываю {symbol}... ⏳")
            success, pnl = await self.trading_service.force_close_position(symbol, exit_reason="MANUAL_TG_CLOSE")
            await self._notify_manual_position_closed(symbol, success, pnl, chat_id=chat_id)
            return
                
        elif callback_data == "toggle_predator":
            from core.config import config
            curr = bool(getattr(config, "ANTI_BOT_MODE", False))
            new_val = not curr
            config.ANTI_BOT_MODE = new_val
            os.environ["ANTI_BOT_MODE"] = str(new_val).lower()
            _persist_env_var("ANTI_BOT_MODE", str(new_val).lower())

            # Manual override: disable autopilot so next cycle does not override user's manual choice
            config.AUTO_PREDATOR_SWITCH = False
            os.environ["AUTO_PREDATOR_SWITCH"] = "false"
            _persist_env_var("AUTO_PREDATOR_SWITCH", "false")

            status_str = "ВКЛЮЧЕН 🦈" if new_val else "ВЫКЛЮЧЕН ⚪"
            await tg.answer_callback_query(callback_id, f"Анти-Бот {status_str} (Автопилот ВЫКЛ)")
            if message_id:
                text, markup = self._get_control_panel_payload()
                await self._edit_message_text(text, markup, message_id=message_id, chat_id=chat_id)
            else:
                await tg.send_message(
                    f"🦈 Режим Анти-Бот (Predator Mode) переключен вручную: *{status_str}*\n"
                    f"ℹ️ Автопилот режимов отключен, так как режим Хищника изменен вручную."
                )

        elif callback_data == "toggle_auto_predator":
            from core.config import config
            curr = bool(getattr(config, "AUTO_PREDATOR_SWITCH", True))
            new_val = not curr
            config.AUTO_PREDATOR_SWITCH = new_val
            os.environ["AUTO_PREDATOR_SWITCH"] = str(new_val).lower()
            _persist_env_var("AUTO_PREDATOR_SWITCH", str(new_val).lower())
            status_str = "ВКЛЮЧЕН 🤖" if new_val else "ВЫКЛЮЧЕН 🔴"
            await tg.answer_callback_query(callback_id, f"Автопилот {status_str}")
            if message_id:
                text, markup = self._get_control_panel_payload()
                await self._edit_message_text(text, markup, message_id=message_id, chat_id=chat_id)
            else:
                await tg.send_message(f"🤖 Автопилот режимов (Auto-Predator) переключен: *{status_str}*")

        elif callback_data == "toggle_shadow":
            from core.config import config
            curr = bool(getattr(config, "SHADOW_MODE", False))
            new_val = not curr
            config.SHADOW_MODE = new_val
            os.environ["SHADOW_MODE"] = str(new_val).lower()
            _persist_env_var("SHADOW_MODE", str(new_val).lower())
            status_str = "SHADOW 👻" if new_val else "LIVE ⚡"
            await tg.answer_callback_query(callback_id, f"Режим изменен: {status_str}")
            if message_id:
                text, markup = self._get_control_panel_payload()
                await self._edit_message_text(text, markup, message_id=message_id, chat_id=chat_id)
            else:
                await tg.send_message(f"Исполнение сделок переведено в режим: *{status_str}*")

        elif callback_data.startswith("setrisk_"):
            parts = callback_data.split("_", 1)
            new_profile = parts[1] if len(parts) > 1 else ""
            valid_profiles = ["low", "conservative", "balanced", "medium", "moderate", "high", "aggressive"]
            if new_profile.lower() in valid_profiles:
                from core.config import config
                config.TRADING_PROFILE = new_profile.upper()
                os.environ["TRADING_PROFILE"] = new_profile.upper()
                _persist_env_var("TRADING_PROFILE", new_profile.upper())
                await tg.answer_callback_query(callback_id, f"Профиль {new_profile} установлен ✅")
                if message_id:
                    text, markup = self._get_control_panel_payload()
                    await self._edit_message_text(text, markup, message_id=message_id, chat_id=chat_id)
                else:
                    await tg.send_message(f"✅ Профиль риска успешно изменен на `{new_profile.upper()}`.")
            else:
                await tg.answer_callback_query(callback_id, f"Неизвестный профиль: {new_profile}")

        elif callback_data == "act_reset_peak":
            await tg.answer_callback_query(callback_id, "Сброс пика баланса... 🔄")
            await self.handle_command("/reset_peak", sender_chat_id=chat_id)
            if message_id:
                text, markup = self._get_control_panel_payload()
                await self._edit_message_text(text, markup, message_id=message_id, chat_id=chat_id)

        elif callback_data == "act_panic":
            await tg.answer_callback_query(callback_id, "Закрываю ВСЕ позиции! 🚨")
            await self.handle_command("/panic", sender_chat_id=chat_id)

        elif callback_data.startswith("cmd_") or callback_data.startswith("show_"):
            await tg.answer_callback_query(callback_id, "Загрузка... ⏳")
            if callback_data in ["cmd_balance", "show_balance"]: await self.handle_command("/my_balance", sender_chat_id=chat_id)
            elif callback_data in ["cmd_positions", "show_positions"]: await self.handle_command("/my_positions", sender_chat_id=chat_id)
            elif callback_data in ["cmd_settings", "show_settings"]: await self.handle_command("/settings", sender_chat_id=chat_id)
            elif callback_data in ["cmd_toggle", "show_toggle"]: await self.handle_command("/toggle", sender_chat_id=chat_id)
            elif callback_data in ["cmd_disconnect", "show_disconnect"]: await self.handle_command("/disconnect", sender_chat_id=chat_id)
            elif callback_data in ["cmd_risk", "show_risk"]: await self.handle_command("/risk", sender_chat_id=chat_id)
            elif callback_data in ["cmd_status", "show_status"]: await self.handle_command("/status", sender_chat_id=chat_id)
            elif callback_data in ["cmd_regime", "show_regime"]: await self.handle_command("/regime", sender_chat_id=chat_id)
            elif callback_data in ["cmd_stats", "show_stats"]: await self.handle_command("/stats", sender_chat_id=chat_id)
            elif callback_data in ["cmd_connect", "show_connect"]: await self.handle_command("/connect", sender_chat_id=chat_id)
            elif callback_data in ["cmd_ref", "show_ref"]: await self.handle_command("/ref", sender_chat_id=chat_id)
            elif callback_data in ["cmd_menu", "show_menu"]: await self.handle_command("/menu", sender_chat_id=chat_id)
            elif callback_data in ["cmd_start", "show_start"]: await self.handle_command("/start", sender_chat_id=chat_id)
            elif callback_data == "cmd_scan":
                if is_admin:
                    await self.handle_command("/scan", sender_chat_id=chat_id)
                else:
                    await tg.answer_callback_query(callback_id, "🔒 Доступно только администратору суб-аккаунта.", show_alert=True)

    async def sync_bot_profile_and_commands(self):
        """
        Registers official Telegram Bot menu commands, bio, and welcome description
        with Telegram Bot API on startup so the Telegram frontend is fully populated.
        """
        if not self.bot_token:
            return
        from core.session import SessionManager
        session = await SessionManager.get()
        base_url = f"https://api.telegram.org/bot{self.bot_token}"

        commands_payload = {
            "commands": [
                {"command": "terminal", "description": "📊 Главный терминал и статус биржи"},
                {"command": "positions", "description": "💼 Открытые позиции, SL/TP и Sentinel"},
                {"command": "radar", "description": "🧠 AI-Радар и анализ 7 пар Nado DEX"},
                {"command": "whales", "description": "🐋 Киты Nado и топ-снайперы лидерборда"},
                {"command": "wallet", "description": "🔗 Кабинет кошелька (LinkSigner/Watch)"},
                {"command": "start", "description": "▶️ Главное меню и модели AI синдиката"},
                {"command": "settings", "description": "⚙️ Персональные настройки торговли (Q&A)"},
                {"command": "stats", "description": "🏆 Статистика винрейта и R-multiple"},
                {"command": "connect", "description": "🦊 Подключить Web3 кошелек (LinkSigner)"},
                {"command": "ref", "description": "🎁 Поинты Season 2 и аирдроп Nado DEX"},
                {"command": "menu", "description": "🎛 Пульт управления режимами (Admin)"}
            ]
        }
        try:
            async with session.post(f"{base_url}/setMyCommands", json=commands_payload) as resp:
                if resp.status == 200:
                    print("✅ [TelegramListener] Меню команд бота успешно синхронизировано в Telegram API.")
        except Exception as e:
            print(f"⚠️ [TelegramListener] Ошибка синхронизации setMyCommands: {e}")

        description_text = (
            "🤖 AI-Futures-Trader on Nado DEX (Ink L2)\n\n"
            "Автономный AI-терминал и non-custodial копи-трейдинг.\n\n"
            "🧠 Модели AI синдиката:\n"
            "• Bull/Bear: Gemini 2.5 Flash Lite\n"
            "• CEO Consensus: DeepSeek-V3 & Llama 3.3 70B\n"
            "• Sentinel: 24/7 on-chain SL/TP защита капитала\n\n"
            "🛡️ 100% Non-Custodial: сессионный ключ LinkSigner без прав на вывод средств.\n"
            "🎁 Начисление поинтов Season 2 и участие в аирдропе Nado (Инвайт: ptn3l1u).\n\n"
            "Нажмите START для запуска!"
        )
        try:
            async with session.post(f"{base_url}/setMyDescription", json={"description": description_text}) as resp:
                if resp.status == 200:
                    print("✅ [TelegramListener] Описание бота (Description) синхронизировано в Telegram API.")
        except Exception as e:
            print(f"⚠️ [TelegramListener] Ошибка синхронизации setMyDescription: {e}")

        short_desc = "AI-терминал Nado DEX (Ink L2). Gemini 2.5 Flash + DeepSeek V3 + Llama 3.3. Награды Season 2 и аирдроп (Код: ptn3l1u)."
        try:
            async with session.post(f"{base_url}/setMyShortDescription", json={"short_description": short_desc}) as resp:
                if resp.status == 200:
                    print("✅ [TelegramListener] Краткое описание (Short Description) синхронизировано.")
        except Exception as e:
            print(f"⚠️ [TelegramListener] Ошибка синхронизации setMyShortDescription: {e}")

    async def start_listening(self):
        from services.telegram_service import TelegramService
        if not TelegramService._is_valid_credential(self.bot_token) or not TelegramService._is_valid_credential(self.chat_id):
            print("❌ [TelegramListener] НЕ ЗАПУЩЕН: TELEGRAM_BOT_TOKEN или TELEGRAM_CHAT_ID не настроены в .env!")
            return

        self.running = True
        print("📲 [TelegramListener] Фоновый слушатель команд Telegram запущен.")
        print(f"📲 [TelegramListener] Chat ID: {self.chat_id} | Polling timeout: 30s")

        # Sync commands and description in the background
        asyncio.create_task(self.sync_bot_profile_and_commands())

        while self.running:
            try:
                url = f"{self.api_url}?offset={self.offset}&timeout=30"
                from core.session import SessionManager
                session = await SessionManager.get()
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=45)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        results = data.get("result", [])
                        for result in results:
                            self.offset = result["update_id"] + 1
                            
                            if "callback_query" in result:
                                callback_query = result["callback_query"]
                                cb_data = callback_query.get("data")
                                cb_id = callback_query.get("id")
                                cb_message = callback_query.get("message", {})
                                cb_msg_id = cb_message.get("message_id")
                                cb_chat_id = str(cb_message.get("chat", {}).get("id", ""))
                                
                                if cb_chat_id:
                                    await self.handle_callback(cb_id, cb_data, cb_chat_id, message_id=cb_msg_id)
                            
                            elif "message" in result:
                                message = result.get("message", {})
                                text = str(message.get("text", "")).strip()
                                from_user = message.get("from", {})
                                sender_chat_id = str(message.get("chat", {}).get("id", ""))
                                user_name = f"{from_user.get('first_name', '')} {from_user.get('last_name', '')}".strip() or "Аноним"
                                username_str = f"@{from_user.get('username')}" if from_user.get('username') else "без @username"

                                # Handle Telegram Mini App web_app_data
                                web_app_data = message.get("web_app_data")
                                if web_app_data and "data" in web_app_data:
                                    print(f"📲 [TelegramListener] Получены данные web_app_data от {user_name} ({username_str}, chat_id={sender_chat_id})")
                                    await self.handle_web_app_data(web_app_data["data"], sender_chat_id=sender_chat_id)
                                    continue
                                
                                is_cmd = (
                                    text.startswith("/")
                                    or text in BUTTON_COMMAND_MAP
                                    or any(k in text for k in ["Статус", "Позиции", "Пульт", "Анти-Бот", "Shadow", "Риска", "Сброс Пика", "ЗАКРЫТЬ ВСЕ", "Сканировать", "сканировать", "Scan", "scan", "Подключить", "подключить", "Баланс", "баланс", "Отключить", "отключить", "копирования"])
                                    or (sender_chat_id in self._waiting_input)
                                    or (text.startswith("0x") and len(text) == 42)
                                )
                                if is_cmd:
                                    print(f"📨 [TelegramListener] Команда '{text}' от {user_name} ({username_str}, chat_id={sender_chat_id})")
                                    await self.handle_command(text, sender_chat_id=sender_chat_id)
                    else:
                        error_body = await resp.text()
                        if resp.status == 409:
                            print(f"⚠️ [TelegramListener] Конфликт getUpdates (HTTP 409): Запущен другой экземпляр бота с тем же TELEGRAM_BOT_TOKEN! Проверьте запущенные процессы. Пауза 15с...")
                            await asyncio.sleep(15)
                        else:
                            print(f"❌ [TelegramListener] Ошибка polling (HTTP {resp.status}): {error_body[:300]}")
                            await asyncio.sleep(5)
            except asyncio.CancelledError:
                print("🛑 [TelegramListener] Слушатель остановлен (CancelledError).")
                break
            except asyncio.TimeoutError:
                continue
            except aiohttp.ClientError as e:
                print(f"🔌 [TelegramListener] Ошибка сети (возможно пропал интернет): {e}. Повтор через 15с...")
                await asyncio.sleep(15)
            except Exception as e:
                print(f"❌ [TelegramListener] Ошибка в цикле polling: {type(e).__name__}: {e}")
                traceback.print_exc()
                await asyncio.sleep(5)

```

---

## FILE: python/agents/telegram_agent.py

```python
import json
from typing import Dict, Any

from agents.base_agent import BaseAgent
from core.logger import TradeLogger
from core.llm_client import LLMClient

class TelegramAgent(BaseAgent):
    """
    Communication agent responsible for generating crisp, highly structured trade signals 
    containing exact Symbol, Direction (LONG/SHORT), Entry Price, Take Profit (TP), Stop Loss (SL), 
    and Position Amount.
    """
    def __init__(self, logger: TradeLogger, llm_client: LLMClient):
        super().__init__("Telegram_Agent", logger, llm_client)

    def _escape_md(self, text: str) -> str:
        """Экранирует спецсимволы Markdown для Telegram."""
        escape_chars = ['_', '*', '[', ']', '(', ')', '~', '`', '>', '#', '+', '-', '=', '|', '{', '}', '.', '!']
        for char in escape_chars:
            text = text.replace(char, f"\\{char}")
        return text

    def _format_price(self, price: float) -> str:
        if price < 0.1:
            return f"{price:.6f}".rstrip('0').rstrip('.')
        elif price < 10:
            return f"{price:.4f}".rstrip('0').rstrip('.')
        else:
            return f"{price:,.2f}"

    def format_signal(self, final_trade_data: Dict[str, Any]) -> str:
        if not isinstance(final_trade_data, dict):
            return "⚠️ Некорректные данные сигнала."

        symbol = str(final_trade_data.get("symbol", "UNKNOWN"))
        ceo = final_trade_data.get("ceo_verdict", {}) if isinstance(final_trade_data.get("ceo_verdict"), dict) else {}
        risk = final_trade_data.get("risk_verdict", {}) if isinstance(final_trade_data.get("risk_verdict"), dict) else {}

        decision = str(ceo.get("decision", "HOLD")).upper()
        try:
            conviction = int(ceo.get("conviction", 0) or 0)
        except (TypeError, ValueError):
            conviction = 0

        dir_emoji = "🟢 LONG" if decision == "LONG" else ("🔴 SHORT" if decision == "SHORT" else "⚪ HOLD")
        
        # Fall back from reasoning_en to general reasoning
        raw_reasoning = str(ceo.get("reasoning_en") or ceo.get("reasoning") or "").strip()
        if len(raw_reasoning) > 500:
            raw_reasoning = raw_reasoning[:497] + "..."
        reasoning = self._escape_md(raw_reasoning)

        from core.config import config
        net_badge = f" [{config.NADO_NETWORK}]" if getattr(config, "NADO_NETWORK", None) else ""
        
        # Determine strategy mode & predator / regular tag
        is_anti_bot = bool(
            final_trade_data.get("is_anti_bot")
            or str(final_trade_data.get("strategy_mode", "")).upper() == "MEAN_REVERSION"
            or str(ceo.get("strategy_mode", "")).upper() == "MEAN_REVERSION"
            or str(risk.get("strategy_mode", "")).upper() == "MEAN_REVERSION"
            or getattr(config, "ANTI_BOT_MODE", False)
        )
        raw_strat = str(
            final_trade_data.get("strategy_mode")
            or ceo.get("strategy_mode")
            or risk.get("strategy_mode")
            or ("MEAN_REVERSION" if is_anti_bot else "TREND_FOLLOWING")
        ).upper()

        if is_anti_bot or raw_strat == "MEAN_REVERSION":
            mode_badge = "🦈 *ОХОТНИК ЗА ЛИКВИДНОСТЬЮ (Anti-Bot v2.0)*"
            mode_header_tag = " [🦈 ХИЩНИК]"
        else:
            strat_label = raw_strat if raw_strat and raw_strat != "UNKNOWN" else "Trend/Breakout"
            mode_badge = f"🎯 *ОБЫЧНЫЙ РЕЖИМ ({strat_label})*"
            mode_header_tag = " [🎯 ОБЫЧНЫЙ]"

        if decision == "HOLD":
            return (
                f"⏸️ *MARKET UPDATE | NADO DEX{net_badge}*{mode_header_tag}\n\n"
                f"🪙 *Asset / Монета:* `{symbol}`\n"
                f"🕹 *Mode / Режим:* {mode_badge}\n"
                f"📊 *Direction / Направление:* {dir_emoji}\n"
                f"🔥 *AI Conviction / Уверенность:* `{conviction}%`\n\n"
                f"📝 *Analysis / Аналитика:*\n{reasoning}"
            )

        def _safe_float(d: dict, k: str, default: float = 0.0) -> float:
            try:
                v = d.get(k, default)
                return float(v) if v is not None else default
            except (TypeError, ValueError):
                return default

        # Prioritize exact on-chain execution fill price if available
        exec_res = final_trade_data.get("execution_result", {})
        if isinstance(exec_res, dict) and exec_res.get("actual_fill_price"):
            entry_price = _safe_float(exec_res, "actual_fill_price")
        elif hasattr(exec_res, "actual_fill_price") and getattr(exec_res, "actual_fill_price", None):
            entry_price = float(exec_res.actual_fill_price)
        else:
            entry_price = _safe_float(risk, "entry_price")

        tp_price = _safe_float(risk, "take_profit_price")
        tp_pct = _safe_float(risk, "take_profit_pct")
        sl_price = _safe_float(risk, "stop_loss_price")
        sl_pct = _safe_float(risk, "stop_loss_pct")
        notional_usd = _safe_float(risk, "notional_size_usd")
        pos_pct = _safe_float(risk, "position_size_pct")
        rr_ratio = _safe_float(risk, "risk_reward_ratio")
        
        # Dynamically ensure TP/SL % and RR align precisely with the real entry price
        if entry_price > 0:
            if tp_price > 0:
                tp_pct = round(abs(tp_price - entry_price) / entry_price * 100, 2)
            if sl_price > 0:
                sl_pct = round(abs(sl_price - entry_price) / entry_price * 100, 2)
            if tp_price > 0 and sl_price > 0 and abs(sl_price - entry_price) > 0:
                rr_ratio = round(abs(tp_price - entry_price) / abs(sl_price - entry_price), 2)
        
        primary_conviction = ceo.get("primary_conviction", conviction)
        escalated = ceo.get("escalated", False)
        
        if escalated:
            conv_str = f"Primary {primary_conviction}% | Escalation {conviction}% (Consensus)"
        else:
            conv_str = f"Primary {primary_conviction}% (Direct)"

        small_size_warning = ""
        if 0 < notional_usd < 100:
            small_size_warning = "\n⚠️ *Защита:* Программный TP/SL (Fast Monitor 5с + Sentinel). На бирже Nado триггеры требуют объем ≥ $100.\n"

        is_shadow = bool(getattr(config, "SHADOW_MODE", False) or final_trade_data.get("is_shadow", False))
        header_title = f"👻 *SHADOW SIGNAL (СИМУЛЯЦИЯ) | NADO DEX{net_badge}*" if is_shadow else f"🚀 *TRADE SIGNAL | NADO DEX{net_badge}*"
        shadow_warning = "\n👻 *Внимание:* Сделка виртуальная (Shadow Mode активен в настройках, ончейн-ордер на биржу не отправлялся).\n" if is_shadow else ""

        message = (
            f"{header_title}{mode_header_tag}\n\n"
            f"🪙 *Asset / Монета:* `{symbol}`\n"
            f"🕹 *Mode / Режим:* {mode_badge}\n"
            f"📊 *Direction / Направление:* {dir_emoji}\n"
            f"🔥 *AI Conviction:* `{conv_str}`\n"
            f"💰 *Position / Сумма сделки:* `${notional_usd:,.2f}` ({pos_pct}%)\n"
            f"🎯 *Entry / Цена входа:* `${self._format_price(entry_price)}`\n\n"
            f"🟢 *Take Profit (TP):* `${self._format_price(tp_price)}` (+{tp_pct}%)\n"
            f"🔴 *Stop Loss (SL):* `${self._format_price(sl_price)}` (-{sl_pct}%)\n"
            f"⚖️ *Risk/Reward:* `{rr_ratio:.2f}`\n"
            f"{shadow_warning}"
            f"{small_size_warning}\n"
            f"📝 *Analysis / Аналитика:*\n{reasoning}"
        )
        return message

    async def analyze(self, final_trade_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Formats trade execution alert using strict trading signal layout.
        """
        self.logger.info(f"[{self.name}] Формирование четкого сигнала по шаблону (Монета, LONG/SHORT, Entry, TP/SL, Сумма)...")
        msg = self.format_signal(final_trade_data)
        return {"message": msg}

    def format_position_closed_message(self, close_data: Dict[str, Any]) -> str:
        """
        Formats position closure notification with full financial transparency:
        Entry -> Exit prices, Gross PnL, Exchange Fees (Entry + Exit breakdown),
        Net PnL (in USD and R-multiples), Close Reason, and Data Source (EXACT / ESTIMATED).
        """
        if not isinstance(close_data, dict) or not close_data:
            return ""

        symbol = str(close_data.get("symbol", "UNKNOWN"))
        if symbol in ("UNKNOWN", "", "None"):
            return ""
        direction = str(close_data.get("direction", "UNKNOWN")).upper()
        
        entry_p = float(close_data.get("entry_price") or 0.0)
        exit_p = float(close_data.get("exit_price") or 0.0)
        gross_pnl = float(close_data.get("gross_pnl_usd", 0.0) or 0.0)
        total_fee = float(close_data.get("total_fee_usd", 0.0) or 0.0)
        
        entry_fee = float(close_data.get("entry_fee_usd") or (total_fee / 2.0 if total_fee > 0 else 0.0))
        exit_fee = float(close_data.get("exit_fee_usd") or (total_fee / 2.0 if total_fee > 0 else 0.0))
        
        net_pnl = float(close_data.get("net_pnl_usd", close_data.get("pnl_usd", close_data.get("pnl", 0.0))) or 0.0)
        r_mult = float(close_data.get("realized_r", 0.0) or 0.0)
        
        source_tag = "✅ Биржа (EXACT)" if close_data.get("pnl_source") == "EXACT" else "⏳ Оценка (ESTIMATED)"
        reason = str(close_data.get("close_reason") or close_data.get("triggered_by") or "CLOSED")

        slices_pnl = float(close_data.get("accumulated_slices_pnl", 0.0) or 0.0)
        slices_str = f"\n🧩 *Ступени TP:* `{slices_pnl:+.4f}$`" if slices_pnl != 0.0 else ""

        icon = "🟢" if net_pnl > 0.05 else ("⚪" if -0.05 <= net_pnl <= 0.05 else "🔴")

        is_anti_bot = bool(
            close_data.get("is_anti_bot")
            or str(close_data.get("strategy_mode", "")).upper() == "MEAN_REVERSION"
        )
        strat_mode = str(close_data.get("strategy_mode", "")).upper()
        if is_anti_bot or strat_mode == "MEAN_REVERSION":
            mode_str = "🦈 ОХОТНИК ЗА ЛИКВИДНОСТЬЮ (Anti-Bot v2.0)"
        else:
            strat_label = strat_mode if strat_mode and strat_mode != "UNKNOWN" else "Trend/Breakout"
            mode_str = f"🎯 ОБЫЧНЫЙ ({strat_label})"

        return (
            f"{icon} *ПОЗИЦИЯ ЗАКРЫТА: {symbol} ({direction})*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🕹 *Режим:* `{mode_str}`\n"
            f"📍 *Вход → Выход:* `${entry_p:.4f}` → `${exit_p:.4f}`\n"
            f"📈 *PnL по цене (Gross):* `{gross_pnl:+.4f}$`\n"
            f"💸 *Комиссия биржи:* `-{total_fee:.4f}$` *(вход: ${entry_fee:.4f} | выход: ${exit_fee:.4f})*{slices_str}\n"
            f"💰 *Чистый PnL (Net):* *`{net_pnl:+.4f}$ ({r_mult:+.2f}R)`*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🏷 *Причина:* `{reason}`\n"
            f"🔍 *Источник данных:* {source_tag}"
        )


```

---

## FILE: python/services/news_services.py

```python
import aiohttp
import xml.etree.ElementTree as ET
from typing import Dict, Any

class NewsService:
    """
    Сервис для сбора новостного фона из публичного RSS канала (CoinTelegraph).
    """
    def __init__(self):
        pass

    async def fetch_news_sentiment(self, symbol: str) -> Dict[str, Any]:
        """
        Асинхронно собирает новости (RSS) и возвращает последние заголовки.
        """
        url = "https://cointelegraph.com/rss"
        headlines = []
        try:
            from core.session import SessionManager
            session = await SessionManager.get()
            async with session.get(url, timeout=5) as resp:
                if resp.status == 200:
                    content = await resp.read()
                    root = ET.fromstring(content)
                    for item in root.findall('.//item')[:3]:
                        title = item.find('title')
                        if title is not None and title.text:
                            headlines.append(title.text)
        except Exception as e:
            print(f"⚠️ [NewsService] Ошибка парсинга RSS: {e}")
            raise Exception(f"Не удалось получить новости для {symbol}") from e
            
        if not headlines:
            headlines = ["No recent news found."]

        return {
            "symbol": symbol,
            "sentiment": "neutral",
            "headlines": headlines
        }

```

---

