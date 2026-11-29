from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional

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
        tp_price: Optional[float], 
        sl_price: float, 
        leverage: int, 
        original_thesis: str = "", 
        contracts: float = 0.0, 
        atr_value: float = 0.0,
        max_slippage_pct: Optional[float] = None,
        approved_risk_usd: float = 0.0,
        taker_fee_pct: float = 0.0005,
        **kwargs: Any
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
        
    async def emergency_protect_risk_breach(
        self,
        symbol: str,
        approved_risk: float = 0.0,
        actual_risk: float = 0.0,
        reason: Optional[str] = None,
        contracts: Optional[float] = None,
    ) -> tuple:
        """Emergency handler when post-fill actual risk violates approved risk budget. Returns (success_bool, pnl)."""
        return await self.force_close_position(symbol, bypass_check=True)

    @abstractmethod
    async def sync_with_exchange(self) -> None:
        """Synchronizes local state with exchange state (e.g. dropped orders, manual closes)."""
        pass
