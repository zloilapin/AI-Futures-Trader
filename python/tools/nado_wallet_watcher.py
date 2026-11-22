#!/usr/bin/env python3
"""
Nado DEX Multi-Wallet Watcher
Tracks executed orders and position changes for multiple target Nado DEX wallets / subaccounts.
Sends real-time HTML notifications to Telegram with per-trader attribution.

Default config: data/memory/watched_wallets.json (6 tracked traders)
State file:     data/memory/watched_wallet_state.json
"""

import os
import sys
import time
import json
import asyncio
import logging
import argparse
import urllib.request
import urllib.parse
from typing import Dict, Any, List, Optional

# Ensure project python root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.nado_helper import create_configured_nado_client
from nado_protocol.utils.bytes32 import subaccount_to_hex
from nado_protocol.indexer_client.types.query import IndexerSubaccountHistoricalOrdersParams

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [WalletWatcher] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("WalletWatcher")

DEFAULT_CONFIG_FILE = os.path.join(PROJECT_ROOT, "..", "data", "memory", "watched_wallets.json")
DEFAULT_STATE_FILE = os.path.join(PROJECT_ROOT, "..", "data", "memory", "watched_wallet_state.json")
DEFAULT_SUBACCOUNT_NAME = "default"


def load_env_telegram() -> tuple[str, str]:
    """Load Telegram token and chat_id from .env"""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    
    if not token or not chat_id:
        env_path = os.path.join(PROJECT_ROOT, "..", ".env")
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k == "TELEGRAM_BOT_TOKEN" and not token:
                        token = v
                    elif k == "TELEGRAM_CHAT_ID" and not chat_id:
                        chat_id = v
    return token, chat_id


def send_telegram_sync(text: str, token: str, chat_id: str, dry_run: bool = False) -> bool:
    """Send HTML message to Telegram (synchronous with retry)."""
    if dry_run or not token or not chat_id:
        logger.info(f"[DRY-RUN / NO_TG] Would send Telegram message:\n{text}")
        return True

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"}
    )
    
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                if res.get("ok"):
                    return True
                logger.warning(f"Telegram API error (attempt {attempt}): {res}")
        except Exception as e:
            logger.warning(f"Failed to send Telegram message (attempt {attempt}): {e}")
            time.sleep(1.0)
    return False


async def send_telegram(text: str, token: str, chat_id: str, dry_run: bool = False) -> bool:
    """Asynchronous wrapper for send_telegram_sync."""
    return await asyncio.to_thread(send_telegram_sync, text, token, chat_id, dry_run)


class WalletTarget:
    def __init__(self, name: str, address: str, subaccount_name: str = DEFAULT_SUBACCOUNT_NAME):
        self.name = name.strip()
        self.address = address.strip().lower()
        self.subaccount_name = subaccount_name.strip()
        
        if len(self.address) == 66 and self.address.startswith("0x"):
            self.subaccount_hex = self.address
        else:
            self.subaccount_hex = subaccount_to_hex(self.address, self.subaccount_name)
            
        self.short_addr = f"{self.address[:6]}...{self.address[-4:]}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "address": self.address,
            "subaccount_name": self.subaccount_name,
            "subaccount_hex": self.subaccount_hex
        }


class NadoMultiWalletWatcher:
    def __init__(
        self,
        targets: List[WalletTarget],
        interval: int = 15,
        state_file: str = DEFAULT_STATE_FILE,
        dry_run: bool = False
    ):
        self.targets = targets
        self.interval = max(5, interval)
        self.state_file = os.path.abspath(state_file)
        self.dry_run = dry_run
        
        self.tg_token, self.tg_chat_id = load_env_telegram()
        self.client = None
        self.product_map: Dict[int, str] = {}
        
        # Per-wallet state: { address_lower: WalletStateDict }
        self.wallet_states: Dict[str, Dict[str, Any]] = {}
        self.running = False

    def _init_empty_wallet_state(self, target: WalletTarget) -> Dict[str, Any]:
        return {
            "name": target.name,
            "address": target.address,
            "subaccount_name": target.subaccount_name,
            "subaccount_hex": target.subaccount_hex,
            "last_submission_idx": 0,
            "processed_digests": [],
            "positions": {},
            "initial_snapshot_done": False,
            "last_poll_time": None
        }

    def load_state(self):
        """Loads state from JSON file with migration support for legacy single-wallet format."""
        # Initialize default empty state for all targets
        for t in self.targets:
            self.wallet_states[t.address] = self._init_empty_wallet_state(t)

        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    
                # New multi-wallet format: data["wallets"]
                if "wallets" in data and isinstance(data["wallets"], dict):
                    for addr, w_state in data["wallets"].items():
                        addr_norm = addr.lower()
                        if addr_norm in self.wallet_states:
                            self.wallet_states[addr_norm]["last_submission_idx"] = int(w_state.get("last_submission_idx", 0))
                            self.wallet_states[addr_norm]["processed_digests"] = list(w_state.get("processed_digests", []))
                            raw_pos = w_state.get("positions", {})
                            self.wallet_states[addr_norm]["positions"] = {int(k): v for k, v in raw_pos.items()}
                            self.wallet_states[addr_norm]["initial_snapshot_done"] = bool(w_state.get("initial_snapshot_done", False))
                            self.wallet_states[addr_norm]["last_poll_time"] = w_state.get("last_poll_time")
                    logger.info(f"Loaded multi-wallet state for {len(self.wallet_states)} targets from {self.state_file}")

                # Legacy single-wallet format migration: data["address"]
                elif "address" in data:
                    legacy_addr = data["address"].lower()
                    if legacy_addr in self.wallet_states:
                        self.wallet_states[legacy_addr]["last_submission_idx"] = int(data.get("last_submission_idx", 0))
                        self.wallet_states[legacy_addr]["processed_digests"] = list(data.get("processed_digests", []))
                        raw_pos = data.get("positions", {})
                        self.wallet_states[legacy_addr]["positions"] = {int(k): v for k, v in raw_pos.items()}
                        self.wallet_states[legacy_addr]["initial_snapshot_done"] = bool(data.get("initial_snapshot_done", False))
                        self.wallet_states[legacy_addr]["last_poll_time"] = data.get("last_poll_time")
                        logger.info(f"Migrated legacy single-wallet state for {legacy_addr} into multi-wallet state")
            except Exception as e:
                logger.warning(f"Error loading state from {self.state_file}: {e}")

    def save_state(self):
        """Saves current state dictionary to JSON file."""
        os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
        try:
            wallets_out = {}
            for addr, ws in self.wallet_states.items():
                recent_digests = ws.get("processed_digests", [])[-1000:]
                wallets_out[addr] = {
                    "name": ws["name"],
                    "address": ws["address"],
                    "subaccount_name": ws["subaccount_name"],
                    "subaccount_hex": ws["subaccount_hex"],
                    "last_submission_idx": ws["last_submission_idx"],
                    "processed_digests": recent_digests,
                    "positions": {str(k): v for k, v in ws.get("positions", {}).items()},
                    "initial_snapshot_done": ws.get("initial_snapshot_done", False),
                    "last_poll_time": ws.get("last_poll_time")
                }

            data = {
                "wallets": wallets_out,
                "total_targets": len(self.targets),
                "last_poll_ts": time.time(),
                "last_poll_time": time.strftime("%Y-%m-%d %H:%M:%S MSK")
            }
            tmp_path = self.state_file + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, self.state_file)
        except Exception as e:
            logger.error(f"Failed to save state to {self.state_file}: {e}")

    async def initialize(self):
        """Initializes Nado client and loads product map."""
        logger.info(f"Initializing Nado client for MAINNET...")
        self.client = await asyncio.to_thread(create_configured_nado_client, "MAINNET", None)
        
        # Load products
        symbols = await asyncio.to_thread(self.client.market.get_all_product_symbols)
        self.product_map = {s.product_id: s.symbol for s in symbols}
        logger.info(f"Loaded {len(self.product_map)} products from Nado DEX.")
        
        # Load persisted state
        self.load_state()

    def _extract_positions_from_summary(self, summary) -> Dict[int, Dict[str, Any]]:
        """Extracts active non-zero perp positions from SubaccountInfoData."""
        positions = {}
        for pb in summary.perp_balances:
            raw_amt = pb.balance.amount
            amount = float(raw_amt) / 1e18
            v_quote = float(pb.balance.v_quote_balance) / 1e18
            
            # Position is considered open if amount > 1e-6 contracts
            if abs(amount) > 1e-6:
                pid = pb.product_id
                sym = self.product_map.get(pid, f"PID-{pid}")
                entry_price = abs(v_quote / amount) if amount != 0 else 0.0
                direction = "LONG" if amount > 0 else "SHORT"
                notional = abs(amount * entry_price)
                
                positions[pid] = {
                    "product_id": pid,
                    "symbol": sym,
                    "amount": amount,
                    "v_quote": v_quote,
                    "entry_price": entry_price,
                    "direction": direction,
                    "notional_usd": notional
                }
        return positions

    async def _fetch_historical_orders(self, subaccount_hex: str, limit: int = 25) -> List[Any]:
        """Fetches latest historical orders for a subaccount."""
        params = IndexerSubaccountHistoricalOrdersParams(
            subaccounts=[subaccount_hex],
            limit=limit
        )
        res = await asyncio.to_thread(self.client.market.get_subaccount_historical_orders, params)
        return res.orders or []

    async def do_initial_snapshots_if_needed(self):
        """
        Performs initial state snapshot for any target that hasn't completed it yet.
        Sends ONE consolidated Telegram notification covering all tracked traders.
        """
        pending_targets = [t for t in self.targets if not self.wallet_states[t.address].get("initial_snapshot_done")]
        
        if not pending_targets:
            logger.info("All targets already have initial snapshots. Resuming polling directly.")
            return

        logger.info(f"Taking initial snapshot for {len(pending_targets)} new / uninitialized targets...")

        for target in pending_targets:
            ws = self.wallet_states[target.address]
            try:
                summary = await asyncio.to_thread(
                    self.client.subaccount.get_engine_subaccount_summary,
                    target.subaccount_hex
                )
                ws["positions"] = self._extract_positions_from_summary(summary)
                
                orders = await self._fetch_historical_orders(target.subaccount_hex, limit=30)
                max_idx = 0
                digests_set = set(ws.get("processed_digests", []))
                for o in orders:
                    idx = int(o.submission_idx or 0)
                    if idx > max_idx:
                        max_idx = idx
                    if o.digest:
                        digests_set.add(o.digest)
                        
                ws["last_submission_idx"] = max_idx
                ws["processed_digests"] = list(digests_set)
                ws["initial_snapshot_done"] = True
                ws["last_poll_time"] = time.strftime("%Y-%m-%d %H:%M:%S MSK")
                logger.info(
                    f"Snapshot done for {target.name}: last_idx={max_idx}, "
                    f"positions={len(ws['positions'])}, digests={len(digests_set)}"
                )
            except Exception as e:
                logger.error(f"Error taking snapshot for {target.name} ({target.address}): {e}")

            # Soft delay between snapshots
            await asyncio.sleep(0.4)

        self.save_state()

        # Build ONE consolidated Telegram message for all 6 traders
        trader_blocks = []
        for i, target in enumerate(self.targets, 1):
            ws = self.wallet_states[target.address]
            positions = ws.get("positions", {})
            pos_lines = []
            if positions:
                for pid, pos in positions.items():
                    emoji_dir = "🟢 LONG" if pos["direction"] == "LONG" else "🔴 SHORT"
                    pos_lines.append(
                        f"   • <b>{pos['symbol']}</b>: {emoji_dir} | "
                        f"<code>{abs(pos['amount']):.4f}</code> (${pos['notional_usd']:,.2f}) @ "
                        f"<code>${pos['entry_price']:,.4f}</code>"
                    )
            else:
                pos_lines.append("   • <i>Нет открытых позиций (Flat / кэш)</i>")

            block = (
                f"{i}. 🐋 <b>{target.name}</b> (<code>{target.short_addr}</code>):\n" +
                "\n".join(pos_lines)
            )
            trader_blocks.append(block)

        start_msg = (
            f"👀 <b>Nado DEX Multi-Wallet Watcher Запущен</b>\n\n"
            f"🎯 <b>Отслеживаемые трейдеры ({len(self.targets)}):</b>\n\n" +
            "\n\n".join(trader_blocks) +
            f"\n\n⏱️ <b>Интервал опроса:</b> {self.interval}с (задержка 0.4с между кошельками)\n"
            f"🛡️ <b>Режим:</b> Без спама историей, real-time алерты новых сделок"
        )

        await send_telegram(start_msg, self.tg_token, self.tg_chat_id, self.dry_run)
        logger.info("Consolidated startup notification sent to Telegram.")

    async def poll_target(self, target: WalletTarget):
        """Polls a single wallet target for new executions and position updates."""
        ws = self.wallet_states[target.address]
        
        # 1. Fetch current on-chain subaccount summary
        summary = await asyncio.to_thread(
            self.client.subaccount.get_engine_subaccount_summary,
            target.subaccount_hex
        )
        new_positions = self._extract_positions_from_summary(summary)
        
        # 2. Fetch historical orders
        orders = await self._fetch_historical_orders(target.subaccount_hex, limit=25)
        
        last_idx = ws.get("last_submission_idx", 0)
        seen_digests = set(ws.get("processed_digests", []))
        
        new_orders = []
        for o in orders:
            idx = int(o.submission_idx or 0)
            if idx > last_idx and o.digest not in seen_digests:
                new_orders.append(o)
                
        # Sort chronologically by submission_idx
        new_orders.sort(key=lambda x: int(x.submission_idx or 0))
        
        if new_orders:
            logger.info(f"⚡ Detected {len(new_orders)} NEW executed orders for {target.name} ({target.short_addr})!")
            
            for o in new_orders:
                pid = o.product_id
                sym = self.product_map.get(pid, f"PID-{pid}")
                
                base_filled = float(o.base_filled or o.amount or 0) / 1e18
                quote_filled = float(o.quote_filled or 0) / 1e18
                fee_usd = float(o.fee or 0) / 1e18
                
                price = float(o.price_x18 or 0) / 1e18
                if price <= 0 and abs(base_filled) > 0:
                    price = abs(quote_filled / base_filled)
                notional_usd = abs(quote_filled) if abs(quote_filled) > 0 else abs(base_filled * price)
                
                # Classify action compared to previous position
                prev_pos = ws.get("positions", {}).get(pid)
                prev_amt = prev_pos["amount"] if prev_pos else 0.0
                new_pos = new_positions.get(pid)
                new_amt = new_pos["amount"] if new_pos else 0.0
                
                action = "TRADE"
                side_tag = "OPEN LONG" if base_filled > 0 else "OPEN SHORT"
                dir_label = "🟢 LONG" if base_filled > 0 else "🔴 SHORT"
                
                if abs(prev_amt) < 1e-6:
                    action = "OPEN"
                    side_tag = "OPEN LONG" if base_filled > 0 else "OPEN SHORT"
                    dir_label = "🟢 LONG" if base_filled > 0 else "🔴 SHORT"
                elif abs(new_amt) < 1e-6:
                    action = "CLOSE"
                    side_tag = "CLOSE LONG" if prev_amt > 0 else "CLOSE SHORT"
                    dir_label = "🟢 LONG (CLOSE)" if prev_amt > 0 else "🔴 SHORT (CLOSE)"
                elif (prev_amt > 0 and base_filled > 0) or (prev_amt < 0 and base_filled < 0):
                    action = "INCREASE"
                    side_tag = "ADD LONG" if new_amt > 0 else "ADD SHORT"
                    dir_label = "🟢 LONG (ADD)" if new_amt > 0 else "🔴 SHORT (ADD)"
                elif (prev_amt > 0 and base_filled < 0) or (prev_amt < 0 and base_filled > 0):
                    if (prev_amt > 0 and new_amt < 0) or (prev_amt < 0 and new_amt > 0):
                        action = "FLIP & REVERSE"
                        side_tag = "FLIP POSITION"
                        dir_label = "🔄 FLIP"
                    else:
                        action = "REDUCE"
                        side_tag = "PARTIAL CLOSE LONG" if prev_amt > 0 else "PARTIAL CLOSE SHORT"
                        dir_label = "🟢 LONG (PARTIAL CLOSE)" if prev_amt > 0 else "🔴 SHORT (PARTIAL CLOSE)"

                # Current final position block
                if new_pos and abs(new_amt) > 1e-6:
                    pos_summary_line = (
                        f"• Направление: {'🟢 LONG' if new_amt > 0 else '🔴 SHORT'}\n"
                        f"• Размер: <code>{abs(new_amt):,.4f}</code> контр. (${new_pos['notional_usd']:,.2f})\n"
                        f"• Ср. цена входа: <code>${new_pos['entry_price']:,.4f}</code>"
                    )
                else:
                    pos_summary_line = "• Позиция: <b>ЗАКРЫТА (FLAT)</b>"

                # Header with clear trader tag
                header_line = f"🐋 <b>{target.name}</b> (<code>{target.short_addr}</code>) | {dir_label} <b>#{sym}</b>"

                tx_msg = (
                    f"{header_line}\n\n"
                    f"⚡ <b>Действие:</b> {dir_label} — <b>{action}</b> ({side_tag})\n"
                    f"🪙 <b>Актив:</b> <code>#{sym}</code>\n"
                    f"💵 <b>Цена исполнения:</b> <code>${price:,.4f}</code>\n"
                    f"📦 <b>Объем сделки:</b> <code>{abs(base_filled):,.4f}</code> контр. (${notional_usd:,.2f})\n"
                    f"💸 <b>Комиссия:</b> ${fee_usd:.4f} USDC\n"
                    f"📑 <b>Idx:</b> <code>{o.submission_idx}</code>\n\n"
                    f"📊 <b>Итоговая позиция по активу:</b>\n{pos_summary_line}\n\n"
                    f"👛 <b>Кошелек:</b> <code>{target.address}</code>"
                )
                
                await send_telegram(tx_msg, self.tg_token, self.tg_chat_id, self.dry_run)
                
                # Update processed state
                idx = int(o.submission_idx or 0)
                if idx > ws["last_submission_idx"]:
                    ws["last_submission_idx"] = idx
                if o.digest:
                    seen_digests.add(o.digest)
                    
            ws["processed_digests"] = list(seen_digests)

        # Update in-memory positions
        ws["positions"] = new_positions
        ws["last_poll_time"] = time.strftime("%Y-%m-%d %H:%M:%S MSK")

    async def poll_all_targets(self):
        """Polls all targets sequentially with gentle delays and per-target error isolation."""
        for target in self.targets:
            try:
                await self.poll_target(target)
            except Exception as e:
                logger.warning(f"Error polling target {target.name} ({target.short_addr}): {e}")
            # Soft delay between targets to stay well clear of rate limits
            await asyncio.sleep(0.4)

        self.save_state()

    async def run(self):
        """Main loop."""
        self.running = True
        await self.initialize()
        
        # Handle initial snapshot (consolidated startup notification)
        await self.do_initial_snapshots_if_needed()

        logger.info(f"Starting multi-wallet polling loop ({len(self.targets)} targets) every {self.interval}s...")
        while self.running:
            cycle_start = time.time()
            try:
                await self.poll_all_targets()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Unexpected error in multi-wallet poll cycle: {e}", exc_info=True)
                
            elapsed = time.time() - cycle_start
            sleep_time = max(1.0, self.interval - elapsed)
            await asyncio.sleep(sleep_time)

        logger.info("Multi-wallet watcher stopped cleanly.")


def load_targets(config_path: str, single_address: Optional[str] = None, single_name: Optional[str] = None) -> List[WalletTarget]:
    """Loads targets either from single address CLI args or from JSON config."""
    # 1. Backwards compatibility: if single_address is explicitly provided
    if single_address:
        name = single_name or "CustomTrader"
        logger.info(f"Using single target from CLI: {name} ({single_address})")
        return [WalletTarget(name=name, address=single_address)]

    # 2. Config file
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        targets = []
        if isinstance(data, list):
            for item in data:
                targets.append(WalletTarget(
                    name=item.get("name", "UnnamedTrader"),
                    address=item.get("address", ""),
                    subaccount_name=item.get("subaccount_name", DEFAULT_SUBACCOUNT_NAME)
                ))
        elif isinstance(data, dict):
            for addr, item in data.items():
                targets.append(WalletTarget(
                    name=item.get("name", "UnnamedTrader"),
                    address=addr,
                    subaccount_name=item.get("subaccount_name", DEFAULT_SUBACCOUNT_NAME)
                ))
        logger.info(f"Loaded {len(targets)} targets from config file: {config_path}")
        return targets

    # 3. Fallback default target
    logger.warning(f"Config file not found at {config_path}. Falling back to TakeAChance default.")
    return [WalletTarget(name="TakeAChance", address="0xc54daec8c640418115efdea02d09417649e5e5ce")]


def main():
    parser = argparse.ArgumentParser(description="Nado DEX Standalone Multi-Wallet Watcher")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_FILE, help="Path to watched_wallets.json config")
    parser.add_argument("--address", type=str, default=None, help="Single target address (backwards compatibility)")
    parser.add_argument("--name", type=str, default=None, help="Trader display name for single address")
    parser.add_argument("--subaccount-name", type=str, default=DEFAULT_SUBACCOUNT_NAME, help="Subaccount name (default: default)")
    parser.add_argument("--interval", type=int, default=15, help="Poll interval in seconds (default: 15)")
    parser.add_argument("--state-file", type=str, default=DEFAULT_STATE_FILE, help="Path to state JSON file")
    parser.add_argument("--dry-run", action="store_true", help="Print messages to log without sending to Telegram")
    parser.add_argument("--reset-state", action="store_true", help="Force new initial snapshot and re-send startup alert")
    
    args = parser.parse_args()
    
    if args.reset_state and os.path.exists(args.state_file):
        try:
            os.remove(args.state_file)
            print(f"Removed previous state file {args.state_file} for clean initial snapshot.")
        except Exception as e:
            print(f"Error removing state file: {e}")

    targets = load_targets(config_path=args.config, single_address=args.address, single_name=args.name)
    if not targets:
        print("Error: No targets loaded. Exiting.")
        sys.exit(1)

    watcher = NadoMultiWalletWatcher(
        targets=targets,
        interval=args.interval,
        state_file=args.state_file,
        dry_run=args.dry_run
    )
    
    try:
        asyncio.run(watcher.run())
    except KeyboardInterrupt:
        print("\nShutdown requested by user.")


if __name__ == "__main__":
    main()
