"""
Nado DEX Trader Screener: Filter real human traders with small/medium capital
"""

import json
import time
import requests
import statistics
from datetime import datetime, timezone
from nado_protocol.client import create_nado_client

def screen_traders():
    print("[*] Initializing Nado client...")
    client = create_nado_client('mainnet', '0x' + '1'*64)
    product_symbols = {p.product_id: p.symbol for p in client.market.get_all_product_symbols()}

    # Load candidates
    with open(r'C:\Users\Admin\.gemini\antigravity\brain\050ad2a6-4618-4638-bd44-b5016af2d824\scratch\preliminary_candidates.json', 'r') as f:
        all_candidates = json.load(f)

    now_ts = int(time.time())
    print(f"[*] Analyzing {len(all_candidates)} candidates against strict anti-bot and capital filters...")

    passed_candidates = []

    for idx, cand in enumerate(all_candidates):
        sub = cand['subaccountHex']
        name = cand.get('displayName') or cand.get('username') or sub[:12]
        total_trades = cand.get('trades', 0)
        pnl = float(cand.get('pnl', 0))
        wr = float(cand.get('winRate', 0))

        # Basic preliminary guard
        if total_trades < 25 or total_trades > 1500 or pnl <= 0 or wr < 0.58:
            continue

        # 1. Fetch Engine Subaccount Summary (Equity, Open Positions, Unrealized PnL)
        try:
            summary = client.subaccount.get_engine_subaccount_summary(sub)
            equity = float(summary.healths[0].health) / 1e18
            assets = float(summary.healths[0].assets) / 1e18
            liabilities = float(summary.healths[0].liabilities) / 1e18
            
            # Check open positions
            open_positions = []
            for p in summary.perp_balances:
                amt = float(p.balance.amount) / 1e18
                if abs(amt) > 1e-5:
                    sym = product_symbols.get(p.product_id, f"ID_{p.product_id}")
                    open_positions.append({
                        'product_id': p.product_id,
                        'symbol': sym,
                        'amount': amt,
                        'v_quote': float(p.balance.v_quote_balance) / 1e18
                    })
        except Exception as e:
            # print(f"  [-] {name}: Engine summary error: {e}")
            continue

        # 2. Fetch Match events and Txs from Indexer Archive
        try:
            res = requests.post('https://archive.prod.nado.xyz/v1', json={
                'matches': {
                    'subaccounts': [sub],
                    'limit': 100
                }
            }, timeout=8)
            if res.status_code != 200:
                continue
            data = res.json()
            matches = data.get('matches', [])
            txs = data.get('txs', [])
        except Exception:
            continue

        if not txs or not matches:
            continue

        # Timestamps
        timestamps = []
        for t in txs:
            ts = int(t.get('timestamp', 0))
            if ts > 0:
                timestamps.append(ts)

        if not timestamps:
            continue

        last_trade_ts = max(timestamps)
        days_since_last = (now_ts - last_trade_ts) / 86400.0

        # Filter 4: Active within last 10 days
        if days_since_last > 10.0:
            continue

        # Timestamps and intervals
        unique_ts = sorted(list(set(timestamps)))
        intervals_sec = [unique_ts[j] - unique_ts[j-1] for j in range(1, len(unique_ts))]
        median_interval_sec = statistics.median(intervals_sec) if intervals_sec else 3600
        median_interval_min = median_interval_sec / 60.0

        # Filter 1: Anti-bot / Anti-HFT checks
        # Active timespan in days
        earliest_ts = min(timestamps)
        timespan_days = max((last_trade_ts - earliest_ts) / 86400.0, 1.0)
        trades_per_day = total_trades / timespan_days

        # Exclude high frequency traders
        if trades_per_day > 20.0:
            continue

        # Exclude micro-intervals (bots/HFT < 30 minutes median interval)
        if median_interval_min < 30.0:
            continue

        # Check for rapid micro-trades (1-5s bursts)
        short_intervals = [dt for dt in intervals_sec if dt < 10]
        if len(short_intervals) > len(intervals_sec) * 0.25 and len(short_intervals) > 5:
            # More than 25% of trades in <10s bursts -> likely bot/scalper/grid
            continue

        # Notional and PnL calculation from matches
        notionals = []
        pos_pnl_sum = 0.0
        neg_pnl_sum = 0.0
        product_counts = {}

        for m in matches:
            q_filled = abs(float(m.get('quote_filled', 0)) / 1e18)
            if q_filled > 0:
                notionals.append(q_filled)
            rpnl = float(m.get('realized_pnl', 0)) / 1e18
            if rpnl > 0:
                pos_pnl_sum += rpnl
            elif rpnl < 0:
                neg_pnl_sum += abs(rpnl)
            
            # Count product
            p_base = m.get('pre_balance', {}).get('base', {}).get('perp', {})
            pid = p_base.get('product_id')
            if pid is not None:
                sym = product_symbols.get(pid, f"ID_{pid}")
                product_counts[sym] = product_counts.get(sym, 0) + 1

        median_notional = statistics.median(notionals) if notionals else 0.0

        # Filter 2: Small/medium capital
        # Equity between $500 and $30,000 (or if flat/withdrawn, median notional between $200 and $25,000)
        if equity > 30000.0:
            continue
        if equity < 500.0:
            # If current equity is < $500, check if they withdrew but trade with small notional ($200 - $25,000)
            if median_notional < 200.0 or median_notional > 25000.0:
                continue

        # Filter 3: Quality
        # Profit factor
        if neg_pnl_sum > 0:
            profit_factor = pos_pnl_sum / neg_pnl_sum
        else:
            profit_factor = 99.0 if pos_pnl_sum > 0 else 0.0

        if profit_factor < 1.5:
            continue

        # Unrealized PnL check: not worse than -15% of equity (if equity >= 500)
        unrealized_pnl = assets - liabilities - equity
        if equity >= 500.0 and unrealized_pnl < -0.15 * equity:
            continue

        # Top favorite pairs
        fav_pairs = sorted(product_counts.items(), key=lambda x: x[1], reverse=True)
        fav_str = ", ".join([f"{p[0]} ({p[1]})" for p in fav_pairs[:3]]) if fav_pairs else "N/A"

        # Composite score for ranking
        # Factors: WR, Profit Factor, Log PnL, reasonable trade count
        score = (wr * 40.0) + min(profit_factor, 10.0) * 3.0 + min(pnl / 1000.0, 30.0)

        passed_candidates.append({
            'name': name,
            'subaccount': sub,
            'equity': equity,
            'pnl': pnl,
            'roi': float(cand.get('roi', 0)) * 100 if cand.get('roi') else (pnl / max(median_notional, 1000) * 100),
            'winRate': wr * 100,
            'wins': cand.get('wins', 0),
            'losses': cand.get('losses', 0),
            'trades': total_trades,
            'trades_per_day': trades_per_day,
            'median_interval_min': median_interval_min,
            'median_notional': median_notional,
            'profit_factor': profit_factor,
            'days_since_last': days_since_last,
            'last_trade_datetime': datetime.fromtimestamp(last_trade_ts, timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            'fav_pairs': fav_str,
            'score': score,
            'open_positions': open_positions
        })

    # Sort by score descending
    passed_candidates.sort(key=lambda x: x['score'], reverse=True)

    print(f"\n[+] Total passed candidates: {len(passed_candidates)}")
    for i, p in enumerate(passed_candidates):
        print(f"#{i+1:2d} | {p['name']:22s} | Eq: ${p['equity']:8,.1f} | MedNot: ${p['median_notional']:6,.1f} | PnL: ${p['pnl']:8,.1f} | WR: {p['winRate']:5.1f}% | PF: {p['profit_factor']:5.2f} | Trades: {p['trades']} (W:{p['wins']}/L:{p['losses']}) | Tr/d: {p['trades_per_day']:4.1f} | MedInt: {p['median_interval_min']:5.1f}m | Last: {p['days_since_last']:3.1f}d ago | Score: {p['score']:.1f}")

    # Save to scratch for report generation
    with open(r'C:\Users\Admin\.gemini\antigravity\brain\050ad2a6-4618-4638-bd44-b5016af2d824\scratch\screened_traders.json', 'w') as f:
        json.dump(passed_candidates, f, indent=2)

if __name__ == '__main__':
    screen_traders()
