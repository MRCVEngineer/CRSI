"""
Stop-Loss Experiment for CRSI BB Slope Strategy
================================================================================
Goal: Reduce max drawdown from 37.7% while preserving returns

Approaches tested:
1. Fixed percentage stops (1.5% - 4.0%)
2. ATR-based stops (1.0x - 3.0x ATR)
3. Volatility-adjusted stops
================================================================================
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Literal, Optional, Dict
from datetime import datetime
from pathlib import Path

# Import from existing modules
from data import load_data
from strategy import calculate_indicators, Trade
from metrics import calculate_metrics, run_monte_carlo
from bb_slope_experiment import calculate_bb_indicators, BBFilterConfig


@dataclass
class StopLossConfig:
    """Stop-loss configuration."""
    stop_type: Literal['none', 'fixed', 'atr', 'volatility']
    stop_value: float  # percentage for fixed, multiplier for ATR
    atr_period: int = 14
    vol_period: int = 20
    vol_base_pct: float = 2.0  # base % for volatility-adjusted


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Average True Range."""
    high = df['high']
    low = df['low']
    close = df['close']

    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()

    return atr


def run_strategy_with_stoploss(
    df: pd.DataFrame,
    bb_config: BBFilterConfig,
    sl_config: StopLossConfig
) -> List[Trade]:
    """
    Run BB Slope strategy with stop-loss logic.

    CRITICAL: All fills must be physically possible given OHLC.
    """
    trades = []
    current_trade = None

    # Pre-calculate ATR if needed
    if sl_config.stop_type == 'atr':
        df = df.copy()
        df['atr'] = calculate_atr(df, sl_config.atr_period)
    elif sl_config.stop_type == 'volatility':
        df = df.copy()
        df['volatility'] = df['close'].pct_change().rolling(sl_config.vol_period).std() * 100

    for i in range(max(200, bb_config.ma_period), len(df)):
        row = df.iloc[i]
        price = row['close']
        high = row['high']
        low = row['low']
        open_price = row['open']
        crsi = row['crsi']
        bb_slope = row['bb_slope']
        timestamp = df.index[i]

        # Check for stop-loss hit FIRST (before signal exits)
        if current_trade is not None:
            stop_price = current_trade.stop_price if hasattr(current_trade, 'stop_price') else None

            if stop_price is not None:
                if current_trade.direction == 'long' and low <= stop_price:
                    # Stop hit for long - exit at stop or open if gapped
                    # CRITICAL: Can't fill below the low
                    if open_price <= stop_price:
                        # Gapped through stop - exit at open
                        exit_price = open_price
                    else:
                        # Normal stop - exit at stop price
                        exit_price = stop_price

                    exit_price = max(exit_price, low)  # Sanity check

                    current_trade.exit_time = timestamp
                    current_trade.exit_price = exit_price
                    current_trade.exit_reason = 'stop'
                    current_trade.pnl_pct = (exit_price / current_trade.entry_price - 1) * 100
                    current_trade.bars_held = i - current_trade.entry_bar
                    trades.append(current_trade)
                    current_trade = None
                    continue

                elif current_trade.direction == 'short' and high >= stop_price:
                    # Stop hit for short - exit at stop or open if gapped
                    # CRITICAL: Can't fill above the high
                    if open_price >= stop_price:
                        # Gapped through stop - exit at open
                        exit_price = open_price
                    else:
                        # Normal stop - exit at stop price
                        exit_price = stop_price

                    exit_price = min(exit_price, high)  # Sanity check

                    current_trade.exit_time = timestamp
                    current_trade.exit_price = exit_price
                    current_trade.exit_reason = 'stop'
                    current_trade.pnl_pct = (1 - exit_price / current_trade.entry_price) * 100
                    current_trade.bars_held = i - current_trade.entry_bar
                    trades.append(current_trade)
                    current_trade = None
                    continue

        # Check for signal/time exits
        if current_trade is not None:
            current_trade.bars_held = i - current_trade.entry_bar

            # Signal exit: CRSI crosses 50
            signal_exit = (current_trade.direction == 'long' and crsi > 50) or \
                         (current_trade.direction == 'short' and crsi < 50)

            # Time exit: max hold reached
            time_exit = current_trade.bars_held >= bb_config.max_hold

            if signal_exit or time_exit:
                current_trade.exit_time = timestamp
                current_trade.exit_price = price
                current_trade.exit_reason = 'signal' if signal_exit else 'time'

                if current_trade.direction == 'long':
                    current_trade.pnl_pct = (price / current_trade.entry_price - 1) * 100
                else:
                    current_trade.pnl_pct = (1 - price / current_trade.entry_price) * 100

                trades.append(current_trade)
                current_trade = None

        # Check for entries (only if not in a trade)
        if current_trade is None:
            # Long entry: CRSI oversold + positive slope
            if crsi < bb_config.crsi_oversold and bb_slope > bb_config.slope_threshold:
                stop_price = _calculate_stop_price(
                    price, 'long', sl_config,
                    df.iloc[i].get('atr', None),
                    df.iloc[i].get('volatility', None)
                )

                current_trade = Trade(
                    direction='long',
                    entry_time=timestamp,
                    entry_price=price,
                    exit_time=None,
                    exit_price=None,
                    exit_reason=None,
                    pnl_pct=0,
                    bars_held=0,
                    crsi_at_entry=crsi
                )
                current_trade.entry_bar = i
                current_trade.stop_price = stop_price

            # Short entry: CRSI overbought + negative slope
            elif crsi > bb_config.crsi_overbought and bb_slope < -bb_config.slope_threshold:
                stop_price = _calculate_stop_price(
                    price, 'short', sl_config,
                    df.iloc[i].get('atr', None),
                    df.iloc[i].get('volatility', None)
                )

                current_trade = Trade(
                    direction='short',
                    entry_time=timestamp,
                    entry_price=price,
                    exit_time=None,
                    exit_price=None,
                    exit_reason=None,
                    pnl_pct=0,
                    bars_held=0,
                    crsi_at_entry=crsi
                )
                current_trade.entry_bar = i
                current_trade.stop_price = stop_price

    return trades


def _calculate_stop_price(
    entry_price: float,
    direction: str,
    sl_config: StopLossConfig,
    atr: Optional[float],
    volatility: Optional[float]
) -> Optional[float]:
    """Calculate stop price based on configuration."""

    if sl_config.stop_type == 'none':
        return None

    elif sl_config.stop_type == 'fixed':
        # Fixed percentage stop
        stop_distance = entry_price * (sl_config.stop_value / 100)

    elif sl_config.stop_type == 'atr':
        # ATR-based stop
        if atr is None or np.isnan(atr):
            return None
        stop_distance = atr * sl_config.stop_value

    elif sl_config.stop_type == 'volatility':
        # Volatility-adjusted stop
        if volatility is None or np.isnan(volatility):
            vol_adj = 0
        else:
            vol_adj = volatility * sl_config.stop_value
        stop_pct = sl_config.vol_base_pct + vol_adj
        stop_distance = entry_price * (stop_pct / 100)

    else:
        return None

    if direction == 'long':
        return entry_price - stop_distance
    else:
        return entry_price + stop_distance


def run_stoploss_grid_search(df: pd.DataFrame, bb_config: BBFilterConfig) -> pd.DataFrame:
    """Run grid search over stop-loss parameters."""

    results = []

    # Test configurations
    configs = []

    # No stop-loss (baseline)
    configs.append(('None', StopLossConfig(stop_type='none', stop_value=0)))

    # Fixed percentage stops
    for pct in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        configs.append((f'Fixed {pct}%', StopLossConfig(stop_type='fixed', stop_value=pct)))

    # ATR-based stops
    for mult in [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
        configs.append((f'ATR {mult}x', StopLossConfig(stop_type='atr', stop_value=mult)))

    # Volatility-adjusted stops
    for base in [1.5, 2.0, 2.5]:
        for mult in [0.5, 1.0, 1.5]:
            configs.append(
                (f'Vol {base}%+{mult}x',
                 StopLossConfig(stop_type='volatility', stop_value=mult, vol_base_pct=base))
            )

    print(f"Testing {len(configs)} stop-loss configurations...")
    print("-" * 80)

    for name, sl_config in configs:
        trades = run_strategy_with_stoploss(df, bb_config, sl_config)

        if not trades:
            continue

        metrics = calculate_metrics(trades, position_size=1.0)

        # Count exit reasons
        stop_exits = len([t for t in trades if t.exit_reason == 'stop'])
        signal_exits = len([t for t in trades if t.exit_reason == 'signal'])
        time_exits = len([t for t in trades if t.exit_reason == 'time'])

        results.append({
            'config': name,
            'stop_type': sl_config.stop_type,
            'stop_value': sl_config.stop_value,
            'total_trades': metrics['total_trades'],
            'win_rate': metrics['win_rate'],
            'total_return': metrics['total_return'],
            'sharpe': metrics['sharpe'],
            'max_dd': metrics['max_dd'],
            'profit_factor': metrics['profit_factor'],
            'avg_win': metrics['avg_win'],
            'avg_loss': metrics['avg_loss'],
            'stop_exits': stop_exits,
            'signal_exits': signal_exits,
            'time_exits': time_exits,
            'stop_exit_pct': round(stop_exits / len(trades) * 100, 1) if trades else 0
        })

        print(f"{name:20s} | Trades: {metrics['total_trades']:4d} | "
              f"Return: {metrics['total_return']:+7.1f}% | Sharpe: {metrics['sharpe']:5.2f} | "
              f"MaxDD: {metrics['max_dd']:5.1f}% | Stops: {stop_exits:3d} ({stop_exits/len(trades)*100:.0f}%)")

    return pd.DataFrame(results)


def validate_top_configs(
    df: pd.DataFrame,
    bb_config: BBFilterConfig,
    top_configs: List[Dict],
    n_sims: int = 10000
) -> pd.DataFrame:
    """Run Monte Carlo validation on top configurations."""

    results = []

    for config in top_configs:
        name = config['config']
        sl_config = StopLossConfig(
            stop_type=config['stop_type'],
            stop_value=config['stop_value'],
            vol_base_pct=config.get('vol_base_pct', 2.0)
        )

        trades = run_strategy_with_stoploss(df, bb_config, sl_config)

        if len(trades) < 50:
            continue

        metrics = calculate_metrics(trades, position_size=1.0)
        mc = run_monte_carlo(trades, n_sims=n_sims, position_size=1.0)

        results.append({
            'config': name,
            'total_trades': metrics['total_trades'],
            'sharpe': metrics['sharpe'],
            'total_return': metrics['total_return'],
            'max_dd': metrics['max_dd'],
            'mc_p_positive': mc['p_positive'],
            'mc_sharpe_ci_low': mc['sharpe_ci_low'],
            'mc_sharpe_ci_high': mc['sharpe_ci_high']
        })

        print(f"\n{name}:")
        print(f"  Sharpe: {metrics['sharpe']:.2f} | Return: {metrics['total_return']:+.1f}% | MaxDD: {metrics['max_dd']:.1f}%")
        print(f"  MC P(Sharpe>0): {mc['p_positive']:.1f}% | 95% CI: [{mc['sharpe_ci_low']:.2f}, {mc['sharpe_ci_high']:.2f}]")

    return pd.DataFrame(results)


def main():
    print("=" * 80)
    print("STOP-LOSS EXPERIMENT FOR CRSI BB SLOPE STRATEGY")
    print("=" * 80)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Load and prepare data
    df = load_data('btc')
    df = calculate_indicators(df)
    df = calculate_bb_indicators(df, ma_type='SMA', period=30)

    print(f"\nData: {len(df):,} bars ({df.index.min().date()} to {df.index.max().date()})")

    # BB Slope config (best from previous experiment)
    bb_config = BBFilterConfig(
        ma_type='SMA',
        ma_period=30,
        slope_threshold=0.20,
        crsi_oversold=30.0,
        crsi_overbought=70.0,
        max_hold=15
    )

    print(f"\nBB Slope Config: {bb_config.ma_type}-{bb_config.ma_period}, slope > {bb_config.slope_threshold}%")

    # Run grid search
    print("\n" + "=" * 80)
    print("GRID SEARCH RESULTS")
    print("=" * 80 + "\n")

    results = run_stoploss_grid_search(df, bb_config)

    # Sort by Sharpe/MaxDD ratio (risk-adjusted)
    results['sharpe_dd_ratio'] = results['sharpe'] / results['max_dd'] * 100
    results = results.sort_values('sharpe_dd_ratio', ascending=False)

    # Save results
    output_dir = Path('D:/projects/CRSI/results')
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / 'stoploss_grid_results.csv', index=False)

    # Print top 10 by Sharpe/DD ratio
    print("\n" + "=" * 80)
    print("TOP 10 CONFIGURATIONS (by Sharpe/MaxDD ratio)")
    print("=" * 80)
    print(results[['config', 'total_trades', 'total_return', 'sharpe', 'max_dd', 'sharpe_dd_ratio']].head(10).to_string(index=False))

    # Validate top 5
    print("\n" + "=" * 80)
    print("MONTE CARLO VALIDATION (Top 5)")
    print("=" * 80)

    top_5 = results.head(5).to_dict('records')
    validation = validate_top_configs(df, bb_config, top_5)
    validation.to_csv(output_dir / 'stoploss_validation_results.csv', index=False)

    # Print comparison vs baseline
    baseline = results[results['config'] == 'None'].iloc[0] if len(results[results['config'] == 'None']) > 0 else None
    best = results.iloc[0]

    print("\n" + "=" * 80)
    print("BASELINE vs BEST COMPARISON")
    print("=" * 80)

    if baseline is not None:
        print(f"""
                              Baseline (No Stop)    Best ({best['config']})    Change
                              ------------------    ----------------    ------
Total Return:                 {baseline['total_return']:>+14.1f}%    {best['total_return']:>+12.1f}%    {best['total_return'] - baseline['total_return']:>+6.1f}%
Sharpe Ratio:                 {baseline['sharpe']:>15.2f}    {best['sharpe']:>13.2f}    {best['sharpe'] - baseline['sharpe']:>+6.2f}
Max Drawdown:                 {baseline['max_dd']:>14.1f}%    {best['max_dd']:>12.1f}%    {best['max_dd'] - baseline['max_dd']:>+5.1f}%
Win Rate:                     {baseline['win_rate']:>14.1f}%    {best['win_rate']:>12.1f}%    {best['win_rate'] - baseline['win_rate']:>+5.1f}%
Profit Factor:                {baseline['profit_factor']:>15.2f}    {best['profit_factor']:>13.2f}    {best['profit_factor'] - baseline['profit_factor']:>+6.2f}
Avg Loss:                     {baseline['avg_loss']:>14.2f}%    {best['avg_loss']:>12.2f}%    {best['avg_loss'] - baseline['avg_loss']:>+5.2f}%

Stop Exit Rate:               {baseline['stop_exit_pct']:>14.1f}%    {best['stop_exit_pct']:>12.1f}%
""")

    print("=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to:")
    print(f"  - {output_dir / 'stoploss_grid_results.csv'}")
    print(f"  - {output_dir / 'stoploss_validation_results.csv'}")


if __name__ == '__main__':
    main()
