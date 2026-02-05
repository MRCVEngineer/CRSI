"""
Combine TradingView BTCUSDT data segments into single files.
- Combines all 15min segments into one file
- Combines all 1h segments into one file
- Identifies any missing data gaps
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

data_dir = Path("D:/projects/CRSI/data")

def analyze_files():
    """Analyze all data files and report their date ranges."""

    print("=" * 80)
    print("DATA FILE ANALYSIS")
    print("=" * 80)

    # Find all segment files
    files_15m = sorted(data_dir.glob("BINANCE_BTCUSDT, 15_*.csv"))
    files_1h = sorted(data_dir.glob("BINANCE_BTCUSDT, 60_*.csv"))

    print(f"\n15-minute files found: {len(files_15m)}")
    print(f"1-hour files found: {len(files_1h)}")

    # Analyze 15min files
    print("\n" + "-" * 80)
    print("15-MINUTE FILES")
    print("-" * 80)

    all_15m_data = []
    for f in files_15m:
        df = pd.read_csv(f)
        df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
        start = df['time'].min()
        end = df['time'].max()
        rows = len(df)
        print(f"{f.name}: {start} to {end} ({rows:,} rows)")
        all_15m_data.append(df)

    # Analyze 1h files
    print("\n" + "-" * 80)
    print("1-HOUR FILES")
    print("-" * 80)

    all_1h_data = []
    for f in files_1h:
        df = pd.read_csv(f)
        df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
        start = df['time'].min()
        end = df['time'].max()
        rows = len(df)
        print(f"{f.name}: {start} to {end} ({rows:,} rows)")
        all_1h_data.append(df)

    return all_15m_data, all_1h_data


def combine_and_check_gaps(dfs, timeframe_minutes, name):
    """Combine dataframes and check for gaps."""

    print(f"\n" + "=" * 80)
    print(f"COMBINING {name} DATA")
    print("=" * 80)

    if not dfs:
        print("No data files found!")
        return None

    # Combine all
    combined = pd.concat(dfs, ignore_index=True)

    # Remove duplicates based on timestamp
    original_len = len(combined)
    combined = combined.drop_duplicates(subset=['time'], keep='first')
    duplicates_removed = original_len - len(combined)

    # Sort by time
    combined = combined.sort_values('time').reset_index(drop=True)

    print(f"Total rows after combining: {len(combined):,}")
    print(f"Duplicates removed: {duplicates_removed:,}")
    print(f"Date range: {combined['time'].min()} to {combined['time'].max()}")

    # Check for gaps
    expected_delta = pd.Timedelta(minutes=timeframe_minutes)
    combined['time_diff'] = combined['time'].diff()

    # Find gaps (time difference > expected)
    gaps = combined[combined['time_diff'] > expected_delta * 1.5].copy()

    if len(gaps) > 0:
        print(f"\n>>> FOUND {len(gaps)} GAPS <<<")
        print(f"{'Gap Start':<30} {'Gap End':<30} {'Missing Duration':<20} {'Missing Bars':<15}")
        print("-" * 100)

        for idx, row in gaps.iterrows():
            if idx > 0:
                gap_start = combined.loc[idx-1, 'time']
                gap_end = row['time']
                duration = row['time_diff']
                missing_bars = int(duration.total_seconds() / (timeframe_minutes * 60)) - 1
                print(f"{gap_start!s:<30} {gap_end!s:<30} {str(duration):<20} {missing_bars:<15}")
    else:
        print("\nNo gaps found! Data is continuous.")

    # Drop the time_diff column
    combined = combined.drop(columns=['time_diff'])

    return combined


def save_combined(df, output_name):
    """Save combined dataframe."""

    if df is None:
        return

    # Convert time back to unix timestamp for storage
    df_save = df.copy()
    df_save['time'] = df_save['time'].astype(np.int64) // 10**9  # Convert to seconds

    output_path = data_dir / output_name
    df_save.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")


def main():
    # Analyze files
    all_15m_data, all_1h_data = analyze_files()

    # Combine 15min data
    combined_15m = combine_and_check_gaps(all_15m_data, 15, "15-MINUTE")

    # Combine 1h data
    combined_1h = combine_and_check_gaps(all_1h_data, 60, "1-HOUR")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    if combined_15m is not None:
        print(f"\n15-MINUTE DATA:")
        print(f"  Total bars: {len(combined_15m):,}")
        print(f"  Start: {combined_15m['time'].min()}")
        print(f"  End: {combined_15m['time'].max()}")
        years = (combined_15m['time'].max() - combined_15m['time'].min()).days / 365.25
        print(f"  Duration: {years:.2f} years")

    if combined_1h is not None:
        print(f"\n1-HOUR DATA:")
        print(f"  Total bars: {len(combined_1h):,}")
        print(f"  Start: {combined_1h['time'].min()}")
        print(f"  End: {combined_1h['time'].max()}")
        years = (combined_1h['time'].max() - combined_1h['time'].min()).days / 365.25
        print(f"  Duration: {years:.2f} years")

    # Ask to save
    print("\n" + "=" * 80)
    print("SAVING COMBINED FILES")
    print("=" * 80)

    if combined_15m is not None:
        save_combined(combined_15m, "BTCUSDT_15m.csv")

    if combined_1h is not None:
        save_combined(combined_1h, "BTCUSDT_1h.csv")

    print("\nDone!")


if __name__ == '__main__':
    main()
