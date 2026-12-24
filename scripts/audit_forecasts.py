#!/usr/bin/env python3
"""Recompute selected published test metrics from the committed forecasts.

This is a read-only artifact audit, not training or an independent backtest.
It uses only Python's standard library and does not require the raw dataset.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = datetime(2025, 7, 1)
END = datetime(2025, 10, 1, 23, 45)
STEP = timedelta(minutes=15)


def load_series(path: Path, columns: tuple[str, ...]) -> dict[datetime, tuple[float, ...]]:
    result = {}
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        required = {'timestamp', *columns}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f'{path.name}: expected columns {sorted(required)}')
        for row in reader:
            try:
                timestamp = datetime.fromisoformat(row['timestamp'])
                values = tuple(float(row[c]) for c in columns)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{path.name}: invalid row {reader.line_num}') from exc
            if timestamp in result:
                raise ValueError(f'{path.name}: duplicate timestamp {timestamp}')
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f'{path.name}: non-finite data at {timestamp}')
            result[timestamp] = values
    return result


def validate_grid(series: dict, start: datetime, end: datetime) -> None:
    expected = set()
    timestamp = start
    while timestamp <= end:
        expected.add(timestamp)
        timestamp += STEP
    missing, unexpected = expected - series.keys(), series.keys() - expected
    if missing or unexpected:
        raise ValueError(f'Timestamp grid mismatch: {len(missing)} missing, '
                         f'{len(unexpected)} unexpected')


def scores(errors: list[float]) -> tuple[float, float]:
    if not errors:
        raise ValueError('Cannot score an empty series')
    return (math.fsum(abs(e) for e in errors) / len(errors),
            math.sqrt(math.fsum(e * e for e in errors) / len(errors)))


def model_scores(actual: dict, predicted: dict) -> dict[str, tuple[float, float]]:
    if actual.keys() != predicted.keys():
        raise ValueError('Actual and forecast timestamp grids differ')
    hourly: dict[datetime, list[float]] = defaultdict(list)
    errors = []
    for timestamp in sorted(actual):
        error = predicted[timestamp][0] - actual[timestamp][0]
        errors.append(error)
        hourly[timestamp.replace(minute=0, second=0, microsecond=0)].append(error)
    if any(len(group) != 4 for group in hourly.values()):
        raise ValueError('Hourly aggregates require four 15-minute blocks')
    return {'15min': scores(errors),
            'hourly': scores([math.fsum(group) / 4 for group in hourly.values()])}


def published_scores(path: Path, model: str) -> tuple[float, float]:
    with path.open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['model'] == model]
    if len(rows) != 1:
        raise ValueError(f'{path.name}: expected one row for {model}')
    return float(rows[0]['MAE']), float(rows[0]['RMSE'])


def require_close(actual: float, expected: float, tolerance: float, label: str) -> None:
    if not (math.isfinite(actual) and math.isfinite(expected)) or abs(actual - expected) > tolerance:
        raise ValueError(f'{label}: recomputed {actual:.6f}, published {expected:.6f}')


def audit(root: Path) -> list[str]:
    forecasts, metrics = root / 'forecasts', root / 'metrics'
    baseline = load_series(forecasts / 'baselines_test.csv', ('actual', 'seasonal_1day'))
    tuned = load_series(forecasts / 'xgboost_test.csv', ('xgboost',))
    intervals = load_series(forecasts / 'xgboost_intervals_test.csv', ('conf_lo', 'conf_hi', 'actual'))
    for series in (baseline, tuned, intervals):
        validate_grid(series, START, END)
    actual = {t: (values[0],) for t, values in baseline.items()}
    seasonal = {t: (values[1],) for t, values in baseline.items()}
    lines = [f'Validated {len(actual)} unique 15-minute timestamps ({START.date()} through {END.date()}).']
    results = {}
    for name, prediction in (('XGBoost (tuned)', tuned), ('Seasonal naive (1 day)', seasonal)):
        results[name] = model_scores(actual, prediction)
        for level, (mae, rmse) in results[name].items():
            published = published_scores(metrics / f'final_comparison_{level}.csv', name)
            for metric, observed, reported in zip(('MAE', 'RMSE'), (mae, rmse), published):
                require_close(observed, reported, 0.00051, f'{name}, {level} {metric}')
            lines.append(f'{name:24} {level:6} MAE={mae:.3f} RMSE={rmse:.3f}')
    base_mae = results['Seasonal naive (1 day)']['hourly'][0]
    tuned_mae = results['XGBoost (tuned)']['hourly'][0]
    lines.append(f'Hourly MAE gain versus seasonal baseline: {(1 - tuned_mae/base_mae)*100:.1f}%')
    covered = 0
    widths = []
    for t, (lo, hi, value) in intervals.items():
        require_close(value, actual[t][0], 1e-8, f'Interval actual at {t}')
        if lo > hi:
            raise ValueError(f'Inverted interval at {t}')
        covered += lo <= value <= hi
        widths.append(hi - lo)
    coverage = 100 * covered / len(intervals)
    width = math.fsum(widths) / len(widths)
    with (metrics / 'prediction_intervals.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    conformal = [r for r in rows if 'conformal' in r['interval'].lower()]
    if len(conformal) != 1:
        raise ValueError('Expected one conformal interval row in prediction_intervals.csv')
    require_close(coverage, float(conformal[0]['coverage % (target 80)']), 0.051, 'Conformal coverage (%)')
    require_close(width, float(conformal[0]['mean width (Rs/kWh)']), 0.051, 'Conformal mean width')
    lines.append(f'Conformal interval: coverage={coverage:.1f}% mean width={width:.1f} Rs/kWh')
    lines.append('PASS: selected metrics agree with the published artifacts at their reported precision.')
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Repository root containing forecasts and metrics')
    args = parser.parse_args()
    try:
        print('\n'.join(audit(args.root)))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Audit failed: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
