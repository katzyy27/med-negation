#!/usr/bin/env python3
"""Analyze existing experimental results to identify gaps."""

import json
from collections import defaultdict
import numpy as np

# Load calibration results
with open('/mnt/v/Projects/Medi-Negation/results/raw/calibration_results.json') as f:
    data = json.load(f)

results = data['results']
summary = data['summary']
config = data['config']

print("=== Config Summary ===")
print(f"n_splits: {config['n_splits']}")
print(f"start_seed: {config['start_seed']}")
print(f"delta: {config['delta']}")
print()

# Group by concept, source, alpha
groups = defaultdict(list)
for r in data['results']:
    key = (r['concept'], r['source'], r['alpha'])
    groups[key].append(r)

print("=== Configuration Summary ===")
for key in sorted(groups.keys()):
    concept, source, alpha = key
    items = groups[key]
    n = len(items)
    certified = sum(1 for r in items if not r['calibration']['abstained'])
    non_abstained = [r for r in items if not r['calibration']['abstained']]
    exceed = sum(1 for r in items if r['test_violation_fraction'] is not None and r['test_violation_fraction'] > r['alpha'])
    exceed_rate = 0
    if len(non_abstained) > 0:
        exceed_rate = sum(1 for r in non_abstained if r['test_violation_fraction'] > r['alpha']) / len(non_abstained) * 100
    else:
        exceed_rate = 0

    certified_count = sum(1 for r in items if not r['calibration']['abstained'])
    print(f"{r['concept']:10s} {r['source']:5s} alpha={alpha:.3f}: n={n} certified={certified_count} ({(certified_count/len(items)*100):.1f}% certified), exceedance rate={exceed_rate:.2f}%")

# Check shift results
print("\n=== Shift Results ===")
with open('/mnt/v/Projects/Medi-Negation/results/raw/shift_results.json') as f:
    shift_data = json.load(f)

shift_results = shift_data['results']
shift_groups = defaultdict(list)
for r in shift_results:
    key = (r['concept'], r['source'], r['alpha'], r['calibration_scene'], r['test_scene'])
    shift_groups[key].append(r)

for key in sorted(shift_groups.keys()):
    concept, source, alpha, cal_scene, test_scene = key
    items = shift_groups[key]
    n = len(items)
    certified = sum(1 for r in items if not r['calibration']['abstained'])
    non_abstained = [r for r in items if not r['calibration']['abstained']]
    exceed = sum(1 for r in items if r['test_violation_fraction'] is not None and r['test_violation_fraction'] > r['alpha'])
    exceed_rate = 0
    if len(non_abstained) > 0:
        exceed_rate = sum(1 for r in non_abstained if r['test_violation_fraction'] > r['alpha']) / len(non_abstained) * 100
    else:
        exceed_rate = 0
    certified_count = sum(1 for r in items if not r['calibration']['abstained'])
    print(f"{concept:10s} {source:5s} alpha={alpha:.3f} {cal_scene}->{test_scene}: n={n} certified={certified_count} ({certified_count/len(items)*100:.1f}% certified), exceedance={exceed_rate:.2f}%")