"""Relate measured early calibration I/O to measured held-out savings."""
import argparse
import json
from pathlib import Path

from independent_calibration import measure
from independent_counts import audit
from independent_support import support_cost


def settle(root):
    observed, support, calibration = audit(root), support_cost(root), measure(root)
    expected = json.loads((root / 'verified.json').read_text())
    published_cost = json.loads((root / 'catalog-cost.json').read_text())
    published_calibration = json.loads((root / 'calibration-score.json').read_text())
    assert observed['unique_waves'] == expected['unique_native_workloads']
    assert observed['child_executions'] == expected['native_child_executions']
    assert sum(row['windows'] for row in observed['worlds'].values()) == expected['paired_seed_windows']
    for metric, value in expected['execution_counts'].items():
        assert observed['unique_wave_physical_totals'][metric] == value, metric
    for layer, worlds in support.items():
        for world, totals in worlds.items():
            assert all(published_cost[layer][world][metric] == value for metric, value in totals.items())
    amortization = {}
    for world, row in observed['worlds'].items():
        for arm, probe in calibration[world].items():
            assert abs(published_calibration[world]['additional'][arm]['brier'] - probe['brier']) < 1e-12
        early = support['calibration'][world]['source_bytes']
        active = row['totals']['correct']['combined_bytes']
        amortization[world] = {}
        for baseline in ('empty', 'additive'):
            saved = row['totals'][baseline]['combined_bytes'] - active
            online_mean = saved / row['windows']
            amortization[world][baseline] = dict(
                held_out_windows=row['windows'], measured_online_bytes_saved=saved,
                added_early_read_bytes=early, measured_total_bytes_saved=saved - early,
                waves_to_recoup=(early * row['windows'] + saved - 1) // saved if saved > 0 else None,
            )
            assert abs(online_mean - published_cost['calibration'][world][f'bytes_per_wave_saved_vs_{baseline}']) < 1e-8
    return dict(strict={name: row['strict'] for name,row in expected['panels'].items()},
                strict_joint=expected['strict_joint'], observed=observed, early=support,
                additional_source_calibration=calibration, amortization=amortization)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    print(json.dumps(settle(parser.parse_args().result), indent=2, sort_keys=True))
