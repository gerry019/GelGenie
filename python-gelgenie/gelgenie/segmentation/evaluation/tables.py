# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Metric tables of an evaluation run.  Each metric group (band, well, mean_band_well, merged_foreground; see
helper_functions.segmentation_metrics) gets its own folder under metrics/:

  * per_image.csv: one row per method and gel (method, dataset, image, then every metric);
  * summary.csv / summary.md: mean, sample SD (ddof = 1) and number of gels per method and metric (NaN values are
    left out, so n can differ between metrics);
  * by_dataset.csv: means per method and dataset.

comparison_table.md puts the summaries of every group side by side (metrics as rows, methods as columns).
"""

import os

import numpy as np
import pandas as pd

from gelgenie.segmentation.helper_functions.segmentation_metrics import (GROUP_TITLES, GROUPS, METRIC_TITLES,
                                                                         SUMMARY_METRICS)


def summarise(table, metrics=SUMMARY_METRICS):
    """Mean, sample SD and n (non-NaN gels) per method and metric: a long table with columns method/metric/mean/sd/n."""
    rows = []
    for method, method_rows in table.groupby('method', sort=False):
        for metric in metrics:
            if metric not in method_rows:
                continue
            values = method_rows[metric].astype(float).dropna()
            rows.append({'method': method, 'metric': metric, 'mean': values.mean() if len(values) else np.nan,
                         'sd': values.std(ddof=1) if len(values) > 1 else np.nan, 'n': len(values)})
    return pd.DataFrame(rows, columns=['method', 'metric', 'mean', 'sd', 'n'])


def mean_sd_text(mean, sd, n, total=None, digits=3):
    """'0.912 ± 0.031', with ' (n=12)' added when fewer than total gels count; 'n/a' without values."""
    if n == 0 or pd.isna(mean):
        return 'n/a'
    text = f'{mean:.{digits}f}' + (f' ± {sd:.{digits}f}' if not pd.isna(sd) else '')
    return text + (f' (n={n})' if total is not None and n < total else '')


def summary_text_table(table, metrics=SUMMARY_METRICS, methods=None):
    """Metrics (rows) x methods (columns) of 'mean ± SD' strings."""
    summary = summarise(table, metrics)
    methods = methods or list(dict.fromkeys(table['method']))
    totals = table.groupby('method').size()
    text = {}
    for method in methods:
        rows = summary[summary['method'] == method].set_index('metric')
        text[method] = [mean_sd_text(rows.loc[m, 'mean'], rows.loc[m, 'sd'], int(rows.loc[m, 'n']),
                                     total=totals.get(method)) if m in rows.index else 'n/a' for m in metrics]
    return pd.DataFrame(text, index=[METRIC_TITLES.get(m, m) for m in metrics])


def to_markdown(table, index_name='Metric'):
    """Markdown table from a DataFrame of strings (index = first column)."""
    lines = ['| ' + index_name + ' | ' + ' | '.join(map(str, table.columns)) + ' |',
             '|---' * (len(table.columns) + 1) + '|']
    lines += [f'| {index} | ' + ' | '.join(map(str, row)) + ' |' for index, row in table.iterrows()]
    return '\n'.join(lines)


def by_dataset(table, metrics=SUMMARY_METRICS):
    """Mean of each metric per method and dataset, plus the number of gels."""
    metrics = [m for m in metrics if m in table]
    grouped = table.groupby(['method', 'dataset'], sort=False)
    means = grouped[metrics].mean()
    means.insert(0, 'n_images', grouped.size())
    return means


def write_group_tables(metrics_folder, group, rows, methods=None):
    """
    Writes the tables of one metric group (see module docstring).
    :param rows: list of dicts (method, dataset, image, metrics...)
    :param methods: Method order for the summary (default: order of appearance)
    :return: the per-image DataFrame
    """
    folder = os.path.join(metrics_folder, group)
    os.makedirs(folder, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(folder, 'per_image.csv'), index=False)
    summarise(table).to_csv(os.path.join(folder, 'summary.csv'), index=False)
    by_dataset(table).to_csv(os.path.join(folder, 'by_dataset.csv'))
    with open(os.path.join(folder, 'summary.md'), 'w') as f:
        f.write(f'# {GROUP_TITLES[group]}\n\nMean ± SD over gels (sample SD).  Gels where a metric is undefined '
                f'(e.g. no ground-truth pixels of the class) are left out, giving the n shown.\n\n'
                + to_markdown(summary_text_table(table, methods=methods)) + '\n')
    return table


def comparison_markdown(tables, title, methods=None):
    """
    One markdown page with a section per metric group (metrics as rows, methods as columns).  A method only appears
    in the groups it is scored in, e.g. a band-only model only in the Band section.
    :param tables: {group: per-image DataFrame}
    """
    text = f'# {title}\n\nMean ± SD over gels (sample SD).  Undefined values (e.g. no ground-truth wells) are left ' \
           f'out; (n=...) shows how many gels count when that is fewer than all.\n'
    for group in GROUPS:
        if group not in tables:
            continue
        table = tables[group]
        group_methods = [m for m in (methods or dict.fromkeys(table['method'])) if m in set(table['method'])]
        text += f'\n## {GROUP_TITLES[group]}\n\n' + to_markdown(summary_text_table(table, methods=group_methods)) + '\n'
    return text
