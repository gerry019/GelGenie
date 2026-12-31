# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Metric tables of an evaluation run.  Each metric group (band, well, mean_band_well, merged_foreground; see
metrics.segmentation_metrics) gets its own folder under metrics/:

  * per_image.csv: one row per method and gel (method, dataset, image, then every metric);
  * summary.csv / summary.md: mean, sample SD (ddof = 1) and number of gels per method and metric (NaN values are
    left out, so n can differ between metrics);
  * by_dataset.csv: means per method and dataset.

Three more folders hold scores that are not per-pixel metrics of one gel:

  * macro_dice/summary.csv: Dice per class over the gels that have the class, and the mean of the class means ('foreground';
    segmentation_metrics.macro_dice).  Training validation logs the same scores;
  * objects_found/: labelled bands and wells found, faint bands found and false objects (metrics.object_metrics).
    per_image.csv has one row per method, gel and class; summary.csv adds up the counts of all gels, and
    has the false objects in gels known to have none of a class (object_metrics.false_objects_in_empty_gels);
  * darkened/: Dice on darkened copies of the gels (evaluate(darkening=...)); 'darkened' = 1 is the original gel.
    per_image.csv has one row per method, gel and factor; summary.csv the means over gels.

comparison_table.md puts the summaries of every group side by side (metrics as rows, methods as columns), and
benchmark_summary.md the main scores of several benchmarks (evaluate_benchmarks).
"""

import os

import numpy as np
import pandas as pd

from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty
from gelgenie.segmentation.helper_functions.segments import KNOWN_SEGMENTS
from gelgenie.segmentation.metrics.object_metrics import FAINT_CONTRAST, false_objects_in_empty_gels, percentage
from gelgenie.segmentation.metrics.segmentation_metrics import (GROUP_TITLES, GROUPS, METRIC_TITLES, SUMMARY_METRICS,
                                                                  macro_dice)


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
    create_dir_if_empty(folder)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(folder, 'per_image.csv'), index=False)
    summarise(table).to_csv(os.path.join(folder, 'summary.csv'), index=False)
    by_dataset(table).to_csv(os.path.join(folder, 'by_dataset.csv'))
    with open(os.path.join(folder, 'summary.md'), 'w') as f:
        f.write(f'# {GROUP_TITLES[group]}\n\nMean ± SD over gels (sample SD).  Gels where a metric is undefined '
                f'(e.g. no ground-truth pixels of the class) are left out, giving the n shown.\n\n'
                + to_markdown(summary_text_table(table, methods=methods)) + '\n')
    return table


def summarise_macro_dice(tables, methods):
    """
    Macro Dice of each method: columns method, class ('band', 'well', 'foreground'), dice and n (gels scored for the class).
    :param tables: {group: per-image DataFrame}
    """
    rows = []
    for method in methods:
        scores = {name: tables[name].loc[tables[name]['method'] == method, 'dice'] for name in KNOWN_SEGMENTS if name in tables}
        scores = {name: values for name, values in scores.items() if len(values)}
        rows += [{'method': method, 'class': name, 'dice': value,
                  'n': int(scores[name].notna().sum()) if name in scores else None}
                 for name, value in macro_dice(scores).items()]
    table = pd.DataFrame(rows, columns=['method', 'class', 'dice', 'n'])
    return table.astype({'n': 'Int64'})  # the foreground mean has no number of gels of its own


def write_macro_dice(metrics_folder, tables, methods):
    """Writes macro_dice/summary.csv."""
    folder = os.path.join(metrics_folder, 'macro_dice')
    create_dir_if_empty(folder)
    summarise_macro_dice(tables, methods).to_csv(os.path.join(folder, 'summary.csv'), index=False)


def macro_dice_text_table(tables, methods):
    """Macro Dice per class (rows) x methods (columns), as text with the number of gels."""
    summary = summarise_macro_dice(tables, methods).set_index(['method', 'class'])
    names = [name for name in (*KNOWN_SEGMENTS, 'foreground') if name in summary.index.get_level_values('class')]

    def text(method, name):
        if (method, name) not in summary.index:
            return 'n/a'
        dice, n = summary.loc[(method, name)]
        return mean_sd_text(dice, np.nan, 1) + ('' if pd.isna(n) or pd.isna(dice) else f' (n={int(n)})')

    return pd.DataFrame({m: [text(m, name) for name in names] for m in methods},
                        index=[f'Macro {name.capitalize()} Dice' for name in names])


def summarise_objects(table):
    """Objects found per method and class, with the counts of all gels added up."""
    counts = ['labelled', 'found', 'faint', 'faint_found', 'predicted', 'false']
    empty = [false_objects_in_empty_gels(rows) for _, rows in table.groupby(['method', 'class'], sort=False)]
    table = table.reindex(columns=['method', 'class'] + counts)  # a well-only model has no faint columns
    summary = table.groupby(['method', 'class'], sort=False)[counts].sum().astype(int).reset_index()
    summary['found_pct'] = [percentage(f, n) for f, n in zip(summary['found'], summary['labelled'])]
    summary['faint_found_pct'] = [percentage(f, n) for f, n in zip(summary['faint_found'], summary['faint'])]
    return pd.concat([summary, pd.DataFrame(empty)], axis=1)


def summarise_darkened(table):
    """Mean Dice over gels per method and darkening factor."""
    columns = [c for c in ('band_dice', 'well_dice') if c in table]
    return table.groupby(['method', 'darkened'], sort=False)[columns].mean().reset_index()


def write_extra_tables(metrics_folder, name, rows, summarise_rows):
    """Writes per_image.csv and summary.csv of objects_found or darkened.  Returns the per-image DataFrame."""
    folder = os.path.join(metrics_folder, name)
    create_dir_if_empty(folder)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(folder, 'per_image.csv'), index=False)
    summarise_rows(table).to_csv(os.path.join(folder, 'summary.csv'), index=False)
    return table


def _found_text(found, total):
    return f'{found}/{total} ({percentage(found, total):.1f}%)' if total else 'n/a'


def objects_text_table(table, methods):
    """Objects found (rows) x methods (columns), as text."""
    summary = summarise_objects(table).set_index(['method', 'class'])
    rows = {'Bands found': ('band', 'found', 'labelled'), 'Faint bands found': ('band', 'faint_found', 'faint'),
            'False bands': ('band', 'false', None), 'Wells found': ('well', 'found', 'labelled'),
            'False wells': ('well', 'false', None)}
    text = {method: [] for method in methods}
    for method in methods:
        for name, count, total in rows.values():
            if (method, name) not in summary.index:
                text[method].append('n/a')
                continue
            row = summary.loc[(method, name)]
            text[method].append(str(int(row[count])) if total is None else _found_text(int(row[count]), int(row[total])))
    objects = pd.DataFrame(text, index=list(rows))
    wells = summary[summary.index.get_level_values('class') == 'well'].droplevel('class')
    if (wells['empty_gels'] > 0).any():  # gels known to have no wells
        extra = {m: [_found_text(int(row['empty_gels_with_false']), int(row['empty_gels'])),
                     f'{row["false_per_empty_gel"]:.2f}', f'{row["false_area_pct"]:.3f}%'] for m, row in wells.iterrows()}
        objects = pd.concat([objects, pd.DataFrame({m: extra.get(m, ['n/a'] * 3) for m in methods}, index=[
            'Gels without wells: with false wells', 'Gels without wells: false wells per gel',
            'Gels without wells: area predicted as well'])])
    return objects


def darkened_text_table(table, methods):
    """Mean Dice per class and darkening factor (rows) x methods (columns), as text."""
    summary = summarise_darkened(table).set_index(['method', 'darkened'])
    rows = [(column, factor) for column in ('band_dice', 'well_dice') if column in summary
            for factor in dict.fromkeys(table['darkened'])]
    names = {(c, f): f'{c.split("_")[0].capitalize()} Dice, ' + ('original' if f == 1 else f'{f:g}x darker')
             for c, f in rows}
    text = {m: [mean_sd_text(summary[c].get((m, f), np.nan), np.nan, 1) for c, f in rows] for m in methods}
    return pd.DataFrame(text, index=[names[row] for row in rows])


def benchmark_markdown(results, title, methods):
    """
    The main scores of several benchmarks, one section each: mean Dice, bands and wells found, and Dice when darkened.
    :param results: {benchmark name: tables returned by evaluate()}
    """
    text = f'# {title}\n\nDice values are means over gels; bands and wells found are totals over gels.\n'
    for name, tables in results.items():
        parts = [pd.DataFrame({m: [mean_sd_text(tables[g].loc[tables[g]['method'] == m, 'dice'].mean(), np.nan, 1)]
                               for m in methods}, index=[f'{GROUP_TITLES[g]} Dice'])
                 for g in ('band', 'well', 'mean_band_well') if g in tables]
        parts.append(macro_dice_text_table(tables, methods).tail(1))  # the foreground
        parts.append(objects_text_table(tables['objects_found'], methods))
        if 'darkened' in tables:
            dark = darkened_text_table(tables['darkened'], methods)
            parts.append(dark[~dark.index.str.endswith('original')])
        gels = tables['objects_found'].groupby(['dataset', 'image']).ngroups
        text += f'\n## {name} ({gels} gels)\n\n' + to_markdown(pd.concat(parts)) + '\n'
    return text


def comparison_markdown(tables, title, methods):
    """
    One markdown page with a section per metric group (metrics as rows, methods as columns).  A method only appears
    in the groups it is scored in, e.g. a band-only model only in the Band section.
    :param tables: {group: per-image DataFrame}, plus objects_found and darkened if there are any
    """
    text = f'# {title}\n\nMean ± SD over gels (sample SD).  Undefined values (e.g. no ground-truth wells) are left ' \
           f'out; (n=...) shows how many gels count when that is fewer than all.\n'
    for group in GROUPS:
        if group not in tables:
            continue
        table = tables[group]
        group_methods = [m for m in methods if m in set(table['method'])]
        text += f'\n## {GROUP_TITLES[group]}\n\n' + to_markdown(summary_text_table(table, methods=group_methods)) + '\n'
    text += ('\n## Macro Dice\n\nMean Dice of each class over the gels that have it (n), and the mean of these class means '
             '(foreground).  Training validation uses the same calculation.\n\n'
             + to_markdown(macro_dice_text_table(tables, methods)) + '\n')
    if 'objects_found' in tables:
        table = tables['objects_found']
        text += (f'\n## Bands and wells found\n\nTotals over all gels.  Faint: contrast below {FAINT_CONTRAST:.0%} of '
                 f'the full range of the image file.  False: predicted where nothing is labelled.\n\n'
                 + to_markdown(objects_text_table(table, methods)) + '\n')
    if 'darkened' in tables:
        table = tables['darkened']
        text += ('\n## Darkened gels\n\nMean Dice on darkened copies of the same gels.  A model that copes with any '
                 'intensity range scores the same in every row.\n\n'
                 + to_markdown(darkened_text_table(table, list(dict.fromkeys(table['method'])))) + '\n')
    return text
