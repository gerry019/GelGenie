# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Runs the lane analysis on every label map in a folder and its subfolders, e.g. the output of quick_seg --model_outputs:

python run_lane_analysis.py --input_folder path/to/per_model --output_folder path/to/results

For each gel <gel>_raw_mask.tif, this saves <gel>_lanes.png, <gel>_distances.csv and <gel>_report.txt, in the same
subfolders as the input.  analysis_log.txt lists how each gel went.
"""

import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rich_click as click
from skimage.io import imread

from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty
from gelgenie.segmentation.lane_analysis.ladder import assign_sizes, calibrate, suggest_ladder
from gelgenie.segmentation.lane_analysis.lanes import find_lanes
from gelgenie.segmentation.lane_analysis.reports import band_table, lane_figure, text_report
from gelgenie.segmentation.plotting.evaluation_figures import CONFIDENCE_SUFFIX, MASK_SUFFIX


def parse_sizes(text):
    """'1000,750,500' -> [1000.0, 750.0, 500.0]"""
    try:
        sizes = [float(part) for part in text.replace(';', ',').split(',') if part.strip()]
    except ValueError:
        raise click.BadParameter(f'could not read "{text}": give numbers separated by commas.')
    if any(size <= 0 for size in sizes):
        raise click.BadParameter('sizes must be above 0.')
    return sizes


def parse_lane_numbers(text):
    """'1,4-6' -> [1, 4, 5, 6]"""
    numbers = []
    try:
        for part in filter(None, (p.strip() for p in text.split(','))):
            first, _, last = part.partition('-')
            numbers += range(int(first), int(last or first) + 1)
    except ValueError:
        raise click.BadParameter(f'could not read "{text}": give lane numbers such as 1,3 or 2-5.')
    return numbers


def ask_for_ladders(lanes, sizes):
    """
    Asks which lanes are ladders, their sizes, and (with several ladders) which lanes use which ladder.
    :param sizes: Sizes given on the command line, used for every ladder with that number of bands (or None)
    :return: {lane number: Ladder}
    """
    usable = {lane.number: lane for lane in lanes if len(lane.bands) >= 2}
    suggested = suggest_ladder(lanes)
    if suggested is None:
        return {}

    def read_ladder_lanes(text):
        numbers = list(dict.fromkeys(parse_lane_numbers(text)))
        if any(number not in usable for number in numbers):
            raise click.BadParameter(f'choose from the lanes with at least two bands: {", ".join(map(str, usable))}.')
        return numbers

    if click.confirm(f'Use lane {suggested.number} as the ladder?', default=True):
        numbers = [suggested.number]
    else:
        numbers = click.prompt('Ladder lane(s), e.g. 1 or 1,8 (press enter for no ladder)', default='',
                               show_default=False, value_proc=read_ladder_lanes)

    ladders = []
    for number in numbers:
        count = len(usable[number].bands)

        def read_sizes(text):
            values = parse_sizes(text)
            if len(values) != count:
                raise click.BadParameter(f'got {len(values)} sizes, but the lane has {count} bands.')
            return values

        lane_sizes = sizes if sizes and len(sizes) == count else click.prompt(
            f'{count} sizes in bp/kDa for lane {number}, from top to bottom', value_proc=read_sizes)
        ladders.append(calibrate(usable[number], lane_sizes))

    if len(ladders) == 1:
        return {lane.number: ladders[0] for lane in lanes}
    ladder_by_lane = {}
    for ladder in ladders:
        for number in click.prompt(f'Lanes that use ladder lane {ladder.lane.number}, e.g. 2,3 or 2-5', default='',
                                   show_default=False, value_proc=parse_lane_numbers):
            ladder_by_lane[number] = ladder
    return ladder_by_lane | {ladder.lane.number: ladder for ladder in ladders}  # a ladder lane uses its own ladder


def automatic_ladder(lanes, sizes):
    """
    Uses the lane with the most bands as the ladder of every lane, without asking.
    :return: {lane number: Ladder} (empty if there is no usable ladder), reason why there is none (or None)
    """
    lane = suggest_ladder(lanes)
    if not sizes:
        return {}, 'no ladder sizes were given'
    if lane is None:
        return {}, 'no lane has two or more bands'
    if len(sizes) != len(lane.bands):
        return {}, f'lane {lane.number} (most bands) has {len(lane.bands)} bands, but {len(sizes)} sizes were given'
    ladder = calibrate(lane, sizes)
    return {lane.number: ladder for lane in lanes}, None


def analyse_gel(mask_file, output_folder, method='auto', ladder_sizes=None, interactive=False, area_filter=True,
                confidence_filter=True):
    """
    Finds the lanes of one gel, measures its bands and saves the figure, table and report.
    :param mask_file: Label map (0 background, 1 band, 2 well).  For <gel>_raw_mask.tif, <gel>_confidence_map.tif is
                      used for the confidence filter if it exists.
    :param output_folder: Folder for the outputs (created if needed)
    :param method: How to find lanes: 'auto', 'wells' or 'bands' (see lanes.py)
    :param ladder_sizes: Sizes of the ladder bands in bp or kDa, from top to bottom
    :param interactive: Show the lanes and ask which one is the ladder.  Otherwise the lane with the most bands is used.
    :param area_filter: Remove very small detections
    :param confidence_filter: Remove detections with a low mean confidence
    :return: GelLanes, table of bands (DataFrame), list of notes about the analysis
    """
    mask_file, output_folder = Path(mask_file), Path(output_folder)
    name = mask_file.name.removesuffix(MASK_SUFFIX) if mask_file.name.endswith(MASK_SUFFIX) else mask_file.stem
    notes = []

    confidence_file = mask_file.with_name(name + CONFIDENCE_SUFFIX)
    confidence = imread(confidence_file).astype(np.float32) if confidence_filter and confidence_file.is_file() else None
    if confidence_filter and confidence is None:
        notes.append('Confidence filter not applied: no confidence map found')

    label_map = imread(mask_file)
    gel = find_lanes(label_map, method, confidence, area_filter)

    if interactive:
        preview = lane_figure(label_map, gel, title=name)
        if plt.get_backend().lower() != 'agg':  # agg cannot open windows
            plt.show(block=False)
            plt.pause(0.1)
        try:
            ladder_by_lane = ask_for_ladders(gel.lanes, ladder_sizes)
            problem = 'no ladder was chosen'
        finally:
            plt.close(preview)
    else:
        ladder_by_lane, problem = automatic_ladder(gel.lanes, ladder_sizes)
    if not ladder_by_lane:
        notes.append(f'No sizes estimated: {problem}')
    for ladder in {id(ladder): ladder for ladder in ladder_by_lane.values()}.values():
        if np.any(np.diff(ladder.log_sizes) >= 0):
            notes.append(f'Check the ladder in lane {ladder.lane.number}: its sizes do not decrease from top to bottom')
    assign_sizes(gel.lanes, ladder_by_lane)

    create_dir_if_empty(output_folder)
    table = band_table(gel, ladder_by_lane, name)
    table.to_csv(output_folder / f'{name}_distances.csv', index=False)
    (output_folder / f'{name}_report.txt').write_text(text_report(gel, table, notes, mask_file), encoding='utf-8')
    figure = lane_figure(label_map, gel, ladder_by_lane, title=name)
    figure.savefig(output_folder / f'{name}_lanes.png', dpi=150)
    plt.close(figure)
    return gel, table, notes


def _describe(outcome):
    """One line about how the analysis of a gel went."""
    if isinstance(outcome, Exception):
        return f'FAILED: {outcome}'
    gel, table, notes = outcome
    return '; '.join([f'{len(gel.lanes)} lanes found from {gel.method}, {len(table)} bands', *notes])


def analyse_gels(jobs, **settings):
    """
    Runs analyse_gel on several gels.  A gel that fails does not stop the others.
    :param jobs: List of (name, label map, output folder)
    :param settings: Settings of analyse_gel (method, ladder_sizes, interactive, area_filter, confidence_filter)
    :return: List of (name, outcome), where the outcome is what analyse_gel returned, or the exception it raised
    """
    results = []
    for index, (name, mask_file, output_folder) in enumerate(jobs, start=1):
        click.echo(f'[{index}/{len(jobs)}] {name}')
        try:
            outcome = analyse_gel(mask_file, output_folder, **settings)
        except Exception as e:  # noqa: BLE001 - one bad file should not stop the others
            outcome = e
        click.echo(f'   {_describe(outcome)}')
        results.append((name, outcome))
    return results


def write_log(path, results):
    """Writes analysis_log.txt: how each gel went (with the traceback of failures).  Returns the number of failures."""
    failed = sum(isinstance(outcome, Exception) for _, outcome in results)
    lines = [f'{len(results) - failed} of {len(results)} gels analysed', '']
    for name, outcome in results:
        lines.append(f'{name}: {_describe(outcome)}')
        if isinstance(outcome, Exception):
            lines.append(''.join(traceback.format_exception(outcome)))
    create_dir_if_empty(Path(path).parent)
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return failed


@click.command()
@click.option('--input_folder', required=True, type=click.Path(exists=True, file_okay=False),
              help='Folder with label maps. Subfolders are searched too.')
@click.option('--output_folder', required=True, type=click.Path(file_okay=False), help='Folder for the results.')
@click.option('--lanes', 'method', default='auto', show_default=True, type=click.Choice(['auto', 'wells', 'bands']),
              help='Find lanes from the wells or from the band positions. auto uses the wells if a gel has any.')
@click.option('--mask_pattern', default='*' + MASK_SUFFIX, show_default=True,
              help='File name pattern of the label maps.')
@click.option('--ladder_sizes', help='Sizes of the ladder bands in bp or kDa, from top to bottom, separated by '
                                     'commas (e.g. "1000,750,500,250").')
@click.option('--non_interactive', is_flag=True,
              help='Ask nothing: use the lane with the most bands as the ladder, with --ladder_sizes. Gels where the '
                   'number of bands does not match are analysed without sizes.')
@click.option('--no_area_filter', is_flag=True, help='Keep very small bands and wells.')
@click.option('--no_confidence_filter', is_flag=True, help='Keep bands and wells with a low model confidence.')
def main(input_folder, output_folder, method, mask_pattern, ladder_sizes, non_interactive, no_area_filter,
         no_confidence_filter):
    """Organise the bands of segmented gels into lanes and estimate their sizes."""
    sizes = parse_sizes(ladder_sizes) if ladder_sizes else None
    input_folder, output_folder = Path(input_folder), Path(output_folder)
    mask_files = sorted(input_folder.rglob(mask_pattern))
    if not mask_files:
        raise click.ClickException(f'No files matching {mask_pattern} found in {input_folder}.')

    jobs = [(str(f.relative_to(input_folder)), f, output_folder / f.relative_to(input_folder).parent)
            for f in mask_files]
    results = analyse_gels(jobs, method=method, ladder_sizes=sizes, interactive=not non_interactive,
                           area_filter=not no_area_filter, confidence_filter=not no_confidence_filter)
    failed = write_log(output_folder / 'analysis_log.txt', results)
    click.echo(f'{len(results) - failed} of {len(results)} gels analysed. Results saved to {output_folder}')
    if failed:
        raise click.ClickException(f'{failed} gel(s) failed: see {output_folder / "analysis_log.txt"}')


if __name__ == '__main__':
    main()
