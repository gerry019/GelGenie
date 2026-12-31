# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Builds the gelgenie_2027 dataset by copying gels from the older datasets, which are only ever read.

    gelgenie_2027/<lab>/{images,val_images,test_images}/M_1.tif     exact copies of the original image files
    gelgenie_2027/<lab>/{masks,val_masks,test_masks}/BW_M_1.png     0 background, 1 band, 2 well
    gelgenie_2027/metadata/sources.csv                              where each gel came from
    gelgenie_2027/metadata/duplicates_removed.csv                   gels deleted as duplicates, and the gel kept instead
    gelgenie_2027/metadata/report.csv                               number of gels per lab

Masks start with BW_ if bands and wells were labelled, and with B_ if only bands were.  They are saved as 8-bit PNGs,
which are lossless and far smaller than the original TIFFs.  Every gel keeps its train/val/test partition.

After copying, gels with exactly the same pixels as another gel are deleted from the new dataset (never from the sources).

Gels that are already in the new dataset are skipped, so nothing is overwritten and sources can be added later.
Images are copied byte for byte, so their bit depth, colour channels and extension (.tif, .Tif, .jpg...) stay the same.

Run it in the GGV2 env, with the settings at the bottom of this file (--dry_run or --copy on the command line override them).
"""

import csv
import hashlib
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from os.path import basename, exists, join, splitext

import imageio
import numpy as np
import rich_click as click
from rich import print as rprint
from rich.table import Table

from gelgenie.segmentation.helper_functions.general_functions import extract_image_names_from_folder, image_stem

PHD_DATA = '/Users/matt/Documents/PhD/research_output/Automatic_Gel_Analyzer/data'
UM_DATA = '/Users/matt/Documents/UM_collabs/gertrude_gelgenie_2025_26/data'
MAXIMAL = f'{PHD_DATA}/processed_gels/maximal_set'
EXTERNAL = f'{PHD_DATA}/gels_for_paper_revisions/assembled_set'
ZENODO = f'{UM_DATA}/zenodo_oct_2026'
OUTPUT = f'{UM_DATA}/gelgenie_2027'
METADATA = f'{OUTPUT}/metadata'
SOURCES_CSV = f'{METADATA}/sources.csv'
DUPLICATES_CSV = f'{METADATA}/duplicates_removed.csv'
REPORT_CSV = f'{METADATA}/report.csv'


def stella_names():
    """The short names (0, t_0, v_0...) that the published datasets use for the stella gels."""
    with open(f'{MAXIMAL}/stella_gels/name_index_for_zotero_export.csv', newline='') as f:
        return {image_stem(row['Original Name']): image_stem(row['New Name']) for row in csv.DictReader(f)}


@dataclass
class Source:
    """
    One folder of gels.
    :param prefix: Start of the new names: gel 1 becomes <prefix>_1
    :param lab: Folder of the new dataset that the gels go to
    :param folder: Folder with images/ and masks/ (and val_ and test_ versions of them)
    :param wells: Folder with the same gels, but with wells labelled too (used instead of folder for the gels it has)
    :param names: New names of gels, if they should not keep their own
    :param only: Start of the names of the gels to use (default: all)
    :param test_only: The folder has no partitions, and all its gels are test gels
    """
    prefix: str
    lab: str
    folder: str
    wells: str = None
    names: dict = field(default_factory=dict)
    only: tuple = ('',)
    test_only: bool = False


SOURCES = [
    Source('M', 'dunn_lab', f'{MAXIMAL}/matthew_gels', f'{ZENODO}/matthew_gels'),
    Source('M2', 'dunn_lab', f'{MAXIMAL}/matthew_gels_2', f'{ZENODO}/matthew_gels_2'),
    Source('N', 'dunn_lab', f'{MAXIMAL}/nathan_gels', f'{ZENODO}/nathan_gels'),
    Source('Q', 'dunn_lab', f'{MAXIMAL}/quantitation_ladder_gels', f'{ZENODO}/quantitation_ladder_gels'),
    Source('S', 'shih_lab', f'{MAXIMAL}/stella_gels', f'{ZENODO}/stella_gels_for_finetuning', names=stella_names()),
    Source('H', 'wei_lab', EXTERNAL, f'{ZENODO}/external_gels', only=('2021',), test_only=True),
    Source('J', 'arthanari_lab', EXTERNAL, f'{ZENODO}/external_gels', only=('Picture',), test_only=True),
    Source('R', 'arthanari_lab', EXTERNAL, f'{ZENODO}/external_gels', only=('CB ',), test_only=True),
    Source('T', 'simmel_lab', EXTERNAL, f'{ZENODO}/external_gels', only=('Gel_',), test_only=True),
    Source('Y', 'liu_lab', EXTERNAL, f'{ZENODO}/external_gels', only=('2019', '2020'), test_only=True),
    Source('O', 'oncimmune', f'{UM_DATA}/oncimmune_data'),  # private: only release with permission
]


def find_pairs(folder, split):
    """{gel name: (image path, mask path)} of one partition ('', 'val_' or 'test_') of a folder."""
    images = extract_image_names_from_folder(join(folder, f'{split}images'))
    files = [name for name in os.listdir(join(folder, f'{split}images')) if not name.startswith('.')]
    unknown = set(files) - {basename(path) for path in images}
    if unknown:
        raise RuntimeError(f'Files in {folder}/{split}images with an extension that GelGenie does not read: {unknown}')

    masks = {image_stem(path): path for path in extract_image_names_from_folder(join(folder, f'{split}masks'))}
    return {image_stem(path): (path, masks[image_stem(path)]) for path in images}


def list_gels():
    """Every gel of the new dataset, as a dict with its new name, lab, partition, label type and source files."""
    gels, used = [], set()
    for source in SOURCES:
        for split in ['test_'] if source.test_only else ['', 'val_', 'test_']:
            with_wells = find_pairs(source.wells, split) if source.wells else {}
            for old_name, pair in find_pairs(source.folder, '' if source.test_only else split).items():
                if not old_name.startswith(source.only):
                    continue
                name = source.names.get(old_name, old_name)
                labels = 'BW' if name in with_wells else 'B'
                image, mask = with_wells.get(name, pair)  # image and mask always come from the same folder
                used.add(image)
                gels.append(dict(name=f'{source.prefix}_{name}', lab=source.lab, split=split, labels=labels,
                                 source_image=image, source_mask=mask))

    # safety checks: no two gels with the same name, and no gel with labelled wells left behind
    repeated = [name for name, count in Counter(gel['name'] for gel in gels).items() if count > 1]
    if repeated:
        raise RuntimeError(f'Several gels would get the same name: {repeated}')
    missed = [image for folder in {s.wells for s in SOURCES if s.wells} for split in ['', 'val_', 'test_']
              if exists(join(folder, f'{split}images'))
              for image, _ in find_pairs(folder, split).values() if image not in used]
    if missed:
        raise RuntimeError(f'Gels with labelled wells that match no gel of their source: {missed}')
    return gels


def copy_gel(gel, image_path):
    """Writes the mask of a gel as a PNG, then copies its image (last, so an interrupted gel is redone next time)."""
    mask = imageio.v2.imread(gel['source_mask'])
    if mask.dtype != np.uint8 or mask.max() > (2 if gel['labels'] == 'BW' else 1):
        raise RuntimeError(f'Unexpected labels in {gel["source_mask"]}')
    if mask.shape != imageio.v2.imread(gel['source_image']).shape[:2]:  # greyscale, RGB or RGBA, any bit depth
        raise RuntimeError(f'{gel["source_image"]} and its mask have different sizes')

    mask_folder = join(OUTPUT, gel['lab'], f'{gel["split"]}masks')
    os.makedirs(mask_folder, exist_ok=True)
    os.makedirs(os.path.dirname(image_path), exist_ok=True)
    imageio.v2.imwrite(join(mask_folder, f'{gel["labels"]}_{gel["name"]}.png'), mask)
    shutil.copy2(gel['source_image'], image_path)


def add_csv_row(path, row):
    """Adds a dict to a CSV file, with a header if the file is new."""
    new_file = not exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def removed_duplicates():
    """The gels deleted as duplicates so far, in this run and earlier ones."""
    if not exists(DUPLICATES_CSV):
        return []
    with open(DUPLICATES_CSV, newline='') as f:
        return list(csv.DictReader(f))


def list_dataset():
    """Every gel that is now in the new dataset, as a dict with its name, lab, partition, label type and files."""
    gels = []
    for lab in sorted({source.lab for source in SOURCES}):
        for split in ['', 'val_', 'test_']:
            for image in extract_image_names_from_folder(join(OUTPUT, lab, f'{split}images')):
                name = image_stem(image)
                masks = {labels: join(OUTPUT, lab, f'{split}masks', f'{labels}_{name}.png') for labels in ['B', 'BW']}
                found = [labels for labels, mask in masks.items() if exists(mask)]
                if len(found) != 1:
                    raise RuntimeError(f'{image} should have one mask, but has {len(found)}')
                gels.append(dict(name=name, lab=lab, split=split, labels=found[0], image=image, mask=masks[found[0]]))
    return gels


def find_duplicates(gels):
    """
    Pairs of (gel to delete, gel to keep) for gels whose images have exactly the same pixels.  The gel to keep is a test
    gel if there is one, then a validation gel, then a training gel; within a partition, a gel with labelled wells.
    """
    groups = {}
    for gel in gels:
        pixels = imageio.v2.imread(gel['image'])
        key = (pixels.shape, str(pixels.dtype), hashlib.sha256(pixels.tobytes()).hexdigest())
        groups.setdefault(key, []).append(gel)

    duplicates = []
    for group in groups.values():
        group.sort(key=lambda gel: (['test_', 'val_', ''].index(gel['split']), gel['labels'] != 'BW', gel['name']))
        duplicates += [(gel, group[0]) for gel in group[1:]]
    return duplicates


def delete_gel(gel, kept):
    """Deletes the image and mask of a duplicate from the new dataset, after recording it."""
    for path in (gel['image'], gel['mask']):
        if not os.path.realpath(path).startswith(os.path.realpath(OUTPUT) + os.sep):
            raise RuntimeError(f'Refusing to delete {path}: it is not in {OUTPUT}')
    add_csv_row(DUPLICATES_CSV, dict(name=gel['name'], lab=gel['lab'], split=gel['split'].rstrip('_') or 'train',
                                     labels=gel['labels'], kept=kept['name'],
                                     kept_split=kept['split'].rstrip('_') or 'train', kept_labels=kept['labels']))
    os.remove(gel['image'])
    os.remove(gel['mask'])


def make_report(gels, removed_labs):
    """
    Number of gels per lab and in total.
    :param gels: The gels left after removing duplicates
    :param removed_labs: The lab of each removed duplicate
    :return: list of dicts, one per lab and one for the total
    """
    rows = []
    for lab in sorted({source.lab for source in SOURCES}) + ['TOTAL']:
        own = [gel for gel in gels if lab in (gel['lab'], 'TOTAL')]
        splits = Counter(gel['split'] for gel in own)
        rows.append({'lab': lab, 'train': splits[''], 'val': splits['val_'], 'test': splits['test_'], 'images': len(own),
                     'with well masks (BW)': sum(gel['labels'] == 'BW' for gel in own),
                     'bands only (B)': sum(gel['labels'] == 'B' for gel in own),
                     'duplicates deleted': len(removed_labs) if lab == 'TOTAL' else removed_labs.count(lab)})
    return rows


def print_report(rows, title):
    table = Table(title=title)
    for column in rows[0]:
        table.add_column(column, justify='left' if column == 'lab' else 'right')
    for row in rows:
        table.add_row(*[str(value) for value in row.values()], style='bold' if row['lab'] == 'TOTAL' else None)
    rprint(table)


@click.command()
@click.option('--dry_run/--copy', default=True, help='Only show what would be done, or really do it.')
def main(dry_run):
    """Copies the gels in SOURCES to the gelgenie_2027 dataset, deletes duplicates from it and reports what it holds."""
    if not dry_run:
        os.makedirs(METADATA, exist_ok=True)
    removed_names = {row['name'] for row in removed_duplicates()}  # not copied again
    new_gels = []
    for gel in list_gels():
        extension = splitext(basename(gel['source_image']))[1]
        image_path = join(OUTPUT, gel['lab'], f'{gel["split"]}images', gel['name'] + extension)
        if exists(image_path) or gel['name'] in removed_names:
            continue
        new_gels.append(gel)
        if dry_run:
            print(f'{gel["source_image"]}  ->  {image_path}  ({gel["labels"]})')
        else:
            copy_gel(gel, image_path)
            add_csv_row(SOURCES_CSV, {**gel, 'split': gel['split'].rstrip('_') or 'train'})
    print(f'{"Would copy" if dry_run else "Copied"} {len(new_gels)} gels')

    gels = list_dataset()
    if dry_run:  # the new gels are not in the dataset yet, so look at their source images (without deleting anything)
        gels += [{**gel, 'image': gel['source_image']} for gel in new_gels]
    duplicates = find_duplicates(gels)
    for gel, kept in duplicates:
        print(f'{"Would delete" if dry_run else "Deleting"} {gel["name"]} ({gel["split"] or "train_"}images, '
              f'{gel["labels"]}): same image as {kept["name"]} ({kept["split"] or "train_"}images, {kept["labels"]})')
        if not dry_run:
            delete_gel(gel, kept)

    if dry_run:
        deleted = {gel['name'] for gel, _ in duplicates}
        gels = [gel for gel in gels if gel['name'] not in deleted]
        removed_labs = [row['lab'] for row in removed_duplicates()] + [gel['lab'] for gel, _ in duplicates]
    else:
        gels = list_dataset()
        removed_labs = [row['lab'] for row in removed_duplicates()]
    report = make_report(gels, removed_labs)
    print_report(report, 'gelgenie_2027 (dry run: what it would hold)' if dry_run else 'gelgenie_2027')
    if not dry_run:
        with open(REPORT_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)


if __name__ == '__main__':
    main(default_map=dict(
        dry_run=False,  # True: only show what would be done.  False: copy the gels and delete duplicates from the copy
    ))
