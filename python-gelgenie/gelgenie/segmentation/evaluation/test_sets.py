# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Choosing the gels to evaluate on.

A GelSet is one folder of gel images (optionally with a matching folder of masks), with a name used in tables and
output folders.  GelSets can be built from explicit folders (`gel_sets_from_folders`) or found under a data root
(`select_gel_sets`), which looks for every folder holding `test_images/` + `test_masks/` (or `val_images/` +
`val_masks/`), such as the per-lab folders of the GelGenie Zenodo datasets.  Named presets pick standard subsets.
"""

import os
from dataclasses import dataclass, field
from os.path import basename, dirname, join, normpath, relpath

from gelgenie.segmentation.helper_functions.general_functions import extract_image_names_from_folder, image_stem

# test masks of the October 2026 Zenodo set without visible/labelled wells
NO_WELL_IMAGES = ('132', 'UVP01947May172019', '25_NEB')

# Difficult validation and test gels of the October 2026 Zenodo set, none used to train the C2026 models: many faint bands,
# or bands and wells that both C2026 models miss.  Use it to see quickly whether a change helps.  The gels were partly
# picked for their low scores, so the main test set stays the number to report.
MOST_DIFFICULT_GELS = {
    ('external_gels', 'test'): ['20210113-3 elements-4% agaroase  L R LR LMR from 18nt to 24nt-90V90min',
                                '20211120-2%  agarose 90V 65min ratio test of 250nM and 450nM',
                                '20211207 ATP blocker test- 5mM ATP on 7 different groups of DX structure 90v90min'],
    ('matthew_gels', 'test'): ['205'],
    ('matthew_gels', 'val'): ['224'],
    ('quantitation_ladder_gels', 'test'): ['25_NEB'],
    ('quantitation_ladder_gels', 'val'): ['33_NEB'],
    ('stella_gels_for_finetuning', 'test'): ['t_2'],
    ('stella_gels_for_finetuning', 'val'): ['v_1', 'v_2'],
}

# Named subsets of a data root (matched as substrings of the test folders' paths relative to the root).
# splits: which of the test and validation folders to use (default: test); gels: only these, per (folder, split)
PRESETS = {
    # 22 images: every test folder of the October 2026 Zenodo set
    'multiclass_partition': dict(datasets=['zenodo_oct_2026'], exclude_datasets=[], exclude_images=[]),
    # 15 images: the main test set of Gertrude's thesis (partition minus External group E and the no-well images)
    'main': dict(datasets=['zenodo_oct_2026'], exclude_datasets=['external_gels'], exclude_images=list(NO_WELL_IMAGES)),
    # 10 images: difficult gels (see MOST_DIFFICULT_GELS)
    'most_difficult_gels': dict(datasets=['zenodo_oct_2026'], exclude_datasets=[], exclude_images=[], splits=('test', 'val'),
                 gels=MOST_DIFFICULT_GELS),
    # 18 images: every validation folder of the October 2026 Zenodo set
    'validation': dict(datasets=['zenodo_oct_2026'], exclude_datasets=[], exclude_images=[], splits=('val',)),
    # 4 images: External group E
    'external1': dict(datasets=['external_gels'], exclude_datasets=[], exclude_images=[]),
    # 3 images: Oncimmune (band-only labels)
    'external2': dict(datasets=['oncimmune'], exclude_datasets=[], exclude_images=[]),
}


@dataclass
class GelSet:
    """
    One folder of gels to evaluate.
    :param name: Name used in tables and output folders
    :param image_dir: Folder of gel images
    :param mask_dir: Folder of masks with the same file names (None: no ground truth, segmentation only)
    :param invert: Invert the images before segmentation (for dark bands on a light background)
    :param exclude_images: Image names (without extension) to leave out
    :param image_paths: Only use these image files (default: every image in image_dir)
    """
    name: str
    image_dir: str
    mask_dir: str = None
    invert: bool = False
    exclude_images: tuple = ()
    image_paths: list = field(default=None)

    def images(self):
        """Paths of the gel images in this set, in natural sort order, without the excluded ones."""
        paths = self.image_paths if self.image_paths is not None else extract_image_names_from_folder(self.image_dir)
        return [p for p in paths if image_stem(p) not in set(self.exclude_images)]


def folder_label(image_dir):
    """A readable name for a folder of images: '.../matthew_gels/test_images' gives 'matthew_gels'."""
    name = basename(normpath(image_dir))
    if name in ('images', 'test_images', 'val_images', 'train_images'):
        name = basename(dirname(normpath(image_dir))) or name
    return name


def _unique_names(names):
    seen, unique = {}, []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        unique.append(name if seen[name] == 1 else f'{name}_{seen[name]}')
    return unique


def gel_sets_from_folders(image_dirs, mask_dirs=None, invert=False, image_paths=None, exclude_images=()):
    """
    GelSets from folders given directly.
    :param image_dirs: A folder of images, or a list of them
    :param mask_dirs: The matching mask folder(s), or None
    :param invert: Invert every image
    :param image_paths: Optional list of image files to use; each set keeps those inside its folder
    :param exclude_images: Image names (without extension) to leave out
    :return: list of GelSet
    """
    image_dirs = [image_dirs] if isinstance(image_dirs, (str, os.PathLike)) else list(image_dirs)
    if mask_dirs is None:
        mask_dirs = [None] * len(image_dirs)
    else:
        mask_dirs = [mask_dirs] if isinstance(mask_dirs, (str, os.PathLike)) else list(mask_dirs)
    if len(mask_dirs) != len(image_dirs):
        raise ValueError(f'{len(image_dirs)} image folders but {len(mask_dirs)} mask folders.')
    names = _unique_names([folder_label(d) for d in image_dirs])
    sets = []
    for name, image_dir, mask_dir in zip(names, image_dirs, mask_dirs):
        paths = None
        if image_paths is not None:
            paths = [p for p in image_paths if normpath(dirname(os.path.abspath(p))) == normpath(os.path.abspath(image_dir))]
            if not paths:
                continue
        sets.append(GelSet(name, str(image_dir), str(mask_dir) if mask_dir else None, invert, tuple(exclude_images),
                           image_paths=paths))
    return sets


def find_gel_sets(data_root, split='test'):
    """
    Every folder under data_root holding <split>_images/ and <split>_masks/, named by its path relative to data_root
    (plus the split, unless it is 'test').
    """
    images, masks = f'{split}_images', f'{split}_masks'
    sets = []
    for dirpath, dirnames, _ in sorted(os.walk(data_root)):
        if images in dirnames and masks in dirnames:
            name = relpath(dirpath, data_root)
            name = basename(normpath(data_root)) if name == '.' else name
            name = name.replace(os.sep, '/') + ('' if split == 'test' else f'/{split}')
            sets.append(GelSet(name, join(dirpath, images), join(dirpath, masks)))
    return sorted(sets, key=lambda s: s.name)


def _keep_gels(sets, gels):
    """Limits gel sets to the gels listed per (folder, split).  Raises ValueError if any of those are missing."""
    kept = []
    for s in sets:
        key = (basename(dirname(normpath(s.image_dir))), basename(normpath(s.image_dir)).removesuffix('_images'))
        if key not in gels:
            continue
        paths = {image_stem(p): p for p in extract_image_names_from_folder(s.image_dir)}
        missing = [name for name in gels[key] if name not in paths]
        if missing:
            raise ValueError(f'Gels {missing} not found in {s.image_dir}.')
        s.image_paths = [paths[name] for name in gels[key]]
        kept.append(s)
    return kept


def select_gel_sets(data_root, preset=None, datasets=(), exclude_datasets=(), exclude_images=(), invert=()):
    """
    Finds test folders (for some presets, validation folders) under data_root and picks some of them.
    :param preset: Name of a preset in PRESETS (its datasets are used unless datasets is given; its exclusions are
                   added to the ones given)
    :param datasets: Keep only test folders whose path contains one of these substrings
    :param exclude_datasets: Leave out test folders whose path contains one of these substrings
    :param exclude_images: Image names (without extension) to leave out
    :param invert: Invert the images of test folders whose path contains one of these substrings ('all': every folder)
    :return: list of GelSet (raises ValueError if none match)
    """
    datasets, exclude_datasets, exclude_images = list(datasets), list(exclude_datasets), list(exclude_images)
    splits, gels, all_folders = ('test',), None, not (datasets or exclude_datasets)
    if preset:
        if preset not in PRESETS:
            raise ValueError(f'Unknown test set preset {preset}: choose from {list(PRESETS)}.')
        datasets = datasets or PRESETS[preset]['datasets']
        exclude_datasets += PRESETS[preset]['exclude_datasets']
        exclude_images += PRESETS[preset]['exclude_images']
        splits, gels = PRESETS[preset].get('splits', splits), PRESETS[preset].get('gels')

    sets = [s for split in splits for s in find_gel_sets(data_root, split)]
    if datasets:
        sets = [s for s in sets if any(d in s.name for d in datasets)]
    sets = [s for s in sets if not any(d in s.name for d in exclude_datasets)]
    if gels:
        sets = _keep_gels(sets, gels)
        if sets and all_folders and len(sets) < len(gels):
            raise ValueError(f'Test set {preset} needs gels from {list(gels)}, but only {[s.name for s in sets]} were found '
                             f'under {data_root}.')
    if not sets:
        folders = ' or '.join(f'{split}_images/ + {split}_masks/' for split in splits)
        raise ValueError(f'No matching {folders} folders found under {data_root}.')
    for s in sets:
        s.exclude_images = tuple(exclude_images)
        s.invert = 'all' in invert or any(d in s.name for d in invert)
    return sets
