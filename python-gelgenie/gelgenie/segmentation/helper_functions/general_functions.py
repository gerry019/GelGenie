# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

import glob
import os
import re
from rich.table import Table


def create_summary_table(title, columns, col_colors, data):
    """
    Creates a rich summary table.
    :param title: Table title (string)
    :param columns: Column names (list)
    :param col_colors: Colour of text within each column (list)
    :param data: Data to plot in each row.  Must be a list of tuples, where each tuple is a row
    :return: Formatted rich table
    """
    table = Table(title=title)

    for col, colour in zip(columns, col_colors):
        table.add_column(col, style=colour, no_wrap=True, justify='center')

    for param, val in data:
        table.add_row(param, str(val))
    return table


def create_dir_if_empty(*directories):
    """
    Creates each directory (and any missing parents) if it doesn't exist yet.
    :param directories: One or more folder paths.
    :return: None
    """
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def extract_image_names_from_folder(folder, sorted=True, recursive=False):
    filenames = []
    for extension in ['*.jpg', '*.png', '*.bmp', '*.tif', '*.Tif', '*.TIF', '*.tiff', '*.TIFF', '*.jpeg', '*.JPEG', '*.JPG']:
        if recursive:
            glob_path = os.path.join(folder, '**', extension)
        else:
            glob_path = os.path.join(folder, extension)
        filenames.extend(glob.glob(glob_path, recursive=recursive))

    # remove any duplicates
    filenames = list(dict.fromkeys(filenames))

    if sorted:
        # Sort file names in Natural Order so that numbers starting with 1s don't take priority
        filenames.sort(key=lambda s: [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)])

    return filenames


def image_stem(path):
    """Image name without folder and extension (used to pair images with masks and to name outputs)."""
    return os.path.splitext(os.path.basename(path))[0]


def index_converter(ind, images_per_row, double_indexing=True):
    """
    Converts a singe digit index into a double digit system, if required.
    :param ind: The input single index
    :param images_per_row: The number of images per row in the output figure
    :param double_indexing: Whether or not double indexing is required
    :return: Two split indices or a single index if double indexing not necessary
    """
    if double_indexing:
        return int(ind / images_per_row), ind % images_per_row  # converts indices to double
    else:
        return ind
