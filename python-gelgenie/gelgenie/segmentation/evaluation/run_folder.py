# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Named run folders: every evaluation run gets <output_root>/<run_name>/ plus a run_info.toml describing it."""

import os
import time

import toml

from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty


def prepare_run_folder(output_root, run_name, overwrite=False):
    """
    Creates <output_root>/<run_name>/.  Raises FileExistsError if it already holds files, unless overwrite is set.
    :return: path of the run folder
    """
    folder = os.path.join(output_root, run_name)
    if os.path.isdir(folder) and os.listdir(folder) and not overwrite:
        raise FileExistsError(f'Run folder {folder} already exists and is not empty: pick a new run name or allow '
                              f'overwriting.')
    create_dir_if_empty(folder)
    return folder


def write_run_info(folder, info):
    """Writes run_info.toml (the given settings plus the date and time)."""
    info = {'date': time.strftime('%Y-%m-%d %H:%M'), **info}
    with open(os.path.join(folder, 'run_info.toml'), 'w') as f:
        toml.dump(info, f)
