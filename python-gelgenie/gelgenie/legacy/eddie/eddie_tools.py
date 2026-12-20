# SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

# Helpers for the University of Edinburgh EDDIE cluster, used for the original GelGenie paper.
# These used to be the `gen_eddie_qsub` and `pull_model` CLI commands. They are no longer installed
# as commands; run this file directly if you still need them, e.g. `python eddie_tools.py gen --help`.

import os
import shutil
import subprocess

import rich_click as click

from gelgenie.segmentation.helper_functions.general_functions import create_dir_if_empty
from gelgenie.segmentation.helper_functions.stat_functions import load_statistics

eddie_folder = os.path.abspath(os.path.join(__file__, os.path.pardir))


@click.command()
@click.option('--config_name', '-c', default=None,
              help='[String] Name or path of the config file to be read in (without .toml)')
@click.option('--batch_file', '-b', default=None,
              help='[String] Name or path of the batch file to be generated (with/without .sh)')
def generate_eddie_batch_file(config_name, batch_file):
    """
    Generates a batch file for running model training on the eddie cluster.
    """

    default_batch_file = os.path.join(eddie_folder, 'eddie_model_training_template.sh')

    with open(default_batch_file, 'r') as f:
        template_lines = f.readlines()

    for index, line in enumerate(template_lines):
        if 'YYYYYY' in line:
            if os.path.exists(config_name):
                template_lines[index] = 'gelseg_train --parameter_config %s\n' % config_name
            else:
                template_lines[index] = template_lines[index].replace('YYYYYY', config_name.replace('.toml', ''))
            break

    if '.sh' not in batch_file:
        batch_file = batch_file + '.sh'

    with open(batch_file, 'w') as f:
        for line in template_lines:
            f.write(line)


@click.command()
@click.option('--loc', default='/exports/csce/eddie/eng/groups/DunnGroup/matthew/models_gelgenie',
              help='server source directory', show_default=True)
@click.option('--name', '-n', help='experiment folder')
@click.option('--server', default='eddie', help='server name', show_default=True)
@click.option('--out', default='/Users/matt/Desktop/', help='output directory', show_default=True)
@click.option('--verbose', is_flag=True)
@click.option('--pull_last_epoch_results', '-pl', is_flag=True)
@click.option('--pull_best_epoch_results', '-pb', is_flag=True)
def pull_server_data(loc, name, server, out, verbose, pull_last_epoch_results, pull_best_epoch_results):
    data_contents = ['training_logs/metric_plots.pdf', 'training_logs/training_stats.csv', 'time_log.txt',
                     'config.toml', 'model_summary.txt', 'model_structure.txt']

    data_combined = '{'
    for d in data_contents:
        data_combined = data_combined + d + ','
    data_combined = data_combined[:-1]
    data_combined += '}'

    data_combined = os.path.join(loc, name, data_combined)
    out_folder = os.path.join(out, name)
    results_folder = os.path.join(out_folder, 'training_logs')
    samples_folder = os.path.join(out_folder, 'segmentation_samples')

    create_dir_if_empty(out_folder, results_folder, samples_folder)

    command = 'scp %s:%s %s' % (server, data_combined, out_folder)
    if verbose:
        print('Command run:', command)
    process = subprocess.Popen(command,
                               shell=True,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    stdout, stderr = process.communicate()

    if verbose:
        print(stdout)
        print(stderr)
    for stats_file in ['metric_plots.pdf', 'training_stats.csv']:
        shutil.move(os.path.join(out_folder, stats_file), os.path.join(results_folder, stats_file))

    if pull_last_epoch_results:
        summary_file = load_statistics(results_folder, 'training_stats.csv', config='pd')  # loads model training stats
        load_epoch = len(summary_file['Training Loss'])
        epoch_file = os.path.join(loc, name, 'segmentation_samples', f"sample_epoch_{load_epoch}*.pdf")
        command = 'scp %s:%s %s' % (server, epoch_file, samples_folder)
        process = subprocess.Popen(command,
                                   shell=True,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()

    if pull_best_epoch_results:
        summary_file = load_statistics(results_folder, 'training_stats.csv', config='pd')  # loads model training stats
        load_epoch = summary_file['Dice Score'].idxmax() + 1
        epoch_file = os.path.join(loc, name, 'segmentation_samples', f"sample_epoch_{load_epoch}*.pdf")
        command = 'scp %s:%s %s' % (server, epoch_file, samples_folder)
        process = subprocess.Popen(command,
                                   shell=True,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
        stdout, stderr = process.communicate()


@click.group()
def cli():
    """Legacy EDDIE cluster helpers."""


cli.add_command(generate_eddie_batch_file, name='gen')
cli.add_command(pull_server_data, name='pull')

if __name__ == '__main__':
    cli()
