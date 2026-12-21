# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Lane analysis of segmented gels: organises bands into lanes, measures how far they migrated and estimates their sizes
from a ladder lane.

  * lanes.py: finds bands, wells and lanes in a label map;
  * ladder.py: ladder calibration and band sizes;
  * reports.py: the figure, table and text report of a gel;
  * run_lane_analysis.py: the command-line script, for a folder of label maps.
"""
