/*
 * SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

package qupath.ext.gelgenie.tools;

import qupath.ext.gelgenie.GelMeasurements;
import qupath.lib.objects.PathObject;

import java.util.Comparator;

public class LaneBandCompare implements Comparator<PathObject> {

    /**
     * Compares and sorts gel bands (PathObjects) based on their laneID and bandID.
     * @param a the first PathObject to be compared.
     * @param b the second PathObject to be compared.
     */
    public int compare(PathObject a, PathObject b) {

        // defaults just in case lane/band ID are not set
        if (a.getMeasurements().get(GelMeasurements.LANE_ID) == null){
            return 1;
        }
        if (b.getMeasurements().get(GelMeasurements.LANE_ID) == null){
            return -1;
        }

        if (a.getMeasurements().get(GelMeasurements.BAND_ID) == null){
            return 1;
        }
        if (b.getMeasurements().get(GelMeasurements.BAND_ID) == null){
            return -1;
        }

        int laneA = a.getMeasurements().get(GelMeasurements.LANE_ID).intValue();
        int laneB = b.getMeasurements().get(GelMeasurements.LANE_ID).intValue();
        int bandA = a.getMeasurements().get(GelMeasurements.BAND_ID).intValue();
        int bandB = b.getMeasurements().get(GelMeasurements.BAND_ID).intValue();

        if (laneA < laneB) // lane ID takes priority
            return -1;
        if (laneA == laneB){
            return Double.compare(bandA, bandB);
        }
        return 1;
    }
}
