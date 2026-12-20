/*
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

package qupath.ext.gelgenie;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Guards the {@link GelMeasurements} keys against accidental change. These strings are persisted in
 * QuPath measurement lists, so their values must stay stable across releases or previously-saved
 * projects would lose their lane/band/well associations.
 */
public class GelMeasurementsTest {

    @Test
    public void keysAreStable() {
        assertEquals("LaneID", GelMeasurements.LANE_ID);
        assertEquals("BandID", GelMeasurements.BAND_ID);
        assertEquals("WellID", GelMeasurements.WELL_ID);
    }
}
