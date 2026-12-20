/*
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

package qupath.ext.gelgenie;

/**
 * Single source of truth for the measurement-list keys GelGenie writes onto its annotations.
 *
 * <p>These keys (e.g. {@code "LaneID"}) are set by {@link qupath.ext.gelgenie.tools.BandSorter} and
 * read back by the data table and comparators. They are <b>persisted</b> in QuPath's measurement
 * lists, so the string values must stay stable across releases. Previously they were hand-typed as
 * bare literals across several files; centralising them here keeps them consistent and makes adding
 * new measurement keys a single-file edit.
 */
public final class GelMeasurements {

    private GelMeasurements() {} // constants holder - not instantiable

    /** Measurement key for the lane a band/well belongs to. */
    public static final String LANE_ID = "LaneID";

    /** Measurement key for a band's position within its lane. */
    public static final String BAND_ID = "BandID";

    /** Measurement key for a well's position within its lane. */
    public static final String WELL_ID = "WellID";

    /** Measurement key for a band/well's mean model confidence (max-softmax probability, 0-1). */
    public static final String CONFIDENCE = "Confidence";
}
