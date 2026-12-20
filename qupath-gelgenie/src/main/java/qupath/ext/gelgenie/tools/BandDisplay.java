/*
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

package qupath.ext.gelgenie.tools;

import qupath.ext.gelgenie.GelGenieClasses;
import qupath.ext.gelgenie.GelMeasurements;
import qupath.lib.objects.PathObject;
import qupath.lib.scripting.QP;

import java.util.Collection;
import java.util.Locale;

/**
 * Switches what text QuPath draws on bands/wells when annotation names are shown (the "N" toggle).
 *
 * <p>QuPath's viewer only ever paints an object's {@code name}, so to show the model confidence
 * "instead of the name" we rewrite the name. Lane/band identity ({@code LaneID}/{@code BandID}) and
 * confidence are both kept as measurements, so switching between {@link #showLabels} and
 * {@link #showConfidence} is lossless — each mode regenerates the name from the stored measurements.
 */
public class BandDisplay {

    private BandDisplay() {} // static utility

    /** Names each band/well after its lane label ({@code W<lane>} / {@code L<lane>-<band>}). */
    public static void showLabels(Collection<PathObject> annotations) {
        for (PathObject annot : annotations) {
            Integer laneId = measurement(annot, GelMeasurements.LANE_ID);
            if (GelGenieClasses.WELL.matches(annot)) {
                annot.setName(laneId == null ? null : String.format("W%d", laneId));
            } else if (GelGenieClasses.GEL_BAND.matches(annot)) {
                Integer bandId = measurement(annot, GelMeasurements.BAND_ID);
                annot.setName(laneId == null || bandId == null ? null : String.format("L%d-%d", laneId, bandId));
            }
            // Filtered bands keep no label (they were excluded from lanes).
        }
    }

    /** Names each band/well after its mean model confidence (2 dp), or clears it when unavailable. */
    public static void showConfidence(Collection<PathObject> annotations) {
        for (PathObject annot : annotations) {
            if (!GelGenieClasses.isBandOrFiltered(annot) && !GelGenieClasses.WELL.matches(annot)) {
                continue;
            }
            Number confidence = annot.getMeasurements().get(GelMeasurements.CONFIDENCE);
            annot.setName(confidence == null ? null : String.format(Locale.ROOT, "%.2f", confidence.doubleValue()));
        }
    }

    /** Script-friendly: label every band/well in the current image. */
    public static void showLabels() {
        showLabels(QP.getAnnotationObjects());
    }

    /** Script-friendly: show confidence for every band/well in the current image. */
    public static void showConfidence() {
        showConfidence(QP.getAnnotationObjects());
    }

    private static Integer measurement(PathObject annot, String key) {
        Number value = annot.getMeasurements().get(key);
        return value == null ? null : value.intValue();
    }
}
