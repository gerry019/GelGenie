/*
 * SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

package qupath.ext.gelgenie.ui;

import javafx.beans.property.BooleanProperty;
import javafx.beans.property.IntegerProperty;
import javafx.beans.property.Property;
import javafx.beans.property.StringProperty;
import qupath.lib.gui.prefs.PathPrefs;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;

/**
 * Collection of persistent preferences (retained after app is closed and re-opened)
 */
public class GelGeniePrefs {
    private static final StringProperty deviceProperty = PathPrefs.createPersistentPreference("gelgenie.device", "cpu");
    private static final BooleanProperty useDJLProperty = PathPrefs.createPersistentPreference("gelgenie.djl", true);
    private static final BooleanProperty deletePreviousBandsProperty = PathPrefs.createPersistentPreference("gelgenie.deletepreviousbands", true);
    private static final BooleanProperty globalCorrectionProperty = PathPrefs.createPersistentPreference("gelgenie.globalcorrection", false);
    private static final BooleanProperty localCorrectionProperty = PathPrefs.createPersistentPreference("gelgenie.localcorrection", false);
    private static final BooleanProperty rollingCorrectionProperty = PathPrefs.createPersistentPreference("gelgenie.rollingcorrection", false);
    private static final BooleanProperty modelMaxNormProperty = PathPrefs.createPersistentPreference("gelgenie.modelmaxnorm", true);
    private static final BooleanProperty modelDataNormProperty = PathPrefs.createPersistentPreference("gelgenie.modeldatanorm", false);

    private static final Property<Integer> localCorrectionPixels = PathPrefs.createPersistentPreference("gelgenie.localcorrectionpixels", 5).asObject();
    private static final Property<Integer> rollingRadius = PathPrefs.createPersistentPreference("gelgenie.rollingradius", 50).asObject();

    // Multiplier on the median band width used as the DBSCAN eps when clustering bands into lanes.
    // Exposed as a preference because it needs per-image tuning; smaller = splits lanes more readily.
    private static final Property<Double> dbscanEpsFactor = PathPrefs.createPersistentPreference("gelgenie.dbscanepsfactor", 0.60).asObject();

    private static final Collection<BooleanProperty> dataBoolPreferences =
            new ArrayList<>(
                    Arrays.asList(
                            PathPrefs.createPersistentPreference("gelgenie.data.name", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.lane", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.band", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.pixelcount", false),
                            PathPrefs.createPersistentPreference("gelgenie.data.width", false),
                            PathPrefs.createPersistentPreference("gelgenie.data.height", false),
                            PathPrefs.createPersistentPreference("gelgenie.data.averagepixel", false),
                            PathPrefs.createPersistentPreference("gelgenie.data.sdpixel", false),
                            PathPrefs.createPersistentPreference("gelgenie.data.rawvol", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.normrawvol", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.localvol", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.normlocalvol", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.globalvol", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.normglobalvol", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.rbvol", true),
                            PathPrefs.createPersistentPreference("gelgenie.data.normrbvol", true)));

    public static StringProperty deviceProperty() {
        return deviceProperty;
    }
    public static BooleanProperty useDJLProperty() { return useDJLProperty; }
    public static BooleanProperty deletePreviousBandsProperty() {
        return deletePreviousBandsProperty;
    }
    public static BooleanProperty globalCorrectionProperty() {
        return globalCorrectionProperty;
    }
    public static BooleanProperty localCorrectionProperty() {
        return localCorrectionProperty;
    }
    public static BooleanProperty rollingCorrectionProperty() {
        return rollingCorrectionProperty;
    }
    public static BooleanProperty modelMaxNormProperty() {return modelMaxNormProperty;}
    public static BooleanProperty modelDataNormProperty() {return modelDataNormProperty;}

    public static Property<Integer> localCorrectionPixels() {
        return localCorrectionPixels;
    }
    public static Property<Integer> rollingRadius() { return rollingRadius; }
    public static Property<Double> dbscanEpsFactor() { return dbscanEpsFactor; }

    public static Collection<BooleanProperty> dataBoolPreferences() {return dataBoolPreferences; }

    public static BooleanProperty specificDataBoolPref(String propertyName){
        for (BooleanProperty pref : dataBoolPreferences){
            if (pref.getName().equals(propertyName)){
                return pref;
            }
        } // TODO: do I need to throw an exception here instead of return null?
        return null;
    }
}
