/*
 * SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

package qupath.ext.gelgenie.tools;

import qupath.ext.gelgenie.GelGenieClasses;
import qupath.lib.common.GeneralTools;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.LabeledImageServer;
import qupath.lib.scripting.QP;

import java.awt.image.BufferedImage;
import java.io.IOException;

import static qupath.lib.scripting.QP.*;

public class SegmentationMap {

    /**
     * Scripting friendly function for automatically generating filename for exporting a segmentation map
     * @throws IOException
     */
    public static void exportSegmentationMapToProjectFolder() throws IOException {
        // Define output path (relative to project)
        String outputDir = buildFilePath(PROJECT_BASE_DIR, "SegMaps");
        mkdirs(outputDir);
        String name = GeneralTools.stripExtension(QP.getCurrentImageData().getServer().getMetadata().getName());
        String path = buildFilePath(outputDir, name + "_SegMap.tif");
        exportSegmentationMap(path);
    }

    /**
     * Exports current segmentation map to file (white background, TIFF)
     * @param filename: full path to file
     * @throws IOException
     */
    public static void exportSegmentationMap(String filename) throws IOException {

        ImageData<BufferedImage> imageData = QP.getCurrentImageData();
        // Create an ImageServer where the pixels are derived only from annotations
        LabeledImageServer labelServer = new LabeledImageServer.Builder(imageData)
                .backgroundLabel(GelGenieClasses.BACKGROUND.getClassIndex(), GelGenieClasses.BACKGROUND.getColor())
                .downsample(1.0)
                .addLabel(GelGenieClasses.GEL_BAND.getName(), GelGenieClasses.GEL_BAND.getClassIndex())
                .addLabel(GelGenieClasses.WELL.getName(), GelGenieClasses.WELL.getClassIndex())
                .multichannelOutput(false)
                .build();

        // saves the image
        writeImage(labelServer, filename);
    }
}
