/*
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Marks the open gel as checked and without any wells: adds a blue "No wells" annotation of 2x2 pixels in the top left corner.
 * qupath_export_masks.groovy then names its mask BW_, so that the gel is a negative example for wells.
 * The marker itself is not drawn in the mask.  Delete the annotation to undo this.  Save the image afterwards.
 */

import qupath.lib.common.ColorTools
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.regions.ImagePlane
import qupath.lib.roi.ROIs

def hierarchy = getCurrentHierarchy()
if (hierarchy == null) {
    println 'Open an image first.'
    return
}
def classNames = hierarchy.getAnnotationObjects().collect { it.getPathClass()?.toString() }
if ('Well' in classNames) {
    println 'Not marked: this gel has well annotations.'
    return
}
if ('No wells' in classNames) {
    println 'This gel is already marked.'
    return
}
def noWells = PathClass.fromString('No wells', ColorTools.packRGB(0, 0, 255))
def marker = PathObjects.createAnnotationObject(ROIs.createRectangleROI(0, 0, 2, 2, ImagePlane.getDefaultPlane()), noWells)
marker.setName('No wells')
marker.setLocked(true)  // cannot be moved by accident
hierarchy.addObject(marker)
println 'Marked as having no wells.'
