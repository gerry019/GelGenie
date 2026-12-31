/*
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Adds the wells of a mask file to the open gel, and leaves its other annotations as they are.
 * For a gel whose wells were labelled in the mask of an identical image: it asks for that mask (0 background, 1 band, 2 well).
 * Use Run (not "Run for project") in the script editor, and save the image afterwards.
 */

import qupath.fx.dialogs.FileChoosers
import qupath.lib.analysis.images.ContourTracing
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.roi.RoiTools

import javax.imageio.ImageIO

def imageData = getCurrentImageData()
if (imageData == null) {
    println 'Open an image first.'
    return
}
def hierarchy = imageData.getHierarchy()
def classNames = hierarchy.getAnnotationObjects().collect { it.getPathClass()?.toString() }
if ('Well' in classNames || 'No wells' in classNames) {
    println "Nothing added: this gel already has well annotations or the 'No wells' marker."
    return
}
def maskFile = FileChoosers.promptForFile('Choose the mask with the wells')
if (maskFile == null)
    return

def mask = ImageIO.read(maskFile)
def server = imageData.getServer()
if (mask == null) {
    println "Nothing added: ${maskFile.name} could not be read as an image."
    return
}
if (server.getWidth() != mask.getWidth() || server.getHeight() != mask.getHeight()) {
    println 'Nothing added: the mask and the image have different sizes.'
    return
}
// -1: look for the highest label (with a fixed maximum, QuPath 0.7 finds nothing)
def wells = ContourTracing.createROIs(mask.getRaster(), 0, null, 1, -1)[2]
if (wells == null) {
    println "Nothing added: ${maskFile.name} has no wells."
    return
}
def wellClass = PathClass.fromString('Well', 3394611)  // GelGenie's name and colour
def annotations = RoiTools.splitROI(wells).collect { PathObjects.createAnnotationObject(it, wellClass) }
hierarchy.addObjects(annotations)
println "Added ${annotations.size()} wells from ${maskFile.name}. Save the image to keep them."
