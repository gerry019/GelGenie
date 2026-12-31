/*
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Adds masks to the gels of the open QuPath project, as editable annotations (one per band or well).
 * Add the images to the project first, then use Run (not "Run for project") in the script editor.  It asks for a folder:
 * either a lab folder (its masks, val_masks and test_masks are all used) or a single folder of masks.
 * The mask of M_1.tif is B_M_1.png (bands labelled) or BW_M_1.png (bands and wells labelled).
 * Gels that already have annotations are skipped, so edits are safe and the script can be run again.
 */

import javafx.application.Platform
import qupath.fx.dialogs.FileChoosers
import qupath.lib.analysis.images.ContourTracing
import qupath.lib.images.ImageData
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.roi.RoiTools

import javax.imageio.ImageIO

def project = getProject()
if (project == null) {
    println 'Open a project first.'
    return
}
def folder = FileChoosers.promptForDirectory('Choose a lab folder or a folder of masks', null)
if (folder == null)
    return

def maskFolders = [folder] + ['masks', 'val_masks', 'test_masks'].collect { new File(folder, it) }
def classes = [1: PathClass.fromString('Gel Band', 10709517), 2: PathClass.fromString('Well', 3394611)]  // GelGenie's names and colours
def openImage = getCurrentImageData()
def openEntry = openImage == null ? null : project.getEntry(openImage)
int added = 0

for (entry in project.getImageList()) {
    def image = new File(entry.getURIs()[0])
    def name = image.name.take(image.name.lastIndexOf('.'))
    def masks = maskFolders.collectMany { dir -> ['B_', 'BW_'].collect { new File(dir, it + name + '.png') } }.findAll { it.exists() }
    if (masks.size() != 1) {
        println "SKIPPED ${name}: found ${masks.size()} masks instead of 1"
        continue
    }

    def isOpen = entry == openEntry  // use the image in the viewer, so that the annotations appear there straight away
    def imageData = isOpen ? openImage : entry.readImageData()
    def server = imageData.getServer()
    def mask = ImageIO.read(masks[0])
    if (!imageData.getHierarchy().getAnnotationObjects().isEmpty()) {
        println "SKIPPED ${name}: it already has annotations"
    } else if (server.getWidth() != mask.getWidth() || server.getHeight() != mask.getHeight()) {
        println "SKIPPED ${name}: its mask has a different size"
    } else {
        def annotations = []
        // -1: look for the highest label (with a fixed maximum, QuPath 0.7 finds nothing)
        ContourTracing.createROIs(mask.getRaster(), 0, null, 1, -1).each { label, roi ->
            RoiTools.splitROI(roi).each {
                annotations << PathObjects.createAnnotationObject(it, classes[label.intValue()])
            }
        }
        imageData.getHierarchy().addObjects(annotations)
        if (imageData.getImageType() == ImageData.ImageType.UNSET)
            imageData.setImageType(ImageData.ImageType.OTHER)
        entry.saveImageData(imageData)
        println "Added ${masks[0].name}: ${annotations.size()} annotations"
        added++
    }
    if (!isOpen)
        server.close()
}
project.syncChanges()
Platform.runLater { getQuPath().refreshProject() }
println "Added the masks of ${added} of the ${project.getImageList().size()} gels in the project"
