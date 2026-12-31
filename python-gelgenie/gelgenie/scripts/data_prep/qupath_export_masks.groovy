/*
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Writes the annotations of every gel in the open project to new masks, in a folder of your choice.
 * Save the open image first, then use Run (not "Run for project") in the script editor.
 * The masks go into the same folders as in the lab folder: the mask of val_images/M_1.tif is <chosen folder>/val_masks/B_M_1.png.
 * Nothing is ever overwritten: the script stops if the chosen folder already has a mask for one of the gels.
 *
 * The name of a mask starts with BW_ if the gel has well annotations, or the "No wells" marker of qupath_mark_no_wells.groovy
 * (checked, and there are no wells).  Otherwise it starts with B_ (only the bands are labelled).
 * Gels without any of these annotations are skipped.  Anything that needs a second look is listed at the end.
 */

import qupath.fx.dialogs.FileChoosers
import qupath.lib.common.ColorTools
import qupath.lib.images.servers.LabeledImageServer

import javax.imageio.ImageIO
import java.awt.image.BufferedImage

def project = getProject()
if (project == null) {
    println 'Open a project first.'
    return
}
if (getCurrentImageData()?.isChanged()) {
    println 'The open image has unsaved changes: save it (File > Save) and run this again.'
    return
}
def outputFolder = FileChoosers.promptForDirectory('Choose a folder for the new masks', null)
if (outputFolder == null)
    return

def imageFile = { entry -> new File(entry.getURIs()[0]) }
def gelName = { File image -> image.name.take(image.name.lastIndexOf('.')) }
def maskFolder = { File image -> image.getParentFile().name.replace('images', 'masks') }
def findMasks = { File parent, File image ->
    ['B_', 'BW_'].collect { new File(parent, "${maskFolder(image)}/${it}${gelName(image)}.png") }.findAll { it.exists() }
}

// check everything before writing anything
def images = project.getImageList().collect { imageFile(it) }
def problems = images.findAll { !(it.getParentFile().name in ['images', 'val_images', 'test_images']) }
        .collect { "${it.name} is not in an images, val_images or test_images folder" }
problems += images.countBy { it }.findAll { it.value > 1 }.collect { "${it.key.name} is in the project more than once" }
problems += images.collectMany { findMasks(outputFolder, it) }.collect { "${it} already exists" }
if (problems) {
    problems.each { println it }
    println 'Nothing was exported: fix the problems above, or choose another folder.'
    return
}

def notes = []
int bandMasks = 0, bandWellMasks = 0

for (entry in project.getImageList()) {
    def image = imageFile(entry)
    def name = gelName(image)
    def imageData = entry.readImageData()
    def classNames = imageData.getHierarchy().getAnnotationObjects().collect { it.getPathClass()?.toString() }
    def hasWells = 'Well' in classNames
    def markedNoWells = 'No wells' in classNames

    def ignored = classNames.count { !(it in ['Gel Band', 'Well', 'No wells']) }
    if (ignored)
        notes << "${name}: ${ignored} annotations are not in the mask, because their class is not Gel Band or Well"
    if (hasWells && markedNoWells)
        notes << "${name}: it has wells and the 'No wells' marker"
    if (!hasWells && !markedNoWells && !('Gel Band' in classNames)) {
        notes << "${name}: SKIPPED, it has no band or well annotations and no 'No wells' marker"
        imageData.getServer().close()
        continue
    }

    // draw the annotations as labels: 0 background, 1 band, 2 well (the marker is not drawn)
    def labelServer = new LabeledImageServer.Builder(imageData)
            .backgroundLabel(0, ColorTools.WHITE)
            .downsample(1.0)
            .addLabel('Gel Band', 1)
            .addLabel('Well', 2)
            .multichannelOutput(false)
            .build()
    int width = labelServer.getWidth(), height = labelServer.getHeight()
    def labels = labelServer.readRegion(1.0, 0, 0, width, height).getRaster().getSamples(0, 0, width, height, 0, (int[]) null)
    labelServer.close()
    imageData.getServer().close()

    def prefix = hasWells || markedNoWells ? 'BW_' : 'B_'
    if (prefix == 'B_' && findMasks(image.getParentFile().getParentFile(), image).any { it.name.startsWith('BW_') })
        notes << "${name}: its old mask was BW_ and the new one is B_, mark it as 'No wells' if it has none"

    def mask = new File(outputFolder, "${maskFolder(image)}/${prefix}${name}.png")
    mask.getParentFile().mkdirs()
    def output = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY)
    output.getRaster().setSamples(0, 0, width, height, 0, labels)  // raw labels, without any colour conversion
    ImageIO.write(output, 'PNG', mask)
    if (prefix == 'BW_') bandWellMasks++ else bandMasks++
}

if (notes) {
    println "Please check these ${notes.size()} points:"
    notes.each { println "  ${it}" }
}
println "Exported ${bandMasks + bandWellMasks} of the ${images.size()} gels to ${outputFolder}: ${bandWellMasks} BW_ and ${bandMasks} B_ masks"
