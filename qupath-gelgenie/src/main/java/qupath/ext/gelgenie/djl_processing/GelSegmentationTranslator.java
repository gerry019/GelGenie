/*
 * SPDX-FileCopyrightText: 2021-2023 University of Edinburgh
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

package qupath.ext.gelgenie.djl_processing;

import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.translator.BaseImageTranslator;
import ai.djl.ndarray.NDList;
import ai.djl.translate.Translator;
import ai.djl.translate.TranslatorContext;
import qupath.ext.gelgenie.GelGenieClasses;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;


/**
 * A {@link Translator} that post-processes the {@link Image} into a {@link GelSegmentationResult}: a
 * per-pixel class mask (the argmax over class scores) plus a per-pixel confidence map (the winning
 * class's max-softmax probability).
 */
public class GelSegmentationTranslator extends BaseImageTranslator<GelSegmentationResult> {

    private SynsetLoader synsetLoader;
    public List<String> classes;

    public int imageWidth;
    public int imageHeight;
    public int topPad;
    public int bottomPad;
    public int leftPad;
    public int rightPad;
    public int numClasses;

    public GelSegmentationTranslator(Builder builder, int imageWidth, int imageHeight, int topPad, int bottomPad, int leftPad, int rightPad, int numClasses) {

        super(builder);
        this.synsetLoader = builder.synsetLoader();
        this.imageHeight = imageHeight;
        this.imageWidth = imageWidth;
        this.topPad = topPad;
        this.bottomPad = bottomPad;
        this.leftPad = leftPad;
        this.rightPad = rightPad;
        this.numClasses = numClasses;
    }

    @Override
    public void prepare(TranslatorContext ctx) throws IOException {
        if (classes == null) { // usually reads this from file, in this case we can just hardcode it once
            classes = new ArrayList<>(GelGenieClasses.classNames(numClasses));
        }
    }

    @Override
    public GelSegmentationResult processOutput(TranslatorContext ctx, NDList list) {
        // scores are the raw per-class model outputs; the padding applied before the model is removed here
        float[] scores = list.get(0).get(":," + topPad + ":" + (imageHeight+topPad) + "," + leftPad  + ":" + (imageWidth+leftPad)).toFloatArray();
        int[][] mask = new int[imageHeight][imageWidth];
        float[][] confidence = new float[imageHeight][imageWidth];

        int imageSize = imageWidth * imageHeight;
        int numOfClasses = classes.size();

        for (int h = 0; h < imageHeight; h++) {
            for (int w = 0; w < imageWidth; w++) {
                int index = h * imageWidth + w;

                // argmax over classes for the winning label
                int maxi = 0;
                double maxScore = -Double.MAX_VALUE;
                for (int i = 0; i < numOfClasses; ++i) {
                    float score = scores[i * imageSize + index];
                    if (score > maxScore) {
                        maxScore = score;
                        maxi = i;
                    }
                }
                mask[h][w] = maxi;

                // confidence = max-softmax probability, computed stably relative to maxScore
                // (matches the Python F.softmax(...).max(dim=1) confidence map)
                double sumExp = 0.0;
                for (int i = 0; i < numOfClasses; ++i) {
                    sumExp += Math.exp(scores[i * imageSize + index] - maxScore);
                }
                confidence[h][w] = (float) (1.0 / sumExp);   // exp(maxScore - maxScore) / sumExp
            }
        }
        return new GelSegmentationResult(mask, confidence);
    }

    public static Builder builder() {
        return new Builder();
    }

    /**
     * This class is what's created first.  Once it's built (and additional transforms are appended), the .build() method
     * generates the actual translator class which is then passed on to the model criterion system.
     */
    public static class Builder extends ClassificationBuilder<Builder> {

        Builder() {}

        private SynsetLoader synsetLoader() {
            return super.synsetLoader;
        }

        @Override
        protected Builder self() {
            return this;
        }

        public GelSegmentationTranslator build(int imageWidth, int imageHeight, int topPad, int bottomPad, int leftPad, int rightPad,  int numClasses) {
            validate();
            return new GelSegmentationTranslator(this, imageWidth, imageHeight, topPad, bottomPad, leftPad, rightPad, numClasses);
        }
    }

}
