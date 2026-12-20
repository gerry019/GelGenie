/*
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

package qupath.ext.gelgenie.djl_processing;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.types.Shape;
import ai.djl.translate.Transform;


public class ImageInvert implements Transform {

    /**
     * DJL transform that inverts an image (i.e. 255 -> 0, 125 -> 130, similar for normalized values).
     * Should only be used to convert white backgrounds to black backgrounds,
     * as models only trained on black backgrounds.
     * @param array the {@link NDArray} on which the {@link Transform} is applied
     * @return same sized array, with inverted pixel values
     */
    @Override
    public NDArray transform(NDArray array) {
        NDArray ones = array.getManager().ones(array.getShape());
        return ones.sub(array);
    }
}