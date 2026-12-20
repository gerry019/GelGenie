/*
 * SPDX-FileCopyrightText: The GelGenie Authors
 * SPDX-License-Identifier: Apache-2.0
 */

package qupath.ext.gelgenie.djl_processing;

/**
 * Output of a GelGenie segmentation translator: the per-pixel class index {@code mask} and, when the
 * model exposes class probabilities, a per-pixel {@code confidence} map (the max-softmax probability
 * of the winning class, in {@code [0, 1]}).
 *
 * <p>{@code confidence} is {@code null} for models that emit an already-argmaxed integer mask (the
 * nnU-Net TorchScript models), since no probabilities are available to average per band.
 *
 * @param mask       per-pixel winning class index, indexed {@code [height][width]}
 * @param confidence per-pixel max-softmax probability, indexed {@code [height][width]}, or
 *                   {@code null} when unavailable
 */
public record GelSegmentationResult(int[][] mask, float[][] confidence) {
}
