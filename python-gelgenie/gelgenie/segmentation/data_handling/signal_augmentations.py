# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""
Signal-aware augmentations: intensity changes scaled to each gel's own bands, so that a labelled band is not lost in added
noise or clipped, and hard cases are simulated (faint bands next to bright ones, saturation, uneven backgrounds, hot
pixels, dust, dark images).  Switched on with signal_aware_augmentations = true in a [data] config section.

Bands and wells that are faded until they can no longer be seen get the IGNORE_LABEL in the mask, and the losses skip them:
the model is neither taught to guess them nor to call them background.
"""

import albumentations as albu
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import spsolve

from gelgenie.segmentation.data_handling.augmentations import flips_and_rotations
from gelgenie.segmentation.data_handling.dataloaders import percentile_rescale
from gelgenie.segmentation.helper_functions.segments import IGNORE_LABEL

MIN_CONTRAST_TO_NOISE = 2  # a band counts as visible if its contrast is at least this many noise SDs
NOISE_FLOOR = 0.003  # lowest noise SD assumed, as a fraction of the gel's brightest pixel (about one 8-bit grey level)


def _log_uniform(rng, low, high):
    """Random factor between low and high, spread evenly on a log scale (halving is as likely as doubling)."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def noise_level(image, mask):
    """Noise SD of the background: from the differences between each pixel and its neighbours, which cancel smooth signal."""
    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32) / np.sqrt(20)  # keeps the SD of white noise
    every_4th = (slice(None, None, 4),) * 2  # plenty of pixels for a median, and several times faster
    differences = np.abs(cv2.filter2D(image, -1, kernel)[every_4th][mask[every_4th] == 0])
    return max(1.4826 * float(np.median(differences)) if differences.size else 0, NOISE_FLOOR * float(image.max()))


def local_background(image, mask):
    """The gel without its labelled objects: they are filled in with the average of the unlabelled pixels around them."""
    keep = cv2.erode((mask == 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)  # leaves out band edges
    background, missing = np.zeros_like(image), np.ones(image.shape, bool)
    for size in (31, 101, 301):  # larger windows only where a labelled area fills the smaller one
        weight = cv2.blur(keep, (size, size))
        found = missing & (weight > 0.1)
        background[found] = cv2.blur(image * keep, (size, size))[found] / weight[found]
        missing &= ~found
        if not missing.any():
            return background
    background[missing] = np.median(image)
    return background


def object_contrasts(image, mask):
    """Contrast of each labelled band and well with the background around it (one value per object)."""
    objects, count = ndi.label((mask > 0) & (mask != IGNORE_LABEL))
    if not count:
        return np.zeros(0)
    labelled = objects > 0  # only these pixels, which is much faster than the whole image
    difference = (image - local_background(image, mask))[labelled]
    return np.abs(np.asarray(ndi.median(difference, objects[labelled], np.arange(1, count + 1))))


def _fill_from_borders(image, hole, max_pixels=3000):
    """
    The image with a hole filled in smoothly from its borders (each filled pixel is the mean of its neighbours), so lanes and
    the glow of nearby bands continue through it.  Large holes are solved at a lower resolution.
    """
    smooth = cv2.blur(image, (3, 3), borderType=cv2.BORDER_REFLECT)  # so single noisy border pixels do not leave streaks
    scale = min(1, (max_pixels / hole.sum()) ** 0.5)
    size = tuple(max(4, round(side * scale)) for side in image.shape[::-1])
    small_hole = cv2.resize(hole.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    known = cv2.resize(smooth * ~hole, size, interpolation=cv2.INTER_AREA)
    if small_hole.all():
        return smooth

    # one equation per hole pixel: its number of neighbours x its value - the sum of its neighbours = 0
    differences = [sparse.diags([-np.ones(n - 1), np.r_[1, np.full(n - 2, 2), 1], -np.ones(n - 1)], [-1, 0, 1]) for n in size]
    unknown = small_hole.ravel()
    equations = sparse.kronsum(*differences, format='csr')[unknown]
    known[small_hole] = spsolve(equations[:, unknown].tocsc(), -equations[:, ~unknown] @ known[~small_hole])
    filled = cv2.resize(known, image.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return np.where(hole, filled, smooth)


def fade_objects(image, mask, rng, max_fraction=0.4, strength=(0.05, 0.6)):
    """
    Fades up to max_fraction of the labelled objects into their surroundings, to `strength` times their contrast.
    Those that become invisible are marked with IGNORE_LABEL.
    """
    objects, count = ndi.label(mask > 0)
    if not count:
        return image, mask
    limit = MIN_CONTRAST_TO_NOISE * (noise := noise_level(image, mask))
    image, mask, boxes = image.copy(), mask.copy(), ndi.find_objects(objects)
    for number in 1 + rng.choice(count, rng.integers(1, max(1, round(max_fraction * count)) + 1), replace=False):
        factor = _log_uniform(rng, *strength)
        sides = boxes[number - 1]
        margin = 3 + min(side.stop - side.start for side in sides) // 3  # bands glow a little beyond their label
        box = tuple(slice(max(0, side.start - margin - 6), side.stop + margin + 6) for side in sides)
        inside, labelled = objects[box] == number, objects[box] > 0
        distance = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5)
        background = _fill_from_borders(image[box], (distance <= margin) & (inside | ~labelled))
        contrast = abs(np.median((image[box] - background)[inside]))
        if contrast < limit:  # hardly visible to begin with, or no gap to its neighbours
            continue
        fade = (1 - factor) * np.clip(2 * (1 - distance / margin), 0, 1)  # full up to margin / 2, then tapers off
        fade[labelled & ~inside] = 0  # leaves the neighbours alone
        # fading also removes noise, which would give the faded area away: add it back
        lost_noise = noise * np.sqrt(1 - (1 - fade) ** 2) * rng.standard_normal(fade.shape)
        image[box] += (fade * (background - image[box]) + lost_noise).astype(np.float32)
        if contrast * factor < limit:
            mask[box][inside | ((distance <= margin) & ~labelled)] = IGNORE_LABEL
    return np.clip(image, 0, None), mask


def change_gamma(image, rng, limits=(0.7, 1.4)):
    """Bends the grey levels between 0 and the brightest pixel, which stay in place."""
    peak = image.max()
    return peak * cv2.pow(image / peak, _log_uniform(rng, *limits))


def add_background_gradient(image, rng, max_strength=0.3):
    """Adds a smooth, uneven background of up to max_strength times the brightest pixel."""
    y, x = np.meshgrid(*(np.linspace(-1, 1, side, dtype=np.float32) for side in image.shape), indexing='ij')
    a, b, c, d = rng.uniform(-1, 1, 4)
    field = a * x + b * y + c * x ** 2 + d * y ** 2
    field -= field.min()
    return image + field * np.float32(rng.uniform(0, max_strength) * image.max() / max(float(field.max()), 1e-6))


def saturate(image, rng, limits=(0.4, 0.9)):
    """Overexposes the gel: everything above a level between its typical background and its brightest pixel is clipped."""
    typical, peak = float(np.median(image)), float(image.max())
    return np.minimum(image, typical + rng.uniform(*limits) * (peak - typical))


def add_specks(image, rng, max_hot_pixels=50, max_dust=8):
    """Adds hot pixels (single bright pixels) and dust (small soft spots)."""
    image, peak = image.copy(), float(image.max())
    height, width = image.shape
    count = rng.integers(1, max_hot_pixels + 1)
    image[rng.integers(0, height, count), rng.integers(0, width, count)] = peak * rng.uniform(0.5, 1, count)
    for _ in range(rng.integers(0, max_dust + 1)):
        spot = np.zeros((15, 15), np.float32)
        cv2.circle(spot, (7, 7), int(rng.integers(1, 4)), 1.0, -1)
        spot = cv2.GaussianBlur(spot, (0, 0), 0.8) * peak * rng.uniform(0.2, 1)
        if height > 15 and width > 15:
            top, left = rng.integers(0, height - 15), rng.integers(0, width - 15)
            area = image[top:top + 15, left:left + 15]
            np.maximum(area, np.minimum(area + spot, peak), out=area)
    return image


def add_noise(image, mask, rng):
    """Adds random noise, but only as much as the gel's faintest labelled objects (10th percentile) can take."""
    noise = noise_level(image, mask)
    contrasts = object_contrasts(image, mask)
    if not len(contrasts):
        return image
    most = max((np.percentile(contrasts, 10) / MIN_CONTRAST_TO_NOISE) ** 2 - noise ** 2, 0) ** 0.5
    return image + np.float32(rng.uniform(0, most)) * rng.standard_normal(image.shape, dtype=np.float32)


class SignalAwareAugmentation:
    """
    The training pipeline.  Used like an albumentations pipeline: pipeline(image=..., mask=...) returns both in a dict.
    Works on single-channel images (float32, 0-1), whether or not they were normalised.
    """

    def __init__(self, min_peak=1 / 16, percentile_norm=False):
        """
        :param min_peak: Darkest images to simulate: their brightest pixel is at this fraction of the full range (1/16: like
                         12-bit camera data saved in a 16-bit file)
        :param percentile_norm: Whether the model gets percentile-normalised images.  They are then normalised again after
                                the changes, instead of simulating dark images, so they fill 0-1 as they do at inference
        """
        self.min_peak = min_peak
        self.percentile_norm = percentile_norm
        self.geometry_and_blur = albu.Compose(flips_and_rotations() + [
            albu.OneOf([albu.AdvancedBlur(p=1), albu.MotionBlur(p=1)], p=0.3)])
        self.quality = albu.Compose([
            albu.OneOf([albu.Downscale(scale_range=(0.6, 0.9), p=1), albu.ImageCompression(quality_range=(85, 100), p=1)],
                       p=0.3)])
        self.set_random_seed(None)

    def set_random_seed(self, seed):
        self.rng = np.random.default_rng(seed)
        for pipeline in (self.geometry_and_blur, self.quality):
            pipeline.set_random_seed(int(self.rng.integers(2 ** 32)))

    @staticmethod
    def _full_range(image):
        # float32: image compression turns 64-bit images black
        return np.clip(image / image.max(), 0, 1).astype(np.float32)

    def __call__(self, image, mask):
        peak, rng = float(image.max()), self.rng
        if peak == 0:
            return {'image': image, 'mask': mask}
        image = image / peak  # the full range, so 8-bit steps such as compression do not erase dark gels

        if rng.random() < 0.5:
            image, mask = fade_objects(image, mask, rng)
        if rng.random() < 0.3:
            image = change_gamma(image, rng)
        if rng.random() < 0.3:
            image = add_background_gradient(image, rng)
        if rng.random() < 0.15:
            image = saturate(image, rng)
        image, mask = self.geometry_and_blur(image=self._full_range(image), mask=mask).values()
        if rng.random() < 0.3:
            image = add_specks(image, rng)
        if rng.random() < 0.5:
            image = add_noise(image, mask, rng)
        image = self.quality(image=self._full_range(image))['image']

        if self.percentile_norm:
            return {'image': percentile_rescale(image), 'mask': mask}
        if rng.random() < 0.5:  # a new exposure; otherwise the original brightness
            peak = _log_uniform(rng, self.min_peak, 1)
        return {'image': np.clip(image, 0, 1) * np.float32(peak), 'mask': mask}
