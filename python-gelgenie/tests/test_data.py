# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Data preparation: image loading and normalisation, padding, mask checks, folder pairing and augmentation."""

import numpy as np
import pytest
import tifffile
import torch

from conftest import image_from_mask, synthetic_mask
from gelgenie.segmentation.data_handling import (get_nondestructive_training_augmentation,
                                                 get_training_augmentation, prep_train_val_dataloaders)
from gelgenie.segmentation.data_handling.dataloaders import ImageDataset, ImageMaskDataset
from gelgenie.segmentation.helper_functions.general_functions import extract_image_names_from_folder


def unpad(array, orig_height, orig_width):
    """Same cropping as the evaluation code in segmentation/evaluation/core_functions.py."""
    pad_h1 = (array.shape[-2] - orig_height) // 2
    pad_w1 = (array.shape[-1] - orig_width) // 2
    return array[..., pad_h1:pad_h1 + orig_height, pad_w1:pad_w1 + orig_width]


def write_image(folder, name, array):
    folder.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(folder / f'{name}.tif', array)
    return folder / f'{name}.tif'


@pytest.mark.parametrize('kind', ['uint8', 'uint16', 'rgb', 'rgba'])
def test_image_loading_gives_single_channel_float_in_unit_range(tmp_path, kind):
    mask = synthetic_mask()
    gray = image_from_mask(mask, np.uint16 if kind == 'uint16' else np.uint8)
    if kind == 'rgb':
        gray = np.stack([gray] * 3, axis=-1)
    elif kind == 'rgba':
        gray = np.concatenate([np.stack([gray] * 3, axis=-1), np.full(mask.shape + (1,), 255, np.uint8)], axis=-1)
    write_image(tmp_path / 'im', 'gel', gray)
    sample = ImageDataset(str(tmp_path / 'im'), 1)[0]
    image = sample['image']
    assert image.shape == (1,) + mask.shape
    assert image.dtype == torch.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert image[0][mask == 1].mean() == pytest.approx(0.6, abs=0.01)


def test_float_images_are_rejected_with_a_clear_error(tmp_path):
    write_image(tmp_path / 'im', 'gel', np.random.rand(64, 64).astype(np.float32))
    with pytest.raises(RuntimeError, match='uint8 or uint16'):
        ImageDataset(str(tmp_path / 'im'), 1)[0]


def test_inversion_flips_intensities(tmp_path):
    write_image(tmp_path / 'im', 'gel', image_from_mask(synthetic_mask()))
    normal = ImageDataset(str(tmp_path / 'im'), 1)[0]['image']
    inverted = ImageDataset(str(tmp_path / 'im'), 1, invert_images=True)[0]['image']
    assert torch.allclose(normal + inverted, torch.ones_like(normal))


@pytest.mark.parametrize('norm', ['minmax_norm', 'percentile_norm'])
def test_per_image_normalisation_spans_unit_range(tmp_path, norm):
    image = (np.random.default_rng(0).random((64, 80)) * 1000 + 2000).astype(np.uint16)
    write_image(tmp_path / 'im', 'gel', image)
    out = ImageDataset(str(tmp_path / 'im'), 1, **{norm: True})[0]['image']
    assert out.min() == pytest.approx(0.0, abs=1e-6)
    assert out.max() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize('shape', [(96, 128), (95, 130), (64, 64), (33, 31)])
def test_individual_padding_is_divisible_by_32_and_reversible(make_gel_set, shape):
    image_dir, mask_dir, _ = make_gel_set(shapes=[shape], n=1)
    sample = ImageMaskDataset(str(image_dir), str(mask_dir), 1, individual_padding=True)[0]
    h, w = sample['image'].shape[-2:]
    assert h % 32 == 0 and w % 32 == 0
    assert (sample['image_height'], sample['image_width']) == shape
    original = tifffile.imread(mask_dir / 'set_gel_0.tif')
    assert np.array_equal(unpad(sample['mask'].numpy(), *shape), original)


def test_global_padding_pads_every_image_to_the_same_size(make_gel_set):
    image_dir, mask_dir, _ = make_gel_set(shapes=[(96, 128), (70, 200)])
    dataset = ImageMaskDataset(str(image_dir), str(mask_dir), 1, padding=True)
    shapes = {dataset[i]['image'].shape for i in range(len(dataset))}
    assert len(shapes) == 1
    side = shapes.pop()[-1]
    assert side % 32 == 0 and side >= 200


def test_mask_with_out_of_range_class_is_rejected_clearly(make_gel_set):
    image_dir, mask_dir, names = make_gel_set(n=1)
    bad = tifffile.imread(mask_dir / f'{names[0]}.tif')
    bad[0, 0] = 3
    tifffile.imwrite(mask_dir / f'{names[0]}.tif', bad)
    with pytest.raises(RuntimeError, match='Mask data does not match'):
        ImageMaskDataset(str(image_dir), str(mask_dir), 1, num_classes=3)[0]


def test_masks_without_wells_load_with_finite_class_weights(make_gel_set):
    image_dir, mask_dir, _ = make_gel_set(wells=False)
    dataset = ImageMaskDataset(str(image_dir), str(mask_dir), 1, num_classes=3)
    assert set(np.unique(dataset[0]['mask'].numpy())) <= {0, 1}
    assert np.isfinite(dataset.class_weighting).all()


def test_image_and_mask_pairing_across_several_folders(make_gel_set):
    sets = [make_gel_set(name=f'set{i}', n=2) for i in range(2)]
    dataset = ImageMaskDataset([str(s[0]) for s in sets], [str(s[1]) for s in sets], 1)
    assert len(dataset) == 4
    for i in range(4):
        sample = dataset[i]  # raises if a mask is paired with the wrong image
        assert sample['mask'].shape == sample['image'].shape[-2:]


def test_missing_mask_raises(make_gel_set):
    image_dir, mask_dir, names = make_gel_set(n=2)
    (mask_dir / f'{names[1]}.tif').unlink()
    with pytest.raises(RuntimeError):
        ImageMaskDataset(str(image_dir), str(mask_dir), 1)


def test_image_names_are_sorted_naturally(tmp_path):
    for name in ('gel_10', 'gel_2', 'gel_1'):
        write_image(tmp_path / 'im', name, np.zeros((8, 8), np.uint8))
    names = [p.split('/')[-1] for p in extract_image_names_from_folder(str(tmp_path / 'im'))]
    assert names == ['gel_1.tif', 'gel_2.tif', 'gel_10.tif']


@pytest.mark.parametrize('pipeline', [get_training_augmentation, get_nondestructive_training_augmentation])
def test_augmentations_keep_image_and_mask_aligned(pipeline):
    mask = synthetic_mask((96, 128))
    image = image_from_mask(mask).astype(np.float32) / 255
    augment = pipeline()
    for seed in range(20):
        np.random.seed(seed)
        out = augment(image=image, mask=mask)
        assert out['image'].shape == out['mask'].shape
        assert out['mask'].shape in (mask.shape, mask.shape[::-1])  # 90-degree rotations swap height and width
        assert set(np.unique(out['mask'])) <= {0, 1, 2}


def test_train_val_split_uses_val_percent_as_a_percentage(make_gel_set):
    image_dir, mask_dir, _ = make_gel_set(n=10)
    train_loader, val_loader, n_train, n_val = prep_train_val_dataloaders(
        str(image_dir), str(mask_dir), True, '', '', n_channels=1, val_percent=10, batch_size=1, num_workers=0,
        apply_augmentations=False, weak_augmentations=False, padding=False, individual_padding=True,
        minmax_norm=False, num_classes=3)
    assert (n_train, n_val) == (9, 1)


@pytest.mark.parametrize('segments, expected', [(['band'], {1: 1, 2: 0}), (['well'], {1: 0, 2: 1}),
                                                (['band', 'well'], {1: 1, 2: 2})])
def test_masks_are_converted_to_the_model_labels(make_gel_set, segments, expected):
    """Masks on disk use 0 background, 1 band, 2 well; each model sees its own labels."""
    image_dir, mask_dir, names = make_gel_set(n=1)
    on_disk = tifffile.imread(mask_dir / f'{names[0]}.tif')
    dataset = ImageMaskDataset(str(image_dir), str(mask_dir), 1, segments=segments)
    sample = dataset[0]
    mask = unpad(sample['mask'].numpy(), sample['image_height'], sample['image_width'])
    for disk_label, model_label in expected.items():
        assert (mask[on_disk == disk_label] == model_label).all()
    assert (mask[on_disk == 0] == 0).all()
    assert dataset.class_weighting.shape == (1, len(segments) + 1)


def test_band_only_datasets_accept_masks_with_wells(make_gel_set):
    image_dir, mask_dir, _ = make_gel_set(n=1)
    dataset = ImageMaskDataset(str(image_dir), str(mask_dir), 1, num_classes=2)
    assert set(np.unique(dataset[0]['mask'].numpy())) == {0, 1}
