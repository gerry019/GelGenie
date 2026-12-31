# SPDX-FileCopyrightText: The GelGenie Authors
# SPDX-License-Identifier: Apache-2.0

"""Data preparation: image loading and normalisation, padding, mask checks, folder pairing and augmentation."""

import imageio
import numpy as np
import pytest
import tifffile
import torch

from conftest import image_from_mask, synthetic_mask
from gelgenie.segmentation.data_handling import (get_nondestructive_training_augmentation,
                                                 get_training_augmentation, prep_train_val_dataloaders,
                                                 split_images, _make_loader)
from gelgenie.segmentation.data_handling.dataloaders import ImageDataset, ImageMaskDataset
from gelgenie.segmentation.data_handling.smart_batching import SimilarSizeBatchSampler
from gelgenie.segmentation.helper_functions.general_functions import extract_image_names_from_folder, image_stem
from gelgenie.segmentation.helper_functions.segments import IGNORE_LABEL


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


@pytest.mark.parametrize('norm', ['minmax_norm', 'percentile_norm'])
def test_images_with_a_single_grey_level_normalise_to_zeros(tmp_path, norm):
    write_image(tmp_path / 'im', 'gel', np.full((40, 40), 7, np.uint8))
    assert (ImageDataset(str(tmp_path / 'im'), 1, **{norm: True})[0]['image'] == 0).all()


@pytest.mark.parametrize('padding', [dict(padding=True), dict(individual_padding=True), {}])
def test_three_channel_models_get_channels_first_images(make_gel_set, padding):
    image_dir, mask_dir, _ = make_gel_set(n=1)
    sample = ImageMaskDataset(str(image_dir), str(mask_dir), 3, **padding)[0]
    assert sample['image'].shape == (3,) + tuple(sample['mask'].shape)
    grey = ImageMaskDataset(str(image_dir), str(mask_dir), 1, **padding)[0]['image']
    assert torch.equal(sample['image'], grey.expand(3, -1, -1))


def test_images_and_masks_are_paired_by_name_whatever_the_extension(make_gel_set):
    image_dir, mask_dir, names = make_gel_set(n=2)
    imageio.v2.imwrite(mask_dir / f'{names[0]}.png', tifffile.imread(mask_dir / f'{names[0]}.tif'))
    (mask_dir / f'{names[0]}.tif').unlink()
    dataset = ImageMaskDataset(str(image_dir), str(mask_dir), 1)
    assert [m.split('/')[-1] for m in dataset.mask_names] == [f'{names[0]}.png', f'{names[1]}.tif']


def test_same_file_name_in_two_folders_gets_the_mask_of_its_own_folder(tmp_path):
    folders = []
    for i, wells in enumerate((True, False)):
        mask = synthetic_mask(wells=wells)
        write_image(tmp_path / str(i) / 'images', 'gel', image_from_mask(mask))
        write_image(tmp_path / str(i) / 'masks', 'gel', mask)
        folders.append((str(tmp_path / str(i) / 'images'), str(tmp_path / str(i) / 'masks')))
    images, masks = zip(*folders)
    names = [f'{images[1]}/gel.tif', f'{images[0]}/gel.tif']
    dataset = ImageMaskDataset(list(images), list(masks), 1, image_names=names)
    assert [m.split('/')[-3] for m in dataset.mask_names] == ['1', '0']
    with pytest.raises(RuntimeError, match='Every image folder needs a mask folder'):
        ImageMaskDataset(list(images), masks[0], 1)


def test_image_and_mask_of_different_sizes_are_rejected(make_gel_set):
    image_dir, mask_dir, names = make_gel_set(n=1)
    tifffile.imwrite(mask_dir / f'{names[0]}.tif', synthetic_mask((64, 64)))
    with pytest.raises(RuntimeError, match='same size'):
        ImageMaskDataset(str(image_dir), str(mask_dir), 1)[0]


def test_splitting_several_folders_is_reproducible_and_has_no_overlap(make_gel_set):
    folders = [str(make_gel_set(name=f'set{i}', n=5)[0]) for i in range(2)]
    train, val = split_images(folders, 20)
    assert (len(train), len(val)) == (8, 2)
    assert not set(train) & set(val)
    assert split_images(folders, 20) == (train, val)  # a resumed run must not train on its validation images
    assert split_images(folders, 20, seed=1) != (train, val)
    assert len(split_images(folders, 1)[1]) == 1  # never an empty validation set


def loaders(image_dir, mask_dir, **changes):
    settings = dict(split_training_dataset=False, dir_val_img=[], dir_val_mask=[], n_channels=1, val_percent=10,
                    batch_size=2, num_workers=0, apply_augmentations=False, weak_augmentations=False, padding=True,
                    individual_padding=False, minmax_norm=False, num_classes=3)
    return prep_train_val_dataloaders(image_dir, mask_dir, **{**settings, **changes})


def test_loaders_split_several_folders(make_gel_set):
    sets = [make_gel_set(name=f'set{i}', n=5) for i in range(2)]
    train_loader, val_loader, n_train, n_val = loaders([str(s[0]) for s in sets], [str(s[1]) for s in sets],
                                                       split_training_dataset=True, val_percent=20)
    assert (n_train, n_val) == (8, 2)
    names = [name for loader in (train_loader, val_loader) for batch in loader for name in batch['image_name']]
    assert len(set(names)) == 10


def test_padded_batches_fit_augmented_images_of_different_sizes(make_gel_set):
    """90-degree rotations swap height and width, so the padding has to be square."""
    image_dir, mask_dir, _ = make_gel_set(shapes=[(96, 200), (70, 130)] * 4)
    train_loader, val_loader, _, _ = loaders(str(image_dir), str(mask_dir), apply_augmentations=True)
    assert val_loader is None
    for _ in range(3):
        for batch in train_loader:
            assert batch['image'].shape == (2, 1, 224, 224)
            assert batch['mask'].shape == (2, 224, 224)


def test_training_and_validation_images_are_percentile_normalised(make_gel_set):
    image_dir, mask_dir, _ = make_gel_set(n=2, dtype=np.uint16)
    train_loader, val_loader, _, _ = loaders(str(image_dir), str(mask_dir), split_training_dataset=True,
                                             batch_size=1, percentile_norm=True)
    for loader in (train_loader, val_loader):
        assert loader.dataset[0]['image'].max() == pytest.approx(1)  # 0.9 without normalisation


def test_signal_aware_augmentations_keep_labelled_objects_visible(make_gel_set):
    from gelgenie.segmentation.data_handling.signal_augmentations import (MIN_CONTRAST_TO_NOISE, SignalAwareAugmentation,
                                                                          noise_level, object_contrasts)
    mask = synthetic_mask((192, 256))
    image = image_from_mask(mask, noise=0.01).astype(np.float32) / 255
    augment, visible = SignalAwareAugmentation(), []
    augment.set_random_seed(0)
    for scale in [1, 1 / 16] * 30:  # also dark gels
        out = augment(image=image * np.float32(scale), mask=mask)
        assert out['image'].dtype == np.float32
        assert out['image'].shape == out['mask'].shape
        assert 0 <= out['image'].min() < out['image'].max() <= 1  # never blank
        assert set(np.unique(out['mask'])) <= {0, 1, 2, IGNORE_LABEL}
        visible += list(object_contrasts(out['image'], out['mask'])
                        >= MIN_CONTRAST_TO_NOISE * noise_level(out['image'], out['mask']))
    assert np.mean(visible) > 0.9


def test_signal_aware_augmentations_fill_the_range_of_percentile_normalised_images(make_gel_set):
    image_dir, mask_dir, _ = make_gel_set(n=1, noise=0.02)
    train_loader, _, _, _ = loaders(str(image_dir), str(mask_dir), batch_size=1, percentile_norm=True,
                                    apply_augmentations=True, signal_aware_augmentations=True)
    train_loader.dataset.augmentations.set_random_seed(0)
    for _ in range(30):
        image = train_loader.dataset[0]['image']
        assert image.dtype == torch.float32
        assert image.min() == 0 and image.max() == pytest.approx(1)
        assert (image == image.max()).sum() > 1  # the top 0.1% is clipped, so a hot pixel cannot squash the gel


def test_fading_ignores_only_bands_that_become_invisible():
    from gelgenie.segmentation.data_handling.signal_augmentations import fade_objects
    mask = synthetic_mask((192, 256))
    image = image_from_mask(mask, noise=0.01).astype(np.float32) / 255
    faded, labels = fade_objects(image, mask, np.random.default_rng(0), strength=(0.4, 0.5))
    assert np.array_equal(labels, mask) and faded[mask > 0].mean() < image[mask > 0].mean()
    faded, labels = fade_objects(image, mask, np.random.default_rng(0), strength=(0.001, 0.002))
    ignored = (labels == IGNORE_LABEL) & (mask > 0)
    assert ignored.any() and np.array_equal(labels[~(labels == IGNORE_LABEL)], mask[~(labels == IGNORE_LABEL)])
    assert faded[ignored].mean() == pytest.approx(image[mask == 0].mean(), abs=0.02)  # looks like background


@pytest.mark.parametrize('conflict', [dict(weak_augmentations=True), dict(apply_augmentations=False), dict(n_channels=3)])
def test_signal_aware_augmentations_reject_conflicting_settings(make_gel_set, conflict):
    image_dir, mask_dir, _ = make_gel_set()
    settings = {'apply_augmentations': True, 'signal_aware_augmentations': True, **conflict}
    with pytest.raises(RuntimeError, match='signal_aware_augmentations needs'):
        loaders(str(image_dir), str(mask_dir), **settings)


@pytest.mark.slow
def test_workers_and_epochs_draw_different_augmentations(make_gel_set):
    """Each worker gets a copy of the dataset: without reseeding, all of them repeat the same augmentations."""
    image_dir, mask_dir, names = make_gel_set(n=1)
    dataset = ImageMaskDataset(str(image_dir), str(mask_dir), 1, augmentations=get_training_augmentation(), padding=True)
    dataset.image_names, dataset.mask_names = dataset.image_names * 12, dataset.mask_names * 12  # one gel, repeated
    dataset.band_only *= 12
    loader = _make_loader(dataset, batch_size=1, num_workers=2, shuffle=False)
    first, second = ([batch['image'].numpy().tobytes() for batch in loader] for _ in range(2))
    assert first[::2] != first[1::2]  # the two workers take turns
    assert first != second


def test_smart_batches_hold_similar_sizes_and_use_every_image_once_per_epoch():
    sizes = [(64, 96), (96, 64)] * 4 + [(320, 320)] * 2 + [(64, 96)]  # rotated images count as the same size
    sampler = SimilarSizeBatchSampler(sizes, 2)
    epochs = [list(sampler) for _ in range(10)]
    for batches in epochs:
        assert len(batches) == len(sampler) == 6
        assert sorted(i for batch in batches for i in batch) == list(range(11))
        assert sorted(len(batch) for batch in batches) == [1, 2, 2, 2, 2, 2]
        assert sum(len({max(sizes[i]) for i in batch}) > 1 for batch in batches) <= 1  # at most one mixed batch
    assert any(batches != epochs[0] for batches in epochs[1:])


@pytest.mark.parametrize('num_workers', [0, pytest.param(1, marks=pytest.mark.slow)])
def test_smart_batching_only_pads_to_the_largest_image_of_the_batch(make_gel_set, num_workers):
    image_dir, mask_dir, names = make_gel_set(shapes=[(96, 200), (300, 290), (70, 130), (280, 300)])
    loader = loaders(str(image_dir), str(mask_dir), smart_batching=True, num_workers=num_workers)[0]
    batches = list(loader)
    assert sorted(tuple(batch['image'].shape) for batch in batches) == [(2, 1, 128, 224), (2, 1, 320, 320)]
    for batch in batches:
        for i, name in enumerate(batch['image_name']):
            size = int(batch['image_height'][i]), int(batch['image_width'][i])
            mask = tifffile.imread(mask_dir / f'{name}.tif')
            image = tifffile.imread(image_dir / f'{name}.tif').astype(np.float32) / 255
            assert np.array_equal(unpad(batch['mask'][i].numpy(), *size), mask)
            assert np.allclose(unpad(batch['image'][i, 0].numpy(), *size), image)
            assert (batch['mask'][i] > 0).sum() == (mask > 0).sum()


def test_smart_batching_fits_rotated_images(make_gel_set):
    image_dir, mask_dir, _ = make_gel_set(shapes=[(96, 200), (70, 130)] * 4)
    loader = loaders(str(image_dir), str(mask_dir), smart_batching=True, apply_augmentations=True)[0]
    for _ in range(3):
        for batch in loader:
            assert batch['image'].shape[-2:] == batch['mask'].shape[-2:]
            assert all(side % 32 == 0 for side in batch['mask'].shape[-2:])


def test_smart_batching_without_padding_raises(make_gel_set):
    image_dir, mask_dir, _ = make_gel_set()
    with pytest.raises(RuntimeError, match='needs padding'):
        loaders(str(image_dir), str(mask_dir), smart_batching=True, padding=False)


def test_mask_priority_and_band_only_gels(make_gel_set):
    """BW_ masks come before B_ masks, and B_ masks before masks with the plain image name."""
    image_dir, mask_dir, names = make_gel_set(n=3, wells=False)
    for name, prefixes in zip(names, (('BW_', 'B_'), ('B_',), ())):
        for prefix in prefixes:
            tifffile.imwrite(mask_dir / f'{prefix}{name}.tif', synthetic_mask(wells=prefix == 'BW_'))
    dataset = ImageMaskDataset(str(image_dir), str(mask_dir), 1)
    assert [m.split('/')[-1] for m in dataset.mask_names] == [f'BW_{names[0]}.tif', f'B_{names[1]}.tif', f'{names[2]}.tif']
    assert [dataset[i]['band_only'] for i in range(3)] == [False, True, False]
    for smart_batching in (False, True):
        train_loader = loaders(str(image_dir), str(mask_dir), batch_size=3, smart_batching=smart_batching)[0]
        batch = next(iter(train_loader))
        assert dict(zip(batch['image_name'], batch['band_only'].tolist())) == dict(zip(names, (False, True, False)))


def test_band_only_mask_with_wells_is_rejected(make_gel_set):
    image_dir, mask_dir, names = make_gel_set(n=1)
    (mask_dir / f'{names[0]}.tif').rename(mask_dir / f'B_{names[0]}.tif')
    with pytest.raises(RuntimeError, match='should start with BW_'):
        ImageMaskDataset(str(image_dir), str(mask_dir), 1)


def test_excluded_images_are_left_out(make_gel_set):
    (train_img, train_mask, train), (val_img, val_mask, val) = (make_gel_set(name=name, n=4) for name in ('train', 'val'))
    folders = dict(dir_val_img=[str(val_img)], dir_val_mask=[str(val_mask)])

    def used(**settings):
        return [[image_stem(p) for p in loader.dataset.image_names]
                for loader in loaders([str(train_img)], [str(train_mask)], **settings)[:2]]

    assert used(**folders, exclude_images=[train[1], val[0]]) == [[train[0], *train[2:]], val[1:]]
    assert sorted(sum(used(split_training_dataset=True, val_percent=30, exclude_images=[train[1]]), [])) == [train[0], *train[2:]]
    with pytest.raises(RuntimeError, match='not in the image folders'):
        used(**folders, exclude_images=['gel_that_does_not_exist'])
