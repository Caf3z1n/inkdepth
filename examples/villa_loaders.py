"""Does villa notice that a volume lost depth? Its own loaders, on a whole volume and on a cut one.

    PYTHONPATH=VILLA/vesuvius/src VILLA_PYTHON examples/villa_loaders.py

VILLA is a villa checkout and VILLA_PYTHON an interpreter with its packages, torch included. The volumes are
random numbers, 65 layers deep. In the cut one level 2 keeps the first 17, as in villa #2107. Nothing is
trained: the script asks for the input of eight training samples, and for the layers that inference reads.
"""
import logging
import random
import sys
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
from vc_reader.reader import create_group
from vesuvius.ink_detection.config import InkDataConfig
from vesuvius.ink_detection.data.dataset import InkDataset
from vesuvius.ink_detection.data.patch_finding_default import find_segment_patches
from vesuvius.ink_detection.inference.infer import select_layer_indices
from vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input import prepare_isotropic_input
from vesuvius.ink_detection.types import Segment
from vesuvius.ink_detection.volume_io import open_volume

JITTER = dict(enabled=True, window_depth=17, max_offset=2, probability=1.0, padding="forbidden")   # aligned21_hybrid_3d2d.json


def write(path, levels):
    group = create_group(path, overwrite=True)
    for name, data in levels.items():
        group.create_array(name, shape=data.shape, chunks=data.shape, dtype=data.dtype)[...] = data
    group.attrs["multiscales"] = [dict(version="0.4", axes=[dict(name=n, type="space") for n in "zyx"], datasets=[
        dict(path=p, coordinateTransformations=[dict(type="scale", scale=[1, 2 ** int(p), 2 ** int(p)])]) for p in levels])]
    return path


def inference(volume):
    layers = select_layer_indices(open_volume(volume, resolution="2").shape[0], layer_start=None, layer_end=None,
                                  output_depth=17, direction="forward")
    return f"runs, reads layers {layers.min()} to {layers.max()}"


def training(volume, labels, work, jitter):
    settings = dict(mode="flat", patch_size=[17, 64, 64], patch_overlap=1.0, patch_min_labeled_coverage=0.0, image_normalization="none",
                    out_dir=str(work), dataloader_workers=1, datasets=[dict(segments_path=str(work), volume_scale=2)])
    if jitter:
        settings["flat_z_window_jitter"] = JITTER
    config = InkDataConfig.from_mapping(settings)
    segment = Segment(data_config=config, source=config.datasets[0], dataset_idx=0, segment_relpath="a", segment_dir=work / "a",
                      segment_name="a", image_volume=volume)
    patches, _ = find_segment_patches(replace(segment, inklabels=labels, supervision_mask=labels), lambda p, r: open_volume(p, resolution=r))
    data = InkDataset(config, do_augmentations=False, patches=patches)
    data.do_augmentations = jitter          # the depth window moves, and nothing else is changed in the image
    random.seed(1)
    for i in range(8):
        data[i % len(data)]
    return f"runs, first window is layers {patches[0].bbox[0]} to {patches[0].bbox[3] - 1}"


def main():
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout, format="  logged: %(message)s")
    warnings.simplefilter("always")
    full = np.random.default_rng(0).integers(1, 255, (65, 512, 512), dtype=np.uint8)
    flat = np.zeros((65, 128, 128), np.uint8)
    flat[32] = 255
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        labels = write(work / "labels.zarr", {"2": flat})
        for name, depth in (("whole", 65), ("cut", 17)):
            volume = write(work / f"{name}.zarr", {"0": full, "2": full[:depth, ::4, ::4]})
            steps = {
                "prepare_9um_isotropic_input": lambda: f"runs, wrote {prepare_isotropic_input(str(volume), work / f'{name}-input.zarr').name}",
                "inference, 17-layer model": lambda: inference(volume),
                "training, fixed window": lambda: training(volume, labels, work, False),
                "training, 9 um recipe": lambda: training(volume, labels, work, True),
            }
            for step, run in steps.items():
                try:
                    print(f"{name} | {step} | {run()}")
                except ValueError as error:
                    print(f"{name} | {step} | stops: {error}")


if __name__ == "__main__":
    main()
