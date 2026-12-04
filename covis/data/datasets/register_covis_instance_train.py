import json
import logging
import numpy as np
import os
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets.coco import load_coco_json, register_coco_instances
from detectron2.utils.file_io import PathManager

from . import openseg_classes
import copy

COVIS_CATEGORIES = openseg_classes.get_covis_categories_with_prompt_eng_train()

_PREDEFINED_SPLITS = {
    "openvocab_covis_train": (
        "train",
        "annotations/instances_train.json",
    ),
}

def _get_covis_instances_meta():
    thing_ids = [k["id"] for k in COVIS_CATEGORIES]
    thing_dataset_id_to_contiguous_id = {k: i for i, k in enumerate(thing_ids)}
    thing_classes = [k["name"] for k in COVIS_CATEGORIES]
    ret = {
        "thing_dataset_id_to_contiguous_id": thing_dataset_id_to_contiguous_id,
        "thing_classes": thing_classes,
    }
    return ret


def register_all_covis_instance_train(root):
    for key, (image_root, json_file) in _PREDEFINED_SPLITS.items():
        if key in DatasetCatalog.list():
            print(f"WARNING: Dataset '{key}' was already registered. Forcing removal to register correct version.")
            DatasetCatalog.remove(key)
            MetadataCatalog.remove(key)

        register_coco_instances(
            key,
            _get_covis_instances_meta(),
            os.path.join(root, json_file) if "://" not in json_file else json_file,
            os.path.join(root, image_root),
        )


_root = os.getenv(
    "COVIS_DATASET_ROOT",
    os.getenv(
        "DETECTRON2_DATASETS",
        "/home/user/data1/lzy/workdir/COVIS/dataset/covis",
    ),
)
register_all_covis_instance_train(_root)
