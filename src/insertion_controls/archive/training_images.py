"""Images and plumes of the training experiment as tables for the data loader of marss2l.

The lists of images are registered files: registered/task10/results/lists/train.csv, val.csv,
test.csv.
"""

import loguru
import pandas as pd
from marss2l.dataframe_image_plumes import (
    process_images_and_plumes,
    read_csv_images,
    read_csv_plumes,
)

from insertion_controls.archive.download import find_archive_file
from insertion_controls.paths import ARCHIVE, IMAGE_LISTS, REGISTERED, work
from insertion_controls.stats.finite import finite

# The data loader of marss2l reports every example. Its helper processes also cannot start while the
# log writes to the screen, because each data set holds the log.
loguru.logger.remove()

TRAINING_FILES = IMAGE_LISTS / "training_files.csv.gz"


def image_list(name):
    """Registered list: "train", "val" (for the learning rate) or "test" (annotated plumes)."""
    return pd.read_csv(REGISTERED / f"task10/results/lists/{name}.csv")


def load_images(name):
    """Rows of the archive index for one list, prepared by marss2l, with paths of local files."""
    listed = set(image_list(name).id_loc_image)
    images = read_csv_images(_rows_of_archive_table("validated_images_all", listed, name))
    if set(images.id_loc_image) != listed:
        raise ValueError(
            f"marss2l leaves out {len(listed) - len(images)} images of the list {name}"
        )
    # marss2l would replace a missing wind by 4 m/s without a message.
    finite(
        images[["wind_u", "wind_v", "sza", "vza", "percentage_clear"]], f"images of the list {name}"
    )
    for column in ("s2path", "cloudmaskpath"):
        images[column] = [_local_file(path) for path in images[column]]
    return images


def load_plumes(images):
    """Plumes of the training images.

    Methane maps were downloaded only for plumes that the loader may insert: 3.5-70 t/h and
    connected to their source. The others stay in the table, because the loader uses all of them
    to find similar winds.
    """
    table = _rows_of_archive_table("validated_images_plumes", set(images.id_loc_image), "train")
    plumes = process_images_and_plumes(read_csv_plumes(table), images)
    finite(plumes[["wind_u", "wind_v"]], "wind of the plumes for insertion")
    maps = set(pd.read_csv(TRAINING_FILES).query("kind == 'methane map'").file)
    plumes["ch4path"] = [
        _local_file(path) if path in maps else "not downloaded" for path in plumes.ch4path
    ]
    return plumes


def _rows_of_archive_table(table, image_ids, name):
    """marss2l reads tables only from files, so the needed rows are written to a smaller one."""
    rows = pd.read_csv(ARCHIVE / f"{table}.csv", low_memory=False, dtype=str)
    file = work("08_training") / f"{table}_{name}.csv"
    file.parent.mkdir(parents=True, exist_ok=True)
    rows[rows.id_loc_image.isin(image_ids)].to_csv(file, index=False)
    return str(file)


def _local_file(archive_path):
    file = find_archive_file(archive_path)
    if file is None:
        raise FileNotFoundError(
            f"{archive_path} is missing: run experiments/08_training/1_download_images.py"
        )
    return str(file)
