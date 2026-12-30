"""Download files of the public MARS-S2L archive and read its images.

The archive (Hugging Face, UNEP-IMEO/MARS-S2L, CC BY-NC-SA 4.0) can change, so every file is taken
from one fixed revision and compared with its digest. Below work/mars_s2l/ the files keep their
path in the archive.
"""
import hashlib
import threading
import time
import urllib.parse
import urllib.request
from functools import lru_cache

import numpy as np
import pandas as pd

from insertion_controls.paths import ARCHIVE, IMAGE_LISTS

ARCHIVE_REVISION = "c26b1d7e31a0c5241fa37c9140802622c215eb32"
ARCHIVE_URL = f"https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L/resolve/{ARCHIVE_REVISION}"
SENTINEL2_BUCKET = "gcp-public-data-sentinel-2"
# Order of the bands in the archive images
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
USER_AGENT = {"User-Agent": "Mozilla/5.0 (research; generic client)"}

INDEX_SHA256 = {
    "validated_images_all.csv":
        "799fa3272be6c313534c5d974894883db9f97874adb617eeaace1c8a4f9dc9b2",
    "validated_images_plumes.csv":
        "30cb278b9a7fca62e030d6efb7d362c28192f84421672203902ccd87eaaa2b5b",
}
WEIGHTS = {  # name in work/mars_s2l/models: folder in the archive and digest
    "IMEO_UNEP_MARS-S2L.ckpt": {
        "folder": "MARSS2L_20250326",
        "sha256": "be634fb9e24dc4877f44c1ff9f69972e6f0453e30d70c0dc03677876340ef246",
    },
    "MARSS2Lnosim_20250605.ckpt": {
        "folder": "MARSS2Lnosim_20250605",
        "sha256": "48eb2714a8cbb2ef947d52c92badb28ea3ebba9c5e0f9ae4b8fa7dfb54013b3d",
    },
    "CH4Netsim_20250605.ckpt": {
        "folder": "CH4Netsim_20250605",
        "sha256": "a7e3e62389f6069498d082b2c5794f5e7410f33bbcfa65dc3d0a8221eff8048c",
    },
    "CH4Net_20250329.ckpt": {
        "folder": "CH4Net_20250329",
        "sha256": "fbcdcad062fa199d7c66631f3607eb79d92f81650fbac21ce64332f2ad2b7a34",
    },
}

ATTEMPTS = 8
_download_slots = threading.Semaphore(4)  # the server refuses clients that open many connections


def fetch_url(url, timeout=180):
    """Content of a web address as bytes."""
    request = urllib.request.Request(url, headers=USER_AGENT)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_patiently(url):
    """Like fetch_url, but tries again and waits as long as the server asks for."""
    for attempt in range(ATTEMPTS):
        try:
            with _download_slots:
                return fetch_url(url)
        except OSError as error:
            if attempt == ATTEMPTS - 1:
                raise
            asked = str((getattr(error, "headers", None) or {}).get("Retry-After") or "")
            time.sleep(int(asked) + 1 if asked.isdigit() else 20 * (attempt + 1))


def write_file(path, content):
    """Write in two steps, so that an interrupted download never looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".part")
    unfinished.write_bytes(content)
    unfinished.rename(path)


@lru_cache(maxsize=1)
def listed_files():
    """Expected digests of the files used in training."""
    columns = ["file", "sha256", "git_sha1"]
    listed = pd.read_csv(IMAGE_LISTS / "training_files.csv.gz", usecols=columns)
    listed = listed.drop_duplicates("file").set_index("file")
    return listed.fillna("").to_dict("index")


def check_content(path, content):
    """Stop if the content differs from the listed digest.

    Files that are in no list are not checked.
    """
    if path in INDEX_SHA256:
        expected = {"sha256": INDEX_SHA256[path], "git_sha1": ""}
    else:
        expected = listed_files().get(path)
    if expected is None:
        return
    if expected["sha256"]:
        same = hashlib.sha256(content).hexdigest() == expected["sha256"]
    else:
        # For small files the archive publishes only the Git digest, which includes a header.
        header = b"blob %d\0" % len(content)
        same = hashlib.sha1(header + content).hexdigest() == expected["git_sha1"]
    if not same:
        raise ValueError(f"{path} differs from the file used in the study")


def find_archive_file(path):
    """Local copy of an archive file, or None if it has not been downloaded."""
    local = ARCHIVE / path
    return local if local.exists() else None


def fetch_archive_file(path):
    """Local copy of an archive file; it is downloaded and checked if it is not there yet."""
    local = find_archive_file(path)
    if local is None:
        content = fetch_patiently(f"{ARCHIVE_URL}/{urllib.parse.quote(path)}")
        check_content(path, content)
        local = ARCHIVE / path
        write_file(local, content)
    return local


def fetch_weights(name):
    """Local copy of the weights of one released network; `name` is a key of WEIGHTS."""
    local = ARCHIVE / "models" / name
    if not local.exists():
        folder = WEIGHTS[name]["folder"]
        content = fetch_patiently(f"{ARCHIVE_URL}/trained_models/{folder}/best_epoch")
        if hashlib.sha256(content).hexdigest() != WEIGHTS[name]["sha256"]:
            raise ValueError(f"the weights {name} differ from those used in the study")
        write_file(local, content)
    return local


def read_archive_image(path, is_mask=False):
    """A downloaded image with its map position. For a cloud mask: True where the pixel is clear."""
    import rasterio
    from georeader.geotensor import GeoTensor

    with rasterio.open(ARCHIVE / path) as file:
        values = file.read(1) == 0 if is_mask else file.read()
        fill_value = False if is_mask else 0
        return GeoTensor(values, file.transform, file.crs, fill_value_default=fill_value)


def download_checked(url, path, digest, algorithm="sha256"):
    """Download a large file, unless it is there already, and compare it with its digest."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".part")
    checksum = hashlib.new(algorithm)
    request = urllib.request.Request(url, headers=USER_AGENT)
    with urllib.request.urlopen(request, timeout=180) as response, open(unfinished, "wb") as file:
        while piece := response.read(1 << 20):
            checksum.update(piece)
            file.write(piece)
    if checksum.hexdigest() != digest:
        raise ValueError(f"{path.name} differs from the file used in the study")
    unfinished.rename(path)
    return path


def file_sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def array_sha256(array):
    """Digest of shape, data type and values, as given in the lists of images."""
    array = np.ascontiguousarray(array)
    description = str((array.shape, array.dtype.str)).encode()
    return hashlib.sha256(description + array.tobytes()).hexdigest()
