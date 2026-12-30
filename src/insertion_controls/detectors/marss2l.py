"""The published MARS-S2L network (SI, Section "Network"): loading, maps, scores of many images.

The network compares a target image with one reference image. It also receives the wind and a
cloud mask.
"""
from collections import deque
from multiprocessing import get_context

import numpy as np
import pandas as pd

try:
    import torch
    from georeader.geotensor import GeoTensor
    from rasterio.transform import Affine
except ModuleNotFoundError as error:
    raise SystemExit(f"{error}. The networks need more packages; run: uv sync --all-extras")

from insertion_controls.archive.download import fetch_weights

# On the Apple graphics processor used in the study the maps differ from the CPU by at most 0.00006.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH_SIZE = 5  # maps per network call; limited by the memory of a laptop

# The network code needs a map position but its result does not depend on it, so any will do.
ANY_TRANSFORM = Affine(10, 0, 0, 0, -10, 0)
ANY_CRS = "EPSG:32632"

_network = None


def with_georeference(array, fill_value=0):
    return GeoTensor(array, ANY_TRANSFORM, ANY_CRS, fill_value_default=fill_value)


def as_network_input(image):
    """Image in the range of values that the published evaluation passes to the network."""
    values = np.clip(np.nan_to_num(image), 0, 10000).astype(np.float32)
    return with_georeference(values)


def load_network(weights="IMEO_UNEP_MARS-S2L.ckpt"):
    """The published network on the CPU; `weights` is a key of archive.download.WEIGHTS."""
    from marss2l.mars_sentinel2.plume_detection_model import MODELS, MARSS2LModel

    settings = MODELS["MARS-S2L"]
    return MARSS2LModel(
        device=torch.device("cpu"),
        weights=str(fetch_weights(weights)),
        bands=settings["bands"],
        multipass=settings["multipass"],
        wind=settings["wind"],
        cloud_mask=settings["cloud_mask"],
        cat_mbmp=settings["cat_mbmp"],
        norm_wind=settings["norm_wind"],
        norm_data=settings["norm_data"],
        architecture=settings.get("architecture"),
        corregister=False,  # the references are aligned already
    )


def start_network():
    """Load the network once per process; probability_maps needs it."""
    global _network
    torch.set_num_threads(1)
    _network = load_network()
    _network.model.to(DEVICE).eval()


def probability_maps(target, references, cloud_mask, wind):
    """One map per reference with values between 0 and 1.

    cloud_mask is 0 where clear; wind is (u, v) in m/s.
    """
    image = as_network_input(target)
    clear = with_georeference(cloud_mask == 0, False)
    wind = np.array(wind, np.float32)
    # The package's predict() also sets cloudy pixels to zero; the published evaluation does not.
    inputs = np.stack(
        [
            np.asarray(
                _network.tensor_to_predict(
                    image,
                    background_image=as_network_input(reference),
                    wind_vector=wind,
                    validmask=clear,
                )
            )
            for reference in references
        ]
    )
    maps = []
    with torch.no_grad():
        for first in range(0, len(inputs), BATCH_SIZE):
            batch = torch.tensor(inputs[first : first + BATCH_SIZE], device=DEVICE)
            output = _network.model({"y_context_ls0_0": batch})
            maps.append(torch.sigmoid(output).cpu().numpy())
    return np.concatenate(maps).reshape(len(inputs), *target.shape[1:])


def score_image_list(folder, names, images_of, measure, helper_processes=5):
    """Run the network over a list of scenes and save folder/<name>.npz for each.

    images_of(name) returns (extra, masks, images): `extra` is a dict of arrays that is saved as it
    is, and `images` is a list of (tag, target, references, cloud_mask, wind). measure(maps, masks)
    runs in helper processes; its result is saved under the tag. A scene that fails is written to
    folder/failed.csv and left out. Scenes that are finished already are skipped.
    """
    folder.mkdir(parents=True, exist_ok=True)
    start_network()
    unfinished = [name for name in names if not (folder / f"{name}.npz").exists()]
    failed = []
    waiting = deque()

    def submit(name, pool):
        extra, masks, images = images_of(name)
        results = {}
        for tag, target, references, cloud_mask, wind in images:
            maps = probability_maps(target, references, cloud_mask, wind)
            results[tag] = pool.apply_async(measure, (maps, masks))
        waiting.append((name, extra, results))

    def save_oldest():
        name, extra, results = waiting.popleft()
        try:
            save_scores(folder, name, extra, results)
        except Exception as error:
            failed.append({"site": name, "error": repr(error)[:200]})

    with get_context("spawn").Pool(helper_processes) as pool:
        for number, name in enumerate(unfinished, 1):
            try:
                submit(name, pool)
            except Exception as error:
                failed.append({"site": name, "error": repr(error)[:200]})
            # One scene may wait for the helpers while the network works on the next one.
            while len(waiting) > (1 if number < len(unfinished) else 0):
                save_oldest()
            if number % 20 == 0 or number == len(unfinished):
                print(f"{number} of {len(unfinished)} scenes, {len(failed)} failed", flush=True)
    pd.DataFrame(failed, columns=["site", "error"]).to_csv(folder / "failed.csv", index=False)


def save_scores(folder, name, extra, results):
    scores = {tag: result.get() for tag, result in results.items()}
    for values in [*scores.values(), *extra.values()]:
        if not np.isfinite(values).all():
            raise ValueError("score or difference is not finite")
    unfinished_file = folder / f"{name}.part.npz"
    np.savez_compressed(unfinished_file, **extra, **scores)
    unfinished_file.rename(folder / f"{name}.npz")


def finished_images(folder, names):
    """Names with saved scores. Stops if a scene has neither scores nor a recorded failure."""
    failed = set(pd.read_csv(folder / "failed.csv").site)
    missing = {name for name in names if not (folder / f"{name}.npz").exists()}
    if missing - failed:
        raise FileNotFoundError(f"not scored yet: {sorted(missing - failed)}")
    print("scenes left out:", sorted(missing) or "none")
    return [name for name in names if name not in missing]
