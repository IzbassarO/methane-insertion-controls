"""Scores of plumes and textures with the four released networks.

Two were trained with simulated plumes and two without them.

Reads the prepared images and plume fields in work/01_injection_pathways/ and the released weights.
Writes data/results/07_released_versions/scores.csv.gz, the source of Table S10 and Figure 6 (see
2_analyse.py).
"""

import pandas as pd

from insertion_controls.detectors.released_versions import (
    NETWORKS,
    images_of_373_sites,
    load_released_networks,
    one_scoring_job,
)
from insertion_controls.paths import results
from insertion_controls.stats.finite import worker_pool

HELPER_PROCESSES = 6


def score_site(run_network, pool, site):
    images = list(site.images.values())
    rows = []
    for network in NETWORKS:
        maps = run_network(network, images, site.reference, site.cloud_mask, site.wind)
        jobs = [(one_map, site.masks[name]) for one_map, name in zip(maps, site.images)]
        for name, (score, share) in zip(site.images, pool.map(one_scoring_job, jobs)):
            rows.append(
                {
                    "site": site.site.site,
                    "spatial_group": site.site.spatial_group,
                    "wind_regime": site.wind_regime,
                    "network": network,
                    "image": name,
                    "score": score,
                    "share_in_mask": share,
                }
            )
    return rows


def main():
    run_network = load_released_networks()
    rows = []
    with worker_pool(HELPER_PROCESSES) as pool:
        for site in images_of_373_sites():
            rows += score_site(run_network, pool, site)
            print(site.site.site, flush=True)
    file = results("07_released_versions") / "scores.csv.gz"
    pd.DataFrame(rows).to_csv(file, index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
