"""Downloads the outlines of land and countries for the map of the sites (Figure S1).

Source  Natural Earth 5.1.2, scale 1:50 million, https://www.naturalearthdata.com (public domain)
Writes  work/natural_earth: ne_50m_land.geojson and ne_50m_admin_0_boundary_lines_land.geojson,
        together 2.4 MB
"""
from insertion_controls.archive.download import download_checked
from insertion_controls.paths import WORK

SOURCE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson"
FILES = {  # name: SHA-256 digest
    "ne_50m_land.geojson": "e874b27a51d146452be360cafb3cc50c86001074a67d534113e6534682f9826b",
    "ne_50m_admin_0_boundary_lines_land.geojson":
        "2faac4f6b34386f3d21b6e018cf151f241f00e5c936d44dd17d7d9bfb147fa48",
}


def main():
    for name, sha256 in FILES.items():
        print(download_checked(f"{SOURCE}/{name}", WORK / "natural_earth" / name, sha256))


if __name__ == "__main__":
    main()
