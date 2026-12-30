"""Registered files are unchanged and nothing that may not be published has slipped in."""
import hashlib

import pytest

from insertion_controls.paths import REGISTERED, REPO


def listed_files(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        yield folder / name, digest


@pytest.mark.parametrize("folder", [REGISTERED, REPO / "post_registration"], ids=lambda f: f.name)
def test_hashes(folder):
    missing = []
    for path, digest in listed_files(folder):
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
        else:
            missing.append(path)
    assert len(missing) == (18 if folder == REGISTERED else 0)


def test_withheld_files_are_explained():
    explained = (REGISTERED / "WITHHELD.md").read_text()
    for path, _ in listed_files(REGISTERED):
        if not path.is_file() and not path.name.endswith(".json"):
            assert path.name in explained, path


def test_no_coordinates_in_tables():
    for table in (REPO / "data").rglob("*.csv"):
        with open(table) as text:
            columns = text.readline().strip().split(",")
        if table.name in ("sites_per_1_degree_cell.csv", "Figure_S1.csv"):
            continue
        assert not {"lat", "lon", "latitude", "longitude", "latitude_deg", "longitude_deg",
                    "plume_id"} & set(columns), table
