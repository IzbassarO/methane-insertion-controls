"""Folders of the repository.

data/ holds the stored tables. work/ holds downloads and intermediate arrays; it is not in git and
may be a link to a large disk. Set INSERTION_CONTROLS_ROOT if the package is installed without
the option -e.
"""
import os
from pathlib import Path

_FOLDER_OF_THIS_COPY = Path(__file__).resolve().parents[2]
REPO = Path(os.environ.get("INSERTION_CONTROLS_ROOT", _FOLDER_OF_THIS_COPY)).resolve()

IMAGE_LISTS = REPO / "data/image_lists"
SOURCE_DATA = REPO / "data/source_data"
REGISTERED = REPO / "registered"
WORK = REPO / "work"
ARCHIVE = WORK / "mars_s2l"


def results(experiment):
    """Folder with the stored tables of one experiment, for example "01_injection_pathways"."""
    return REPO / "data/results" / experiment


def work(experiment):
    """Folder for downloads and intermediate arrays of one experiment."""
    return WORK / experiment
