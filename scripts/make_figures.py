"""Draw the figures of the article and of its Supporting Information.

python scripts/make_figures.py           all figures for which the files are present
python scripts/make_figures.py 2 S3      only Figures 2 and S3 (TOC: the Table of Contents graphic)

Reads the tables in data/. Writes the figures to work/figures and the numbers shown in each panel to
data/source_data. Figures 1, 4, S5 and TOC show satellite images that are not in the repository, and
Figure S1 needs the outlines of the continents. Without these files a figure is skipped with a
message.
The tables in data/source_data are written again with the same content.
"""
import importlib.util
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from insertion_controls.paths import WORK

SCRIPTS = Path(__file__).resolve().parent / "figures"
PROCESSES = 4

FIGURES = {
    "1": "figure_1_insertion_pathways.py",
    "2": "figure_2_injection_experiment.py",
    "3": "figure_3_metered_releases.py",
    "4": "figure_4_texture_response.py",
    "5": "figure_5_registered_experiments.py",
    "6": "figure_6_released_versions.py",
    "S1": "figure_s1_map.py",
    "S2": "figure_s2_absorption.py",
    "S3": "figure_s3_wind_regimes.py",
    "S4": "figure_s4_subsets.py",
    "S5": "figure_s5_example_scenes.py",
    "S6": "figure_s6_texture_strength.py",
    "S7": "figure_s7_peak_and_grid.py",
    "S8": "figure_s8_reference_replacement.py",
    "S9": "figure_s9_number_of_references.py",
    "S10": "figure_s10_alerts.py",
    "S11": "figure_s11_earlier_experiments.py",
    "TOC": "toc_graphic.py",
}

EXAMPLE_SCENES = WORK / "04_texture_controls"
OUTLINES = WORK / "natural_earth"
NEEDED_FILES = {
    "1": [EXAMPLE_SCENES / "example_50.npz"],
    "4": [EXAMPLE_SCENES / "example_50.npz"],
    "S1": [OUTLINES / "ne_50m_land.geojson",
           OUTLINES / "ne_50m_admin_0_boundary_lines_land.geojson"],
    "S5": [EXAMPLE_SCENES / f"example_{percentile}.npz" for percentile in (10, 30, 70, 90)],
    "TOC": [WORK / "figures/Figure_4.pdf"],
}
HOW_TO_GET = {
    "1": "see Shortest way to Figures 1, 4 and S5 in docs/REPRODUCE.md",
    "4": "see Shortest way to Figures 1, 4 and S5 in docs/REPRODUCE.md",
    "S1": "run python scripts/download/natural_earth.py",
    "S5": "see Shortest way to Figures 1, 4 and S5 in docs/REPRODUCE.md",
    "TOC": "draw Figure 4 first",
}


def reason_to_skip(number):
    """Why a figure cannot be drawn on this computer, or None."""
    missing = [path for path in NEEDED_FILES.get(number, []) if not path.exists()]
    if missing:
        return f"{missing[0]} is missing; {HOW_TO_GET[number]}"
    if number == "S1" and importlib.util.find_spec("geopandas") is None:
        return "the package geopandas is missing; run uv sync --all-extras"
    if number == "TOC" and shutil.which("pdfimages") is None:
        return "the program pdfimages is missing; install poppler"
    return None


def draw(number):
    """Draw one figure in its own process, print the outcome and return True if it did not fail."""
    reason = reason_to_skip(number)
    if reason:
        print(f"Figure {number}: skipped, {reason}", flush=True)
        return True
    script = SCRIPTS / FIGURES[number]
    process = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    if process.returncode != 0:
        print(f"Figure {number}: failed\n{process.stderr}", flush=True)
        return False
    print(f"Figure {number}: done", flush=True)
    return True


def main():
    numbers = [argument.upper() for argument in sys.argv[1:]] or list(FIGURES)
    unknown = [number for number in numbers if number not in FIGURES]
    if unknown:
        sys.exit(f"Unknown figure {unknown[0]}; choose from {', '.join(FIGURES)}")
    # The Table of Contents graphic is made from Figure 4, so it comes last.
    others = [number for number in numbers if number != "TOC"]
    with ThreadPoolExecutor(PROCESSES) as pool:
        succeeded = list(pool.map(draw, others))
    if "TOC" in numbers:
        succeeded.append(draw("TOC"))
    print(f"Figures are in {WORK / 'figures'}")
    if not all(succeeded):
        sys.exit(1)


if __name__ == "__main__":
    main()
