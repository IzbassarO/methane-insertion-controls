"""Width of the instrument response of B11 and B12 for the three Sentinel-2 satellites.

Reads   the response tables of ESA in work/01_injection_pathways/instrument_response, which
        scripts/download/instrument_and_spectroscopy.py downloads
Writes  data/results/01_injection_pathways/instrument_response_widths.csv
Used by the 10 m response and by sensor-consistent injection (equations 2 and 4, Section S5).
"""
import pandas as pd

from insertion_controls.forward.instrument import RESPONSE_WIDTHS, measure_response_width


def main():
    rows = []
    for satellite in ("S2A", "S2B", "S2C"):
        for band in ("B11", "B12"):
            along_track, across_track = measure_response_width(satellite, band)
            rows.append({"satellite": satellite, "band": band,
                         "along_track_m": along_track, "across_track_m": across_track})
    pd.DataFrame(rows).to_csv(RESPONSE_WIDTHS, index=False)


if __name__ == "__main__":
    main()
