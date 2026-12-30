"""Figure S1: location of the images.

Reads data/image_lists/sites_per_1_degree_cell.csv and two Natural Earth outlines (1:50 million) in
work/natural_earth, which scripts/download/natural_earth.py downloads; needs the package geopandas.
Writes work/figures/Figure_S1.pdf and data/source_data/Figure_S1.csv. Sites are pooled in cells of
one degree, because the places of cataloged plumes may not be redistributed.
"""
import geopandas
import numpy as np
import pandas as pd
from shapely.geometry import LineString, box

import style
from insertion_controls.paths import IMAGE_LISTS, WORK
from style import BLUE, FULL_WIDTH, LIGHT, NAVY, ORANGE, select

HEIGHT = 6.0
OUTLINES = WORK / "natural_earth"
LONGITUDE_LATITUDE = 4326  # EPSG code
EQUAL_EARTH = "+proj=eqearth +lon_0=20 +datum=WGS84"
LAND_COLOR = "#EDF0F3"

SAMPLES = {
    "simulated plumes": {
        "label": "Simulated plumes: 374 sites, 26 countries", "legend_size": 28,
        "look": {"marker": "o", "facecolor": BLUE, "edgecolor": "white", "linewidth": 0.4,
                 "alpha": 0.9, "zorder": 4}},
    "cataloged plumes": {
        "label": "Cataloged plumes: 153 locations, 22 countries", "legend_size": 28,
        "look": {"marker": "D", "facecolor": "none", "edgecolor": ORANGE, "linewidth": 1.0,
                 "zorder": 5}},
    "metered releases": {
        "label": "Metered releases: 3 places, United States", "legend_size": 62,
        "look": {"marker": "*", "facecolor": NAVY, "edgecolor": "white", "linewidth": 0.5,
                 "zorder": 7}},
}

# Enlarged regions: west, east, south, north in degrees.
REGIONS = {
    "b": (-117, -91.5, 25.5, 43),
    "c": (-1, 36, 21, 41),
    "d": (42.5, 72, 21, 45),
}


def symbol_area(number_of_sites):
    return 9 + 5.0 * np.asarray(number_of_sites, float)


def draw_sites(axes, sites, projection=None, scale=1.0):
    for sample, properties in SAMPLES.items():
        cells = select(sites, sample=sample)
        points = geopandas.GeoSeries(
            geopandas.points_from_xy(cells.longitude_deg, cells.latitude_deg),
            crs=LONGITUDE_LATITUDE)
        if projection is not None:
            points = points.to_crs(projection)
        if sample == "metered releases":
            area = 62 * scale ** 0.5
        else:
            area = symbol_area(cells.sites) * scale
        axes.scatter(points.x, points.y, s=area, **properties["look"])


def outline_of(region):
    """Edge of a region with many points, so that it becomes a curve in the projection."""
    west, east, south, north = region
    steps = np.linspace(0, 1, 20)
    constant = np.zeros(20)
    return LineString([
        *zip(west + steps * (east - west), south + constant),
        *zip(east + constant, south + steps * (north - south)),
        *zip(east - steps * (east - west), north + constant),
        *zip(west + constant, north - steps * (north - south))])


def land_for_world_map(land):
    """Land cut along the seam of the projection, 180 degrees from its central meridian of 20° E."""
    seam = box(-159.9, -58, 179.99, 84).union(box(-180, -58, -160.1, 84))
    pieces = geopandas.GeoSeries(land.geometry.buffer(0).intersection(seam), crs=LONGITUDE_LATITUDE)
    return pieces[~pieces.is_empty]


def draw_world(axes, land, borders, sites):
    """Panel a."""
    land_for_world_map(land).to_crs(EQUAL_EARTH).plot(
        ax=axes, color=LAND_COLOR, edgecolor="#A9B4C0", lw=0.35, zorder=1)
    borders.to_crs(EQUAL_EARTH).plot(ax=axes, color="#C3CBD4", lw=0.35, zorder=2)
    draw_sites(axes, sites, EQUAL_EARTH, scale=0.5)
    # West, east, south and north edge of the shown part.
    edges = geopandas.GeoSeries(
        geopandas.points_from_xy([-122, 152, 20, 20], [32, 32, -52, 73]),
        crs=LONGITUDE_LATITUDE).to_crs(EQUAL_EARTH)
    axes.set(xlim=(edges.x[0], edges.x[1]), ylim=(edges.y[2], edges.y[3]))
    axes.set_aspect("equal")
    axes.axis("off")
    for letter, region in REGIONS.items():
        outline = geopandas.GeoSeries([outline_of(region)], crs=LONGITUDE_LATITUDE)
        outline = outline.to_crs(EQUAL_EARTH)
        outline.plot(ax=axes, color=NAVY, lw=0.7, zorder=6)
        left, _, _, top = outline.total_bounds
        axes.text(left, top + 9e4, f"({letter})", fontsize=8, fontweight="bold", va="bottom",
                  ha="left", zorder=7)
    style.panel_letter(axes, "a", 0, -8)


def draw_legends(axes):
    symbols = [style.plt.scatter([], [], s=properties["legend_size"], **properties["look"])
               for properties in SAMPLES.values()]
    labels = [properties["label"] for properties in SAMPLES.values()]
    samples = axes.legend(symbols, labels, loc="upper left", bbox_to_anchor=(0.0, -0.005),
                          handletextpad=0.4, labelspacing=0.4)
    # A second call of legend() would remove the first legend.
    axes.add_artist(samples)
    numbers = [1, 10, 40]
    circles = [style.plt.scatter([], [], s=symbol_area(number) * 0.5, facecolor=LIGHT,
                                 edgecolor=NAVY, lw=0.6) for number in numbers]
    axes.legend(circles, [str(number) for number in numbers], loc="upper right",
                bbox_to_anchor=(1.0, -0.03), ncols=3, columnspacing=1.1, handletextpad=0.4)
    axes.text(0.79, -0.045, "Sites per 1° cell in (a):", transform=axes.transAxes, ha="right",
              va="top")


def width_to_height(region):
    """Shape of a region on the ground at its middle latitude."""
    west, east, south, north = region
    return (east - west) * np.cos(np.radians((south + north) / 2)) / (north - south)


def longitude_label(degrees, _):
    side = "W" if degrees < 0 else "E" if degrees > 0 else ""
    return f"{abs(degrees):.0f}°{side}"


def latitude_label(degrees, _):
    return f"{degrees:.0f}°N"


def draw_region(axes, letter, region, land, borders, sites):
    """Panels b, c and d."""
    west, east, south, north = region
    surroundings = box(west - 1, south - 1, east + 1, north + 1)
    geopandas.clip(land, surroundings).plot(
        ax=axes, color=LAND_COLOR, edgecolor="#A9B4C0", lw=0.4, zorder=1)
    geopandas.clip(borders, surroundings).plot(ax=axes, color="#AAB4BF", lw=0.5, zorder=2)
    draw_sites(axes, sites)
    axes.set(xlim=(west, east), ylim=(south, north), xlabel="", ylabel="",
             aspect=1 / np.cos(np.radians((south + north) / 2)))
    axes.spines[["top", "right"]].set_visible(True)
    axes.xaxis.set_major_locator(style.plt.MultipleLocator(10 if east - west >= 25 else 5))
    axes.yaxis.set_major_locator(style.plt.MultipleLocator(5))
    axes.xaxis.set_major_formatter(longitude_label)
    axes.yaxis.set_major_formatter(latitude_label)
    style.panel_letter(axes, letter, 0, 2)


def main():
    sites = pd.read_csv(IMAGE_LISTS / "sites_per_1_degree_cell.csv")
    land = geopandas.read_file(OUTLINES / "ne_50m_land.geojson")
    borders = geopandas.read_file(OUTLINES / "ne_50m_admin_0_boundary_lines_land.geojson")

    figure = style.plt.figure(figsize=(FULL_WIDTH, HEIGHT))
    world = figure.add_axes((0.02, 0.43, 0.96, 0.545))
    draw_world(world, land, borders, sites)
    draw_legends(world)

    gap, left = 0.072, 0.062
    # The three regions share the width of the figure and have equal heights.
    shapes = {letter: width_to_height(region) for letter, region in REGIONS.items()}
    height = (0.995 - left - 2 * gap) / sum(shapes.values())
    for letter, region in REGIONS.items():
        width = height * shapes[letter]
        axes = figure.add_axes((left, 0.035, width, height * FULL_WIDTH / HEIGHT))
        draw_region(axes, letter, region, land, borders, sites)
        left += width + gap

    style.save_source_data(sites, "S1")
    style.save_figure(figure, "S1")


if __name__ == "__main__":
    main()
