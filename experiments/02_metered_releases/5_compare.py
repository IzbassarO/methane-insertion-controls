"""Predicted against observed shares for the metered releases.

Reads scores_inserted_plumes.csv and scores_metered_overpasses.csv in
data/results/02_metered_releases/. Writes predicted_by_overpass.csv, predicted_and_observed.csv and
range_of_absorption_table.csv there. Gives Table S17 and Figure 3a,b. No network is run.
"""

import pandas as pd

from insertion_controls.names import INJECTION_10M, RESPONSE_10M, SENSOR_CONSISTENT
from insertion_controls.paths import results
from insertion_controls.stats.finite import finite
from insertion_controls.stats.registered_rules import compare_releases

FOLDER = results("02_metered_releases")
PATHWAYS = [INJECTION_10M, RESPONSE_10M, SENSOR_CONSISTENT]
# One facility under two names: the archive lists the campaign of 2022 separately.
CASA_GRANDE = ["Casa Grande", "Casa Grande (2022)"]
MEASURES = {"localized": "localized within 500 m of the release", "alert": "any alert"}


def observed_shares():
    """Shares for the rule used in the prediction: earlier references, best single reference,
    threshold 0.5.
    """
    scores = pd.read_csv(FOLDER / "scores_metered_overpasses.csv", low_memory=False)
    rule = (
        (scores.references == "earlier references only")
        & (scores.rule == "best single reference")
        & (scores.threshold_type == "threshold 0.5")
    )
    return scores[rule].set_index("overpass")[["localized", "alert"]]


def shares_by_overpass(inserted, observed):
    """Mean over the images and plume fields of one overpass, next to the observed share."""
    keys = ["pathway", "overpass", "site", "rate_kg_h"]
    predicted = inserted.groupby(keys, sort=False)[["localized", "alert"]].mean().reset_index()
    table = predicted.rename(
        columns={"localized": "predicted_localized", "alert": "predicted_alert"}
    )
    table["observed_localized"] = table.overpass.map(observed.localized)
    table["observed_alert"] = table.overpass.map(observed.alert)
    return finite(table, "shares by overpass")


def compare(by_overpass):
    rows = []
    for pathway in PATHWAYS:
        of_pathway = by_overpass[by_overpass.pathway == pathway]
        samples = {
            "all sites": of_pathway,
            "Casa Grande only": of_pathway[of_pathway.site.isin(CASA_GRANDE)],
        }
        for sites_used, sample in samples.items():
            for measure, name in MEASURES.items():
                table = compare_releases(
                    sample[f"predicted_{measure}"], sample[f"observed_{measure}"], sample.rate_kg_h
                )
                rows.append(table.assign(pathway=pathway, sites_used=sites_used, measure=name))
    return pd.concat(rows, ignore_index=True)


def range_of_absorption_table(inserted):
    """How many plumes had a column above the largest one in the absorption table, where they would
    have been cut.
    """
    plumes = inserted[inserted.pathway == INJECTION_10M]  # the column is the same for every pathway
    cut = plumes[plumes.cells_cut > 0]
    return pd.DataFrame(
        [
            {
                "inserted_plumes": len(plumes),
                "plumes_cut_at_table_edge": len(cut),
                "overpasses_with_a_cut": cut.overpass.nunique(),
                "largest_share_of_mass_cut": plumes.share_of_mass_cut.max(),
                "largest_column_mol_m2": plumes.largest_column_mol_m2.max(),
            }
        ]
    )


def main():
    inserted = finite(
        pd.read_csv(FOLDER / "scores_inserted_plumes.csv"), "scores of inserted plumes"
    )
    by_overpass = shares_by_overpass(inserted, observed_shares())
    by_overpass.to_csv(FOLDER / "predicted_by_overpass.csv", index=False)
    compare(by_overpass).round(6).to_csv(FOLDER / "predicted_and_observed.csv", index=False)
    range_of_absorption_table(inserted).to_csv(
        FOLDER / "range_of_absorption_table.csv", index=False
    )


if __name__ == "__main__":
    main()
