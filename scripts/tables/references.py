"""Tables S11 and S13: replacement of reference images, and earlier experiments."""

from tables.layout import Cell, number, percent, read_results, rounded, section

REFERENCES = "09_reference_replacement"
SINGLE, MEAN = "best single reference", "mean of five scores"
CHANGE = f"{MEAN} - {SINGLE}"

ROWS_S11 = [
    {
        "images": ["injected plumes,", "209 sites"],
        "table": "effects_209_sites",
        "condition": "simulated plumes, 1-3 t/h",
    },
    {
        "images": ["no plume added,", "209 sites"],
        "table": "effects_209_sites",
        "condition": "nothing added",
    },
    {
        "images": ["near cataloged plumes,", "136 locations"],
        "table": "effects_148_overpasses",
        "condition": "catalog day",
    },
]


def table_s11():
    agreement = (
        read_results(REFERENCES, "agreement_beyond_chance")
        .set_index(["condition", "detector", "rule"])
        .kappa
    )
    header = [
        "images",
        "detector",
        "single (%)",
        "mean (%)",
        "change (points)",
        "95% interval (points)",
        "kappa, single",
        "kappa, mean",
    ]
    rows = []
    for sample in ROWS_S11:
        effects = read_results(REFERENCES, sample["table"])
        effects = effects[
            (effects.condition == sample["condition"]) & (effects.measure == "changed decisions")
        ]
        for label, detector in zip(sample["images"], ["MARS-S2L", "MBMP"]):
            chosen = effects[effects.detector == detector].set_index(["rule", "threshold_type"])
            change = chosen.loc[(CHANGE, "calibrated for the mean")]
            low, high = 100 * change.group_low, 100 * change.group_high
            single = chosen.loc[(SINGLE, "published 0.5 or calibrated single-reference threshold")]
            prespecified = detector == "MBMP" and sample["condition"].startswith("simulated")
            rows.append(
                [
                    label,
                    f"{detector} (a)" if prespecified else detector,
                    percent(single.estimate),
                    percent(chosen.loc[(MEAN, "calibrated for the mean")].estimate),
                    percent(change.estimate),
                    Cell(f"{rounded(low)}, {rounded(high)}", (low, high)),
                    number(agreement[sample["condition"], detector, SINGLE], 2),
                    number(agreement[sample["condition"], detector, MEAN], 2),
                ]
            )
    return header, rows


def result_text(estimate, low, high, unit="", sign=False):
    """For example "-9.5 points [-12.4, -6.7]"; all values are shares and are printed in points."""
    values = [100 * estimate, 100 * low, 100 * high]
    plus = "+" if sign and estimate > 0 else ""
    text = f"{plus}{rounded(values[0])}{unit} [{rounded(values[1])}, {rounded(values[2])}]"
    return Cell(text, tuple(values))


def sentence(template, *results):
    """Put several results into one cell."""
    stored = tuple(value for result in results for value in result.stored)
    return Cell(template.format(*[result.text for result in results]), stored)


def averaging_result(stored, sample, threshold_type, measure, **options):
    # The limits are those of the first analysis. A later recount with other random numbers
    # (columns recount_low and recount_high) gives slightly different limits.
    chosen = stored[(stored["sample"] == sample) & (stored.threshold_type == threshold_type)]
    row = chosen[chosen.measure == measure].squeeze()
    return result_text(row.estimate, row.low, row.high, **options)


def averaging_rows():
    stored = read_results(REFERENCES, "earlier_averaging_five_scores")
    noninferiority = (
        read_results(REFERENCES, "earlier_133_sites_hypotheses").set_index("hypothesis").loc["H1"]
    )
    releases = read_results("02_metered_releases", "earlier_summary")
    releases = releases[
        (releases.data_source == "2024-2025")
        & (releases.references == "earlier references only")
        & (releases.threshold_type == "calibrated threshold")
        & (releases.rate_class == "all below 1.3 t/h")
        & (releases.measure == "localized")
        & (releases.rule == MEAN)
        & releases.compared_with.notna()
    ].squeeze()
    cataloged = read_results("03_cataloged_overpasses", "hypotheses").iloc[0]
    lost = "changed decisions after losing two of five references"

    def result(sample, threshold_type, measure, **options):
        return averaging_result(stored, sample, threshold_type, measure, **options)

    return [
        [
            "Do fewer decisions change?",
            "209 sites, references of any date",
            sentence(
                "threshold 0.5: {}; calibrated threshold: {}",
                result("209 sites", "threshold 0.5", "changed decisions", unit=" points"),
                result("209 sites", "calibrated threshold", "changed decisions"),
            ),
        ],
        [
            "Are more plumes localized?",
            "same",
            sentence(
                "threshold 0.5: {}; calibrated: {}",
                result("209 sites", "threshold 0.5", "localized"),
                result("209 sites", "calibrated threshold", "localized"),
            ),
        ],
        [
            "Is a loss above 5 points excluded with earlier references only?",
            "133 other sites",
            sentence(
                "not shown: {}",
                result_text(
                    noninferiority.group_estimate,
                    noninferiority.group_low,
                    noninferiority.group_high,
                    sign=True,
                ),
            ),
        ],
        [
            "Are more plumes missed with every set?",
            "209 sites, 252 sets of five",
            sentence(
                "yes, at the calibrated threshold: {}",
                result(
                    "209 sites", "calibrated threshold", "never localized with any set", sign=True
                ),
            ),
        ],
        [
            "Does averaging protect against the loss of two of five references?",
            "133 sites",
            sentence(
                "threshold 0.5: {}; calibrated: not shown, {}",
                result("133 sites", "threshold 0.5", lost),
                result("133 sites", "calibrated threshold", lost),
            ),
        ],
        [
            "Does averaging help on metered releases?",
            Cell(
                f"{releases.overpasses} days, nearly all at one facility",
                (float(releases.overpasses),),
            ),
            # Printed as a loss, so the signs change and the limits trade places.
            sentence(
                "no: {}",
                result_text(
                    -releases.estimate,
                    -releases.high,
                    -releases.low,
                    unit=" points fewer localized",
                ),
            ),
        ],
        [
            "Does averaging change field responses?",
            "173 overpasses",
            sentence(
                "not shown: {} at threshold 0.5",
                result_text(cataloged.estimate, cataloged.group_low, cataloged.group_high),
            ),
        ],
    ]


def catalog_day_row():
    stored = read_results(REFERENCES, "catalog_day_minus_earlier_day")
    stored = stored[(stored.detector == "MARS-S2L") & (stored.measure == "localized")].set_index(
        "rule"
    )
    recount = read_results("03_cataloged_overpasses", "recount_by_subset")
    strong = recount[
        (recount.subset == "2 t/h and more") & (recount.quantity == "catalog day - earlier day")
    ].squeeze()

    def result(rule):
        row = stored.loc[rule]
        return result_text(row.estimate, row.group_low, row.group_high)

    return [
        "Is the response higher than on an earlier day?",
        "173 overpasses",
        sentence(
            "best reference: not resolved, {}; mean of five, calibrated: {}; "
            "difference between the rules not resolved, "
            "{}; best reference from 2 t/h (cut chosen afterwards): {}",
            result(SINGLE),
            result(MEAN),
            result(CHANGE),
            result_text(strong.estimate, strong.low, strong.high),
        ),
    ]


def insertion_step_row():
    stored = read_results(REFERENCES, "earlier_insertion_steps")
    stored = (
        stored[(stored.rate_kg_h == 1500) & (stored.rule == SINGLE)]
        .set_index("insertion")
        .localized
    )
    steps = ["10 m injection", "10 m response", "20 m averaging", "sensor-consistent"]
    return [
        "Which step matters?",
        "209 sites",
        sentence(
            "10 m injection {}%, 10 m response {}%, ideal 20 m pixel {}%, sensor-consistent {}%",
            *[percent(stored[step]) for step in steps],
        ),
    ]


def table_s13():
    header = ["question", "sample", "result with 95% interval"]
    rows = [section("MARS-S2L, averaging five scores instead of the best reference", 3)]
    rows += averaging_rows()
    rows += [section("Field overpasses, MARS-S2L", 3), catalog_day_row()]
    rows += [section("Insertion of the wide Gaussian plume at 1.5 t/h", 3), insertion_step_row()]
    rows += [
        section("Ideas that were tested and abandoned", 3),
        [
            "Can disagreement between references rank scenes for a second look?",
            "archived scenes",
            "no advantage over simple rules; all four main intervals include zero",
        ],
    ]
    return header, rows
