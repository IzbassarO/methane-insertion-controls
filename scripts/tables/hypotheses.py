"""Tables S6 and S14: prespecified and registered hypotheses with their outcomes."""

import pandas as pd

from tables.layout import Cell, percent, percent_interval, read_results, section

REFERENCES = "09_reference_replacement"
HEADER_S6 = ["hypothesis", "estimate", "95% interval", "p (Holm)", "confirmed"]

INJECTION_HYPOTHESES = {
    "H1": "10 m injection - sensor-consistent > 10 points (primary)",
    "S1": "10 m injection - 10 m response > 0",
    "S2": "10 m injection - 20 m averaging > 0",
    "S3": "effect of the response - effect of 20 m sampling > 0",
    "S4": "primary contrast with MicroHH fields > 0",
    "S5": "primary contrast > 0 for all absorption scenarios (weakest: ×1.2)",
}
MBMP_HYPOTHESES = {
    "H1": "averaging lowers the share of changed decisions, calibrated",
    "H2": "averaging lowers localized detections, common threshold",
    "H3": "averaging raises plumes missed with every three of five references, common threshold",
    "H4": "10 m injection finds more plumes than sensor-consistent",
}
HYPOTHESES_133_SITES = {
    "H1": "change of detections by averaging > -5 points, calibrated",
    "H2": "averaging lowers localized detections at threshold 0.5",
    "H3": "averaging raises plumes missed with every three of five references at 0.5",
    "H4": "10 m injection exceeds sensor-consistent by > 10 points (a)",
}
CATALOGED_HYPOTHESES = [
    "averaging lowers localized responses at 0.5",
    "response below the midpoint of the two injection predictions (b)",
]
TESTS_209_SITES = {
    (
        "threshold 0.5",
        "changed decisions",
    ): "averaging changes the share of changed decisions at 0.5",
    ("threshold 0.5", "localized"): "averaging changes localized detections at 0.5",
    (
        "calibrated threshold",
        "changed decisions",
    ): "averaging changes the share of changed decisions, calibrated",
    ("calibrated threshold", "localized"): "averaging changes localized detections, calibrated",
}

OTHER_SITES_HYPOTHESES = [
    ("H1: incompatible - compatible texture, published network", ">50"),
    ("H2: 10 m - sensor-consistent injection, published network", ">10"),
    ("H3: incompatible texture - nothing added, version without simulated plumes", "<10"),
]
TRAINING_HYPOTHESES = [
    ("H4: incompatible texture, 10 m insertion - 20 m-grid insertion in training", ">30"),
    ("H5: real plumes found, 20 m-grid insertion - 10 m insertion", ">-5"),
    ("H6: real plumes found, 20 m-grid insertion - no insertion", ">0"),
]


def yes_or_no(confirmed):
    return "yes" if confirmed else "no"


def p_value_s6(p):
    if p < 0.0001:
        return Cell("<0.0001", (p,))
    return Cell(f"{p:.4f}" if p < 0.01 else f"{p:.3f}", (p,))


def p_value_s14(p):
    return Cell(f"{p:.5f}" if p < 0.001 else f"{p:.3f}", (p,))


def hypothesis_row(label, estimate, low, high, p_holm, confirmed):
    return [
        label,
        percent(estimate),
        percent_interval(low, high),
        p_value_s6(p_holm),
        yes_or_no(confirmed),
    ]


def holm_adjusted(p_values):
    """Holm-adjusted p values of one family, in the order of the input."""
    adjusted, largest = {}, 0
    for position, (name, p) in enumerate(p_values.sort_values().items()):
        largest = max(largest, min(1, p * (len(p_values) - position)))
        adjusted[name] = largest
    return adjusted


def injection_rows():
    stored = read_results("01_injection_pathways", "hypotheses").set_index("hypothesis")
    rows = []
    for name, label in INJECTION_HYPOTHESES.items():
        row = stored.loc[name]
        rows.append(
            hypothesis_row(label, row.estimate, row.low, row.high, row.p_holm, row.confirmed)
        )
    return rows


def mbmp_rows():
    tables = [
        read_results(REFERENCES, "hypotheses_209_sites"),
        read_results(REFERENCES, "hypotheses_133_sites"),
    ]
    stored = pd.concat(tables).query("detector == 'MBMP'").set_index("hypothesis")
    adjusted = holm_adjusted(stored.p_one_sided)
    rows = []
    for name, label in MBMP_HYPOTHESES.items():
        row = stored.loc[name]
        confirmed = adjusted[name] < 0.025
        rows.append(
            hypothesis_row(
                label, row.estimate, row.group_low, row.group_high, adjusted[name], confirmed
            )
        )
    return rows


def rows_133_sites():
    stored = read_results(REFERENCES, "earlier_133_sites_hypotheses").set_index("hypothesis")
    rows = []
    for name, label in HYPOTHESES_133_SITES.items():
        row = stored.loc[name]
        rows.append(
            hypothesis_row(
                label, row.estimate, row.group_low, row.group_high, row.p_holm, row.confirmed
            )
        )
    return rows


def cataloged_rows():
    stored = read_results("03_cataloged_overpasses", "hypotheses")
    rows = []
    for label, (_, row) in zip(CATALOGED_HYPOTHESES, stored.iterrows(), strict=True):
        rows.append(
            hypothesis_row(
                label, row.estimate, row.group_low, row.group_high, row.p_holm, row.confirmed
            )
        )
    return rows


def rows_209_sites():
    stored = read_results(REFERENCES, "earlier_209_sites_test").set_index(
        ["threshold_type", "measure"]
    )
    rows = []
    for key, label in TESTS_209_SITES.items():
        row = stored.loc[key]
        rows.append(
            hypothesis_row(label, row.estimate, row.low, row.high, row.p_holm, row.p_holm < 0.05)
        )
    return rows


def table_s6():
    first_experiment = "MARS-S2L, first experiment with Gaussian plumes at 209 sites, two-sided"
    rows = [section("Injection experiment, 1.5 t/h", 5)] + injection_rows()
    rows += [section("MBMP detector, simulated plumes", 5)] + mbmp_rows()
    rows += [
        section("MARS-S2L, earlier experiment with Gaussian plumes at 133 sites", 5)
    ] + rows_133_sites()
    rows += [section("MARS-S2L, field overpasses", 5)] + cataloged_rows()
    rows += [section(first_experiment, 5)] + rows_209_sites()
    return HEADER_S6, rows


def registered_rows(stored, labels):
    rows = []
    for (label, margin), (_, row) in zip(labels, stored.iterrows(), strict=True):
        rows.append(
            [
                label,
                margin,
                percent(row.estimate),
                percent_interval(row.low, row.high),
                p_value_s14(row.p_holm),
                yes_or_no(row.confirmed),
            ]
        )
    return rows


def table_s14():
    header = ["hypothesis", "margin", "estimate", "95% interval", "p (Holm)", "confirmed"]
    rows = [section("Texture at other sites, 302 images", 6)]
    rows += registered_rows(read_results("06_other_sites", "hypotheses"), OTHER_SITES_HYPOTHESES)
    rows += [section("Training experiment, mean of three seeds", 6)]
    rows += registered_rows(read_results("08_training", "hypotheses"), TRAINING_HYPOTHESES)
    return header, rows
