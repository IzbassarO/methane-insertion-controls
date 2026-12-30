"""Rebuild the tables of the Supporting Information from the stored result tables.

Reads data/image_lists/ and data/results/. Writes work/tables/Table_S1.csv to Table_S20.csv with
the rows, columns and rounding of the printed tables. Not here: Table 1 (overview of the
experiments), Table S18 (training settings) and Table S21 (software), which contain settings and no
results.

Run: python scripts/make_tables.py
"""

from insertion_controls.paths import WORK
from tables import hypotheses, injection, networks, overpasses, references, samples, training
from tables.layout import write_table

TABLES = {
    "Table S1": samples.table_s1,
    "Table S2": samples.table_s2,
    "Table S3": samples.table_s3,
    "Table S4": injection.table_s4,
    "Table S5": injection.table_s5,
    "Table S6": hypotheses.table_s6,
    "Table S7": injection.table_s7,
    "Table S8": overpasses.table_s8,
    "Table S9": injection.table_s9,
    "Table S10": networks.table_s10,
    "Table S11": references.table_s11,
    "Table S12": overpasses.table_s12,
    "Table S13": references.table_s13,
    "Table S14": hypotheses.table_s14,
    "Table S15": networks.table_s15,
    "Table S16": networks.table_s16,
    "Table S17": overpasses.table_s17,
    "Table S19": training.table_s19,
    "Table S20": training.table_s20,
}


def main():
    for name, build in TABLES.items():
        header, rows = build()
        path = WORK / "tables" / f"{name.replace(' ', '_')}.csv"
        write_table(path, header, rows)
        print(f"{path}  {len(rows)} rows")


if __name__ == "__main__":
    main()
