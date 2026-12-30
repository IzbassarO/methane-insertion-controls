"""Downloads the simulated methane plumes of three groups (about 5.3 GB).

MethaNet  large-eddy simulations, https://doi.org/10.5281/zenodo.22775616 (CC BY 4.0), 1.3 GB
MicroHH   simulations of four releases, https://doi.org/10.5281/zenodo.25259351 (CC BY 4.0), 0.9 GB
WRF-LES   https://doi.org/10.5281/zenodo.18161182 (CC BY 4.0), 3.1 GB. The files come from the data
          set MethaneSET on Hugging Face (tacofoundation/methaneset), which contains a copy. Its
          page names CC BY-NC-SA 4.0 for the whole set and CC BY 4.0 for this part.
Writes    work/plume_fields/
Needed    by experiments/01_injection_pathways/build_plume_fields.py (Table S3)
"""
from insertion_controls.archive.download import download_checked
from insertion_controls.paths import WORK

FOLDER = WORK / "plume_fields"
ZENODO = "https://zenodo.org/api/records"

# Zenodo publishes MD5 digests.
METHANET_FILES = {"LES_original_MethaNet.h5": "337c60ebdfbe0577c85f5acbcd9f4082"}
MICROHH_FILES = {
    "release_20240916_095900_57kgh.zip": "1300393ed551a5f2c23ac4dedaafa728",
    "release_20240918_094400_53kgh.zip": "425c8e131b641e66276418f3c5eb2cb6",
    "release_20240918_133000_290kgh.zip": "aae254d23678ab98d9338ea83c3b7681",
    "release_20240919_124400_80kgh.zip": "1f843ea9c198f7c6a3232c9b61d6c5ad",
}

METHANESET_REVISION = "4458669e4537d8bb1caef4320653ccd982edbf0a"
METHANESET = (
    "https://huggingface.co/datasets/tacofoundation/methaneset/resolve/"
    f"{METHANESET_REVISION}/methaneset-bank-les"
)
WRF_FILES = {  # path in the data set: SHA-256 digest
    "methaneset-bank-les.tacozip":
        "871b78fa403dba7378d302aa69a345603807f3124e100fb205f4055fbd103670",
    ".tacocat/level0.parquet": "29668dcade180414772b30de995ec16bde3a3b27746a3b4dc37ae5f7e2802188",
}


def download_from_zenodo(record, files, folder):
    for name, md5 in files.items():
        url = f"{ZENODO}/{record}/files/{name}/content"
        print(download_checked(url, FOLDER / folder / name, md5, "md5"), flush=True)


def download_from_methaneset():
    for path, sha256 in WRF_FILES.items():
        local = FOLDER / "wrf_les" / path.split("/")[-1]
        print(download_checked(f"{METHANESET}/{path}", local, sha256), flush=True)


def main():
    download_from_zenodo("22775616", METHANET_FILES, "methanet")
    download_from_zenodo("25259351", MICROHH_FILES, "microhh")
    download_from_methaneset()


if __name__ == "__main__":
    main()
