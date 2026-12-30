"""Downloads the files behind the absorption table and the instrument response.

Reads   the addresses below; every file is compared with the SHA-256 digest of the file that was
        used in the study
Writes  work/01_injection_pathways: hitran/, solar_spectrum/, standard_atmosphere/,
        spectral_response/, instrument_response/
Needed  by build_absorption_table.py and for every plume inserted with the instrument response

None of these files is part of this repository; the terms of each source apply.
  HITRAN2024 lines and partition sums     hitran.org, which asks users to cite the database
  TSIS-1 hybrid solar reference spectrum  LASP, University of Colorado (Coddington et al. 2021)
  U.S. Standard Atmosphere (AFGL, 1986)   public copy of the program libRadtran (GNU GPL)
  Spectral and spatial response           SentiWiki, copyright European Space Agency
"""
import hashlib
import io
import zipfile
from urllib.error import HTTPError
from urllib.parse import urlsplit

from insertion_controls.archive.download import fetch_url, write_file
from insertion_controls.paths import work

FOLDER = work("01_injection_pathways")

HITRAN_URL = "https://hitran.org"
HITRAN_ISOTOPOLOGUES = {
    "CH4": "32,33,34,35",
    "H2O": "1,2,3,4,5,6,129",
    "CO2": "7,8,9,10,11,12,13,14,15",
    "N2O": "21,22,23,24,25",
}
# <gas>_<lowest>_<highest wavenumber in cm-1>.par
LINE_LISTS = {
    "CH4_4200_5000.par":
        "392fda6d8cbb2809857bfdb7ad058a60389ca31cce756565d8bcd5ae2ad0e9aa",
    "CH4_5800_6600.par":
        "27b7f72f97d7bac6c2a689f8738af94459142435bf094867fc13a08f86c695ae",
    "H2O_4200_5000.par":
        "22d5b37a072f11b6313d5cb2f03c70c314c2e3345932afb0a48b3fe1a79a67dd",
    "H2O_5800_6600.par":
        "f29d2a45f84649b18069e262a6da3fdf45807959ec11a0cceaf8935c668b842d",
    "CO2_4200_5000.par":
        "904567cb29937cdd728e4bcb3145d51f48690b7eff73fa03d98fb613fec46744",
    "CO2_5800_6600.par":
        "5f3abac732801a233c48899e529a2a2649f4bb0765acbe0582cc84181e702525",
    "N2O_4200_5000.par":
        "a813f02d7c67ab2cb841194c316bd5457aecd96a6cc809e7a571585eba522579",
    "N2O_5800_6600.par":
        "c4cc08a5708e12ff02bfea6032ec00a040b6e97c05fb7ed734a38da779356279",
}
# Global number of the isotopologue in HITRAN -> digest of its file q<number>.txt
PARTITION_SUMS = {
    32: "114694a9c8f5faa79880bb016eff165dabe020b1d96f089d6ef585ca4fb9bc76",
    33: "cfb5aefa40cf49345aa773e355eb8fcfafc6c28c968168d049daa3f52a2d50a5",
    34: "541cf1e8dc6b7a14c5efea5d8eb3d0aacd2e51145f226c9d3f083352fe439ba2",
    1: "3d6812b28d411597564006e8c51dd3e3b0bf4f5a47c8c055d1ed25cbff9375a2",
    2: "08efeff76e4b1d8adab23f1c6a38331aeb3462d6cac806383dbd42979a7383d5",
    3: "99c9f4d901ca95a5510fd5f21e3b4e294d14aeabe51dcb6c4bd9f4991234c9ad",
    4: "1de5c3a00b51323f6d101dc70c92543be5e205a2a08991b051c7e8e4225d7a04",
    5: "14c3947f11224894a1155027555e79a3e491e24e95d3641da25351cee1d0ba7d",
    6: "6b395529aa081598de1ec582b1f4bfd259aab5d2027e82912ea14c3deae90444",
    129: "e1a8849f275ee060581749b76abbd84c0b6709fb7e84d9f67f83fc733fc06fb7",
    7: "ad1c625eea7377331b829fcf51e1aa68dfa4a84f0c7c8f7b324b516535c0d480",
    8: "eb3ea36542f22e24ce2acc84e7d16f5efb02104d12046f82e49651d529ffed4d",
    9: "5df8544e44060891173a2869da1ebdd2486201e21491c2a8b67a7f75aae3080b",
    10: "7f574c6efa3193f542189d3117731c72f5abd82e364e653542d2afac4691e40c",
    11: "016bb0a3b559a3f58b5332e43d9ffd70d63b42f80e41034ebe83110c8b01d84c",
    12: "7f4e1feb88d25d26a2bab4919698ab22546bdc700f5cee9367b3679ffe7c2787",
    13: "3d547c39cf2b6612c3bd53be01df640e0e7b77644b58d8ac41dd042a0fdca1be",
    14: "5aaf3063bb88043ac456b840892df85da7dfb78771ec393f3d50507d5e626ca9",
    15: "72a1f6c17aa837f75480e41cdee1fd7903768a3bb4d5b1c8cb808f1f9e7aa3d4",
    21: "9afea5328b9639ebd9b7876953cb14c5bef3022de0d623a14470416faf78b1c8",
    22: "3267f62650f1861bbde625c1ecb56249c1785d1a08d3927d8d015205f7552287",
    23: "9c75047a296eca59a5060776d96f5c44993a64744ac207e651f4db86869358df",
    24: "c5a669535f0fbb967e8f3f5913acf99a639309ec0891d0252fb095b91f8ab06c",
    25: "84b0d7e5ecd3c541a2fd7ad3eb07065206ffe726656062d7c98ad9aa46a9397e",
}

SOLAR_URL = "https://lasp.colorado.edu/lisird/latis/dap/tsis1_hsrs_p025nm.csv"
# The name ends with the shortest and longest wavelength in nm.
SOLAR_SPECTRA = {
    "tsis1_hsrs_p025nm_1500_1720.csv":
        "a97ad1a35614fa45e3ce6fa6a7cc64e3512b07807a77cbb573d7681ef7fcef67",
    "tsis1_hsrs_p025nm_2050_2350.csv":
        "7a3298a20f143bae60798aa05cd64a343383bbf168e8a7ba7d9ffa9e0fbea47b",
}

ATMOSPHERE_URL = "https://raw.githubusercontent.com/ns-bak/libradtran/main/data/atmmod"
ATMOSPHERE_FILES = {
    "afglus.dat":
        "dab26290ed81c762ed0c607e5dc2d53393c1462a0c3a528bc5e3f5935191cfb5",
    "afglus_ch4_vmr.dat":
        "97d5a5d553dad7e92bf4696f263f7a958f7c0a2778cd00e439b3555c89a1627f",
    "afglus_n2o_vmr.dat":
        "332f8dee00dfe8d714a883b5303b231e4b893b3d851915b22d008f88b456ac5d",
}

ESA_URL = "https://sentiwiki.copernicus.eu/__attachments"
SPECTRAL_RESPONSE = {
    "name": "sentinel-2-spectral-response-functions-v5.xlsx",
    "attachment": "a_ad595cc9fa0018a4e9eb28e1e234124a751149b5933b0b8b1f6b80612eaab586",
    "sha256": "42be3ebd8bfcbde11c37caeb2e2fdda65fefa8d2b6f8329559b7806d02cdc9e2",
}
SPATIAL_RESPONSE = {
    "S2A": {
        "attachment": "a_5d1d206d9a40f649af3d757911e281c32fe4dfbb3cc324dac4090283efd7bd98",
        "sha256": "46859646cbdc1131ef54e85ab8d1b880660121f55fca38c7e69893aed43ee1c1",
    },
    "S2B": {
        "attachment": "a_daff9ee363bc255ee7ea2c0c199d5d2c9e2167ed96d6c598e805072735b9366b",
        "sha256": "c329c63ccff37387a32489070e1ce3cdea92240e3527afebbd44dd831c5a6568",
    },
    "S2C": {
        "attachment": "a_4b3ec8cd2059c485f640d94e0e35569a786aacb7d0ab86f25b06ccad0c0aefda",
        "sha256": "4bbdc6deb688323c1dff24b6d30361cca882aedfa06b1b7ae4f3e938c44232fe",
    },
}


# ---------------------------------------------------------------- what to download
def list_of_files():
    """One entry per download: path below FOLDER, address and digest."""
    return [*hitran_files(), *solar_files(), *atmosphere_files(), *esa_files()]


def hitran_files():
    for name, digest in LINE_LISTS.items():
        gas, lowest, highest = name.removesuffix(".par").split("_")
        query = f"iso_ids_list={HITRAN_ISOTOPOLOGUES[gas]}&numin={lowest}&numax={highest}"
        yield {"path": f"hitran/{name}", "url": f"{HITRAN_URL}/lbl/api?{query}",
               "sha256": digest}
    for number, digest in PARTITION_SUMS.items():
        yield {"path": f"hitran/q{number}.txt", "url": f"{HITRAN_URL}/data/Q/q{number}.txt",
               "sha256": digest}


def solar_files():
    for name, digest in SOLAR_SPECTRA.items():
        shortest, longest = name.removesuffix(".csv").split("_")[-2:]
        # %3E and %3C stand for > and <.
        query = f"&wavelength%3E={shortest}&wavelength%3C{longest}"
        yield {"path": f"solar_spectrum/{name}", "url": f"{SOLAR_URL}?{query}",
               "sha256": digest}


def atmosphere_files():
    for name, digest in ATMOSPHERE_FILES.items():
        yield {"path": f"standard_atmosphere/{name}", "url": f"{ATMOSPHERE_URL}/{name}",
               "sha256": digest}


def esa_files():
    name, attachment = SPECTRAL_RESPONSE["name"], SPECTRAL_RESPONSE["attachment"]
    yield {"path": f"spectral_response/{name}", "url": f"{ESA_URL}/{attachment}/{name}",
           "sha256": SPECTRAL_RESPONSE["sha256"]}
    for satellite, archive in SPATIAL_RESPONSE.items():
        name = f"{satellite}_PSF.zip"
        yield {"path": f"instrument_response/{name}",
               "url": f"{ESA_URL}/{archive['attachment']}/{name}",
               "sha256": archive["sha256"]}


# ---------------------------------------------------------------- download
def problem_with(file, silent_servers):
    """Makes sure that the file is there and is the one used in the study. None if all is well.

    silent_servers: servers that did not answer; they are not asked again for every file.
    """
    path = FOLDER / file["path"]
    server = urlsplit(file["url"]).netloc
    if path.exists():
        content = path.read_bytes()
    elif server in silent_servers:
        return f"no download ({server} did not answer)"
    else:
        try:
            content = fetch_url(file["url"], timeout=60)
        except HTTPError as error:
            return f"no download ({error})"
        except OSError as error:
            silent_servers.add(server)
            return f"no download ({error})"
    if hashlib.sha256(content).hexdigest() != file["sha256"]:
        return "differs from the file used in the study; the source may have been updated"
    if not path.exists():
        write_file(path, content)
    if path.suffix == ".zip":
        unpack_swir_tables(path, content)
    return None


def unpack_swir_tables(path, content):
    """Tables of B11 and B12 of one satellite, for example into instrument_response/S2A/."""
    folder = path.parent / path.name.removesuffix("_PSF.zip")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for name in archive.namelist():
            if name.endswith(("B11.csv", "B12.csv")):
                write_file(folder / name.split("/")[-1], archive.read(name))


def main():
    problems, silent_servers = [], set()
    for file in list_of_files():
        problem = problem_with(file, silent_servers)
        print(file["path"], "ok" if problem is None else problem)
        if problem is not None:
            problems.append(file)

    if problems:
        print(f"\nPlease fetch these files by hand and save them below {FOLDER}:")
        for file in problems:
            print(f"  {file['path']}\n    from {file['url']}\n    SHA-256 {file['sha256']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

