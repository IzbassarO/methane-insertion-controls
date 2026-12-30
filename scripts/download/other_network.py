"""Downloads CH4UNet, a methane detector of another group (F. Martin-Monier, CC BY 4.0, 0.12 GB).

Source  https://huggingface.co/fmartinmonier/methane-plume-detector, revision 2c0fc6cb4af3
Writes  work/10_other_network/ch4unet: model.pth (weights) and ch4_unet.py (the network as code)
Needed  by experiments/10_other_network/score.py, which imports ch4_unet.py (Section S9.6)
"""
from insertion_controls.archive.download import download_checked
from insertion_controls.paths import work

REVISION = "2c0fc6cb4af3b73b4b9857ae870fc546bbbf0469"
SOURCE = f"https://huggingface.co/fmartinmonier/methane-plume-detector/resolve/{REVISION}"
FILES = {  # name: SHA-256 digest
    "model.pth": "86a01ddb196f1f95ebdba4495b28acca9527b03a55ceb7509fc36136a451010e",
    "ch4_unet.py": "2b835fbd6a3ef4df3d485aaf811954761c4e74273d441cf81873c0ce49c47986",
}


def main():
    folder = work("10_other_network") / "ch4unet"
    for name, sha256 in FILES.items():
        print(download_checked(f"{SOURCE}/{name}", folder / name, sha256))


if __name__ == "__main__":
    main()
