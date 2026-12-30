"""Item 5 of stage 1: how long one training step takes on this Mac. Times and memory only; the loss is never printed and no quality is computed.
Network, loss and optimiser of marss2l 0.2.14 (UnetOriginal, 16 input channels, window 192, BCE with weights, Adam). Data preparation is timed on the training images on disk:
reading, cloud mask, plain copy (N), multiplication on the 10 m bands (D10) and 20 m averaging + bilinear interpolation (C20) with one of the downloaded methane maps.
Run: sh task10/run.sh task10/stage1/speed.py [minutes]   (stops after 20 minutes at the latest)"""
import resource, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).parent))
from images import B11, B12, OUT, ROOT, find
from task7a import forward as fw

LIMIT = 60 * float(sys.argv[1] if len(sys.argv) > 1 else 20)
T0, DEV = time.time(), torch.device("mps")


def prepare(row, chmap, sim, how):
    """One training sample as the developers build it: image + reference + wind + cloud mask + mbmp, 16 x 192 x 192."""
    with rasterio.open(find(row.s2path)) as f:
        a = f.read().astype(float)
    if how != "N":
        ch = np.zeros((200, 200)); h = min(200, chmap.shape[0]); w = min(200, chmap.shape[1]); ch[:h, :w] = np.nan_to_num(chmap[:h, :w])
        t12, t11 = sim.transmittance_simulator.transmittance_B12_B11(row.satellite, row.vza, row.sza, deltach4=np.clip(ch, 0, sim.max_val_ch4_ppb))
        for b, t in ((B11, t11), (B12, t12)):
            t = np.asarray(t, float)
            if how == "D10":
                a[b] = np.round(a[b] * t)
            else:
                _, r, c, n = fw.recover(a[b][:200, :200])
                (q1, r1), (q2, r2) = fw.QR[r], fw.QR[c]
                keep = q1.T @ (1 - t) @ q2  # placeholder for the 2 x 2 average at the phase of the image; same cost
                a[b][:200, :200] = np.round(q1 @ (r1 @ n @ r2.T * (1 - 0 * keep)) @ q2.T)
    x = np.concatenate([a[:12] / 5000, np.ones((2, *a.shape[1:])) * .3, np.zeros((1, *a.shape[1:]))]).astype(np.float32)
    x = torch.tensor(np.concatenate([x[:1] * 0, x]))
    return x[:, 4:196, 4:196]


def main():
    from marss2l.loss import DeltaXCH4Loss
    from marss2l.mars_sentinel2.plumesimulation import PlumeSimulator
    from marss2l.models import UnetOriginal
    rows = []
    im = pd.read_csv(OUT / "train_images_300.csv")
    im = im.merge(pd.read_csv(ROOT / "data/raw/marss2l/validated_images_all.csv", low_memory=False)[["id_loc_image", "vza", "sza"]], on="id_loc_image"); im = im[[find(x) is not None for x in im.s2path]]
    maps = [f for f in map(find, pd.read_csv(OUT / "train_maps_300.csv").ch4path) if f is not None]
    if maps:
        with rasterio.open(maps[0]) as f:
            chmap = f.read(1)
    else:
        chmap = np.zeros((200, 200), np.float32)
    sim = PlumeSimulator()
    for how in ("N", "D10", "C20"):
        k, t = 0, time.time()
        for r in list(im.itertuples())[:60]:
            prepare(r, chmap, sim, how); k += 1
        rows.append(dict(what=f"data preparation {how}, one process", images=k, seconds_per_image=(time.time() - t) / k))
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    torch.manual_seed(0)
    for batch, steps in ((8, 40), (16, 250), (24, 40)):  # 32 was tried first: 17 GB of swap in use and no step finished within three minutes
        if time.time() - T0 > LIMIT * .8:
            break
        try:
            net = UnetOriginal(16, 1, batch_norm=True).to(DEV).train()
            opt = torch.optim.Adam(net.parameters(), lr=5e-4)
            loss = DeltaXCH4Loss(pos_weight=10.0, device=DEV)
            x, y = torch.rand(batch, 16, 192, 192, device=DEV), (torch.rand(batch, 192, 192, device=DEV) > .97).float()
            w = 1 + y * .5
            times = []
            for i in range(steps):
                t = time.time()
                opt.zero_grad(set_to_none=True)
                out = net({"y_context_ls0_0": x})
                l = (torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none", pos_weight=loss.bce_segmentation.pos_weight) * w).sum((1, 2)).mean()
                l.backward(); opt.step(); torch.mps.synchronize()
                times.append(time.time() - t)
                if time.time() - T0 > LIMIT: break
            s = float(np.median(times[4:]))
            rows.append(dict(what="training step", images=batch, seconds_per_image=s / batch, seconds_per_step=s, last_steps=float(np.median(times[-20:])), mps_gb=torch.mps.driver_allocated_memory() / 1e9, steps_timed=len(times)))
            del net, opt, x, y, out, l; torch.mps.empty_cache()
        except RuntimeError as e:
            rows.append(dict(what="training step", images=batch, error=str(e)[:80])); torch.mps.empty_cache()
        print(rows[-1], flush=True)
    d = pd.DataFrame(rows); d["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    d.round(4).to_csv(OUT / "speed.csv", index=False); print(d.round(4).to_string(index=False)); print("total", round(time.time() - T0), "s")


if __name__ == "__main__":
    main()
