"""Training of stage 3: choice of the learning rate (N, seed 100, 40 000 examples each), then the nine runs in the order N, D10, C20 for seeds 101, 102, 103.
Continues after the last saved epoch when it is started again. The number of epochs of all nine runs is fixed from the time alone, after the first run and before any run is scored. No run is scored here; val.csv is scored only for the three trials of the learning rate.
Files: cache/stage3/runs/<run>/epoch_XX.ckpt (weights after every epoch), state.pt (weights and optimiser of the last epoch); results/stage3/train_log.jsonl, failures.jsonl, rate.csv, epochs.json
Run through launch.py, or: sh task10/run.sh -m task10.stage3.train [dry]"""
import fcntl
import json
import os
import time
from collections import Counter

import pandas as pd
import torch
from torch.utils.data import DataLoader

from marss2l.loss import DeltaXCH4Loss
from task10 import decide, finite
from task10.stage3 import common as c


def write(x, file):
    part = file.with_name(file.name + ".part"); torch.save(x, part); part.rename(file)


def fit(run, how, seed, rate, epochs):
    d = c.RUNS / run; d.mkdir(parents=True, exist_ok=True); steps = c.EPOCH // c.BATCH
    net = c.network(c.START); opt, done, same = torch.optim.Adam(net.parameters(), lr=rate), 0, dict(how=how, seed=seed, rate=rate, examples_per_epoch=c.EPOCH)
    if (d / "state.pt").exists():
        s = torch.load(d / "state.pt", map_location="cpu", weights_only=True); assert s["same"] == same, f"{run}: the saved state belongs to other settings"
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); done = s["epoch"]
    if done >= epochs: return
    print(run, "epochs", done + 1, "to", epochs, time.strftime("%d.%m %H:%M"), flush=True)
    loader = DataLoader(c.Examples(how, seed), batch_size=c.BATCH, sampler=range(done * c.EPOCH, epochs * c.EPOCH), num_workers=c.WORKERS, prefetch_factor=4, worker_init_fn=finite.worker)
    loss_of, t, total, kinds = DeltaXCH4Loss(weight_by_ch4=True, pos_weight=10.0, device=c.DEVICE), time.time(), 0., Counter(); net.train()
    for n, (x, y, w, k) in enumerate(loader, 1):
        loss = loss_of(target=y.to(c.DEVICE), pred=net({"y_context_ls0_0": x.to(c.DEVICE)}), ch4=w.to(c.DEVICE))
        finite.step(loss); loss.backward(); opt.step(); opt.zero_grad(); total += loss.item(); kinds.update(k.tolist())
        if n % steps: continue
        finite.step(loss, net); e = done + n // steps; cpu = {a: b.detach().cpu() for a, b in net.state_dict().items()}
        write(dict(model_state_dict=cpu, run=run, epoch=e), d / f"epoch_{e:02d}.ckpt"); write(dict(net=cpu, opt=opt.state_dict(), epoch=e, same=same), d / "state.pt")
        c.note("train_log.jsonl", run=run, **same, epoch=e, seconds=round(time.time() - t, 1), mean_loss=total / steps, **{c.KINDS[a]: b for a, b in sorted(kinds.items())})
        print(run, "epoch", e, round((time.time() - t) / 60, 1), "min", flush=True); t, total, kinds = time.time(), 0., Counter()


def failures(run):
    return sum(x["run"] == run for x in c.notes("failures.jsonl"))


def train(run, how, seed, rate, epochs):
    """Rule of the protocol: a value that is not finite repeats the run once with the same seed; the second time the run is left as failed. Anything else that stops the program is an interruption, and the run goes on from its last state."""
    while failures(run) < 2:
        try: fit(run, how, seed, rate, epochs); return True
        except (finite.NotFinite, FloatingPointError) as e:
            c.note("failures.jsonl", run=run, reason=str(e)[-500:]); (c.RUNS / run).rename(c.RUNS / f"{run}_failed{failures(run)}"); print(run, "NOT FINITE", failures(run), flush=True)
    return False


def choose():
    f = c.OUT / "rate.csv"
    if not f.exists():
        files = {}
        for r in c.RATES:
            assert train(f"rate_{r:g}", "N", c.RATE_SEED, r, 2), "a trial of the learning rate failed twice"
            files[f"{r:g}"] = c.RUNS / f"rate_{r:g}" / "epoch_02.ckpt"
        s = c.score_real("val", files, 48 if c.DRY else None); s.to_csv(c.OUT / "rate_scores.csv", index=False)
        ap = {r: decide.average_precision(g.plume, g.score) for r in c.RATES for g in [s[s.run == f"{r:g}"]]}; best = decide.choose_rate(ap)
        pd.DataFrame([dict(rate=r, images=len(s) // len(ap), average_precision=a, chosen=r == best) for r, a in ap.items()]).to_csv(f, index=False)
        if not c.DRY: print(pd.read_csv(f).to_string(index=False), flush=True)
    d = pd.read_csv(f); return float(d.rate[d.chosen].item())


def epochs_of_all(first):
    """Time rule. Spent: wall-clock hours from the start of the download to the end of the first run. Epoch: mean time of the epochs of the first run."""
    f = c.OUT / "epochs.json"
    if not f.exists():
        began = json.loads((c.TABLES / "clock.json").read_text())["stage3_started"]; t = [x["seconds"] / 3600 for x in c.notes("train_log.jsonl") if x["run"] == first]; assert t
        spent, hour = (time.time() - began) / 3600, sum(t) / len(t); e = decide.epochs(spent, hour, most=c.MOST); assert e >= 1, "no time is left for the other eight runs: STOP and write to the author"
        f.write_text(json.dumps(dict(epochs=e, spent_h=spent, epoch_h=hour, expected_end_of_training=time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + 8 * e * hour * 3600)), decided=time.strftime("%Y-%m-%dT%H:%M:%S%z")), indent=1)); print(f.read_text(), flush=True)
    return json.loads(f.read_text())["epochs"]


def main():
    lock = open(c.WORK / "train.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second copy stops here
    print("training program", os.getpid(), time.strftime("%d.%m %H:%M"), flush=True); rate, failed = choose(), []
    for n, (how, seed) in enumerate(c.NINE):
        run = c.name_of(how, seed); ok = train(run, how, seed, rate, c.MOST if n == 0 else epochs)
        if n == 0: assert ok, "the first run failed twice, so there is no time to calculate with: STOP and write to the author"; epochs = epochs_of_all(run)
        if not ok: failed.append(run)
    (c.OUT / "finished.json").write_text(json.dumps(dict(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), rate=rate, epochs=epochs, runs=[c.name_of(*x) for x in c.NINE], failed=failed), indent=1)); print("all nine runs are done; failed:", failed or "none", flush=True)


if __name__ == "__main__":
    c.start(); main()
