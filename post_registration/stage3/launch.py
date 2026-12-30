"""Starts or continues the training in a session of its own, so that it survives the terminal. After an interruption it is tried again, at most five times, and goes on from the last saved epoch. caffeinate keeps the Mac awake only as long as the training runs; no system setting is changed.
Run: sh task10/run.sh -m task10.stage3.launch     (the same command continues after a restart of the Mac)"""
import subprocess

from task10.stage1.images import ROOT

log = ROOT / "task10/cache/stage3/log_train.txt"
loop = "for i in 1 2 3 4 5; do sh task10/run.sh -m task10.stage3.train && exit 0; echo interrupted, attempt $i; sleep 60; done; exit 1"
p = subprocess.Popen(["/usr/bin/caffeinate", "-ims", "/bin/sh", "-c", loop], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
(ROOT / "task10/cache/stage3/launch.pid").write_text(str(p.pid)); print("started, process", p.pid, "| log:", log.relative_to(ROOT))
