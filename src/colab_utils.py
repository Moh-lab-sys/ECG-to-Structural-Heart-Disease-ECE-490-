"""Helpers for running the experiments in Google Colab, so the notebook cells stay short.

- Results are written on the Colab machine (OUT) and copied to Google Drive
  (OUT_DRIVE) after every step, so a disconnect never loses finished work.
- restore_results() copies earlier results back from Drive on a new machine;
  finished models are then skipped instead of retrained.
- step() runs one piece of work, retries it once if it fails, then moves on,
  so one failure does not stop a long run.
- prepare_data() rebuilds the EchoNext files from the 49 zip pieces on Drive
  (about 15-20 minutes) when the machine does not have them yet.
"""

import datetime
import glob
import os
import shutil
import subprocess
import time
import traceback

DRIVE = "/content/drive/MyDrive/echonext"
DATA_DIR = "/content/echonext"
OUT_DRIVE = "/content/drive/MyDrive/echonext_results"
OUT = "/content/results"
ZIP_SIZE = 6_486_764_057

done, failed, _synced = [], [], {}


def log(msg):
    """Print a time-stamped line and add it to the run log on Drive."""
    line = f"[{datetime.datetime.now():%H:%M}] {msg}"
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "run_log.txt"), "a") as f:
        f.write(line + "\n")


def sh(cmd):
    """Run a shell command; raise with its error message if it fails."""
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cmd[:80]} failed: {r.stderr[-500:]}")
    return r.stdout


def restore_results():
    """Copy results already on Drive to this machine (only files it does not have)."""
    os.makedirs(OUT, exist_ok=True)
    n = 0
    for src in glob.glob(f"{OUT_DRIVE}/**/*", recursive=True):
        dst = os.path.join(OUT, os.path.relpath(src, OUT_DRIVE))
        if os.path.isfile(src) and not src.endswith(".tmp") and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            _synced[dst] = (os.path.getsize(dst), os.path.getmtime(dst))
            n += 1
    print(f"{n} result files brought back from Drive")


def sync():
    """Copy new or changed result files to Drive. Never stops the run."""
    for _ in range(3):
        try:
            for root, _, files in os.walk(OUT):
                for f in files:
                    src = os.path.join(root, f)
                    dst = os.path.join(OUT_DRIVE, os.path.relpath(src, OUT))
                    stamp = (os.path.getsize(src), os.path.getmtime(src))
                    if _synced.get(src) == stamp and os.path.exists(dst):
                        continue
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copyfile(src, dst + ".tmp")
                    os.replace(dst + ".tmp", dst)
                    _synced[src] = stamp
            return
        except Exception as e:
            log(f"copy to Drive failed ({e}); trying again in 1 min")
            time.sleep(60)
            try:
                os.listdir(OUT_DRIVE)
            except Exception:  # the Drive connection itself is broken: reconnect it
                try:
                    from google.colab import drive
                    drive.mount("/content/drive", force_remount=True)
                except Exception:
                    pass
    log("copy to Drive failed 3 times; results are still on this machine, will try again after the next step")


def step(name, fn, retries=1):
    """Run fn(attempt); on an error retry once, then record the failure and carry on."""
    for attempt in range(retries + 1):
        try:
            t = time.time()
            log(f"START {name}" + (f" (retry {attempt})" if attempt else ""))
            result = fn(attempt)
            log(f"DONE {name} in {(time.time() - t) / 60:.1f} min")
            done.append(name)
            sync()
            return result
        except Exception:
            log(f"ERROR in {name}:\n{traceback.format_exc()}")
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
    failed.append(name)
    sync()
    return None


def prepare_data():
    """EchoNext metadata and float16 waveforms on this machine, rebuilt from Drive if missing."""
    need = [f"{DATA_DIR}/EchoNext_{s}_waveforms_f16.npy" for s in ("val", "test", "train")]
    if not all(map(os.path.exists, need)) or not glob.glob(f"{DATA_DIR}/*.csv"):
        os.makedirs(DATA_DIR, exist_ok=True)
        log("data not on this machine: joining the 49 pieces and unzipping (about 15-20 min)")
        parts = sorted(glob.glob(f"{DRIVE}/zip_parts/part[0-9][0-9][0-9]"))
        assert len(parts) == 49, f"found {len(parts)} pieces, expected 49"
        sh(f"cat {DRIVE}/zip_parts/part[0-9][0-9][0-9] > /content/echonext-1.1.1.zip")
        assert os.path.getsize("/content/echonext-1.1.1.zip") == ZIP_SIZE
        sh(f'unzip -j -n /content/echonext-1.1.1.zip "*metadata_100k.csv" "*_train_waveforms.npy" '
           f'"*_val_waveforms.npy" "*_test_waveforms.npy" -d {DATA_DIR}')
        os.remove("/content/echonext-1.1.1.zip")
    from echonext import convert_waveforms
    for s in ("val", "test", "train"):
        convert_waveforms(DATA_DIR, s)


def train(data, name, seed, workers=(2, 0), **fit_kwargs):
    """Train one model configuration with one seed, unless its results are already saved."""
    from experiments import run_waveform

    if os.path.exists(os.path.join(OUT, f"{name}_seed{seed}.npz")):
        print(f"{name} seed {seed}: already done, skipping")
        return
    step(f"{name} seed {seed}",
         lambda a: run_waveform(data, name, seed, OUT, num_workers=workers[min(a, 1)], **fit_kwargs))


def finish():
    """Last sync, and a one-line report of what ran and what failed."""
    sync()
    log(f"FINISHED. Done: {len(done)} steps. Failed: {failed if failed else 'none'}")
