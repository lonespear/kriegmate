Rung 5 method check, commit 2eccc26, written in two invocations because a worker restart stopped the first one after the recovery step:

  python scripts/rung5_calibrate.py --steps recovery truth --jobs 4 --out-dir runs/rung5/method   (recovery.json, 02:27 UTC)
  python scripts/rung5_calibrate.py --steps truth --jobs 4 --out-dir runs/rung5/method            (truth_check.json, manifest.json, 03:01 UTC)

log.txt holds both runs. The recovery step's output is identical to an earlier full run at commit 8a91133 (same code for these steps), and so is the truth check (3/100, mean I^2 0.93).
