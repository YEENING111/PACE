"""Compare local predictions and optional replay CSV to reference hashes."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

CHECKS = {
    "index": ("<i2", "9ce669c969a896d2bae81db558671cf7f9074ecde514dd7eb3c8ee1d83e3a0dc"),
    "xy": ("<f4", "99048b2af6911e41b25df8b0ba2ae252289f84d1703035fb19535ebd6543542c"),
    "logits": ("<f4", "644c7951bae20e36bb1f2590b7f0f7dbfc96471978cb73609b215fead1fec9d8"),
    "scores": ("<f8", "9b425bcb09358355066e8f0d4c004ac337856b8142ee9dc41e96c09852db37bf"),
    "subs": ("<f4", "942775d3f47bafc23988aee2a09674c20db2580cd12b5ba074f410d1355f6d15"),
}


DINO_CHECKS = {
    "index": ("<i2", "a029d05ec85218a8b8caaf4e40d80a9f02da60b78de5d7b197277cd769498b3e"),
    "xy": ("<f4", "1dbddcc17068d2b3cc31047c7e5198d54265393dd219853255e3b09df0f26389"),
    "logits": ("<f4", "034aa32acb0eaf8bf8c3c8f3f231c13619b5eda6284e9e83ac75d0d52ceb832e"),
    "scores": ("<f8", "cd25f48cebbde9efef9c9194ccaf5064f3a6c87891f79cbcc45f805a87748116"),
    "subs": ("<f4", "d83ba2ff6f98f1c793b1efda7ea97531f83f0d7f9dab820864d8c614d1506b98"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("vjepa", "dino"), default="vjepa")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--scores", type=Path)
    args = p.parse_args()
    with np.load(args.predictions, allow_pickle=False) as f:
        tokens = f["tokens"].astype(str)
        order = np.argsort(tokens)
        names = tokens[order].tolist()
        arrays = {k: f[k][order] for k in ("index", "xy", "logits")}
    print(f"Scenes {len(tokens)}")
    digest = hashlib.sha256("\n".join(names).encode("ascii")).hexdigest()
    if digest != "8d42fef68542f095d0e03894fdaf38babfdc89f3fd7cdc26080c3a6009cb4108":
        raise ValueError("Expected the complete NavTest token set")
    if args.scores:
        with args.scores.open(encoding="utf-8-sig", newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: r["token"])
        if [r["token"] for r in rows] != names:
            raise ValueError("Scored scene set differs from predicted scene set")
        y = np.array([float(row["pdms100"]) for row in rows])
        arrays.update(scores=y, subs=np.array([[float(row[k]) for k in ("NC", "DAC", "EP", "TTC", "COM")]
                                                for row in rows]))
        print(f"PDMS x 100 = {y.mean():.12f} | zeroes = {(y == 0).sum()}")
    checks = DINO_CHECKS if args.model == "dino" else CHECKS
    ok = True
    for key, array in arrays.items():
        dtype, expected = checks[key]
        digest = hashlib.sha256(array.astype(dtype).tobytes()).hexdigest()
        print(key, "MATCH" if digest == expected else "DIFFERENT", digest)
        ok &= digest == expected
    if not ok:
        raise SystemExit("Reference differs. Check input preparation, batch size, devices and dependencies.")
    print("All supplied arrays match the reference.")


if __name__ == "__main__":
    main()
