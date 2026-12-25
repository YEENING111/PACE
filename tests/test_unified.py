"""Packaging and routing checks that need neither a GPU nor a simulator."""
import contextlib
import io
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from vjepa_navsim import cli, weights
from vjepa_navsim.v2 import verify
from vjepa_navsim.v2.batches import batches
from vjepa_navsim.v2.select import load_candidates


class PackageTests(unittest.TestCase):
    def test_manifest_and_references(self):
        self.assertEqual(set(weights.manifest()), set().union(*weights.FILES.values()))
        self.assertEqual(set.intersection(*map(set, weights.FILES.values())), {weights.VAE})
        ref = json.loads(Path(verify.__file__).with_name("reference.json").read_text())
        self.assertEqual(set(ref), {"causal"})
        self.assertEqual(ref["causal"]["n"], 12146)
        self.assertAlmostEqual(ref["causal"]["EC"], 87.22112, places=5)
        self.assertAlmostEqual(ref["causal"]["EPDMS_corrected"], 91.80847, places=5)

    def test_local_manifest_cannot_override_installed_digests(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / weights.VAE).write_bytes(b"")
            (root / "manifest.json").write_text(json.dumps({weights.VAE: hashlib.sha256(b"").hexdigest()}))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                weights.verify_file(root, weights.VAE)

    def test_cli_routes_versioned_commands(self):
        for arguments, expected in [
            (["v1", "prepare"], "--records"), (["v1", "verify"], "--model"),
            (["v2", "select"], "--proposals"), (["v2", "prepare"], "--tokens"),
            (["v2", "verify"], "predictions"),
            (["v2", "evaluate"], "--metric-index"), (["weights"], "--weights"),
        ]:
            argv = ["pace", *arguments, "--help"]
            with self.subTest(command=arguments), patch.object(sys, "argv", argv):
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream), self.assertRaises(SystemExit) as done:
                    cli.main()
                self.assertEqual(done.exception.code, 0)
                self.assertIn(expected, stream.getvalue())
                if arguments in (["v2", "select"], ["v2", "verify"]):
                    self.assertNotIn("mode", stream.getvalue())
                self.assertIs(sys.argv, argv)

    def test_v2_reference_shards(self):
        shards = list(batches(12146))
        self.assertEqual(len(shards), 508)
        self.assertEqual(shards[0][2], 20261221004)
        self.assertEqual(shards[-1][2], 20261221511)
        np.testing.assert_array_equal(shards[0][1], np.arange(0, 96, 4))
        np.testing.assert_array_equal(np.sort(np.concatenate([s[1] for s in shards])), np.arange(12146))

    def test_v2_candidate_order_and_seed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokens = np.array(list("abcde"))
            for j, ids, seed in batches(len(tokens)):
                np.savez(root / f"{j:04d}.npz", tokens=tokens[ids], ids=ids, seed=seed,
                         xy=np.zeros((len(ids), 256, 8, 2)), logits=np.zeros((len(ids), 256, 8)),
                         utility=np.broadcast_to(ids[:, None], (len(ids), 256)))
            np.testing.assert_array_equal(load_candidates(root, tokens)[2][:, 0], np.arange(5))
            np.savez(root / "0000.npz", tokens=tokens[::4], ids=np.array([0, 4]), seed=1)
            with self.assertRaisesRegex(ValueError, "Seed"):
                load_candidates(root, tokens)
