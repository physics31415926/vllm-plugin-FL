"""CPU-only tests; no model weights, GPU or networking required."""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "infergen_serving_entry", HERE / "serve.py"
)
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.lock = {
            "files": {
                "config.json": {
                    "size": 2,
                    "git_blob_sha1": hashlib.sha1(b"blob 2\0{}").hexdigest(),
                },
                "test.safetensors": {
                    "size": 3,
                    "sha256": hashlib.sha256(b"abc").hexdigest(),
                },
            }
        }
        (self.root / "config.json").write_bytes(b"{}")
        (self.root / "test.safetensors").write_bytes(b"abc")

    def test_valid(self):
        serve.verify(self.root, self.lock)

    def test_corrupt_same_size(self):
        for name in self.lock["files"]:
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(b"!" * len(original))
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    serve.verify(self.root, self.lock)
                path.write_bytes(original)

    def test_missing(self):
        (self.root / "test.safetensors").unlink()
        with self.assertRaises(FileNotFoundError):
            serve.verify(self.root, self.lock)

    def test_sidecar(self):
        (self.root / "adapter_config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "unexpected checkpoint entries"):
            serve.verify(self.root, self.lock)

    def test_no_cli_override(self):
        with (
            patch.object(sys, "argv", ["serve.py", "--hf-overrides", "{}"]),
            patch.object(serve.os, "execvp") as execute,
        ):
            with self.assertRaisesRegex(SystemExit, "accepts no launch arguments"):
                serve.main()
            execute.assert_not_called()

    def test_failed_preflight_never_executes(self):
        with (
            patch.object(sys, "argv", ["serve.py"]),
            patch.object(serve, "verify", side_effect=ValueError("bad weight")),
            patch.object(serve.os, "execvp") as execute,
        ):
            with self.assertRaisesRegex(
                SystemExit, "Model preflight failed: bad weight"
            ):
                serve.main()
            execute.assert_not_called()

    def test_snapshot_inventory(self):
        lock = json.loads((HERE / "model-lock.json").read_text())
        self.assertEqual(lock["revision"], "060a32668a2363f99451509bac436c103e7c5268")
        entries = lock["files"]
        shards = {f"model-{i:05d}-of-00006.safetensors" for i in range(6)}
        self.assertEqual(
            set(entries),
            shards
            | {
                "chat_template.jinja",
                "config.json",
                "generation_config.json",
                "model.safetensors.index.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            },
        )
        self.assertEqual(sum(entries[n]["size"] for n in shards), 30006764160)
        for name in shards:
            self.assertRegex(entries[name]["sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
