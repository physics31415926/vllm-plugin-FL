"""CPU contract tests only: fake responses are never used as H20 evidence."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "validation"
sys.path.insert(0, str(ROOT))
import http_golden as g
import worker_proof as w


def capture():
    from io import BytesIO

    def answer(req, timeout):
        data = json.loads(req.data) if req.data else {}
        if req.full_url.endswith("/models"):
            obj = {"data": [{"id": "minicpm5"}]}
        elif req.full_url.endswith("/chat/completions"):
            obj = {
                "prompt_token_ids": [3, 4],
                "choices": [{"message": {"role": "assistant"}, "token_ids": [7]}],
            }
        else:
            obj = {
                "choices": [
                    {
                        "prompt_token_ids": data["prompt"],
                        "token_ids": [9] * 12,
                        "text": "test",
                        "finish_reason": "length",
                    }
                ],
                "usage": {},
            }
        return BytesIO(json.dumps(obj).encode())

    with patch.object(g.urllib.request, "urlopen", side_effect=answer):
        return g.run("http://unused")


class GoldenTests(unittest.TestCase):
    def test_default_cli_fails_on_reuse_drift_after_writing(self):
        data = capture()
        data["reuse"]["ids"][4] = 11
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(g, "run", return_value=data),
        ):
            out = Path(tmp) / "capture.json"
            with self.assertRaises(SystemExit) as result:
                g.main(["--output", str(out)])
            self.assertEqual(result.exception.code, 1)
            body = json.loads(out.read_text())
            self.assertFalse(body["self_check"]["ok"])
            self.assertEqual(body["reuse"]["ids"][4], 11)

    def test_capture_and_cli(self):
        a = capture()
        b = copy.deepcopy(a)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            native = p / "a"
            generated = p / "b"
            out = p / "out"
            native.write_text(json.dumps(a))
            for fail in [False, True]:
                if fail:
                    b["mixed"][0]["ids"][2] = 8
                generated.write_text(json.dumps(b))
                cp = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "http_golden.py"),
                        "--compare",
                        str(native),
                        str(generated),
                        "--output",
                        str(out),
                    ],
                    check=False,
                )
                self.assertEqual(cp.returncode, int(fail))
                result = json.loads(out.read_text())
                self.assertIs(result["ok"], not fail)
                if fail:
                    self.assertEqual(
                        next(r for r in result["cases"] if r["case"] == "mixed/0")[
                            "first_mismatch"
                        ],
                        2,
                    )

    def test_schema_and_cardinality(self):
        a = capture()
        for mutate in [
            lambda b: b["serial"].pop(),
            lambda b: b["mixed"].append(b["mixed"][0]),
            lambda b: b.pop("reuse"),
            lambda b: b["serial"][0]["ids"].pop(),
            lambda b: b["chat"].pop("prompt_token_ids"),
            lambda b: b["chat"]["prompt_token_ids"].append(1),
            lambda b: b["chat"]["choices"][0]["token_ids"].append(5),
        ]:
            b = copy.deepcopy(a)
            mutate(b)
            self.assertFalse(g.compare(a, b)["ok"])
        a["serial"].pop()
        self.assertFalse(g.compare(a, a)["ok"])

    def test_worker_proof(self):
        receipt = {
            "actual_class": "fl_infergen_minicpm5.model.FLInferGenMiniCPM5ForCausalLM",
            "attention_backend": "FLASH_ATTN",
            "attention_mappings": 28,
            "kv_slots": 56,
            "expert_boundaries": 27,
            "pid": 73,
            "gpu_sm": "9.0",
            "gpu_name": "NVIDIA H100 80GB HBM3",
            "gpu_memory_bytes": 80 * 2**30,
        }

        def line(x):
            return "(Worker pid=73) FL_INFERGEN_READY " + json.dumps(x)

        self.assertEqual(w.verify(line(receipt)), receipt)
        for name in ("NVIDIA H800 PCIe", "NVIDIA H20-3e"):
            self.assertEqual(
                w.verify(line(dict(receipt, gpu_name=name)))["gpu_name"], name
            )
        with self.assertRaises(ValueError):
            w.verify(line(dict(receipt, gpu_memory_bytes=75 * 2**30 - 1)))
        for k in receipt:
            invalid = receipt.copy()
            invalid[k] = "unexpected"
            with self.assertRaises(ValueError):
                w.verify(line(invalid))
        for bad in [
            "",
            "FL_INFERGEN_READY {}",
            line(receipt) + "\n" + line(receipt),
            "FL_INFERGEN_READY not-json",
        ]:
            with self.assertRaises(ValueError):
                w.verify(bad)


if __name__ == "__main__":
    unittest.main()
