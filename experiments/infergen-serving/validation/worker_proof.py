"""Validate the generated worker's identity, mappings and actual Hopper device."""

import json
import re
import sys
from pathlib import Path


def verify(log):
    text = re.sub(r"\x1b\[[0-9;]*m", "", log)
    tag = "FL_INFERGEN_READY "
    receipts = [
        json.loads(line.split(tag, 1)[1]) for line in text.splitlines() if tag in line
    ]
    if len(receipts) != 1:
        raise ValueError(f"expected one worker load receipt, saw {len(receipts)}")
    receipt = receipts[0]
    expected = dict(
        actual_class="fl_infergen_minicpm5.model.FLInferGenMiniCPM5ForCausalLM",
        attention_backend="FLASH_ATTN",
        attention_mappings=28,
        kv_slots=56,
        expert_boundaries=27,
        gpu_sm="9.0",
    )
    if not isinstance(receipt, dict):
        raise ValueError("expected a JSON object")
    for key, value in expected.items():
        if type(receipt.get(key)) is not type(value) or receipt[key] != value:
            raise ValueError(f"{key}: expected {value!r}, got {receipt.get(key)!r}")
    if type(receipt.get("pid")) is not int or receipt["pid"] <= 0:
        raise ValueError("invalid worker PID")
    name = receipt.get("gpu_name")
    if not isinstance(name, str) or not re.search(
        r"^NVIDIA\s+(H100|H800|H20)(?:\b|_)", name
    ):
        raise ValueError("unrecognized Hopper device in worker receipt")
    capacity = receipt.get("gpu_memory_bytes")
    if type(capacity) is not int or capacity < 75 * 2**30:
        raise ValueError("worker must report at least 75 GiB of device memory")
    return receipt


if __name__ == "__main__":
    try:
        record = dict(
            ok=True, receipt=verify(Path(sys.argv[1]).read_text(encoding="utf-8"))
        )
    except (ValueError, OSError) as ex:
        record = dict(ok=False, error=str(ex))
    Path(sys.argv[2]).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if record["ok"] else 1)
