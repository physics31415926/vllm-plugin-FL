"""Verify the local model snapshot before replacing PID 1 with vllm serve."""

import hashlib
import json
import os
import stat
import sys
from pathlib import Path


def verify(root, lock):
    files = lock["files"]
    # HF may probe optional sidecars not in the pinned revision. Reject any
    # extra inputs rather than trust future library filename conventions.
    extra = (
        {p.name for p in root.iterdir()}
        - files.keys()
        - {
            "README.md",
            "README-cn.md",
            ".gitattributes",
        }
    )
    if extra:
        raise ValueError(f"unexpected checkpoint entries: {sorted(extra)}")
    for name, entry in files.items():
        path = root / name
        info = path.lstat()  # flat, materialized snapshot; no dangling/external links
        if not stat.S_ISREG(info.st_mode) or info.st_size != entry["size"]:
            raise ValueError(f"invalid type or size: {name}")
        if "sha256" in entry:
            digest = hashlib.sha256()
            expected = entry["sha256"]
        else:
            digest = hashlib.sha1(f"blob {info.st_size}\0".encode())
            expected = entry["git_blob_sha1"]
        with path.open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"digest mismatch: {name}")


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This single-model profile accepts no launch arguments.")
    path = Path("/model")
    lock = json.loads(Path(__file__).with_name("model-lock.json").read_text())
    try:
        verify(path, lock)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Model preflight failed: {exc}") from exc
    print(
        f"Verified {lock['repo']}@{lock['revision']} ({len(lock['files'])} files)",
        flush=True,
    )
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        USE_HUB_KERNELS="NO",
        FUSIONS="0",
        VLLM_PLUGINS="fl_infergen_minicpm5",
    )
    os.execvp(
        "vllm",
        [
            "vllm",
            "serve",
            str(path),
            "--served-model-name",
            "minicpm5",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--tokenizer",
            str(path),
            "--hf-overrides",
            '{"architectures":["FLInferGenMiniCPM5ForCausalLM"]}',
            "--tensor-parallel-size",
            "1",
            "--dtype",
            "bfloat16",
            "--enforce-eager",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "4",
            "--max-num-batched-tokens",
            "4096",
            "--gpu-memory-utilization",
            "0.85",
            "--no-enable-prefix-caching",
            "--enable-chunked-prefill",
            "--generation-config",
            "vllm",
            "--seed",
            "0",
        ],
    )


if __name__ == "__main__":
    main()
