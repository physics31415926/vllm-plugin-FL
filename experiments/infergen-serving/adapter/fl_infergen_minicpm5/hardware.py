"""Worker admission policy; reads the CUDA device visible inside the container."""

import re


def device_receipt(torch):
    cuda = torch.cuda
    if torch.version.cuda is None or not cuda.is_available():
        raise ValueError("requires an NVIDIA CUDA runtime and a visible GPU")
    count = cuda.device_count()
    if count != 1:
        raise ValueError(f"requires exactly one visible GPU; found {count}")
    prop = cuda.get_device_properties(0)
    if not re.search(r"\b(?:H100|H800|H20)\b", prop.name, re.IGNORECASE):
        raise ValueError(f"unsupported GPU {prop.name!r}: expected H100, H800 or H20")
    if (prop.major, prop.minor) != (9, 0):
        raise ValueError(
            f"{prop.name}: expected SM90, found SM{prop.major}{prop.minor}"
        )
    if prop.total_memory < 75 * 2**30:
        raise ValueError(
            f"{prop.name}: requires >=75 GiB, found {prop.total_memory / 2**30:.2f} GiB"
        )
    if not cuda.is_bf16_supported(including_emulation=False):
        raise ValueError(f"{prop.name}: native CUDA BF16 support required")
    return dict(
        gpu_name=prop.name,
        gpu_sm=f"{prop.major}.{prop.minor}",
        gpu_memory_bytes=prop.total_memory,
    )
