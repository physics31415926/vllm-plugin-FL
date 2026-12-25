"""Hardware admission tests run without importing CUDA or vLLM."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from fl_infergen_minicpm5.hardware import device_receipt


def runtime(
    name="NVIDIA H100 80GB HBM3", memory=80 * 2**30, sm=(9, 0), count=1, bf16=True
):
    cuda = Mock()
    cuda.is_available.return_value = True
    cuda.device_count.return_value = count
    cuda.is_bf16_supported.return_value = bf16
    cuda.get_device_properties.return_value = SimpleNamespace(
        name=name, major=sm[0], minor=sm[1], total_memory=memory
    )
    return SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="13.2"))


class DeviceProfileTest(unittest.TestCase):
    def test_allowed_devices_and_receipt(self):
        for name in ("NVIDIA H100 PCIe", "NVIDIA H800 SXM", "NVIDIA H20-3e"):
            with self.subTest(name=name):
                rt = runtime(name=name, memory=75 * 2**30)
                self.assertEqual(
                    device_receipt(rt),
                    dict(gpu_name=name, gpu_sm="9.0", gpu_memory_bytes=75 * 2**30),
                )
                rt.cuda.is_bf16_supported.assert_called_once_with(
                    including_emulation=False
                )

    def test_reject_unsupported_profiles(self):
        for kwargs, reason in [
            ({"name": "NVIDIA H200"}, "unsupported GPU"),
            ({"count": 2}, "exactly one"),
            ({"sm": (8, 0)}, "SM90"),
            ({"memory": 75 * 2**30 - 1}, "75 GiB"),
            ({"bf16": False}, "BF16"),
        ]:
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, reason),
            ):
                device_receipt(runtime(**kwargs))
        rt = runtime()
        rt.version.cuda = None
        with self.assertRaisesRegex(ValueError, "NVIDIA CUDA runtime"):
            device_receipt(rt)
