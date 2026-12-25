"""Verify the launcher's actual argv agrees with the opt-in lazy registry."""

import json
import os
import runpy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class ProfileTest(unittest.TestCase):
    def test_launch_selects_registered_model(self):
        registry = Mock()
        fake_vllm = types.ModuleType("vllm")
        fake_vllm.ModelRegistry = registry
        with (
            patch.dict(sys.modules, vllm=fake_vllm),
            patch.object(sys, "path", [str(ROOT / "adapter"), *sys.path]),
        ):
            import fl_infergen_minicpm5 as plugin

            plugin.register()
        arch, dotted = registry.register_model.call_args.args
        self.assertEqual(dotted, f"fl_infergen_minicpm5.model:{arch}")

        main = runpy.run_path(str(ROOT / "serve.py"))["main"]
        with (
            patch.dict(main.__globals__, verify=Mock()),
            patch.object(sys, "argv", ["serve.py"]),
            patch.dict(os.environ, clear=True),
            patch.object(os, "execvp") as spawn,
        ):
            main()
            self.assertEqual(os.environ["VLLM_PLUGINS"], "fl_infergen_minicpm5")
        command, argv = spawn.call_args.args
        self.assertEqual(
            [command, *argv[:3]], ["vllm", "vllm", "serve", str(Path("/model"))]
        )
        self.assertEqual(
            json.loads(argv[argv.index("--hf-overrides") + 1]),
            {"architectures": [arch]},
        )
        self.assertEqual(argv[argv.index("--served-model-name") + 1], "minicpm5")
