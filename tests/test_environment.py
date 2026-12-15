"""Sélection de profil sans installation ni accès à un GPU."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from slm.cli import main


class EnvironmentTests(unittest.TestCase):
    def test_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, body in {
                "uv": 'echo "$@"; exit 42',
                "nvidia-smi": 'echo GPU-fictif',
                "uname": "echo Linux x86_64",
            }.items():
                path = root / name
                path.write_text("#!/bin/sh\n" + body + "\n")
                path.chmod(0o755)
            for args, visible, expected in [
                ([], "0", "cuda"), ([], "", "cpu"), ([], "-1", "cpu"),
                (["cpu"], "0", "cpu"), (["cuda"], "0", "cuda"),
            ]:
                with self.subTest(args=args, visible=visible):
                    result = subprocess.run(
                        ["bash", "setup-env.sh", *args], capture_output=True, text=True,
                        env={"PATH": f"{tmp}:{os.defpath}", "CUDA_VISIBLE_DEVICES": visible},
                    )
                    self.assertEqual(result.returncode, 42, result.stderr)
                    self.assertIn(f"sync --locked --no-default-groups --group {expected}", result.stdout)

    def test_device(self):
        for available, args, expected in [
            (False, [], "cpu"), (True, [], "cuda"), (True, ["--device", "cpu"], "cpu"),
        ]:
            with (
                self.subTest(available=available, args=args),
                patch("sys.argv", ["slm", "train", "--data", "data", "--output", "runs", *args]),
                patch("torch.cuda.is_available", return_value=available),
                patch("slm.training.train", return_value={}) as train,
                patch("builtins.print"),
            ):
                main()
                self.assertEqual(train.call_args.kwargs["device"], expected)
