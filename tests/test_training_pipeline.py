"""Parcours CPU avec données numériques temporaires, sans corpus externe."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tomllib
from unittest.mock import patch

import torch

from slm.protocol import SPECIAL_TOKENS
from slm.tokenization import file_hash
from slm.training import TokenData, _create_model, train
from tests.support import LocalFiles


# Identifiants du protocole puis identifiants fictifs de texte, positions supervisées.
DIALOGUES = [
    ([1, 20, 3, 2, 21, 3], [4, 5]),
    ([1, 21, 22, 23, 3, 2, 24, 3], [6, 7]),
    ([1, 22, 3, 2, 25, 26, 27, 3], [4, 5, 6, 7]),
    ([1, 23, 3, 2, 24, 3, 1, 25, 3, 2, 26, 3], [4, 5, 10, 11]),
    ([1, 24, 3, 2, 4, 25, 5, 3, 6, 26, 7, 3, 2, 27, 3], [4, 5, 6, 13, 14]),
]


def fixture(root: Path, phase: str) -> tuple[Path, Path]:
    directory = root / phase
    directory.mkdir()
    rows = DIALOGUES if phase == "sft" else [([20, 21, 22, 23] * 16, range(64))]
    for split in ("train", "validation", "test"):
        ids, mask, index = bytearray(), bytearray(), bytearray()
        for values, positions in rows:
            index.extend(struct.pack("<QQ", len(mask), len(values)))
            ids.extend(struct.pack(f"<{len(values)}H", *values))
            mask.extend(i in positions for i in range(len(values)))
        for suffix, content in (("bin", ids), ("mask", mask), ("idx", index)):
            (directory / f"{split}.{suffix}").write_bytes(content)
    metadata = {"kind": phase, "vocab_size": 32, "tokenizer_sha256": "fixture", "corpus_sha256": phase,
                "special_ids": {name: index for index, name in enumerate(SPECIAL_TOKENS)},
                "files": {p.name: file_hash(p) for p in directory.iterdir()}}
    (directory / "metadata.json").write_text(json.dumps(metadata))
    config = root / f"{phase}.toml"
    budget = "epochs = 2" if phase == "sft" else "token_budget = 127"
    config.write_text(f"""[model]
vocab_size = 32
hidden_size = 16
intermediate_size = 32
num_hidden_layers = 1
num_attention_heads = 2
num_key_value_heads = 1
max_position_embeddings = 16
tie_word_embeddings = true
attention_dropout = 0.0
[training]
phase = "{phase}"
seed = 42
threads = 1
sequence_length = 16
tokens_per_step = 32
{budget}
learning_rate = 0.02
min_learning_rate = 0.002
warmup_fraction = 0.05
beta1 = 0.9
beta2 = 0.95
weight_decay = 0.1
eps = 0.00000001
gradient_clip = 1.0
checkpoint_seconds = 600
eval_every_steps = 100
eval_batches = 2
gradient_checkpointing = false
dtype = "float32"
""")
    return config, directory


def records(directory: Path) -> list[dict]:
    return [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]


def latest(directory: Path) -> Path:
    return max(directory.glob("step-*.pt"))


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


class PipelineTests(LocalFiles):
    def setUp(self):
        super().setUp()
        self.enterContext(redirect_stdout(io.StringIO()))
        self.pre = fixture(self.root, "pretrain")
        self.sft = fixture(self.root, "sft")
        self.base = self.root / "base"
        self.best = self.base / "best.pt"
        self.out = self.root / "out"

    def test_recipes(self):
        general, specialization, sft = (tomllib.loads(Path(f"configs/{name}.toml").read_text())
                                        for name in ("pretraining", "specialization", "sft"))
        self.assertEqual(general["model"], specialization["model"])
        self.assertEqual(general["model"], sft["model"])
        self.assertEqual(general["model"]["vocab_size"], 32768)
        self.assertEqual(general["model"]["max_position_embeddings"], 8192)
        with torch.device("meta"):
            model = _create_model(general["model"], 1)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 118_773_504)
        self.assertEqual(general["training"]["token_budget"], 16_000_000)
        self.assertEqual(specialization["training"]["sequence_length"], 4096)
        self.assertEqual(specialization["training"]["token_budget"], 4_000_000)
        self.assertEqual(sft["training"]["epochs"], 2)

    def test_learns(self):
        cfg = self.pre[0]
        cfg.write_text(cfg.read_text().replace("127", "1023"))
        train(*self.pre, self.base)
        rows = records(self.base)
        self.assertEqual(rows[-1]["tokens"], 1024)
        self.assertLess(rows[-1]["validation_loss"], rows[0]["train_loss"] / 2)
        self.assertEqual(load(self.best)["step"], 32)

    def test_transfer_masks_and_weighting(self):
        train(*self.pre, self.base)
        state = load(self.best)
        original = torch.optim.AdamW.step
        model = _create_model(state["identity"]["config"]["model"], 3)
        losses = []
        seen = []
        sample = TokenData.sample

        def capture(data, index):
            if Path(data.file.name).name == "train.bin":
                seen.append(index)
            return sample(data, index)

        def first_step(optimizer, *args, **kwargs):
            self.assertFalse(optimizer.state)
            return original(optimizer, *args, **kwargs)

        with patch.object(TokenData, "sample", capture), patch.object(torch.optim.AdamW, "step", first_step), \
                patch("slm.training._create_model", return_value=model):
            def check_weights(module, args):
                for name, value in module.state_dict().items():
                    self.assertTrue(torch.equal(state["model"][name], value))
                handle.remove()
            handle = model.register_forward_pre_hook(check_weights)
            train(*self.sft, self.out, initialize=self.best, max_steps=1)
        self.assertEqual(len(seen), 2)
        model.load_state_dict(state["model"])
        for index in seen:
            ids, positions = DIALOGUES[index]
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([ids])).logits[0]
                losses.extend(-logits[pos-1].log_softmax(0)[ids[pos]].item() for pos in positions)
        row = records(self.out)[0]
        self.assertAlmostEqual(row["train_loss"], sum(losses) / len(losses), places=5)
        self.assertEqual(row["supervised_tokens"], len(losses))
        self.assertEqual(row["step"], 1)

    def assert_same(self, first: Path, second: Path):
        a, b = load(latest(first)), load(latest(second))
        for key in ("model", "optimizer", "scheduler", "step", "epoch", "cursor", "order",
                    "supervised_tokens", "sampler_rng", "python_rng", "torch_rng", "best"):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        for key in ("train_loss", "validation_loss", "learning_rate", "tokens", "epoch"):
            self.assertEqual([r.get(key) for r in records(first)], [r.get(key) for r in records(second)])

    def test_epochs_and_resume(self):
        train(*self.pre, self.base)
        order = []
        sample = TokenData.sample

        def capture(data, index):
            if Path(data.file.name).name == "train.bin":
                order.append(index)
            return sample(data, index)

        with patch.object(TokenData, "sample", capture):
            train(*self.sft, self.out, initialize=self.best)
        self.assertEqual(len(order), 10)
        for start in (0, 5):
            self.assertEqual(sorted(order[start:start+5]), list(range(5)))
        rows = records(self.out)
        self.assertEqual([r["epoch"] for r in rows], [1]*3 + [2]*3)
        for epoch in (1, 2):
            row = rows[3*epoch-1]
            self.assertEqual(row["tokens"], epoch * sum(len(ids) for ids, _ in DIALOGUES))
            self.assertEqual(row["supervised_tokens"], epoch * sum(len(pos) for _, pos in DIALOGUES))
        for stop in (2, 3):
            run = self.root / str(stop)
            train(*self.sft, run, initialize=self.best, max_steps=stop)
            train(*self.sft, run, resume=latest(run))
            self.assert_same(self.out, run)

    def test_rejections(self):
        train(*self.pre, self.base)
        with self.assertRaisesRegex(ValueError, "non vide"):
            train(*self.pre, self.base)
        with self.assertRaisesRegex(ValueError, "initialize"):
            train(*self.sft, self.out)
        with self.assertRaisesRegex(ValueError, "Phase"):
            train(self.pre[0], self.sft[1], self.out)
        cfg, data = self.sft
        text = cfg.read_text()
        for key, value, message in (("epochs = 2", "epochs = 0", "epochs"),
                                    ("hidden_size = 16", "hidden_size = 32", "Architecture"),
                                    ("vocab_size = 32", "vocab_size = 30", "Vocabulaire")):
            cfg.write_text(text.replace(key, value))
            with self.assertRaisesRegex(ValueError, message):
                train(*self.sft, self.out, initialize=self.best)
        cfg.write_text(text)
        (data / "train.mask").write_bytes(bytes(49))
        with self.assertRaisesRegex(ValueError, "sans cible"):
            TokenData(data, "train", 16, "sft")
        with self.assertRaisesRegex(ValueError, "modifiées"):
            train(*self.sft, self.out, initialize=self.best)

    def test_corrupt_checkpoint_and_invalid_budget(self):
        train(*self.pre, self.base)
        self.best.write_bytes(self.best.read_bytes()[:64])
        with self.assertRaisesRegex(ValueError, "Sauvegarde"):
            train(*self.sft, self.out, initialize=self.best)
        cfg = self.pre[0]
        cfg.write_text(cfg.read_text().replace("127", "0"))
        with self.assertRaisesRegex(ValueError, "token_budget"):
            train(*self.pre, self.out)

    def test_bad_training_values_do_not_create_a_run(self):
        config, _ = self.pre
        text = config.read_text()
        for line, value in (("gradient_clip = 1.0", "-1"), ("checkpoint_seconds = 600", "nan"),
                            ("learning_rate = 0.02", "inf")):
            key = line.split()[0]
            config.write_text(text.replace(line, f"{key} = {value}"))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                train(*self.pre, self.out)
            self.assertFalse(self.out.exists())

    def test_nonfinite(self):
        train(*self.pre, self.base, max_steps=1)
        path = latest(self.base)
        digest = file_hash(path)
        with patch("torch.isfinite", return_value=False), self.assertRaisesRegex(ValueError, "non finie"):
            train(*self.pre, self.base, resume=path)
        self.assertEqual(file_hash(path), digest)

    def test_sigterm_during_step(self):
        # Déclencher le signal au premier passage avant du vrai modèle, après installation des handlers.
        script = """
import os, signal, sys, torch
from slm.cli import main
def stop(module, inputs):
    hook.remove()
    os.kill(os.getpid(), signal.SIGTERM)
hook = torch.nn.modules.module.register_module_forward_pre_hook(stop)
main()
"""
        result = subprocess.run([sys.executable, "-c", script, "train", "--config", self.pre[0],
                                 "--data", self.pre[1], "--output", self.base], capture_output=True,
                                text=True, timeout=60, check=True)
        self.assertTrue(json.loads(result.stdout.splitlines()[-1])["stopped"])
        self.assertEqual(load(latest(self.base))["step"], 1)
        train(*self.pre, self.base, resume=latest(self.base))
        train(*self.pre, self.out)
        self.assert_same(self.base, self.out)

    def test_cli_pipeline(self):
        for inputs, output, init in [(self.pre, self.base, None), (self.sft, self.out, self.best)]:
            command = [sys.executable, "-m", "slm", "train", "--config", inputs[0], "--data", inputs[1],
                       "--output", output]
            args = ["--initialize", init] if init else []
            subprocess.run(command + args + ["--max-steps", "3"], check=True, stdout=subprocess.PIPE, timeout=60)
            subprocess.run(command + ["--resume", latest(output)], check=True, stdout=subprocess.PIPE, timeout=60)
            full = self.root / f"full-{output.name}"
            train(*inputs, full, initialize=init)
            self.assert_same(full, output)
