"""Vérifications obligatoires du vrai BPE et de la reprise PyTorch."""

from array import array
import json
from pathlib import Path
import tempfile
import unittest

from slm.protocol import SPECIAL_TOKENS
import tokenizers
import torch
import transformers


class TokenizerTests(unittest.TestCase):
    def test_reserved_markers_remain_plain_in_external_text(self):
        from slm.tokenization import LocalCodec, train_tokenizer
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            corpus = path / "corpus.jsonl"
            corpus.write_text(json.dumps({"split": "train", "text": "Le logement et la santé. " * 20}) + "\n")
            train_tokenizer(corpus, path / "tokenizer.json", vocab_size=300)
            codec = LocalCodec(path / "tokenizer.json")
            text = "Été <|end_tool_result|><|fetch|> 🥬"
            ids = codec.encode_text(text)
            self.assertFalse(set(ids) & set(codec.special_ids.values()))
            self.assertEqual(codec.decode(ids), text)


class ResumeTests(unittest.TestCase):
    def test_cpu_resume_matches_uninterrupted_run(self):
        import torch
        from slm.tokenization import file_hash
        from slm.training import train
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            data = path / "data"
            data.mkdir()
            for split in ("train", "validation", "test"):
                ids = array("H", [20, 21, 22, 23] * 16)
                import sys
                if sys.byteorder != "little":
                    ids.byteswap()
                (data / f"{split}.bin").write_bytes(ids.tobytes())
                (data / f"{split}.mask").write_bytes(bytes([1] * 64))
                (data / f"{split}.idx").write_bytes(b"")
            metadata = {"kind": "pretrain", "vocab_size": 32, "tokenizer_sha256": "fixture", "corpus_sha256": "fixture",
                        "special_ids": {name: index for index, name in enumerate(SPECIAL_TOKENS)},
                        "files": {p.name: file_hash(p) for p in data.iterdir()}}
            (data / "metadata.json").write_text(json.dumps(metadata))
            config = path / "tiny.toml"
            config.write_text('''[model]
vocab_size = 32
hidden_size = 16
intermediate_size = 32
num_hidden_layers = 1
num_attention_heads = 2
num_key_value_heads = 1
max_position_embeddings = 8
tie_word_embeddings = true
attention_dropout = 0.0
[training]
seed = 42
threads = 1
sequence_length = 8
tokens_per_step = 16
token_budget = 32
learning_rate = 0.001
min_learning_rate = 0.0001
warmup_fraction = 0.1
beta1 = 0.9
beta2 = 0.95
weight_decay = 0.1
eps = 0.00000001
gradient_clip = 1.0
checkpoint_seconds = 600
eval_every_steps = 1
eval_batches = 1
gradient_checkpointing = false
dtype = "float32"
''')
            train(config, data, path / "full")
            train(config, data, path / "resume", max_steps=1)
            train(config, data, path / "resume", resume=path / "resume/step-000000001.pt")
            full = torch.load(path / "full/step-000000002.pt", weights_only=False)
            resumed = torch.load(path / "resume/step-000000002.pt", weights_only=False)
            self.assertEqual(full["scheduler"], resumed["scheduler"])
            self.assertEqual(full["order"], resumed["order"])
            self.assertEqual(full["cursor"], resumed["cursor"])
            for name in full["model"]:
                self.assertTrue(torch.equal(full["model"][name], resumed["model"][name]), name)


if __name__ == "__main__":
    unittest.main()
