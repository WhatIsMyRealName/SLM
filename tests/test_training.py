"""Vérifications obligatoires du vrai BPE et de la reprise PyTorch."""

from array import array
import json
import unittest
from unittest.mock import patch

from slm.protocol import SPECIAL_TOKENS
import torch
import transformers
from tests.support import LocalFiles


class TokenizerTests(LocalFiles):
    def test_invalid_budget_and_incomplete_dialogues(self):
        from slm.tokenization import LocalCodec, encode_record, train_tokenizer
        corpus = self.write_rows("corpus.jsonl", {"split": "train", "text": "École"})
        tokenizer = self.root / "tokenizer.json"
        for options in ({"max_bytes": 1}, {"vocab_size": 65537}):
            with self.assertRaises(ValueError):
                train_tokenizer(corpus, tokenizer, **options)
            self.assertFalse(tokenizer.exists())
        train_tokenizer(corpus, tokenizer, vocab_size=280)
        codec = LocalCodec(tokenizer)
        user = dict(role="user", content="Quel jour ?")
        script = dict(role="assistant", python="print(date())")
        tool = dict(role="tool", content="2026-12-15")
        final = dict(role="assistant", content="Le 15 décembre.")
        system = dict(role="system", content="Réponds en français.")
        for messages in ([], [system], [user], [user, script], [user, script, tool],
                         [user, tool, final], [user, script, final], [user, dict(final, content=" ")]):
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                encode_record(codec, {"messages": messages})
        ids, mask = encode_record(codec, {"messages": [system, user, script, tool, final, user, final]})
        self.assertEqual(len(ids), len(mask))

    def test_numbers_use_one_token_per_digit(self):
        from slm.tokenization import LocalCodec, train_tokenizer
        corpus = self.write_rows("corpus.jsonl", {"split": "train", "text": "En 2026, le 17/12/2026 : 1234567 euros. " * 50})
        train_tokenizer(corpus, self.root / "tokenizer.json", vocab_size=300)
        codec = LocalCodec(self.root / "tokenizer.json")
        for text in ("2026", "1234567", "17/12/2026", "2026-12-17"):
            with self.subTest(text=text):
                ids = codec.encode_text(text)
                self.assertEqual(codec.decode(ids), text)
                pieces = [codec.decode([i]) for i in ids]
                self.assertEqual([p for p in pieces if any(c.isdigit() for c in p)],
                                 [c for c in text if c.isdigit()])
        self.assertEqual(codec.encode_text(" 2027")[1:], codec.encode_text("2027"))

    def test_tokenizer_without_digit_split_is_refused(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        from slm.tokenization import LocalCodec
        old = Tokenizer(models.BPE())
        old.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        old.train_from_iterator(["0123456789 " * 20], trainers.BpeTrainer(
            vocab_size=300, special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        old.save(str(self.root / "old.json"))
        with self.assertRaisesRegex(ValueError, "chiffre par chiffre"):
            LocalCodec(self.root / "old.json")

    def test_reserved_markers_remain_plain_in_external_text(self):
        from slm.tokenization import LocalCodec, train_tokenizer
        corpus = self.write_rows("corpus.jsonl", {"split": "train", "text": "Le logement et la santé. " * 20})
        train_tokenizer(corpus, self.root / "tokenizer.json", vocab_size=300)
        codec = LocalCodec(self.root / "tokenizer.json")
        text = "Été " + "".join(SPECIAL_TOKENS) + " 🥬"
        ids = codec.encode_text(text)
        self.assertFalse(set(ids) & set(codec.special_ids.values()))
        self.assertEqual(codec.decode(ids), text)
        from slm.protocol import encode_python, parse_python
        code = 'print("<|end_python|>")'
        self.assertEqual(parse_python(codec, encode_python(codec, code)), code)
        from slm.tokenization import encode_record, prepare_tokens
        row = {"split": "train", "split_group": "dialogue", "messages": [
            {"role": "user", "content": "Quelle date ?"},
            {"role": "assistant", "python": "print(date())"},
            {"role": "tool", "content": text},
            {"role": "assistant", "content": "Nous sommes le 7 décembre."},
        ]}
        pretrain_ids, pretrain_mask = encode_record(codec, {"text": "Un document complet."})
        self.assertEqual(pretrain_ids, codec.encode_text("Un document complet.") + [codec.special_ids["<|end_message|>"]])
        self.assertEqual(pretrain_mask, [1] * len(pretrain_ids))
        ids, mask = encode_record(codec, row)
        self.assertEqual(len(ids), len(mask))
        self.assertEqual(mask[ids.index(codec.special_ids["<|python|>"])], 1)
        self.assertEqual(mask[ids.index(codec.special_ids["<|end_python|>"])], 1)
        self.assertEqual(mask[ids.index(codec.special_ids["<|end_python|>"]) + 1], 0)
        self.assertEqual(mask[-1], 1)  # Fin de réponse supervisée.
        self.assertEqual(mask[ids.index(codec.special_ids["<|tool_result|>"])], 0)
        self.write_rows("corpus.jsonl", row)
        metadata = prepare_tokens(corpus, self.root / "tokenizer.json", self.root / "prepared")
        self.assertEqual(metadata["kind"], "sft")
        self.assertEqual(set(metadata["special_ids"]), set(SPECIAL_TOKENS))

    def test_preparation_rejects_group_and_content_leaks_between_splits(self):
        from slm.tokenization import prepare_tokens, train_tokenizer
        first = {"split": "train", "split_group": "groupe-a", "text": "Le logement et la santé."}
        corpus = self.write_rows("corpus.jsonl", first)
        tokenizer = self.root / "tokenizer.json"
        train_tokenizer(corpus, tokenizer, vocab_size=300)
        for name, changes in (("groupe", {"text": "Autre texte du même groupe."}),
                              ("contenu", {"split_group": "groupe-b"})):
            with self.subTest(leak=name):
                self.write_rows("corpus.jsonl", first, {**first, "split": "validation", **changes})
                with self.assertRaisesRegex(ValueError, "Fuite entre lots"):
                    prepare_tokens(corpus, tokenizer, self.root / name)
        self.write_rows("corpus.jsonl", first, {"split": "validation", "split_group": "groupe-b", "text": "Autre texte."})
        metadata = prepare_tokens(corpus, tokenizer, self.root / "distincts")
        self.assertGreater(metadata["counts"]["train"], 0)
        self.assertGreater(metadata["counts"]["validation"], 0)

    def test_sft_records_keep_dialogue_boundaries_and_loss_masks(self):
        from slm.tokenization import LocalCodec, encode_record, prepare_tokens, train_tokenizer
        from slm.training import TokenData
        corpus = self.write_rows("corpus.jsonl", {"split": "train", "text": "Un logement étudiant."})
        tokenizer = self.root / "tokenizer.json"
        train_tokenizer(corpus, tokenizer, vocab_size=300)
        codec = LocalCodec(tokenizer)
        dialogues = [{"split": "train", "split_group": str(index), "messages": [
            {"role": "user", "content": "Un logement ?"}, {"role": "assistant", "content": answer}]}
            for index, answer in enumerate(("Oui.", "Voici les démarches pour un logement étudiant."))]
        self.write_rows("corpus.jsonl", *dialogues)
        output = self.root / "prepared"
        prepare_tokens(corpus, tokenizer, output)
        data = TokenData(output, "train", 256, "sft")
        self.addCleanup(data.close)
        self.assertEqual(data.count, 2)
        for index, dialogue in enumerate(dialogues):
            with self.subTest(dialogue=index):
                expected, mask = encode_record(codec, dialogue)
                ids, labels = data.sample(index)
                self.assertEqual(ids, expected)
                self.assertEqual(labels, [token if keep else -100 for token, keep in zip(expected, mask, strict=True)])
        self.assertNotEqual(len(data.sample(0)[0]), len(data.sample(1)[0]))
        with self.assertRaisesRegex(ValueError, "Dialogue SFT.*dépassant"):
            TokenData(output, "train", 2, "sft")


class ResumeTests(LocalFiles):
    def test_benchmark_rejects_invalid_settings_before_loading_weights(self):
        from slm.benchmark import benchmark
        for options in ({"threads": 0}, {"rope_factor": float("inf")}, {"rope_factor": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                benchmark(self.root, self.root, self.root, lengths=[8], **options)

    def test_cpu_resume_matches_uninterrupted_run(self):
        from slm.tokenization import file_hash
        from slm.training import train
        data = self.root / "data"
        data.mkdir()
        for split in ("train", "validation", "test"):
            ids = array("H", [20, 21, 22, SPECIAL_TOKENS.index("<|end_message|>")] * 16)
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
        config = self.root / "tiny.toml"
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
phase = "pretrain"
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
        model_type = transformers.LlamaForCausalLM
        configurations = []

        def create_model(config):
            model = model_type(config)
            configurations.append((model.config.eos_token_id, model.config.pad_token_id,
                                   model.get_input_embeddings().padding_idx))
            return model

        with patch("transformers.LlamaForCausalLM", side_effect=create_model):
            train(config, data, self.root / "full")
            train(config, data, self.root / "resume", max_steps=1)
            train(config, data, self.root / "resume", resume=self.root / "resume/step-000000001.pt")
        self.assertEqual(configurations, [(SPECIAL_TOKENS.index("<|end_message|>"), None, None)] * 3)
        full = torch.load(self.root / "full/step-000000002.pt", weights_only=False)
        resumed = torch.load(self.root / "resume/step-000000002.pt", weights_only=False)
        self.assertEqual(full["scheduler"], resumed["scheduler"])
        self.assertEqual(full["order"], resumed["order"])
        self.assertEqual(full["cursor"], resumed["cursor"])
        for name in full["model"]:
            self.assertTrue(torch.equal(full["model"][name], resumed["model"][name]), name)


if __name__ == "__main__":
    unittest.main()
