"""Parcours sans données distantes, y compris les dialogues et le BPE réel."""
from contextlib import closing, redirect_stdout
import io
import json
import shutil
from tempfile import TemporaryDirectory
import tomllib
from pathlib import Path
from unittest.mock import patch

from scrapping.corpus import rows
from scrapping.crawler import CrawlLimits, crawl, document_group
from scrapping.examples import examples
from scrapping.general import collect, fetch_batch
from scrapping.mix import mix
from slm.tokenization import LocalCodec, encode_record, prepare_tokens, train_tokenizer
from slm.training import TokenData
from tests.support import LocalFiles
from tests.test_crawler import website, html


class CollectionTests(LocalFiles):
    def test_viewer_request_with_no_network(self):
        from urllib.parse import parse_qs, urlsplit
        response = io.BytesIO(b'{"rows":[]}')
        response.headers = {"X-Revision": "version"}
        with patch("scrapping.general.urlopen", return_value=response) as request:
            result = fetch_batch("wikimedia/wikipedia", "20231101.fr", 100, 8, 15)
        self.assertEqual(result["revision"], "version")
        url = urlsplit(request.call_args.args[0].full_url)
        self.assertEqual(url.hostname, "datasets-server.huggingface.co")
        self.assertEqual(parse_qs(url.query), dict(dataset=["wikimedia/wikipedia"], config=["20231101.fr"],
                                                   split=["train"], offset=["100"], length=["8"]))

    def test_limit_and_resume(self):
        def batch(start, length):
            return {"revision": "v1", "rows": [
                {"row_idx": i, "row": {"text": f"Page {i}", "url": f"https://example.org/{i}"}}
                for i in range(start, start + length)]}

        path = self.root / "source"
        with patch("scrapping.general.time.sleep"), patch("scrapping.general.fetch_batch",
                side_effect=[batch(2, 100), OSError("interruption")]):
            with self.assertRaises(OSError):
                collect("fineweb", path, offset=2, limit=102)
        self.assertFalse((path / "corpus.jsonl").exists())
        with self.assertRaises(ValueError):
            collect("wikipedia", path, offset=2, limit=102)
        final = batch(102, 2)
        final["rows"][1]["truncated_cells"] = ["text"]
        with patch("scrapping.general.time.sleep"), patch("scrapping.general.fetch_batch", return_value=final) as fetch:
            report = collect("fineweb", path, offset=2, limit=102)
            fetch.assert_called_once_with("HuggingFaceFW/fineweb-2", "fra_Latn", 102, 2, 30)
        self.assertEqual(report["rejected"], 1)
        result = list(rows(path / "corpus.jsonl"))
        self.assertEqual(len(result), 101)
        self.assertEqual(result[-1]["row"], 102)

    def test_local_import(self):
        doc = {"url": "https://fr.wikipedia.org/wiki/Test", "text": " École\r\nLille "}
        path = self.write_rows("input.jsonl", {}, doc, doc, {"text": ""})
        with patch("scrapping.general.urlopen", side_effect=AssertionError):
            stats = collect("wikipedia", self.root / "wiki", offset=1, limit=3, local=path)
        self.assertEqual(stats["duplicates"], 1)
        self.assertEqual(stats["rejected"], 1)
        record, = rows(self.root / "wiki/corpus.jsonl")
        self.assertEqual(record["text"], "École\nLille")
        self.assertEqual(record["config"], "20231101.fr")

    def test_crawler_page_limit_and_resume(self):
        routes = {"/": html('<a href="/first">Début</a><a href="/a">A</a><a href="/b">B</a>'),
                  "/first": html("<main>Début</main>"),
                  "/a": html('<a href="/deep">Suite</a>')}
        with website(routes) as (root, requests), redirect_stdout(io.StringIO()):
            seeds = self.root / "sources"
            seeds.write_text(root)
            limits = CrawlLimits(max_depth=1, max_pages=3)
            result = crawl(seeds, self.root / "crawl", limits=limits)
            self.assertEqual(result["counts"], {"ok": 3})
            crawl(seeds, self.root / "crawl", limits=limits)
            self.assertEqual(requests, ["/", "/first", "/a"])
            with self.assertRaises(ValueError):
                crawl(seeds, self.root / "crawl", limits=CrawlLimits(max_depth=2))

    def test_per_page_limit_only_counts_new_targets(self):
        routes = {"/": html('<a href="/">Accueil</a><a href="/a">A</a><a href="/b">B</a>'),
                  "/a": html('<a href="/">Accueil</a><a href="/c">C</a>'), "/c": html("C")}
        with website(routes) as (root, requests), redirect_stdout(io.StringIO()):
            seeds = self.root / "sources"
            seeds.write_text(root)
            crawl(seeds, self.root / "crawl", limits=CrawlLimits(max_links=1))
            self.assertEqual(requests, ["/", "/a", "/c"])

    def test_depth_and_internal_redirect(self):
        routes = {"/": html('<a href="/redirect">Redirection</a><a href="/a">A</a>'),
                  "/redirect": (302, {"Location": "/first"}, ""),
                  "/first": html("<main>Début</main>"),
                  "/a": html('<a href="/deep">Suite</a>')}
        with website(routes) as (root, requests), redirect_stdout(io.StringIO()):
            seeds = self.root / "sources"
            seeds.write_text(root)
            result = crawl(seeds, self.root / "crawl", limits=CrawlLimits(max_depth=1))
            self.assertEqual(result["counts"], {"ok": 3})
            self.assertEqual(requests, ["/", "/redirect", "/first", "/a"])

    def test_wiki_paths(self):
        self.assertEqual(document_group("https://fr.wikipedia.org/wiki/%C3%89cole_de_Lille"),
                         document_group("https://fr.wikipedia.org/wiki/École de Lille"))
        limits = CrawlLimits(wikipedia=True, max_depth=1, max_pages=100)
        limits.validate()
        for u in Path("scrapping/wikipedia-pages").read_text().splitlines():
            if not u.startswith("#"):
                limits.check_path(u)
        for link in ("wiki/Fichier%3AB", "w/index.php", "wiki/A?edit", "wiki/A/B"):
            with self.assertRaises(ValueError):
                limits.check_path("https://fr.wikipedia.org/" + link)
        with self.assertRaises(ValueError):
            CrawlLimits(wikipedia=True).validate()

    def test_incomplete_dialogue(self):
        for fields in ({"history": [{"user": "Bonjour"}]}, {"history": "salut"},
                       {"scripts": []}, {"html": "<main>Page</main>"}):
            with self.subTest(fields=fields):
                path = self.write_rows("incomplete.jsonl", dict(group="test", split="train",
                                                              questions=["Suite ?"], answer="OK", **fields))
                with self.assertRaisesRegex(ValueError, "Historique|Tour incomplet|sans script"):
                    examples([path], self.root / "invalid.jsonl")

    def test_follow_up_depends_on_history(self):
        cases = [dict(group=split, split=split, questions=["Et ensuite ?"], answer="Suite.",
                      history=[dict(user=subject, assistant="Ouvre ton dossier.")])
                 for split, subject in zip(("train", "validation", "test"), ("Stage", "Bourse", "Logement"))]
        path = self.write_rows("history.jsonl", *cases)
        self.assertEqual(sum(examples([path], self.root / "ok").values()), 3)
        cases[1]["history"] = cases[0]["history"]
        with self.assertRaisesRegex(ValueError, "répétée"):
            examples([self.write_rows("history.jsonl", *cases)], self.root / "bad")

    def test_bpe_rejects_dialogue_citing_validation_page(self):
        url = "https://example.org/aide"
        pages = self.write_rows("pages", dict(split="validation", split_group="page", url=url, text="Aide"))
        chat = self.write_rows("chat", dict(split="train", split_group="scenario", source_urls=[url + "#rdv"],
                                            messages=[dict(role="user", content="Où ?")]))
        config = self.root / "recipe.toml"
        config.write_text(f'[files]\npages="{pages}"\nchat="{chat}"\n[bpe]\nchat=1\n')
        with self.assertRaisesRegex(ValueError, "Fuite"):
            mix("bpe", config, self.root / "bad", seed=1, budget=1000)
        self.assertFalse((self.root / "bad").exists())

    def test_mixing_and_packing(self):
        config = self.root / "recipe.toml"
        paths = []
        for name in ("fineweb", "wikipedia"):
            path = self.write_rows(name, *[dict(split=split, split_group=f"{name}-{i}",
                                                text=f"{name} document {i} {split}")
                                           for i, split in enumerate(["train"] * 15 + ["validation", "test"])])
            paths.append(path)
        config.write_text(f'[files]\nfineweb="{paths[0]}"\nwikipedia="{paths[1]}"\n'
                          '[bpe]\nfineweb=55\nwikipedia=25\n[general]\nfineweb=75\nwikipedia=25\n')
        bpe = self.root / "bpe"
        mix("bpe", config, bpe, seed=13, budget=10000)
        self.assertEqual({r["split"] for r in rows(bpe)}, {"train"})
        tokenizer = self.root / "tokenizer"
        train_tokenizer(bpe, tokenizer, vocab_size=280)
        codec = LocalCodec(tokenizer)
        files = [self.root / name for name in ("mix1", "mix2")]
        for f in files:
            report = mix("general", config, f, seed=1, budget=100, tokenizer=tokenizer)
            self.assertGreaterEqual(report["actual"]["fineweb"], 75)
        self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
        records = [r for r in rows(files[0]) if r["split"] == "train"]
        records.append(dict(text="# Titre\n" + "texte long\n## Suite\n" * 27, split="train", split_group="long"))
        corpus = self.write_rows("long.jsonl", *records)
        prepared = self.root / "prepared"
        prepare_tokens(corpus, tokenizer, prepared, pack_length=64)
        with closing(TokenData(prepared, "train", 64, "packed")) as data:
            full = [token for i in range(data.count) for token in data.sample(i)[0]]
            self.assertEqual(full, [token for r in records for token in encode_record(codec, r)[0]])
            self.assertTrue(all(2 <= n <= 64 for _, n in data.records))
            self.assertGreater(data.records[0][1], len(encode_record(codec, records[0])[0]))
        with paths[1].open("a") as source:
            print(json.dumps({**records[0], "split": "test"}), file=source)
        with self.assertRaisesRegex(ValueError, "Fuite"):
            mix("bpe", config, self.root / "bad", seed=1, budget=1000)


class DialoguePipelineTests(LocalFiles):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.output = Path(cls.enterClassContext(TemporaryDirectory())) / "examples.jsonl"
        with patch("slm.tools.ToolSession.fetch", side_effect=AssertionError):
            cls.counts = examples([Path("data/specific/python/scenarios.jsonl"),
                                   Path("data/examples/conv-examples/dialogues.jsonl")], cls.output)

    def test_offline_examples(self):
        self.assertTrue(all(self.counts.values()))
        cases = {}
        for record in rows(self.output):
            self.assertTrue(record["fixture"])
            messages = record["messages"]
            cases[record["split_group"]] = messages
            scripted = any("python" in m for m in messages)
            self.assertEqual(scripted, Path(record["source"]).parent.name == "python")
            if scripted and "get(" in messages[-3]["python"]:
                self.assertTrue(record["source_urls"])
            for url in record.get("source_urls", []):
                self.assertIn(url, messages[-1]["content"])
        self.assertIn("9 h le lundi", cases["lecture-horaires"][2]["content"])
        self.assertEqual([m["role"] for m in cases["edt-iteem"]],
                         ["user", "assistant", "user", "assistant", "tool", "assistant"])
        self.assertIn("ITEEM", cases["edt-iteem"][4]["content"])
        self.assertIn("not_found", cases["edt-reformuler"][2]["content"])
        self.assertIn("Hyperplanning", cases["edt-reformuler"][4]["content"])
        linked = cases["atelier-00-etapes-acces"]
        details = linked[-1]["content"].split()[-1]
        self.assertIn(details, linked[-3]["python"])
        self.assertTrue(details.endswith("/details"))
        self.assertIn(details, linked[-4]["content"])
        retry = cases["atelier-00-reprise-but"]
        self.assertIn("Durée maximale du GET dépassée", retry[-4]["content"])
        self.assertIn("Statut : ok", retry[-2]["content"])
        self.assertEqual(cases["planning-correction"][-1]["content"], "Dans ce cas, ton TD commence à 8 h en salle A.")

    def test_three_phases_with_one_tokenizer(self):
        from slm.training import train
        from tests.test_training_pipeline import fixture

        # Quatre sources disjointes au format réel, dialogues exécutés sur les pages fictives.
        (self.root / "configs").mkdir()
        settings = Path("configs/corpus.toml").read_text()
        files = tomllib.loads(settings)["files"]
        for name, filename in files.items():
            dest = self.root / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            settings = settings.replace(filename, str(dest))
            if name == "examples":
                shutil.copyfile(self.output, dest)
            else:
                self.write_rows(filename, *(dict(split=split, split_group=f"{name}-{i}",
                                                  text=f"# {name} {i}\n" + ("Texte exemple.\n" * 25))
                                            for i, split in enumerate(["train", "train", "validation", "test"])))
        recipe = self.root / "configs/corpus.toml"
        recipe.write_text(settings)
        mix("bpe", recipe, self.root / "bpe", seed=42, budget=100000)
        tokenizer = self.root / "tokenizer.json"
        train_tokenizer(self.root / "bpe", tokenizer, vocab_size=400)
        sft_length = tomllib.loads(Path("configs/sft.toml").read_text())["training"]["sequence_length"]
        initial = None
        for step in ("general", "specialization", "examples"):
            sft = step == "examples"
            corpus = self.root / files[step] if sft else self.root / (step + ".jsonl")
            if not sft:
                mix(step, recipe, corpus, seed=42, budget=512, tokenizer=tokenizer)
            prepared = self.root / ("tokens-" + step)
            prepare_tokens(corpus, tokenizer, prepared, pack_length=64 if step == "specialization" else None)
            folder = self.root / step
            folder.mkdir()
            config, _ = fixture(folder, "sft" if sft else "pretrain")
            length = sft_length if sft else 64 if step == "specialization" else 16
            if sft:
                with closing(TokenData(prepared, "test", length, "sft")) as data:
                    self.assertTrue(data.records)
            config.write_text(config.read_text().replace("vocab_size = 32", "vocab_size = 400")
                              .replace("max_position_embeddings = 16", f"max_position_embeddings = {sft_length}")
                              .replace("sequence_length = 16", f"sequence_length = {length}")
                              .replace("tokens_per_step = 32", f"tokens_per_step = {length}"))
            with redirect_stdout(io.StringIO()):
                train(config, prepared, folder / "run", initialize=initial)
            initial = folder / "run/best.pt"
            self.assertTrue(initial.is_file())
