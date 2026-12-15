"""CLI : collecte distante explicite avec crawl et collect."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Préparation locale et pilote du SLM")
    commands = parser.add_subparsers(dest="command", required=True)
    clean = commands.add_parser("clean", help="Nettoyer les HTML locaux décrits dans un manifeste JSONL")
    clean.add_argument("manifest", type=Path)
    clean.add_argument("output", type=Path)
    extract = commands.add_parser("extract", help="Afficher le Markdown d'un HTML local")
    extract.add_argument("html", type=Path)
    extract.add_argument("--url", required=True)
    crawler = commands.add_parser("crawl", help="Collecter les pages HTML sur les sites des URL de départ")
    crawler.add_argument("--sources", type=Path, default=Path("scrapping/sources"))
    crawler.add_argument("--output", type=Path, required=True)
    crawler.add_argument("--timeout", type=float, default=10.0)
    crawler.add_argument("--max-depth", type=int, help="Profondeur maximale, sources à zéro")
    crawler.add_argument("--max-pages", type=int, help="Plafond d’URL distinctes par hôte, sources incluses")
    crawler.add_argument("--max-links", type=int, help="Nouvelles URL inscrites par page visitée")
    crawler.add_argument("--delay", type=float, default=0.0, help="Intervalle minimal par hôte en secondes")
    crawler.add_argument("--wikipedia", action="store_true", help="Restreindre aux articles français")
    collect = commands.add_parser("collect", help="Importer une tranche française de FineWeb2 ou Wikipédia")
    collect.add_argument("source", choices=("fineweb", "wikipedia"))
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--limit", type=int, required=True, help="Nombre maximal de lignes à examiner")
    collect.add_argument("--offset", type=int, default=0)
    collect.add_argument("--timeout", type=float, default=30)
    collect.add_argument("--local", type=Path, help="Lire un JSONL local sans réseau")
    examples = commands.add_parser("examples", help="Construire les dialogues fictifs avec les outils isolés")
    examples.add_argument("inputs", nargs="+", type=Path)
    examples.add_argument("--output", type=Path, required=True)
    mix = commands.add_parser("mix", help="Assembler les corpus selon configs/corpus.toml")
    mix.add_argument("recipe", choices=("bpe", "general", "specialization"))
    mix.add_argument("--config", type=Path, default=Path("configs/corpus.toml"))
    mix.add_argument("--output", type=Path, required=True)
    mix.add_argument("--budget", type=int, required=True, help="Octets pour bpe, tokens sinon, hors validation et test")
    mix.add_argument("--seed", type=int, default=42)
    mix.add_argument("--tokenizer", type=Path, help="Tokenizer figé, obligatoire après le BPE")
    tokenizer = commands.add_parser("tokenizer", help="Entraîner le BPE sur un corpus local")
    tokenizer.add_argument("corpus", type=Path)
    tokenizer.add_argument("output", type=Path)
    tokenizer.add_argument("--vocab-size", type=int, default=32768)
    tokenizer.add_argument("--max-bytes", type=int, default=200_000_000)
    prepare = commands.add_parser("prepare", help="Préparer les tokens et masques du corpus local")
    prepare.add_argument("corpus", type=Path)
    prepare.add_argument("tokenizer", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--pack-length", type=int, help="Regrouper les documents en séquences de cette taille maximale")
    train_parser = commands.add_parser("train", help="Entraîner depuis les données locales, sans téléchargement")
    train_parser.add_argument("--config", type=Path, default=Path("configs/pretraining.toml"))
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--device", choices=("cpu", "cuda", "xpu"), help="Par défaut, CUDA si disponible, sinon CPU")
    train_parser.add_argument("--resume", type=Path)
    train_parser.add_argument("--initialize", type=Path, help="Poids d'un pilote précédent ; réinitialise optimiseur et compteurs")
    train_parser.add_argument("--max-steps", type=int, help="Borne absolue des pas, pour les vérifications courtes")
    report_parser = commands.add_parser("report", help="Comparer des entraînements dans un rapport HTML autonome")
    report_parser.add_argument("runs", type=Path, nargs="+")
    report_parser.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("score", help="Évaluer des prédictions locales selon les références")
    score.add_argument("references", type=Path)
    score.add_argument("predictions", type=Path)
    bench = commands.add_parser("benchmark", help="Mesurer un checkpoint local, sans téléchargement")
    bench.add_argument("--checkpoint", type=Path, required=True)
    bench.add_argument("--tokenizer", type=Path, required=True)
    bench.add_argument("--prompt", type=Path, required=True)
    bench.add_argument("--lengths", nargs="+", type=int, default=[1024, 4096, 7680])
    bench.add_argument("--new-tokens", type=int, default=128)
    bench.add_argument("--threads", type=int, default=12)
    bench.add_argument("--device", choices=("cpu", "cuda", "xpu"), help="Par défaut, CUDA si disponible, sinon CPU")
    bench.add_argument("--rope-factor", type=float, default=1.0)
    args = parser.parse_args()
    try:
        if args.command in {"train", "benchmark"} and args.device is None:
            import torch
            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        if args.command == "extract":
            from scrapping.pages import extract_page
            print(extract_page(args.html.read_text(encoding="utf-8"), args.url).content)
        elif args.command == "clean":
            from scrapping.corpus import clean_manifest
            print(json.dumps(clean_manifest(args.manifest, args.output)))
        elif args.command == "crawl":
            from scrapping.crawler import CrawlLimits, crawl
            limits = CrawlLimits(timeout_seconds=args.timeout, max_depth=args.max_depth, max_pages=args.max_pages,
                                 max_links=args.max_links, delay=args.delay, wikipedia=args.wikipedia)
            print(json.dumps(crawl(args.sources, args.output, limits=limits)))
        elif args.command == "collect":
            from scrapping.general import collect
            print(json.dumps(collect(args.source, args.output, limit=args.limit, offset=args.offset,
                                     timeout=args.timeout, local=args.local)))
        elif args.command == "examples":
            from scrapping.examples import examples
            print(json.dumps(examples(args.inputs, args.output)))
        elif args.command == "mix":
            from scrapping.mix import mix
            print(json.dumps(mix(args.recipe, args.config, args.output, budget=args.budget,
                                 seed=args.seed, tokenizer=args.tokenizer)))
        elif args.command == "tokenizer":
            from slm.tokenization import train_tokenizer
            train_tokenizer(args.corpus, args.output, vocab_size=args.vocab_size, max_bytes=args.max_bytes)
        elif args.command == "prepare":
            from slm.tokenization import prepare_tokens
            print(json.dumps(prepare_tokens(args.corpus, args.tokenizer, args.output, pack_length=args.pack_length)))
        elif args.command == "train":
            from slm.training import train
            print(json.dumps(train(args.config, args.data, args.output, device=args.device,
                                   resume=args.resume, initialize=args.initialize, max_steps=args.max_steps)))
        elif args.command == "report":
            from slm.report import report
            report(args.runs, args.output)
        elif args.command == "score":
            from slm.evaluation import score_predictions
            print(json.dumps(score_predictions(args.references, args.predictions), indent=2))
        else:
            from slm.benchmark import benchmark
            print(json.dumps(benchmark(args.checkpoint, args.tokenizer, args.prompt, lengths=args.lengths,
                                       new_tokens=args.new_tokens, threads=args.threads, device=args.device,
                                       rope_factor=args.rope_factor), indent=2))
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
