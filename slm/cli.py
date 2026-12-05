"""CLI : seule la commande crawl déclenche une collecte réseau."""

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
    crawler.add_argument("--max-pages-per-site", type=int, default=50)
    crawler.add_argument("--max-depth", type=int, default=4)
    crawler.add_argument("--max-urls", type=int, default=5000)
    crawler.add_argument("--delay", type=float, default=1.0)
    crawler.add_argument("--timeout", type=float, default=10.0)
    crawler.add_argument("--max-html-bytes", type=int, default=2_097_152)
    crawler.add_argument("--max-document-chars", type=int, default=500_000)
    tokenizer = commands.add_parser("tokenizer", help="Entraîner le BPE sur un corpus local")
    tokenizer.add_argument("corpus", type=Path)
    tokenizer.add_argument("output", type=Path)
    tokenizer.add_argument("--vocab-size", type=int, default=16384)
    tokenizer.add_argument("--max-bytes", type=int, default=200_000_000)
    prepare = commands.add_parser("prepare", help="Préparer les tokens et masques du corpus local")
    prepare.add_argument("corpus", type=Path)
    prepare.add_argument("tokenizer", type=Path)
    prepare.add_argument("output", type=Path)
    train_parser = commands.add_parser("train", help="Entraîner depuis les données locales, sans téléchargement")
    train_parser.add_argument("--config", type=Path, default=Path("configs/pilot.toml"))
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--device", choices=("cpu", "cuda", "xpu"), default="cpu")
    train_parser.add_argument("--resume", type=Path)
    train_parser.add_argument("--initialize", type=Path, help="Poids d'un pilote précédent ; réinitialise optimiseur et compteurs")
    train_parser.add_argument("--max-steps", type=int, help="Borne absolue des pas, pour les vérifications courtes")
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
    bench.add_argument("--device", choices=("cpu", "cuda", "xpu"), default="cpu")
    bench.add_argument("--rope-factor", type=float, default=1.0)
    args = parser.parse_args()
    try:
        if args.command == "extract":
            from scrapping.pages import extract_page
            print(extract_page(args.html.read_text(encoding="utf-8"), args.url).content)
        elif args.command == "clean":
            from scrapping.corpus import clean_manifest
            print(json.dumps(clean_manifest(args.manifest, args.output)))
        elif args.command == "crawl":
            from scrapping.crawler import CrawlLimits, crawl
            limits = CrawlLimits(max_pages_per_site=args.max_pages_per_site, max_depth=args.max_depth,
                                 max_urls=args.max_urls, delay_seconds=args.delay, timeout_seconds=args.timeout,
                                 max_html_bytes=args.max_html_bytes, max_document_chars=args.max_document_chars)
            print(json.dumps(crawl(args.sources, args.output, limits=limits)))
        elif args.command == "tokenizer":
            from slm.tokenization import train_tokenizer
            train_tokenizer(args.corpus, args.output, vocab_size=args.vocab_size, max_bytes=args.max_bytes)
        elif args.command == "prepare":
            from slm.tokenization import prepare_tokens
            print(json.dumps(prepare_tokens(args.corpus, args.tokenizer, args.output)))
        elif args.command == "train":
            from slm.training import train
            print(json.dumps(train(args.config, args.data, args.output, device=args.device,
                                   resume=args.resume, initialize=args.initialize, max_steps=args.max_steps)))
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
