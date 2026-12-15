# SLM étudiant

Ce projet vise un assistant francophone qui répond aux questions étudiantes à partir de pages vérifiables et de calculs Python. Le dépôt permet de préparer les corpus, d’entraîner un modèle de type Llama depuis zéro et de comparer des expériences locales.

**État du pilote au 15 décembre 2026.** La chaîne complète a été testée sur CPU avec un modèle miniature. Le tokenizer définitif, les poids entraînés sur le corpus réel et la commande de conversation restent à produire. La [feuille de route](TODO.md) détaille les validations et les travaux restants.

| Paramètre | Choix du pilote |
|---|---|
| Modèle | 118 773 504 paramètres, 14 couches, dimension 768 |
| Tokenizer | BPE commun aux trois phases, cible de 32 768 entrées |
| Français général | 16 millions de tokens en séquences de 2 048 |
| Spécialisation documentaire | 4 millions de tokens en blocs de 4 096 au maximum |
| Dialogue supervisé (SFT) | 2 époques, dialogues entiers de 4 096 tokens au maximum |
| Contexte | 8 192 positions configurées, extension à 16 384 à évaluer |

Pour un essai local sans téléchargement de corpus, installer l’environnement puis lancer les [tests](#exécuter-les-tests). Pour préparer les données réelles, vérifier d’abord les droits de réutilisation et les conditions d’accès des sources. Le champ `license` vaut `unknown` à la collecte.

## Installer et vérifier l’environnement

Depuis la racine du dépôt, avec Bash et [uv](https://docs.astral.sh/uv/) installé, lancer à chaque changement de machine ou de type de session :

```bash
./setup-env.sh
```

Le script synchronise `.venv` avec `uv.lock`, vérifie les dépendances et exécute une multiplication de matrices. Il sélectionne CUDA si `nvidia-smi` détecte un GPU NVIDIA visible, sinon CPU. Les modes `./setup-env.sh cpu` et `./setup-env.sh cuda` forcent le choix. CUDA cible Linux x86_64 avec un pilote compatible CUDA 13.2. Le profil CPU a été testé localement. Seule la résolution des dépendances CUDA a été vérifiée.

Les scripts des dialogues et la suite complète utilisent **Linux, Bubblewrap** (`bwrap` dans le PATH) **et les espaces de noms utilisateur**. Ces prérequis système ne sont pas installés par uv. Si la plateforme interdit cette isolation, générer les dialogues sur une machine compatible puis transférer le JSONL pour l’entraînement.

Sur Colab, sélectionner un environnement GPU, se placer dans le dépôt et exécuter dans une cellule :

```python
%pip install -q uv
!bash setup-env.sh cuda
!.venv/bin/slm train --help
```

Le notebook conserve son propre interpréteur. Préfixer les commandes shell ci-dessous par `!` dans Colab. Utiliser les exécutables de `.venv/bin` pour conserver le profil choisi. Un simple `uv sync` ou `uv run --locked` réactive le profil CPU par défaut. Pour synchroniser manuellement CUDA, utiliser `uv sync --locked --no-default-groups --group cuda`.

Les commandes `train` et `benchmark` utilisent CUDA si PyTorch le détecte, sinon le CPU. L’option `--device` reste prioritaire. La précision d’entraînement reste celle du TOML.

## Consulter l’aide

```bash
# -h et --help sont disponibles pour chaque commande.
.venv/bin/python -m slm --help
.venv/bin/slm -h
.venv/bin/slm extract --help
.venv/bin/slm crawl --help
.venv/bin/slm collect --help
.venv/bin/slm examples --help
.venv/bin/slm mix --help
.venv/bin/slm clean --help
.venv/bin/slm tokenizer --help
.venv/bin/slm prepare --help
.venv/bin/slm train --help
.venv/bin/slm report --help
.venv/bin/slm score --help
.venv/bin/slm benchmark --help
```

## Extraire le Markdown d’un HTML local

```bash
# extract HTML --url URL
# HTML est un fichier UTF-8. L’URL HTTP(S) absolue sert à résoudre les liens.
.venv/bin/slm extract tests/fixtures/student.html \
  --url https://ma-vie-etudiante.centralelille.fr/demarches
```

## Collecter le français général

```bash
# collect {fineweb,wikipedia} --output DOSSIER --limit LIGNES [--offset INDEX] [--timeout SECONDES] [--local JSONL]
# Réseau par défaut. --limit compte les lignes examinées avant filtrage.
# Reprendre après interruption avec les mêmes arguments. Un corpus final existant est protégé.
# --offset commence à 0, --timeout vaut 30 secondes par requête.
.venv/bin/slm collect fineweb --output data/general/fineweb --limit 60000 --offset 0 --timeout 30
.venv/bin/slm collect wikipedia --output data/general/wikipedia --limit 20000 --offset 0 --timeout 30

# Alternative hors ligne pour un export JSONL local contenant url et text.
# .venv/bin/slm collect fineweb --local fineweb-fr.jsonl --output data/general/fineweb --limit 60000
# .venv/bin/slm collect wikipedia --local wikipedia-fr.jsonl --output data/general/wikipedia --limit 20000
```

## Collecter les pages Markdown et nettoyer les captures

```bash
# crawl --output DOSSIER [--sources FICHIER] [--timeout SECONDES] [--max-depth ENTIER]
#       [--max-pages ENTIER] [--max-links ENTIER] [--delay SECONDES] [--wikipedia]
# Réseau. Défauts : scrapping/sources, 10 s, profondeur et volume illimités, délai nul, mode Wikipédia désactivé.
# Sources à profondeur 0. --max-pages compte les URL inscrites par hôte, échecs compris.
# --max-links limite les nouvelles URL par page, sans limite par défaut.
# --wikipedia limite le parcours aux articles français et exige --max-depth et --max-pages.
# Pour reprendre, garder les mêmes sources, plafonds, indicateurs et dossier.
.venv/bin/slm crawl --sources scrapping/sources --output data/specific/sources/students \
  --max-depth 3 --max-pages 300 --delay 2 --timeout 10
.venv/bin/slm crawl --sources scrapping/wikipedia-pages --output data/specific/sources/wiki-pages \
  --wikipedia --max-depth 1 --max-links 10 --max-pages 250 --delay 2 --timeout 10

# Examiner les événements et les conditions de réutilisation avant de retenir les captures.
wc -l data/specific/sources/{students,wiki-pages}/{events,manifest}.jsonl

# clean MANIFESTE_JSONL NOUVEAU_CORPUS_JSONL
.venv/bin/slm clean data/specific/sources/students/manifest.jsonl data/processed/students.jsonl
.venv/bin/slm clean data/specific/sources/wiki-pages/manifest.jsonl data/processed/wiki-pages.jsonl
```

## Produire les dialogues locaux

Les 1 094 scénarios produisent 4 000 dialogues de démonstration, dont 3 251 pour l’entraînement, 379 pour la validation et 370 pour le test. Choisir le fichier selon l’action attendue de l’assistant.

- [Conversations sans outil](data/examples/conv-examples/dialogues.jsonl) — 358 scénarios, 1 180 dialogues. Le message et l’historique suffisent pour répondre, demander une précision, refuser une action inaccessible ou interpréter un extrait fourni par l’étudiant.
- [Conversations avec Python](data/specific/python/scenarios.jsonl) — 736 scénarios, 2 820 dialogues. Garder ensemble la question, les scripts, la preuve et la réponse. Le modèle apprend à choisir l’outil et à exploiter son résultat. Un calcul local entre aussi dans cette catégorie.

Les 12 scénarios dont le nom commence par `long-` incluent des demandes détaillées qui appellent parfois une seule ligne, des questions courtes qui demandent un développement et des échanges longs des deux côtés. Le test de préparation vérifie que les dialogues complets, sorties Python comprises, tiennent dans la longueur SFT configurée avec le tokenizer miniature. Répéter cette vérification avec le tokenizer final.

Le champ `category` indique la tâche principale pour le [décompte des neuf catégories](TODO.md#23-dialogues-supervisés). Le corpus comprend les 414 dialogues initiaux et 3 586 variantes synthétiques sur 79 thèmes étudiants. Toutes les variantes d’un même thème synthétique sont dans le même lot. Des formulations et structures communes subsistent entre thèmes. Ces lots servent aux essais techniques et ne remplacent pas un examen indépendant.

Chaque ligne JSON contient `group`, `split`, `questions` et `answer`. Les questions sont des variantes du dernier message utilisateur. Le champ facultatif `history` contient les échanges précédents dans l’ordre, par exemple `[{"user":"Je cherche le service international.","assistant":"Dans quel établissement ?"}]`. Un échange de clarification suivi d’une recherche appartient au fichier Python. La déduplication tient compte de l’historique. Conserver les variantes et la même URL dans un seul lot.

Les scénarios Python ajoutent `scripts` et `evidence` (texte attendu dans la dernière sortie). Pour une consultation, fournir aussi `url` et `html`, puis citer `{url}` dans la réponse. Chaque script est exécuté séparément, les documents restent dans la session. Le générateur produit les messages `tool` à partir des sorties réelles. Ne pas les rédiger à la main.

Pour une recherche sur deux pages, `annex` contient le HTML de la fiche liée à `{url}/details`. Le premier script doit afficher le lien. Le suivant consulte la fiche et la réponse cite les deux pages. Avec `timeout_once: true`, la session simule une expiration du premier GET. Le premier script doit remonter cette erreur précise et la nouvelle consultation doit réussir. Les autres erreurs interrompent la génération.

Les 125 dialogues documentaires sur Centrale Lille utilisent des extraits de cinq captures du 14 décembre 2026. Le HTML est simplifié et contient la date pour situer les informations. Les URL sous `/exemple/` désignent des pages fictives. Une absence dans un extrait ne prouve rien sur le reste du site. Tous les dialogues restent marqués `fixture: true` en attendant la revue des sources et des réponses.

```bash
# examples FICHIER_JSONL [FICHIER_JSONL ...] --output NOUVEAU_JSONL
# Exécution locale des scripts avec Bubblewrap sous Linux, sans réseau.
.venv/bin/slm examples data/specific/python/scenarios.jsonl \
  data/examples/conv-examples/dialogues.jsonl --output data/processed/sft.jsonl
```

## Préparer puis figer le tokenizer commun

La cible de **100 à 300 Mo** concerne l’échantillon de texte pour le BPE, toutes sources réunies. Avec le budget ci-dessous, les dialogues représentent une cible de 10 Mo. Les 3 251 dialogues d’entraînement apportent environ 1,97 Mo de texte UTF-8. Le mélange signale le manque sans répéter les données. Examiner les déficits avant de figer les proportions.

`mix` lit les cinq fichiers déclarés dans `configs/corpus.toml`, même pour les sources de poids nul dans une phase. Il contrôle les lots des groupes, des contenus et des URL, y compris les pages et annexes des dialogues enregistrées dans `source_urls`.

```bash
# mix {bpe,general,specialization} --budget ENTIER --output NOUVEAU_JSONL
#     [--config FICHIER_TOML] [--seed ENTIER] [--tokenizer FICHIER_JSON]
# Défauts : configs/corpus.toml et graine 42. Les chemins partent de la racine du projet.
# bpe utilise les octets UTF-8 du lot train. Les autres recettes exigent --tokenizer et comptent les tokens.
# Vérifier les champs actual et deficits affichés pour chaque mélange avant de poursuivre.
cat configs/corpus.toml
.venv/bin/slm mix bpe --config configs/corpus.toml --seed 42 \
  --budget 200000000 --output data/processed/bpe.jsonl

# tokenizer CORPUS_JSONL NOUVEAU_TOKENIZER_JSON [--vocab-size ENTIER] [--max-bytes ENTIER]
# Valeurs par défaut ci-dessous. De 264 à 65 536 entrées. Le budget doit couvrir du texte UTF-8 complet.
.venv/bin/slm tokenizer data/processed/bpe.jsonl data/tokenizer.json \
  --vocab-size 32768 --max-bytes 200000000
sha256sum data/tokenizer.json
```

## Assembler les phases et préparer les tokens

```bash
.venv/bin/slm mix general --budget 16000000 --tokenizer data/tokenizer.json \
  --output data/processed/general.jsonl
.venv/bin/slm mix specialization --budget 4000000 --tokenizer data/tokenizer.json \
  --output data/processed/specialization.jsonl

# prepare CORPUS_JSONL TOKENIZER_JSON NOUVEAU_DOSSIER [--pack-length ENTIER]
# Sans --pack-length, blocs fixes pendant le préentraînement et dialogues entiers pendant le SFT.
# --pack-length regroupe les documents, minimum 4, même longueur que sequence_length. Hors SFT uniquement.
.venv/bin/slm prepare data/processed/general.jsonl data/tokenizer.json data/tokens/general
.venv/bin/slm prepare data/processed/specialization.jsonl data/tokenizer.json \
  data/tokens/specialization --pack-length 4096
.venv/bin/slm prepare data/processed/sft.jsonl data/tokenizer.json data/tokens/sft
```

## Entraîner, initialiser ou reprendre un modèle

Charger uniquement des sauvegardes locales de confiance. La reprise vérifie les empreintes des fichiers Python, des données et du tokenizer, ainsi que la configuration. Conserver la révision Git de l’expérience. Le transfert via `--initialize` démarre une nouvelle expérience avec les poids existants.

```bash
# train --data DOSSIER_TOKENS --output DOSSIER_EXPERIENCE [--config FICHIER_TOML]
#       [--device {cpu,cuda,xpu}] [--max-steps ENTIER] [--resume FICHIER_PT | --initialize FICHIER_PT]
# --config vaut configs/pretraining.toml par défaut.
# --max-steps fixe le numéro absolu du dernier pas, au minimum 1. Par défaut, le budget TOML s’applique.
# --resume restaure l’expérience. --initialize charge les poids et réinitialise les compteurs.
# En SFT, l’une de ces deux options est obligatoire.

# Afficher tous les paramètres des configurations disponibles.
cat configs/pretraining.toml
cat configs/specialization.toml
cat configs/sft.toml

# 1. Français général.
.venv/bin/slm train --config configs/pretraining.toml --data data/tokens/general \
  --output runs/experiment_001/general

# 2. Spécialisation documentaire.
.venv/bin/slm train --config configs/specialization.toml --data data/tokens/specialization \
  --output runs/experiment_001/specialization --initialize runs/experiment_001/general/best.pt

# 3. Adaptation supervisée après validation du corpus de dialogues.
.venv/bin/slm train --config configs/sft.toml --data data/tokens/sft \
  --output runs/experiment_001/sft --initialize runs/experiment_001/specialization/best.pt
```

## Tester une interruption et reprendre le préentraînement

```bash
# Essai facultatif dans un dossier distinct avec la configuration par défaut.
.venv/bin/slm train --data data/tokens/general --output runs/essai --max-steps 10
.venv/bin/slm train --data data/tokens/general --output runs/essai \
  --resume runs/essai/step-000000010.pt
```

## Générer un rapport HTML

```bash
# report DOSSIER_EXPERIENCE [DOSSIER_EXPERIENCE ...] --output FICHIER_HTML
.venv/bin/slm report runs/experiment_001/general runs/experiment_001/specialization runs/experiment_001/sft \
  --output runs/experiment_001/report.html
```

## Évaluer les prédictions

Chaque référence doit indiquer au moins un critère parmi `required_terms`, `required_operations` et `required_urls`. Toutes les URL exigées doivent figurer dans `supported_urls`. Une réponse vide échoue. La commande vérifie des traces déclarées sans exécuter les scripts. Les scores ne mesurent pas la fidélité sémantique.

Exemple de ligne dans `references.jsonl`

```json
{"id":"calcul","required_terms":["45 minutes"]}
```

Ligne correspondante dans `predictions.jsonl`

```json
{"id":"calcul","answer":"Il reste 45 minutes.","scripts":["print(60 - 15)"],"operations":[],"urls":[]}
```

```bash
# score REFERENCES_JSONL PREDICTIONS_JSONL
# Les deux fichiers doivent contenir les mêmes identifiants uniques.
.venv/bin/slm score references.jsonl predictions.jsonl
```

## Mesurer les performances d’un modèle

```bash
# benchmark --checkpoint FICHIER_PT --tokenizer TOKENIZER_JSON --prompt TEXTE_UTF8
#           [--lengths ENTIER [ENTIER ...]] [--new-tokens ENTIER] [--threads ENTIER]
#           [--device {cpu,cuda,xpu}] [--rope-factor NOMBRE]
# --prompt désigne un fichier non vide. --lengths donne les tailles d’entrée en tokens.
# Minimum de 1 token en entrée, 2 en génération, 1 thread et un facteur RoPE de 1.
# Chaque entrée et sa génération doivent tenir dans le contexte après mise à l’échelle.

# Toutes les options facultatives avec leurs valeurs par défaut.
.venv/bin/slm benchmark --checkpoint runs/experiment_001/sft/best.pt \
  --tokenizer data/tokenizer.json --prompt question.txt \
  --lengths 1024 4096 7680 --new-tokens 128 --threads 12 --rope-factor 1.0

# Mesure avec extension du contexte.
.venv/bin/slm benchmark --checkpoint runs/experiment_001/sft/best.pt \
  --tokenizer data/tokenizer.json --prompt question.txt \
  --lengths 8192 16000 --rope-factor 2
```

## Exécuter les tests

La suite utilise des fichiers temporaires, des serveurs HTTP locaux et des scripts isolés. Le test d’intégration rejoue les scénarios, entraîne un tokenizer miniature et vérifie le transfert des poids entre les trois phases.

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest -v tests.test_pages tests.test_crawler tests.test_core tests.test_collection
.venv/bin/python -m unittest -v tests.test_training_pipeline tests.test_metrics tests.test_report
```
