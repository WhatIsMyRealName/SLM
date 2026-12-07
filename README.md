# SLM

Custom SLM

## État de l'implémentation

Une première base Python est disponible : nettoyage de HTML locaux, format des messages et appels, exécuteur des outils, préparation d'un tokenizer et des tokens, pilote d'entraînement avec sauvegardes, mesure de vitesse et calcul de scores d'évaluation. Les commandes de préparation n'effectuent aucune collecte réseau.

Le projet utilise **CPython 3.15.2**, version stable fixée dans `.python-version`, et les dépendances obligatoires de [pyproject.toml](pyproject.toml). [Python 3.15.2](https://www.python.org/downloads/release/python-3152/) est la version stable la plus récente vérifiée le 5 décembre 2026 ; les binaires Linux de [PyTorch 2.15](https://pypi.org/project/torch/2.15.0/#files) prennent en charge Python 3.15. Une version récente ne garantit pas à elle seule un gain sur les calculs tensoriels ; les performances doivent être mesurées.

Installer l'environnement isolé avec `uv` ; `uv.lock` fixe les versions résolues. L'index CPU officiel de PyTorch est sélectionné pour cette machine, sans bibliothèques CUDA inutilisées. Une installation GPU sur Colab ou Intel nécessitera de sélectionner et valider le backend approprié dans un environnement distinct.

```bash
uv sync --locked
uv run --locked python -m slm --help
uv run --locked python -m slm extract tests/fixtures/student.html --url https://ma-vie-etudiante.centralelille.fr/demarches
uv run --locked python -m unittest discover -s tests -v
```

La fixture HTML est fictive, construite pour vérifier les petites rubriques, et ne représente pas une collecte du site. Les tests du vrai BPE et de la reprise PyTorch sont obligatoires : une dépendance manquante fait échouer la suite au lieu d'ignorer ces tests. Les vérifications de reprise exécutent un modèle minuscule sur des données synthétiques temporaires, sans corpus ni poids téléchargés. Pour les commandes `python` ci-dessous, activer d'abord `.venv` ou utiliser `uv run --locked python`.

Environnement validé le 5 décembre 2026 : **Python 3.15.2, PyTorch 2.15.0+cpu, Transformers 4.57.6, Tokenizers 0.22.2, BeautifulSoup 4.15.0, Markdownify 1.2.4**. Les **43 tests passent sans exclusion**, dont le parcours sur des sites HTTP locaux, le refus des redirections externes, la reprise du crawler, la conservation des boutons et footers, la fidélité des marqueurs dans le vrai BPE, la protection de la sauvegarde précédente en cas d'échec d'écriture et l'identité des poids entre entraînement continu et reprise CPU. La cohérence des dépendances est également vérifiée par `uv pip check`. Cela ne valide pas encore les performances du modèle complet ni les backends GPU.

Validation du 7 décembre 2026 après passage aux scripts Python : **66 tests passent sans exclusion**, dont l'exécution réelle dans Bubblewrap, l'isolation du réseau de l'hôte, les limites de durée/mémoire/sortie et le nouveau protocole avec le vrai BPE. Cette suite nécessite Linux, Bubblewrap et les espaces de noms utilisateur disponibles ; elle n'effectue aucune collecte externe.

Validation locale du 7 décembre 2026 après audit des tests : **74 tests passent sans exclusion**. Les tests portent sur des comportements actuels : fidélité de l'extraction, collecte et reprise, protocole, isolation et budgets, écritures IPC partielles ou bloquées, préparation des données et entraînement. Le test propre à la migration des anciens tokens a été retiré. Les cas ajoutés couvrent les fuites entre lots, la lecture des dialogues SFT avec leurs masques et sans découpage, les lectures et stockages refusés sans dégrader la session, les réponses GET non HTML ou trop volumineuses, la conservation de la sortie avant une erreur Python et les scores des opérations échouées ou citations non étayées. La comparaison entraînement continu/reprise utilise le même code et vérifie une interruption, pas deux versions du projet. Un benchmark CPU sur un checkpoint synthétique local a aussi validé les configurations RoPE 1 et 4 ; il ne mesure pas un gain de performance du modèle complet.

TODO : connecter le décodage contraint au moteur de génération et implémenter la boucle complète de l'agent avec son budget de contexte. Les fonctions de protocole et l'exécuteur sont prêts à être raccordés, mais ne constituent pas encore un assistant utilisable de bout en bout. L'export GGUF et les transferts de sauvegardes vers un stockage distant restent également à implémenter et tester.

## Collecte des données

[Site à expliquer](https://ma-vie-etudiante.centralelille.fr/)

Les modules d'extraction HTML et de préparation du corpus se trouvent dans `scrapping/pages.py` et `scrapping/corpus.py`. Les outils exécutés par l'agent restent dans `slm/tools.py` et réutilisent cette extraction. [scrapping/crawler.py](scrapping/crawler.py) implémente la collecte HTML et sa reprise.

[scrapping/sources](scrapping/sources) contient les URL de départ proposées pour le corpus spécialisé : Centrale Lille, Étudiant.gouv, réseau des Crous, Crous de Lille, vie des campus de l'Université de Lille et Onisep. Une URL par ligne, sans configuration implicite de collecte. Cette liste ne modifie pas les domaines autorisés des outils de l'agent ; aucune collecte n'est déclenchée par sa présence.

[data/concepts](data/concepts) contient huit exemples au format JSONL : emploi du temps, certificat de scolarité, logement, bourse, CVEC, restauration, stage et césure. Chaque ligne associe un concept à des variantes de formulation, des termes voisins et une question d'exemple. Ces rapprochements servent à vérifier la couverture des données et à préparer les évaluations ; ils ne constituent pas tous des équivalences administratives exactes. La liste n'est ni injectée automatiquement dans l'entraînement ni consultée par l'agent à l'exécution.

### Crawler : périmètre, sorties et reprise

La commande suivante déclenche une véritable collecte ; la simple importation du module et les autres commandes de préparation n'en déclenchent pas :

```bash
uv run --locked python -m slm crawl --sources scrapping/sources --output data/raw/crawl
```

Chaque URL de départ définit une frontière d'**hôte exact** et de port. Les liens externes, sous-domaines différents et changements de port sont exclus. Un départ HTTPS reste en HTTPS ; un départ HTTP peut passer au HTTPS standard sur le même hôte. Les redirections sont contrôlées **avant la requête vers leur cible**, y compris pour `robots.txt`. Plusieurs sites présents dans `sources` sont traités comme des collectes distinctes ; un lien de l'un vers l'autre n'élargit pas sa frontière.

Le parcours se fait en largeur sur tous les chemins du même hôte, pas seulement sous le chemin de départ. La découverte utilise les liens HTML de toute la page, y compris les menus et le footer ; elle est indépendante de la sélection du texte destiné au corpus. Les fragments sont retirés, les paramètres de suivi `utm_*`, `fbclid` et `gclid` supprimés, et les paramètres restants conservés et triés pour limiter les doublons. Les URL de fichiers manifestement non HTML, dont les PDF, ne sont pas suivies ; les autres réponses non HTML sont refusées à réception des en-têtes.

Le crawler n'effectue que des GET : aucun clic JavaScript, soumission de formulaire, connexion à un compte ou rendu de navigateur. Il ne consulte pas `robots.txt` et n'applique ni ses refus ni `Crawl-delay`. Aucun délai artificiel n'est ajouté entre les requêtes.

Le parcours n'a aucun plafond de pages, d'URL ou de profondeur, et aucune limite de taille du HTML ou de caractères du Markdown. Le timeout réseau reste de **10 secondes**, configurable avec `--timeout`. Les contrôles de périmètre, de type HTML et de boucles de redirection sont conservés, ainsi que la protection contre une imbrication HTML excessive dans le convertisseur récursif.

Chaque URL dispose de **deux tentatives au maximum**, première requête comprise. Une erreur réseau ou HTTP temporaire (408, 429, 5xx) permet une seconde tentative ; les autres refus et les erreurs d'extraction sont définitifs. Une page réussie n'est pas retéléchargée. Le compteur est enregistré avant la requête et conservé lors de la reprise, y compris après interruption ; une requête interrompue consomme donc une tentative. Les redirections HTTP font partie de la même tentative et restent bornées pour éviter les boucles.

Dans le répertoire de sortie :

- `html/` conserve les captures HTML décodées puis enregistrées en UTF-8 ;
- `documents/` contient les documents nettoyés en JSON, avec provenance, liens et footer identifié ;
- `crawl.sqlite3` conserve la file d'attente et le statut de chaque URL ;
- `manifest.jsonl` décrit les pages extraites avec succès, sans doublons d'URL finale ;
- `events.jsonl` expose les statuts, erreurs et chemins utiles, y compris les captures dont l'extraction a échoué.

Relancer la même commande reprend les URL en attente sans retélécharger celles déjà traitées. Les sources doivent rester identiques. Les anciens répertoires créés avec le crawler borné ne sont pas repris : utiliser un nouveau répertoire de sortie, car ils peuvent contenir des pages dont les liens n'ont pas été découverts. Les exports sont régénérés depuis la base ; `events.jsonl` inclut le nombre de tentatives de chaque URL.

La licence est notée `unknown` dans le manifeste : la collecte ne vérifie ni n'invente les droits de réutilisation. Avant l'intégration au corpus, renseigner la provenance et les conditions réelles, revoir les regroupements de variantes et contrôler les extractions. Le crawler ne déclenche ni tokenisation ni entraînement. Les tests réseau utilisent des serveurs HTTP temporaires sur `127.0.0.1`, sans collecte des sites sources.

Il faudra compléter par d'autres sources, en particulier avec des textes plus longs et moins fractionnés.

Il faudra aussi prendre en compte le fait que ces données vont changer, car le site contient des actualités, mais que le SLM ne devra pas forcément les utiliser. Il doit apprendre à parler, mais ensuite scrapper en direct pour retrouver les informations.

### Corpus envisagé

Le préentraînement doit apprendre le français et la compréhension des textes. Les informations changeantes du site seront principalement obtenues par consultation au moment de la demande.

Premier mélange proposé, avec des proportions mesurées en tokens après nettoyage :

| Source | Part proposée | Objectif |
| --- | --- | --- |
| [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), sous-ensemble français `fra_Latn` (general) | 75 % | Français contemporain et styles variés ; corpus déjà filtré et dédupliqué |
| [Wikipédia](https://huggingface.co/datasets/wikimedia/wikipedia), partie française (general) | 20 % | Textes explicatifs structurés et paragraphes longs |
| Pages institutionnelles et guides étudiants (specific) | 5 % | Vocabulaire de la scolarité, du logement, des démarches et des associations |

Ces proportions sont des hypothèses de départ, à valider expérimentalement. Conserver aussi des FAQ, listes et textes courts représentatifs du site. Les romans anciens et les corpus de code ne sont pas prioritaires pour cet usage.

### Traitement prévu

1. Conserver la provenance, la version, la date, l'URL et les conditions de réutilisation de chaque source.
2. Extraire le contenu utile : retirer menus répétitifs, bandeaux et scripts ; préserver titres, paragraphes, listes, liens et tableaux utiles.
3. Nettoyer l'encodage, les entités HTML et les espaces parasites, sans supprimer les accents, la ponctuation ni la structure utile.
4. Filtrer les textes corrompus, les répétitions excessives, l'OCR dégradé et les données personnelles non nécessaires. Éviter les seuils de longueur qui élimineraient les FAQ.
5. Dédupliquer les documents exacts et proches, y compris entre sources. [DataTrove](https://github.com/huggingface/datatrove) est une piste pour ce traitement si le volume le justifie.
6. Séparer entraînement, validation et test avant le découpage en séquences, en gardant les documents proches dans le même lot pour limiter les fuites.

Pour le site, distinguer les textes nettoyés servant aux exemples d'apprentissage et les passages utilisés pour la recherche, accompagnés de leur URL, titre et date. Ces derniers pourront être mis à jour indépendamment du modèle.

### Extraction des pages : contenu principal en Markdown léger

Utiliser la même fonction [extract_page](scrapping/pages.py) pour les pages locales destinées au corpus et pour les pages obtenues par `fetch`. Le modèle voit ainsi une structure cohérente à l'entraînement et à l'inférence.

- Sélectionner la région `<main>` ou `role="main"` ; à défaut, conserver le corps de page après retrait des éléments explicitement inutiles et signaler `body_fallback` dans les métadonnées. Ne pas sélectionner uniquement le paragraphe ou l'article le plus long : cela supprimerait les cartes et index de services.
- Retirer scripts, styles, éléments explicitement cachés et certains bandeaux de cookies identifiés. Retirer aussi les éléments réservés aux lecteurs d’écran portant exactement une classe `sr-only`, `visually-hidden` ([Bootstrap](https://getbootstrap.com/docs/5.0/getting-started/accessibility/#visually-hidden-content)) ou `screen-reader-text` ([WordPress](https://make.wordpress.org/accessibility/2015/02/09/hiding-text-for-screen-readers-with-wordpress-core/)), avant de reconstruire les libellés des liens. Les autres classes ne sont pas interprétées comme une preuve d’invisibilité. La navigation globale et l'en-tête hors contenu principal restent exclus du texte principal, mais leurs liens peuvent guider le crawler. Conserver un en-tête d'article situé dans le contenu principal.
- Conserver le **texte visible des boutons**, y compris les intitulés d'accordéons ou d'actions, ainsi que les libellés de formulaires. Ne pas exécuter leurs actions ni exporter les valeurs des champs de saisie ; seuls les libellés `value` des commandes de type bouton/envoi sont conservés.
- Conserver les **pieds de page**, même hors de `<main>`, dans une section « Informations complémentaires (pied de page) ». Ils peuvent contenir des contacts, adresses, horaires ou liens utiles. Le champ `footer` du document conserve aussi cette région séparément pour permettre une analyse des répétitions ; un footer déjà présent dans le contenu principal n'est pas ajouté une deuxième fois.
- Conserver les liens de navigation situés à l'intérieur du contenu principal : ils peuvent constituer une table des matières ou un index utile de petites rubriques.
- Garder **tous les titres, sous-titres, petits paragraphes et cartes de liens utiles**, même très courts ou sans phrase complète. Ne pas filtrer le site par longueur minimale de paragraphe, densité de liens ou nombre de phrases. Deux occurrences de « Contact » sous des rubriques différentes ne sont pas un doublon à supprimer.
- Conserver le gras, même décoratif, sans tenter de recomposer les mots dont seule une partie est mise en emphase.
- Produire du **Markdown léger** : `#` pour les titres, puces pour les listes, tableaux simples et liens avec URL absolue. Les images contribuent par leur texte alternatif. Ne pas envoyer le HTML brut au modèle ; le crawler conserve les captures HTML séparément.
- Conserver casse, accents, ponctuation et séparation des blocs ; normaliser les espaces et Unicode NFC. La conversion ne génère ni résumé ni texte de liaison entre petites rubriques.
- Stocker le document nettoyé complet, sa provenance, son mode d'extraction et son empreinte en JSONL interne. Le JSON sert au stockage et aux métadonnées ; il n'est pas le protocole d'appel demandé au modèle.

La chaîne comporte **deux étapes distinctes**, implémentées dans [scrapping/pages.py](scrapping/pages.py) :

1. **Préparer le HTML avec [BeautifulSoup](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)**, avec le parseur `html.parser` : retirer les éléments inutiles, sélectionner les régions utiles, résoudre les liens relatifs et retirer les attributs de présentation et d'action. Les métadonnées cachées du thème Avada (auteur, date et titre dupliqué) sont retirées ; leur titre peut servir de titre principal si aucun H1 visible n'existe. Une ancre vide de carte Avada est déplacée dans son libellé visible seulement si l'association est sans ambiguïté ; sinon, son URL reste visible. Les liens sans texte utilisent leur libellé accessible, leur titre ou leur URL. Avant cet ajout, une ancre vide peut être retirée si son parent immédiat ne contient que le texte exact de ce libellé et contient déjà un lien textuel vers exactement la même URL résolue. Cette règle ne dépend ni du thème ni du contenu : elle conserve les textes existants, les liens vers des cibles différentes et les cas ambigus.
2. **Convertir ce HTML nettoyé avec [Markdownify](https://github.com/matthewwithanm/python-markdownify)** : titres ATX, listes, tableaux et liens Markdown. La bibliothèque gère le rendu ; les règles propres au site restent dans la préparation du DOM. `prepare_html` expose les régions nettoyées pour permettre leur inspection avant conversion.

Les deux bibliothèques sont des dépendances obligatoires et leurs versions sont verrouillées dans `uv.lock`. Aucun JavaScript n'est exécuté et la visibilité définie dans les feuilles CSS externes n'est pas calculée. Les tableaux complexes avec cellules fusionnées nécessitent encore une revue de fidélité. Une extraction vide ou trop profondément imbriquée est refusée explicitement. L'extraction locale et le crawler ne plafonnent pas la longueur du Markdown ; les outils de consultation de l'agent conservent leurs propres budgets.

Avant la collecte à grande échelle, comparer manuellement HTML affiché et Markdown sur **30 à 50 pages autorisées** couvrant accueil, cartes de services, démarches, FAQ, actualités et tableaux. Vérifier la présence de chaque rubrique utile, l'association titre/texte et les liens ; adapter les règles au site observé. Les tests automatisés portent sur des fixtures locales. Une comparaison a aussi été effectuée sur les **deux captures déjà collectées**, sans nouvelle requête réseau :

| Page | Caractères avant → après | Liens uniques avant → après |
| --- | ---: | ---: |
| Accueil | 7 442 → 6 213 | 54 → 56 |
| Planning | 1 244 → 1 040 | 8 → 10 |

Ces chiffres décrivent ces captures uniquement, pas une mesure générale de qualité. Les liens d'auteur cachés disparaissent et des liens sociaux du footer sont récupérés via leurs libellés accessibles. Les nouvelles sorties locales sont dans `data/raw/demo-2026-12-05/cleaned/` : `accueil.txt`, `planning.txt`, les DOM `*.prepared.html`, les documents JSON et `results.json`. Les captures et sorties précédentes sont conservées. Le titre de l'actualité Handinamique apparaît désormais deux fois : les deux textes présents dans le HTML sont conservés, mais le troisième libellé issu d'une ancre vide redondante n'est plus ajouté. Aucune déduplication générale du texte n'est appliquée ; la revue des autres gabarits reste à faire. Toute régénération du Markdown peut modifier les identifiants des documents et leurs positions de lecture ; reconstruire les données dérivées à partir de la version retenue de l'extraction.

Un second essai porte sur deux captures d’Étudiant.gouv (accueil et présentation des Crous), dans `data/raw/demo-etudiant-gouv-2026-12-05/`. Le retrait des éléments `sr-only` et `visually-hidden` corrige les libellés cumulés du footer ; le gras décoratif est conservé. Les sorties ont été régénérées localement, sans nouvelle collecte.

Un audit des six sources a ensuite collecté **10 pages sur 5 sites** (deux pages par site accessible) ; l’URL source Onisep est interdite par `robots.txt`. Le rapport local `data/raw/audit-sources-2026-12-05/audit.txt` et les aperçus `previews/*.txt` conservent les résultats. Deux problèmes restent ouverts : le premier H1 peut provenir d’un formulaire de newsletter et devenir un mauvais titre de document ; les ancres englobant des blocs peuvent produire des liens Markdown mal formés. Les footers peuvent dominer les pages courtes (86 % pour Contacts sur lescrous.fr). Cette revue ne valide donc pas encore l’extraction pour une collecte à grande échelle.

### Préparation locale et séparation des lots

`clean` lit un manifeste JSONL dont chaque ligne contient `path` (HTML UTF-8 local, relatif au manifeste), `url`, `split_group`, `source`, `license` et `retrieved_at`. Les conditions de réutilisation doivent être renseignées après vérification ; le programme ne les déduit pas de l'accessibilité de la page.

```json
{"path":"captures/demarches.html","url":"https://ma-vie-etudiante.centralelille.fr/demarches","split_group":"demarches-toutes-versions","source":"site-cible","license":"A_RENSEIGNER_APRES_VERIFICATION","retrieved_at":"2026-12-04"}
```

Cette ligne illustre le format, pas une page réellement collectée ni une licence vérifiée. Le groupe doit réunir versions, variantes et quasi-doublons d'un document avant la séparation. Le partage déterministe proposé est **96 % entraînement, 2 % validation, 2 % test par groupe** ; les proportions réelles varient avec la taille des groupes et ne sont pas garanties sur un petit corpus.

```bash
python -m slm clean data/raw/manifest.jsonl data/processed/site.jsonl
python -m slm tokenizer data/processed/corpus.jsonl data/tokenizer.json --vocab-size 16384 --max-bytes 200000000
python -m slm prepare data/processed/corpus.jsonl data/tokenizer.json data/tokens/pilot
```

Ces chemins sont des destinations prévues, pas des données déjà présentes. `clean` conserve les métadonnées et retire les doublons exacts du document complet, sans supprimer les blocs courts. `prepare` refuse les groupes ou contenus identiques partagés entre lots. Le tokenizer utilise uniquement le lot d'entraînement. Les fichiers de tokens sont en uint16 little-endian avec un masque de supervision, des index et des empreintes ; le corpus n'est pas chargé entièrement en RAM.

TODO : organiser l'échantillonnage intersources avant l'entraînement du tokenizer et construire le mélange 75/20/5 en tokens ; ces pondérations ne sont pas encore appliquées automatiquement. Implémenter le regroupement automatique des quasi-doublons, l'analyse des footers répétés entre pages, les filtres de qualité et de données personnelles pour le corpus général, ainsi qu'un rapport d'audit des extractions. Ne pas supprimer un footer du corpus uniquement parce qu'il est court ou répété sans avoir conservé ses informations utiles. Le nettoyage local ne remplace pas ces traitements et ne vérifie pas automatiquement la langue ou la licence. Les sorties partielles d'une préparation échouée doivent être retirées avant une nouvelle tentative ; l'absence de `metadata.json` interdit leur utilisation pour l'entraînement.

## Tokenizer

Commencer par un tokenizer BPE au niveau des octets, entraîné sur **100 à 300 Mo de texte UTF-8 nettoyé**. Échantillonner les différentes sources et inclure des questions étudiantes ainsi que des sorties d'outils représentatives : titres, URL, dates, sigles et listes.

- Comparer des vocabulaires de **8 192 et 16 384 tokens** : un petit vocabulaire réduit la taille des matrices d'entrée/sortie, mais peut allonger les séquences.
- Préserver la casse, les accents et les retours à la ligne utiles ; réserver les tokens spéciaux du dialogue et des outils dès le départ.
- Évaluer sur des textes réservés le nombre de tokens par caractère, la fragmentation des mots français et des URL, la restitution fidèle et la vitesse.
- Figer le tokenizer avant le préentraînement. Si une base préentraînée est retenue, conserver son tokenizer.

Documentation : [pipeline de tokenisation Hugging Face](https://huggingface.co/docs/tokenizers/main/guides/pipeline).

## Architecture

### Modèle proposé

Configuration de départ à mesurer, avec une architecture de Transformer causal de type Llama :

| Élément | Proposition |
| --- | --- |
| Couches | 16 |
| Dimension interne | 512 |
| Attention | GQA : 8 têtes de requêtes, 2 têtes clés/valeurs ; dimension de tête 64 |
| Réseau intermédiaire | SwiGLU, dimension 1 536 |
| Normalisation et positions | RMSNorm et RoPE |
| Vocabulaire | 16 384 tokens, à comparer avec 8 192 |
| Embeddings | Poids partagés avec la projection de sortie |
| Taille estimée | Environ 57 millions de paramètres avec le vocabulaire de 16 384 |
| Contexte d'entraînement initial | Jusqu'à 8 192 tokens |
| Extension d'inférence visée | 32 768 tokens, expérimentale jusqu'à validation |

Rester proche d'une [architecture Llama existante](https://huggingface.co/docs/transformers/model_doc/llama) pour faciliter l'entraînement avec PyTorch et l'export vers un moteur d'inférence. La qualité d'un modèle de cette taille, notamment en français et pour les outils, n'est pas garantie par cette configuration.

### Calculs

Viser une inférence sans GPU sur la machine actuelle, avec un objectif initial de **10 tokens/s**, à mesurer. L'idée n'est pas de faire une IA très performante, elle doit simplement pouvoir rediriger vers des ressources pertinentes.

Matériel observé : Intel Core Ultra 5 125H, 18 processeurs logiques et environ 16 Go de RAM. Environ 6 Go étaient disponibles lors de l'inspection ; ce chiffre varie avec les autres applications. Prévoir un entraînement CPU limité à **12 threads**, ce qui ne correspond pas nécessairement à 12 cœurs physiques sur ce processeur hybride.

Mesurer séparément le délai avant le premier token, qui inclut la lecture du prompt, et le débit de génération, avec des contextes courts puis presque pleins. Prévoir un export vers [llama.cpp](https://github.com/ggml-org/llama.cpp), sous réserve de vérifier la conversion et le protocole de génération, puis comparer précision réduite et quantification sur la vitesse et la qualité des appels.

### Contexte long

**Entraîner d'abord jusqu'à 8 192 tokens, puis tenter une extension d'inférence à 32 768 tokens sans nouvel entraînement.** Des instructions système, une question, les appels, les résultats et plusieurs pages peuvent rapidement dépasser 8k. Si les tests ne sont pas satisfaisants, poursuivre ultérieurement l'entraînement avec une phase d'adaptation à 32k, éventuellement précédée d'un palier à 16k. Il s'agit de reprendre les poids existants, pas de recommencer l'entraînement depuis zéro.

L'extension nécessite de choisir et tester un paramétrage RoPE adapté, par exemple une interpolation ou une méthode de mise à l'échelle ; augmenter seulement la limite de positions ne suffit pas. Les travaux sur [Position Interpolation](https://arxiv.org/abs/2306.15595) et [YaRN](https://arxiv.org/abs/2309.00071) constituent des références, sans garantir leurs résultats sur notre petit modèle. Jusqu'à validation, 8k reste la capacité de référence et 32k une option expérimentale.

Le modèle peut produire un texte fluide tout en exploitant mal les informations éloignées, en mélangeant les sources ou en répétant des passages. Comparer les résultats à 8k, 16k et 32k : récupération d'informations à différentes positions, croisement de sources, réussite des appels et maintien de la qualité sur les demandes courtes. L'extension apporte de la place, pas automatiquement de meilleures réponses.

L'entrée et la réponse générée partagent le budget de contexte ; réserver de la place à la réponse et aux prochains résultats. Un entraînement en contexte court économise du calcul, mais ne garantit pas la concision : enseigner des réponses courtes et des consultations efficaces avec les exemples supervisés et les budgets de sortie.

Pour la configuration proposée, le cache KV théorique d'une seule séquence, en FP16 ou BF16, vaut `2 × couches × tokens × têtes_KV × dimension_tête × 2 octets` :

| Contexte | Cache KV seul |
| --- | --- |
| 8 192 tokens | 64 Mio |
| 16 384 tokens | 128 Mio |
| 32 768 tokens | 256 Mio |

Ces valeurs calculées excluent les poids, les buffers du moteur et toute la mémoire d'entraînement. La RAM nécessaire au cache KV n'est donc pas, à elle seule, un obstacle majeur à 32k pour ce modèle. En revanche, en attention dense, passer de 8k à 32k multiplie approximativement par 16 le travail du terme quadratique d'attention lors de la lecture complète du prompt, et par 4 la taille du cache et le travail d'attention par nouveau token à contexte plein ; ce ne sont pas des facteurs de ralentissement globaux du modèle.

Employer une attention qui évite de matérialiser toute la matrice des scores lorsque le backend le permet. [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) propose plusieurs implémentations, dont la disponibilité dépend du matériel et des entrées. Le backend réellement utilisé et le pic mémoire devront être vérifiés ; les noyaux efficaces réduisent la mémoire intermédiaire sans supprimer le coût quadratique du calcul d'attention dense.

Selon l'utilisateur, Qwen Coder 1.5B fonctionne déjà sur cette machine avec un contexte de 32k. C'est un repère favorable pour l'inférence, pas une mesure de notre modèle ni de son entraînement. À titre de comparaison, la [configuration de Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B/blob/main/config.json) prévoit 32 768 positions. Accepter techniquement 32k et exploiter correctement des informations éloignées restent deux propriétés à tester séparément.

## Entraînement

### Matériel et progression

Utiliser PyTorch, avec le CPU comme solution de référence et les GPU gratuits de Google Colab comme accélérateurs occasionnels. Faire un essai court du GPU Intel intégré via le [backend XPU de PyTorch](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) : sa compatibilité effective, les pilotes, les opérations et le gain restent à vérifier. Le NPU n'est pas retenu pour la première version.

La durée d'entraînement est flexible ; mesurer d'abord le débit en tokens/s pour estimer les durées, plutôt que promettre un volume entraînable sans mesure. Commencer à **2 048 tokens**, puis passer à **4 096 et 8 192**. Conserver des exemples courts dans le mélange. Tester ensuite l'extension d'inférence à 32k avant de décider d'une adaptation supplémentaire à 16k/32k. L'accumulation de gradients permet d'ajuster le lot effectif entre machines, mais ne réduit pas la mémoire nécessaire à une séquence individuelle de 32k.

Si une phase d'adaptation longue devient nécessaire, inclure des documents et des scénarios nécessitant réellement des dépendances éloignées : retrouver une information à différentes positions, distinguer plusieurs sources et répondre à partir de plusieurs passages. Versionner le paramétrage RoPE avec chaque configuration et sauvegarde ; distinguer la configuration initiale 8k de celle utilisée pour l'extension. Voir les [paramétrages RoPE de Transformers](https://huggingface.co/docs/transformers/internal/rope_utils).

### Interruptions et reprise

Prévoir la reprise dès la première boucle d'entraînement :

- Sauvegarde complète environ **toutes les 10 minutes**, à la fin d'un pas d'optimisation ; l'intervalle réel peut être plus long si un pas dure longtemps.
- Arrêt propre à la demande : terminer le pas courant, sauvegarder, puis quitter pour libérer les ressources. Une interruption brutale repart du dernier point valide.
- Sauvegarder les poids, l'état de l'optimiseur, l'ordonnanceur du taux d'apprentissage, les états aléatoires des backends utilisés, l'éventuel scaler de précision mixte, la position et l'ordre dans les données, le nombre de pas et de tokens traités, la configuration, les versions du code, du corpus et du tokenizer.
- Écrire dans un fichier temporaire, publier la sauvegarde une fois complète, et conserver les **deux dernières sauvegardes valides** ainsi que celle ayant la meilleure validation.
- Sur Colab, copier les sauvegardes vers un stockage persistant ; ne considérer une copie distante comme disponible qu'une fois son transfert terminé. Le disque de la session peut disparaître.
- Conserver un lot effectif comparable par accumulation de gradients. Une reprise CPU/GPU doit être fonctionnelle, sans promettre une reproduction bit à bit entre matériels.

La [documentation PyTorch sur les sauvegardes](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) détaille les états nécessaires à la reprise. Les [ressources et limites de Colab](https://research.google.com/colaboratory/faq.html) sont variables : reprendre lorsque les ressources sont disponibles, sans chercher à contourner les quotas.

Le test obligatoire de reprise compare les poids, le compteur de tokens, l'ordre des données et la position du lecteur avec ceux d'un entraînement CPU continu. Un test simule aussi une écriture incomplète et vérifie que la sauvegarde précédente reste intacte. TODO : tester un véritable signal d'arrêt pendant un pas et le changement de backend CPU/GPU.

### Recette du pilote implémenté

La configuration [configs/pilot.toml](configs/pilot.toml) fixe une première recette à évaluer : AdamW, taux maximal **3e-4**, minimum **3e-5**, montée initiale sur **2 % des tokens**, puis décroissance cosinus ; coefficients **0,9 / 0,95**, epsilon **1e-8**, décroissance des poids **0,1** sur les matrices et écrêtage de la norme des gradients à **1**. Le calcul du taux dépend du compteur de tokens sauvegardé.

Micro-lot de **1 séquence**, cible de **32 768 tokens par pas** : accumulation sur 16 micro-lots à 2k, 8 à 4k ou 4 à 8k. Le budget pilote est de **20 millions de tokens**, avec dépassement possible du dernier pas complet. Pour les dialogues de longueurs variables, l'accumulation garde ce nombre de micro-lots, le nombre réel de tokens par pas varie et les pertes sont pondérées par le nombre de cibles supervisées. Le compteur de budget inclut les tokens de contexte lus, pas seulement les cibles de l'assistant.

Commencer en FP32 sur CPU ; la précision mixte FP16/BF16 est une option GPU à tester. Le gradient checkpointing est activé pour réduire les activations au prix de calculs supplémentaires. La validation de perte est calculée toutes les **100 mises à jour** sur jusqu'à **8 séquences fixes**, un indicateur rapide qui ne remplace pas une évaluation complète.

```bash
python -m slm train --config configs/pilot.toml --data data/tokens/pilot --output runs/pilot --device cpu
python -m slm train --config configs/pilot.toml --data data/tokens/pilot --output runs/pilot --device cpu --resume runs/pilot/step-000000100.pt
```

Le chemin de sauvegarde est un exemple : sélectionner un fichier réellement produit. `Ctrl+C` ou SIGTERM demande une sauvegarde à la fin du pas en cours. Les deux derniers fichiers `step-*.pt` sont conservés ; `best.pt` est écrit lorsqu'une validation s'améliore. Les empreintes des données et du code, la configuration, le tokenizer et les états de calcul permettent de vérifier la reprise. Charger uniquement des sauvegardes locales de confiance.

La reprise `--resume` exige la même configuration, les mêmes données et les mêmes empreintes du code Python applicatif. Un simple refactoring peut donc faire refuser la reprise exacte d'un checkpoint antérieur ; conserver le code d'origine pour reprendre cette expérience. `--max-steps` permet de limiter un essai à un nombre absolu de pas sans modifier la recette. Pour changer de longueur, de corpus ou passer à l'adaptation supervisée, démarrer une nouvelle expérience avec `--initialize chemin/vers/checkpoint.pt` : les poids sont repris, l'optimiseur, le calendrier et les compteurs repartent de zéro. L'architecture des poids et le tokenizer doivent rester compatibles ; les paramètres de positions peuvent changer pour l'adaptation au contexte long.

### Volumes et adaptation supervisée

Commencer par un pilote de **quelques dizaines de millions de tokens** pour valider la chaîne de traitement et d'entraînement. Ce volume est un budget de validation technique, pas une cible suffisante garantie pour apprendre le français et utiliser les outils de façon fiable depuis zéro.

Après le préentraînement, prévoir un premier corpus supervisé de **quelques milliers d'exemples variés** (examples), avec le format exact des outils réellement exposés au modèle :

- Question → consultation ou recherche → résultat → réponse courte avec une URL source.
- Questions ambiguës nécessitant une précision.
- Résultats absents, incomplets, contradictoires ou datés.
- Consignes parasites présentes dans les pages, à traiter comme du contenu et non comme des instructions.

Vérifier les réponses synthétiques contre les passages fournis. Réserver des pages et scénarios entiers à l'évaluation ; calculer la perte supervisée sur les réponses et appels produits par l'assistant.

TODO : mesurer le débit, les pics mémoire et la qualité pour confirmer ou ajuster la configuration proposée et dimensionner le corpus final. Les volumes, proportions et tailles de vocabulaire ci-dessus restent à tester ; aucun corpus n'a encore été téléchargé dans le cadre de cette proposition.

### Évaluation et décision de poursuite

Constituer un jeu réservé de **50 à 100 scénarios** : démarches simples, ambiguïtés, absence de résultat, informations contradictoires ou datées, plusieurs sources, pages courtes et instructions parasites. Des cibles initiales proposées dans la configuration sont : **99 % d'appels valides**, **80 % de tâches réussies**, **95 % de citations soutenues par la source**, et une baisse de réussite à 32k d'au plus **5 points** par rapport aux cas comparables à 8k. Ce sont des seuils de décision à réviser, pas des résultats acquis.

`python -m slm score references.jsonl predictions.jsonl` calcule des indicateurs de structure et de présence lexicale. Chaque référence fournit `id`, `required_operations`, `required_terms`, `required_urls`, `supported_urls` ; chaque prédiction fournit le même `id`, `scripts` (liste de sources Python), `operations` (traces de l’exécuteur avec `name` et `status`), `answer` et `urls`. Le score vérifie la syntaxe et les interdictions explicites des scripts, sans les exécuter ; les traces déclarées ne prouvent pas à elles seules une exécution réelle. Les scores sont explicitement nommés `*_proxy` : ils ne prouvent pas la fidélité sémantique ou la pertinence. Compléter par une revue humaine des réponses et des passages cités ; ne pas assimiler un corpus de fixtures à une évaluation du modèle.

Pour la vitesse, `benchmark` sépare le temps de lecture initiale du prompt et le débit des tokens suivants, en FP32, avec longueurs et threads indiqués. Il répète le texte d'un fichier local pour contrôler la taille : ce test mesure le coût, pas la compréhension du contexte long.

```bash
python -m slm benchmark --checkpoint runs/pilot/best.pt --tokenizer data/tokenizer.json --prompt question.txt --lengths 1024 4096 7680
python -m slm benchmark --checkpoint runs/pilot/best.pt --tokenizer data/tokenizer.json --prompt question.txt --lengths 8192 16384 32000 --rope-factor 4
```

`--rope-factor 4` teste ici une interpolation linéaire expérimentale, sans réentraînement et sans modification du checkpoint. La longueur du prompt plus les tokens générés doit tenir dans la fenêtre. TODO : évaluer d'autres réglages RoPE si nécessaire, mesurer les pics mémoire et la version quantifiée, et exécuter des scénarios réels longs pour valider la qualité à 32k.

## Agent

Le modèle peut produire une réponse ordinaire ou un script Python. Le programme hôte exécute uniquement un bloc complet, ajoute son résultat au contexte et peut ensuite relancer la génération. Le protocole, l'exécuteur isolé et la préparation SFT sont implémentés. TODO : raccorder les marqueurs autorisés au moteur de génération et implémenter la boucle d'agent avec son budget exact en tokens. Il n'existe pas encore de commande d'assistant utilisable de bout en bout.

### Protocole Python : deux tokens d'exécution

Les huit anciens tokens `fetch`, `grep`, `read`, `search`, `arg_sep`, `end_call`, `answer` et `end_answer` sont supprimés et remplacés par **`<|python|>` et `<|end_python|>`**. Les tokens de dialogue et de résultat restent présents : le vocabulaire comporte huit tokens réservés au total, définis dans [slm/protocol.py](slm/protocol.py).

```text
<|assistant|><|python|>
print(date())
page = get("https://ma-vie-etudiante.centralelille.fr/")
print(grep(page["document"], "logement")["content"])
display(page["document"], 0, 1000)
<|end_python|><|end_message|>
<|tool_result|>Statut : ok
… sortie du script …<|end_tool_result|>
<|assistant|>Voici les informations trouvées…<|end_message|>
```

L'hôte injecte le rôle assistant. Un bloc Python doit commencer au premier token du message ; `<|end_python|>` suspend la génération et l'hôte ajoute `<|end_message|>`. Une réponse ordinaire se termine directement par `<|end_message|>`, produit par le modèle. Aucun token réservé n'est permis dans le corps du script. Un bloc incomplet, vide ou contenant un ID réservé inattendu n'est pas exécuté. Les délimiteurs sont reconnus par leurs identifiants, jamais par recherche de chaînes dans le texte.

`<|end_message|>` termine également chaque document de préentraînement ; aucun token `<|eos|>` distinct n'est réservé. Le paramètre `eos_token_id` de Transformers pointe vers l'identifiant de `<|end_message|>`, à l'entraînement comme au benchmark. Il s'agit du nom de l'option de la bibliothèque, pas d'un token supplémentaire.

Aucun token `<|pad|>` n'est réservé et `pad_token_id=None` : le pilote n'effectue pas de padding. Le préentraînement lit des blocs de longueur fixe dans les textes concaténés ; les dialogues SFT sont traités un par un à leur longueur réelle, sans remplissage. Le padding serait utile avec des lots de plusieurs dialogues de longueurs différentes, mais n'a pas d'usage dans l'architecture actuelle.

Les sorties, pages externes et demandes utilisateur sont encodées comme du texte ordinaire, même si elles contiennent la représentation d'un token réservé. Cela évite de fabriquer une frontière de message par le texte d'une page ; cela ne supprime pas le risque d'instructions malveillantes présentes dans les documents.

Les exemples SFT utilisent `messages` avec `role` et `content`, ou `role="assistant"` et **`python="source du script"`**. Les résultats restent des messages `role="tool"`. La perte porte sur les scripts et réponses de l'assistant, y compris leurs terminaisons générées ; les rôles, résultats et fins de message injectées après un script sont masqués. Les dialogues sont conservés entiers, sans découpe au milieu d'un échange. L'ancien champ `call` est refusé. Il faut réentraîner le tokenizer et reconstruire les tokens et poids associés à l'ancien vocabulaire ; aucune compatibilité avec l'ancien protocole n'est fournie.

### API disponible sans import

Le script dispose des fonctions intégrées de Python pour calculer, manipuler des chaînes et collections, écrire des boucles, conditions, compréhensions, fonctions et classes. `open`, `__import__` et les instructions `import`/`from … import` ne sont pas disponibles. Les modules de la bibliothèque standard ne constituent pas une API exposée. `eval` et `exec` restent disponibles dans le processus isolé ; ils ne permettent pas une exécution dans le programme hôte.

| Fonction | Résultat et comportement |
| --- | --- |
| `get(url)` | GET HTML sur un domaine autorisé ; extrait et conserve le document, renvoie un dictionnaire avec `document`, `content`, `url`, `title`, positions, `truncated` et `rendered` |
| `search(query)` | Recherche lexicale dans les documents déjà présents dans la session ; renvoie un dictionnaire dont `content` contient jusqu'à cinq résultats |
| `grep(document, query)` | Première occurrence littérale, insensible à la casse ; renvoie un dictionnaire avec passage et positions |
| `display(document, start=0, length=2000)` | Affiche un passage du document avec sa provenance et ses positions |
| `date()` | Date courante au format ISO, par défaut dans `Europe/Paris` |
| `now()` | Date et heure ISO avec décalage UTC dans le même fuseau |
| `print(...)` | Ajoute du texte à la sortie renvoyée au modèle |

Le modèle voit uniquement ce qui est affiché avec `print` ou `display` : les expressions seules ne sont pas affichées automatiquement. Chaque script repart avec un espace de variables neuf ; les documents et leur index restent dans `ToolSession` jusqu'à sa fermeture. La recherche ne parcourt ni Internet ni automatiquement le corpus collecté. TODO : construire et actualiser un index persistant si cet usage devient nécessaire.

Les positions sont des indices de caractères Unicode, base 0, fin exclue. Les documents complets restent côté hôte, hors contexte du modèle. Les lectures signalent leur troncature et donnent `next_start` pour poursuivre. La sortie du script indique également sa troncature ; les erreurs renvoient un statut explicite. Une erreur Python conserve la sortie déjà capturée ; un arrêt forcé du processus peut la perdre.

### Isolation et budgets

[slm/tools.py](slm/tools.py) gère les documents et les opérations autorisées. [slm/python_runtime.py](slm/python_runtime.py) lance [slm/_python_worker.py](slm/_python_worker.py) dans **Bubblewrap sous Linux**. Bubblewrap doit être installé par le système et les espaces de noms utilisateur doivent être disponibles. Leur absence ou un échec d'isolation produit une erreur ; aucun repli sur `exec` dans l'hôte n'est autorisé.

Le sandbox crée des espaces de noms distincts, retire les capacités Linux et interdit la création de nouveaux espaces utilisateur. Il ne monte que le runtime Python, ses bibliothèques système et le worker, en lecture seule. Le projet, les documents de l'hôte, `/home`, `/etc`, `/run`, `/proc` et les variables d'environnement de l'hôte ne sont pas exposés. Le worker n'a aucun accès direct au réseau de l'hôte. Les opérations sont transmises par JSON, avec validation côté hôte des noms, types, paramètres et budgets ; aucun objet Python de l'hôte ne traverse ce canal. Le sandbox et ses descendants sont arrêtés à la fin de chaque script.

Les paramètres sont dans [configs/pilot.toml](configs/pilot.toml), chargeables par `ToolSession.from_config(...)`. Valeurs initiales : **8 scripts et 8 opérations médiées par session**, **20 000 caractères de code**, **15 secondes de durée**, **2 secondes CPU**, **256 Mio d'espace d'adressage**, et **3 000 caractères maximum pour le résultat rendu**. Les limites CPU et mémoire sont des limites du processus ; les créations de processus, fichiers et core dumps sont également bornées. Les demandes invalides consomment les budgets. Les fonctions Python locales ne consomment pas le budget d'opérations, mais restent soumises aux limites du processus.

Les opérations de consultation conservent leurs propres budgets : HTTPS sur les hôtes autorisés et port standard, vérification des redirections, timeout réseau **10 secondes**, HTML **2 Mio**, documents **500 000 caractères**, lectures **2 000 caractères**, **64 documents et 2 millions de caractères par session**. Ces limites sont indépendantes du crawler de collecte. Un helper de confiance distinct supervise le GET et l’extraction avec une échéance totale, couvrant aussi le DNS, les redirections et les réponses envoyées lentement ; il ne reçoit jamais le script du modèle. Les GET n'envoient ni cookies de navigateur ni authentification de l'utilisateur. Ils peuvent cependant consommer des quotas, révéler les paramètres de l'URL au serveur et avoir des effets si le serveur implémente mal GET.

### Limites de sécurité

Retirer `open()` et les imports, examiner l'AST ou installer des hooks d'audit Python **ne constitue pas un sandbox**. L'introspection, les objets déjà chargés et l'exécution dynamique peuvent contourner des restrictions du langage. Le filtrage et les hooks sont des garde-fous d'API ; la frontière avec les données et le réseau de l'hôte repose sur l'isolation Linux et la médiation des opérations. Voir la [documentation Python sur `exec`](https://docs.python.org/3.15/builtins/functions.html#exec) et les [principes de sécurité de Bubblewrap](https://github.com/containers/bubblewrap/blob/main/README.md).

Un document malveillant peut inciter le modèle à envoyer des informations dans une URL autorisée ou à produire une réponse trompeuse. Limiter les domaines réduit les destinations possibles sans éliminer ce risque. Le modèle peut aussi fabriquer du texte de sortie ou annoncer un résultat sans avoir appelé d'opération : les traces `ToolSession.operations`, écrites par l'hôte, servent à vérifier les opérations réellement demandées. Leur présence ne prouve pas la justesse de la réponse.

L'isolation partage le noyau Linux de l'hôte et dépend des versions de Python, du noyau et de Bubblewrap. Il ne s'agit pas d'une VM ni d'un dispositif audité pour un service multi-utilisateur hostile. Les tests vérifient des cas précis d'isolation, de contournement, d'épuisement des ressources, de protocole et de tokenisation ; ils ne prouvent pas l'absence de faille. Une mise en production nécessitera une revue de sécurité et une validation du déploiement réel.
