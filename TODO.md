# SLM étudiant — feuille de route

État au 15 décembre 2026. L’assistant doit comprendre une demande en français, consulter les sources utiles et donner une réponse courte, datée si nécessaire, avec des liens vérifiables.

- `[x]` indique un élément livré ou un essai réalisé dans les conditions précisées.
- `[ ]` indique un travail restant. **À décider** signale un choix ouvert et **Conditionnel** une étape qui dépend des résultats précédents.

Les [commandes du projet](README.md) s’exécutent depuis la racine. Les données, les tests de collecte et les recettes sont préparés. Le tokenizer définitif, la collecte générale et les poids réels restent à produire. Les captures d’audit ne sont pas automatiquement intégrées au corpus.

**Prochaine étape.** Vérifier les conditions d’accès et de réutilisation des sources envisagées, puis consigner les décisions par source avant la collecte du pilote. Les tranches distantes de 100 lignes et les pages d’audit ont servi aux essais techniques.

### Revue du 15 décembre 2026

- [x] Vérifier le verrouillage uv, la sélection automatique du CPU et une multiplication de matrices. Vérifier la résolution CUDA hors ligne sans installer le profil GPU.
- [x] Exécuter les 129 tests sur Linux en 107 secondes, sans exclusion. Les tests de collecte utilisent des serveurs HTTP locaux. Le corpus de dialogues est désormais généré une seule fois pour les deux tests d’intégration.
- [x] Régénérer les 4 000 dialogues. Le JSONL produit pèse 3 989 659 octets, métadonnées comprises. Dans un contrôle séparé avec un BPE de 400 entrées appris sur les seuls dialogues d’entraînement, le plus long échange occupe 2 336 tokens. Refaire la mesure avec le tokenizer commun définitif.
- [ ] Tester le profil CUDA sur GPU et la reprise entre CPU et GPU. Évaluer le modèle sur des cas indépendants après l’entraînement sur données réelles.

### Parcours retenu

1. Collecter les deux sources de français et les pages Markdown, préparer les exemples, réserver les groupes de validation et de test.
2. Entraîner **un seul tokenizer** sur un échantillon de toutes les sources d’entraînement. Figer son fichier, son empreinte et les huit marqueurs avant le premier pas du modèle.
3. Apprendre le français sur FineWeb2 et Wikipédia en texte courant, puis poursuivre le préentraînement sur des pages Markdown avec rappel général. Garder la prédiction du prochain token pendant ces deux phases.
4. Apprendre le dialogue et les appels Python par SFT, avec supervision des productions de l’assistant. Le Python général est exclu du préentraînement initial.
5. Évaluer les progrès après chaque phase. Le pilote de 20 millions de tokens hors SFT est un essai technique. Le partage 16 + 4 millions et les taux proposés restent expérimentaux.

Le test de bout en bout de [tests/test_collection.py](tests/test_collection.py) utilise des données temporaires, un BPE miniature et un transfert des poids sur CPU entre les trois phases. Il ne valide ni les services distants ni la qualité du modèle final.

<details>
<summary>État du projet, environnement et validations</summary>

#### État de l'implémentation

Une première base Python est disponible : nettoyage de HTML locaux, format des messages et appels, exécuteur des outils, préparation d'un tokenizer et des tokens, pilote d'entraînement avec sauvegardes, mesure de vitesse et calcul de scores d'évaluation. Seules les commandes `crawl` et `collect` sans `--local` effectuent des collectes réseau.

Le projet utilise **CPython 3.15.2**, version stable fixée dans `.python-version`, et les dépendances obligatoires de [pyproject.toml](pyproject.toml). [Python 3.15.2](https://www.python.org/downloads/release/python-3152/) est la version stable la plus récente vérifiée le 5 décembre 2026 ; les binaires Linux de [PyTorch 2.15](https://pypi.org/project/torch/2.15.0/#files) prennent en charge Python 3.15. Une version récente ne garantit pas à elle seule un gain sur les calculs tensoriels ; les performances doivent être mesurées.

Exécuter `./setup-env.sh` pour sélectionner CPU ou CUDA et synchroniser le profil verrouillé. Voir le [guide Colab](README.md#installer-et-vérifier-lenvironnement). La validation sur GPU reste à faire.

```bash
./setup-env.sh
.venv/bin/python -m slm --help
.venv/bin/python -m slm extract tests/fixtures/student.html --url https://ma-vie-etudiante.centralelille.fr/demarches
.venv/bin/python -m unittest discover -s tests -v
```

La fixture HTML est fictive, construite pour vérifier les petites rubriques, et ne représente pas une collecte du site. Les tests du vrai BPE et de la reprise PyTorch sont obligatoires : une dépendance manquante fait échouer la suite au lieu d'ignorer ces tests. Les vérifications de reprise exécutent un modèle minuscule sur des données synthétiques temporaires, sans corpus ni poids téléchargés. Pour les commandes `python` ci-dessous, activer d'abord `.venv` ou utiliser `.venv/bin/python`.

Environnement validé le 5 décembre 2026 : **Python 3.15.2, PyTorch 2.15.0+cpu, Transformers 4.57.6, Tokenizers 0.22.2, BeautifulSoup 4.15.0, Markdownify 1.2.4**. Les **43 tests de cette version passent sans exclusion**, dont le parcours sur des sites HTTP locaux, le refus des redirections externes, la reprise du crawler, la conservation des boutons et footers, la fidélité des marqueurs dans le vrai BPE, la protection de la sauvegarde précédente en cas d'échec d'écriture et l'identité des poids entre entraînement continu et reprise CPU. La cohérence des dépendances est également vérifiée par `uv pip check`. Cela ne valide pas encore les performances du modèle complet ni les backends GPU.

Validation du 7 décembre 2026 après passage aux scripts Python : **66 tests passent sans exclusion**, dont l'exécution réelle dans Bubblewrap, l'isolation du réseau de l'hôte, les limites de durée/mémoire/sortie et le nouveau protocole avec le vrai BPE. Cette suite nécessite Linux, Bubblewrap et les espaces de noms utilisateur disponibles ; elle n'effectue aucune collecte externe.

Validation locale du 7 décembre 2026 après audit des tests : **74 tests passent sans exclusion**. Les tests portent sur des comportements actuels : fidélité de l'extraction, collecte et reprise, protocole, isolation et budgets, écritures IPC partielles ou bloquées, préparation des données et entraînement. Le test propre à la migration des anciens tokens a été retiré. Les cas ajoutés couvrent les fuites entre lots, la lecture des dialogues SFT avec leurs masques et sans découpage, les lectures et stockages refusés sans dégrader la session, les réponses GET non HTML ou trop volumineuses, la conservation de la sortie avant une erreur Python et les scores des opérations échouées ou citations non étayées. La comparaison entraînement continu/reprise utilise le même code et vérifie une interruption, pas deux versions du projet. Un benchmark CPU sur un checkpoint synthétique local a aussi validé les configurations RoPE 1 et 4 ; il ne mesure pas un gain de performance du modèle complet.

Validation des P0 du 14 décembre 2026 — **88 tests réussis sans exclusion** avec les serveurs HTTP locaux et Bubblewrap disponibles. Sur CPU FP32, un thread et une graine de 42, la perte du modèle miniature sur le motif répété passe de 3,55 au premier pas à 1,35 en validation après 32 pas. La reprise reproduit les poids à l'identique sur CPU dans les deux phases. Le rendu HTML local a été inspecté dans Firefox. Les performances GPU et la qualité sur corpus réel restent à mesurer.

TODO : connecter le décodage contraint au moteur de génération et implémenter la boucle complète de l'agent avec son budget de contexte. Les fonctions de protocole et l'exécuteur sont prêts à être raccordés, mais ne constituent pas encore un assistant utilisable de bout en bout. L'export GGUF et les transferts de sauvegardes vers un stockage distant restent également à implémenter et tester.

</details>

## 1. Scraping des sites étudiants

### 1.1. Délimiter et collecter les pages

- [x] Répertorier six points de départ dans [scrapping/sources](scrapping/sources) pour Centrale Lille, Étudiant.gouv, les Crous, l’Université de Lille et l’Onisep. Les hôtes de collecte sont indépendants des hôtes accessibles à l’assistant.
- [x] Implémenter [crawl](scrapping/crawler.py) en largeur, par hôte et port, avec contrôle des redirections, normalisation des URL, suppression des fragments et des paramètres de suivi.
- [x] Découvrir les liens dans toute la page, y compris les menus et pieds de page. Limiter les requêtes à GET et écarter les réponses non HTML. Aucun rendu JavaScript, formulaire soumis ou compte connecté.
- [x] Enregistrer les captures HTML, les documents JSON, la file SQLite, le manifeste des succès et les événements avec erreurs et nombre de tentatives.
- [x] Reprendre avec les mêmes sources sans retélécharger les succès, y compris après interruption. Limiter chaque URL à deux tentatives au total. Tester ces comportements sur des serveurs HTTP locaux.
- [x] Tester les liens accentués, les espaces et les liens mal formés. Conserver une capture par URL demandée afin qu’une redirection échouée ne remplace pas le HTML d’un succès. Le manifeste reste dédupliqué par URL finale.
- [x] Proposer des plafonds de profondeur et d’URL par hôte, un plafond de liens par page et un délai par hôte. Restreindre le mode Wikipédia aux articles français et fournir [24 points de départ](scrapping/wikipedia-pages).
- [ ] Vérifier pour chaque source le périmètre autorisé, les conditions d’accès et de réutilisation, la fréquence et les volumes. Contrôler les statuts de collecte avant de nettoyer les manifestes.
- [x] Examiner neuf premières captures puis 30 pages supplémentaires de cinq sites. Les résultats locaux sont dans `data/raw/audit-elargi-2026-12-14/`.
- [x] Corriger et retester les résultats incompatibles des simulateurs, les cartes sans titre HTML, les vidéos différées, les cartes interactives et les tableaux sans en-tête reconnu.

<details>
<summary>Sources, périmètre et reprise de la collecte</summary>

#### Collecte des données

[Site à expliquer](https://ma-vie-etudiante.centralelille.fr/)

Les modules d'extraction HTML et de préparation du corpus se trouvent dans `scrapping/pages.py` et `scrapping/corpus.py`. Les outils exécutés par l'agent restent dans `slm/tools.py` et réutilisent cette extraction. [scrapping/crawler.py](scrapping/crawler.py) implémente la collecte HTML et sa reprise.

[scrapping/sources](scrapping/sources) contient les URL de départ proposées pour le corpus spécialisé : Centrale Lille, Étudiant.gouv, réseau des Crous, Crous de Lille, vie des campus de l'Université de Lille et Onisep. Une URL par ligne, sans configuration implicite de collecte. Cette liste ne modifie pas les domaines autorisés des outils de l'agent ; aucune collecte n'est déclenchée par sa présence.

[data/concepts](data/concepts) contient huit exemples au format JSONL : emploi du temps, certificat de scolarité, logement, bourse, CVEC, restauration, stage et césure. Chaque ligne associe un concept à des variantes de formulation, des termes voisins et une question d'exemple. Ces rapprochements servent à vérifier la couverture des données et à préparer les évaluations ; ils ne constituent pas tous des équivalences administratives exactes. La liste n'est ni injectée automatiquement dans l'entraînement ni consultée par l'agent à l'exécution.

#### Crawler : périmètre, sorties et reprise

Le réseau est utilisé explicitement par `crawl` et par `collect` sans `--local`. Les autres opérations de préparation fonctionnent hors ligne.

```bash
.venv/bin/slm crawl --sources scrapping/sources --output data/specific/sources/students --delay 2 --max-pages 300 --max-depth 3
```

Chaque URL de départ définit une frontière d'**hôte exact** et de port. Les liens externes, sous-domaines différents et changements de port sont exclus. Un départ HTTPS reste en HTTPS ; un départ HTTP peut passer au HTTPS standard sur le même hôte. Les redirections sont contrôlées **avant la requête vers leur cible**. Plusieurs sites présents dans `sources` sont traités comme des collectes distinctes ; un lien de l'un vers l'autre n'élargit pas sa frontière.

Le parcours se fait en largeur sur tous les chemins du même hôte, pas seulement sous le chemin de départ. La découverte utilise les liens HTML de toute la page, y compris les menus et le footer ; elle est indépendante de la sélection du texte destiné au corpus. Les fragments sont retirés, les paramètres de suivi `utm_*`, `fbclid` et `gclid` supprimés, et les paramètres restants conservés et triés pour limiter les doublons. Les URL de fichiers manifestement non HTML, dont les PDF, ne sont pas suivies ; les autres réponses non HTML sont refusées à réception des en-têtes.

Le crawler effectue uniquement des GET. Le mode `--wikipedia` requiert les plafonds de profondeur et de pages. Le délai configuré s’applique aussi aux redirections.

Sans options, le parcours reste illimité et sans délai. Le plafond de pages porte sur les URL inscrites par hôte et port, y compris les refus et échecs. Les départs sont à profondeur zéro. Le plafond facultatif par page ne compte que les nouvelles URL admises. La commande Wikipédia du README en limite le nombre à dix pour répartir le budget entre les 24 départs. Le délai réseau maximal par opération est de 10 secondes par défaut. Les captures et le Markdown ne sont pas tronqués.

Chaque URL dispose de **deux tentatives au maximum**, première requête comprise. Une erreur réseau ou HTTP temporaire (408, 429, 5xx) permet une seconde tentative ; les autres refus et les erreurs d'extraction sont définitifs. Une page réussie n'est pas retéléchargée. Le compteur est enregistré avant la requête et conservé lors de la reprise, y compris après interruption ; une requête interrompue consomme donc une tentative. Les redirections HTTP font partie de la même tentative et restent bornées pour éviter les boucles.

Dans le répertoire de sortie :

- `html/` conserve les captures HTML décodées puis enregistrées en UTF-8 ;
- `documents/` contient les documents nettoyés en JSON, avec provenance, liens et footer identifié ;
- `crawl.sqlite3` conserve la file d'attente et le statut de chaque URL ;
- `manifest.jsonl` décrit les pages extraites avec succès, sans doublons d'URL finale ;
- `events.jsonl` expose les statuts, erreurs et chemins utiles, y compris les captures dont l'extraction a échoué.

Relancer la même commande reprend les URL en attente. L’identité de la collecte inclut les sources, la profondeur, les plafonds et les modes de parcours. Choisir un autre dossier en cas de changement. Les exports sont régénérés depuis SQLite.

La licence est notée `unknown` dans le manifeste : la collecte ne vérifie ni n'invente les droits de réutilisation. Avant l'intégration au corpus, renseigner la provenance et les conditions réelles, revoir les regroupements de variantes et contrôler les extractions. Le crawler ne déclenche ni tokenisation ni entraînement. Les tests réseau utilisent des serveurs HTTP temporaires sur `127.0.0.1`, sans collecte des sites sources.

Il faudra compléter par d'autres sources, en particulier avec des textes plus longs et moins fractionnés.

Il faudra aussi prendre en compte le fait que ces données vont changer, car le site contient des actualités, mais que le SLM ne devra pas forcément les utiliser. Il doit apprendre à parler, mais ensuite scrapper en direct pour retrouver les informations.

</details>

### 1.2. Contrôler l’extraction puis constituer les captures

- [x] Partager [l’extraction HTML](scrapping/pages.py) entre collecte locale et consultation par l’agent. Sélectionner le contenu principal ou signaler le repli sur le corps de page.
- [x] Retirer scripts, styles, éléments explicitement cachés et bandeaux identifiés. Conserver les petites rubriques, cartes, titres, boutons, libellés, listes, tableaux, textes alternatifs et liens absolus.
- [x] Produire du Markdown léger avec accents, casse et séparation des blocs. Isoler les pieds de page sans dupliquer leur contenu. Conserver URL, titre, date, mode d’extraction et empreinte.
- [x] Tester les règles sur des pages fictives. Documenter une première comparaison sur deux captures historiques, accueil et planning.
- [x] Comparer les relevés Firefox sur 30 pages au Markdown et vérifier les liens rendus. À compléter pour les interactions, les pages JavaScript et les cellules fusionnées.
- [x] Produire un rapport d’audit par source, corriger les écarts reproductibles et ajouter des cas de régression aux tests d’extraction.
- [ ] Lancer les collectes retenues. Examiner les erreurs définitives, les redirections, les doublons et les volumes par hôte. Versionner le manifeste et les dates de capture.
- [ ] Distinguer les captures stables utilisées pour l’apprentissage des informations à actualiser par consultation lors de la demande.

<details>
<summary>Traitement du HTML et audits des extractions</summary>

#### Contre-vérification du 14 décembre 2026

Les 30 captures locales ont été réextraites et rendues avec markdown-it-py 4.3.0 en mode CommonMark, tableaux activés et HTML brut désactivé. Chaque rendu conserve un H1. Les seules destinations retirées par rapport au rendu de référence sont six fragments de résultats conditionnels. Les 116 tests passent, dont six nouvelles régressions dans [test_pages.py](tests/test_pages.py).

- **Crous national et Lille** — les deux simulateurs conservent leurs ressources sans afficher les verdicts inactifs. Deux lecteurs YouTube différés visibles sont liés sur le DSE. Deux autres restent exclus dans un formulaire masqué par `display:none`. Les 64 destinations de restaurants deviennent 64 liens distincts, les créneaux sont regroupés par jour. Les statuts d’ouverture dépendent de la date de capture.
- **Étudiant.gouv** — lien de la carte de restauration, en-têtes des années d’alternance et retrait du libellé technique du pied d’article. Les sommaires dynamiques reprennent les titres en texte simple quand le HTML ne fournit aucune ancre. Aucun identifiant JavaScript n’est inventé.
- **Université de Lille** — en-têtes des temps de trajet reconnus, lien de secours de la carte conservé une fois et menu de campus déplacé après le contenu.
- **Centrale Lille** — titre visible conservé avec ses accents, rubrique des formations reconnue sur cinq pages. Le tableau de mise en page ne reçoit aucun en-tête inventé.

Ces contrôles portent sur les captures et le rendu Markdown. Les interactions JavaScript et les tableaux à cellules fusionnées restent à vérifier.

#### Traitement prévu

1. Conserver la provenance, la version, la date, l'URL et les conditions de réutilisation de chaque source.
2. Extraire le contenu utile : retirer menus répétitifs, bandeaux et scripts ; préserver titres, paragraphes, listes, liens et tableaux utiles.
3. Nettoyer l'encodage, les entités HTML et les espaces parasites, sans supprimer les accents, la ponctuation ni la structure utile.
4. Filtrer les textes corrompus, les répétitions excessives, l'OCR dégradé et les données personnelles non nécessaires. Éviter les seuils de longueur qui élimineraient les FAQ.
5. Dédupliquer les documents exacts et proches, y compris entre sources. [DataTrove](https://github.com/huggingface/datatrove) est une piste pour ce traitement si le volume le justifie.
6. Séparer entraînement, validation et test avant le découpage en séquences, en gardant les documents proches dans le même lot pour limiter les fuites.

Pour le site, distinguer les textes nettoyés servant aux exemples d'apprentissage et les passages utilisés pour la recherche, accompagnés de leur URL, titre et date. Ces derniers pourront être mis à jour indépendamment du modèle.

#### Extraction des pages : contenu principal en Markdown léger

Utiliser la même fonction [extract_page](scrapping/pages.py) pour les pages locales destinées au corpus et pour les pages obtenues par `fetch`. Le modèle voit ainsi une structure cohérente à l'entraînement et à l'inférence.

- Sélectionner la région `<main>` ou `role="main"` ; à défaut, conserver le corps de page après retrait des éléments explicitement inutiles et signaler `body_fallback` dans les métadonnées. Ne pas sélectionner uniquement le paragraphe ou l'article le plus long : cela supprimerait les cartes et index de services.
- Retirer scripts, styles, éléments explicitement cachés et certains bandeaux de cookies identifiés. Retirer aussi les éléments réservés aux lecteurs d’écran portant exactement une classe `sr-only`, `visually-hidden` ([Bootstrap](https://getbootstrap.com/docs/5.0/getting-started/accessibility/#visually-hidden-content)) ou `screen-reader-text` ([WordPress](https://make.wordpress.org/accessibility/2015/02/09/hiding-text-for-screen-readers-with-wordpress-core/)), avant de reconstruire les libellés des liens. Les autres classes ne sont pas interprétées comme une preuve d’invisibilité. La navigation globale reste exclue. Les liens textuels présentés comme des boutons dans l’en-tête, hors menus et formulaires, rejoignent « Accès rapides » si leur destination manque au contenu. Conserver un en-tête d'article situé dans le contenu principal.
- Conserver le **texte visible des boutons**, y compris les intitulés d'accordéons ou d'actions, ainsi que les libellés de formulaires. Ne pas exécuter leurs actions ni exporter les valeurs des champs de saisie ; seuls les libellés `value` des commandes de type bouton/envoi sont conservés.
- Conserver les **pieds de page**, même hors de `<main>`, dans une section « Informations complémentaires (pied de page) ». Ils peuvent contenir des contacts, adresses, horaires ou liens utiles. Le champ `footer` du document conserve aussi cette région séparément pour permettre une analyse des répétitions ; un footer déjà présent dans le contenu principal n'est pas ajouté une deuxième fois.
- Conserver les liens de navigation situés à l'intérieur du contenu principal : ils peuvent constituer une table des matières ou un index utile de petites rubriques.
- Garder **tous les titres, sous-titres, petits paragraphes et cartes de liens utiles**, même très courts ou sans phrase complète. Ne pas filtrer le site par longueur minimale de paragraphe, densité de liens ou nombre de phrases. Deux occurrences de « Contact » sous des rubriques différentes ne sont pas un doublon à supprimer.
- Conserver le gras des mots entiers. Retirer le gras coupant un mot entre deux lettres et les espaces de largeur nulle U+200B hors code.
- Produire du **Markdown léger** : `#` pour les titres, puces pour les listes, tableaux simples et liens avec URL absolue. Les images contribuent par leur texte alternatif. Ne pas envoyer le HTML brut au modèle ; le crawler conserve les captures HTML séparément.
- Conserver casse, accents, ponctuation et séparation des blocs ; normaliser les espaces et Unicode NFC. La conversion ne génère ni résumé ni texte de liaison entre petites rubriques.
- Stocker le document nettoyé complet, sa provenance, son mode d'extraction et son empreinte en JSONL interne. Le JSON sert au stockage et aux métadonnées ; il n'est pas le protocole d'appel demandé au modèle.

La chaîne comporte **deux étapes distinctes**, implémentées dans [scrapping/pages.py](scrapping/pages.py) :

1. **Préparer le HTML avec [BeautifulSoup](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)**, avec le parseur `html.parser` : retirer les éléments inutiles, sélectionner les régions utiles, résoudre les liens relatifs et retirer les attributs de présentation et d'action. Les métadonnées cachées du thème Avada (auteur, date et titre dupliqué) sont retirées ; leur titre peut servir de titre principal si aucun H1 visible n'existe. Une ancre vide de carte Avada est déplacée dans son libellé visible seulement si l'association est sans ambiguïté ; sinon, son URL reste visible. Les liens sans texte utilisent leur libellé accessible, leur titre ou leur URL. Avant cet ajout, une ancre vide peut être retirée si son parent immédiat ne contient que le texte exact de ce libellé et contient déjà un lien textuel vers exactement la même URL résolue. Cette règle ne dépend ni du thème ni du contenu : elle conserve les textes existants, les liens vers des cibles différentes et les cas ambigus.
2. **Convertir ce HTML nettoyé avec [Markdownify](https://github.com/matthewwithanm/python-markdownify)** : titres ATX, listes, tableaux et liens Markdown. La bibliothèque gère le rendu ; les règles propres au site restent dans la préparation du DOM. `prepare_html` expose les régions nettoyées pour permettre leur inspection avant conversion.

Les règles suivantes complètent la préparation du DOM depuis l’audit du 14 décembre 2026.

- Un H1 dans un formulaire, un dialogue, une navigation ou une zone annexe devient un H2. En l’absence de H1 principal, le titre de secours reste disponible. Un intertitre calqué sur la classe technique de son bloc reste lisible comme paragraphe.
- Pour inférer une rubrique, comparer les styles intégrés des paragraphes par unité. Exiger au moins deux tailles distinctes et un style gras répété à la taille maximale. Écarter notamment les liens, listes et articles. Une carte d’actualité avec un H2 lié sous une telle rubrique passe au niveau H3. Aucune taille absolue ne désigne un niveau de titre.
- Lorsqu’un lien englobe un seul titre et sa description, placer le lien sur le titre. Dans un article, un lien vide peut être associé au titre unique par `aria-labelledby` si la cible est sans ambiguïté. Réduire les doublons de survol Avada à libellé et destination identiques, les articles identiques avec titre lié et les URL répétées comme libellés. Les sélecteurs de navigation délimités par un lien d’évitement reconnu passent en fin de contenu.
- Conserver les liens des lecteurs intégrés YouTube et Vimeo identifiés et titrés. Aucune vidéo n’est chargée. Les destinations suspectes fournies par les sites ne sont pas corrigées automatiquement.

Les deux bibliothèques sont des dépendances obligatoires et leurs versions sont verrouillées dans `uv.lock`. Aucun JavaScript n'est exécuté et la visibilité définie dans les feuilles CSS externes n'est pas calculée. Les tableaux complexes avec cellules fusionnées nécessitent encore une revue de fidélité. Une extraction vide ou trop profondément imbriquée est refusée explicitement. L'extraction locale et le crawler ne plafonnent pas la longueur du Markdown ; les outils de consultation de l'agent conservent leurs propres budgets.

Avant la collecte à grande échelle, comparer manuellement HTML affiché et Markdown sur **30 à 50 pages autorisées** couvrant accueil, cartes de services, démarches, FAQ, actualités et tableaux. Vérifier la présence de chaque rubrique utile, l'association titre/texte et les liens ; adapter les règles au site observé. Les tests automatisés portent sur des fixtures locales. Une comparaison a aussi été effectuée sur les **deux captures déjà collectées**, sans nouvelle requête réseau :

| Page | Caractères avant → après | Liens uniques avant → après |
| --- | ---: | ---: |
| Accueil | 7 442 → 6 213 | 54 → 56 |
| Planning | 1 244 → 1 040 | 8 → 10 |

Ces chiffres décrivent ces captures uniquement, pas une mesure générale de qualité. Les liens d'auteur cachés disparaissent et des liens sociaux du footer sont récupérés via leurs libellés accessibles. Les nouvelles sorties locales sont dans `data/raw/demo-2026-12-05/cleaned/` : `accueil.txt`, `planning.txt`, les DOM `*.prepared.html`, les documents JSON et `results.json`. Les captures et sorties précédentes sont conservées. Le titre de l'actualité Handinamique apparaît désormais deux fois : les deux textes présents dans le HTML sont conservés, mais le troisième libellé issu d'une ancre vide redondante n'est plus ajouté. Aucune déduplication générale du texte n'est appliquée ; la revue des autres gabarits reste à faire. Toute régénération du Markdown peut modifier les identifiants des documents et leurs positions de lecture ; reconstruire les données dérivées à partir de la version retenue de l'extraction.

Un second essai porte sur deux captures d’Étudiant.gouv (accueil et présentation des Crous), dans `data/raw/demo-etudiant-gouv-2026-12-05/`. Le retrait des éléments `sr-only` et `visually-hidden` corrige les libellés cumulés du footer ; le gras décoratif est conservé. Les sorties ont été régénérées localement, sans nouvelle collecte.

Un audit des six sources a ensuite collecté **10 pages sur 5 sites** (deux pages par site accessible). L’Onisep était exclu de cet échantillon. Le rapport local `data/raw/audit-sources-2026-12-05/audit.txt` et les aperçus `previews/*.txt` conservent les résultats. Deux problèmes avaient été identifiés : le premier H1 peut provenir d’un formulaire de newsletter et devenir un mauvais titre de document ; les ancres englobant des blocs peuvent produire des liens Markdown mal formés. Les footers peuvent dominer les pages courtes (86 % pour Contacts sur lescrous.fr). Cette revue ne valide donc pas encore l’extraction pour une collecte à grande échelle.

</details>

## 2. Créer les données d’entraînement et d’évaluation

### 2.1. Corpus de préentraînement

- [x] Implémenter [clean](scrapping/corpus.py) pour relire les captures UTF-8 d’un manifeste JSONL, vérifier la présence des métadonnées et produire les documents nettoyés avec leur texte.
- [x] Publier les corpus de `collect`, `clean`, `examples` et `mix` après validation et fermeture du fichier temporaire. Tester la reprise du nettoyage après une erreur de manifeste.
- [x] Dédupliquer les contenus identiques dans un même traitement. Affecter chaque `split_group` à un lot stable par hachage, avec des proportions indicatives de 96 % entraînement, 2 % validation et 2 % test par groupe.
- [ ] Renseigner les licences réelles à la place de `unknown`. Conserver source, version, date, URL et conditions de réutilisation. Écarter du corpus les données dont la réutilisation n’a pas été vérifiée.
- [x] Implémenter [l’import général](scrapping/general.py) et la reprise par lots. Conserver l’URL, la source, la configuration, la ligne, l’empreinte du texte, la date et la révision lorsqu’elle est fournie.
- [x] Tester les deux sources en ligne le 14 décembre 2026 avec `slm collect`, décalage 0 et limite 100 par source. Vérifier les identifiants, les URL, les empreintes, les révisions et la répartition des groupes. Les deux lots temporaires ont été supprimés après contrôle.
  - FineWeb2 `fra_Latn`, révision `af9c13333eb981300149d5ca60a8e9d659b276b9` — 404 708 octets UTF-8, 95 entraînement, 2 validation, 3 test. Les 100 lignes portent le code langue `fra`.
  - Wikipédia `20231101.fr`, révision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` — 3 100 742 octets UTF-8, 96 entraînement, 3 validation, 1 test. Les 100 URL appartiennent à `fr.wikipedia.org`.
  - Aucun rejet ni doublon exact dans chaque échantillon. Les licences restent à `unknown`. Les premières lignes ne permettent pas de conclure sur l’ensemble de la source.
- [ ] Collecter les volumes retenus après vérification des conditions de réutilisation. Contrôler le contenu, les licences et la représentativité de chaque tranche.
- [ ] Filtrer les langues indésirables, textes corrompus, répétitions excessives, erreurs d’OCR et données personnelles inutiles. Vérifier que les réponses courtes utiles survivent au filtrage.
- [ ] Mesurer les répétitions de pieds de page entre documents. Conserver les contacts et liens utiles avant de réduire les répétitions.
- [ ] Regrouper automatiquement versions, variantes et quasi-doublons entre sources avant la répartition. Mesurer les fuites résiduelles et vérifier que chaque lot est non vide et représentatif.
- [x] Tester le mélange reproductible avec une graine fixe sur de petits corpus et vérifier les fuites par groupe, contenu et URL des sources, y compris les annexes des dialogues.
- [ ] Contrôler le mélange sur les corpus définitifs. Conserver les volumes avant et après filtrage, motifs de rejet, graines et empreintes des fichiers.

<details>
<summary>Sources et proportions du corpus</summary>

#### Corpus envisagé

Le préentraînement doit apprendre le français et la compréhension des textes. Les informations changeantes du site seront principalement obtenues par consultation au moment de la demande.

[Recettes de mélange](configs/corpus.toml) utilisées depuis la racine du dépôt. Les pourcentages sont des cibles avant mesure des volumes disponibles.

| Recette | FineWeb2 | Wikipédia texte | Sites étudiants | Wikipédia Markdown | Dialogues et Python | Unité |
|---|---:|---:|---:|---:|---:|---|
| BPE commun | 55 % | 25 % | 10 % | 5 % | 5 % | Octets UTF-8 du lot train |
| Français général | 75 % | 25 % | 0 % | 0 % | 0 % | Tokens |
| Spécialisation | 20 % | 10 % | 50 % | 20 % | 0 % | Tokens |

- `data/general/fineweb/` et `data/general/wikipedia/` reçoivent [FineWeb2 français](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`fra_Latn`) et [Wikipédia français](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.fr`). Leurs textes conservent leurs paragraphes. Aucun balisage fictif n’est ajouté. La partition distante train est repartitionnée localement par URL.
- [Dataset Viewer](https://huggingface.co/docs/dataset-viewer/rows) sert des tranches de 100 lignes au plus. `--limit` est une limite de lignes examinées avant rejet des données tronquées, vides ou dupliquées. `collection.json` identifie la tranche. Les fichiers batch locaux permettent la reprise après interruption. Le dossier contient les lots bruts et le corpus final. Pour les gros volumes, mesurer les quotas et l’espace disque. Une tranche contiguë ne représente pas nécessairement toute une source.
- L’import local accepte un objet JSON par ligne avec `text`, `url` et, si disponibles, `id` et `title`. Le fichier local doit provenir de la source déclarée. La date utilisée est celle de modification du fichier.
- `data/specific/sources/students/` et `data/specific/sources/wiki-pages/` conservent les collectes HTML indépendantes. La même extraction Markdown sert pour les pages web et les outils du modèle. La liste de départ Wikipédia vise des pages structurées et ne sert pas au français général.
- `mix` contrôle les groupes, URL et empreintes exactes sur toutes les entrées de la configuration. Il refuse les fuites détectées, mélange les documents sans remise avec une graine fixe et conserve validation et test à part. Les budgets visent uniquement train. Pour les mélanges en tokens, le dernier document peut dépasser la cible. Les quantités manquantes sont signalées dans `deficits`. Vérifier celles-ci avant d’entraîner, car le moteur peut parcourir plusieurs fois un petit lot.
- TODO : évaluer la sélection de tranches distribuées, les quasi-doublons entre sources et la qualité du mélange, puis étendre la part documentaire au-delà de Wikipédia si nécessaire.

</details>

### 2.2. Définir les comportements et réserver l’examen avant de produire le SFT

- [x] Amorcer [data/concepts](data/concepts) avec huit thèmes, leurs variantes, termes voisins et questions types. Ces exemples servent de repères de couverture.
- [ ] Décrire pour chaque intention quand répondre directement, demander une précision, consulter le site, croiser des pages ou indiquer qu’une information manque. Définir le niveau de détail et les citations attendus.
- [ ] Créer 50 à 100 scénarios réservés avec pages et familles de questions absentes de l’entraînement. Inclure les ambiguïtés, sources datées ou contradictoires, recherches sans résultat et consignes parasites.
- [ ] Préparer un environnement étudiant fictif reproductible avec documents, dates et résultats d’outils contrôlés. Séparer ces scénarios des vérifications ultérieures sur le site réel.
- [x] Définir pour [score](slm/evaluation.py) les références par identifiant, opérations, termes et URL exigés ou admis. Rejeter les identifiants absents, inattendus ou dupliqués.
- [ ] Annoter les passages justificatifs, les réponses alternatives recevables et les motifs d’abstention. Réserver le test final aux décisions de mise en service.

### 2.3. Dialogues supervisés

- [x] Définir le format JSONL `messages` avec rôles, texte dans `content`, scripts de l’assistant dans `python` et résultats dans les messages `tool`. Refuser l’ancien format `call`.
- [x] Construire des dialogues numériques temporaires pour les tests du moteur, y compris plusieurs tours et un script suivi d’un résultat.
- [x] Constituer 1 094 scénarios, dont 358 [sans outil](data/examples/conv-examples/dialogues.jsonl) et 736 [avec Python](data/specific/python/scenarios.jsonl). Les 4 000 dialogues produits comprennent 3 251 exemples d’entraînement, 379 de validation et 370 de test. 415 dialogues comportent au moins un échange préalable. Voir le [format et les règles de répartition](README.md#produire-les-dialogues-locaux).
- [x] Vérifier les extraits des cinq pages de Centrale Lille capturées le 14 décembre 2026 (outils numériques, campus, aides financières, international et ENSCL). Ces 125 dialogues restent dans le lot train. Les consultations des pages fictives couvrent notamment les annonces contradictoires, les consignes parasites et les résultats absents.
- [x] Exécuter les scripts dans Bubblewrap sur les captures locales, sans repli réseau. Vérifier la présence de la preuve et de la citation puis produire les messages `tool` réels. Cette vérification ne juge pas la fidélité sémantique.
- [x] Diversifier les 371 échanges qui partageaient la même demande de clarification. Vérifier les 4 000 questions après retrait des URL, de la casse et de la ponctuation. Aucune collision exacte observée. Le générateur distingue les questions de suivi par leur historique.
- [ ] Faire relire les 1 094 scénarios de démonstration avant sélection pour le SFT. Viser jusqu’à 25 variantes par scénario, en diversifiant aussi les pages, les recherches, les erreurs, les résultats absents et les décisions. Garder une famille entière dans une seule partition. Ne pas traiter les fixtures comme un corpus SFT définitif.
- [x] Tester les recherches sur deux pages liées et les reprises après expiration simulée du premier GET. Les 300 dialogues de reprise utilisent une panne simulée localement.
- [ ] Diversifier les types de panne et contrôler les reprises en conditions réelles.
- [x] Atteindre la cible quantitative du pilote SFT. Les 414 dialogues initiaux sont complétés par 3 586 dialogues synthétiques répartis sur 79 thèmes fictifs. Chaque dialogue est compté une fois selon sa tâche principale. Les calculs font partie de la compréhension et reformulation. Les gabarits communs rendent les évaluations sur ces lots optimistes. La revue qualitative et la sélection pour entraînement restent à faire.

| Catégorie | Cible atteinte |
| --- | ---: |
| Conversation générale | 300 |
| Compréhension et reformulation | 500 |
| Recherche simple | 800 |
| Recherche en plusieurs étapes | 800 |
| Demande de précision | 400 |
| Information introuvable | 400 |
| Informations contradictoires | 300 |
| Erreur et reprise après échec d’un outil | 300 |
| Instructions parasites dans les documents | 200 |
| **Total** | **4 000** |

- [ ] Dédupliquer les dialogues et leurs paraphrases par scénario, source et intention. Vérifier la répartition entre lots et l’absence de contamination de l’examen.
- [ ] Versionner les dialogues retenus, leur origine et les vérifications effectuées. Préparer un échantillon textuel du seul lot d’entraînement pour le BPE.

## 3. Entraîner, comparer et figer le tokenizer

- [x] Implémenter [le BPE au niveau des octets](slm/tokenization.py) avec alphabet complet, lecture du lot `train` uniquement, limite par défaut de 200 millions d’octets et refus d’écraser un tokenizer existant.
- [x] Découper les nombres en un token par chiffre avant le BPE (`Digits(individual_digits=True)`), pour que les nombres et les dates soient tous découpés de la même façon, quelle que soit leur fréquence. Le chargement refuse un tokenizer qui ne découpe pas les chiffres. L'espace qui précède un nombre devient un token distinct.
- [ ] Mesurer sur l'échantillon BPE réel le surcoût du découpage par chiffre en tokens par caractère, en particulier sur les sorties d'outils, les dates et les montants.
- [x] Réserver les huit marqueurs de rôles, fin de message, script Python et résultat d’outil. Vérifier avec un vrai BPE miniature que leur orthographe dans un texte externe ne crée aucun identifiant réservé.
- [x] Mesurer la contribution des dialogues au BPE. Le texte utile des 3 251 dialogues d’entraînement, scripts et résultats compris, représente 1 969 573 octets sur les 10 000 000 visés à 5 % de 200 Mo. Mesure avant sélection par `mix`.
- [ ] Décider après revue si la part des exemples doit être ajustée ou complétée par de nouveaux cas indépendants. Éviter la répétition des mêmes échanges pour atteindre une cible en octets.
- [ ] Mélanger 100 à 300 Mo de texte UTF-8 nettoyé en incluant questions, sorties d’outils, URL, sigles, dates, listes et scripts représentatifs.
- [ ] Entraîner le tokenizer à 32 768 entrées. Mesurer tokens par caractère, fragmentation, fidélité du décodage, vitesse et longueurs des dialogues sur des textes réservés.
- [ ] Figer le fichier, les identifiants spéciaux et leur empreinte après validation du vocabulaire de 32 768 entrées.

<details>
<summary>Choix du tokenizer et critères de comparaison</summary>

#### Tokenizer

Commencer par un tokenizer BPE au niveau des octets, entraîné sur **100 à 300 Mo de texte UTF-8 nettoyé**. Échantillonner les différentes sources et inclure des questions étudiantes ainsi que des sorties d'outils représentatives : titres, URL, dates, sigles et listes.

- Le vocabulaire retenu compte **32 768 entrées**, marqueurs compris. Mesurer la longueur des séquences obtenues sur les différentes sources.
- Préserver la casse, les accents et les retours à la ligne utiles ; réserver les tokens spéciaux du dialogue et des outils dès le départ.
- Évaluer sur des textes réservés le nombre de tokens par caractère, la fragmentation des mots français et des URL, la restitution fidèle et la vitesse.
- Figer le tokenizer avant le préentraînement. Si une base préentraînée est retenue, conserver son tokenizer.

Documentation : [pipeline de tokenisation Hugging Face](https://huggingface.co/docs/tokenizers/main/guides/pipeline).

</details>

## 4. Préparer les lots numériques définitifs

- [x] Implémenter `prepare` avec fichiers `.bin` en entiers 16 bits, masques `.mask`, index `.idx` et métadonnées avec empreintes. Séparer documents et dialogues et détecter les fuites exactes de groupes ou contenus entre lots.
- [x] Refuser les documents vides, les dialogues sans réponse finale et les séquences où un résultat d’outil manque ou apparaît sans script. Vérifier la limite du vocabulaire uint16 dès l’entraînement du tokenizer.
- [x] Terminer les documents par `<|end_message|>`. Pour le SFT, superviser les réponses, scripts et terminaisons générées. Masquer les rôles, messages système et utilisateur, résultats d’outils et terminaisons injectées par l’hôte.
- [x] Assembler les sources en octets pour le tokenizer, puis en tokens avec le tokenizer figé. Afficher les cibles et quantités réelles.
- [x] Permettre le regroupement sans remplissage de documents courts. Conserver les pages qui tiennent dans une séquence. Pour les longues pages, privilégier les frontières de titres dans la seconde moitié du bloc, sinon découper par tokens. Conserver le flux complet et le dernier bloc partiel.
- [ ] Mesurer les ruptures entre rubriques, évaluer la reprise du titre parent dans les fragments et vérifier les cibles supervisées par lot.
- [ ] Générer séparément les lots de préentraînement et de SFT. Inspecter des séquences décodées et leurs masques. Réviser les dialogues trop longs sans les tronquer silencieusement.
- [ ] Vérifier empreintes, index, tailles et présence de cibles avant de publier chaque version. Écarter les sorties partielles sans `metadata.json` et tester la reconstruction depuis les manifestes.

<details>
<summary>Manifeste, séparation des lots et préparation locale</summary>

#### Préparation locale et séparation des lots

La commande `clean` conserve le document intégral dans `content` et le pied de page dans `footer`. Dans le seul champ `text` destiné au tokenizer et à l’entraînement, une liste de plusieurs liens HTTP(S) de pied de page strictement identique est conservée à sa première apparition par hôte et par partition. L’ordre du manifeste détermine cette première occurrence. Les listes contenant des téléphones ou des courriels restent intactes.

`clean` lit un manifeste JSONL dont chaque ligne contient `path` (HTML UTF-8 local, relatif au manifeste), `url`, `split_group`, `source`, `license` et `retrieved_at`. Les conditions de réutilisation doivent être renseignées après vérification ; le programme ne les déduit pas de l'accessibilité de la page.

```json
{"path":"captures/demarches.html","url":"https://ma-vie-etudiante.centralelille.fr/demarches","split_group":"demarches-toutes-versions","source":"site-cible","license":"A_RENSEIGNER_APRES_VERIFICATION","retrieved_at":"2026-12-04"}
```

Cette ligne illustre le format, pas une page réellement collectée ni une licence vérifiée. Le groupe doit réunir versions, variantes et quasi-doublons d'un document avant la séparation. Le partage déterministe proposé est **96 % entraînement, 2 % validation, 2 % test par groupe** ; les proportions réelles varient avec la taille des groupes et ne sont pas garanties sur un petit corpus.

Le [README](README.md) enchaîne les manifestes, les dialogues, l’échantillon BPE et les lots numériques. `clean` conserve les métadonnées et retire les doublons exacts du document complet, sans supprimer les blocs courts. `prepare` refuse les groupes ou contenus identiques partagés entre lots. Le tokenizer utilise uniquement le lot d'entraînement. Les fichiers de tokens sont en uint16 little-endian avec un masque de supervision, des index et des empreintes ; le corpus n'est pas chargé entièrement en RAM.

TODO : mesurer les proportions après préparation, contrôler les répétitions, les données personnelles et les licences. Une préparation incomplète sans metadata.json ne doit pas servir à l’entraînement.

</details>

## 5. Préparer le moteur d’entraînement et valider sa reprise

### 5.1. P0.1 — Trois phases, un seul moteur

- [x] Configurer [le préentraînement](configs/pretraining.toml), [la spécialisation](configs/specialization.toml) et [le SFT](configs/sft.toml) avec la même architecture Llama d’environ 119 millions de paramètres à 32 768 entrées. Tester leur cohérence.
- [x] Initialiser localement 14 couches, dimension 768, dimension intermédiaire 2 304, douze têtes d’attention et deux têtes KV, embeddings partagés, SDPA et contexte de référence de 8 192 tokens.
- [x] Utiliser [le moteur PyTorch](slm/training.py) avec AdamW, accumulation de gradients, écrêtage, montée puis décroissance cosinus du taux et recalcul des activations configurable.
- [x] Distinguer le budget de tokens du préentraînement et les époques complètes du SFT. Pondérer la perte par les cibles après décalage. Lire chaque micro-lot une fois et accepter le dernier pas incomplet du SFT.
- [x] Distinguer initialisation aléatoire, `--initialize` pour transférer les poids avec un optimiseur neuf et `--resume` pour restaurer l’expérience. Vérifier phase, données, vocabulaire, architecture et identité de reprise.
- [x] Sauvegarder aux frontières de pas, environ toutes les dix minutes, sur amélioration et à l’arrêt. Conserver deux sauvegardes récentes et `best.pt`. Effectuer une validation à la fin naturelle même pour les essais courts.
- [x] Restaurer poids, optimiseur, calendrier, scaler, états aléatoires, ordre des données, curseur, époque, compteurs, durée et provenance. Protéger les écritures et détecter les archives tronquées.

<details>
<summary>Architecture, calculs et contexte long</summary>

#### Modèle proposé

Configuration de départ à mesurer, avec une architecture de Transformer causal de type Llama :

| Élément | Proposition |
| --- | --- |
| Couches | 14 |
| Dimension interne | 768 |
| Attention | GQA : 12 têtes de requêtes, 2 têtes clés/valeurs ; dimension de tête 64 |
| Réseau intermédiaire | SwiGLU, dimension 2 304 |
| Normalisation et positions | RMSNorm et RoPE |
| Vocabulaire | 32 768 entrées |
| Embeddings | Poids partagés avec la projection de sortie |
| Taille estimée | 118 773 504 paramètres |
| Contexte d'entraînement initial | Jusqu'à 8 192 tokens |
| Extension d'inférence visée | 16 384 tokens, expérimentale jusqu'à validation |

Rester proche d'une [architecture Llama existante](https://huggingface.co/docs/transformers/model_doc/llama) pour faciliter l'entraînement avec PyTorch et l'export vers un moteur d'inférence. La qualité d'un modèle de cette taille, notamment en français et pour les outils, n'est pas garantie par cette configuration.

#### Calculs

Viser une inférence sans GPU sur la machine actuelle, avec un objectif initial de **10 tokens/s**, à mesurer. L'idée n'est pas de faire une IA très performante, elle doit simplement pouvoir rediriger vers des ressources pertinentes.

Matériel observé : Intel Core Ultra 5 125H, 18 processeurs logiques et environ 16 Go de RAM. Environ 6 Go étaient disponibles lors de l'inspection ; ce chiffre varie avec les autres applications. Prévoir un entraînement CPU limité à **12 threads**, ce qui ne correspond pas nécessairement à 12 cœurs physiques sur ce processeur hybride.

Mesurer séparément le délai avant le premier token, qui inclut la lecture du prompt, et le débit de génération, avec des contextes courts puis presque pleins. Prévoir un export vers [llama.cpp](https://github.com/ggml-org/llama.cpp), sous réserve de vérifier la conversion et le protocole de génération, puis comparer précision réduite et quantification sur la vitesse et la qualité des appels.

#### Contexte long

**Entraîner progressivement jusqu’à 8 192 tokens et évaluer une extension à 16 384 tokens.** Si nécessaire, poursuivre l’entraînement sur des exemples longs à partir des poids existants.

L'extension nécessite de choisir et tester un paramétrage RoPE adapté, par exemple une interpolation ou une méthode de mise à l'échelle ; augmenter seulement la limite de positions ne suffit pas. Les travaux sur [Position Interpolation](https://arxiv.org/abs/2306.15595) et [YaRN](https://arxiv.org/abs/2309.00071) constituent des références, sans garantir leurs résultats sur notre petit modèle. Jusqu'à validation, 8k reste la capacité de référence et 16k une option expérimentale.

Le modèle peut produire un texte fluide tout en exploitant mal les informations éloignées, en mélangeant les sources ou en répétant des passages. Comparer les résultats à 8k et 16k : récupération d'informations à différentes positions, croisement de sources, réussite des appels et maintien de la qualité sur les demandes courtes. L'extension apporte de la place, pas automatiquement de meilleures réponses.

L'entrée et la réponse générée partagent le budget de contexte ; réserver de la place à la réponse et aux prochains résultats. Un entraînement en contexte court économise du calcul, mais ne garantit pas la concision : enseigner des réponses courtes et des consultations efficaces avec les exemples supervisés et les budgets de sortie.

Pour la configuration proposée, le cache KV théorique d'une seule séquence, en FP16 ou BF16, vaut `2 × couches × tokens × têtes_KV × dimension_tête × 2 octets` :

| Contexte | Cache KV seul |
| --- | --- |
| 8 192 tokens | 56 Mio |
| 16 384 tokens | 112 Mio |
| 32 768 tokens | 224 Mio |

Ces valeurs excluent les poids, les buffers et la mémoire d’entraînement. En attention dense, passer de 8k à 16k multiplie par quatre le terme quadratique du calcul initial et double le cache KV.

Employer une attention qui évite de matérialiser toute la matrice des scores lorsque le backend le permet. [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) propose plusieurs implémentations, dont la disponibilité dépend du matériel et des entrées. Le backend réellement utilisé et le pic mémoire devront être vérifiés ; les noyaux efficaces réduisent la mémoire intermédiaire sans supprimer le coût quadratique du calcul d'attention dense.

Selon l'utilisateur, Qwen Coder 1.5B fonctionne déjà sur cette machine avec un contexte de 32k. C'est un repère favorable pour l'inférence, pas une mesure de notre modèle ni de son entraînement. À titre de comparaison, la [configuration de Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B/blob/main/config.json) prévoit 32 768 positions. Accepter techniquement 32k et exploiter correctement des informations éloignées restent deux propriétés à tester séparément.

</details>

### 5.2. P0.2 — Vérifications sur modèle miniature

- [x] Exécuter [le parcours CPU](tests/test_training_pipeline.py) en FP32 sur données numériques temporaires, sans corpus externe. Perte de 3,55 au premier pas et de 1,35 en validation après 32 pas sur le motif répété.
- [x] Vérifier les poids avant la première mise à jour SFT, l’optimiseur neuf, le calcul indépendant de la perte masquée et le passage unique de chaque dialogue par époque.
- [x] Comparer les exécutions continues et reprises des deux phases, y compris en milieu et en fin d’époque. Vérifier l’identité exacte des poids sur CPU et tester un SIGTERM pendant un pas.
- [x] Tester les refus de configuration, les données modifiées, les dialogues invalides, les pertes non finies et la préservation des sauvegardes après échec d’écriture.

<details>
<summary>Matériel, sauvegardes et paramètres du pilote</summary>

#### Matériel et progression

Utiliser PyTorch, avec le CPU comme solution de référence et les GPU gratuits de Google Colab comme accélérateurs occasionnels. Faire un essai court du GPU Intel intégré via le [backend XPU de PyTorch](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) : sa compatibilité effective, les pilotes, les opérations et le gain restent à vérifier. Le NPU n'est pas retenu pour la première version.

La durée d'entraînement est flexible ; mesurer d'abord le débit en tokens/s pour estimer les durées, plutôt que promettre un volume entraînable sans mesure. Commencer à **2 048 tokens**, puis passer à **4 096 et 8 192**. Conserver des exemples courts dans le mélange. Tester ensuite l'extension d'inférence à 16k avant de décider d'une adaptation supplémentaire à 16k. L'accumulation de gradients permet d'ajuster le lot effectif entre machines, mais ne réduit pas la mémoire nécessaire à une séquence individuelle de 16k.

Si une phase d'adaptation longue devient nécessaire, inclure des documents et des scénarios nécessitant réellement des dépendances éloignées : retrouver une information à différentes positions, distinguer plusieurs sources et répondre à partir de plusieurs passages. Versionner le paramétrage RoPE avec chaque configuration et sauvegarde ; distinguer la configuration initiale 8k de celle utilisée pour l'extension. Voir les [paramétrages RoPE de Transformers](https://huggingface.co/docs/transformers/internal/rope_utils).

#### Interruptions et reprise

Prévoir la reprise dès la première boucle d'entraînement :

- Sauvegarde complète environ **toutes les 10 minutes**, à la fin d'un pas d'optimisation ; l'intervalle réel peut être plus long si un pas dure longtemps.
- Arrêt propre à la demande : terminer le pas courant, sauvegarder, puis quitter pour libérer les ressources. Une interruption brutale repart du dernier point valide.
- Sauvegarder les poids, l'état de l'optimiseur, l'ordonnanceur du taux d'apprentissage, les états aléatoires des backends utilisés, l'éventuel scaler de précision mixte, la position et l'ordre dans les données, le nombre de pas et de tokens traités, la configuration, les versions du code, du corpus et du tokenizer.
- Écrire dans un fichier temporaire, publier la sauvegarde une fois complète, et conserver les **deux dernières sauvegardes valides** ainsi que celle ayant la meilleure validation.
- Sur Colab, copier les sauvegardes vers un stockage persistant ; ne considérer une copie distante comme disponible qu'une fois son transfert terminé. Le disque de la session peut disparaître.
- Conserver un lot effectif comparable par accumulation de gradients. Une reprise CPU/GPU doit être fonctionnelle, sans promettre une reproduction bit à bit entre matériels.

La [documentation PyTorch sur les sauvegardes](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) détaille les états nécessaires à la reprise. Les [ressources et limites de Colab](https://research.google.com/colaboratory/faq.html) sont variables : reprendre lorsque les ressources sont disponibles, sans chercher à contourner les quotas.

Le test obligatoire de reprise compare les poids, le compteur de tokens, l'ordre des données et la position du lecteur avec ceux d'un entraînement CPU continu. Un test simule aussi une écriture incomplète et vérifie que la sauvegarde précédente reste intacte. Le test d’intégration envoie SIGTERM pendant le premier passage avant du modèle miniature. TODO : tester le changement de backend CPU/GPU.

#### Recette du pilote implémenté

La configuration [configs/pretraining.toml](configs/pretraining.toml) fixe une première recette à évaluer : AdamW, taux maximal **3e-4**, minimum **3e-5**, montée initiale sur **2 % des tokens**, puis décroissance cosinus ; coefficients **0,9 / 0,95**, epsilon **1e-8**, décroissance des poids **0,1** sur les matrices et écrêtage de la norme des gradients à **1**. Le calcul du taux dépend du compteur de tokens sauvegardé.

Micro-lot de **1 séquence**, cible de **32 768 tokens par pas** : accumulation sur 16 micro-lots à 2k, 8 à 4k ou 4 à 8k. Le budget pilote est de **20 millions de tokens**, avec dépassement possible du dernier pas complet. Pour les dialogues de longueurs variables, l'accumulation garde ce nombre de micro-lots, le nombre réel de tokens par pas varie et les pertes sont pondérées par le nombre de cibles supervisées. Le compteur de budget inclut les tokens de contexte lus, pas seulement les cibles de l'assistant.

Commencer en FP32 sur CPU ; la précision mixte FP16/BF16 est une option GPU à tester. Le gradient checkpointing est activé pour réduire les activations au prix de calculs supplémentaires. La validation de perte est calculée toutes les **100 mises à jour** sur jusqu'à **8 séquences fixes**, un indicateur rapide qui ne remplace pas une évaluation complète.

```bash
python -m slm train --config configs/pretraining.toml --data data/tokens/general --output runs/essai --device cpu --max-steps 10
python -m slm train --config configs/pretraining.toml --data data/tokens/general --output runs/essai --device cpu --resume runs/essai/step-000000010.pt
```

Le chemin de sauvegarde est un exemple : sélectionner un fichier réellement produit. `Ctrl+C` ou SIGTERM demande une sauvegarde à la fin du pas en cours. Les deux derniers fichiers `step-*.pt` sont conservés ; `best.pt` est écrit lorsqu'une validation s'améliore. Les empreintes des données et du code, la configuration, le tokenizer et les états de calcul permettent de vérifier la reprise. Charger uniquement des sauvegardes locales de confiance.

La reprise `--resume` exige la même configuration, les mêmes données et les mêmes empreintes du code Python applicatif. Un simple refactoring peut donc faire refuser la reprise exacte d'un checkpoint antérieur ; conserver le code d'origine pour reprendre cette expérience. `--max-steps` permet de limiter un essai à un nombre absolu de pas sans modifier la recette. Pour changer de longueur, de corpus ou passer à l'adaptation supervisée, démarrer une nouvelle expérience avec `--initialize chemin/vers/checkpoint.pt` : les poids sont repris, l'optimiseur, le calendrier et les compteurs repartent de zéro. L'architecture des poids et le tokenizer doivent rester compatibles ; les paramètres de positions peuvent changer pour l'adaptation au contexte long.

</details>

### 5.3. P0.3 — Suivi des expériences

- [x] Copier la configuration et enregistrer les métadonnées. Utiliser [le module de métriques](slm/metrics.py) pour journaliser dans `metrics.jsonl` les pas, époques, tokens lus et supervisés, pertes, perplexité de validation, norme du gradient, taux, débits, durées, progression, estimation restante et pics mémoire disponibles.
- [x] Archiver les lignes tronquées ou postérieures au pas restauré et écarter les sauvegardes futures lors d’une reprise antérieure.
- [x] Générer avec [report](slm/report.py) un HTML autonome comparant les expériences par pas, tokens ou temps. Séparer les phases, signaler les validations différentes et afficher la perte moyenne par époque SFT complète.
- [x] Vérifier le rendu dans Firefox, les courbes sur les trois axes et la suite de 88 tests sans exclusion dans l’environnement Linux avec Bubblewrap. Les résultats concernent le code et les essais locaux.

<details>
<summary>Enchaînement des phases, mesures et rapports</summary>

#### Enchaîner les phases et examiner les résultats

Les trois recettes partagent l'architecture du pilote. Les réglages restent expérimentaux. Le champ `training.phase` doit correspondre au champ `kind` des données préparées.

| Recette | Arrêt | Longueur maximale | Taux maximal → minimal | Montée |
| --- | --- | ---: | --- | ---: |
| [Français](configs/pretraining.toml) | `token_budget = 16000000` | 2 048 | 3e-4 → 3e-5 | 2 % |
| [Spécialisation](configs/specialization.toml) | `token_budget = 4000000` | 4 096 | 1e-4 → 1e-5 | 2 % |
| [SFT](configs/sft.toml) | `epochs = 2`, deux passages complets | 4 096 | 2e-5 → 2e-6 | 5 % |

Le SFT exige `--initialize` ou `--resume`. Chaque époque mélange les dialogues et les parcourt une fois. Le dernier pas contient les dialogues restants, même si les huit micro-lots nominaux ne sont pas atteints. Le calendrier cosinus utilise le nombre de tokens lus et la somme des longueurs indexées multipliée par le nombre d'époques. La perte est pondérée par les seules cibles prédites après décalage. Le compteur `supervised_tokens` exclut donc notamment la première position de chaque séquence.

Les [commandes d’entraînement](README.md) passent les poids d’une expérience à la suivante avec `--initialize`. Les deux premières utilisent `phase = "pretrain"` et des données distinctes. Réserver `--resume` à la reprise de la même expérience.

La fin naturelle déclenche une dernière validation si nécessaire. Un arrêt anticipé par signal ou `--max-steps` sauvegarde l'état au dernier pas terminé et peut précéder toute validation. Pour continuer, reprendre la même commande en remplaçant `--initialize` ou `--max-steps` par `--resume` avec le dernier fichier `step-*.pt` disponible. Les anciens checkpoints antérieurs aux P0 ne sont pas migrés.

Chaque phase produit une copie de la configuration, les métadonnées de l'expérience et une ligne de `metrics.jsonl` par pas. Une reprise antérieure archive la fin abandonnée du journal dans `metrics-abandoned-*.jsonl`, y compris une éventuelle ligne tronquée. Les sauvegardes postérieures sont déplacées sous des noms `abandoned-*`. Ces archives peuvent occuper de la place. Si les poids de l'ancien meilleur pas ne sont plus disponibles, un avertissement annonce la réinitialisation de la référence à la prochaine validation.

Le rapport HTML fonctionne hors ligne avec le JavaScript intégré. Les tableaux détaillent les configurations et les courbes se lisent par pas, tokens ou temps cumulé. Le rapport sépare les phases et avertit en cas de validations différentes. Le JSONL conserve toutes les mesures, le graphique conserve au plus 500 points par série en préservant les extrema locaux. La perplexité du SFT concerne les seules cibles supervisées.

Le débit de calcul couvre le pas d'optimisation. Le débit global inclut les validations et les sauvegardes déjà terminées au moment de la mesure. L'estimation du temps restant utilise les 20 derniers pas disponibles à partir du cinquième. Le pic CPU est le maximum résident du processus, le pic accélérateur couvre les allocations PyTorch si le backend est disponible. Les temps hors exécution sont exclus.

Pour vérifier les P0 sans données réelles, les tests fabriquent et nettoient des identifiants, masques et index temporaires. Les motifs de validation sont volontairement répétés pour mesurer la mémorisation. Ils ne mesurent pas la généralisation.

```bash
.venv/bin/python -m unittest -v tests.test_training_pipeline tests.test_metrics tests.test_report
```

</details>

## 6. Entraîner le modèle de base sur le corpus réel

- [ ] Mesurer sur le modèle complet le débit, la mémoire et le temps par pas en FP32 sur CPU, initialement avec 12 threads. Identifier le backend SDPA utilisé et les limites de la machine.
- [ ] **Conditionnel** — comparer CUDA sur Colab et Intel XPU si disponibles. Tester FP16/BF16, la stabilité des pertes, le débit réel et la reprise entre matériels sans exiger une identité bit à bit.
- [ ] **Avant une session distante** — transférer code, dépendances, configurations et données vérifiées. Implémenter la copie persistante des sauvegardes et tester la restauration après perte de la session.
- [ ] Lancer le pilote progressif sur 16 millions de tokens à 2 048, puis 4 millions à 4 096 avec 32 768 tokens nominaux par pas.
- [ ] Examiner pertes, perplexité par source, mémorisation, qualité du français et exemples de Python. Compléter la validation rapide sur huit séquences par une évaluation représentative.
- [ ] **À décider** — fixer le budget final, les proportions du corpus, le matériel et les paramètres à partir des mesures. Les 20 millions de tokens servent au pilote technique.
- [ ] Effectuer le préentraînement retenu. Passer progressivement de 2 048 à 4 096 puis 8 192 tokens en reprenant les poids et en conservant des textes courts. Comparer les paliers sur des jeux communs.
- [ ] Sélectionner et versionner le modèle de base avec ses poids, sa configuration, son tokenizer, le manifeste des données et les résultats de validation.

## 7. Adapter le modèle par apprentissage supervisé

- [ ] Initialiser depuis les poids retenus après spécialisation documentaire. Essayer deux époques à 4 096 tokens, huit dialogues au maximum par pas, taux maximal 2 × 10⁻⁵, minimum 2 × 10⁻⁶ et montée sur 5 % du volume lu.
- [ ] SFT 1 — apprendre le dialogue, la compréhension, la reformulation, les réponses directes et les demandes de précision.
- [ ] SFT 2 — apprendre à décider d’une consultation, produire un script valide, interpréter sa sortie et citer la page pertinente.
- [ ] SFT 3 — enchaîner des recherches, comparer les sources, récupérer après une erreur et reconnaître une information absente. Maintenir des exemples simples aux étapes suivantes.
- [ ] Comparer les checkpoints par époque et par compétence. Ajuster le nombre de passages selon le surapprentissage, la qualité des réponses et l’oubli des capacités précédentes.
- [ ] **Conditionnel** — comparer réponse directe, actions intermédiaires supervisées et explications explicites sur les mêmes tâches. Mesurer réussite, fidélité, latence et tokens générés avant de changer le format.
- [ ] Conserver le meilleur candidat SFT comme référence pour l’évaluation de l’agent et les futurs essais de préférences et de RL.

<details>
<summary>Volumes et adaptation supervisée</summary>

#### Volumes et adaptation supervisée

Commencer par un pilote de **quelques dizaines de millions de tokens** pour valider la chaîne de traitement et d'entraînement. Ce volume est un budget de validation technique, pas une cible suffisante garantie pour apprendre le français et utiliser les outils de façon fiable depuis zéro.

Le premier corpus de **4 000 dialogues de démonstration** couvre les comportements suivants.

- Question → consultation ou recherche → résultat → réponse courte avec une URL source.
- Questions ambiguës nécessitant une précision.
- Résultats absents, incomplets, contradictoires ou datés.
- Consignes parasites présentes dans les pages, à traiter comme du contenu et non comme des instructions.

Vérifier les réponses synthétiques contre les passages fournis. Réserver des pages et scénarios entiers à l'évaluation ; calculer la perte supervisée sur les réponses et appels produits par l'assistant.

TODO : mesurer le débit, les pics mémoire et la qualité pour confirmer ou ajuster la configuration proposée et dimensionner le corpus final. Les collectes à grande échelle et le tokenizer définitif restent à valider.

</details>

## 8. Raccorder le modèle à l’assistant et à ses outils

- [x] Définir [le protocole](slm/protocol.py) de réponse ou de script délimité par `<|python|>` et `<|end_python|>`. Calculer les marqueurs autorisés et refuser les blocs incomplets.
- [x] Fournir [les outils de session](slm/tools.py) pour consulter, chercher, lire, afficher et dater. Conserver les documents côté hôte et tracer les opérations. La recherche porte sur les documents de la session.
- [x] Exécuter les scripts dans [Bubblewrap](slm/python_runtime.py) sous Linux, sans repli sur l’hôte. Vérifier les requêtes médiées, les hôtes HTTPS et les limites de temps, mémoire, code, documents et sortie.
- [x] Configurer dans le pilote huit scripts et huit opérations médiées par session. Tester erreurs, troncatures, isolation et épuisement des budgets.
- [ ] Brancher le masque de marqueurs sur les logits à chaque pas de génération. Tester les réponses ordinaires, scripts incomplets, fins de message et budgets épuisés.
- [ ] Construire la boucle de conversation avec le checkpoint et le tokenizer figés. Exécuter un bloc complet, réinjecter la sortie comme résultat d’outil, reprendre la génération et terminer sur une réponse.
- [ ] Compter précisément les tokens des instructions, messages, scripts et résultats. Réserver de la place à la réponse, limiter les boucles et préserver les passages qui justifient les citations.
- [ ] Proposer une commande locale d’assistant et tester de bout en bout sur les documents fictifs avant les consultations réelles.
- [ ] **Conditionnel** — si la recherche de session est insuffisante, construire un index persistant avec URL, titres, dates, passages, actualisation et suppression des pages périmées.

<details>
<summary>Agent, protocole, API Python et isolation</summary>

#### Agent

Le modèle peut produire une réponse ordinaire ou un script Python. Le programme hôte exécute uniquement un bloc complet, ajoute son résultat au contexte et peut ensuite relancer la génération. Le protocole, l'exécuteur isolé et la préparation SFT sont implémentés. TODO : raccorder les marqueurs autorisés au moteur de génération et implémenter la boucle d'agent avec son budget exact en tokens. Il n'existe pas encore de commande d'assistant utilisable de bout en bout.

#### Protocole Python : deux tokens d'exécution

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

Aucun token `<|pad|>` n'est réservé et `pad_token_id=None` : le pilote n'effectue pas de padding. Le préentraînement lit des blocs fixes par défaut ou des séquences indexées avec `--pack-length` ; les dialogues SFT sont traités un par un à leur longueur réelle, sans remplissage. Le padding serait utile avec des lots de plusieurs dialogues de longueurs différentes, mais n'a pas d'usage dans l'architecture actuelle.

Les sorties, pages externes et demandes utilisateur sont encodées comme du texte ordinaire, même si elles contiennent la représentation d'un token réservé. Cela évite de fabriquer une frontière de message par le texte d'une page ; cela ne supprime pas le risque d'instructions malveillantes présentes dans les documents.

Les exemples SFT utilisent `messages` avec `role` et `content`, ou `role="assistant"` et **`python="source du script"`**. Les résultats restent des messages `role="tool"`. La perte porte sur les scripts et réponses de l'assistant, y compris leurs terminaisons générées ; les rôles, résultats et fins de message injectées après un script sont masqués. Les dialogues sont conservés entiers, sans découpe au milieu d'un échange. L'ancien champ `call` est refusé. Il faut réentraîner le tokenizer et reconstruire les tokens et poids associés à l'ancien vocabulaire ; aucune compatibilité avec l'ancien protocole n'est fournie.

#### API disponible sans import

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

#### Isolation et budgets

[slm/tools.py](slm/tools.py) gère les documents et les opérations autorisées. [slm/python_runtime.py](slm/python_runtime.py) lance [slm/_python_worker.py](slm/_python_worker.py) dans **Bubblewrap sous Linux**. Bubblewrap doit être installé par le système et les espaces de noms utilisateur doivent être disponibles. Leur absence ou un échec d'isolation produit une erreur ; aucun repli sur `exec` dans l'hôte n'est autorisé.

Le sandbox crée des espaces de noms distincts, retire les capacités Linux et interdit la création de nouveaux espaces utilisateur. Il ne monte que le runtime Python, ses bibliothèques système et le worker, en lecture seule. Le projet, les documents de l'hôte, `/home`, `/etc`, `/run`, `/proc` et les variables d'environnement de l'hôte ne sont pas exposés. Le worker n'a aucun accès direct au réseau de l'hôte. Les opérations sont transmises par JSON, avec validation côté hôte des noms, types, paramètres et budgets ; aucun objet Python de l'hôte ne traverse ce canal. Le sandbox et ses descendants sont arrêtés à la fin de chaque script.

Les paramètres sont dans [configs/agent.toml](configs/agent.toml), chargeables par `ToolSession.from_config(...)`. Valeurs initiales : **8 scripts et 8 opérations médiées par session**, **20 000 caractères de code**, **15 secondes de durée**, **2 secondes CPU**, **256 Mio d'espace d'adressage**, et **3 000 caractères maximum pour le résultat rendu**. Les limites CPU et mémoire sont des limites du processus ; les créations de processus, fichiers et core dumps sont également bornées. Les demandes invalides consomment les budgets. Les fonctions Python locales ne consomment pas le budget d'opérations, mais restent soumises aux limites du processus.

Les opérations de consultation conservent leurs propres budgets : HTTPS sur les hôtes autorisés et port standard, vérification des redirections, timeout réseau **10 secondes**, HTML **2 Mio**, documents **500 000 caractères**, lectures **2 000 caractères**, **64 documents et 2 millions de caractères par session**. Ces limites sont indépendantes du crawler de collecte. Un helper de confiance distinct supervise le GET et l’extraction avec une échéance totale, couvrant aussi le DNS, les redirections et les réponses envoyées lentement ; il ne reçoit jamais le script du modèle. Les GET n'envoient ni cookies de navigateur ni authentification de l'utilisateur. Ils peuvent cependant consommer des quotas, révéler les paramètres de l'URL au serveur et avoir des effets si le serveur implémente mal GET.

#### Limites de sécurité

Retirer `open()` et les imports, examiner l'AST ou installer des hooks d'audit Python **ne constitue pas un sandbox**. L'introspection, les objets déjà chargés et l'exécution dynamique peuvent contourner des restrictions du langage. Le filtrage et les hooks sont des garde-fous d'API ; la frontière avec les données et le réseau de l'hôte repose sur l'isolation Linux et la médiation des opérations. Voir la [documentation Python sur `exec`](https://docs.python.org/3.15/builtins/functions.html#exec) et les [principes de sécurité de Bubblewrap](https://github.com/containers/bubblewrap/blob/main/README.md).

Un document malveillant peut inciter le modèle à envoyer des informations dans une URL autorisée ou à produire une réponse trompeuse. Limiter les domaines réduit les destinations possibles sans éliminer ce risque. Le modèle peut aussi fabriquer du texte de sortie ou annoncer un résultat sans avoir appelé d'opération : les traces `ToolSession.operations`, écrites par l'hôte, servent à vérifier les opérations réellement demandées. Leur présence ne prouve pas la justesse de la réponse.

L'isolation partage le noyau Linux de l'hôte et dépend des versions de Python, du noyau et de Bubblewrap. Il ne s'agit pas d'une VM ni d'un dispositif audité pour un service multi-utilisateur hostile. Les tests vérifient des cas précis d'isolation, de contournement, d'épuisement des ressources, de protocole et de tokenisation ; ils ne prouvent pas l'absence de faille. Une mise en production nécessitera une revue de sécurité et une validation du déploiement réel.

</details>

## 9. Évaluer et optimiser l’assistant

- [x] Calculer avec `score` les indicateurs indirects de validité des scripts, réussite et sources. Les correspondances lexicales et les traces déclarées ne suffisent pas à établir la justesse.
- [x] Séparer avec [benchmark](slm/benchmark.py) lecture initiale et génération. Tester sur checkpoint miniature les facteurs RoPE 1 et 4.
- [ ] Automatiser les scénarios réservés avec les opérations réellement enregistrées par l’hôte, les réponses et les passages consultés. Faire relire humainement la pertinence et le soutien de chaque affirmation par les citations.
- [ ] Comparer les catégories de tâches, hallucinations, abstentions, appels inutiles, latence et coût. Cibles initiales à confirmer de 99 % de scripts valides, 80 % de tâches réussies et 95 % de citations étayées.
- [ ] Mesurer le délai avant le premier token, le débit et la mémoire à différentes longueurs. Vérifier l’objectif indicatif de 10 tokens/s sur CPU.
- [ ] Comparer 8k et 16k sur des informations éloignées, des sources multiples et des questions courtes. Tester d’abord une extension RoPE en inférence. Viser une baisse de réussite à 16k d’au plus cinq points par rapport à 8k.
- [ ] **Conditionnel** — si l’extension seule échoue, essayer une adaptation à 16k sur des cas nécessitant réellement le contexte long. Revalider les tâches courtes.
- [ ] Exporter en GGUF et tester avec llama.cpp. Comparer précision réduite et quantification sur la fidélité des marqueurs, les appels, la qualité, la latence et la mémoire.

<details>
<summary>Scénarios, scores et mesures de vitesse</summary>

#### Évaluation et décision de poursuite

Constituer un jeu réservé de **50 à 100 scénarios** : démarches simples, ambiguïtés, absence de résultat, informations contradictoires ou datées, plusieurs sources, pages courtes et instructions parasites. Des cibles initiales proposées dans la configuration sont : **99 % d'appels valides**, **80 % de tâches réussies**, **95 % de citations soutenues par la source**, et une baisse de réussite à 16k d'au plus **5 points** par rapport aux cas comparables à 8k. Ce sont des seuils de décision à réviser, pas des résultats acquis.

`python -m slm score references.jsonl predictions.jsonl` calcule des indicateurs de structure et de présence lexicale. Chaque référence fournit `id`, `required_operations`, `required_terms`, `required_urls`, `supported_urls` ; chaque prédiction fournit le même `id`, `scripts` (liste de sources Python), `operations` (traces de l’exécuteur avec `name` et `status`), `answer` et `urls`. Chaque référence doit comporter au moins une opération, une URL ou un terme exigé. Une URL exigée doit aussi être admise. Une réponse vide échoue. Le score vérifie la syntaxe et les interdictions explicites des scripts, sans les exécuter ; les traces déclarées ne prouvent pas à elles seules une exécution réelle. Les scores sont explicitement nommés `*_proxy` : ils ne prouvent pas la fidélité sémantique ou la pertinence. Compléter par une revue humaine des réponses et des passages cités ; ne pas assimiler un corpus de fixtures à une évaluation du modèle.

Pour la vitesse, `benchmark` sépare le temps de lecture initiale du prompt et le débit des tokens suivants, en FP32, avec longueurs et threads indiqués. Il répète le texte d'un fichier local pour contrôler la taille : ce test mesure le coût, pas la compréhension du contexte long.

```bash
python -m slm benchmark --checkpoint runs/experiment_001/sft/best.pt --tokenizer data/tokenizer.json --prompt question.txt --lengths 1024 4096 7680
python -m slm benchmark --checkpoint runs/experiment_001/sft/best.pt --tokenizer data/tokenizer.json --prompt question.txt --lengths 8192 16000 --rope-factor 2
```

`--rope-factor 2` teste ici une interpolation linéaire expérimentale, sans réentraînement et sans modification du checkpoint. La longueur du prompt plus les tokens générés doit tenir dans la fenêtre. TODO : évaluer d'autres réglages RoPE si nécessaire, mesurer les pics mémoire et la version quantifiée, et exécuter des scénarios réels longs pour valider la qualité à 16k.

</details>

## 10. Préparer un pilote utilisateur et recueillir des retours

Les étapes 10 à 12 sont proposées pour la suite. Les modalités de collecte, l’algorithme de RL et les seuils de déploiement restent à décider.

- [ ] Définir le public pilote, l’interface et les usages couverts. Auditer l’isolation, les quotas, les accès réseau, les erreurs, les journaux et la séparation des sessions avant l’ouverture à plusieurs utilisateurs.
- [ ] Publier une version SFT identifiée et réversible pour le pilote. Conserver une référence stable afin de mesurer les effets des modifications.
- [ ] Définir les données strictement utiles, l’information fournie aux participants, l’accord pour la réutilisation, les accès, la durée de conservation et la procédure de retrait. Tester la suppression avant la collecte.
- [ ] Permettre un avis positif ou négatif, un motif, un commentaire facultatif, une correction proposée ou un choix entre deux réponses avec possibilité d’égalité ou de rejet des deux.
- [ ] Associer chaque retour autorisé à une version du modèle, une tâche, une réponse et aux sources disponibles à cette date. Minimiser et expurger les informations personnelles et les secrets avant réutilisation.
- [ ] Distinguer une source périmée, une panne d’outil, un défaut de recherche et une mauvaise réponse. Corriger le composant responsable avant d’attribuer l’échec au modèle.

## 11. Transformer les retours en données d’apprentissage

- [ ] Filtrer doublons, abus et retours sans contexte exploitable. Échantillonner aussi les requêtes peu représentées et contrôler les biais de sélection.
- [ ] Faire vérifier les corrections factuelles et les préférences par des relecteurs. Traiter les désaccords et conserver les cas ambigus à part. Un vote isolé ne constitue pas une vérité de référence.
- [ ] Orienter les bonnes corrections vers un corpus SFT révisé. Former séparément des paires de réponses préférée et rejetée pour une même demande et des sources comparables.
- [ ] Séparer les données par familles de demandes, sessions et périodes avant toute optimisation. Écarter les recouvrements avec l’examen et conserver un lot de préférences indépendant.
- [ ] Comparer le SFT corrigé au SFT initial. **Conditionnel** — tester une optimisation directe des préférences, par exemple DPO, comme référence distincte du RL avec modèle de récompense.

## 12. Apprentissage par renforcement avec retours utilisateurs et suivi

- [ ] **À décider** — confirmer que la quantité et la cohérence des préférences justifient un essai de RLHF. Fixer le budget de calcul, les critères d’arrêt et la méthode d’optimisation.
- [ ] Entraîner un modèle de récompense sur les préférences vérifiées. Évaluer son accord avec les relecteurs sur des paires inédites et rechercher les biais de longueur, de style et de nombre de citations.
- [ ] Définir les signaux complémentaires vérifiables pour la réussite de la tâche, les sources étayées, l’abstention pertinente, les erreurs et les appels inutiles. Tester leur pondération pour éviter de favoriser les réponses inventées ou les refus systématiques.
- [ ] Produire des trajectoires dans l’environnement contrôlé en conservant les contraintes d’outils. Optimiser une copie du candidat SFT, limiter sa dérive par rapport à la référence et sauvegarder les états nécessaires à la reprise.
- [ ] Rechercher les stratégies qui augmentent la récompense sans aider l’étudiant. Vérifier notamment citations décoratives, sorties d’outils inventées, scripts superflus et réponses inutilement longues.
- [ ] Comparer à l’aveugle le SFT initial, le SFT corrigé et le candidat RL sur les mêmes tâches. Mesurer préférences humaines, exactitude, fidélité des sources, sécurité, latence et coût.
- [ ] Déployer progressivement uniquement si les critères retenus sont satisfaits. Surveiller les régressions par catégorie et tester le retour à la version précédente.
- [ ] Organiser les cycles suivants de revue des retours, correction des sources, entraînement hors ligne et réévaluation. Conserver la traçabilité des versions et exclure toute mise à jour automatique des poids à partir d’un vote brut.
