# SLM

Custom SLM

## Collecte des données

[Site à expliquer](https://ma-vie-etudiante.centralelille.fr/)

Il faudra compléter par d'autres sources, en particulier avec des textes plus longs et moins fractionnés.

Il faudra aussi prendre en compte le fait que ces données vont changer, car le site contient des actualités, mais que le SLM ne devra pas forcément les utiliser. Il doit apprendre à parler, mais ensuite scrapper en direct pour retrouver les informations.

## Tokenizer

## Architecture

### Calculs

L'IA doit pouvoir tourner sur 1 CPU si possible. En tout cas, elle doit pouvoir tourner relativement vite sans GPU. L'idée n'est pas de faire une IA très performante, elle doit simplement pouvoir rediriger vers des ressources pertinentes.

## Entraînement

## Agent

### Contexte

Le contexte doit être suffisant pour contenir les instructions systèmes, la demande de l'utilisateur, et les résultats des commandes de scrapping sur le site.

Les instructions systèmes peuvent contenir des commandes à exécuter, d'où le côté agentique du projet. Commandes "pures", sans modification de la machine hôte de l'agent ni du serveur scrappé, par exemple des `cURL GET` et des `grep`
