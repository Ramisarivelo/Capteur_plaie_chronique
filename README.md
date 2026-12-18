# Capteurs et plaies chroniques

**Peut-on retrouver le statut consigné lors d’une mesure à partir de onze caractéristiques ?** Ce projet de travaux pratiques compare cinq classifieurs sur quatre statuts. Il étudie une classification à la date de mesure. Le fichier ne fournit ni statut futur à échéance fixe, ni trajectoire fiable par plaie.

[Notebook CRISP-DM](notebooks/projet_plaies_chroniques.ipynb) · [Dictionnaire des données](docs/donnees.md) · [Métriques complètes](results/metrics/evaluation.json) · [Code](src/plaies/)

![Répartition des quatre statuts et séparation des 50 identifiants](results/figures/dashboard.png)

## Résultat principal

Sur **57 mesures de 10 identifiants réservés**, Random Forest retrouve 11 statuts. Une règle qui choisit systématiquement le statut le plus fréquent de l’entraînement, « stagnante », en retrouve 16. Le modèle obtient un meilleur F1 macro, mais son exactitude reste inférieure à celle de cette règle.

| Méthode | Réponses justes | Exactitude | F1 macro |
|---|---:|---:|---:|
| Classe majoritaire | 16 / 57 | 28,07 % | 0,1096 |
| Random Forest | 11 / 57 | 19,30 % | 0,1412 |

Le F1 macro donne un poids égal à chaque classe. Random Forest reconnaît 5 des 14 cas « aggravation » et 6 des 16 cas « stagnante ». Il ne reconnaît **aucun** des 15 cas « amélioration » ni des 12 cas « en cours ». Le gain sur le F1 macro ne suffit donc pas pour conclure à une classification fiable.

![Matrice des classes observées et estimées sur les 57 mesures réservées](results/figures/matrice_confusion.png)

> **Limite d’usage.** Cet exercice pédagogique ne doit servir à aucune décision de soins, alerte, estimation de risque ou prédiction de l’évolution d’une plaie. Les résultats décrivent une seule partition d’un petit jeu déjà étudié lors des travaux pratiques.

## Démarche

1. **Vérifier les données.** Le fichier fourni par le formateur contient 312 lignes et 14 champs. Après retrait de 12 doublons stricts, il reste 300 mesures. Les contrôles portent sur les dates, les catégories, les plages de saisie et les valeurs manquantes. [Voir le bilan de qualité](results/figures/qualite.png).
2. **Séparer les groupes.** Les 50 valeurs distinctes de `patient_id` servent uniquement à répartir les lignes. Quarante identifiants forment le jeu de développement de 243 mesures. Dix autres forment le test de 57 mesures. Aucune clé n’est partagée. Pour 47 identifiants, le sexe renseigné varie après normalisation. On ne peut donc pas assimiler les clés à 50 patients vérifiés.
3. **Préparer les variables dans chaque pli.** La médiane des variables numériques, le mode des catégories, l’encodage et la standardisation sont ajustés sur l’entraînement du pli. Le statut, la date et l’identifiant restent exclus des onze entrées. Les paramètres de comparaison sont définis dans [model.py](src/plaies/model.py).
4. **Comparer sans utiliser le test.** Les cinq classifieurs et la référence partagent les mêmes cinq plis internes, stratifiés par classe et disjoints par identifiant. La moyenne du F1 macro départage les classifieurs. Le choix des groupes et les algorithmes aléatoires utilisent la graine 42.
5. **Évaluer et sauvegarder.** Le pipeline conservé est celui ajusté sur les 243 mesures de développement. Il est rechargé et ses prédictions sont vérifiées. Les mesures du test restent exclues de son ajustement.

| Méthode | F1 macro moyen sur 5 plis | Écart-type |
|---|---:|---:|
| Random Forest | 0,3161 | 0,0562 |
| Gradient Boosting | 0,3084 | 0,0704 |
| SVM à noyau RBF | 0,3026 | 0,0440 |
| Régression logistique | 0,3018 | 0,0536 |
| K plus proches voisins | 0,2628 | 0,0359 |
| Classe majoritaire | 0,1107 | 0,0057 |

[Comparer les modèles](results/figures/comparaison_modeles.png) · [Comparer l’exactitude et le F1 macro sur le test](results/figures/test_reference.png)

L’écart entre le F1 macro en validation interne et celui du test signale une généralisation fragile. Le classement des modèles ne constitue pas une preuve de supériorité sur de nouvelles données. Pour étudier une évolution future, il faudrait notamment une clé stable par plaie, des observations ordonnées, un horizon explicite et une nouvelle cohorte d’évaluation.

## Utilisation

### Consulter les résultats sans les données

Les figures, le rapport JSON et le notebook sont accessibles sans les mesures individuelles. Le notebook affiche les résultats conservés et indique si les contrôles locaux ont pu être exécutés.

Commandes pour une invite Windows avec Python 3.13 installé.

```bat
git clone https://github.com/Ramisarivelo/Capteur_plaie_chronique.git
cd Capteur_plaie_chronique
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -e ".[dev,notebook]"
python -m pytest -q
jupyter lab notebooks/projet_plaies_chroniques.ipynb
```

Sous Linux ou macOS, créer l’environnement avec `python3.13 -m venv .venv` et l’activer avec `source .venv/bin/activate`. Les deux contrôles qui dépendent des fichiers de formation sont ignorés lorsqu’ils sont absents.

### Reproduire l’entraînement en local

Le formateur a fourni le CSV pendant un exercice. La source de distribution initiale et la licence n’ont pas été vérifiées. Les CSV, les sauvegardes, les prédictions individuelles et les poids entraînés restent locaux. Pour reproduire les scores, il faut disposer de la même version autorisée du [fichier de formation](docs/donnees.md).

Déposer le fichier dans `data/raw/capteurs_plaies_chroniques.csv` puis exécuter ces commandes depuis la racine.

```bat
plaies train
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

La commande régénère les figures et le rapport. Elle écrit aussi le pipeline intégral dans `models/modele_final.joblib` et ses versions, colonnes et empreinte SHA-256 dans `models/modele_final.json`. Utiliser uniquement un modèle local de confiance. La vérification de l’empreinte contrôle la cohérence du fichier avec le manifeste.

### Classer un lot de mesures

Préparer un CSV UTF-8 avec les onze [champs d’entrée](docs/donnees.md), sans le statut. La sortie suit l’ordre des lignes et contient uniquement `ligne` et `statut_estime`. Elle ne déclenche aucune alerte.

```bat
plaies predict --input data/raw/mesures.csv --output outputs/predictions.csv
```

## Organisation

```text
Capteur_plaie_chronique/
├── data/                 # Fichiers locaux bruts et contrôlés
├── docs/donnees.md       # Schéma et règles de nettoyage
├── notebooks/            # Étude CRISP-DM
├── src/plaies/
│   ├── data.py           # Audit et transformations déterministes
│   ├── model.py          # Partitions et comparaison des classifieurs
│   ├── artifact.py       # Sauvegarde, intégrité et inférence
│   ├── plots.py          # Visualisations agrégées
│   └── cli.py            # Commandes train et predict
├── models/               # Modèle et manifeste locaux
├── results/
│   ├── figures/          # Cinq graphiques et une miniature
│   └── metrics/          # Scores par classe et par pli
├── outputs/              # Résultats individuels locaux
├── tests/                # Tests du schéma, des partitions et du modèle
└── pyproject.toml        # Dépendances et commandes
```
