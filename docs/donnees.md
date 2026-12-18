# Données et contrôles

Le fichier d’exercice a été fourni par le formateur lors de travaux pratiques. Son origine initiale, les modalités de collecte, son caractère simulé ou réel et les droits de redistribution restent indéterminés. Le dépôt ne contient aucune observation individuelle. Les tests unitaires utilisent des exemples techniques indépendants des scores publiés.

## Contrat du fichier

Utiliser un CSV UTF-8 avec une virgule comme séparateur, le point pour les décimales et une seule ligne d’en-tête. Une cellule vide ou `NA` représente une valeur manquante. Les contrôles par défaut reprennent des conventions du projet pédagogique. Ils ne constituent pas des normes physiologiques.

| Champ | Traitement |
|---|---|
| `age` | Nombre entre 0 et 110 |
| `surface_cm2` | Nombre positif ou nul |
| `temperature_c` | Nombre entre 20 et 42 |
| `humidite_pct` | Nombre entre 0 et 100 |
| `score_douleur` | Nombre entre 0 et 10 |
| `jours_evolution` | Nombre entre 0 et 730 |
| `phototype_peau` | Niveaux ordonnés I à VI |
| `exsudat` | Faible, modéré, important. « modere » est harmonisé en « modéré ». |
| `sexe` | Codes du fichier F, H et M. H et M sont regroupés. |
| `type_plaie` | Catégorie, normalisation des espaces extérieurs et de la casse |
| `localisation` | Catégorie, normalisation des espaces extérieurs et de la casse |

Les noms des onze colonnes sont obligatoires. Les entrées hors bornes, non numériques ou hors nomenclature ordinale deviennent manquantes. Les catégories nominales inédites sont tolérées par l’encodeur. Une ligne intégralement inexploitable bloque le traitement. L’imputation s’effectue dans le pipeline après séparation des groupes. Le fichier intermédiaire local `data/processed/mesures_controlees.csv` conserve donc des valeurs manquantes.

## Champs supplémentaires pour l’entraînement

| Champ | Usage |
|---|---|
| `patient_id` | Clé de regroupement non vide, lue comme texte |
| `date_mesure` | Date obligatoire au format AAAA-MM-JJ, JJ-MM-AAAA ou JJ/MM/AAAA |
| `statut_cicatrisation` | Libellé requis parmi aggravation, amélioration, en cours, stagnante |

Les onze champs, l’identifiant, la date et le statut servent à reconnaître les doublons stricts avant harmonisation des valeurs. Une même clé et une même date peuvent correspondre à plusieurs mesures. Les six lignes concernées après dédoublonnage sont conservées. Aucune chronologie de plaie n’est reconstruite.

Les valeurs de sexe et de phototype varient chacune dans 47 groupes. Aucun remplacement par un profil supposé n’est effectué. Le signal associé aux identifiants ne peut servir à inférer une identité.

## Lecture des résultats

Le rapport [evaluation.json](../results/metrics/evaluation.json) expose les effectifs, les contrôles de séparation, les résultats par pli et la matrice de confusion. L’ordre des lignes réelles et des colonnes estimées est celui de `labels`. Le F1 macro est la moyenne non pondérée des quatre F1, avec zéro en cas de division indéfinie. L’exactitude est le nombre de classifications justes divisé par le nombre de mesures. Les métriques portent sur des lignes et non sur des personnes.

Les dossiers `data/`, `archive/`, `outputs/` et `models/` sont exclus de Git. Le notebook est diffusé sans sorties enregistrées. Si vous réentraînez le projet, examinez les nouveaux tableaux agrégés avant toute diffusion.
