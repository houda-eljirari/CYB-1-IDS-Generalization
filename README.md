# CYB-1 — Cross-Dataset and Chronological Generalization of Network Intrusion Detectors

---

## 1. Présentation

Ce projet étudie la capacité de modèles de détection d'intrusion (IDS) à conserver leurs performances lorsqu'ils sont évalués sur un jeu de données différent de celui utilisé pour leur entraînement, ainsi que sur des périodes temporelles ultérieures.

Deux benchmarks publics sont étudiés : **CIC-IDS2017** et **UNSW-NB15**. Le protocole repose sur une représentation commune de cinq variables de flux réseau et une cible binaire distinguant le trafic bénin du trafic d'attaque.

L'étude examine l'effet du choix du seuil de décision, de la répétition de vecteurs de caractéristiques, du retrait ou de la permutation de variables et de la séparation chronologique des observations.

## 2. Questions de recherche

1. Dans quelle mesure les performances mesurées sur un dataset se maintiennent-elles lors du transfert vers l'autre dataset ?
2. Dans quelle mesure les conclusions dépendent-elles du seuil de décision et de la population d'observations évaluée ?
3. Quel est l'effet du retrait ou de la permutation des variables communes sur les performances ?
4. Les modèles conservent-ils leurs performances lorsqu'ils sont évalués sur des périodes ultérieures ?

Une baisse de performance en transfert ne prouve pas, à elle seule, une fuite de données ou un défaut d'implémentation. Elle peut refléter un décalage de distribution, des différences de collecte ou de labellisation.

## 3. Jeux de données et représentation commune

Sources officielles :
- [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)
- [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

Les fichiers bruts ne sont pas distribués dans ce dépôt. Ils doivent être téléchargés depuis leurs sources officielles et placés sous `data/raw/`, selon l'organisation attendue par le notebook 02 et le script temporel.

Les échantillons harmonisés archivés contiennent chacun **100 000 observations** et les cinq variables suivantes :

| Variable | Description |
|---|---|
| `flow_duration_s` | Durée du flux, en secondes |
| `fwd_packets` | Nombre de paquets dans le sens aller |
| `bwd_packets` | Nombre de paquets dans le sens retour |
| `fwd_bytes` | Nombre d'octets dans le sens aller |
| `bwd_bytes` | Nombre d'octets dans le sens retour |

La cible binaire est `target` : `0` pour le trafic bénin et `1` pour le trafic d'attaque. La durée CIC, fournie en microsecondes dans les fichiers sources, est convertie en secondes lors de l'harmonisation.

Les échantillons et les partitions sont décrits dans `results/tables/harmonization_manifest_v2.json`. Les empreintes SHA-256 de ce manifeste permettent de vérifier les fichiers harmonisés. Les groupes sont définis par l'égalité exacte des cinq variables ; ils ne représentent pas nécessairement des sessions, des hôtes ou des attaques identiques.

## 4. Modèles et protocole d'évaluation

Trois modèles tabulaires sont étudiés : régression logistique avec pondération des classes, Random Forest avec pondération `balanced_subsample` et perceptron multicouche (MLP). Les graines utilisées sont `42`, `123` et `2026`.

### 4.1 Évaluation intra-dataset

Le notebook 03 établit les baselines intra-dataset avec une sélection du seuil fondée sur les prédictions out-of-fold (OOF) des plis internes, puis un réentraînement sur l'ensemble du train externe.

### 4.2 Évaluation cross-dataset

Le notebook 04 évalue les deux directions :
- CIC-IDS2017 → UNSW-NB15 ;
- UNSW-NB15 → CIC-IDS2017.

Pour chaque direction, modèle, pli externe et graine, le modèle est entraîné sur la source. Le seuil est sélectionné sur le premier split interne groupé du train externe. Le même modèle et le même seuil sont ensuite utilisés sur le test source et sur l'échantillon cible complet.

Le notebook 07 analyse les prédictions archivées, recalcule les métriques et compare les erreurs. La baseline OOF du notebook 03 utilise une procédure de sélection du seuil et de réentraînement différente : les comparaisons entre ces protocoles sont descriptives.

### 4.3 Seuils et métriques

Le notebook 05 compare le seuil sélectionné sur la validation source au seuil fixe `0.5`, à partir des scores archivés, sans nouvel entraînement. L'Average Precision (AP) et la ROC-AUC ne dépendent pas du seuil ; les métriques fondées sur les prédictions binaires peuvent changer.

Les métriques comprennent notamment AP / PR-AUC, F1-score, précision, rappel, FPR, FNR, taux d'alertes, accuracy et balanced accuracy. L'AP doit être interprétée en tenant compte de la prévalence de la classe positive.

### 4.4 Ablation et permutation

`src/evaluation/feature_ablation.py` réalise les analyses pour la régression logistique et Random Forest :
- **LOFO (Leave-One-Feature-Out)** : retrait successif de chacune des cinq variables, réentraînement et sélection d'un seuil sur la validation source ;
- **Permutation** : permutation d'une variable à la fois sur le test source, avec trois répétitions, pour mesurer la variation d'AP.

Les groupes des partitions sont définis à partir des cinq variables initiales et ne sont pas redéfinis après retrait d'une variable. La permutation est réalisée sur le test source, pas sur la cible.

### 4.5 Évaluation chronologique

`src/evaluation/temporal_evaluation.py` reconstruit les informations temporelles à partir des fichiers bruts et vérifie que les lignes correspondent aux échantillons harmonisés archivés.

- CIC-IDS2017 : lundi et mardi pour l'entraînement, mercredi pour la validation, jeudi et vendredi pour le test.
- UNSW-NB15 : coupures aux quantiles 60 % et 80 % des heures de début des flux.

Les flux qui traversent une frontière temporelle sont exclus. Un vecteur identique est conservé dans sa première phase admissible. Les deux protocoles sont propres à chaque dataset et ne sont pas strictement équivalents : les résultats combinent l'effet du temps, la composition des périodes et les règles d'exclusion.

## 5. Structure du dépôt

```text
CYB-1-IDS-Generalization/
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_dataset_harmonization.ipynb
│   ├── 03_intra_dataset_baselines.ipynb
│   ├── 04_cross_dataset_evaluation.ipynb
│   ├── 05_threshold_ablation.ipynb
│   └── 07_member_b_cross_dataset_analysis.ipynb
├── src/
│   ├── evaluation/
│   │   ├── feature_ablation.py
│   │   └── temporal_evaluation.py
│   └── visualization/
│       └── evaluation_figures.py
├── data/                 # Données locales, non versionnées
├── results/
│   ├── predictions/
│   ├── tables/
│   └── figures/
├── requirements.txt
└── README.md
```

Arborescence indicative des principaux éléments : les dossiers de données locaux peuvent être absents d'un clone avant préparation.

## 6. Installation

Environnement de référence déclaré pour les expériences complémentaires : **Python 3.12.3**.

Sous Windows PowerShell :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pour ouvrir les notebooks :

```powershell
python -m jupyter lab
```

L'installation ne télécharge pas les datasets.

## 7. Préparation des données

1. Télécharger CIC-IDS2017 et UNSW-NB15 depuis les sources officielles.
2. Placer les huit CSV CIC sous `data/raw/CIC-IDS2017/`.
3. Placer `UNSW-NB15_1.csv` à `UNSW-NB15_4.csv` et `NUSW-NB15_features.csv` sous `data/raw/UNSW-NB15/`.
4. Ouvrir et exécuter `notebooks/02_dataset_harmonization.ipynb`.
5. Vérifier les empreintes SHA-256 et les chemins de `results/tables/harmonization_manifest_v2.json`.

Le notebook 02 génère les échantillons harmonisés et les partitions v2. Ne pas écraser manuellement les partitions archivées sans vérifier les conséquences sur les résultats existants.

## 8. Ordre d'exécution

1. `notebooks/01_data_audit.ipynb` — audit initial ;
2. `notebooks/02_dataset_harmonization.ipynb` — harmonisation ;
3. `notebooks/03_intra_dataset_baselines.ipynb` — baselines intra-dataset ;
4. `notebooks/04_cross_dataset_evaluation.ipynb` — entraînements et évaluations cross-dataset ;
5. `notebooks/05_threshold_ablation.ipynb` — sensibilité aux seuils à partir des prédictions ;
6. `notebooks/07_member_b_cross_dataset_analysis.ipynb` — métriques et analyse des erreurs.

Les notebooks 03 et 04 peuvent entraîner à nouveau les modèles. Les notebooks 05 et 07 exploitent les résultats et prédictions archivés.

## 9. Reproduction des analyses complémentaires

Exécuter depuis la racine du dépôt.

### Ablation LOFO

```powershell
python src/evaluation/feature_ablation.py --model logistic --analysis lofo
python src/evaluation/feature_ablation.py --model forest --analysis lofo
```

### Permutation sur le test source

```powershell
python src/evaluation/feature_ablation.py --model logistic --analysis permutation
python src/evaluation/feature_ablation.py --model forest --analysis permutation
```

Pour lancer les deux analyses avec checkpoints de reprise :

```powershell
python src/evaluation/feature_ablation.py --model logistic --analysis both --resume
python src/evaluation/feature_ablation.py --model forest --analysis both --resume
```

Le mode `--resume` utilise `data/processed/feature_audit/` et nécessite les mêmes données, partitions et prédictions archivées.

### Évaluation chronologique

Audit des partitions uniquement :

```powershell
python src/evaluation/temporal_evaluation.py --audit-only
```

Audit et entraînement/évaluation :

```powershell
python src/evaluation/temporal_evaluation.py
```

### Figures complémentaires

Après génération ou présence des tableaux requis :

```powershell
python src/visualization/evaluation_figures.py
```

## 10. Résultats archivés

Les principaux résultats complémentaires comprennent :

- `results/tables/member_b_comparison.csv`
- `results/tables/member_b_error_summary.csv`
- `results/tables/feature_ablation_logistic_summary.csv`
- `results/tables/feature_ablation_forest_summary.csv`
- `results/tables/feature_permutation_logistic_summary.csv`
- `results/tables/feature_permutation_forest_summary.csv`
- `results/tables/temporal_splits_audit.csv`
- `results/tables/temporal_evaluation_runs.csv`
- `results/tables/temporal_evaluation_summary.csv`

Figures :
- `results/figures/member_b_generalisation.svg`
- `results/figures/feature_ablation_cross.svg`
- `results/figures/temporal_evaluation.svg`

Les résultats archivés correspondent à une exécution et à un protocole donnés. Une nouvelle exécution peut produire de légères différences selon les versions logicielles et l'environnement matériel. Les valeurs d'une publication doivent être contrôlées à partir des fichiers de résultats archivés associés à la version de code citée.

## 11. Reproductibilité et limites

- Les graines, partitions et échantillons sont documentés dans les notebooks et manifestes.
- Le manifeste v2 contient les empreintes SHA-256 des échantillons.
- Les prédictions `.npz` permettent de recalculer certaines métriques et de réaliser des analyses de seuil sans réentraînement.
- Les groupes représentent des vecteurs identiques sur cinq variables ; ils ne prouvent pas l'identité d'une session ou d'un hôte.
- Les protocoles chronologiques des deux datasets ne sont pas parfaitement comparables.
- Une AP élevée doit être interprétée par rapport à la prévalence.
- Un seuil choisi sur la validation source ne garantit pas le même FPR sur la cible.
- Les données brutes ne sont pas incluses ; leur disponibilité et leurs conditions d'utilisation dépendent de leurs fournisseurs.

