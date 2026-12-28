# Ecoflux AI — Streamlit Dashboard

Application de démonstration pour le suivi d'un procédé de capture du CO₂ par adsorption.

## Important — provenance des données

`dataset.csv` est un **jeu de données synthétique** généré pour mettre au point l'interface et démontrer un pipeline logiciel. Il ne contient aucune mesure réelle du prototype Ecoflux. Les capacités, taux, temps de percée, quantités récupérées et métriques affichés ne doivent pas être présentés comme des résultats expérimentaux.

Avant une démonstration scientifique, remplacer le fichier par des données mesurées et recalculer les métriques sur des cycles indépendants.

## Fonctionnalités

- Vue générale avec KPI de capture, récupération et temps de percée.
- Filtres globaux par adsorbant, période et expérience.
- Monitoring des concentrations et variables opératoires.
- Comparaison des adsorbants par cycle.
- Entraînement et évaluation de démonstration Random Forest / XGBoost.
- Prédiction illustrative du temps restant avant percée.
- Espace assistant fondé sur des règles locales (pas encore un LLM ni un AI Agent Huawei connecté).
- Page de préparation de l'intégration Huawei Cloud (les services ne sont pas connectés dans cette version).
- Export CSV des mesures et des résumés.

## Structure du projet

```text
ecoflux_ai_dashboard/
├── app.py
├── dataset.csv
├── requirements.txt
├── README.md
├── PROMPT_ENGINEERING.md
├── generate_dataset.py
├── .gitignore
└── .streamlit/
    └── config.toml
```

## Installation locale

Python 3.10 à 3.12 recommandé.

```bash
python -m venv .venv
```

Windows PowerShell :

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

macOS / Linux :

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre généralement dans le navigateur à l'adresse locale indiquée dans le terminal (souvent `http://localhost:8501`).

## Régénérer le jeu de données synthétique

```bash
python generate_dataset.py
```

Cette commande remplace `dataset.csv` par un nouveau jeu de données simulé. Conserver le marquage `SIMULATED`.

## Préparer les données réelles

Le schéma attendu est documenté par les colonnes de `dataset.csv`. Au minimum, conserver les identifiants d'expérience, horodatages, type d'adsorbant, concentrations d'entrée/sortie, température, humidité, pression, débit et masse d'adsorbant. Pour entraîner le modèle, chaque cycle doit contenir une observation fiable du moment où le seuil de percée est atteint.

Effectuer la séparation entraînement/test par `experiment_id` ou par cycle complet afin d'éviter la fuite de données entre mesures fortement corrélées.

## Intégration Huawei Cloud — étape ultérieure

Cette version n'effectue aucune connexion réelle à Huawei Cloud. La page Huawei Cloud décrit une architecture cible. Avant une intégration, vérifier dans la région du compte :

- disponibilité, quotas et tarification de IoTDA, RDS, DCS for Redis, OBS et ModelArts ;
- IAM et autorisations minimales ;
- connectivité réseau, règles de sécurité et certificats MQTT ;
- mécanisme explicite de transfert IoTDA vers RDS/OBS ;
- endpoint d'inférence ModelArts.

Ne pas stocker de secrets, mots de passe ou clés AK/SK dans le code ou dans un dépôt Git. Utiliser les secrets Streamlit ou un gestionnaire de secrets adapté.

## Limites scientifiques du prototype

- Le seuil de percée de 10 % de CO₂ sortie/entrée est une convention de démonstration et doit être validé par l'équipe.
- La génération de courbes et la cible de prédiction sont synthétiques.
- Les métriques ML mesurent uniquement la capacité du modèle à reproduire ce dataset simulé.
- L'assistant est déterministe et fondé sur des règles, pas un agent conversationnel génératif.
- Les recommandations n'actionnent aucun équipement ; les systèmes de sécurité matériels doivent rester indépendants.
