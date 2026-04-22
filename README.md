# autoresearch — version améliorée

> Boucle d'expériences autonome inspirée de [karpathy/autoresearch](https://github.com/karpathy/autoresearch)

## Ce qui a changé vs l'original

| Feature | Original | Cette version |
|---|---|---|
| GPU requis | ✅ NVIDIA obligatoire | ✅ N'importe quel script Python |
| Agent | Claude Code / Codex | API Anthropic directe |
| Métrique | val_bpb fixe | Configurable (regex) |
| Rollback | git reset | git OU copie fichier |
| Baseline | 1 run | N runs → bruit estimé |
| Confiance | — | Score amélioration/bruit |
| Hypothèse | — | Obligatoire avant toute modif |
| Resume | — | ✅ autoresearch.jsonl |
| Config | hardcodé | config.toml |
| CLI | — | ✅ avec overrides |

## Structure

```
autoresearch.py    ← boucle principale (unique fichier à lancer)
config.toml        ← configuration
GOAL.md            ← instructions pour l'agent Claude (à personnaliser)
autoresearch.jsonl ← log de tous les runs (auto-créé)
run_NNN.log        ← sortie de chaque expérience (auto-créé)
```

## Installation

```bash
pip install anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Usage

```bash
# Lancement avec config par défaut
python autoresearch.py

# Avec config personnalisée
python autoresearch.py --config mon_projet.toml

# Overrides en ligne de commande
python autoresearch.py \
  --target    train.py \
  --command   "python train.py" \
  --metric    'val_loss:\s*([\d.]+)' \
  --iterations 50 \
  --time-budget 120 \
  --no-git

# Resume automatique : relancez simplement la même commande
# autoresearch.jsonl est lu et les runs déjà faits sont chargés
```

## Adapter à votre projet

1. Editez `GOAL.md` pour décrire votre objectif et vos contraintes
2. Adaptez `config.toml` :
   - `target_file` = votre fichier à optimiser
   - `run_command` = commande qui produit la métrique
   - `metric_pattern` = regex pour extraire la valeur (groupe 1)
   - `metric_direction` = `"lower"` ou `"higher"`

## Exemples d'utilisation au-delà du ML

```toml
# Optimiser la vitesse d'un script Python
target_file    = "ingestion.py"
run_command    = "python -c 'import time,ingestion; t=time.time(); ingestion.run(); print(f\"elapsed: {time.time()-t:.3f}\")'"
metric_pattern = 'elapsed:\s*([\d.]+)'
metric_direction = "lower"

# Optimiser un score de test
target_file    = "solver.py"
run_command    = "python run_tests.py --score"
metric_pattern = 'score:\s*([\d.]+)'
metric_direction = "higher"
```

## Mécanique de la boucle

```
GOAL.md + code actuel + historique
         ↓
    Agent Claude
         ↓
  HYPOTHESIS + code modifié
         ↓
    Run expérience
         ↓
  Métrique extraite ?
    Non → REVERT
    Oui → Amélioration suffisante ET confiance suffisante ?
            Oui → KEEP + git commit
            Non → REVERT
         ↓
    Itération suivante
```

## Scoring de confiance

Un changement est gardé si :
1. `metric` est meilleur de ≥ `min_improvement_pct`%
2. `score_confiance = amélioration / bruit_baseline ≥ confidence_threshold`

Le bruit baseline est estimé sur `baseline_runs` runs du code original.
