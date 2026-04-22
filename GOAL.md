# GOAL — Instructions pour l'agent de recherche

## Objectif
Réduire la métrique `val_bpb` (validation bits per byte) — **lower is better**.

## Contexte du code
- `train.py` : fichier que tu peux modifier librement
- `prepare.py` : NE PAS MODIFIER — fourni les données et utilitaires
- Budget temps : 5 minutes par run, ensuite le process est tué proprement

## Axes d'exploration autorisés
- Architecture du modèle (taille, couches, têtes d'attention, dims)
- Optimiseur et hyperparamètres (LR schedule, weight decay, gradient clip)
- Batch size et séquences
- Techniques de régularisation (dropout, norm, etc.)
- Nouvelles mécaniques d'attention ou MLP

## Contraintes
- Une seule modification à la fois — petite et testable
- Ne pas modifier les fonctions de `prepare.py`
- Ne pas augmenter la VRAM au point de faire OOM (< 80 GB)
- Ne pas désactiver l'évaluation de validation

## Idées prometteuses connues (basées sur la littérature 2024-2025)
- Muon optimizer avec learning rates ajustés
- RoPE avec échelle étendue
- SwiGLU vs GELU dans le MLP
- Grouped Query Attention (GQA)
- Gradient checkpointing pour augmenter le batch

## Idées déjà essayées et à éviter
*(mis à jour automatiquement par l'historique)*
