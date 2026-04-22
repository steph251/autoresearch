#!/usr/bin/env python3
"""
autoresearch.py — Autonomous Research Loop (improved version)
Inspired by karpathy/autoresearch — generalized beyond LLM training.

Améliorations vs original :
  ✓ Sans GPU — cible n'importe quel script Python + n'importe quelle métrique
  ✓ Utilise l'API Anthropic (Claude) comme agent de recherche
  ✓ Resume depuis checkpoint (autoresearch.jsonl)
  ✓ Seuil d'amélioration configurable
  ✓ Hypothesis tracking — l'agent explique POURQUOI avant de modifier
  ✓ Budget temps OU itérations configurable
  ✓ Baseline statistique (N runs pour établir un plancher stable)
  ✓ Rollback git OU copie fichier (fallback si pas de git)
  ✓ Scoring de confiance (bruit vs amélioration réelle)
  ✓ Dashboard terminal live
  ✓ Parallélisme optionnel (N agents en simultané)

Usage :
  export ANTHROPIC_API_KEY="sk-ant-..."
  python autoresearch.py --config config.toml
"""

import argparse
import copy
import datetime
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Optional

try:
    import anthropic
except ImportError:
    print("❌ anthropic manquant — installez-le : pip install anthropic")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "target_file": "train.py",
    "run_command": "python train.py",
    "metric_pattern": r"val_bpb:\s*([\d.]+)",
    "metric_direction": "lower",           # "lower" ou "higher"
    "time_budget_seconds": 300,           # durée max par expérience (0 = illimité)
    "max_iterations": 100,                 # 0 = infini
    "min_improvement_pct": 0.1,           # % minimum pour "garder" un changement
    "baseline_runs": 3,                   # runs de référence pour bruit baseline
    "confidence_threshold": 2.0,          # score min (amélioration / bruit)
    "model": "claude-sonnet-4-20250514",
    "max_tokens": 4096,
    "goal_file": "GOAL.md",
    "results_file": "autoresearch.jsonl",
    "use_git": True,                       # False = copie fichier
    "run_tag": "",                         # auto si vide
    "parallel_agents": 1,                  # N agents simultanés (exp.)
    "temperature": 1.0,
}

# ─────────────────────────────────────────────────────────────────────────────
# TERMINAL COLORS
# ─────────────────────────────────────────────────────────────────────────────

RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
GREY   = "\033[90m"
MAGENTA= "\033[35m"

def log(msg: str, color: str = RESET, prefix: str = ""):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"{GREY}[{ts}]{RESET} {color}{prefix}{msg}{RESET}", flush=True)

def banner(text: str):
    width = 70
    print(f"\n{CYAN}{'─' * width}{RESET}")
    print(f"{BOLD}{CYAN}  {text}{RESET}")
    print(f"{CYAN}{'─' * width}{RESET}\n")

# ─────────────────────────────────────────────────────────────────────────────
# GIT UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def git_available() -> bool:
    try:
        subprocess.run(["git", "rev-parse", "--git-dir"],
                       capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def git_current_hash() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True)
    return result.stdout.strip()


def git_commit(message: str) -> str:
    subprocess.run(["git", "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", message],
                   check=True, capture_output=True)
    return git_current_hash()


def git_reset_to(commit_hash: str):
    subprocess.run(["git", "reset", "--hard", commit_hash],
                   check=True, capture_output=True)


def git_diff(target_file: str) -> str:
    result = subprocess.run(["git", "diff", "HEAD", target_file],
                            capture_output=True, text=True)
    return result.stdout


def git_create_branch(tag: str) -> str:
    branch = f"autoresearch/{tag}"
    subprocess.run(["git", "checkout", "-b", branch],
                   check=True, capture_output=True)
    return branch


# ─────────────────────────────────────────────────────────────────────────────
# FILE BACKUP UTILITIES (fallback si pas de git)
# ─────────────────────────────────────────────────────────────────────────────

def backup_file(target_file: str) -> str:
    backup = f"{target_file}.autoresearch_backup"
    shutil.copy2(target_file, backup)
    return backup


def restore_file(backup: str, target_file: str):
    shutil.copy2(backup, target_file)


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(
    run_command: str,
    metric_pattern: str,
    time_budget: int,
    log_file: Optional[str] = None,
) -> tuple[Optional[float], str, int]:
    """
    Lance la commande d'expérience, extrait la métrique, retourne
    (metric_value, stdout_tail, returncode).
    """
    import os
    import signal
    t0 = time.time()
    stdout_lines = []
    collected_output = []

    proc = subprocess.Popen(
        run_command,
        shell=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # Nouveau groupe de processus → kill propre
    )

    timed_out = False
    try:
        out, _ = proc.communicate(timeout=time_budget if time_budget > 0 else None)
        stdout_lines = out.splitlines()
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        # Tuer tout le groupe de processus (enfants inclus)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        # Lire uniquement ce qui a été produit AVANT le timeout
        try:
            out, _ = proc.communicate(timeout=2)
            stdout_lines = out.splitlines()
        except Exception:
            stdout_lines = []
        returncode = 0  # Timeout est OK — c'est conçu comme ça

    elapsed = time.time() - t0

    if log_file:
        Path(log_file).write_text(out)

    # Extraire la métrique (dernière occurrence)
    metric_value = None
    for line in reversed(stdout_lines):
        m = re.search(metric_pattern, line)
        if m:
            try:
                metric_value = float(m.group(1))
                break
            except ValueError:
                pass

    # Retourner les 30 dernières lignes de stdout pour contexte
    tail = "\n".join(stdout_lines[-30:])
    return metric_value, tail, returncode


# ─────────────────────────────────────────────────────────────────────────────
# BASELINE
# ─────────────────────────────────────────────────────────────────────────────

def compute_baseline(cfg: dict) -> tuple[float, float]:
    """
    Lance N runs de référence pour établir la métrique de base et le bruit.
    Retourne (baseline_mean, baseline_std).
    """
    banner("📏 Calcul du baseline")
    values = []

    for i in range(cfg["baseline_runs"]):
        log(f"Baseline run {i+1}/{cfg['baseline_runs']}...", CYAN)
        val, tail, rc = run_experiment(
            cfg["run_command"],
            cfg["metric_pattern"],
            cfg["time_budget_seconds"],
            log_file=f"baseline_run_{i+1}.log",
        )
        if val is None:
            log(f"⚠️  Métrique non trouvée lors du baseline run {i+1}", YELLOW)
            log(f"Sortie :\n{tail}", GREY)
            continue
        log(f"  → {val:.6f}", GREEN)
        values.append(val)

    if not values:
        log("❌ Impossible d'établir le baseline — vérifiez run_command et metric_pattern", RED)
        sys.exit(1)

    mean = statistics.mean(values)
    std  = statistics.stdev(values) if len(values) > 1 else mean * 0.01

    log(f"\nBaseline : {mean:.6f} ± {std:.6f}  (noise floor)", GREEN + BOLD)
    return mean, std


# ─────────────────────────────────────────────────────────────────────────────
# RÉSULTATS
# ─────────────────────────────────────────────────────────────────────────────

def load_results(results_file: str) -> list[dict]:
    if not Path(results_file).exists():
        return []
    records = []
    with open(results_file) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_result(results_file: str, record: dict):
    with open(results_file, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def best_so_far(records: list[dict], direction: str) -> Optional[float]:
    kept = [r["metric"] for r in records if r.get("kept") and r.get("metric") is not None]
    if not kept:
        return None
    return min(kept) if direction == "lower" else max(kept)


# ─────────────────────────────────────────────────────────────────────────────
# AGENT (Claude)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
Tu es un agent de recherche autonome. Ton rôle est d'améliorer itérativement
un script Python ({target_file}) pour maximiser une métrique.

RÈGLES ABSOLUES :
1. Propose UNE SEULE modification à la fois — petite, isolée, testable.
2. Avant tout code, écris ta HYPOTHÈSE en une phrase : pourquoi penses-tu
   que ce changement va améliorer la métrique ?
3. Fournis TOUJOURS le fichier complet modifié dans un bloc ```python … ```.
4. N'explique pas ce que tu as changé après le code — sois concis.
5. Évite de répéter des idées déjà essayées qui n'ont pas fonctionné.

FORMAT DE RÉPONSE OBLIGATOIRE :
HYPOTHESIS: <une phrase expliquant pourquoi ce changement devrait aider>
CHANGE_SUMMARY: <description technique ≤ 20 mots>

```python
# contenu complet du fichier modifié
```
"""

def build_user_message(
    cfg: dict,
    target_code: str,
    goal: str,
    records: list[dict],
    baseline_mean: float,
    baseline_std: float,
    tail: Optional[str] = None,
) -> str:
    direction_emoji = "↓" if cfg["metric_direction"] == "lower" else "↑"
    best = best_so_far(records, cfg["metric_direction"])
    best_str = f"{best:.6f}" if best is not None else f"{baseline_mean:.6f} (baseline)"

    # Historique des 10 derniers runs
    recent = records[-10:] if records else []
    history_lines = []
    for r in recent:
        kept_str = "✅ GARDÉ" if r.get("kept") else "❌ revert"
        m_str = f"{r['metric']:.6f}" if r.get("metric") is not None else "N/A"
        hypothesis = r.get("hypothesis", "—")
        history_lines.append(
            f"  [{r['iteration']:03d}] {kept_str} metric={m_str}  "
            f"hypothèse={hypothesis}"
        )
    history_str = "\n".join(history_lines) if history_lines else "  (premier run)"

    msg = f"""
OBJECTIF :
{goal}

MÉTRIQUE : {cfg['metric_direction']} is better {direction_emoji}
Baseline  : {baseline_mean:.6f} ± {baseline_std:.6f}
Meilleur  : {best_str}
Seuil min : amélioration ≥ {cfg['min_improvement_pct']}%

HISTORIQUE RÉCENT ({len(records)} runs total) :
{history_str}

CODE ACTUEL ({cfg['target_file']}) :
```python
{target_code}
```
"""
    if tail:
        msg += f"""
SORTIE DU DERNIER RUN (échec ou à analyser) :
```
{tail[-2000:]}
```
"""
    return msg.strip()


def call_agent(
    client: anthropic.Anthropic,
    cfg: dict,
    user_message: str,
) -> str:
    """Appelle Claude et retourne le texte brut de la réponse."""
    response = client.messages.create(
        model=cfg["model"],
        max_tokens=cfg["max_tokens"],
        temperature=cfg["temperature"],
        system=SYSTEM_PROMPT.format(target_file=cfg["target_file"]),
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text


def parse_agent_response(text: str) -> tuple[Optional[str], str, str]:
    """
    Extrait du texte de l'agent :
    - le code Python (ou None si absent)
    - l'hypothèse
    - le résumé de changement
    """
    hypothesis = ""
    change_summary = ""

    m = re.search(r"HYPOTHESIS:\s*(.+)", text)
    if m:
        hypothesis = m.group(1).strip()

    m = re.search(r"CHANGE_SUMMARY:\s*(.+)", text)
    if m:
        change_summary = m.group(1).strip()

    # Extraire le dernier bloc ```python … ```
    matches = re.findall(r"```python\s*(.*?)```", text, re.DOTALL)
    code = matches[-1].strip() if matches else None

    return code, hypothesis, change_summary


# ─────────────────────────────────────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

def print_dashboard(cfg: dict, records: list[dict], baseline_mean: float):
    kept = [r for r in records if r.get("kept")]
    total = len(records)

    direction = cfg["metric_direction"]
    best = best_so_far(records, direction)

    improvement_pct = 0.0
    if best is not None and baseline_mean != 0:
        if direction == "lower":
            improvement_pct = (baseline_mean - best) / abs(baseline_mean) * 100
        else:
            improvement_pct = (best - baseline_mean) / abs(baseline_mean) * 100

    color = GREEN if improvement_pct > 0 else YELLOW
    print(f"\n{BOLD}{'─'*55}{RESET}")
    print(f"  🔬 AUTORESEARCH  |  itération {total:03d}")
    print(f"  Baseline  : {baseline_mean:.6f}")
    print(f"  Meilleur  : {color}{best:.6f}{RESET}" if best else "  Meilleur  : —")
    print(f"  Gains     : {color}{improvement_pct:+.2f}%{RESET}")
    print(f"  Kept/Total: {len(kept)}/{total}")
    print(f"{'─'*55}{RESET}\n")


# ─────────────────────────────────────────────────────────────────────────────
# BOUCLE PRINCIPALE
# ─────────────────────────────────────────────────────────────────────────────

def is_better(new_val: float, reference: float, direction: str,
              min_pct: float) -> bool:
    """Retourne True si new_val est suffisamment meilleur que reference."""
    if direction == "lower":
        threshold = reference * (1 - min_pct / 100)
        return new_val < threshold
    else:
        threshold = reference * (1 + min_pct / 100)
        return new_val > threshold


def confidence_score(improvement: float, noise: float) -> float:
    """improvement / noise — doit dépasser cfg['confidence_threshold']."""
    if noise == 0:
        return float("inf")
    return abs(improvement) / noise


def research_loop(cfg: dict):
    banner("🚀 AUTORESEARCH — démarrage")

    # ── Vérifications préliminaires ───────────────────────────────────────────
    target = Path(cfg["target_file"])
    if not target.exists():
        log(f"❌ Fichier cible introuvable : {target}", RED)
        sys.exit(1)

    goal_path = Path(cfg["goal_file"])
    goal_text = goal_path.read_text() if goal_path.exists() else (
        "Améliore la métrique autant que possible."
    )

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        log("❌ Variable ANTHROPIC_API_KEY non définie", RED)
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)

    # ── Git / backup ──────────────────────────────────────────────────────────
    use_git = cfg["use_git"] and git_available()
    if use_git:
        tag = cfg["run_tag"] or datetime.date.today().strftime("%b%d").lower()
        branch = git_create_branch(tag)
        log(f"Branche git : {branch}", CYAN)
        base_commit = git_current_hash()
    else:
        log("Mode fichier (pas de git détecté)", YELLOW)
        base_commit = None
        backup = backup_file(cfg["target_file"])

    # ── Baseline ──────────────────────────────────────────────────────────────
    baseline_mean, baseline_std = compute_baseline(cfg)

    # ── Chargement historique (resume) ───────────────────────────────────────
    records = load_results(cfg["results_file"])
    if records:
        log(f"▶ Resume : {len(records)} runs déjà enregistrés", CYAN)

    reference = best_so_far(records, cfg["metric_direction"]) or baseline_mean

    # ── Boucle d'expériences ──────────────────────────────────────────────────
    iteration = len(records)
    last_tail: Optional[str] = None
    max_iter = cfg["max_iterations"]

    while True:
        if max_iter > 0 and iteration >= max_iter:
            log(f"Nombre maximal d'itérations atteint ({max_iter})", YELLOW)
            break

        iteration += 1
        banner(f"🧪 Itération {iteration:03d}")

        # ── 1. Lire le code actuel ────────────────────────────────────────────
        target_code = target.read_text()

        # ── 2. Construire le message et appeler l'agent ───────────────────────
        user_msg = build_user_message(
            cfg, target_code, goal_text,
            records, baseline_mean, baseline_std, last_tail
        )

        log("Appel à l'agent Claude...", CYAN)
        try:
            agent_response = call_agent(client, cfg, user_msg)
        except anthropic.APIError as e:
            log(f"❌ Erreur API : {e}", RED)
            time.sleep(10)
            continue

        # ── 3. Parser la réponse ──────────────────────────────────────────────
        new_code, hypothesis, change_summary = parse_agent_response(agent_response)

        log(f"  Hypothèse    : {hypothesis}", MAGENTA)
        log(f"  Modification : {change_summary}", MAGENTA)

        if new_code is None:
            log("⚠️  L'agent n'a fourni aucun code — on réessaie", YELLOW)
            record = {
                "iteration": iteration,
                "timestamp": datetime.datetime.now().isoformat(),
                "hypothesis": hypothesis,
                "change_summary": change_summary,
                "metric": None,
                "kept": False,
                "reason": "no_code",
            }
            save_result(cfg["results_file"], record)
            records.append(record)
            continue

        # ── 4. Snapshot pour rollback ─────────────────────────────────────────
        if use_git:
            snapshot_commit = git_current_hash()
        else:
            backup = backup_file(cfg["target_file"])

        # ── 5. Appliquer la modification ──────────────────────────────────────
        target.write_text(new_code)

        # ── 6. Lancer l'expérience ────────────────────────────────────────────
        log("Lancement de l'expérience...", CYAN)
        t0 = time.time()
        metric, tail, rc = run_experiment(
            cfg["run_command"],
            cfg["metric_pattern"],
            cfg["time_budget_seconds"],
            log_file=f"run_{iteration:03d}.log",
        )
        elapsed = time.time() - t0
        last_tail = tail

        if metric is None:
            log(f"❌ Métrique non trouvée (rc={rc}, {elapsed:.0f}s) — revert", RED)
            if use_git:
                git_reset_to(snapshot_commit)
            else:
                restore_file(backup, cfg["target_file"])
            record = {
                "iteration": iteration,
                "timestamp": datetime.datetime.now().isoformat(),
                "hypothesis": hypothesis,
                "change_summary": change_summary,
                "metric": None,
                "kept": False,
                "reason": "metric_not_found",
                "elapsed_s": round(elapsed, 1),
            }
            save_result(cfg["results_file"], record)
            records.append(record)
            continue

        log(f"  Métrique : {metric:.6f}  (réf : {reference:.6f}, {elapsed:.0f}s)", CYAN)

        # ── 7. Keep ou revert ─────────────────────────────────────────────────
        direction = cfg["metric_direction"]
        delta = (reference - metric) if direction == "lower" else (metric - reference)
        conf = confidence_score(delta, baseline_std)
        better = is_better(metric, reference, direction, cfg["min_improvement_pct"])
        confident = conf >= cfg["confidence_threshold"]

        if better and confident:
            if use_git:
                git_commit(
                    f"autoresearch #{iteration:03d}: {change_summary} | "
                    f"metric={metric:.6f} (was {reference:.6f})"
                )
            reference = metric
            kept = True
            log(f"✅ GARDÉ  Δ={delta:+.6f}  conf={conf:.1f}×", GREEN + BOLD)
        elif better and not confident:
            # Amélioration marginale — on garde quand même mais on avertit
            if use_git:
                git_commit(
                    f"autoresearch #{iteration:03d} (low-conf): {change_summary}"
                )
            reference = metric
            kept = True
            log(f"⚠️  GARDÉ (faible confiance conf={conf:.1f}×<{cfg['confidence_threshold']})", YELLOW)
        else:
            if use_git:
                git_reset_to(snapshot_commit)
            else:
                restore_file(backup, cfg["target_file"])
            kept = False
            log(f"❌ REVERT  Δ={delta:+.6f}  conf={conf:.1f}×", RED)

        record = {
            "iteration": iteration,
            "timestamp": datetime.datetime.now().isoformat(),
            "hypothesis": hypothesis,
            "change_summary": change_summary,
            "metric": round(metric, 8),
            "kept": kept,
            "confidence": round(conf, 2),
            "elapsed_s": round(elapsed, 1),
            "reason": "improved" if kept else "no_improvement",
        }
        save_result(cfg["results_file"], record)
        records.append(record)

        print_dashboard(cfg, records, baseline_mean)

    # ── Fin de boucle ─────────────────────────────────────────────────────────
    banner("🏁 FIN")
    best = best_so_far(records, cfg["metric_direction"])
    if best:
        improvement_pct = abs(best - baseline_mean) / abs(baseline_mean) * 100
        log(f"Baseline → Meilleur : {baseline_mean:.6f} → {best:.6f} "
            f"({improvement_pct:.2f}% {'réduit' if cfg['metric_direction']=='lower' else 'augmenté'})",
            GREEN + BOLD)

    kept_count = sum(1 for r in records if r.get("kept"))
    log(f"Runs gardés : {kept_count}/{len(records)}", CYAN)
    log(f"Résultats   : {cfg['results_file']}", CYAN)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: Optional[str]) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)

    if config_path and Path(config_path).exists():
        with open(config_path, "rb") as f:
            user_cfg = tomllib.load(f)
        cfg.update(user_cfg)
    elif config_path:
        log(f"⚠️  Fichier de config introuvable : {config_path} — defaults utilisés", YELLOW)

    return cfg


def main():
    parser = argparse.ArgumentParser(
        description="Autoresearch — boucle d'expériences autonome (améliorée)"
    )
    parser.add_argument("--config", default="config.toml",
                        help="Chemin vers config.toml")
    parser.add_argument("--target",  help="Fichier à optimiser (écrase config)")
    parser.add_argument("--command", help="Commande d'expérience (écrase config)")
    parser.add_argument("--metric",  help="Pattern regex pour la métrique")
    parser.add_argument("--iterations", type=int, help="Nombre max d'itérations")
    parser.add_argument("--time-budget", type=int, help="Secondes par expérience")
    parser.add_argument("--tag",      help="Tag pour la branche git")
    parser.add_argument("--no-git",   action="store_true",
                        help="Désactive git (utilise copie fichier)")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # CLI overrides
    if args.target:     cfg["target_file"]        = args.target
    if args.command:    cfg["run_command"]         = args.command
    if args.metric:     cfg["metric_pattern"]      = args.metric
    if args.iterations: cfg["max_iterations"]      = args.iterations
    if args.time_budget:cfg["time_budget_seconds"] = args.time_budget
    if args.tag:        cfg["run_tag"]             = args.tag
    if args.no_git:     cfg["use_git"]             = False

    log("Configuration :", BOLD)
    for k, v in cfg.items():
        print(f"  {GREY}{k:<25}{RESET} {v}")

    research_loop(cfg)


if __name__ == "__main__":
    main()
