#!/usr/bin/env bash
# File d'attente Kaggle : Kaggle n'accepte que 2 sessions GPU à la fois. Ce script pousse les sessions données dans
# l'ordre, dès qu'une place se libère (vérification toutes les 5 minutes), et s'arrête si une session finit en erreur.
#   scripts/file_kaggle.sh 16 17 18 19
# Les sessions déjà poussées à surveiller sont passées par SURVEILLER="14 15".
# Attention : la mise en veille du Mac suspend la boucle (cf. journal du 14 nov.).
set -o pipefail  # pas de -u : bash 3.2 (macOS) refuse un tableau vide
K="${KAGGLE:-$HOME/.venvs/memoire-rl-search/bin/kaggle}"
cd "$(dirname "$0")/.."
en_cours=(${SURVEILLER:-})
statut() { "$K" kernels status "valentinproux/memoire-partie2-s$1" 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*' | cut -d. -f2; }
for s in "$@"; do
  while true; do
    actifs=()
    for e in "${en_cours[@]}"; do
      st=$(statut "$e")
      case "$st" in
        RUNNING|QUEUED) actifs+=("$e") ;;
        ERROR|CANCEL*) echo "$(date '+%d/%m %H:%M') session $e : $st, file arrêtée"; exit 1 ;;
        *) echo "$(date '+%d/%m %H:%M') session $e : $st" ;;
      esac
    done
    en_cours=("${actifs[@]}")
    if [ "${#en_cours[@]}" -lt 2 ]; then
      sortie=$("$K" kernels push -p "kaggle/partie2_s$s" --accelerator NvidiaTeslaT4 -t 43200 2>&1 | tail -1)
      echo "$(date '+%d/%m %H:%M') session $s : $sortie"
      if echo "$sortie" | grep -q "successfully pushed"; then en_cours+=("$s"); break; fi
    fi
    sleep 300
  done
done
echo "$(date '+%d/%m %H:%M') toutes les sessions sont poussées ; en cours : ${en_cours[*]}"
