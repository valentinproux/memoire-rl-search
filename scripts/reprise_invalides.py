"""Reprise des actions invalides (amendement du 1er décembre 2026, après les données 7B).

La boucle du plan gelé (systems/searchr1.py) termine une trajectoire dès qu'une sortie n'a ni <search>…</search> ni
<answer>…</answer> ; generation.py de Search-R1 renvoie à la place un message (« My previous action is invalid… Let me
try again. ») qui consomme un tour, et le modèle continue. L'agent GRPO 7B écrit « =search> » au lieu de « <search> »
dans 17 % de ses tirages (sessions 14 et 15) ; à 3B l'écart n'apparaissait presque jamais.

Ce script reproduit exactement la boucle officielle sans tout relancer : une trajectoire valide n'a jamais rencontré
d'action invalide et serait identique dans la boucle officielle ; une trajectoire de statut « format » est reprise à
l'endroit de l'action invalide (même préfixe, déjà tiré), avec le message officiel, puis continue jusqu'au dernier tour
avec relance des actions invalides suivantes. L'action invalide a consommé le tour n_search (0 = premier), la reprise
commence donc au tour n_search + 1 ; une action invalide au dernier tour n'est pas reprise (comme dans generation.py).

Sortie : un fichier complet par fichier d'entrée (tirages valides recopiés, tirages repris remplacés), nommé comme
l'entrée avec le modèle suffixé « -relance » (analysé comme un agent à part, apparié au même départ).

    VLLM_WORKER_MULTIPROC_METHOD=spawn python scripts/reprise_invalides.py \\
        --model PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3 --tensor-parallel 2 \\
        --entree results/partie2/qwen2.5-7b-it-em-grpo-v0.3_bridge_q500_n32_T4_temp0.7_chat_shard*.jsonl
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import MESSAGE_ACTION_INVALIDE  # noqa: E402
from scripts.run_passk import noter, nom_court, statut  # noqa: E402

NOM_T = re.compile(r"_T(\d+)_")


def a_reprendre(t, max_turns):
    """Tirage que la boucle officielle aurait continué : sortie invalide avant le dernier tour."""
    return statut(t, max_turns) == "format" and t["n_search"] < max_turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--entree", nargs="+", required=True, help="JSONL de run_passk.py (même modèle)")
    ap.add_argument("--type", default="bridge", choices=["bridge", "comparison", "compositional"])
    ap.add_argument("--data", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tensor-parallel", type=int, default=1)
    ap.add_argument("--par-lot", type=int, default=256, help="trajectoires reprises par appel à vLLM")
    ap.add_argument("--outdir", default="results/partie2")
    args = ap.parse_args()

    if args.type == "compositional":
        from data.wiki2_distractor import charger
    else:
        from data.hotpot_distractor import charger
    from retrieval.closed_bm25 import ClosedBM25Retriever
    from systems.searchr1 import SearchR1System

    entrees = [Path(f) for f in args.entree]
    T = {int(NOM_T.search(f.name).group(1)) for f in entrees}
    assert len(T) == 1, f"budgets différents : {T}"
    max_turns = T.pop()
    court = nom_court(args.model)
    lignes = {f: [json.loads(l) for l in f.read_text().split("\n") if l.strip()] for f in entrees}
    for f in entrees:
        assert f.name.startswith(court + "_"), f"{f.name} n'est pas un run de {court}"
    ids = sorted({t["id"] for L in lignes.values() for t in L})
    questions = charger(args.data, args.type, ids=ids)
    systeme = SearchR1System(args.model, ClosedBM25Retriever(questions), topk=args.topk, max_turns=max_turns,
                             max_tokens=args.max_tokens, temperature=args.temperature,
                             max_model_len=args.max_model_len, seed=args.seed,
                             tensor_parallel=args.tensor_parallel, relance_invalide=True)
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    for f, L in lignes.items():
        out = Path(args.outdir) / f.name.replace(court + "_", court + "-relance_", 1)
        idx = [i for i, t in enumerate(L) if a_reprendre(t, max_turns)]
        print(f"{f.name} : {len(L)} tirages, {len(idx)} à reprendre -> {out}", flush=True)
        t0 = time.time()
        for d in range(0, len(idx), args.par_lot):
            lot = idx[d:d + args.par_lot]
            copies = [{"id": L[i]["id"], "question": L[i]["question"], "golds": L[i]["golds"],
                       "sample": L[i]["sample"], "prefixe": L[i]["trajectory"] + MESSAGE_ACTION_INVALIDE,
                       "tour0": L[i]["n_search"] + 1} for i in lot]
            for i, r in zip(lot, systeme.run(copies)):
                a = L[i]
                t = dict(a, trajectory=a["trajectory"] + MESSAGE_ACTION_INVALIDE + r["trajectory"],
                         queries=a["queries"] + r["queries"], n_search=a["n_search"] + len(r["queries"]),
                         gen_tokens=a["gen_tokens"] + r["gen_tokens"], truncated=a["truncated"] or r["truncated"],
                         context_exceeded=r["context_exceeded"],
                         actions_invalides=1 + r.get("actions_invalides", 0), reprise=True)
                L[i] = noter(t, max_turns)
            print(f"  {min(d + args.par_lot, len(idx))}/{len(idx)} reprises, {time.time() - t0:.0f} s", flush=True)
        for t in L:
            t.setdefault("actions_invalides", 0)
            t.setdefault("reprise", False)
        out.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in L))
        st = Counter(t["status"] for t in L)
        print(f"  EM {sum(t['em'] for t in L) / len(L):.3f} | statuts {dict(st)} | reprises "
              f"{len(idx)}, dont réponse {sum(L[i]['status'] == 'answer' for i in idx)}", flush=True)


if __name__ == "__main__":
    main()
