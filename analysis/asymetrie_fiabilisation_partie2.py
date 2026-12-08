"""Quelle asymétrie du contrôle de sélection une fiabilisation PURE produit-elle ? (EXPLORATOIRE, 30 nov. 2026)

Le contrôle de sélection (analysis/complements_partie2.py, asymetrie_selection) compare le gain de l'agent sur les
questions que le départ rate (sur une moitié de ses tirages) au gain du départ sur celles que l'agent rate. Une
redistribution donne une asymétrie nulle ; mais un agent uniformément plus fiable (1 − p' = (1 − p)^g) donne aussi une
asymétrie positive, d'autant plus grande que g est grand. Sur 2WikiMultiHopQA, GRPO (g = 1,86) donne +0,22 : est-ce plus
que ce que sa seule fiabilisation produit ?

Simulation : pour chaque question, p du départ est tiré selon sa loi a posteriori (loi de difficulté du départ ajustée
dans modeles_fiabilisation{,_2wiki}.json : bêta-binomiale à excès de zéros ; observation : les 64 essais réels du
départ) ; on tire 32 essais du départ et 32 essais d'un agent purement fiabilisé de facteur g (m(1) mesuré,
equivalents{,_2wiki}.json), puis on calcule l'asymétrie comme sur les données. 200 répétitions.
    python analysis/asymetrie_fiabilisation_partie2.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.complements_partie2 import asymetrie_selection, matrice  # noqa: E402
from analysis.confirmatoire_partie2 import charger, court  # noqa: E402


def tirer_p(c64, a, b, z, rng, n=64):
    """p a posteriori par question : bêta-binomiale à excès de zéros, c64 réussites sur n."""
    from scipy.special import betaln
    p = rng.beta(a + c64, b + n - c64)
    zero = c64 == 0
    # P(p = 0 | c = 0) = z / (z + (1 − z) · P_BB(0))
    pbb0 = np.exp(betaln(a, b + n) - betaln(a, b))
    w = z / (z + (1 - z) * pbb0)
    p[zero & (rng.random(len(c64)) < w)] = 0.0
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="results/partie2")
    ap.add_argument("--genere", default="docs/partie2/genere")
    ap.add_argument("--repetitions", type=int, default=200)
    args = ap.parse_args(argv)
    g_dir = Path(args.genere)
    runs = charger(args.indir, taille=3)
    comp = json.loads((g_dir / "complements.json").read_text())["asymetrie_selection"]
    res = {}
    for typ, sfx, dep_runs in (("bridge", "", ((4, 0), (8, 0))), ("compositional", "_2wiki", ((4, 0), (4, 1)))):
        loi = json.loads((g_dir / f"modeles_fiabilisation{sfx}.json").read_text())["loi_depart"]
        eq = json.loads((g_dir / f"equivalents{sfx}.json").read_text())["agents"]
        sel = {(court(m), c[3], c[7]): L for (m, c), L in runs.items() if c[0] == typ and c[6] == "42" and c[2] == 32}
        dep = "Qwen2.5-3B-Instruct"
        ids = sorted(set.intersection(*[{t["id"] for t in sel[(dep, T, s)]} for T, s in dep_runs]))
        c64 = sum(matrice(sel[(dep, T, s)], ids).sum(1) for T, s in dep_runs)
        cle_comp = lambda ag: ag + ("" if typ == "bridge" else "_compositional")  # noqa: E731
        for ag in [a for a in ("it-em-ppo", "it-em-grpo", "it-sft-ppo", "it-sft-depart")
                   if f"{a}_T4" in eq and cle_comp(a) in comp]:
            g = eq[f"{ag}_T4"]["g"]
            rng = np.random.default_rng(0)
            sim = []
            for _ in range(args.repetitions):
                p = tirer_p(c64, *loi, rng)
                pa = 1 - (1 - p) ** g
                D = (rng.random((len(p), 32)) < p[:, None]).astype(int)
                A = (rng.random((len(p), 32)) < pa[:, None]).astype(int)
                sim.append(asymetrie_selection(D, A, n_boot=1)["asymetrie"])
            sim = np.array(sim)
            obs = comp[cle_comp(ag)]
            cle = f"{ag}{sfx}"
            res[cle] = {"g": g, "observee": obs["asymetrie"], "ic_observee": obs["ic95"],
                        "simulee_moyenne": float(sim.mean()), "simulee_2_5": float(np.percentile(sim, 2.5)),
                        "simulee_97_5": float(np.percentile(sim, 97.5)),
                        "part_simulee_au_dessus": float(np.mean(sim >= obs["asymetrie"]))}
            r = res[cle]
            print(f"{cle:16} g {g:.2f} | asymétrie observée {r['observee']:+.3f} [{r['ic_observee'][0]:+.3f}, "
                  f"{r['ic_observee'][1]:+.3f}] | fiabilisation pure simulée {r['simulee_moyenne']:+.3f} "
                  f"[{r['simulee_2_5']:+.3f}, {r['simulee_97_5']:+.3f}] | part des simulations >= observée "
                  f"{r['part_simulee_au_dessus']:.2f}")
    (g_dir / "asymetrie_fiabilisation.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
