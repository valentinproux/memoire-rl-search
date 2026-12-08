"""Partie 2 : d'où viennent les requêtes ? (EXPLORATOIRE, 7 décembre 2026, après lecture de CO-GRAFT, arXiv 2611.31185).

CO-GRAFT attribue peu du gain du renforcement au texte des requêtes (rôle Q) et beaucoup au raisonnement qui les précède
(rôle R). Si le raisonnement écrit déjà ce que la requête va chercher, la requête n'est qu'une copie, et le crédit va
mécaniquement à R. On le mesure sur nos trajectoires (ponts, T = 4, 500 questions, 32 tirages).

Pour chaque requête : ses mots « nouveaux » = mots de contenu (au moins 3 caractères, hors mots vides) absents de la
question. Segment de raisonnement = texte généré entre la fin du dernier bloc <information> (ou le début) et <search>.
Mesures, par modèle :
- part des requêtes qui ont au moins un mot nouveau ;
- parmi les mots nouveaux : part présente dans le raisonnement qui précède ; part présente seulement dans les passages
  déjà ramenés (absente du raisonnement) ; part présente nulle part (mot inventé, reformulation) ;
- part des requêtes « annoncées » : tous leurs mots de contenu figurent dans la question ou dans le raisonnement qui précède.
Mesure par chaîne de caractères, sans lemmatisation : elle minore les reprises (pluriels, reformulations).

    python analysis/requetes_raisonnement_partie2.py --indir results/partie2
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.confirmatoire_partie2 import charger, court  # noqa: E402

VIDES = set("""the and for with from that this what which who whom whose when where why how are was were been being has have
had does did not but its his her their they them she him you your our out about into over after before than then also
there here such any all some one two can could would should will shall may might must more most other only own same
very just like upon onto off per via did does doing done film films name named called known""".split())
SEARCH = re.compile(r"<search>(.*?)</search>", re.S)
INFO = re.compile(r"<information>(.*?)</information>", re.S)


def mots(texte):
    return {w for w in re.findall(r"[a-z0-9]+", texte.lower()) if len(w) >= 3 and w not in VIDES}


def analyser_trajectoire(t):
    """Une entrée par requête : (rang, a_du_nouveau, nouveaux_dans_raisonnement, ..._seulement_passages, ..._nulle_part,
    annoncée, longueur du raisonnement en mots)."""
    texte, q = t.get("trajectory") or "", mots(t["question"])
    sortie, debut, vus = [], 0, set()
    for rang, m in enumerate(SEARCH.finditer(texte)):
        raisonnement = INFO.sub(" ", texte[debut:m.start()])
        avant = texte[:m.start()]
        vus = set().union(*[mots(x) for x in INFO.findall(avant)]) if "<information>" in avant else set()
        r, req = mots(raisonnement), mots(m.group(1))
        nouveaux = req - q
        dans_r = nouveaux & r
        seul_p = (nouveaux - r) & vus
        nulle = nouveaux - r - vus
        n = len(nouveaux)
        sortie.append((rang, n > 0, len(dans_r) / n if n else np.nan, len(seul_p) / n if n else np.nan,
                       len(nulle) / n if n else np.nan, req <= (q | r), len(re.findall(r"\w+", raisonnement))))
        fin_info = texte.find("</information>", m.end())
        debut = fin_info + len("</information>") if fin_info >= 0 else m.end()
    return sortie


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="results/partie2")
    ap.add_argument("--genere", default="docs/partie2/genere")
    ap.add_argument("--type", default="bridge", choices=["bridge", "compositional"])
    args = ap.parse_args(argv)
    runs = {court(m): L for (m, c), L in charger(args.indir, taille=3).items()
            if c[0] == args.type and c[3] == 4 and c[6] == "42" and c[2] == 32 and c[7] == 0}
    res = {}
    for nom in ("Qwen2.5-3B-Instruct", "it-em-ppo", "it-em-grpo", "it-sft-ppo", "it-sft-depart"):
        if nom not in runs:
            continue
        lignes = [x for t in runs[nom] for x in analyser_trajectoire(t)]
        a = np.array(lignes, dtype=float)
        if not len(a):
            continue
        res[nom] = {}
        for etiquette, sel in (("toutes", np.ones(len(a), bool)), ("rang_1", a[:, 0] == 0), ("rang_2_et_plus", a[:, 0] >= 1)):
            b = a[sel]
            nv = b[b[:, 1] == 1]
            res[nom][etiquette] = {
                "requetes": int(len(b)), "avec_mot_nouveau": float(b[:, 1].mean()),
                "nouveaux_dans_raisonnement": float(np.nanmean(nv[:, 2])) if len(nv) else None,
                "nouveaux_seulement_passages": float(np.nanmean(nv[:, 3])) if len(nv) else None,
                "nouveaux_nulle_part": float(np.nanmean(nv[:, 4])) if len(nv) else None,
                "annoncees": float(b[:, 5].mean()), "mots_raisonnement_mediane": float(np.median(b[:, 6]))}
        for etiquette, r in res[nom].items():
            print(f"{nom:20} {etiquette:15} {r['requetes']:6} requêtes | mot nouveau {r['avec_mot_nouveau']:.2f} | "
                  f"nouveaux : raisonnement {r['nouveaux_dans_raisonnement'] or 0:.2f}, seulement passages "
                  f"{r['nouveaux_seulement_passages'] or 0:.2f}, nulle part {r['nouveaux_nulle_part'] or 0:.2f} | "
                  f"annoncées {r['annoncees']:.2f} | raisonnement médian {r['mots_raisonnement_mediane']:.0f} mots")
    sfx = "" if args.type == "bridge" else "_2wiki"
    Path(args.genere, f"requetes_raisonnement{sfx}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main()
