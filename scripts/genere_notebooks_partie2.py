"""Génère les notebooks Kaggle des sessions 2 à 4 de l'étude principale (plan gelé v1.0, « Ordre des sessions »).

Chaque session est une liste de deux files (une par T4) de runs (modèle, options de scripts/run_passk.py). Les options
d'un run s'ajoutent à la fin de la commande commune : argparse garde la dernière valeur, elles priment donc.
Les cellules d'installation et de résumé sont reprises de notebooks/kaggle_partie2_principal.ipynb (session 1).

    python scripts/genere_notebooks_partie2.py
"""
import json
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
MODELE = RACINE / "notebooks" / "kaggle_partie2_principal.ipynb"
QWEN_IT = "Qwen/Qwen2.5-3B-Instruct"
R = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-"
PPO, GRPO = R + "it-em-ppo-v0.3", R + "it-em-grpo-v0.3"

COMP = ["--type", "comparison"]
T0 = ["--max-turns", "0"]
# Vivier de présélection : 1 000 ponts, graine 43, hors évaluation et hors pilote (graine 7, 50), 16 tirages, graine
# de génération 1 (les tirages d'évaluation du sous-ensemble difficile utiliseront la graine 0 : tirages nouveaux).
VIVIER = ["--n-questions", "1000", "--seed-questions", "43", "--exclure-tirage", "7:50", "--n-samples", "16",
          "--seed", "1"]
IDS = ["--ids", "/kaggle/input/memoire-partie2-s3/difficiles_ponts.txt"]
# Miroir (amendement du 15 novembre) : questions du vivier sans réussite de chaque agent (sortie de la session 8).
IDS_PPO = ["--ids", "/kaggle/input/memoire-partie2-s8/difficiles_ppo.txt"]
IDS_GRPO = ["--ids", "/kaggle/input/memoire-partie2-s8/difficiles_grpo.txt"]
# 2WikiMultiHopQA (amendement du 24 novembre) : type « compositional », données téléchargées par le chargeur
W2 = ["--type", "compositional", "--data", ""]
# 7B (amendement du 24 novembre) : seule paire Instruct en v0.3 = GRPO ; modèle réparti sur les deux T4
QWEN7_IT = "Qwen/Qwen2.5-7B-Instruct"
GRPO7 = R.replace("3b", "7b") + "it-em-grpo-v0.3"
TP2 = ["--tensor-parallel", "2"]

SESSIONS = {
    2: {
        "titre": "session 2 : comparaisons, T = 4 (H2')",
        "texte": "500 questions de comparaison (graine 42), mêmes modèles et réglages que la session 1.",
        "files": [[(PPO, COMP), (QWEN_IT, COMP + ["--shard", "0/2"])],
                  [(GRPO, COMP), (QWEN_IT, COMP + ["--shard", "1/2"])]],
    },
    3: {
        "titre": "session 3 : sans recherche (T = 0) et présélection du sous-ensemble difficile",
        "texte": ("T = 0 sur les ponts et les comparaisons pour les trois modèles (H2'). Présélection : le modèle de "
                  "départ tire 16 générations sur un vivier de 1 000 ponts (graine 43), disjoint de l'évaluation et du "
                  "pilote ; les questions sans aucune réussite forment `difficiles_ponts.txt`, utilisé en session 4."),
        "files": [[(QWEN_IT, VIVIER + ["--shard", "0/2"]), (PPO, T0), (PPO, T0 + COMP), (QWEN_IT, T0)],
                  [(QWEN_IT, VIVIER + ["--shard", "1/2"]), (GRPO, T0), (GRPO, T0 + COMP), (QWEN_IT, T0 + COMP)]],
        "difficiles": True,
    },
    4: {
        "titre": "session 4 : sous-ensemble difficile (ponts, T = 4, tirages nouveaux)",
        "texte": ("Questions sans réussite du modèle de départ à la présélection (sortie de la session 3, attachée au "
                  "kernel). 32 tirages **nouveaux** (graine de génération 0) pour les trois modèles."),
        "files": [[(PPO, IDS), (QWEN_IT, IDS + ["--shard", "0/2"])],
                  [(GRPO, IDS), (QWEN_IT, IDS + ["--shard", "1/2"])]],
        "sources": ["valentinproux/memoire-partie2-s3"],
    },
    5: {
        "titre": "session 5 : lecture croisée (H3)",
        "texte": ("Chaque lecteur reçoit les requêtes et passages d'un chercheur (8 trajectoires par question de la "
                  "session 1, raisonnement retiré) et répond sans chercher davantage. Plan 2 × 2 par paire ; la case "
                  "« départ lit départ » est commune aux deux paires. Sortie de la session 1 attachée au kernel."),
        # (lecteur, préfixe du nom des fichiers du chercheur)
        "lecture": [[(PPO, "qwen2.5-3b-it-em-ppo-v0.3_bridge"), (PPO, "Qwen2.5-3B-Instruct_bridge"),
                     (QWEN_IT, "qwen2.5-3b-it-em-ppo-v0.3_bridge"), (QWEN_IT, "Qwen2.5-3B-Instruct_bridge")],
                    [(GRPO, "qwen2.5-3b-it-em-grpo-v0.3_bridge"), (GRPO, "Qwen2.5-3B-Instruct_bridge"),
                     (QWEN_IT, "qwen2.5-3b-it-em-grpo-v0.3_bridge")]],
        "sources": ["valentinproux/memoire-partie2-principal"],
    },
    7: {
        "titre": "session 7 : sensibilité au budget de recherche (ponts, T = 8, paire PPO)",
        "texte": ("Option (discussion générale, limites) : l'agent PPO bute sur T = 4 dans 14 à 24 % de ses trajectoires. "
                  "Même protocole que la session 1, T = 8, pour l'agent PPO et le modèle de départ (moitiés sur deux GPU)."),
        "files": [[(PPO, ["--max-turns", "8", "--shard", "0/2"]), (QWEN_IT, ["--max-turns", "8", "--shard", "0/2"])],
                  [(PPO, ["--max-turns", "8", "--shard", "1/2"]), (QWEN_IT, ["--max-turns", "8", "--shard", "1/2"])]],
    },
    8: {
        "titre": "session 8 : présélection miroir (agents sur le vivier)",
        "texte": ("Amendement du 15 novembre (exploratoire) : chaque agent tire 16 générations sur le vivier de la "
                  "session 3 (1 000 ponts, graine 43, graine de génération 1). Les questions sans aucune réussite de "
                  "l'agent forment `difficiles_ppo.txt` et `difficiles_grpo.txt`, utilisés en session 9."),
        "files": [[(PPO, VIVIER)], [(GRPO, VIVIER)]],
        "difficiles_agents": True,
    },
    9: {
        "titre": "session 9 : sous-ensemble miroir (ponts, T = 4, tirages nouveaux)",
        "texte": ("Questions sans réussite de chaque agent à la présélection miroir (sortie de la session 8). 32 tirages "
                  "**nouveaux** (graine 0) pour l'agent et le modèle de départ."),
        "files": [[(PPO, IDS_PPO), (QWEN_IT, IDS_PPO)], [(GRPO, IDS_GRPO), (QWEN_IT, IDS_GRPO)]],
        "sources": ["valentinproux/memoire-partie2-s8"],
    },
    10: {
        "titre": "session 10 : H4, entraînement supervisé LoRA sur les bonnes traces",
        "texte": ("Amendement du 23 novembre (H4) : deux adaptateurs LoRA de Qwen2.5-3B-Instruct, un par GPU, sur les "
                  "trajectoires réussies du vivier (`scripts/sft_donnees.py`) : celles de l'agent PPO (session 8) et "
                  "celles du modèle de départ (session 3), même nombre d'exemples. Réglages figés dans le plan. "
                  "Sorties : `lora_sft_ppo/`, `lora_sft_depart/` (adaptateurs seulement)."),
        "entrainement": [["ppo"], ["depart"]],
        "sources": ["valentinproux/memoire-partie2-s3", "valentinproux/memoire-partie2-s8"],
        "pip": "peft==0.21.2",
    },
    11: {
        "titre": "session 11 : H4, évaluation des modèles entraînés (ponts, T = 4)",
        "texte": ("Adaptateurs de la session 10 fusionnés dans Qwen2.5-3B-Instruct, puis protocole de la session 1 à "
                  "l'identique (500 ponts, graine 42, n = 32, T = 4) : un modèle par GPU."),
        "files": [[("/tmp/qwen2.5-3b-it-sft-ppo", [])], [("/tmp/qwen2.5-3b-it-sft-depart", [])]],
        "sources": ["valentinproux/memoire-partie2-s10"],
        "pip": "peft==0.21.2",
        "fusion": True,
    },
    12: {
        "titre": "session 12 : 2WikiMultiHopQA, agents (compositional, T = 4)",
        "texte": ("Amendement du 24 novembre (réplication hors distribution, prédictions écrites avant) : 500 questions "
                  "« compositional » (graine 42), n = 32, T = 4 ; un agent par GPU."),
        "files": [[(PPO, W2)], [(GRPO, W2)]],
    },
    13: {
        "titre": "session 13 : 2WikiMultiHopQA, modèle de départ (graines de génération 0 et 1)",
        "texte": ("Amendement du 24 novembre : le modèle de départ tire 32 essais avec la graine 0 (paire principale) et "
                  "32 avec la graine 1 (64 au total, pour les essais équivalents) ; moitiés sur deux GPU."),
        "files": [[(QWEN_IT, W2 + ["--shard", "0/2"]), (QWEN_IT, W2 + ["--seed", "1", "--shard", "0/2"])],
                  [(QWEN_IT, W2 + ["--shard", "1/2"]), (QWEN_IT, W2 + ["--seed", "1", "--shard", "1/2"])]],
    },
    14: {
        "titre": "session 14 : 7B, agent GRPO 7B, moitié 0/2 (ponts, T = 4)",
        "texte": ("Amendement du 24 novembre (réplication 7B) : Qwen2.5-7B-Instruct contre son agent Search-R1 GRPO v0.3, "
                  "protocole de la session 1 ; le modèle occupe les deux T4 (tensor parallel), d'où une moitié des "
                  "questions par session."),
        "files": [[(GRPO7, TP2 + ["--shard", "0/2"])]],
        "tp": True,
    },
    15: {
        "titre": "session 15 : 7B, agent GRPO 7B, moitié 1/2 (ponts, T = 4)",
        "texte": ("Amendement du 24 novembre (réplication 7B) : Qwen2.5-7B-Instruct contre son agent Search-R1 GRPO v0.3, "
                  "protocole de la session 1 ; le modèle occupe les deux T4 (tensor parallel), d'où une moitié des "
                  "questions par session."),
        "files": [[(GRPO7, TP2 + ["--shard", "1/2"])]],
        "tp": True,
    },
    16: {
        "titre": "session 16 : 7B, modèle de départ 7B, moitié 0/2 (ponts, T = 4)",
        "texte": ("Amendement du 24 novembre (réplication 7B) : Qwen2.5-7B-Instruct contre son agent Search-R1 GRPO v0.3, "
                  "protocole de la session 1 ; le modèle occupe les deux T4 (tensor parallel), d'où une moitié des "
                  "questions par session."),
        "files": [[(QWEN7_IT, TP2 + ["--shard", "0/2"])]],
        "tp": True,
    },
    17: {
        "titre": "session 17 : 7B, modèle de départ 7B, moitié 1/2 (ponts, T = 4)",
        "texte": ("Amendement du 24 novembre (réplication 7B) : Qwen2.5-7B-Instruct contre son agent Search-R1 GRPO v0.3, "
                  "protocole de la session 1 ; le modèle occupe les deux T4 (tensor parallel), d'où une moitié des "
                  "questions par session."),
        "files": [[(QWEN7_IT, TP2 + ["--shard", "1/2"])]],
        "tp": True,
    },
    18: {
        "titre": "session 18 : 7B, modèle de départ 7B, graine de génération 1, moitié 0/2 (ponts, T = 4)",
        "texte": ("Amendement du 24 novembre (réplication 7B), clause « si le quota le permet » : second run du modèle "
                  "de départ (graine de génération 1), pour 64 essais du départ et les essais équivalents sans modèle "
                  "paramétrique, comme sur 2WikiMultiHopQA (session 13)."),
        "files": [[(QWEN7_IT, TP2 + ["--seed", "1", "--shard", "0/2"])]],
        "tp": True,
    },
    19: {
        "titre": "session 19 : 7B, modèle de départ 7B, graine de génération 1, moitié 1/2 (ponts, T = 4)",
        "texte": ("Amendement du 24 novembre (réplication 7B), clause « si le quota le permet » : second run du modèle "
                  "de départ (graine de génération 1), pour 64 essais du départ et les essais équivalents sans modèle "
                  "paramétrique, comme sur 2WikiMultiHopQA (session 13)."),
        "files": [[(QWEN7_IT, TP2 + ["--seed", "1", "--shard", "1/2"])]],
        "tp": True,
    },
    20: {
        "titre": "session 20 : 7B, reprise des actions invalides de l'agent GRPO 7B (ponts, T = 4)",
        "texte": ("Amendement du 1er décembre 2026, APRÈS les données 7B : l'agent écrit « =search> » au lieu de "
                  "« <search> » dans 17 % des tirages des sessions 14 et 15, et la boucle gelée arrête alors la "
                  "trajectoire. Chaque tirage concerné reprend à l'action invalide avec le message officiel de "
                  "generation.py (scripts/reprise_invalides.py) : on obtient la boucle officielle de Search-R1 sans "
                  "retirer les tirages valides. Analyse de sensibilité ; le verdict gelé reste le résultat principal."),
        "files": [[(GRPO7, [])]],
        "sources": ["valentinproux/memoire-partie2-s14", "valentinproux/memoire-partie2-s15"],
        "reprise": True,
    },
    21: {
        "titre": "session 21 : H4 hors distribution, modèles SFT sur 2WikiMultiHopQA (compositional, T = 4)",
        "texte": ("Amendement du 1er décembre 2026 (avant toute donnée) : les adaptateurs de la session 10, fusionnés comme "
                  "en session 11, évalués avec le protocole 2Wiki des sessions 12 et 13. Chaque modèle est coupé en deux "
                  "moitiés de questions, une par GPU (l'évaluation de it-sft-ppo a pris 8,6 h sur un seul GPU en "
                  "session 11)."),
        "files": [[("/tmp/qwen2.5-3b-it-sft-ppo", W2 + ["--shard", "0/2"]),
                   ("/tmp/qwen2.5-3b-it-sft-depart", W2 + ["--shard", "0/2"])],
                  [("/tmp/qwen2.5-3b-it-sft-ppo", W2 + ["--shard", "1/2"]),
                   ("/tmp/qwen2.5-3b-it-sft-depart", W2 + ["--shard", "1/2"])]],
        "sources": ["valentinproux/memoire-partie2-s10"],
        "pip": "peft==0.21.2",
        "fusion": True,
    },
    6: {
        "titre": "session 6 : lecture croisée, variante « réponse forcée » (exploratoire)",
        "texte": ("Amendement du 13 novembre, après la session 5 : les lectures sans réponse (le lecteur voulait chercher "
                  "encore) sont complétées en imposant « <answer> » après ce que le lecteur a écrit. Sorties des sessions "
                  "1 et 5 attachées au kernel."),
        # (lecteur, préfixe du nom du chercheur) : mêmes 7 cases que la session 5
        "forcee": [[(PPO, "qwen2.5-3b-it-em-ppo-v0.3_bridge"), (PPO, "Qwen2.5-3B-Instruct_bridge"),
                    (QWEN_IT, "qwen2.5-3b-it-em-ppo-v0.3_bridge"), (QWEN_IT, "Qwen2.5-3B-Instruct_bridge")],
                   [(GRPO, "qwen2.5-3b-it-em-grpo-v0.3_bridge"), (GRPO, "Qwen2.5-3B-Instruct_bridge"),
                    (QWEN_IT, "qwen2.5-3b-it-em-grpo-v0.3_bridge")]],
        "sources": ["valentinproux/memoire-partie2-principal", "valentinproux/memoire-partie2-s5"],
    },
}

CELLULE_FORCEE = '''import os, threading, time, glob
WORK = Path("/kaggle/working")
(WORK / "logs").mkdir(exist_ok=True)
status, verrou = [], threading.Lock()
COURT = {"PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo-v0.3": "qwen2.5-3b-it-em-ppo-v0.3",
         "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-grpo-v0.3": "qwen2.5-3b-it-em-grpo-v0.3",
         "Qwen/Qwen2.5-3B-Instruct": "Qwen2.5-3B-Instruct"}

def trouver(motif):
    f = sorted(glob.glob(f"/kaggle/input/**/{motif}", recursive=True))
    assert f, f"aucun fichier pour {motif}"
    return f

def file_forcee(gpu, runs):
    env = dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="spawn", CUDA_VISIBLE_DEVICES=str(gpu))
    for lecteur, prefixe in runs:
        chercheur = prefixe.rsplit("_", 1)[0]
        lecture = trouver(f"lecteur-{COURT[lecteur]}_chercheur-{chercheur}_bridge_m8.jsonl")[0]
        nom = f"{COURT[lecteur]}_lit_{chercheur}_force"
        cmd = ["python", "-u", "scripts/run_lecture_forcee.py", "--lecteur", lecteur, "--lecture", lecture,
               "--chercheur", *trouver(f"{prefixe}_q500_n32_T4_temp0.7_chat*.jsonl"), "--data", PARQUET,
               "--max-model-len", str(MAX_MODEL_LEN), "--outdir", str(WORK / "results" / "partie2_lecture")]
        t0 = time.time()
        with open(WORK / "logs" / f"{nom}.log", "a") as f:
            code = subprocess.run(cmd, cwd=CLONE, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        with verrou:
            status.append((nom, gpu, code, round(time.time() - t0)))
            print(f"GPU {gpu} : {nom} code {code}, {time.time() - t0:.0f} s", flush=True)

fils = [threading.Thread(target=file_forcee, args=(g, runs)) for g, runs in enumerate(FILES)]
for f in fils: f.start()
for f in fils: f.join()
'''

CELLULE_LECTURE = '''import os, threading, time, glob
WORK = Path("/kaggle/working")
(WORK / "logs").mkdir(exist_ok=True)
status, verrou = [], threading.Lock()

def fichiers_chercheur(prefixe):
    # Trajectoires de la session 1 (ponts, T = 4, n = 32), moitiés « shard » comprises
    f = sorted(glob.glob(f"/kaggle/input/**/{prefixe}_q500_n32_T4_temp0.7_chat*.jsonl", recursive=True))
    assert f, f"aucun fichier pour {prefixe}"
    return f

def file_de_lectures(gpu, runs):
    env = dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="spawn", CUDA_VISIBLE_DEVICES=str(gpu))
    for lecteur, prefixe in runs:
        nom = f"{lecteur.split('/')[-1]}_lit_{prefixe}"
        cmd = ["python", "-u", "scripts/run_lecture.py", "--lecteur", lecteur, "--chercheur", *fichiers_chercheur(prefixe),
               "--m", str(M), "--data", PARQUET, "--max-tokens", str(MAX_TOKENS), "--max-model-len", str(MAX_MODEL_LEN),
               "--outdir", str(WORK / "results" / "partie2_lecture")]
        t0 = time.time()
        with open(WORK / "logs" / f"{nom}.log", "a") as f:
            code = subprocess.run(cmd, cwd=CLONE, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        with verrou:
            status.append((nom, gpu, code, round(time.time() - t0)))
            print(f"GPU {gpu} : {nom} code {code}, {time.time() - t0:.0f} s", flush=True)

fils = [threading.Thread(target=file_de_lectures, args=(g, runs)) for g, runs in enumerate(FILES)]
for f in fils: f.start()
for f in fils: f.join()
'''

CELLULE_RUNS = '''import os, threading, time
WORK = Path("/kaggle/working")
(WORK / "logs").mkdir(exist_ok=True)
status, verrou = [], threading.Lock()

def localiser(o):
    """Un fichier attendu sous /kaggle/input peut être monté ailleurs (selon la version de Kaggle) : on le cherche."""
    if not o.startswith("/kaggle/input") or Path(o).exists():
        return o
    import glob
    f = sorted(glob.glob(f"/kaggle/input/**/{Path(o).name}", recursive=True))
    if not f:
        raise FileNotFoundError(o)
    print(f"{o} introuvable, utilisé : {f[0]}", flush=True)
    return f[0]

def file_de_runs(gpu, runs):
    env = dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="spawn", CUDA_VISIBLE_DEVICES=str(gpu))
    for model, opts in runs:
        opts = [localiser(o) for o in opts]
        nom = model.split("/")[-1] + "".join("_" + o.strip("-").replace("/", "of").replace(":", "-")
                                             for o in opts if not o.startswith("/kaggle"))
        cmd = ["python", "-u", "scripts/run_passk.py", "--model", model, "--type", "bridge",
               "--n-questions", str(N_QUESTIONS), "--n-samples", str(N_SAMPLES), "--max-turns", str(T),
               "--temperature", str(TEMP), "--data", PARQUET,
               "--max-tokens", str(MAX_TOKENS), "--max-model-len", str(MAX_MODEL_LEN),
               "--outdir", str(WORK / "results" / "partie2")] + opts
        t0 = time.time()
        with open(WORK / "logs" / f"{nom}.log", "a") as f:
            code = subprocess.run(cmd, cwd=CLONE, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        with verrou:
            status.append((nom, gpu, code, round(time.time() - t0)))
            print(f"GPU {gpu} : {nom} code {code}, {time.time() - t0:.0f} s", flush=True)

fils = [threading.Thread(target=file_de_runs, args=(g, runs)) for g, runs in enumerate(FILES)]
for f in fils: f.start()
for f in fils: f.join()
'''

CELLULE_DIFFICILES = '''# Sous-ensemble difficile : questions du vivier sans aucune réussite du modèle de départ (16 tirages, graine 1).
from collections import defaultdict
c = defaultdict(int); vus = defaultdict(set)
for f in sorted((WORK / "results" / "partie2").glob("Qwen2.5-3B-Instruct_bridge_q1000_n16_*_seed43_g1_shard*.jsonl")):
    for l in f.read_text().split("\\n"):
        if l.strip():
            x = json.loads(l); c[x["id"]] += x["em"]; vus[x["id"]].add(x["sample"])
completes = [i for i in c if len(vus[i]) >= 16]
difficiles = sorted(i for i in completes if c[i] == 0)
(WORK / "difficiles_ponts.txt").write_text("".join(i + "\\n" for i in difficiles))
print(f"{len(completes)} questions complètes du vivier, {len(difficiles)} sans réussite ({len(difficiles) / max(len(completes), 1):.1%})")
'''

CELLULE_DIFFICILES_AGENTS = '''# Miroir : questions du vivier sans aucune réussite de chaque agent (16 tirages, graine 1).
from collections import defaultdict
for court in ("ppo", "grpo"):
    c = defaultdict(int); vus = defaultdict(set)
    for f in sorted((WORK / "results" / "partie2").glob(f"*it-em-{court}-v0.3_bridge_q1000_n16_*_seed43_g1*.jsonl")):
        for l in f.read_text().split("\\n"):
            if l.strip():
                x = json.loads(l); c[x["id"]] += x["em"]; vus[x["id"]].add(x["sample"])
    completes = [i for i in c if len(vus[i]) >= 16]
    difficiles = sorted(i for i in completes if c[i] == 0)
    (WORK / f"difficiles_{court}.txt").write_text("".join(i + "\\n" for i in difficiles))
    print(f"{court} : {len(completes)} questions complètes du vivier, {len(difficiles)} sans réussite ({len(difficiles) / max(len(completes), 1):.1%})")
'''


CELLULE_SFT = '''import os, threading, time
WORK = Path("/kaggle/working")
(WORK / "logs").mkdir(exist_ok=True)
status, verrou = [], threading.Lock()
# Jeux d'entraînement depuis les sorties des sessions 3 et 8 (montées sous /kaggle/input)
r = subprocess.run(["python", "-u", "scripts/sft_donnees.py", "--indir", "/kaggle/input", "--out", str(WORK / "sft")],
                   cwd=CLONE, capture_output=True, text=True)
print(r.stdout, r.stderr[-3000:])
assert r.returncode == 0, "construction des données en échec"

def file_sft(gpu, sources):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    for s in sources:
        nom = f"sft_{s}"
        cmd = ["python", "-u", "scripts/train_sft.py", "--data", str(WORK / "sft" / f"sft_{s}.jsonl"),
               "--out", str(WORK / f"lora_sft_{s}")]
        t0 = time.time()
        with open(WORK / "logs" / f"{nom}.log", "a") as f:
            code = subprocess.run(cmd, cwd=CLONE, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        with verrou:
            status.append((nom, gpu, code, round(time.time() - t0)))
            print(f"GPU {gpu} : {nom} code {code}, {time.time() - t0:.0f} s", flush=True)

fils = [threading.Thread(target=file_sft, args=(g, s)) for g, s in enumerate(FILES)]
for f in fils: f.start()
for f in fils: f.join()
'''

CELLULE_RESUME_SFT = '''import json
resume = {}
for s in ("ppo", "depart"):
    m = WORK / f"lora_sft_{s}" / "meta_entrainement.json"
    resume[s] = json.loads(m.read_text()) if m.exists() else None
(WORK / "resume_s10.json").write_text(json.dumps({"status": status, "resume": resume}, indent=1, ensure_ascii=False))
print(json.dumps({"status": status, "resume": resume}, indent=1, ensure_ascii=False))
!tail -n 5 /kaggle/working/logs/*.log
echecs = [s for s in status if s[2] != 0]
if echecs or None in resume.values():
    raise RuntimeError(f"Entraînements en échec : {echecs}")
'''

CELLULE_FUSION = '''# Fusion des adaptateurs de la session 10 dans le modèle de départ (fp16), sur CPU, avant vLLM
import glob
for s in ("ppo", "depart"):
    cfg = sorted(glob.glob(f"/kaggle/input/**/lora_sft_{s}/adapter_config.json", recursive=True))
    assert cfg, f"adaptateur lora_sft_{s} introuvable"
    r = subprocess.run(["python", "-u", "scripts/train_sft.py", "--fusion", str(Path(cfg[0]).parent),
                        "--out", f"/tmp/qwen2.5-3b-it-sft-{s}"], cwd=CLONE, capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    print(r.stdout[-1500:], r.stderr[-1500:])
    assert r.returncode == 0, f"fusion {s} en échec"
'''

CELLULE_REPRISE = '''import os, time, glob
WORK = Path("/kaggle/working")
(WORK / "logs").mkdir(exist_ok=True)
status = []
env = dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="spawn", CUDA_VISIBLE_DEVICES="0,1")
for model, _ in FILES[0]:
    court = model.split("/")[-1].replace("SearchR1-nq_hotpotqa_train-", "")
    entree = sorted(glob.glob(f"/kaggle/input/**/{court}_bridge_q500_n32_T4_temp0.7_chat_shard*.jsonl", recursive=True))
    assert len(entree) == 2, f"moitiés attendues : 2, trouvées : {entree}"
    nom = f"{court}_reprise"
    cmd = ["python", "-u", "scripts/reprise_invalides.py", "--model", model, "--entree", *entree, "--data", PARQUET,
           "--temperature", str(TEMP), "--max-tokens", str(MAX_TOKENS), "--max-model-len", str(MAX_MODEL_LEN),
           "--tensor-parallel", "2", "--outdir", str(WORK / "results" / "partie2")]
    t0 = time.time()
    with open(WORK / "logs" / f"{nom}.log", "a") as f:
        code = subprocess.run(cmd, cwd=CLONE, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    status.append((nom, "0,1", code, round(time.time() - t0)))
    print(f"{nom} code {code}, {time.time() - t0:.0f} s", flush=True)
'''


def source(texte):
    return texte.splitlines(keepends=True)


def generer(num, s, modele):
    cellules = json.loads(json.dumps(modele["cells"]))
    cellules[0]["source"] = source(
        f"# Partie 2 : étude principale pass@k, {s['titre']}\n\nPlan gelé : `docs/partie2/plan_analyse.md` (v1.0). "
        f"{s['texte']}\n\nNotebook généré par `scripts/genere_notebooks_partie2.py` : le modifier là, pas ici.\n")
    if "entrainement" in s:
        files = ",\n".join(f"    {file!r}" for file in s["entrainement"])
    else:
        files = ",\n".join("    [" + ", ".join(f"({m!r}, {o!r})" for m, o in file) + "]"
                            for file in s.get("files") or s.get("lecture") or s["forcee"])
    cellules[1]["source"] = source(
        'BRANCH = "partie2-passk"\n'
        "N_QUESTIONS, N_SAMPLES, T, TEMP = 500, 32, 4, 0.7   # valeurs par défaut ; les options d'un run priment\n"
        "MAX_TOKENS, MAX_MODEL_LEN = 1024, 8192   # figés au pilote v2 ; arrêt à </search> et </answer>\n"
        + ("M = 8   # trajectoires de chercheur par question\n" if "lecture" in s else "")
        + f"FILES = [\n{files},\n]\n")
    if s.get("pip"):
        cellules[3]["source"] = source("".join(cellules[3]["source"]).replace(
            "huggingface_hub 2>&1", f"huggingface_hub {s['pip']} 2>&1").replace(
            "!pip freeze", "# torchao 0.10 préinstallé fait échouer l'import de peft (session 10, 23 nov.) ; inutilisé ici\n"
                           "!pip uninstall -y -q torchao\n!pip freeze", 1))
    cellules[4]["source"] = source(CELLULE_SFT if "entrainement" in s else CELLULE_FORCEE if "forcee" in s
                                   else CELLULE_LECTURE if "lecture" in s else CELLULE_REPRISE if s.get("reprise")
                                   else CELLULE_RUNS)
    if s.get("tp"):  # un seul run à la fois, sur les deux GPU
        cellules[4]["source"] = source("".join(cellules[4]["source"]).replace(
            "CUDA_VISIBLE_DEVICES=str(gpu)", 'CUDA_VISIBLE_DEVICES="0,1"'))
    if s.get("fusion"):
        cellules[4]["source"] = source(CELLULE_RUNS.replace("status, verrou = [], threading.Lock()\n",
                                                            "status, verrou = [], threading.Lock()\n\n"
                                                            + CELLULE_FUSION + "\n", 1))
    resume = "".join(cellules[5]["source"]).replace("resume_principal.json", f"resume_s{num}.json")
    if "lecture" in s or "forcee" in s:
        resume = resume.replace('"partie2").glob', '"partie2_lecture").glob')
        resume = resume.replace('"questions_completes": sum(v >= N_SAMPLES for v in par_q.values()),', '"questions": len(par_q),')
        resume = resume.replace('                "recherches": round(sum(l["n_search"] for l in L) / len(L), 2),\n', "")
    cellules[5]["source"] = source(CELLULE_RESUME_SFT if "entrainement" in s else resume)
    if s.get("difficiles") or s.get("difficiles_agents"):
        cellules.insert(5, {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                            "source": source("import json\n" + (CELLULE_DIFFICILES if s.get("difficiles")
                                                                  else CELLULE_DIFFICILES_AGENTS))})
    for c in cellules:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    nb = dict(modele, cells=cellules)
    chemin = RACINE / "notebooks" / f"kaggle_partie2_s{num}.ipynb"
    chemin.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    meta_dir = RACINE / "kaggle" / f"partie2_s{num}"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta = {"id": f"valentinproux/memoire-partie2-s{num}", "title": f"memoire-partie2-s{num}",
            "code_file": f"../../notebooks/kaggle_partie2_s{num}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": s.get("sources", [])}
    (meta_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return chemin


if __name__ == "__main__":
    modele = json.loads(MODELE.read_text())
    for num, s in SESSIONS.items():
        print(generer(num, s, modele))
