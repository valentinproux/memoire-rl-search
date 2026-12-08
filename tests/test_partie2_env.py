"""Partie 2 : environnement fermé (HotpotQA distracteurs, BM25 par question) et boucle à n tirages."""
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from retrieval.closed_bm25 import BM25Okapi, ClosedBM25Retriever  # noqa: E402

PARAS = ["Ed Wood\nEdward Davis Wood Jr. was an American filmmaker.",
         "Scott Derrickson\nScott Derrickson is an American director.",
         "Tyler Bates\nTyler Bates is a composer.",
         "Woodson, Arkansas\nWoodson is a town in Arkansas."]


def test_bm25_classe_le_bon_paragraphe():
    r = ClosedBM25Retriever([{"id": "q1", "paragraphs": PARAS}])
    assert r.search_in("q1", "Who is Scott Derrickson?", k=1)[0].startswith("Scott Derrickson")
    assert r.search_in("q1", "composer Tyler Bates", k=2)[0].startswith("Tyler Bates")


def test_idf_negatif_remplace_par_le_plancher():
    """« american » est dans 2 paragraphes sur 4 : idf = log(2,5/2,5) = 0 ; « is » dans 4 sur 4 : négatif."""
    bm = BM25Okapi(PARAS)
    assert all(v >= 0 for v in bm.idf.values())
    assert bm.idf["is"] == pytest.approx(0.25 * np.mean([np.log((4 - n + 0.5) / (n + 0.5))
                                                        for n in [len([p for p in bm.toks if m in p]) for m in bm.idf]]))


def test_ex_aequo_departages_par_l_ordre_du_fichier():
    r = ClosedBM25Retriever([{"id": "q", "paragraphs": ["A\nx", "B\nx", "C\nx"]}])
    assert [p[0] for p in r.search_in("q", "requête sans rapport", k=3)] == ["A", "B", "C"]


def test_format_identique_a_search_r1():
    out = ClosedBM25Retriever.format_searchr1(["Titre\nTexte\nsuite"])
    assert out == "Doc 1(Title: Titre) Texte\nsuite\n"


def _df(n_bridge=6, n_comp=4):
    import pandas as pd
    ctx = {"title": [f"T{i}" for i in range(10)], "sentences": [[f"s{i}."] for i in range(10)]}
    lignes = [{"id": f"b{i}", "question": f"qb{i}", "answer": f"a{i}", "type": "bridge", "level": "hard",
               "supporting_facts": {"title": ["T0", "T1"], "sent_id": [0, 0]}, "context": ctx} for i in range(n_bridge)]
    lignes += [{"id": f"c{i}", "question": f"qc{i}", "answer": "yes" if i < 2 else f"x{i}", "type": "comparison",
                "level": "hard", "supporting_facts": {"title": ["T2"], "sent_id": [0]}, "context": ctx} for i in range(n_comp)]
    lignes.append({"id": "court", "question": "q", "answer": "a", "type": "bridge", "level": "hard",
                   "supporting_facts": {"title": ["T0"], "sent_id": [0]},
                   "context": {"title": ["T0"], "sentences": [["s."]]}})
    return pd.DataFrame(lignes)


def test_preparer_exclut_oui_non_et_contextes_incomplets():
    from data.hotpot_distractor import preparer
    qs = preparer(_df())
    ids = {q["id"] for q in qs}
    assert "court" not in ids and "c0" not in ids and "c1" not in ids
    assert len(qs) == 6 + 2 and qs[0]["paragraphs"][0] == "T0\ns0."


def test_tirage_reproductible_et_exclusion(tmp_path):
    from data.hotpot_distractor import charger
    f = tmp_path / "v.parquet"
    _df(n_bridge=30).to_parquet(f)
    a = charger(f, "bridge", n=10, seed=42)
    assert [q["id"] for q in a] == [q["id"] for q in charger(f, "bridge", n=10, seed=42)]
    b = charger(f, "bridge", n=10, seed=7, exclure=[q["id"] for q in a])
    assert not {q["id"] for q in a} & {q["id"] for q in b}


class _Out:
    def __init__(self, text, stop, finish="stop"):
        self.outputs = [types.SimpleNamespace(text=text, stop_reason=stop, token_ids=[0], finish_reason=finish)]


class _LLM:
    script = []

    def __init__(self, *a, **k):
        self.i = 0

    def get_tokenizer(self):
        return types.SimpleNamespace(apply_chat_template=lambda m, **k: "CHAT:" + m[0]["content"],
                                     encode=lambda t: t.split())  # un « jeton » par mot

    def generate(self, prompts, params, use_tqdm=False):
        """Un tour = un appel : toutes les questions actives reçoivent la sortie prévue pour ce tour."""
        sortie = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return [_Out(*sortie) for _ in prompts]


def _systeme(script, **kw):
    fake_vllm = types.SimpleNamespace(LLM=_LLM, SamplingParams=lambda **k: None)
    with mock.patch.dict(sys.modules, {"vllm": fake_vllm}):
        sys.modules.pop("systems.searchr1", None)
        from systems.searchr1 import SearchR1System
        _LLM.script = script
        return SearchR1System("faux", ClosedBM25Retriever([{"id": "q1", "paragraphs": PARAS}]), **kw)


def test_boucle_recherche_fermee_et_tirages_multiples():
    s = _systeme([("<search>Scott Derrickson</search>", "</search>"), ("<answer>American</answer>", None)])
    t = s.run_samples([{"id": "q1", "question": "Q?", "golds": ["American"]}], n=3)
    assert len(t) == 3 and [x["sample"] for x in t] == [0, 1, 2]
    assert all(x["docs"][0][0].startswith("Scott Derrickson") for x in t)


def test_troncature_signalee_et_prompt_brut():
    s = _systeme([("<answer>coupé", None, "length")], use_chat_template=False)
    assert not s._initial_prompt("Q?").startswith("CHAT:")
    t = s.run([{"id": "q1", "question": "Q?", "golds": ["x"]}])[0]
    assert t["truncated"] is True


def test_contexte_depasse_arrete_proprement_la_trajectoire():
    """Pilote du 12 novembre : un contexte trop long faisait rejeter tout le lot par vLLM."""
    s = _systeme([("<search>Scott Derrickson</search>", "</search>"), ("<answer>x</answer>", None)],
                 max_tokens=5, max_model_len=110)  # le prompt (environ 90 « mots ») passe ; après une recherche, non
    t = s.run([{"id": "q1", "question": "Q?", "golds": ["x"]}])[0]
    assert t["context_exceeded"] is True and t["truncated"] is True and t["n_search"] == 1


def test_lecture_jsonl_robuste_au_separateur_unicode(tmp_path):
    """splitlines() coupe sur U+2028 (présent dans certains passages) ; split("\\n") non."""
    import json
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps({"id": "a", "texte": "avant\u2028après"}, ensure_ascii=False) + "\n")
    assert len(f.read_text().splitlines()) == 2  # le piège
    lignes = [json.loads(l) for l in f.read_text().split("\n") if l.strip()]
    assert lignes[0]["texte"] == "avant\u2028après"


def test_lecture_croisee_prefixe_identique_a_la_boucle_et_transmis_au_modele():
    """H3 : le début imposé contient les mêmes passages que ceux que la boucle insère, et arrive bien au modèle."""
    from scripts.run_lecture import construire_prefixe
    s = _systeme([("<search> Scott Derrickson </search>", "</search>"), ("<answer>American</answer>", None)])
    t = s.run([{"id": "q1", "question": "Q?", "golds": ["American"]}])[0]
    pref = construire_prefixe("q1", t["queries"], s.retriever, topk=s.topk)
    bloc_boucle = t["trajectory"][t["trajectory"].index("<information>"):t["trajectory"].index("</information>")]
    assert bloc_boucle in pref and pref.startswith("<search> Scott Derrickson </search>\n\n<information>")
    vus = []
    lecteur = _systeme([("<answer>American</answer>", None)], max_turns=0)
    gen = lecteur.llm.generate
    lecteur.llm.generate = lambda prompts, *a, **k: (vus.extend(prompts), gen(prompts, *a, **k))[1]
    r = lecteur.run([{"id": "q1", "question": "Q?", "golds": ["American"], "prefixe": pref}])[0]
    assert vus[0].endswith(pref) and r["trajectory"] == "<answer>American</answer>" and r["n_search"] == 0


def test_lecture_croisee_effets(tmp_path):
    import json
    from analysis.lecture_croisee import main
    rng = np.random.default_rng(0)
    # L'agent lit mieux (+0,2) ; ses plans ne valent pas mieux (0)
    p = {("A", "A"): 0.6, ("Qwen2.5-3B-Instruct", "A"): 0.4, ("A", "Qwen2.5-3B-Instruct"): 0.6,
         ("Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct"): 0.4}
    for (lec, che), pr in p.items():
        lignes = [{"id": f"q{i}", "sample": s, "em": int(rng.random() < pr)} for i in range(300) for s in range(4)]
        (tmp_path / f"lecteur-{lec}_chercheur-{che}_bridge_m4.jsonl").write_text(
            "".join(json.dumps(l) + "\n" for l in lignes))
    r = main(["--indir", str(tmp_path)])["A_bridge"]
    assert r["H3"] and r["questions"] == 300
    assert abs(r["lecture"][0] - 0.2) < 0.05 and r["recherche"][1] < 0 < r["recherche"][2]
    assert abs(r["total"][0] - (r["lecture"][0] + r["recherche"][0])) < 1e-9


def test_statut_budget_epuise_seulement_si_recherche_refusee():
    from scripts.run_passk import statut
    faite = "<search> a </search>\n\n<information>Doc 1(Title: A) x</information>\n\n"
    assert statut({"trajectory": faite + "<think>fini</think> blabla"}, 4) == "format"
    assert statut({"trajectory": faite * 4 + "<search> b </search>"}, 4) == "budget_exhausted"
    assert statut({"trajectory": "<search> b </search>"}, 0) == "no_search_allowed"
    assert statut({"trajectory": faite + "<answer>x</answer>"}, 4) == "answer"


def test_reponse_forcee_complete_les_lectures_sans_reponse(tmp_path, monkeypatch):
    """H3, variante du 13 nov. : une lecture qui tentait de chercher reçoit « <answer> » et le lecteur complète."""
    import json
    import data.hotpot_distractor as hd
    from scripts.run_lecture_forcee import couper
    assert couper("<think>il faut chercher</think>\n\n<search> x </search>") == "<think>il faut chercher</think>"
    q = {"id": "q1", "question": "Q?", "golds": ["American"], "paragraphs": PARAS, "type": "bridge"}
    monkeypatch.setattr(hd, "charger", lambda *a, **k: [q])
    lect = tmp_path / "lecteur-A_chercheur-B_bridge_m8.jsonl"
    lect.write_text("".join(json.dumps(x) + "\n" for x in [
        {"id": "q1", "sample": 0, "status": "answer", "em": 1, "trajectory": "<answer>American</answer>"},
        {"id": "q1", "sample": 1, "status": "no_search_allowed", "em": 0,
         "trajectory": "<think>encore</think>\n\n<search> y </search>"}]))
    cher = tmp_path / "B.jsonl"
    cher.write_text("".join(json.dumps({"id": "q1", "sample": s, "queries": ["Scott Derrickson"]}) + "\n"
                            for s in (0, 1)))
    vus = []
    _LLM.script = [(" American</answer>", None)]
    gen = _LLM.generate
    monkeypatch.setattr(_LLM, "generate", lambda self, p, *a, **k: (vus.extend(p), gen(self, p, *a, **k))[1])
    monkeypatch.setattr(sys, "argv", ["x", "--lecteur", "faux", "--lecture", str(lect), "--chercheur", str(cher),
                                      "--outdir", str(tmp_path)])
    fake_vllm = types.SimpleNamespace(LLM=_LLM, SamplingParams=lambda **k: None)
    with mock.patch.dict(sys.modules, {"vllm": fake_vllm}):
        sys.modules.pop("systems.searchr1", None)
        from scripts import run_lecture_forcee
        run_lecture_forcee.main()
    res = [json.loads(l) for l in (tmp_path / "lecteur-A_chercheur-B_bridge_m8_force.jsonl").read_text().split("\n")
           if l.strip()]
    assert [r["force"] for r in res] == [False, True] and all(r["em"] == 1 for r in res)
    assert len(vus) == 1 and vus[0].endswith("<think>encore</think>\n<answer>") and "Scott Derrickson" in vus[0]


def test_typologie_echecs_cause():
    from analysis.echecs_partie2 import cause
    m = {"trouve_2": False}
    assert cause({"status": "budget_exhausted", "n_search": 4, "f1": 0}, m) == "sans_reponse_budget"
    assert cause({"status": "format", "n_search": 1, "f1": 0}, m) == "sans_reponse_format"
    assert cause({"status": "answer", "n_search": 0, "f1": 0}, m) == "sans_recherche"
    assert cause({"status": "answer", "n_search": 2, "f1": 0}, m) == "recherche_ratee"
    assert cause({"status": "answer", "n_search": 2, "f1": 0.6}, {"trouve_2": True}) == "lecture_ratee_presque"
    assert cause({"status": "answer", "n_search": 2, "f1": 0.2}, {"trouve_2": True}) == "lecture_ratee"


def test_asymetrie_selection_symetrique_sous_redistribution():
    """Deux modèles de même frontière mais de profils différents : chaque sélection avantage l'autre, sans asymétrie."""
    import numpy as np
    from analysis.complements_partie2 import asymetrie_selection
    rng = np.random.default_rng(1)
    p = rng.beta(0.3, 3, size=(4000, 2))
    dep = (rng.random((4000, 32)) < p[:, :1]).astype(int)
    ag = (rng.random((4000, 32)) < p[:, 1:]).astype(int)
    r = asymetrie_selection(dep, ag, n_boot=200)
    assert r["gain_selection_depart"] > 0.05 and r["gain_selection_agent"] > 0.05
    assert r["ic95"][0] < 0 < r["ic95"][1]


def _simuler_miroir(gain, seed=0, m=1000, n=32):
    """Vivier simulé : départ et agent de profils différents ; `gain` ajoute une réussite propre à l'agent sur les
    questions où le départ est nul (élargissement net)."""
    import numpy as np
    from analysis.miroir_partie2 import asymetrie, contributions
    from analysis.passk import grille_k
    rng = np.random.default_rng(seed)
    p = rng.beta(0.3, 3, size=(m, 2))
    p[:, 1] = np.where(p[:, 0] < 0.01, np.maximum(p[:, 1], gain), p[:, 1])
    tire = lambda q, k: rng.binomial(k, q)  # noqa: E731
    ids = [f"q{i}" for i in range(m)]
    pre_d, pre_a = tire(p[:, 0], 16), tire(p[:, 1], 16)
    ev = lambda col, sel: {ids[i]: int(tire(p[i, col], n)) for i in range(m) if sel[i]}  # noqa: E731
    sd, sa = pre_d == 0, pre_a == 0
    ks = grille_k(n)
    return asymetrie(ids, contributions(ev(1, sd), ev(0, sd), n, ks), contributions(ev(0, sa), ev(1, sa), n, ks),
                     ks, n_boot=300)


def test_miroir_sans_elargissement_ic_contient_zero():
    r = _simuler_miroir(gain=0.0)
    assert r["D_diff"][-1] > 0.03 and r["D_miroir"][-1] > 0.03
    assert r["ic_bas"][-1] < 0 < r["ic_haut"][-1]


def test_miroir_detecte_un_elargissement_net():
    r = _simuler_miroir(gain=0.15)
    assert r["ic_bas"][-1] > 0


def test_pass_reel_interpole_entre_entiers():
    import numpy as np
    from analysis.cout_partie2 import pass_reel
    from analysis.passk import pass_at_k
    c = np.array([0, 3, 10, 32])
    assert np.allclose(pass_reel(c, 32, 4), pass_at_k(32, c, 4))
    v = pass_reel(c, 32, 5.5)
    assert np.all(v >= pass_at_k(32, c, 5) - 1e-12) and np.all(v <= pass_at_k(32, c, 6) + 1e-12)


def test_zibb_retrouve_la_part_hors_de_portee():
    import numpy as np
    from analysis.extrapolation_partie2 import ajuster
    from analysis.simulation_partie2 import quantile_zibb
    rng = np.random.default_rng(3)
    p = quantile_zibb(rng.random(4000), 0.8, 2.0, 0.25)
    assert abs(np.mean(p == 0) - 0.25) < 0.03
    a, b, pi0, _ = ajuster(rng.binomial(32, p))
    assert abs(pi0 - 0.25) < 0.05


def test_fiabilisation_pure_donne_m_constant():
    """1 - p' = (1 - p)^g  =>  pass_agent(k) = pass_depart(g k) : m(k) ~ g à tout k (analysis/equivalents_partie2.py)."""
    import numpy as np
    from analysis.equivalents_partie2 import analyser
    rng = np.random.default_rng(0)
    p = np.where(rng.random(20000) < 0.25, 0.0, rng.beta(0.5, 1.5, 20000))
    g = 1.6
    c_a = rng.binomial(32, 1 - (1 - p) ** g)
    c64 = rng.binomial(64, p)
    pa, kp, g_est, pred = analyser(c_a, c64)
    m = kp / np.array([1, 2, 4, 8, 16, 32])
    assert abs(g_est - g) < 0.08
    assert np.nanmax(np.abs(m[:5] - g)) < 0.15
    assert abs(pa[-1] - pred) < 0.01


def test_vote_majoritaire_ex_aequo():
    import numpy as np
    from analysis.diversite_partie2 import maj_k
    rng = np.random.default_rng(0)
    reps = ["a", "b"]  # un essai juste, un faux : ex aequo à k = 2 -> 1/2 en espérance
    assert maj_k(reps, {"a": 1, "b": 0}, 2, rng, n_sous=50) == 0.5
    assert maj_k([None, None, "a"], {"a": 1}, 3, rng, n_sous=10) == 1.0


def test_wiki2_preparer_filtre():
    from data.wiki2_distractor import preparer
    ctx = {"title": [f"T{i}" for i in range(10)], "content": [[f"phrase {i}."] for i in range(10)]}
    base = {"id": "x", "question": "q ?", "golden_answers": ["Paris"],
            "metadata": {"type": "compositional", "context": ctx, "supporting_facts": {"title": ["T1", "T2", "T1"]}}}
    oui = dict(base, id="y", golden_answers=["yes"])
    double = dict(base, id="z", metadata=dict(base["metadata"], context={"title": ["T0"] * 2 + ctx["title"][2:],
                                                                       "content": [["même."]] * 10}))
    out = preparer([base, oui, double])
    assert [q["id"] for q in out] == ["x"]
    assert out[0]["gold_titles"] == ["T1", "T2"] and out[0]["paragraphs"][3] == "T3\nphrase 3."


def test_modeles_fiabilisation_retrouve_cotes_et_dispersion():
    """Données simulées : cotes multipliées par 1,6, avec ou sans dispersion par question ; l'ajustement les retrouve."""
    import numpy as np
    from scipy.special import expit, logit
    import analysis.modeles_fiabilisation_partie2 as M
    from analysis.extrapolation_partie2 import ajuster
    rng = np.random.default_rng(1)
    n = 3000
    p = np.where(rng.random(n) < 0.2, 0.0, rng.beta(0.6, 1.3, n))
    cb = rng.binomial(64, p)
    a, b, z, _ = ajuster(cb, n=64)
    q, w = M.grille(a, b, z, 300)
    post = M.posterieur(cb, q, w)
    lp = logit(np.clip(p, 1e-9, 1 - 1e-9))
    for sigma in (0.0, 1.5):
        pa = np.where(p > 0, expit(lp + np.log(1.6) + sigma * rng.standard_normal(n)), 0.0)
        ca = rng.binomial(32, pa)
        t, _ = M.ajuster_transfo("cotes+dispersion", post, ca, q)
        par = M.parametres_lisibles("cotes+dispersion", t)
        assert abs(par["facteur_cotes"] - 1.6) < 0.2
        assert abs(par["sigma_logit"] - sigma) < 0.3


def test_equivalents_borne_quand_g_depasse_les_essais_du_depart():
    """32 g > 64 : la prédiction n'est plus un nan mais pass_départ(64), borne basse de pass_départ(32 g)."""
    import numpy as np
    from analysis.equivalents_partie2 import analyser
    from analysis.passk import pass_at_k
    rng = np.random.default_rng(1)
    p = np.where(rng.random(20000) < 0.25, 0.0, rng.beta(0.5, 1.5, 20000))
    c_a = rng.binomial(32, 1 - (1 - p) ** 3.0)
    c64 = rng.binomial(64, p)
    pa, kp, g_est, pred = analyser(c_a, c64)
    assert 32 * g_est > 64 and np.isfinite(pred)
    assert abs(pred - pass_at_k(64, c64, 64).mean()) < 1e-9
    assert pa[-1] - pred > 0  # vraie fiabilisation g = 3 : l'agent dépasse la borne, l'écart borné reste positif


def test_equivalents_borne_quand_agent_sous_le_depart_au_premier_essai():
    """pass_agent(1) < pass_départ(1) (cas du 7B) : g n'est pas un nan mais 1 (borne haute de g), et la prédiction de
    la fiabilisation pure vaut pass_départ(32), borne haute de pass_départ(32 g)."""
    import numpy as np
    from analysis.equivalents_partie2 import analyser
    from analysis.passk import pass_at_k
    rng = np.random.default_rng(2)
    p = np.where(rng.random(20000) < 0.25, 0.0, rng.beta(0.5, 1.5, 20000))
    c_a = rng.binomial(32, 1 - (1 - p) ** 0.8)  # agent légèrement moins fiable que le départ
    c64 = rng.binomial(64, p)
    pa, kp, g_est, pred = analyser(c_a, c64)
    assert not np.isfinite(kp[0]) and g_est == 1.0
    assert abs(pred - pass_at_k(64, c64, 32).mean()) < 1e-9
