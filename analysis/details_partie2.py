"""Figures et tableaux détaillés de la partie 2, à partir des JSON déjà produits (aucun recalcul).

Le mémoire n'a pas de limite de pages : tout ce que les analyses calculent doit y figurer. Ce script lit
docs/partie2/genere/{equivalents,diversite,modeles_fiabilisation}{,_2wiki}.json et sft.json, et écrit :
- figures : equivalents_2wiki.pdf, equivalents_sft.pdf, diversite_2wiki.pdf, diversite_sft.pdf,
  modeles_fiabilisation_2wiki.pdf, modeles_fiabilisation_sft.pdf, sft_passk.pdf ;
- tableaux LaTeX (nombres au format français) : detail_equivalents.tex, detail_puissance.tex,
  detail_diversite.tex, detail_diversite_ecarts.tex, detail_fiabilisation.tex, detail_sft.tex ;
- annexe_courbes.tex : toutes les courbes pass@k / D(k) et de dispersion par question, une figure par run.
    python analysis/details_partie2.py [--genere docs/partie2/genere]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

KS = [1, 2, 4, 8, 16, 32]
NOMS = {"Qwen2.5-3B-Instruct_T4": "départ, $T = 4$", "Qwen2.5-3B-Instruct_T8": "départ, $T = 8$",
        "it-em-ppo_T4": "agent PPO, $T = 4$", "it-em-grpo_T4": "agent GRPO, $T = 4$",
        "it-em-ppo_T8": "agent PPO, $T = 8$", "it-sft-ppo_T4": "SFT-PPO", "it-sft-depart_T4": "SFT-départ",
        "Qwen2.5-7B-Instruct_T4": "départ 7B", "7b-it-em-grpo_T4": "agent GRPO 7B",
        "7b-it-em-grpo-relance_T4": "agent GRPO 7B (reprise)"}
COUL = {"Qwen2.5-3B-Instruct_T4": "#6b7280", "Qwen2.5-3B-Instruct_T8": "#9ca3af", "it-em-ppo_T4": "#2563eb",
        "it-em-grpo_T4": "#d97706", "it-em-ppo_T8": "#0d9488", "it-sft-ppo_T4": "#7c3aed", "it-sft-depart_T4": "#db2777"}
MODELES_F = ["identité", "puissance", "cotes", "logit-linéaire", "bimodalisation", "puissance+dispersion",
             "cotes+dispersion"]
PARAM = {"g": "g", "facteur_cotes": r"\lambda", "b": "b", "c": "c", "vers_1": r"\to 1", "vers_0": r"\to 0",
         "sigma_logit": r"\sigma"}


def fr(x, d=3, signe=False):
    """Nombre au format français pour LaTeX ; « -- » si absent."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:+.{d}f}" if signe else f"{x:.{d}f}"
    return s.replace("-", "−").replace(".", "{,}").replace("−", "$-$").replace("+", "$+$")


def ic(a, b, d=3, signe=False):
    return f"[{fr(a, d, signe)} ; {fr(b, d, signe)}]"


def lire(genere, nom):
    p = Path(genere, nom)
    return json.loads(p.read_text()) if p.exists() else None


def plt_init():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return matplotlib, plt


def axe_k(matplotlib, ax):
    ax.set_xscale("log")
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)


# ---------- figures ----------

def fig_equivalents(eq, cles, titre, chemin):
    matplotlib, plt = plt_init()
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for c in cles:
        r = eq["agents"].get(c)
        if r is None:
            continue
        ax.fill_between(KS, r["m_bas"], r["m_haut"], color=COUL[c], alpha=0.12, lw=0)
        ax.plot(KS, r["m"], "-o", ms=4, color=COUL[c], lw=2, label=f"{NOMS[c]} ($g$ = {r['g']:.2f})")
    ax.axhline(1, color="#111827", lw=0.8)
    ax.axhline(eq["essais_depart"] / 32, color="#9ca3af", lw=0.8, ls=":")
    axe_k(matplotlib, ax)
    ax.set(xlabel="k (essais du modèle comparé)", ylabel="m(k)")
    ax.set_title(titre, fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def fig_diversite(div, cles, titre, chemin):
    matplotlib, plt = plt_init()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for c in cles:
        r = div["modeles"].get(c)
        if r is None:
            continue
        h = np.array(r["hist_distinctes"], float)
        cdf = np.cumsum(h) / h.sum()
        a1.step(np.arange(len(cdf)), cdf, where="post", color=COUL[c], lw=2,
                label=f"{NOMS[c]} (moyenne {r['distinctes']:.1f})")
        a2.plot(KS, r["maj"], "--" if c.startswith("Qwen") else "-", marker="o", ms=4.5, color=COUL[c], lw=2,
                label=NOMS[c])
    a1.set(xlabel="réponses distinctes parmi 32 essais", ylabel="part cumulée des questions", xlim=(0, 32),
           ylim=(0, 1.01))
    a1.set_title(f"Diversité des réponses ({titre})", fontsize=10)
    a1.spines[["top", "right"]].set_visible(False)
    a1.grid(axis="y", color="#e5e7eb", lw=0.6)
    axe_k(matplotlib, a2)
    a2.set(xlabel="k (essais soumis au vote)", ylabel="maj@k")
    a2.set_title("Vote majoritaire", fontsize=10)
    for ax in (a1, a2):
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def fig_fiabilisation(mf, cles, chemin):
    matplotlib, plt = plt_init()
    styles = {"identité": ("#9ca3af", ":"), "puissance": ("#2563eb", "-"), "cotes": ("#d97706", "--"),
              "logit-linéaire": ("#65a30d", "-."), "bimodalisation": ("#0d9488", (0, (1, 1))),
              "cotes+dispersion": ("#111827", "-")}
    cles = [c for c in cles if c in mf["agents"]]
    fig, axes = plt.subplots(1, len(cles), figsize=(4.8 * len(cles), 3.3), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), cles):
        r = mf["agents"][c]
        obs = np.array(r["observe"])
        for nom, (coul, ls) in styles.items():
            ax.plot(KS, np.array(r["modeles"][nom]["passk_predit"]) - obs, color=coul, ls=ls, lw=1.8, label=nom)
        ax.axhline(0, color="#111827", lw=0.8)
        axe_k(matplotlib, ax)
        ax.set(xlabel="k", title=NOMS[c])
        ax.title.set_fontsize(10)
    np.atleast_1d(axes)[0].set_ylabel("pass@k prédit − observé")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(chemin)
    plt.close(fig)


def fig_sft(sft, chemin, jeu="ponts, $T = 4$"):
    matplotlib, plt = plt_init()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    r0 = sft["it-sft-ppo"]
    a1.plot(KS, r0["passk_depart"], "--o", ms=4, color=COUL["Qwen2.5-3B-Instruct_T4"], lw=2, label="départ")
    a1.plot(KS, r0["passk_ppo"], "-o", ms=4, color=COUL["it-em-ppo_T4"], lw=2, label="agent PPO")
    for m, c in (("it-sft-ppo", "it-sft-ppo_T4"), ("it-sft-depart", "it-sft-depart_T4")):
        r = sft[m]
        a1.plot(KS, r["passk"], "-o", ms=4, color=COUL[c], lw=2, label=NOMS[c])
        a2.fill_between(KS, r["E_bas"], r["E_haut"], color=COUL[c], alpha=0.15, lw=0)
        a2.plot(KS, r["E_ppo"], "-o", ms=4, color=COUL[c], lw=2, label=NOMS[c])
    a2.axhline(0, color="#111827", lw=0.8)
    a2.axhline(-sft["marge"], color="#b91c1c", lw=0.8, ls=":", label="seuil de non-infériorité")
    for ax in (a1, a2):
        axe_k(matplotlib, ax)
        ax.legend(fontsize=7.5, frameon=False)
    a1.set(xlabel="k", ylabel="pass@k")
    a1.set_title(f"H4 : pass@k ({jeu})", fontsize=10)
    a2.set(xlabel="k", ylabel="E(k) = pass@k(SFT) − pass@k(PPO)")
    a2.set_title("Écart à l'agent PPO (IC à 95 %)", fontsize=10)
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


# ---------- tableaux ----------

def tab_equivalents(blocs):
    L = [r"\begin{tabular}{llcccccccc}\toprule",
         r"Jeu & Modèle & " + " & ".join(f"$m({k})$" for k in KS) + r" & obs. / prédit & obs. $-$ prédit\\\midrule"]
    for jeu, eq in blocs:
        if eq is None:
            continue
        for c, r in eq["agents"].items():
            cell = [f"{fr(m, 2)} {ic(a, b, 2)}" for m, a, b in zip(r["m"], r["m_bas"], r["m_haut"])]
            borne = r.get("pass32_predit_borne")
            pred = ("$\\geq$ " if borne else "") + fr(r["pass32_predit"])
            ec = ("$\\leq$ " if borne else "") + fr(r["ecart_observe_moins_predit"], 3, True)
            L.append(f"{jeu} & {NOMS.get(c, c)} & " + " & ".join(cell) +
                     f" & {fr(r['pass32_observe'])} / {pred} & {ec} {ic(*r['ecart_ic'], 3, True)}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


def tab_puissance(blocs):
    L = [r"\begin{tabular}{llcccccccccc}\toprule",
         r" & & & & \multicolumn{4}{c}{puissance à $N = 500$} & \multicolumn{4}{c}{$N$ pour 80~\%}\\",
         r"Jeu & Agent & $s$ & $q$ & " + " & ".join(f"$\\delta$ = {d}" for d in ("0,02", "0,03", "0,04", "0,05")) * 1 +
         " & " + " & ".join(f"$\\delta$ = {d}" for d in ("0,02", "0,03", "0,04", "0,05")) + r"\\\midrule"]
    for jeu, eq in blocs:
        if eq is None:
            continue
        for c, p in eq["puissance"].items():
            L.append(f"{jeu} & {NOMS.get(c, c)} & {fr(p['s'])} & {fr(p['q_simul'], 2)} & " +
                     " & ".join(f"{100 * v:.0f}~\\%" for v in p["puissance_N500"].values()) + " & " +
                     " & ".join(f"{v:,}".replace(",", "~") for v in p["N_80"].values()) + r"\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


def tab_diversite(blocs):
    L = [r"\begin{tabular}{llcccccccccccc}\toprule",
         r"Jeu & Modèle & distinctes & entropie & part modale & mode juste & " +
         " & ".join(f"maj@{k}" for k in (1, 4, 16, 32)) +
         r" & chaînage & $\geq 2$ req. & EM si chaînage & EM sinon\\\midrule"]
    for jeu, div in blocs:
        if div is None:
            continue
        for c, r in div["modeles"].items():
            maj = dict(zip(div["ks"], r["maj"]))
            L.append(f"{jeu} & {NOMS.get(c, c)} & {fr(r['distinctes'], 1)} & {fr(r['entropie'], 2)} & "
                     f"{fr(r['part_modale'])} & {fr(r['mode_juste'])} & " +
                     " & ".join(fr(maj[k]) for k in (1, 4, 16, 32)) +
                     f" & {fr(100 * r['chainage'], 1)}~\\% & {fr(100 * r['deux_requetes_ou_plus'], 1)}~\\% & "
                     f"{fr(r['em_si_chainage'])} & {fr(r['em_sinon'])}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


def tab_diversite_ecarts(blocs):
    noms = [("distinctes", "distinctes", 2), ("entropie", "entropie", 2), ("part_modale", "part modale", 3),
            ("mode_juste", "mode juste", 3), ("chainage", "chaînage", 3), ("maj32", "maj@32", 3),
            ("maj32_depart_moins_pass1_agent", "maj@32 départ $-$ pass@1", 3)]
    L = [r"\begin{tabular}{ll" + "c" * len(noms) + "cccc}\\toprule",
         "Jeu & Modèle & " + " & ".join(n for _, n, _ in noms) +
         r" & perdues (effondr.) & gagnées (effondr. départ) & effondr. agent / départ & corr.\\\midrule"]
    for jeu, div in blocs:
        if div is None:
            continue
        for c, e in div["ecarts"].items():
            cell = [f"{fr(e[k][0], d, True)} {ic(*e[k][1], d, True)}" for k, _, d in noms]
            pe, ga, ef = e["perdues"], e["gagnees"], e["effondrement_global"]
            pct = lambda x: "--" if x is None else f"{100 * x:.0f}~\\%"  # noqa: E731
            L.append(f"{jeu} & {NOMS.get(c, c)} & " + " & ".join(cell) +
                     f" & {pe['n']} ({pct(pe['agent_effondre'])}) & {ga['n']} ({pct(ga['depart_effondre'])}) & "
                     f"{pct(ef['agent'])} / {pct(ef['depart'])} & {fr(e['corr_baisse_diversite_gain1'], 2, True)}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


def tab_fiabilisation(blocs):
    L = [r"\begin{longtable}{llcp{4.2cm}ccc}",
         r"\caption{Type de fiabilisation : sept transformations de la réussite du départ, par modèle et par jeu ; "
         r"contrôle départ contre départ.}\label{tab:ann-fiabilisation}\\\toprule",
         r"Jeu & Modèle & Transformation & Paramètres & $\Delta$AIC & erreur max & erreur à $k = 32$\\\midrule\endhead"]
    for jeu, mf in blocs:
        if mf is None:
            continue
        for c, r in mf["agents"].items():
            for nom in MODELES_F:
                m = r["modeles"][nom]
                par = ", ".join(f"${PARAM.get(k, k)}$ = {fr(v, 2)}" for k, v in m["parametres"].items()) or "--"
                L.append(f"{jeu} & {NOMS.get(c, c)} & {nom} & {par} & {fr(m['delta_aic'], 1)} & "
                         f"{fr(m['erreur_max'])} & {fr(m['erreur_k32'], 3, True)}\\\\")
            pc = r["puissance_moins_cotes"]
            L.append(f"{jeu} & {NOMS.get(c, c)} & \\multicolumn{{5}}{{l}}{{log-vraisemblance puissance $-$ cotes : "
                     f"{fr(pc['ecart'], 1, True)} {ic(*pc['ic'], 1, True)}}}\\\\\\midrule")
        ctl = mf.get("controle_depart_depart") or {}
        if ctl:
            par = " ; ".join(f"{nom} : log-vr. {fr(v['logvrais'], 1)}" +
                             "".join(f", ${PARAM.get(k, k)}$ = {fr(x, 2)}" for k, x in v["parametres"].items())
                             for nom, v in ctl.items())
            L.append(f"{jeu} & départ / départ & \\multicolumn{{5}}{{p{{11cm}}}}{{{par}}}\\\\\\midrule")
    L.append(r"\bottomrule\end{longtable}")
    return "\n".join(L)


def tab_sft(sft):
    L = [r"\begin{tabular}{lcccccccc}\toprule",
         r"$k$ & départ & PPO & SFT-PPO & SFT-départ & $D(k)$ SFT-PPO [bande] & $D(k)$ SFT-départ [bande] & "
         r"$E(k)$ SFT-PPO [IC] & $E(k)$ SFT-départ [IC]\\\midrule"]
    a, b = sft["it-sft-ppo"], sft["it-sft-depart"]
    for i, k in enumerate(KS):
        L.append(f"{k} & {fr(a['passk_depart'][i])} & {fr(a['passk_ppo'][i])} & {fr(a['passk'][i])} & "
                 f"{fr(b['passk'][i])} & {fr(a['D_depart'][i], 3, True)} {ic(a['simul_bas'][i], a['simul_haut'][i], 3, True)} & "
                 f"{fr(b['D_depart'][i], 3, True)} {ic(b['simul_bas'][i], b['simul_haut'][i], 3, True)} & "
                 f"{fr(a['E_ppo'][i], 3, True)} {ic(a['E_bas'][i], a['E_haut'][i], 3, True)} & "
                 f"{fr(b['E_ppo'][i], 3, True)} {ic(b['E_bas'][i], b['E_haut'][i], 3, True)}\\\\")
    L.append(r"\midrule")
    for nom, r in (("SFT-PPO", a), ("SFT-départ", b)):
        fro, st = r["frontiere"], r["statuts"]
        trad = {"answer": "réponse", "format": "format", "truncated": "tronquée", "budget_exhausted": "budget épuisé",
                "context_exceeded": "contexte dépassé"}
        sts = ", ".join(f"{trad.get(k, k)} {100 * v:.1f}~\\%".replace(".", "{,}") for k, v in st.items())
        L.append(f"\\multicolumn{{9}}{{p{{17cm}}}}{{{nom} : H1 {'soutenue' if r['H1'] else 'non soutenue'}, H2 « {r['H2']} », "
                 f"H4 « {r['H4']} » ; $\\rho$ = {fr(r['rho'], 2)} {ic(*r['rho_ic'], 2)} ; frontière {fro['rl']} contre "
                 f"{fro['base']} ({fro['gagnees']} gagnées, {fro['perdues']} perdues, McNemar $p$ = {fr(fro['p_mcnemar'])}) ; "
                 f"EM {fr(r['em'])}, {fr(r['recherches'], 2)} recherches, {r['jetons']:.0f} jetons ; statuts : {sts}.}}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


# ---------- sensibilité à la notation ----------

NOTATIONS = [("em", "EM stricte (plan)"), ("reparee", "balises réparées"), ("f1", "F1 $\\geq 0{,}5$"),
             ("mention", "réponse mentionnée"), ("souple", "correspondance souple")]
VERDICT = {"élargissement": "élargissement", "fiabilisation seule": "fiabilisation seule",
           "rétrécissement": "rétrécissement", "indéterminé": "indéterminé"}


def cle_paire(cle):
    """'it-em-grpo_bridge_T4_difficiles' -> (agent, type, T, graine des questions)."""
    m = re.match(r"^((?:7b-)?it-[\w-]+?)_(bridge|comparison|compositional)_T(\d+)(_difficiles)?$", cle)
    return m.group(1), m.group(2), int(m.group(3)), "ids-difficiles-ponts" if m.group(4) else "42"


def tab_notation_paires(sens, resultats):
    em = {}
    for p in (resultats or {}).get("paires", []):
        c = p["cond"]
        if c[2] == 32 and c[7] == 0:
            # nom court : it-em-grpo (3B), 7b-it-em-grpo, 7b-it-em-grpo-relance (7B), it-sft-ppo…
            ag = p["agent"].replace("qwen2.5-3b-", "").replace("qwen2.5-", "").replace("-v0.3", "")
            em[(ag, c[0], c[3], c[6])] = p["res"]
    cles = sorted({k[len("paire_f1_"):] for k in sens if k.startswith("paire_f1_")
                   and re.match(r"^(7b-)?it-[\w-]+?_(bridge|comparison|compositional)_T\d+(_difficiles)?$", k[len("paire_f1_"):])},
                  key=lambda k: (list(TYPES).index(cle_paire(k)[1]), cle_paire(k)[3], cle_paire(k)[2], k))
    L = [r"\setlength{\tabcolsep}{4pt}\begin{longtable}{lllccccl}",
         r"\caption{Sensibilité du verdict à la notation, pour chaque paire évaluée (32 essais) : écart au départ au "
         r"premier essai et à 32 essais, bande simultanée à 32 essais, frontière et verdict H2 selon la règle du plan. "
         r"La notation du plan est l'EM stricte ; les autres sont des sensibilités.}\label{tab:ann-notation}\\\toprule",
         r"Paire & Échantillon & Notation & $D(1)$ & $D(32)$ & bande à 32 & frontière & verdict\\\midrule\endhead"]
    for k in cles:
        ag, typ, T, ech = cle_paire(k)
        lignes = []
        for code, nom in NOTATIONS:
            r = em.get((ag, typ, T, ech)) if code == "em" else sens.get(f"paire_{code}_{k}")
            if r is None:
                continue
            fro = r["frontiere"]
            lignes.append(f" & & {nom} & {fr(r['D'][0], 3, True)} & {fr(r['D'][-1], 3, True)} & "
                          f"{ic(r['simul_bas'][-1], r['simul_haut'][-1], 3, True)} & {fro['rl']} / {fro['base']} & "
                          f"{VERDICT.get(r['H2'], r['H2'])}\\\\")
        if lignes:
            tete = f"{AGENT.get(ag, ag)}, {TYPES[typ]}, $T = {T}$ & {ECH['q' + ech]}"
            lignes[0] = tete + lignes[0][3:]
            L += lignes + [r"\midrule"]
    L.append(r"\bottomrule\end{longtable}")
    return "\n".join(L)


def tab_notation_modeles(sens):
    cols = [("em_stricte", "EM stricte"), ("em_reparee", "réparée"), ("f1_05", "F1 $\\geq 0{,}5$"),
            ("em_mention", "mention"), ("em_souple", "souple"), ("sans_reponse", "sans réponse"),
            ("dont_reponse_mentionnee", "dont réponse dans le texte")]
    L = [r"\begin{tabular}{l" + "c" * len(cols) + r"}\toprule",
         "Modèle et condition & " + " & ".join(n for _, n in cols) + r"\\\midrule"]
    for k, v in sens.items():
        if k.startswith("paire_"):
            continue
        m = re.match(r"^(.+?)_(bridge|comparison|compositional)_T(\d+)(_difficiles)?$", k)
        nom = {"Qwen2.5-3B-Instruct": "départ"}.get(m.group(1), AGENT.get(m.group(1), m.group(1)))
        cond = f"{TYPES[m.group(2)]}, $T = {m.group(3)}$" + (", $S_D$" if m.group(4) else "")
        L.append(f"{nom}, {cond} & " + " & ".join(fr(v.get(c)) for c, _ in cols) + r"\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


# ---------- recherche, échecs, coût, extrapolation, redistribution, prédicteurs ----------

MODELE = {"Qwen2.5-3B-Instruct": "départ", "it-em-ppo": "agent PPO", "it-em-grpo": "agent GRPO",
          "it-sft-ppo": "SFT-PPO", "it-sft-depart": "SFT-départ", "Qwen2.5-7B-Instruct": "départ 7B",
          "7b-it-em-grpo": "agent GRPO 7B", "7b-it-em-grpo-relance": "agent GRPO 7B (reprise)"}
JEU = {"bridge": "ponts", "comparison": "comparaisons", "compositional": "2Wiki"}


def separer(cle):
    """'it-em-ppo_compositional_jetons' -> ('it-em-ppo', 'compositional', 'jetons')."""
    m = re.match(r"^(Qwen2\.5-[37]B-Instruct|(?:7b-)?it-[\w-]+?)_(bridge|comparison|compositional)(?:_(\w+))?$", cle)
    return (m.group(1), m.group(2), m.group(3)) if m else (cle, "bridge", None)


def pct(x, d=1):
    return "--" if x is None or not np.isfinite(x) else f"{fr(100 * x, d)}~\\%"


def tab_recherche(rech):
    L = [r"\begin{tabular}{llcccccccccc}\toprule",
         r"Jeu & Modèle & EM & cherche & 2 utiles & 2 utiles si cherche & EM si 2 utiles & EM sinon & répond si 2 utiles & "
         r"EM si 2 utiles et répond & requêtes répétées & 1re requête = question\\\midrule"]
    # modèles du 3B seulement (le 7B a sa propre section) : un nom inconnu est ignoré plutôt que de faire échouer l'annexe
    lignes = [(separer(k), v) for k, v in rech.items() if not k.startswith("decomposition_")]
    lignes = [x for x in lignes if x[0][0] in MODELE and x[0][1] in JEU]
    for (m, t, _), r in sorted(lignes, key=lambda x: (list(JEU).index(x[0][1]), list(MODELE).index(x[0][0]))):
        L.append(f"{JEU[t]} & {MODELE.get(m, m)} & {fr(r['em'])} & {pct(r['a_cherche'], 0)} & {pct(r['trouve_2'])} & "
                 f"{pct(r['trouve_2_si_cherche'])} & {fr(r['em_si_trouve_2'])} & {fr(r['em_si_non_trouve_2'])} & "
                 f"{pct(r['repond_si_trouve_2'], 0)} & {fr(r['em_si_trouve_2_et_repond'])} & "
                 f"{pct(r['requetes_repetees'])} & {pct(r['q1_est_question'], 0)}\\\\")
    L += [r"\midrule", r"\multicolumn{12}{l}{\emph{Décomposition de l'écart d'EM au départ (IC à 95~\%) :}}\\"]
    for k, v in rech.items():
        if not k.startswith("decomposition_"):
            continue
        m, t, _ = separer(k[len("decomposition_"):])
        p, i = v["point"], v["ic95"]
        L.append(f"\\multicolumn{{12}}{{l}}{{{JEU[t]}, {MODELE.get(m, m)} : écart {fr(p['ecart'], 3, True)} "
                 f"{ic(*i['ecart'], 3, True)} = trouver {fr(p['trouver'], 3, True)} {ic(*i['trouver'], 3, True)} "
                 f"+ lire {fr(p['lire'], 3, True)} {ic(*i['lire'], 3, True)}}}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


CAUSES = [("sans_reponse_budget", "budget épuisé"), ("sans_reponse_format", "format"),
          ("sans_recherche", "sans recherche"), ("recherche_ratee", "recherche ratée"),
          ("lecture_ratee_presque", "lecture presque juste"), ("lecture_ratee", "lecture ratée")]


def tab_echecs(ech):
    L = [r"\begin{tabular}{ll" + "c" * len(CAUSES) + r"ccc}\toprule",
         r"Jeu & Modèle & " + " & ".join(n for _, n in CAUSES) +
         r" & \multicolumn{3}{c}{recherche ratée : 1re requête = question / requête répétée / un seul utile}\\\midrule"]
    for k, r in ech.items():
        m, t = (k[:-len("_compositional")], "compositional") if k.endswith("_compositional") else (k, "bridge")
        p, pe, d = r["part_des_trajectoires"], r["part_des_echecs"], r["recherche_ratee_detail"]
        L.append(f"{JEU[t]} & {MODELE.get(m, m)} & " +
                 " & ".join(f"{pct(p[c])} ({pct(pe[c], 0)})" for c, _ in CAUSES) +
                 f" & {pct(d.get('q1_est_question'), 0)} & {pct(d.get('requete_repetee'), 0)} & "
                 f"{pct(d.get('un_seul_utile'), 0)}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


def tab_cout(cout):
    L = [r"\begin{tabular}{lllcccccc}\toprule",
         r"Jeu & Modèle & Coût & par essai (modèle / départ) & rapport & $D$ au plus petit budget [bande] & "
         r"$D$ au plus grand budget [bande] & gain certifié & perte certifiée\\\midrule"]
    for k, r in cout.items():
        m, t, c = separer(k)
        L.append(f"{JEU[t]} & {MODELE.get(m, m)} & {c} & {fr(r['cout_agent'], 2)} / {fr(r['cout_depart'], 2)} & "
                 f"{fr(r['rapport'], 2)} & {fr(r['D'][0], 3, True)} {ic(r['simul_bas'][0], r['simul_haut'][0], 3, True)} & "
                 f"{fr(r['D'][-1], 3, True)} {ic(r['simul_bas'][-1], r['simul_haut'][-1], 3, True)} & "
                 f"{'oui' if r['gain_certifie'] else 'non'} & {'oui' if r['perte_certifiee'] else 'non'}\\\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


def tab_extrapolation(ex):
    ks = ex["ks"]
    cibles = [k for k in (32, 128, 1024, "inf") if k in ks]
    L = [r"\begin{tabular}{llcccc" + "c" * len(cibles) + r"}\toprule",
         r"Jeu & Modèle & $\pi_0$ modèle & $\pi_0$ départ & RV zéro (modèle) & erreur max ($k \leq 32$) & " +
         " & ".join(f"$D({k})$" if k != "inf" else r"$D(\infty)$" for k in cibles) + r"\\\midrule"]
    for k, r in ex.items():
        if k == "ks":
            continue
        m, t, _ = separer(k)
        z = r["ZIBB"]
        cells = [f"{fr(z['D'][ks.index(c)], 3, True)} {ic(z['ic_bas'][ks.index(c)], z['ic_haut'][ks.index(c)], 3, True)}"
                 for c in cibles]
        L.append(f"{JEU[t]} & {MODELE.get(m, m)} & {fr(z['parametres_agent'][2])} & {fr(z['parametres_depart'][2])} & "
                 f"{fr(r['lr_zero_agent']['statistique'], 1)} & {fr(z['erreur_max_k32_agent'])} & " + " & ".join(cells) + r"\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


def tab_redistribution(comp, asym):
    L = [r"\begin{tabular}{llccccccc}\toprule",
         r"Jeu & Modèle & changent (modèle / départ, départ / départ) & excès [IC] & gagnées / perdues & "
         r"2 utiles sur perdues & sans réponse sur perdues & asymétrie de sélection [IC] & "
         r"attendue si fiabilisation pure [2,5 ; 97,5~\%]\\\midrule"]
    for k, r in comp.get("redistribution", {}).items():
        m, t, _ = separer(k)
        if t == "comparison":
            ck = None
        else:
            ck = m + ("" if t == "bridge" else "_compositional")
        co = comp.get("composition", {}).get(ck) if ck else None
        se = comp.get("asymetrie_selection", {}).get(ck) if ck else None
        sim = (asym or {}).get(m + ("" if t == "bridge" else "_2wiki")) if ck else None
        L.append(f"{JEU[t]} & {MODELE.get(m, m)} & {fr(r['change_agent_depart'], 1)} / {fr(r['change_depart_depart'], 0)} & "
                 f"{fr(r['difference'], 1, True)} {ic(*r['ic95'], 1, True)} & "
                 + (f"{co['gagnees']} / {co['perdues']} & {pct(co['trouve_2_sur_perdues'], 0)} & "
                    f"{pct(co['sans_reponse_sur_perdues'], 0)}" if co else "-- & -- & --") + " & "
                 + (f"{fr(se['asymetrie'], 3, True)} {ic(*se['ic95'], 3, True)}" if se else "--") + " & "
                 + (f"{fr(sim['simulee_moyenne'], 3, True)} {ic(sim['simulee_2_5'], sim['simulee_97_5'], 3, True)}"
                    if sim else "--") + r"\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


VARS_P = {"rep_mots": "mots de la réponse", "rep_nombre": "réponse numérique", "q_mots": "mots de la question",
          "q_suffit": "question suffit", "rang_pire": "rang du pire utile", "titres_nommes": "titres nommés"}


def tab_predicteurs(pr):
    L = [r"\begin{tabular}{llcc" + "c" * len(VARS_P) + r"}\toprule",
         r"Jeu & Modèle & écart moyen & $R^2$ & " + " & ".join(VARS_P.values()) + r"\\\midrule"]
    for k, r in pr.items():
        if k.startswith(("description", "correlations")):
            continue
        m, t = (k[:-len("_compositional")], "compositional") if k.endswith("_compositional") else (k, "bridge")
        cells = []
        for v in VARS_P:
            e = r["effets"].get(v)
            cells.append("--" if e is None else f"{fr(e['ols_points'], 3, True)} ($p$ {fr(e['ols_p'], 2)})")
        L.append(f"{JEU[t]} & {MODELE.get(m, m)} & {fr(r['constante'], 3, True)} & {fr(r['r2'])} & " + " & ".join(cells) + r"\\")
    L.append(r"\bottomrule\end{tabular}")
    return "\n".join(L)


# ---------- annexe : toutes les courbes ----------

TYPES = {"bridge": "ponts (HotpotQA)", "comparison": "comparaisons (HotpotQA)", "compositional": "2WikiMultiHopQA"}
ECH = {"q42": "échantillon principal (500 q.)", "q43": "vivier (1~000 q., 16 tirages)",
       "qids-difficiles-ponts": "sous-ensemble difficile $S_D$ (344 q.)",
       "qids-difficiles-ppo": "miroir $S_A$ de l'agent PPO (307 q.)",
       "qids-difficiles-grpo": "miroir $S_A$ de l'agent GRPO (309 q.)"}
AGENT = {"it-em-ppo": "agent PPO", "it-em-grpo": "agent GRPO", "it-sft-ppo": "SFT-PPO", "it-sft-depart": "SFT-départ",
         "7b-it-em-grpo": "agent GRPO 7B", "7b-it-em-grpo-relance": "agent GRPO 7B (reprise)",
         "Qwen2.5-7B-Instruct": "départ 7B"}


def annexe_courbes(genere):
    motif = re.compile(r"^(passk|dispersion)_(.+?)_(bridge|comparison|compositional)_T(\d+)_chat_(q[\w-]+)\.pdf$")
    runs = {}
    for f in sorted(Path(genere).glob("*.pdf")):
        m = motif.match(f.name)
        if m:
            runs.setdefault(m.groups()[1:], {})[m.group(1)] = f.name
    ordre = lambda k: (list(TYPES).index(k[1]), list(ECH).index(k[3]) if k[3] in ECH else 9, int(k[2]), k[0])  # noqa: E731
    L = ["% Généré par analysis/details_partie2.py : ne pas modifier à la main.",
         r"\section{Toutes les courbes, run par run}\label{sec:annexe-courbes-p2}",
         "Pour chaque paire évaluée, la figure de gauche (ou du haut) donne pass@$k$ pour les deux modèles et l'écart "
         "apparié $D(k)$ avec ses IC ponctuels et sa bande simultanée à 95~\\% ; la seconde, la réussite par question "
         "(nombre d'essais justes sur 32) de l'agent contre celle de son modèle de départ. Les verdicts et chiffres "
         "correspondants sont au tableau des verdicts et au tableau des runs.", ""]
    for cle in sorted(runs, key=ordre):
        ag, typ, T, ech = cle
        titre = f"{AGENT.get(ag, ag)} contre son modèle de départ, {TYPES[typ]}, $T = {T}$, {ECH.get(ech, ech)}"
        L.append(r"\begin{figure}[p]\centering")
        for kind in ("passk", "dispersion"):
            if kind in runs[cle]:
                L.append(rf"\includegraphics[width=\linewidth,height=0.42\textheight,keepaspectratio]{{\genere/{runs[cle][kind]}}}\par\medskip")
        L.append(rf"\caption{{{titre}.}}")
        L.append(r"\end{figure}")
        L.append(r"\clearpage" if len(L) % 12 == 0 else "")
    return "\n".join(L) + "\n\\clearpage\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genere", default="docs/partie2/genere")
    a = ap.parse_args(argv)
    g = a.genere
    eq, eq2 = lire(g, "equivalents.json"), lire(g, "equivalents_2wiki.json")
    dv, dv2 = lire(g, "diversite.json"), lire(g, "diversite_2wiki.json")
    mf, mf2 = lire(g, "modeles_fiabilisation.json"), lire(g, "modeles_fiabilisation_2wiki.json")
    sft = lire(g, "sft.json")
    sft_cles = ["it-em-ppo_T4", "it-sft-ppo_T4", "it-sft-depart_T4"]
    if eq2:
        fig_equivalents(eq2, ["it-em-ppo_T4", "it-em-grpo_T4"], "2WikiMultiHopQA : essais équivalents",
                        Path(g, "equivalents_2wiki.pdf"))
    if eq:
        fig_equivalents(eq, sft_cles, "H4 : essais équivalents (ponts, $T = 4$)", Path(g, "equivalents_sft.pdf"))
    if dv2:
        fig_diversite(dv2, ["Qwen2.5-3B-Instruct_T4", "it-em-ppo_T4", "it-em-grpo_T4"], "2WikiMultiHopQA",
                      Path(g, "diversite_2wiki.pdf"))
    if dv:
        fig_diversite(dv, ["Qwen2.5-3B-Instruct_T4"] + sft_cles, "H4, ponts", Path(g, "diversite_sft.pdf"))
    if mf2:
        fig_fiabilisation(mf2, ["it-em-ppo_T4", "it-em-grpo_T4"], Path(g, "modeles_fiabilisation_2wiki.pdf"))
    if mf:
        fig_fiabilisation(mf, ["it-sft-ppo_T4", "it-sft-depart_T4"], Path(g, "modeles_fiabilisation_sft.pdf"))
    if sft:
        fig_sft(sft, Path(g, "sft_passk.pdf"))
        Path(g, "detail_sft.tex").write_text(tab_sft(sft) + "\n")
    sft2 = lire(g, "sft_2wiki.json")  # H4 hors distribution (session 21)
    if sft2:
        fig_sft(sft2, Path(g, "sft_2wiki_passk.pdf"), "2WikiMultiHopQA")
        Path(g, "detail_sft_2wiki.tex").write_text(tab_sft(sft2) + "\n")
    eq7, dv7, mf7 = (lire(g, f"{n}_7b.json") for n in ("equivalents", "diversite", "modeles_fiabilisation"))
    blocs_eq, blocs_dv, blocs_mf = (("HotpotQA", eq), ("2Wiki", eq2), ("HotpotQA 7B", eq7)), \
        (("HotpotQA", dv), ("2Wiki", dv2), ("HotpotQA 7B", dv7)), (("HotpotQA", mf), ("2Wiki", mf2), ("HotpotQA 7B", mf7))
    Path(g, "detail_equivalents.tex").write_text(tab_equivalents(blocs_eq) + "\n")
    eqf, eq2f = lire(g, "equivalents_f1.json"), lire(g, "equivalents_2wiki_f1.json")  # sensibilité F1 >= 0,5 (2 déc.)
    if eqf or eq2f:
        Path(g, "detail_equivalents_f1.tex").write_text(tab_equivalents((("HotpotQA", eqf), ("2Wiki", eq2f))) + "\n")
    Path(g, "detail_puissance.tex").write_text(tab_puissance(blocs_eq) + "\n")
    Path(g, "detail_diversite.tex").write_text(tab_diversite(blocs_dv) + "\n")
    Path(g, "detail_diversite_ecarts.tex").write_text(tab_diversite_ecarts(blocs_dv) + "\n")
    Path(g, "detail_fiabilisation.tex").write_text(tab_fiabilisation(blocs_mf) + "\n")
    sens, res = lire(g, "sensibilite_format.json"), lire(g, "resultats.json")
    if sens:
        Path(g, "detail_notation_paires.tex").write_text(tab_notation_paires(sens, res) + "\n")
        Path(g, "detail_notation_modeles.tex").write_text(tab_notation_modeles(sens) + "\n")
    for nom, fonction, sources in (
            ("detail_recherche.tex", tab_recherche, ("recherche.json", "recherche_7b.json")),
            ("detail_echecs.tex", tab_echecs, ("echecs.json",)),
            ("detail_cout.tex", tab_cout, ("cout.json",)),
            ("detail_extrapolation.tex", tab_extrapolation, ("extrapolation.json",)),
            ("detail_predicteurs.tex", tab_predicteurs, ("predicteurs.json",))):
        d = lire(g, sources[0])
        for autre in sources[1:]:  # 7B : mêmes clés, noms de modèles distincts
            d = {**(d or {}), **(lire(g, autre) or {})} if d else d
        if d:
            Path(g, nom).write_text(fonction(d) + "\n")
    comp = lire(g, "complements.json")
    if comp:
        Path(g, "detail_redistribution.tex").write_text(tab_redistribution(comp, lire(g, "asymetrie_fiabilisation.json")) + "\n")
    Path(g, "annexe_courbes.tex").write_text(annexe_courbes(g))
    print("écrit : figures 2Wiki et SFT, tableaux detail_*.tex, annexe_courbes.tex dans", g)


if __name__ == "__main__":
    main()
