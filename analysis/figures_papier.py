"""Figures en anglais de l'article court (docs/papier/), tracées à partir des JSON déjà produits (aucun recalcul).

- fig_main.pdf       : pass@k du départ et des deux agents, écart apparié D(k) avec IC ponctuels et bande simultanée
                       (ponts HotpotQA, T = 4, 500 questions, 32 essais) ;
- fig_exchange.pdf   : essais équivalents m(k), HotpotQA (PPO, GRPO, PPO T = 8) et 2WikiMultiHopQA (PPO, GRPO) ;
- fig_sft.pdf        : H4, pass@k (départ, PPO, SFT-PPO, SFT-départ) et écart E(k) à l'agent PPO.
    python analysis/figures_papier.py [--genere docs/partie2/genere] [--out docs/papier/figures]
"""
import argparse
import json
from pathlib import Path

KS = [1, 2, 4, 8, 16, 32]
BLEU, ORANGE, VERT, GRIS, VIOLET, ROSE = "#2563eb", "#d97706", "#0d9488", "#6b7280", "#7c3aed", "#db2777"


def plt_init():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 7.5})
    return matplotlib, plt


def axe(matplotlib, ax):
    ax.set_xscale("log")
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)


def paire(res, motif, typ="bridge"):
    for p in res["paires"]:
        c = p["cond"]
        if c[0] == typ and c[2] == 32 and c[3] == 4 and c[6] == "42" and c[7] == 0 and motif in p["agent"]:
            return p["res"]
    raise KeyError(motif)


def fig_main(res, chemin):
    matplotlib, plt = plt_init()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ppo, grpo = paire(res, "3b-it-em-ppo"), paire(res, "3b-it-em-grpo")
    a1.plot(KS, ppo["passk_depart"], "--o", ms=3.5, color=GRIS, lw=1.8, label="base (Qwen2.5-3B-Instruct)")
    for r, c, nom in ((ppo, BLEU, "PPO agent"), (grpo, ORANGE, "GRPO agent")):
        a1.plot(KS, r["passk_agent"], "-o", ms=3.5, color=c, lw=1.8, label=nom)
    a1.set(xlabel="k (samples)", ylabel="pass@k")
    a1.set_title("pass@k, HotpotQA bridge questions")
    for r, c, nom in ((ppo, BLEU, "PPO"), (grpo, ORANGE, "GRPO")):
        a2.fill_between(KS, r["simul_bas"], r["simul_haut"], color=c, alpha=0.10, lw=0)
        a2.fill_between(KS, r["ponct_bas"], r["ponct_haut"], color=c, alpha=0.18, lw=0)
        a2.plot(KS, r["D"], "-o", ms=3.5, color=c, lw=1.8, label=f"{nom} $-$ base")
    a2.axhline(0, color="#111827", lw=0.8)
    a2.set(xlabel="k (samples)", ylabel="D(k) = agent $-$ base")
    a2.set_title("Paired gap (95% pointwise and simultaneous)")
    for ax in (a1, a2):
        axe(matplotlib, ax)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def fig_exchange(eq, eq2, chemin):
    matplotlib, plt = plt_init()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, e, series, titre in (
            (a1, eq, (("it-em-ppo_T4", BLEU, "PPO, T = 4"), ("it-em-grpo_T4", ORANGE, "GRPO, T = 4"),
                      ("it-em-ppo_T8", VERT, "PPO, T = 8")), "HotpotQA (training distribution)"),
            (a2, eq2, (("it-em-ppo_T4", BLEU, "PPO"), ("it-em-grpo_T4", ORANGE, "GRPO")), "2WikiMultiHopQA (held out)")):
        for cle, c, nom in series:
            r = e["agents"][cle]
            ax.fill_between(KS, r["m_bas"], r["m_haut"], color=c, alpha=0.12, lw=0)
            ax.plot(KS, r["m"], "-o", ms=3.5, color=c, lw=1.8, label=f"{nom} (g = {r['g']:.2f})")
        ax.axhline(1, color="#111827", lw=0.8)
        ax.axhline(e["essais_depart"] / 32, color="#9ca3af", lw=0.8, ls=":")
        axe(matplotlib, ax)
        ax.set(xlabel="k (agent samples)")
        ax.set_title(titre)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    a1.set_ylabel("m(k): base samples per agent sample")
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def fig_sft(sft, chemin):
    matplotlib, plt = plt_init()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    r0 = sft["it-sft-ppo"]
    a1.plot(KS, r0["passk_depart"], "--o", ms=3.5, color=GRIS, lw=1.8, label="base")
    a1.plot(KS, r0["passk_ppo"], "-o", ms=3.5, color=BLEU, lw=1.8, label="PPO agent")
    for m, c, nom in (("it-sft-ppo", VIOLET, "SFT on PPO traces"), ("it-sft-depart", ROSE, "SFT on base traces")):
        r = sft[m]
        a1.plot(KS, r["passk"], "-o", ms=3.5, color=c, lw=1.8, label=nom)
        a2.fill_between(KS, r["E_bas"], r["E_haut"], color=c, alpha=0.15, lw=0)
        a2.plot(KS, r["E_ppo"], "-o", ms=3.5, color=c, lw=1.8, label=nom)
    a2.axhline(0, color="#111827", lw=0.8)
    a2.axhline(-sft["marge"], color="#b91c1c", lw=0.8, ls=":", label="non-inferiority margin")
    a1.set(xlabel="k (samples)", ylabel="pass@k")
    a1.set_title("pass@k, HotpotQA bridge questions")
    a2.set(xlabel="k (samples)", ylabel="E(k) = SFT $-$ PPO agent")
    a2.set_title("Gap to the RL agent (95% CI)")
    for ax in (a1, a2):
        axe(matplotlib, ax)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(chemin)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genere", default="docs/partie2/genere")
    ap.add_argument("--out", default="docs/papier/figures")
    a = ap.parse_args(argv)
    g, out = Path(a.genere), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lire = lambda n: json.loads((g / n).read_text())  # noqa: E731
    fig_main(lire("resultats.json"), out / "fig_main.pdf")
    fig_exchange(lire("equivalents.json"), lire("equivalents_2wiki.json"), out / "fig_exchange.pdf")
    fig_sft(lire("sft.json"), out / "fig_sft.pdf")
    print("écrit :", ", ".join(str(p) for p in sorted(out.glob("*.pdf"))))


if __name__ == "__main__":
    main()
