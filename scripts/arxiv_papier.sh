#!/usr/bin/env bash
# Archive arXiv autonome de l'article court (docs/papier/main.tex) : un dossier sans chemin extérieur, avec la
# bibliographie déjà compilée (main.bbl), les valeurs lues dans les JSON (macros_attente.tex) et les figures en anglais.
#   PY=~/.venvs/memoire-rl-search/bin/python scripts/arxiv_papier.sh
# Produit rendu/arxiv/ (sources) et rendu/arxiv_papier.tar.gz (à déposer sur arXiv), puis recompile le dossier seul
# pour vérifier qu'il ne dépend de rien d'autre. rendu/ n'est pas versionné.
set -euo pipefail
PY="${PY:-python3}"
cd "$(dirname "$0")/.."
"$PY" analysis/macros_attente.py --verifier docs/papier/main.tex | head -2
"$PY" analysis/figures_papier.py
OUT=rendu/arxiv
rm -rf "$OUT" && mkdir -p "$OUT/figures"
# 1. bibliographie compilée (.bbl) à partir des sources actuelles
TMP=$(mktemp -d)
(cd docs/papier && tectonic -X compile --keep-intermediates --outdir "$TMP" main.tex >/dev/null)
cp "$TMP/main.bbl" "$OUT/main.bbl"
rm -rf "$TMP"
# 2. source : chemins rendus locaux, commentaires internes retirés, bibliographie remplacée par le .bbl
"$PY" - "$OUT" <<'EOF'
import re, sys
from pathlib import Path
out = Path(sys.argv[1])
s = Path("docs/papier/main.tex").read_text()
s = s.replace(r"\newcommand{\genere}{../partie2/genere}", r"\newcommand{\genere}{.}")
s = s.replace(r"\bibliography{../article/refs,../partie2/chapitre/refs_partie2}", r"\input{main.bbl}")
s = s.replace(r"\bibliographystyle{plainnat}" + "\n", "")
s = "\n".join(l for l in s.split("\n") if not l.startswith("%"))  # commentaires de travail (en français)
s = "\n".join(re.sub(r"(?<!\\)%.*$", "%", l) for l in s.split("\n"))  # commentaires de fin de ligne, garde le %
m = Path("docs/partie2/genere/macros_attente.tex").read_text()
(out / "macros_attente.tex").write_text("\n".join(l for l in m.split("\n") if not l.startswith("%")) + "\n")
# fiche de métadonnées arXiv : titre et résumé en texte brut (limite arXiv : 1 920 caractères)
titre = re.sub(r"\s+", " ", re.search(r"\\title\{(.*?)\}\n", s, re.S).group(1).replace("\\\\", " ")).strip()
res = s[s.index("\\begin{abstract}") + 16:s.index("\\end{abstract}")].strip()
res = res.replace("$k = 1$", "k = 1").replace("$k = 32$", "k = 32").replace("{,}", ",").replace("\\emph{", "").replace("$", "")
res = re.sub(r"\s+", " ", res).replace("}", "")
assert len(res) <= 1920, len(res)
Path("rendu/arxiv_metadonnees.txt").write_text(
    f"Title: {titre}\nAuthors: Valentin Proux\nPrimary category: cs.CL (secondary: cs.LG, cs.IR)\n"
    f"Comments: {{PAGES}} pages, 3 figures. Code and pre-registered analysis plan: https://github.com/valentinproux/memoire-rl-search\n"
    f"License (suggested): CC BY 4.0\n\nAbstract ({len(res)} characters):\n{res}\n")
(out / "main.tex").write_text(s.lstrip() + "\n")
EOF
cp docs/papier/figures/fig_*.pdf "$OUT/figures/"
# 3. contrôle : le dossier compile seul, sans référence manquante ni valeur en attente
(cd "$OUT" && tectonic -X compile main.tex >/dev/null 2>&1) || { echo "ÉCHEC : le dossier arXiv ne compile pas seul"; exit 1; }
"$PY" - "$OUT/main.pdf" <<'EOF'
import sys
from pathlib import Path
from pypdf import PdfReader
r = PdfReader(sys.argv[1]); t = "".join(p.extract_text() for p in r.pages)
print(f"  {len(r.pages)} pages ; références manquantes : {'??' in t} ; valeurs en attente : {t.count('PENDING')}")
meta = Path("rendu/arxiv_metadonnees.txt"); meta.write_text(meta.read_text().replace("{PAGES}", str(len(r.pages))))
sys.exit(1 if "??" in t or "PENDING" in t else 0)
EOF
rm -f "$OUT/main.pdf"
tar -czf rendu/arxiv_papier.tar.gz -C "$OUT" .
echo "archive : rendu/arxiv_papier.tar.gz ($(du -h rendu/arxiv_papier.tar.gz | cut -f1)) ; contenu :"
tar -tzf rendu/arxiv_papier.tar.gz | sed 's/^/  /'
