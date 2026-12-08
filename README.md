# Le renforcement élargit-il ce qu'un agent de recherche sait faire ?

Mémoire de Master 2 (Intelligence Artificielle), Université Paris Dauphine-PSL. Ce dépôt contient le code, les plans
d'analyse gelés, les analyses et les sources LaTeX du mémoire et de l'article.

**Question :** à modèle de départ identique, l'entraînement par renforcement élargit-il l'ensemble des questions
qu'un agent de recherche finit par résoudre, ou augmente-t-il seulement sa réussite au premier essai ? Les checkpoints
publics de Search-R1 sont comparés à leur propre modèle de départ (Qwen2.5-3B-Instruct, et une paire 7B), avec des
courbes pass@k appariées par question, sur HotpotQA et 2WikiMultiHopQA, dans un environnement de recherche fermé.

**Réponse :** le renforcement fiabilise sans élargir. Un essai de l'agent vaut un nombre fixe d'essais de son modèle
de départ (environ 1,5), ce qui prédit sa réussite à 32 essais ; un fine-tuning supervisé de quelques heures sur des
trajectoires réussies obtient le même gain, y compris hors distribution.

## Structure du mémoire

| Partie | Contenu |
| --- | --- |
| Étude préliminaire (chapitre 2, texte complet en annexe A) | À corpus et questions identiques, des agents Search-R1 battent des harnais fixes (RAG, ReAct, IRCoT) au premier essai ; mais agents et harnais partent de modèles différents. |
| Étude principale (chapitre 3) | Chaque agent contre son propre modèle de départ, 500 questions, 32 essais par question, plan d'analyse gelé avant les données ; réplication sur 2WikiMultiHopQA, paire 7B, fine-tuning supervisé. |

## Documents

- Mémoire complet : `docs/article/memoire.tex` (assemblé par `scripts/assemble_memoire.py`)
- Article court en anglais : `docs/papier/main.tex` ; archive arXiv : `scripts/arxiv_papier.sh`
- Plan d'analyse gelé et amendements datés : `docs/partie2/plan_analyse.md`
- Références vérifiées, avec liens : `docs/references_verifiees.md`

## Structure

```
analysis/    analyses de l'étude principale (*_partie2.py) et de l'étude préliminaire ; statistiques pass@k (passk.py)
data/        chargement des questions (HotpotQA distracteurs, 2WikiMultiHopQA, jeux FlashRAG)
retrieval/   BM25 fermé par question (étude principale), BM25 et E5 sur corpus (étude préliminaire)
systems/     boucle Search-R1 (searchr1.py), harnais fixes de l'étude préliminaire (baselines.py)
eval/        métriques (EM, F1, même normalisation que Search-R1)
prompts/     prompts (searchr1.txt = texte exact du dépôt Search-R1)
scripts/     runs, traitement après chaque session (apres_session.sh), fine-tuning LoRA (H4), assemblage du mémoire
kaggle/      métadonnées des sessions Kaggle ; notebooks/ : notebooks correspondants
docs/        mémoire, article, chapitre de l'étude principale, littérature, journal de bord
tests/       tests (python -m pytest tests/)
results/     trajectoires JSONL (non versionnées)
```

## Reproduire

Les calculs tournent sur les GPU gratuits de Kaggle (2 × T4), en 21 sessions (environ 88 h au total). Chaque notebook
clone ce dépôt ; après une session :

```bash
pip install -r requirements.txt
python -m pytest tests/
PY=python scripts/apres_session.sh <N>    # télécharge, contrôle, analyse la session N
```

Les trajectoires (environ 540 000) ne sont pas versionnées ; elles se régénèrent avec les notebooks.

## Règles du projet

- Chaque trajectoire est écrite en JSONL dans `results/` : question, système, texte complet, requêtes, documents,
  réponse, EM, F1, jetons, durée. Les analyses partent de ces fichiers, jamais de résultats gardés en mémoire.
- Résultats écrits par lots : un run coupé reprend là où il s'est arrêté.
- Graines et versions figées ; plan d'analyse gelé avant les données, puis seulement amendé par écrit et daté.
- Données, index et modèles : jamais dans git.

## Ressources

- Search-R1 : https://github.com/PeterGriffinJin/Search-R1 (Apache 2.0)
- Checkpoints : https://huggingface.co/collections/PeterJinGo/search-r1-v03
- Jeux de questions : `RUC-NLPIR/FlashRAG_datasets`, HotpotQA (distracteurs), 2WikiMultiHopQA
