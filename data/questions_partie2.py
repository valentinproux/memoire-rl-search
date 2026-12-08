"""Chargeur unique des questions de la partie 2, selon le type : ponts et comparaisons de HotpotQA, questions
« compositional » de 2WikiMultiHopQA. Les analyses l'utilisent pour traiter les deux jeux de la même façon.

    from data.questions_partie2 import charger_questions
    qs = charger_questions("compositional", n=500, seed=42)
"""
from pathlib import Path

HOTPOT = "data/raw/hotpot_distractor/validation.parquet"
WIKI2 = "data/raw/wiki2/2wikimultihopqa/dev.jsonl"


def charger_questions(type_question, n=500, seed=42, ids=None, data_hotpot=None):
    """Même contrat que data.hotpot_distractor.charger ; `data_hotpot` remplace le chemin HotpotQA par défaut."""
    if type_question == "compositional":
        from data.wiki2_distractor import charger
        return charger(WIKI2 if Path(WIKI2).exists() else None, type_question, n=n, seed=seed, ids=ids)
    from data.hotpot_distractor import charger
    chemin = data_hotpot or HOTPOT
    return charger(chemin if Path(chemin).exists() else None, type_question, n=n, seed=seed, ids=ids)
