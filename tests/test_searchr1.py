"""Boucle Search-R1 avec un faux modèle : ces tests n'ont besoin ni de vLLM ni de GPU."""
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class FakeOutput:
    def __init__(self, text, stop_reason):
        self.outputs = [types.SimpleNamespace(text=text, stop_reason=stop_reason, token_ids=[0])]


class FakeLLM:
    """Renvoie à la suite les sorties prévues."""
    script = []

    def __init__(self, *args, **kwargs):
        self.calls = 0

    def get_tokenizer(self):
        return types.SimpleNamespace(apply_chat_template=lambda msgs, **kwargs: msgs[0]["content"],
                                     encode=lambda t: t.split())

    def generate(self, prompts, params, use_tqdm=False):
        text, stop_reason = self.script[self.calls]
        self.calls += 1
        return [FakeOutput(text, stop_reason)]


class FakeRetriever:
    def search(self, query, k=3):
        return ["Titre\nTexte"]

    @staticmethod
    def format_searchr1(passages):
        return "Doc 1(Title: Titre) Texte\n"


def _run(script, max_turns=2, relance=False, q=None):
    fake_vllm = types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kwargs: None)
    with mock.patch.dict(sys.modules, {"vllm": fake_vllm}):
        sys.modules.pop("systems.searchr1", None)
        from systems.searchr1 import SearchR1System
        FakeLLM.script = script
        system = SearchR1System("faux", FakeRetriever(), max_turns=max_turns, relance_invalide=relance)
        return system.run([dict({"id": "q", "question": "Q?", "golds": ["R"]}, **(q or {}))])[0]


def test_search_then_answer():
    t = _run([("<search>x</search>", "</search>"), ("<answer>R</answer>", None)])
    assert t["queries"] == ["x"]
    assert t["trajectory"].endswith("<answer>R</answer>")


def test_closing_tag_without_opening_tag_ends_without_crash():
    t = _run([("oups</search>", "</search>")])
    assert t["n_search"] == 0
    assert t["trajectory"] == "oups</search>"


def test_last_generation_never_searches():
    s = ("<search>x</search>", "</search>")
    t = _run([s, s, s], max_turns=2)
    assert t["n_search"] == 2
    assert t["trajectory"].endswith("<search>x</search>")


# Relance des actions invalides (amendement du 1er décembre 2026), comme generation.py de Search-R1
from eval.metrics import MESSAGE_ACTION_INVALIDE  # noqa: E402


def test_message_identique_a_generation_py():
    officiel = ("\nMy previous action is invalid. \
If I want to search, I should put the query between <search> and </search>. \
If I want to give the final answer, I should put the answer between <answer> and </answer>. Let me try again.\n")
    assert MESSAGE_ACTION_INVALIDE == officiel


def test_relance_apres_action_invalide():
    t = _run([("=search>x</search>", "</search>"), ("<search>x</search>", "</search>"),
              ("<answer>R</answer>", None)], max_turns=2, relance=True)
    assert t["trajectory"].startswith("=search>x</search>" + MESSAGE_ACTION_INVALIDE)
    assert t["n_search"] == 1 and t["actions_invalides"] == 1
    assert t["trajectory"].endswith("<answer>R</answer>")


def test_action_invalide_consomme_un_tour():
    # max_turns = 1 : l'action invalide prend le seul tour de recherche ; la génération suivante est la dernière
    t = _run([("=search>x</search>", "</search>"), ("<search>x</search>", "</search>")], max_turns=1, relance=True)
    assert t["n_search"] == 0 and t["actions_invalides"] == 1


def test_pas_de_relance_au_dernier_tour():
    t = _run([("bla", None)], max_turns=0, relance=True)
    assert t["actions_invalides"] == 0 and t["trajectory"] == "bla"


def test_sans_relance_comportement_inchange():
    t = _run([("=search>x</search>", "</search>")], relance=False)
    assert t["trajectory"] == "=search>x</search>" and "actions_invalides" not in t


def test_reprise_a_partir_d_un_tour():
    # préfixe ayant consommé 2 tours sur max_turns = 2 : seule la dernière génération (sans recherche) a lieu
    t = _run([("<search>x</search>", "</search>")], max_turns=2, relance=True, q={"prefixe": "p", "tour0": 2})
    assert t["n_search"] == 0 and t["trajectory"] == "<search>x</search>"


def test_notation_ignore_le_message():
    from scripts.run_passk import statut
    from eval.metrics import extract_answer
    traj = "=search>x</search>" + MESSAGE_ACTION_INVALIDE
    assert extract_answer(traj) is None
    assert statut({"trajectory": traj}, 4) == "format"
    assert extract_answer(traj + "<answer>R</answer>") == "R"
