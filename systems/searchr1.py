"""Systèmes A4 et A5 : checkpoints Search-R1, boucle de recherche avec vLLM.

Suit la boucle de search_r1/llm_agent/generation.py du dépôt Search-R1 (prompt copié de infer.py) :
- prompt = prompts/searchr1.txt passé dans le chat template ;
- génération jusqu'à </search> ou fin de séquence ;
- après chaque recherche, ajout de "\\n\\n<information>{docs}</information>\\n\\n" ;
- max_turns tours avec recherche, puis une dernière génération sans recherche. Si le modèle y
  demande encore une recherche, la trajectoire se termine sans <answer>.
Écarts connus avec generation.py : décodage glouton (choix du protocole), 512 jetons par tour au lieu
de 500, pas de troncature des résultats ni de message pour action invalide (sauf relance_invalide=True),
pas de strip() sur les docs.
Les questions sont traitées par lots : chaque tour génère pour toutes les questions encore actives.

Partie 2 (pass@k) : run_samples() tire n générations par question (temperature > 0), un retriever
« fermé » peut exposer search_in(id, requête, k) pour chercher dans les seuls paragraphes de la question,
et chaque trajectoire signale si un tour a été coupé par la limite de jetons (troncature).
"""
import re
import time
from pathlib import Path

from vllm import LLM, SamplingParams

from eval.metrics import MESSAGE_ACTION_INVALIDE

PROMPT = (Path(__file__).resolve().parent.parent / "prompts" / "searchr1.txt").read_text()
SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


class SearchR1System:
    def __init__(self, model_id: str, retriever, topk: int = 3, max_turns: int = 4,
                 max_tokens: int = 512, temperature: float = 0.0, max_model_len: int = 4096,
                 use_chat_template: bool = True, seed: int = 0, tensor_parallel: int = 1,
                 relance_invalide: bool = False):
        # tensor_parallel = 2 : un modèle 7B (15 Go en fp16) réparti sur deux T4 de 16 Go (amendement 7B)
        self.llm = LLM(model_id, dtype="float16", max_model_len=max_model_len,
                       gpu_memory_utilization=0.85, seed=seed, tensor_parallel_size=tensor_parallel)
        self.use_chat_template = use_chat_template
        self.max_tokens, self.max_model_len = max_tokens, max_model_len
        self.tok = self.llm.get_tokenizer()
        self.retriever = retriever
        self.topk = topk
        self.max_turns = max_turns
        # relance_invalide (amendement du 1er déc., reprise des actions invalides du 7B) : comme generation.py, une
        # sortie sans action valide (ni <search>…</search> ni <answer>…</answer>) avant le dernier tour reçoit le
        # message officiel et consomme un tour, au lieu de terminer la trajectoire. Désactivé par défaut : les runs
        # du plan gelé (sessions 1 à 19) ont été faits sans.
        self.relance_invalide = relance_invalide
        self.params = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                                     stop=["</search>", "</answer>"], include_stop_str_in_output=True)
        # Arrêt aussi à </answer>, comme le post-traitement officiel (generation.py coupe au premier </answer>).
        # Sans cela, l'agent it-em-ppo répète « <answer>X</answer> » jusqu'à max_tokens (42 % des trajectoires
        # au pilote v2 du 12 nov., débit divisé par 4).

    def _initial_prompt(self, question: str) -> str:
        texte = PROMPT.format(question=question)
        if not self.use_chat_template:  # modèle de base : prompt brut, à comparer au pilote
            return texte
        msgs = [{"role": "user", "content": texte}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def run(self, questions):
        """questions : liste de dicts {id, question, golds}. Renvoie une trajectoire par question."""
        t0 = time.time()
        # q["prefixe"] (option, lecture croisée H3) : début de trajectoire imposé, ajouté après le prompt et avant
        # la première génération ; il n'entre ni dans "trajectory" ni dans le décompte des jetons générés.
        # q["tour0"] (option, reprise) : tours déjà consommés par ce préfixe ; la question n'est générée qu'à partir
        # de ce tour, le dernier tour (sans recherche) restant le tour max_turns.
        states = [{"q": q, "text": self._initial_prompt(q["question"]) + q.get("prefixe", ""), "gen": "",
                   "queries": [], "docs": [], "tokens": 0, "done": False, "truncated": False}
                  for q in questions]
        for turn in range(self.max_turns + 1):
            active = [s for s in states if not s["done"] and turn >= s["q"].get("tour0", 0)]
            # Garde-fou : une trajectoire dont le contexte ne laisse plus la place d'un tour complet est arrêtée et
            # marquée, au lieu de faire rejeter tout le lot par vLLM (paragraphes longs de HotpotQA, pilote du 12 nov.).
            for s in active:
                if len(self.tok.encode(s["text"])) + self.max_tokens > self.max_model_len:
                    s["done"], s["context_exceeded"], s["truncated"] = True, True, True
            active = [s for s in active if not s["done"]]
            if not active:
                if all(s["done"] for s in states):
                    break
                continue  # reprises dont le tour de départ n'est pas encore atteint
            outs = self.llm.generate([s["text"] for s in active], self.params, use_tqdm=False)
            for s, o in zip(active, outs):
                out = o.outputs[0]
                s["text"] += out.text
                s["gen"] += out.text
                s["tokens"] += len(out.token_ids)
                s["truncated"] |= getattr(out, "finish_reason", None) == "length"
                ended_on_search = out.stop_reason == "</search>"
                # Sans <search> ouvrant, pas de requête : fin de la trajectoire sans faire planter le lot.
                matches = SEARCH_RE.findall(out.text)
                if not ended_on_search or turn == self.max_turns or not matches:
                    valide = (ended_on_search and matches) or ANSWER_RE.search(out.text)
                    if self.relance_invalide and not valide and turn < self.max_turns:
                        s["text"] += MESSAGE_ACTION_INVALIDE
                        s["gen"] += MESSAGE_ACTION_INVALIDE
                        s["invalides"] = s.get("invalides", 0) + 1
                        continue
                    s["done"] = True
                    continue
                query = matches[-1].strip()
                if hasattr(self.retriever, "search_in"):  # recherche fermée, propre à la question
                    passages = self.retriever.search_in(s["q"]["id"], query, k=self.topk)
                else:
                    passages = self.retriever.search(query, k=self.topk)
                info = self.retriever.format_searchr1(passages)
                s["queries"].append(query)
                s["docs"].append(passages)
                block = f"\n\n<information>{info}</information>\n\n"
                s["text"] += block
                s["gen"] += block
        elapsed = time.time() - t0
        return [{
            "id": s["q"]["id"], "question": s["q"]["question"], "golds": s["q"]["golds"],
            "trajectory": s["gen"], "queries": s["queries"], "docs": s["docs"],
            "n_search": len(s["queries"]), "gen_tokens": s["tokens"],
            "batch_seconds": elapsed, "truncated": s["truncated"], "sample": s["q"].get("sample", 0),
            "context_exceeded": s.get("context_exceeded", False),
            **({"actions_invalides": s.get("invalides", 0)} if self.relance_invalide else {}),
        } for s in states]

    def run_samples(self, questions, n):
        """n générations indépendantes par question (pass@k). Chaque copie garde l'id de sa question ;
        le champ "sample" les distingue. L'aléa vient de temperature > 0 et de la graine de vLLM."""
        copies = [dict(q, sample=j) for q in questions for j in range(n)]
        return self.run(copies)
