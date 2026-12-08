# Journal brut du travail avec les IA

Notes prises au jour le jour. La version mise en forme, à rendre, est `carnet_de_bord.tex` (PDF : `carnet_de_bord.pdf`).

Tenu au fil de l'eau par Claude Code, à la demande de l'étudiant, qui lui a aussi demandé de remplir les rubriques personnelles
le 3 novembre. Il ne contient que ce qui s'est réellement passé, d'après les échanges et les fichiers. À relire par l'étudiant avant
le rendu.

## Journal

### 3 novembre 2026

**Étapes 1 et 2 (préparer).** Projet Claude « memoire-rl-search » déjà ouvert, avec la description du mémoire.
Connecteur OpenAlex : absent au début de la journée, utilisé à partir de la reprise de l'étape 5 ci-dessous.

**Étape 5, première passe (hors OpenAlex).** Revue de littérature faite avec Claude Code sur le sujet du mémoire
(agents de recherche entraînés par RL contre harnais fixes). Résultat : 91 articles classés en 9 thèmes, avec
volet, priorité et rôle dans le mémoire (`docs/litterature/`).
- Sources essayées et bloquées : API arXiv, Semantic Scholar, Crossref, Hugging Face API depuis le shell (erreur 403 du
  proxy ou nom d'hôte introuvable) ; WebFetch refusait `export.arxiv.org`.
- Contournement : recherche par thème sur Hugging Face Papers (index arXiv), puis requête de l'API arXiv depuis le
  navigateur intégré, après autorisation de l'étudiant.
- Vérification : titre, premier auteur et date de chacune des 91 entrées comparés à l'API arXiv par empreinte, zéro écart.
- Limite reconnue : la trame demande des références vérifiées dans OpenAlex, ce qui n'a pas été fait. Aucun article n'a
  été lu en entier ; les rôles sont des propositions tirées du titre et du résumé.
- Gardé tel quel par l'étudiant : le corpus de 91 articles et ses thèmes. Refait par l'étudiant : rien à ce stade.

**Travail annexe sur git.** L'étudiant a demandé que les commits soient à son nom, sans mention de Claude. Historique
local réécrit (filter-branch), sauvegarde par bundle, règle ajoutée dans `CLAUDE.md`. Le push a dû être lancé par
l'étudiant lui-même (GitHub inaccessible depuis l'environnement de Claude). Incident : un commit contenant encore la
mention est apparu pendant la réécriture, créé par une autre session ouverte sur le dépôt.

**Étape 5 (reprise) : vérification et complément par OpenAlex et Consensus.**
Le premier corpus venait de Hugging Face Papers et de l'API arXiv, sans équation OpenAlex. Je l'ai repris avec la
méthode de la trame.
- Vérification des 91 références avec `resolve_references` (4 lots de 23 au plus) : 91 correspondances exactes par DOI,
  aucune incertaine, aucune rétractée. 29 ont une version publiée en conférence ou revue (DOI ajoutés à `corpus.csv`).
  Un titre a changé : RAG-Gym, publié dans Nature Communications sous un autre titre.
- Équation OpenAlex en trois blocs (objet, mesure, population), trois versions. Version 1 : 1 036 résultats, précision
  7/20 (bruit : réseaux 6G, médecine). Version 2 : 336 résultats, précision inchangée (35 %) malgré un bloc « tâche »
  ajouté, car de nouveaux bruits sont apparus (VQA multimodale, télédétection). Version 3 avec exclusions : 103 résultats,
  environ 15/20 (75 %). Chaque version est dans `docs/litterature/journal_requetes_openalex.md`.
- Consensus, question en version fermée : 10 articles, tous favorables à l'entraînement par RL. Pas de Consensus Meter
  fourni par l'outil. J'y vois un biais de publication, que je garde pour la discussion.
- Boule de neige depuis Search-R1 : seulement 14 citations dans OpenAlex (Consensus en compte plus de 1 600), donc peu
  utile. Cause probable : OpenAlex rattache mal les citations aux notices arXiv.
- Résultat : 23 candidats absents du corpus (dont SEM, directement lié à H3) et 9 exclus avec motif E1 ou E2, dans
  `candidats_openalex_consensus.csv`. Tri fondé sur les titres et résumés seulement.
- Pas encore fait : trier les 83 résultats restants de l'équation 3, tester le rappel sur les cinq articles témoins,
  lire les résumés des cas « Doute ».
- Piège repéré : SEM n'existe dans OpenAlex que sous la forme d'une copie Zenodo douteuse (revue sans lien, auteurs
  incohérents). J'ai retrouvé la vraie notice arXiv par recherche web avant de la retenir.

**Étape 6 : cadre théorique, modèle, hypothèses (première version).**
- Cadre proposé : économie de l'information (Stigler 1961, Simon 1955), références vérifiées dans OpenAlex. Point faible
  relevé : les articles du corpus ne mobilisent pas ces théories (la trame demande qu'elle le soit). À valider avec
  l'enseignante.
- Modèle à quatre variables (mode de décision, précision, familiarité du jeu, nombre de recherches), trois hypothèses
  « une flèche, une hypothèse » (HA1 effet, HA2 modération, HA3 mécanisme). Les hypothèses H3 (pénalité) et H4
  (retriever) du mémoire sont renvoyées en perspectives, car la mini-expérience ne peut pas les tester.

**Étapes 7 et 8 : préparer le terrain.**
- Systèmes A0 à A3 écrits (`systems/baselines.py`) avec leurs prompts, 9 tests sans GPU réussis. Pas encore exécutés
  sur Kaggle : aucun résultat de modèle réel à ce stade.
- Les fichiers de couverture déjà mesurés ont changé le plan. Part des questions dont la réponse est dans le top 3 :
  avec BM25 sur 100 k passages, HotpotQA 7 % et Bamboogle 3 % ; avec E5 sur 1 M passages, NQ 25 %, TriviaQA 44 %,
  HotpotQA 17 %, Bamboogle 10 %. J'ai donc remplacé HotpotQA/Bamboogle par NQ (vu) / TriviaQA (non vu), avec E5 sur 1 M
  (`configs/mini_experience.yaml`). Je garde ce choix comme décision de méthode à justifier dans l'article.

**Étape 12 (avance) : premier jet LaTeX.**
- `docs/article/main.tex`, `refs.bib`, `main.pdf` : 10 pages, introduction, revue, cadre, modèle (TikZ), hypothèses,
  méthode, limites écrites. Résultats, discussion (sauf limites), résumé et conclusion restent à écrire après les runs
  (champs rouges « À remplir »). Bibliographie : 35 références, toutes vérifiées dans OpenAlex. Le gabarit du cours
  (`main.tex` du .zip) n'est pas encore là : le préambule est provisoire.

**Étapes 7 et 8 (suite) : préparation du run Kaggle. Aucun système n'a encore tourné.**
- Tests : 22 réussis dans un venv hors du dépôt (20 existants, 2 ajoutés pour le tirage des questions).
- A5 : `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-grpo-v0.3`, trouvé dans la collection Search-R1-v0.3 de Hugging
  Face. Il existe aussi une variante `-it-em-` : à ne pas confondre.
- Écart repéré, non tranché : d'après leur `config.json`, A4 et A5 partent de `Qwen/Qwen2.5-3B` alors que A0 à A3 utilisent
  `Qwen/Qwen2.5-3B-Instruct`. La comparaison ne change donc pas seulement le harnais. Décision : garder cette
  configuration, sur recommandation de Claude et sans objection de l'étudiant, et le signaler comme limite dans l'article.
- Tirage de mise au point : la graine 7 seule reprenait 3 questions d'évaluation sur NQ et 2 sur TriviaQA (sur 110 tirées).
  Ces questions sont maintenant exclues ; vérifié sur les vrais jeux, 0 recouvrement sur les 10 questions de chaque jeu.
  TriviaQA a été chargé pour la première fois à cette occasion.
- Git : le worktree `.litterature-wt` pointe vers un chemin de VM absent du Mac, et ses verrous sont ouverts par une VM
  active. Les fichiers de littérature ont été commités sans passer par ce worktree. Son retrait attend la réponse de
  l'étudiant.

**Lecture de la trame et contrôle de ce qui manque (après-midi).** Trame lue en entier. Écarts trouvés : carnet incomplet
(tableau des outils limité à 3 lignes), fiche données absente, Open Knowledge Maps non fait, type de revue non choisi
explicitement, tri de l'équation non fait, rappel sur les témoins non testé.

**Étape 5.2 : fin de la vérification.**
- Bibliographie : 35 références sur 35 exactes dans OpenAlex. Mais 9 citaient le préprint alors qu'une version publiée existe,
  et DeepSeek-R1 a changé de titre dans Nature. Corrigées. Pour Moskvoretskii et al., le deuxième auteur diffère entre arXiv
  (Lysyuk) et OpenAlex (Marina) : j'ai repris OpenAlex, à contrôler sur le PDF.
- Équation 3 : 103 résultats le matin, 116 l'après-midi. L'équation exacte n'avait pas été gardée, seulement sa description :
  je ne peux pas dire si l'écart vient de ma réécriture ou de la base. L'OQL est maintenant noté.
- Rappel : 1 témoin sur 5. Trois témoins sont des harnais fixes, que le bloc RL exclut par construction. R1-Searcher manque
  parce que son résumé n'emploie pas les mots de l'équation.
- Tri des 116 titres par Claude : 4 inclus proposés, 58 doutes, 38 exclus, 11 déjà candidats, 5 déjà au corpus. Non relu par
  l'étudiant à ce jour : ce tri reste une proposition.
- Une requête sémantique a trouvé ce que l'équation avait manqué, dont Zhao et al. (2026), une étude contrôlée des méthodes
  d'entraînement. Elle m'oblige à préciser la lacune de l'article : la comparaison contrôlée existe entre méthodes de RL, pas
  à notre connaissance entre RL et harnais fixes. La formulation reste prudente : résumés lus, textes non lus.
- Zhao et al. signalent aussi un défaut de couverture du corpus Wikipédia 2018, celui de notre expérience.

**Article.** Ajout d'une section sur la démarche de la revue, de 6 références et de la précision sur les modèles de A4 et A5.
Non recompilé sur le moment : Claude a affirmé qu'il n'y avait pas de LaTeX sur cette machine, ce qui était faux (`tectonic` était
installé, découvert plus tard).

**Étape 7 : run Kaggle.** Essai A1 réussi du premier coup (version 1 du kernel, NQ, 10 questions, graine 7, E5 sur 1m) :
10 réponses `answer` sur 10, 0 anomalie, code 0, 297 s. E5 sur le second T4 ne gêne pas vLLM (14,41 Gio libres sur 14,56 au
démarrage). EM 0,20 sur 10 questions de mise au point : ne vaut pas comme résultat. Trajectoires lues : le modèle répond parfois
à côté de la réponse attendue. Exemple : « Group 17, Period 5 » pour l'iode, contre « heaviest of the stable halogens » attendu.
Une question de NQ peut donc être difficile à noter en EM. Mode `dev` lancé ensuite (A0 à A3).

**Étape 7 : mise au point de A0 à A3 (version 2 du kernel, 10 questions par jeu, graine 7, aucune question d'évaluation).**
Run terminé, 8 fichiers, code 0 partout. La lecture des trajectoires a montré des défauts que le statut ne montrait pas :
- **A3 n'était pas IRCoT.** 20 questions sur 20 avec une seule recherche : le modèle écrivait tout son raisonnement d'un bloc et le
  code gardait le bloc entier dès qu'il contenait « the answer is ». A3 revenait donc à A1 avec un raisonnement. Bug du code écrit par Claude,
  que les tests n'avaient pas vu : le faux modèle des tests n'écrivait jamais toute sa chaîne d'un coup. Un ancien test figeait même ce
  comportement ; il a été changé. Corrigé : une seule phrase par étape, test ajouté.
- **A3 s'abstenait** (« Not provided in the given documents ») et ce texte comptait comme une réponse. Prompt modifié : si les
  documents n'aident pas, utiliser ses connaissances, comme le prompt de A1.
- **A2 répétait ses requêtes** et finissait sans réponse sur 7 questions sur 20, plus 1 anomalie. Prompt modifié : ne jamais répéter
  une requête, et répondre au mieux si les passages n'aident pas. L'anomalie : le modèle n'a rien généré après une observation.
Ces deux changements de prompt améliorent les harnais fixes : c'est voulu, pour ne pas comparer le RL à un harnais mal réglé. Ils
sont faits avant toute question d'évaluation. Les EM de ce run (10 questions) ne valent pas comme résultat et n'ont pas guidé ces
choix. Trajectoires gardées dans `results/dev/prompts_v1/`. Nouveau run de contrôle : [à faire].

**Étape 6 : reprise du cadre, du modèle et des hypothèses.** Demandée par l'étudiant après lecture de la trame.
- La trame demande si la théorie est mobilisée dans les articles retenus. Stigler et Simon ne l'étaient pas : point faible déjà noté.
- Recherche en texte intégral dans OpenAlex : « information foraging » avec agents de recherche, 58 résultats. PDF contrôlés : dans 4 sur
  5, le terme n'apparaît que dans une même référence, InForage (Qian et Liu, 2025). C'est lui qui mobilise vraiment la théorie : lu dans
  son texte. Sans ce contrôle, on pouvait croire à un usage répandu.
- Décision : cadre du fourragement de l'information (Pirolli et Card, 1999), avec Stigler pour la logique du coût. Simon est retiré :
  la trame conseille une théorie, deux au plus, et rien dans les textes contrôlés ne le mobilisait. Pirolli et Card n'est pas en accès
  libre : présenté d'après InForage, ce que l'article dit clairement.
- Modèle : cinq variables au lieu de quatre. HA3 mêlait deux flèches, contre la règle « une flèche, une hypothèse » : elle devient HA3a
  (mode et nombre de recherches) et HA3b (modération par la connaissance préalable).
- Règles de décision écrites avant tout run complet, avec correction de Holm (ajoutée car HA1 compte 6 comparaisons).
- `refs.bib` : 46 références. Les 6 ajouts sont vérifiés dans OpenAlex.
- Article compilé : 13 pages. Le code d'analyse de ces tests (Holm, écart d'écarts) reste à écrire.

### 9 novembre 2026

**Premier rendu complet de l'article, sur données fictives.** Demandé par l'étudiant : « un premier rendu, même si la
donnée est fausse, mais en suivant la forme du PDF » (la trame), avec « le schéma complet ».
- Données fictives : `analysis/donnees_fictives.py`, graine 2026, 1 200 lignes au format exact de `run_volet_a.py`, chacune
  marquée `"fictif": true`, écrites dans `results/fictif/`. Usage autorisé par la trame (7.6 : tester le programme).
- Analyse : `analysis/analyse_mini.py` applique les règles de décision du tableau 3 (McNemar + Holm, bootstrap) et écrit
  tableaux, valeurs citées et figures dans `docs/article/genere/`. Sur ces données : HA1 et HA2 non soutenues, HA3a et
  HA3b soutenues. Paramètres non réglés pour obtenir un verdict.
- Constat : j'avais donné à A4 9 points d'avance sur A1 pour NQ ; l'échantillon de 100 questions n'en montre que 7, et
  aucune paire n'est significative après Holm. La puissance de l'expérience est faible.
- Article : modèle conceptuel complet (H3 et H4 du mémoire en pointillé), schéma du protocole, résultats, discussion en
  cinq mouvements, résumé et conclusion. Filigrane, encadrés et exposant « fictif » activés automatiquement par le marqueur.
- Compilation avec `tectonic` : deux erreurs corrigées (style TikZ `out`, `\text` sans `amsmath`). 16 pages relues en image.
- Tests : `tests/test_analyse.py` ajouté ; 19 tests réussis dans un venv temporaire (les tests qui demandent `datasets`
  et `bm25s` n'ont pas été lancés ce jour-là).
- Pas de cours ni de gabarit : la mention « à valider avec l'enseignante » devient « avec la direction du mémoire ».
- Carnet de bord mis en forme en LaTeX (`carnet_de_bord.tex`), avec un registre des décisions justifiées ; ce journal
  devient une annexe.

**Deuxième passe du 9 novembre : conformité à la trame.** Demandée par l'étudiant : « relance tout, on continue d'améliorer
l'article […], recheck si on suit bien la trame ».
- Pages du site lues (introduction en entonnoir, abstract en 5 mouvements, types de revue). Écarts trouvés : introduction
  terminée par le plan (doit finir sur la contribution) ; résumé en rubriques sans chiffres (doit être un paragraphe de ~200 mots,
  chiffré, sans citation) ; sous-section « coût » en catalogue d'auteurs. Les trois réécrits. Abstract anglais ajouté.
- Bibliographie vérifiée d'un seul tenant (`resolve_references`, 46 entrées) : 43 exactes par titre ; 3 non trouvées par le
  titre (dont R1-Searcher apparié à tort à R1-Searcher++), exactes par DOI arXiv. 6 entrées passées à leur version publiée.
- Analyse de puissance par simulation (`analysis/puissance.py`) : 200 questions + Holm, écart réel de 10 points détecté
  dans 54 % des cas ; 500 questions par jeu, 96 %. Ajoutée à la méthode et aux limites.
- Annexes de l'article : méthode de la recherche documentaire (journal + OQL), consignes des systèmes, fiche données.
- Fichiers de littérature récupérés de la branche `litterature-corpus` dans `docs/litterature/`.
- `scripts/rendu.sh` relance tout et produit `rendu/PROUX_Valentin_{preprojet.pdf,source.zip,carnet.pdf}`. Le zip a été
  compilé seul dans un dossier vide : il ne lui manque rien.
- Carnet : tableau de conformité à la trame, décisions D17 à D19, chronologie, demandes de l'étudiant citées. L'étudiant
  avait autorisé Claude à inventer ; Claude n'a rien inventé de factuel et l'a écrit.

**Run d'évaluation et article sur les vrais résultats (9 novembre, fin de matinée).**
- Contrôle de A2/A3 déjà fait (kernel v3, commit fcef699) : A2 20/20 réponses sans requête répétée ; A3 3,4 recherches par
  question mais 3 abstentions sur 20. Prompt de A3 gelé (D20). Notebook passé en mode `complet`, kernel v4 lancé à 9 h 18.
- Kernel v4 terminé à 10 h 39 : 1 200 trajectoires, 12 runs à code 0, aucune erreur, mêmes questions pour les 6 systèmes,
  4 324 s de GPU. Trajectoires lues : format Search-R1 correct pour A4 ; anomalies de A2 = vrais ratés de format.
- Verdicts du programme commité avant le run : HA1 soutenue (6/6, écarts de 10 à 17 points, p Holm < 0,001) ; HA2 non
  soutenue (12,8 points sur NQ, 14,3 sur TriviaQA) ; HA3a soutenue (+0,92 recherche) ; HA3b soutenue (+0,74 sur 44 questions).
- Constat non prévu : sur NQ, les trois harnais font moins bien que le modèle seul. Analyse exploratoire (D22) : sur les 44
  questions « connues », les harnais en perdent 18 à 24 après recherche, les agents 6 et 10. Exemples vérifiés dans les passages.
- Résumé, résultats, discussion et conclusion réécrits ; relecture « rapporteur » avec le prompt de la trame : 6 corrections.

**Analyses approfondies (9 novembre, après-midi).** Demandées par l'étudiant (« article pas assez consistant, plus de schémas,
analyse poussée »). `analysis/analyse_approfondie.py`, exploratoire, sur les 1 200 trajectoires :
- Trouver ou lire : réponse présente dans les passages pour 38 % des trajectoires des harnais et 42 % de celles des agents ;
  EM si présente 50 % contre 69 % ; EM si absente 6 % contre 12 %.
- Décomposition contrefactuelle de l'écart (13,6 points [9,2 ; 18,2]) : trouver 2,1 [0,9 ; 3,4], lire 8,0 [4,9 ; 11,4],
  répondre sans appui 3,5 [0,7 ; 6,4]. Bootstrap sur les questions.
- Requêtes : la 1re requête trouve la réponse pour 31 à 37 % des questions selon le système ; A5 recopie la question à 90 %,
  A4 à 70 % ; requête répétée pour 29 % (A4) et 26 % (A5) des questions. Jetons : environ 150 à 166 pour les systèmes itératifs.
- Gains / pertes face à A0, typologie automatique des erreurs, matrice des 15 comparaisons (Bonferroni), arbre TikZ.

**Analyses avancées (9 novembre, fin d'après-midi).** `analysis/analyse_avancee.py`, exploratoire :
- Régression logistique (1 000 trajectoires, SE groupées par question) : RL OR 2,62 [1,44 ; 4,78] ; réponse dans les passages
  OR 12,96 ; RL × réponse dans les passages OR 1,03 (p = 0,94) ; connue OR 5,61 ; TriviaQA OR 3,90. Interprétation « lisent
  mieux » corrigée en « répondent mieux à information égale ».
- Gain marginal des recherches : 1re ≈ 31 à 37 % ; 2e +1 à +3 points (A4 +10) ; 3e et 4e 0 à 1,5. IRCoT fait ≥ 3 recherches
  sur 80 % des questions, A4 sur 66 %.
- Sensibilité HA1 : souple +12,5 [8,1 ; 17,2], 6/6 ; F1 +15,5 [11,3 ; 19,9]. Odds ratios McNemar 3,8 à 6,0.
- Par jeu : trouver 1,2 (NQ) et 2,7 (TQA) points ; lire 6,5 et 9,7 ; sans appui 5,1 et 2,0.
- Complémentarité : aucun système ne répond juste à 52 % des questions ; Jaccard A4/A5 0,69, harnais 0,48 en moyenne.
- Schéma TikZ de la boucle d'entraînement de Search-R1 ajouté à la méthode.

**Formalisation (9 novembre, soir).** Sur proposition de Claude, décidée par l'étudiant : récompense de Search-R1 (r = EM) et
récompense avec coût (r = EM − c · n_rech) dans le cadre théorique, avec lecture en clair ; annexe D sur le gradient de
politique, l'avantage, PPO, GRPO, la pénalité KL et le masquage des passages ; une phrase dans l'état de l'art.

### 11 et 12 novembre 2026

**Réorientation du mémoire.** L'étudiant a apporté une piste rédigée ailleurs : le renforcement élargit-il ce qu'un agent
sait faire (pass@k), ou le fiabilise-t-il seulement ? Vérification de chaque référence (arXiv, NeurIPS, Hugging Face) :
deux introuvables (« RLVR Sharpens the Pencil », Baseten) retirées, Fireworks corrigé (étude Genspark d'octobre 2025,
plateforme en preview), nuances ajoutées (Zhai et al. entraînent leur agent sur 200 questions ; Yang trouve des
croisements certifiés à 1,5B). Variantes Instruct de Search-R1 vérifiées. Décision de l'étudiant (12 novembre) : la
partie 2 devient le cœur du mémoire, l'article rendu en devient la partie 1.
- Étape 1 (sans GPU) : `analysis/passk.py` (12 tests), environnement fermé HotpotQA, boucle à n tirages, note vérifiée,
  plan v0. Découvertes : 447 réponses oui/non à exclure ; deux paragraphes utiles ramenés par la question seule dans
  45 % des cas seulement ; risque de plafond de pass@n.
- Pilote Kaggle lancé le 12 novembre (version 1 de `memoire-partie2-pilote`).
- **Pilote v1 (kernel v1, 12 novembre, 15 h 21 à 16 h 19) : en erreur.** Trois runs sur six plantent : contexte de
  4 096 jetons dépassé (paragraphes HotpotQA longs ; un seul dépassement fait rejeter tout le lot par vLLM). Un
  quatrième finit ses 1 600 trajectoires mais plante à la relecture : `splitlines()` coupe sur U+2028, présent dans
  certains passages. Les deux bugs venaient du code écrit par Claude ; corrigés partout (y compris dans les scripts de la
  partie 1), avec un test chacun. Résultats indicatifs des runs complets : paire base, agent 0,617 contre 0,154 à k = 1,
  mais 0,740 contre 0,760 à k = 32 (fiabilisation sans élargissement, comme Yue et al.) ; 24 % des questions hors de
  portée du modèle de départ (pas de plafond) ; agent Instruct GRPO tronqué à 28,5 % avec 512 jetons par tour ; modèle
  de base au bon format 61 % du temps avec gabarit de chat ; débit environ 2 trajectoires par seconde et par T4.
  Pilote v2 : 1 024 jetons par tour, contexte de 8 192, les six runs avec les mêmes réglages.
- Recherche documentaire de la partie 2 (12 novembre) : équation OpenAlex P1 (302 résultats, environ 55 % de précision),
  P2 agents en deux versions (642 puis 138, précision faible : littérature mince), boule de neige sur Zhai et al. et
  Yue et al., deux questions Consensus, index arXiv. Corpus de 43 articles, tous vérifiés (42 exacts, 1 incertain).
  Pas de recoupement : Zhu et al. (2611.06483, Pass@(K,T) sur des agents) ne touche ni la recherche documentaire ni
  Search-R1. Biais de publication : presque tous les « oui » proposent une nouvelle méthode. Conséquences : sous-ensemble
  difficile présélectionné sur des tirages indépendants (le test montre qu'une réutilisation fabrique un élargissement),
  T comme variable, bras harnais optionnel, prédictions écrites avant le run.

## Les outils utilisés

| Étape | Outil | Ce que l'outil a fait | Ce que j'ai gardé, refait ou vérifié |
| --- | --- | --- | --- |
| 5 | Claude Code, Hugging Face Papers, API arXiv | recherche, tri, corpus de 91 articles | Corpus gardé tel quel après recoupement automatique avec l'API arXiv (0 écart). Aucun article lu en entier : les rôles dans le mémoire sont des propositions à confirmer |
| 5 | OpenAlex (équations, `resolve_references`, `list_citations`) | vérification des 91 références, trois équations, candidats | Résultats gardés. Équation 1 abandonnée après mesure de sa précision (35 %). Tri des 83 résultats restants et test sur les articles témoins non faits |
| 3 | Consensus | test de la question en version fermée, 10 articles | Résultats comparés au corpus (4 absents). Pas de Consensus Meter fourni par l'outil, donc pas de répartition à reporter |
| 3 | Open Knowledge Maps | non utilisé | Étape de la trame non faite à ce jour |
| 5.2 | OpenAlex via Claude Code | vérification de `refs.bib`, liste de l'équation 3, tri proposé | Références corrigées vers les versions publiées. Tri : proposition de Claude, non relue par l'étudiant à ce jour |
| 6 | Claude Code, OpenAlex, PDF d'articles | cadre théorique, modèle, hypothèses, schémas TikZ | Première version (Stigler, Simon) refaite après vérification dans les textes : Simon retiré, fourragement de l'information ajouté. L'étudiant a demandé cette étape et n'a pas réécrit le texte. Cadre pas encore soumis à l'enseignante. NotebookLM non utilisé |
| 7 | Claude Code, Kaggle (GPU T4) | systèmes A0 à A3, script de run, notebook | Trame prévue avec Colab : Kaggle choisi pour le GPU. Bug de A3 trouvé à la lecture des trajectoires. L'étudiant a fixé le protocole et validé les lancements ; le code n'a pas été refait à la main |
| 12 | Claude Code | premier jet LaTeX, modèle TikZ | Gabarit du cours absent, préambule provisoire. Compilé avec `tectonic`, pages relues en image par Claude. Pas encore importé dans Overleaf |

## Mes difficultés

- Aucune API bibliographique joignable depuis l'environnement de Claude, sauf arXiv via le navigateur : plusieurs
  échecs avant de trouver ce contournement.
- La première sélection d'articles venait de Claude, pas d'une équation OpenAlex ; reprise avec trois équations, dont la
  première avait 35 % de précision.
- L'outil Consensus ne donne pas le Consensus Meter attendu par la trame.
- OpenAlex compte très peu de citations pour les préprints arXiv récents : la boule de neige y est peu fiable.
- Limite de 30 requêtes par seconde chez OpenAlex : trois lots lancés ensemble ont été refusés, relancés un par un.
- Un commit contenant encore la mention de Claude est apparu pendant la réécriture de l'historique (autre session
  ouverte) : il a fallu adapter le script de push.
- Gabarit LaTeX : il n'y a pas de cours, c'est mon sujet de mémoire. La trame sert de référence ; le préambule de l'article est le mien (précisé le 9 novembre).

- La bibliographie vérifiée (35 sur 35 exactes) citait quand même 9 préprints à la place des versions publiées : « la référence
  existe » ne veut pas dire « c'est la bonne version ». Résolu.
- L'équation exacte du matin n'avait pas été conservée : impossible d'expliquer l'écart entre 103 et 116. Non résolu.
- Sans filtre, le tirage de mise au point (graine 7) reprenait 3 questions d'évaluation sur NQ et 2 sur TriviaQA. Résolu.
- Le worktree de la littérature pointait vers une machine virtuelle : commit par un index temporaire, puis retrait avec
  l'accord de l'étudiant.

## Mon rapport d'étonnement

Écarts réels entre l'attendu et l'observé (à confirmer ou corriger par moi) :
- Une équation large paraissait suffisante ; mesurée sur 20 résultats au hasard, elle n'avait que 35 % de précision.
- OpenAlex ne compte que 14 citations pour Search-R1, alors que Consensus en compte plus de 1 600 : les chiffres de
  citation dépendent de l'outil.
- Observé : une équation précise à environ 75 % ne retrouve qu'un témoin sur cinq, et une requête en langage naturel a trouvé
  une étude qu'elle avait manquée. L'attendu : le journal l'avait « retenue » au vu de sa précision.
- Attendu : la consigne supposait qu'une autre graine donnerait d'autres questions (« graine 7, PAS les 100 questions d'évaluation »).
  Observé : 3 questions sur 110 en commun pour NQ, 2 pour TriviaQA.
- Attendu : les tests sans GPU, tous réussis, laissaient penser que A3 fonctionnait. Observé : A3 ne faisait qu'une recherche par
  question, sans aucune erreur ; seule la lecture des trajectoires l'a montré.
- Observé : le résumé de Wu et al. parle d'« un modèle » pour les 27,7 % ; le texte précise qu'il s'agit de Search-R1, un de nos
  systèmes. Lire le texte change ce qu'on peut affirmer.
- Un article utile (SEM) n'existe dans OpenAlex que sous une copie douteuse : une référence trouvée par un outil doit
  être recoupée avec la source.

## Ce que j'aimerais approfondir

- Lire les 58 « doutes » du tri de l'équation 3, puis améliorer son rappel.
- Lire en entier les articles « essentiels » du corpus (statut « non lu » partout aujourd'hui).
- Comprendre pourquoi les articles de méthode ne publient presque que des gains (biais de publication) et comment
  l'expérience du mémoire peut le contourner.

## Annexes à joindre

- Carnet des requêtes : `docs/litterature/journal_requetes_openalex.md` et `journal_requetes_complement.md`.
- Fiche données : `docs/article/fiche_donnees.md`.

## 12 novembre 2026 (soir) : pilote v2

Kernel v2 terminé (COMPLETE, journaux lus) : 6 runs × 1 600 trajectoires, 50 questions de pont (graine 7, hors évaluation),
n = 32, T = 4, température 0,7. Seule « erreur » des journaux : avertissement FlashAttention 2 non disponible sur T4 (sans effet).
- EM par trajectoire : Instruct 0,358 ; it-em-grpo 0,371 ; it-em-ppo 0,431 ; Qwen2.5-3B 0,139 (chat) / 0,200 (brut) ; em-ppo 0,611.
- Format correct du modèle de base : 62 % avec gabarit de chat, 77 % en prompt brut.
- Défaut trouvé : it-em-ppo continue après sa réponse et répète « <answer>X</answer> » jusqu'à 1 024 jetons
  (42 % des trajectoires, 0,24 trajectoire/s contre 1,3 à 1,8 pour les autres). Correction : arrêt aussi à `</answer>`,
  comme le post-traitement officiel de Search-R1. Rescoré hors ligne au premier `</answer>` : conclusions indicatives inchangées.
- Indicatif (50 questions, aucune conclusion) : paires Instruct, D(1) ≈ +0,03 à +0,05, D(32) ≈ −0,04 ; frontière 40 contre 42.
  Paire de base : D(1) +0,47, D(32) +0,02. Questions hors de portée du modèle Instruct : 16 %.

## 13 novembre 2026 : sessions 1 et 2 de l'étude principale (partie 2)

Session 1 (ponts) et session 2 (comparaisons) terminées dans la nuit (COMPLETE, journaux lus, aucune erreur hors
l'avertissement FlashAttention 2) : 4 × 24 000 trajectoires, 500 questions complètes par run. Durées : Instruct
environ 1 h 15 par moitié (1,8 traj./s), GRPO 5 h 50 (0,8), PPO 7 h à 8 h (0,6).
- Confirmatoire (plan gelé, sans modification) : ponts, H1 soutenue (PPO +0,065, GRPO +0,038 à k = 1), H2
  « fiabilisation seule » pour les deux paires (D(32) +0,010 et +0,008, Holm p = 1 ; frontière 351 et 350 contre 346).
  Comparaisons : pas de gain au premier essai, frontière inchangée.
- Erreur de code trouvée : le statut « budget épuisé » se déclenchait sur n'importe quel `<search>` de la trajectoire.
  Corrigé (seule une recherche demandée après le dernier bloc de passages compte) ; l'EM n'en dépend pas.
- Exploratoire (`analysis/exploratoire_partie2.py`, tirages séparés 0-15 / 16-31) : gain en U inversé selon la
  difficulté ; pertes sur les questions faciles dues aux sorties sans réponse (GRPO : format ; PPO : budget T = 4).
  Questions jamais résolues par le départ sur 0-15 : 85 % le restent sur 16-31 pour le départ, 70 % pour PPO.
- Vérifié pour H3 : les passages recalculés depuis les requêtes sont identiques à ceux de la trajectoire dans 99,4 %
  des cas ; les écarts viennent de faux blocs `<information>` écrits par le modèle lui-même.
- Session 5 (lecture croisée) lancée le 13 au matin ; session 3 en attente (quota).

## 13 novembre 2026 (après-midi) : sessions 5 et 6 (H3), qualité de recherche

- Session 5 (lecture croisée prévue, 7 cases, environ 23 000 lectures, COMPLETE, journaux propres) : H3 non soutenue
  par la règle prévue, mais le protocole mesure la propension à chercher encore : sans son raisonnement, PPO lecteur ne
  répond que dans 3 à 5 % des cas (GRPO 45 à 63 %, départ 82 à 96 %). Avec le départ comme lecteur, les plans des
  agents valent 8 à 9 points de plus.
- Amendement déclaré (plan, section dédiée) : variante « réponse forcée », session 6 (COMPLETE, environ 10 000
  lectures complétées, 1 h). Lecture +0,048 et +0,049 (IC au-dessus de 0), recherche +0,077 et +0,061.
- Sans GPU (`analysis/recherche_partie2.py`) : les agents trouvent les deux paragraphes utiles dans 54 % des
  trajectoires de pont, le départ dans 32 %. Décomposition exacte : tout le gain d'EM naturel vient de « trouver »
  (+0,064) ; « lire » nul (PPO) ou négatif (GRPO), car l'agent ne répond pas dans 14 à 20 % des cas où il a trouvé.
- État de l'art de la partie 2 rédigé dans le chapitre. OpenAlex en panne (erreur serveur) : 7 articles cités par
  identifiant arXiv ou DOI, à convertir en entrées bibliographiques.
- Sensibilité au format (`analysis/sensibilite_format_partie2.py`) : GRPO déclare souvent sa réponse hors balises
  (`&lt;answer&gt;`, tableau HTML, chevrons). Réparation stricte (déclaration seule, puis EM) : verdict H2 inchangé ;
  GRPO +0,063 au premier essai sur les ponts, +0,064 sur les comparaisons. La notation « mention » donnerait un
  élargissement partout mais avantage les agents (plus de sorties sans réponse) : rapportée comme borne haute seulement.
- Mémoire complet assemblé (`docs/article/memoire.tex`, 55 pages, `scripts/assemble_memoire.py`). Bibliographie de la
  partie 2 complétée : 8 références vérifiées sur l'API arXiv et Crossref (OpenAlex en panne).

## 14 novembre 2026

- Le lancement programmé de la session 3 (1 h) n'a pas eu lieu : le Mac était en veille, et `sleep` ne compte pas ce
  temps. Session 3 lancée à la main à 12 h 10. Pas de quota perdu, environ 11 h de calendrier.
- `scripts/apres_session.sh` : téléchargement, contrôle des runs et des questions complètes, liens, analyses.
- Typologie des échecs (`analysis/echecs_partie2.py`, exploratoire, ponts, T = 4). En part des échecs : départ, recherche
  ratée 46 %, réponse sans recherche 28 % ; GRPO, recherche ratée 34 %, format 28 % ; PPO, budget 20 %, sans recherche
  23 %, recherche ratée 19 %, lecture ratée 30 %. Recherche ratée : un paragraphe utile sur deux trouvé dans 87 à 91 %
  des cas (le second saut manque). Presque justes (F1 >= 0,5, EM 0) : 10 % des trajectoires PPO contre 6 % au départ ;
  rapporté, non corrigé (le plan fixe l'EM). Paragraphe ajouté au chapitre.
- Compléments sans GPU (`analysis/complements_partie2.py`, exploratoire) :
  - effet exclu : borne haute de la bande simultanée de D(32), +0,052 (PPO) et +0,047 (GRPO) sur les ponts ;
  - redistribution : à 16 tirages, 58 questions de pont changent de statut entre deux moitiés du départ, 91 (PPO) et
    75 (GRPO) entre agent et départ ; excès +33 [18, 48] et +17 [4, 31]. Comparaisons : PPO +21 [11, 32], GRPO +3 ;
  - gains : 93 % des réussites PPO sur les questions gagnées ont les deux paragraphes (83 % en général). Pertes : pas
    dues aux sorties sans réponse (22 % contre 19 %) ; l'agent répond faux et n'a les deux paragraphes que dans 30 %.
    Une première version du texte attribuait les pertes aux sorties sans réponse sans l'avoir mesuré : corrigée après
    mesure.
  - figures : entonnoir (cherche, trouve, répond, juste) et typologie des échecs ; schéma des deux études dans
    l'introduction. Discussion mise à jour (« la frontière garde sa taille mais change de composition »).
- Annexe B (partie 2) : règles de décision du plan gelé, prompt, figures complémentaires (comparaisons, dispersion),
  exemples de trajectoires choisis mécaniquement (`analysis/exemples_partie2.py` : la plus courte qui remplit chaque
  critère). Critères resserrés après une première lecture : la question gagnée doit avoir les deux paragraphes utiles
  (cas typique, 93 %), le « presque juste » au moins une recherche (le premier tiré était une sortie dégénérée).
- Session 3 terminée vers 19 h (démarrée vers 14 h 37 après environ 2 h 30 de file). 8 runs, aucun échec, toutes les
  questions complètes. Vivier : 344 questions de pont sur 1 000 sans réussite du départ en 16 tirages (34 %, le
  double de l'attendu, qui comptait sur 32 tirages) -> `difficiles_ponts.txt`.
- T = 0 (H2') : « rétrécissement » pour les 4 paires selon le plan (ponts : D(32) −0,126 PPO, −0,140 GRPO ; frontière
  37 et 30 contre 100). Mais tous les modèles tentent de chercher (départ ~76 %, PPO 79-85 %, GRPO 95-97 %), ce que le
  plan compte sans réponse : le résultat mesure d'abord l'attachement à l'outil. Écrit tel quel dans le chapitre, avec
  la réserve ; une variante « réponse forcée » sans recherche n'est pas faite.
- Session 4 lancée vers 19 h 20 (344 questions difficiles, 3 modèles, 32 tirages). Notebooks : un fichier d'entrée
  Kaggle introuvable au chemin attendu est cherché sous /kaggle/input.

## 15 novembre 2026

- Session 4 terminée à 2 h 07 (lancée vers 19 h 15 le 14). 4 runs, aucun échec, aucune erreur dans le journal,
  344 questions complètes partout. EM par tirage : départ 0,016, GRPO 0,036, PPO 0,058. Sans réponse : PPO budget
  15 %, GRPO format et troncature 20 %.
- H2 sur le sous-ensemble difficile (secondaire, sans correction) : « élargissement » pour les deux paires selon la
  règle du plan. Frontière 118 (PPO) et 104 (GRPO) contre 78 ; gagnées/perdues 65/25 (McNemar p < 1e-4) et 53/27
  (p = 0,005). D(k) croît avec k : PPO de +0,043 (k = 1) à +0,116 (k = 32, bande [+0,06 ; +0,18]) ; GRPO de +0,020 à
  +0,076 ([+0,02 ; +0,13]). Le départ résout quand même 78 questions sur 344 (régression vers la moyenne attendue).
- Contrôle miroir (exploratoire, conçu après avoir vu la session 4) : sur l'échantillon principal, sélection sur 16
  tirages, mesure sur les 16 autres, dans les deux sens. Sélection sur l'échec du départ : +0,117 (PPO) et +0,077
  (GRPO), ce qui reproduit la session 4. Sélection sur l'échec de l'agent : le départ gagne +0,095 et +0,058.
  Asymétrie +0,022 [−0,069 ; +0,113] et +0,018 [−0,069 ; +0,103]. Lecture : redistribution plutôt qu'élargissement
  net. Écrit dans le chapitre, la discussion, le résumé et la conclusion (décision D34).
- Accord de l'utilisateur pour le GPU et pour un mémoire de plus de 50 pages (« l'objectif est qu'on ait toutes les
  informations nécessaires »). Amendement du plan (sous-ensemble miroir) écrit et poussé AVANT la session 8
  (commit 05db825). Session 8 lancée (agents sur le vivier, 16 tirages) ; session 9 ensuite (évaluation sur S_A).
  Analyse prête : `analysis/miroir_partie2.py` (testée sur simulation : IC contenant 0 sans élargissement, positif avec).
- Mécanisme (`analysis/mecanisme_partie2.py`) : hypothèse « l'agent gagne là où la question seule ne suffit pas comme
  requête » NON soutenue (43 % des gagnées et des perdues PPO). Ce qui distingue : écart de trouve_2 agent − départ
  +0,29 sur les gagnées, +0,03 sur les perdues (PPO).
- Sous-ensemble difficile : références plus longues (3,5 mots contre 2,5) ; presque justes 18 % des réponses du départ
  pour une EM de 1,6 %. EM si trouve et répond : 0,03 / 0,06 / 0,12 (contre 0,46 à 0,56 sur le principal).
- Sensibilité à la notation (`sensibilite_format_partie2.py`) : « souple » (partie 1) inéquitable ici (le départ répond
  par des phrases : >10 mots dans 10 % / 19 % de ses réponses contre 1-2 % ; une phrase qui nomme les deux entités
  d'une comparaison est créditée) : non retenue. F1 >= 0,5 : verdict principal inchangé (fiabilisation seule) ;
  difficile : GRPO élargissement tient, PPO devient fiabilisation seule ; le départ résout 230/344 « difficiles » à F1.

## 16 novembre 2026

- Session 8 terminée vers 1 h 30 (vue à 8 h 30 : Mac en veille). 2 runs, code 0, 1 000 questions complètes chacun,
  6,7 h. Questions sans réussite en 16 tirages : PPO 307 (30,7 %), GRPO 309 (30,9 %), départ 344. Recouvrement avec
  S_D : 241 (PPO) et 259 (GRPO). Session 9 lancée à 8 h 35.
- Réplication sur le vivier (`analysis/replication_partie2.py`, exploratoire) : à k = 16, règle -> « élargissement »
  pour les deux (D(16) +0,037 et +0,035 ; frontière 693 et 691 contre 656). Principal à k = 16 : +0,019 / +0,024
  (bande contenant 0) ; hétérogénéité z = 0,89 / 0,64. Réunis (1 500 q.) : D(16) +0,031 / +0,031, bande
  [+0,008 ; +0,054] / [+0,010 ; +0,052]. Lecture : l'écart se referme lentement, ~3 points à 16 essais, +0,01 à 32
  (principal seul). Le verdict du plan (k = 32) reste ; il est écrit avec son horizon.
- Session 9 terminée vers 16 h (lancée à 8 h 35). 4 runs, aucun échec, aucune erreur ; 307 et 309 questions × 32
  tirages complètes. Test miroir (règle de l'amendement du 15 nov., `analysis/miroir_partie2.py`) :
  PPO : départ 86 contre agent 49 sur S_A ; D_miroir(32) +0,121 [+0,055 ; +0,186] ; Δ(32) −0,004 [−0,091 ; +0,079]
  -> « redistribution ». GRPO : 76 contre 58 ; D_miroir(32) +0,058 [−0,002 ; +0,119] ; Δ(32) +0,017 [−0,061 ; +0,096]
  -> « indéterminé » (borne basse à −0,002). Prédiction (redistribution pour les deux) : vérifiée pour PPO, à la limite
  pour GRPO. Aucun élargissement net. Écrit dans le chapitre, la discussion, le résumé, l'introduction (D35).
- Dans la même journée, sans GPU : chapitre 3 restructuré (tests prévus, solidité, ce que l'agent apprend, frontière,
  lecture d'ensemble), figure de synthèse D(k), robustesse de la partie 1 en annexe du mémoire (article inchangé),
  relecture façon jury (formulations ramenées aux mesures), diapositives de soutenance (14, artefact privé).
- Demande de l'utilisateur : ajouter de la valeur (calculs, statistique, schémas). Sans GPU :
  - coût égal (`analysis/cout_partie2.py`) : coût par essai agent/départ, jetons ×1,24 (PPO) ×1,65 (GRPO),
    recherches ×2,44 / ×1,48. pass@budget : PPO jetons +0,029 [+0,002 ; +0,056] au plus petit budget puis ~0 ;
    GRPO jetons −0,045 [−0,065 ; −0,025] au plus petit ; PPO recherches perte certifiée partout (−0,084 à −0,053).
    Jetons lus non comptés (favorable à l'agent).
  - extrapolation (`analysis/extrapolation_partie2.py`) : bêta-binomiale à inflation de zéros bien meilleure
    (erreur ≤ 0,013 contre 0,044-0,090 ; LR p < 1e-4). pi0 agent 0,245 / 0,274 contre 0,208. D(∞) −0,038
    [−0,134 ; +0,045] PPO, −0,067 [−0,157 ; −0,007] GRPO ; la bêta-binomiale simple donne D -> 0. Dépend du modèle.
  - simulation (`analysis/simulation_partie2.py`, 400 réplications) : identiques -> élargissement 0 %, erreur 5 % ;
    fiabilisation pure -> élargissement 30-78 % ; vrai élargissement 4-8 % -> détecté 6-29 % ; redistribution ->
    sous-ensemble difficile 100 % élargissement, miroir 100 % rétrécissement.
  - schémas TikZ : boucle de l'agent, plan d'expérience ; tableau des sessions (312 448 trajectoires, 45 h GPU).

## 17 novembre 2026

- Kaggle : rien ne tourne ; quota de la semaine presque épuisé (remise à zéro le 21 nov. à 1 h).
- Prédicteurs du gain (`analysis/predicteurs_partie2.py`, statsmodels installé dans le venv) : 6 caractéristiques
  de la question, R² 0,028 (PPO) et 0,015 (GRPO). Effets isolés p < 0,05 (PPO rang du paragraphe le plus enfoui
  −0,041/ET ; GRPO mots de la réponse −0,013/ET) non confirmés par le GEE et non robustes à 12 comparaisons.
  Lecture : le gain ne se prédit pas par la forme de la question (cohérent avec le mécanisme).
- Relecture globale : (1) deux étiquettes en double avec la partie 1 (fig:boucle, fig:cout) : les renvois de la
  partie 2 pouvaient pointer vers la partie 1, corrigé ; (2) quatre flottants jamais cités (paires, chaîne de mesure,
  pilote, détail par difficulté) : renvois ajoutés ; (3) arrondis harmonisés (3,8 à 6,5 points ; jetons ×1,2 à 1,7) ;
  (4) lecture d'ensemble, conclusion et résumé complétés (coût égal, extrapolation, simulation) ; (5) précision : seule
  la paire de base PPO a été évaluée, au pilote. Placement des figures vérifié (au plus 2 pages de leur renvoi).

## 17-18 novembre 2026 (hors projet de recherche)

- Mail à une enseignante pour échanger sur le sujet (mémoire joint). Page de titre corrigée : « Master 2 Management
  et Intelligence Artificielle », version du 17 nov. Déclaration d'usage de l'IA raccourcie (gardée, à la demande de
  la supprimer l'IA a proposé de la raccourcir plutôt ; l'étudiant a choisi la version courte).

## 23 novembre 2026

- Quota Kaggle de nouveau disponible. Session 7 (T = 8, paire PPO) poussée ; restée en file d'attente plusieurs heures.
- H4 préparée sans GPU : amendement du 23 nov. au plan (règles et prédictions écrites avant les données) ; données
  d'entraînement déjà disponibles (vivier, disjoint de l'évaluation) : 2 112 exemples par source (PPO : 680 q.,
  2,47 recherches ; départ : 656 q., 1,16). `scripts/sft_donnees.py`, `scripts/train_sft.py` (LoRA, perte sur les
  seuls jetons générés, logits aux seules positions entraînées), `analysis/sft_partie2.py` ; chaîne testée sur CPU avec
  un petit modèle aléatoire ; 67 tests.
- Session 10 (entraînement) : échec en 79 s, `torchao` 0.10 préinstallé sur Kaggle fait échouer l'import de peft
  (« only versions above 0.16.0 are supported »). Correction : désinstallation de torchao ; relancée le 24 nov.

## 24 novembre 2026

- Session 7 faite (2 × 4,5 h, aucun échec, 32 000 trajectoires). PPO à T = 8 : EM 0,351 (0,315 à T = 4), sans réponse
  8,6 % (19,2 %), 2,46 recherches. Départ à T = 8 : EM 0,249, 0,90 recherche (le budget ne le limite pas).
- Règle H2 (T = 8 contre départ T = 8) : « élargissement », D(32) +0,044, bande [+0,003 ; +0,085], frontière 359/337,
  McNemar p 0,013. MAIS sensible au tirage du départ : départ T = 8 contre départ T = 4 (même comportement) donne
  D(32) −0,018 (frontière 337 contre 346) ; PPO T = 8 contre départ T = 4 : « fiabilisation seule », D(32) +0,026.
  Contre le départ réuni (64 tirages, pass@32 plus précis) : PPO T = 8 D(32) +0,036 [+0,006 ; +0,066] (IC ponctuel),
  PPO T = 4 +0,020 [−0,011 ; +0,051]. Lecture : un budget plus large augmente surtout le gain au premier essai
  (+0,10 contre +0,065) et un petit écart à 32 essais (3 à 4 points) ; le verdict « élargissement » tient en partie au
  tirage bas du départ. Exploratoire (sensibilité), pas de correction pour cette paire.
- Analyses sans GPU ajoutées (exploratoires) :
  - essais équivalents (`analysis/equivalents_partie2.py`) : le départ à T = 4 et T = 8 réunis donne 64 tirages, donc
    pass@k sans modèle jusqu'à 64. Un essai de l'agent vaut m(k) essais du départ : PPO 1,49 [1,30 ; 1,70], GRPO 1,27,
    PPO T = 8 1,85, à peu près constant en k. Fiabilisation pure 1 − p' = (1 − p)^g ⇒ pass_agent(k) = pass_départ(gk) :
    pass@32 prédit 0,707 / 0,697 / 0,720 contre observé 0,702 / 0,700 / 0,718 (écarts ±0,5 point, IC ±3 points).
    Conséquence : les 3 à 4 points à 32 essais de T = 8 sont ceux d'une fiabilisation, pas un élargissement ; la
    lecture « petit élargissement plausible » écrite plus tôt dans la journée est retirée du mémoire.
    g/c (valeur d'un essai / coût) : jetons 1,20 (PPO), 0,77 (GRPO), 1,40 (PPO T = 8) ; recherches 0,61 à 0,86.
    Puissance de la règle à N = 500 : 25 % pour un élargissement vrai de 3 points ; ~1 800 questions pour 80 %.
  - diversité (`analysis/diversite_partie2.py`) : 13,8 réponses distinctes sur 32 (départ) contre 5,4 (PPO) et 7,0
    (GRPO) ; maj@32 0,434 contre 0,501 et 0,501 (l'écart ne se referme pas) ; le vote du départ bat le premier essai
    de l'agent (+0,119). Questions perdues : l'agent s'effondre sur une même réponse fausse dans 57 % (PPO) des cas.
  - chaînage (requête de rang ≥ 2 qui nomme l'entité pont après avoir ramené l'autre paragraphe utile) : 2,8 %
    (départ), 19,0 % (PPO), 9,6 % (GRPO).
  - Schémas TikZ : trois scénarios (fiabiliser / élargir / redistribuer, avec formules de D(k) et m(k)) ; chaînage.
    Mémoire : 83 pages.
- Veille de littérature (24 nov.) : 11 articles récents lus en entier, annexes comprises (note de littérature).
  Concurrent direct : Zhai et al. (même dispositif ; élargissement fondé sur 5 questions contre 1, sans test). Convergent :
  Sharpening Tax (Oh et al., 14 paires, autres agents). Nouveau pour nous : la théorie du RL KL-régularisé prédit des
  cotes de réussite multipliées par un même facteur (Matrenok et al., annexe B). « He et al. 2025 » non retrouvé.
- Type de fiabilisation (`analysis/modeles_fiabilisation_partie2.py`, sans GPU) : vraisemblance des 32 essais de
  l'agent sachant les 64 du départ. Les cotes multipliées (×1,65 PPO, ×1,36 GRPO, ×2,17 PPO T = 8) battent la puissance
  (écart de log-vraisemblance 51 [27 ; 77] pour PPO) et suivent pass@k à 1,4 point près ; la bimodalisation s'ajuste
  mal. Ajouter une dispersion par question (σ ≈ 1,8 PPO, 1,1 GRPO sur l'échelle logit) gagne plus de 2 000 d'AIC ;
  contrôle départ contre départ : facteur 0,99, σ ≈ 0. La redistribution est donc mesurée. Le modèle complet sous-estime
  la frontière de 2 à 3 points. Grille 400 contre 1 000 : mêmes paramètres. Test de récupération sur simulation.
- Session 10 (H4) relancée après correction torchao : en cours d'exécution sur Kaggle (sortie de file le 24 nov.).
- Session 10 (H4, entraînement) faite : deux adaptateurs LoRA (r 16, 2 époques, 264 pas, 2 112 exemples chacun),
  `it-sft-ppo` en 2 h 47 (perte finale 0,20) et `it-sft-depart` en 1 h 35 (perte finale 0,57), aucun échec
  (`results/partie2_s10`). Écart de perte : les traces de l'agent sont plus régulières, donc plus faciles à imiter.
  Session 11 (évaluation, lit la sortie de la 10) en file ; session 12 (2Wiki, agents) en cours ; sessions 14 à 17 (7B)
  prêtes, pas encore poussées.
- Session 12 (2WikiMultiHopQA, agents, T = 4, 500 q. × 32) faite, deux runs à code 0 (`results/partie2_s12`) :
  PPO EM 0,290, sans réponse 24,0 % (budget épuisé 20,6 %), 2,54 recherches, 9 h 29 ; GRPO EM 0,263, sans réponse
  20,3 % (format 16,0 %), 3,9 % tronquées, 1,54 recherche, 6 h 26. Même profil que sur HotpotQA (PPO bute sur le
  budget, GRPO sur le format). Le message vLLM « force killing remaining process » en fin de run est l'arrêt normal.

## 25 novembre 2026

- Analyses relancées avec la session 12 : aucun chiffre 3B HotpotQA modifié (seuls ajouts : deux lignes 2Wiki dans le
  tableau des runs). L'analyse 2Wiki attend le modèle de départ (session 13, poussée sur Kaggle ; durée estimée
  ~3 h 30 sur 2 T4, d'après les runs du départ sur HotpotQA et le rapport 2Wiki/HotpotQA des agents, ×1,3).
  Session 11 (évaluation H4) en cours.
- Session 11 (H4, évaluation, `results/partie2_s11`) faite, 2 runs complets, aucun échec. `it-sft-ppo` : EM 0,404
  (PPO 0,315, départ 0,250), budget épuisé 10,4 %, 2,56 recherches ; `it-sft-depart` : EM 0,317, 1,06 recherche.
  Règles de l'amendement du 23 nov. : `it-sft-ppo` H4 « soutenue » (E(1) +0,089 [+0,074 ; +0,105] contre PPO,
  E(32) +0,004 [−0,022 ; +0,030], ρ 2,38 [1,93 ; 3,24]) ; `it-sft-depart` « partiellement » (ρ 1,03 [0,75 ; 1,55],
  borne basse de E(32) −0,052 sous −0,03). H2 « fiabilisation seule » pour les deux. Prédictions : ρ entre 0,3 et 0,8
  (fausse, bien plus), ρ < 0,5 pour le départ (fausse), pas d'élargissement (juste). Un fine-tuning supervisé LoRA de
  quelques heures sur des traces réussies, même celles du départ, obtient le gain au premier essai du renforcement.
- Session 13 (2Wiki, départ, graines 0 et 1) faite en ~2 h 50 sur 2 T4 (deux moitiés enchaînées par GPU ; 3 h 30 estimées), 4 moitiés
  complètes, aucun échec. Départ EM 0,168 / 0,170 ; 64 essais : pass@1 0,169, pass@32 0,702, pass@64 0,774.
- 2Wiki, règles de l'amendement du 24 nov. : PPO H1 soutenue, H2 « fiabilisation seule » (D(32) +0,016, frontière
  353/345) ; GRPO H1 soutenue, H2 « élargissement » (D(32) +0,080, bande [+0,04 ; +0,12], frontière 385/345, McNemar
  p 5·10⁻⁶ ; 58 gagnées, 18 perdues). Premier « élargissement » confirmatoire, MAIS la fiabilisation pure l'explique :
  g 1,86, pass@32 prédit 0,767 contre 0,770 observé (écart +0,003 [−0,027 ; +0,032]) ; la courbe du départ monte
  encore beaucoup à 32 essais. PPO : m(k) décroît (2,19 à 1,03), écart à la fiabilisation pure ≤ −0,068
  [−0,104 ; −0,032] : redistribution. Prédictions : 1 non tenue (GRPO), 2 et 3 tenues pour GRPO, non tenues pour PPO,
  4 tenue pour les deux. Chaînage 49 % (PPO), 42 % (GRPO) contre 15 % (départ).
- Correction de `equivalents_partie2.py` : quand 32 g dépasse les 64 essais du départ, la prédiction valait nan (et
  l'IC ne gardait que les rééchantillons où g ≤ 2, biaisé). Elle vaut désormais pass_départ(64), borne basse puisque
  pass@k croît en k ; l'écart devient une borne haute (affiché « ≤ »). HotpotQA inchangé sauf la borne haute de l'IC
  de PPO T = 8 (+0,027 → +0,028). Test ajouté (73 tests, tous passent). Article : 17 valeurs en attente (7B seulement).

## 30 novembre 2026

- Décision de l'utilisateur (25 nov.) : le mémoire n'a pas de limite de pages, « on ne laisse rien de côté ».
  `CLAUDE.md` mis à jour. Audit : aucune analyse n'avait été coupée pour la longueur ; manquaient des figures et des
  tableaux pour 2Wiki et H4, et sept analyses n'avaient tourné que sur HotpotQA.
- `analysis/details_partie2.py` (nouveau) : figures 2Wiki et SFT (essais équivalents, diversité, fiabilisation, pass@k
  et E(k) de H4), 14 tableaux d'annexe générés depuis les JSON, annexe de toutes les courbes run par run (38 figures).
- Sensibilité à la notation, 2Wiki : l'« élargissement » de GRPO disparaît avec F1 >= 0,5 (D(32) +0,020
  [−0,016 ; +0,056], frontière 435/425) et avec la correspondance souple ; il ne tient qu'à l'EM, aux balises réparées et
  à la mention. Frontière du départ : 345 (EM) contre 425 (F1).
- Analyses étendues à 2Wiki et aux modèles SFT (`data/questions_partie2.py`, chargeur commun) : recherche, échecs,
  compléments, coût, extrapolation, mécanisme, prédicteurs, difficulté. Valeurs HotpotQA inchangées (extrapolation :
  ordre du bootstrap fixé pour retrouver exactement les anciennes valeurs). Résultats : SFT-départ gagne surtout en
  « lire » (+0,048 sur +0,067), SFT-PPO en « trouver » (+0,100) et « lire » (+0,054) ; 2Wiki : GRPO « trouver » +0,089,
  PPO « trouver » +0,081 et « lire » +0,041 ; GRPO 2Wiki et SFT-départ gagnent à coût égal en jetons et en recherches.
- `analysis/asymetrie_fiabilisation_partie2.py` (nouveau) : asymétrie du contrôle de sélection attendue sous
  fiabilisation pure (200 simulations à partir des 64 essais du départ). GRPO 2Wiki observé +0,219 contre +0,177
  attendu [0,099 ; 0,259] : compatible avec la fiabilisation ; PPO 2Wiki +0,032 contre +0,218 ; SFT +0,029 contre
  +0,144 et −0,028 contre +0,067 : en deçà, redistribution. La référence du test miroir n'est pas 0.
- Défaut ancien corrigé : l'en-tête du tableau par difficulté (« IC 95\\% ») coupait la fin de la ligne d'en-tête.
- `apres_session.sh` lance désormais toutes ces analyses. Mémoire : 135 pages.

## 1er décembre 2026

- Sessions 14 à 19 (7B) toutes faites : agent GRPO 7B (14, 15), départ Qwen2.5-7B-Instruct graine 0 (16, 17) et graine 1
  (18, 19), 8 000 trajectoires par moitié, aucune erreur. Départ : pass@1 0,405, pass@32 0,701, pass@64 0,724 (64 essais).
- Verdict gelé (amendement du 24 nov.) : agent pass@1 0,403 contre 0,407 (D(1) −0,004), D(32) −0,020
  [−0,057 ; +0,017], frontière 341 contre 351 (25 gagnées, 35 perdues, McNemar p 0,25) : H1 non soutenue, H2
  « indéterminé ». Prédictions : H1 fausse, « fiabilisation seule » fausse, λ et m(1) plus grands qu'à 3B faux (λ 0,98 avec 64 essais du départ),
  loi des essais équivalents tenue (écart ≥ −0,019 [−0,047 ; +0,009]). Diversité : 3,0 réponses distinctes contre 7,8 ;
  chaînage 10,6 % contre 6,3 %.
- Défaut trouvé en reprenant : 17 % des tirages de l'agent 7B (2 735 sur 16 000) finissent sans réponse au format,
  presque tous au premier tour parce que le modèle écrit « =search> » au lieu de « <search> » (12 trajectoires sur
  16 000 pour l'agent 3B). La boucle gelée arrête alors la trajectoire ; `generation.py` de Search-R1 (vérifié sur le
  dépôt) renvoie « My previous action is invalid… Let me try again. » et continue, l'action invalide consommant un tour.
- Décision de l'utilisateur : reprendre seulement ces tirages, avec le message officiel (amendement écrit avant la
  reprise). `scripts/reprise_invalides.py`, option `relance_invalide` de la boucle (désactivée par défaut), message exclu
  de la notation (il contient lui-même `<answer> and </answer>`). Un essai local avec un faux modèle a révélé un défaut
  (la boucle s'arrêtait au tour 0 quand aucune trajectoire n'y était active), corrigé avant le lancement.
- Session 20 (37 min) : 2 735 tirages repris, tirages valides recopiés à l'identique (vérifié), 917 aboutissent à une
  réponse ; 1 544 enchaînent 4 actions invalides (« .answer> », « =search> » : le premier caractère des balises est
  abîmé ; hypothèse non vérifiée : calcul en fp16 sur T4). Agent repris : pass@1 0,425, D(1) +0,018 [−0,005 ; +0,042],
  D(32) −0,016, frontière 343 contre 351, g 1,16 [1,00 ; 1,35], écart à la fiabilisation pure −0,020 [−0,047 ; +0,006].
  H1 non soutenue, H2 « indéterminé » : verdict inchangé. Prédictions : « H1 soutenue » fausse, « pas d'élargissement »
  tenue, « pass@1 entre 0,43 et 0,49 » fausse (0,425). À 7B, l'agent GRPO ne fait pas mieux que son départ, même dans la
  boucle officielle.
- Discussion sur la valeur des extensions possibles : la plus utile pour l'article est H4 hors distribution (objection
  « le SFT mémorise, le renforcement généralise »). Amendement écrit avant les données ; session 21 lancée (adaptateurs de
  la session 10 évalués sur 2Wiki, moitiés sur deux GPU). Analyse : `sft_partie2.py --type compositional`.
- `apres_session.sh` modifié pendant qu'il tournait : bash lit le script au fil de l'exécution, d'où une fausse erreur de
  syntaxe ; la fin a été relancée à part. Ne plus modifier ce script pendant un traitement.

## 2 décembre 2026

- Session 21 (modèles SFT sur 2Wiki, 6,8 h de calcul) : 32 000 trajectoires, 4 runs complets, aucun échec. `apres_session.sh 21` passé
  en entier ; 50 fichiers dans `results/partie2/`. `details_partie2.py` produit aussi la figure et le tableau H4 sur 2Wiki.
- Résultats (règles de l'amendement du 1er décembre) : SFT-PPO pass@1 0,387, pass@32 0,756, H4 « soutenue », ρ 1,79
  [1,63 ; 2,02], E(1) +0,097, E(32) +0,050 ; SFT-départ 0,250 et 0,744, H4 « partiellement », ρ 0,67 [0,56 ; 0,82], E(1) −0,040.
- Prédictions : (1) fausse (H1 tient, mais H2 « élargissement » pour les deux), (2) tenue, (3) fausse (verdict juste, mais ρ 0,67
  au lieu de < 0,5), (4) tenue (2,68 recherches contre 2,54 pour PPO et 1,18 pour le départ).
- Lecture : l'« élargissement » ne dépasse pas la fiabilisation pure (SFT-départ 0,744 contre 0,759 prédit, asymétrie +0,146
  contre +0,152 ; SFT-PPO ≤ −0,018 [−0,054 ; +0,020]). Sous F1 ≥ 0,5, il disparaît pour SFT-PPO (+0,018) et subsiste pour SFT-départ
  (+0,040, bande [+0,004 ; +0,076]) ; la fiabilisation pure n'est pas recalculée sous F1. Écrit tel quel, sans l'arranger.
- Corrigé en passant : total des trajectoires et durée (523 183 et 88,5 h, arrêtés au 25 novembre jusqu'ici), menace « une seule
  taille » et lecture d'ensemble, qui ignoraient la paire 7B.
- Sur demande (2 déc. soir), fiabilisation pure recalculée sous F1 ≥ 0,5 (`equivalents_partie2.py --notation f1`, exploratoire,
  ajoutée après les résultats ; règle `f1_juste` commune avec `sensibilite_format_partie2.py`). 2Wiki : SFT-départ 0,890 observé
  contre 0,893 prédit (−0,003 [−0,027 ; +0,023], m(k) plat) : la réserve est levée. GRPO −0,015, PPO −0,070 [−0,100 ; −0,039],
  SFT-PPO ≤ −0,032. HotpotQA : de −0,010 à −0,026. Aucun modèle au-dessus de sa fiabilisation pure, sous EM comme sous F1.
  Ajouté à `apres_session.sh` et en annexe (tableau des essais équivalents sous F1).

## 4 au 7 décembre 2026

- Dépôt GitHub renommé : `valentinproux/memoire-rl-search` (33 fichiers mis à jour, remote changé).
- Veille : quatre articles récents hors corpus. CO-GRAFT (arXiv 2611.31185, 23 nov.) lu en entier, sauf les annexes B et C :
  mêmes checkpoints publics, greffe de rôles agent / départ, une génération déterministe, moteur E5 ouvert. Paires 3B
  Instruct sur HotpotQA : gain au raisonnement 69 et 84 %, à la requête 4 et −9 %. Leur « ≤ 15 % » est contredit par
  deux lignes de leurs tableaux (16 %). Leurs passages d'agent n'ajoutent qu'au plus 3 points au départ, contre 8 à 9
  dans notre lecture croisée : écart signalé, non tranché.
- Analyse ajoutée pour comprendre l'écart (`analysis/requetes_raisonnement_partie2.py`, sans GPU, 20 s) : 65 à 71 %
  des mots nouveaux d'une requête sont déjà dans le raisonnement qui précède (73 à 84 % pour les relances), 65 à 74 % des
  requêtes y sont annoncées en entier, pour tous les modèles. Ce qui distingue l'agent : le nombre de relances (PPO 24 217 requêtes de rang ≥ 2 contre
  2 180 pour le départ). Les deux lectures se rejoignent. Écrit dans le chapitre, la discussion et l'article ; « chercher »
  défini comme tout le processus (décider, planifier, formuler).
- Décision en attente de l'utilisateur : le volet A complet (partie 1) n'est pas fait ; la mini-expérience reste.
- (7 déc., suite) Les trois autres articles lus en entier (figures exceptées) avant décision : GCA (2610.23148) et
  What RL Brings (2610.24663) ajoutés, Small Search Agents (2609.28765) écarté ; corpus à 48 articles. GCA, en moteur
  ouvert : Search-R1 améliore surtout la justesse quand la réponse est ramenée (55 → 66 %), peu la présence (43 → 46 %) ;
  écrit comme contrepoint (le mécanisme dépend de l'environnement ; notre partie 1, en moteur ouvert, concluait aussi
  à la lecture).
- Formalisation (section Statistique) : quatre propositions démontrées (fiabilisation pure ⇒ m(k) = g ; unicité de la
  forme puissance ; réciproque seulement en loi, par les moments de Hausdorff, donc pass@k ne peut pas exclure une
  redistribution ; élargissement ⇒ m(k) = +∞ au-delà d'un k0, perte ⇒ m(k) → 0). Calcul : sous la forme des cotes,
  m(k) croît de 13 à 21 % entre k = 1 et 32 et s'approche de λ, sans élargissement. Légende de la figure des scénarios
  nuancée en conséquence.
- Carnet de bord complété jusqu'au 7 décembre (D40 à D49, données, difficultés, étonnements, ressources, chronologie,
  demandes). Passe de cohérence : résumés, introduction, contributions, conclusion, fil directeur, lecture d'ensemble
  et tableau de synthèse mis à jour ; nombre de trajectoires de la page « Disponibilité » corrigé (130 000 → 523 183).
  Mémoire : 154 pages. Signalé à l'utilisateur sans le modifier : la déclaration d'usage de l'IA sous-estime sa part.
- Audit complet (7 déc., demande de l'utilisateur) : 79 références citées, toutes trouvées dans OpenAlex ; tous les DOI
  testés sur doi.org. DÉFAUT : le DOI de Holm (1979), 10.2307/4615733, n'existe pas (404) ; remplacé par le lien JSTOR.
  DOI ajoutés (Berger 1982, Chernozhukov 2013, HotpotQA, Chen 2026) ; cinq références passées à leur version publiée
  (Self-RAG, ReAct, Yoran : ICLR ; Wen, MATH-Beyond : ICLR 2026) ; pages non vérifiables de Chen 2026 retirées. Liste
  avec liens et statut de lecture : `docs/references_verifiees.md` (15 lues en texte complet ou en partie, les autres
  sur résumé). Cohérence : chiffres du résumé, de la discussion et de la synthèse recoupés avec les JSON, sans écart ;
  deux affirmations corrigées (« seul élargissement à T = 4 » oubliait la réplication à 16 essais ; « première
  séparation expérimentale » nuancée par CO-GRAFT) ; carnet : phrase périmée sur les sept jeux. 45 fichiers de code
  cités, tous présents ; aucun renvoi cassé (154 pages).

## 8 décembre 2026

- Pull request #5 (partie2-passk vers main) ouverte et fusionnée ; conflit sur le README résolu (nouveau README, section
  « Règles du projet » reprise de la version de main). `CLAUDE.md` et `.claude/` ne sont plus suivis par git (option A,
  sans réécriture d'historique) ; sauvegarde locale `refs/original/` supprimée.
- Lecture complète des cinq références citées sur leur seul résumé, pour vérifier la phrase qui les cite :
  Liu (No Free Lunch) : le croisement n'est forcé que sous deux hypothèses (spécialisation et couverture de la question
  la plus difficile) ; Yao : article de recherche, pas une revue, et l'élargissement vient surtout de GRPO-N ; Wen : la
  mesure CoT-pass@k n'est pas une condition générale (le code suffit avec pass@k) ; Cheng : compétences atomiques
  acquises par SFT avant le RL ; Pezzuti : 186 est un maximum en banc contrôlé, sans jugement d'excès ; Wu : aussi des
  recherches insuffisantes. Phrases corrigées dans l'état de l'art de la partie 2 et la revue de la partie 1.
- Relecture de l'article court (texte compilé, en entier) et contrôles automatiques du mémoire (154 pages : mots répétés,
  ponctuation, renvois, bibliographie). Défaut trouvé : 13 entrées de type prépublication s'imprimaient sans aucun lien
  (le style plainnat n'affiche pas le DOI des @misc ; ex. CO-GRAFT, KARL) ; lien arXiv ajouté à chacune, et lien DiVA à
  Raikote. Désormais toutes les entrées imprimées ont un lien ou un identifiant (mémoire 78, article 24). Liens testés :
  79 sur 79 mènent au bon article (7 éditeurs refusent les accès automatisés mais la redirection DOI est correcte).
  Article : espace manquante dans les limites, limite périmée (SFT hors distribution), contribution « not from reading »
  nuancée, GCA ajouté aux travaux connexes.
- Relecture intégrale du mémoire (154 pages, texte compilé, page par page) et de l'article. Corrigé :
  date de la page de titre (17 nov.) ; note en tête du chapitre 2 (les « H1 à H4 du mémoire » et les prolongements
  annoncés par l'article de la partie 1 ne sont pas ceux du chapitre 3 et n'ont pas été réalisés) ; « si il » ;
  introduction et sections 3.1 et 3.2 (« deux études seulement » contredit par Oh et al., KARL et Chen et al. cités
  plus loin) ; légende du tableau 3.1 (« aucun modèle entraîné par nous », faux depuis H4) ; SFT-PPO « cherche autant »
  (2,56 contre 2,17 : un peu plus) ; 2Wiki : GRPO gagne 73 questions et non 75 (redistribution 73 + 22,5) ; question
  seule sur 2Wiki : 28 % et non 29 % (recalculé : 28,2 %), dans le mémoire et l'article ; « moins de 1 % pour les
  autres modèles » précisé ; « trois questions » de la lecture d'ensemble ; conclusion (près de 10 points, phrase
  ambiguë) ; annexe B.1 (H4 « non testée ») ; annexe B.8 (branche main, scripts de H4, de la reprise 7B et des
  analyses récentes). Tableaux générés 3.4, 3.5, 3.8 : virgule décimale, étiquettes françaises, ensemble de questions
  nommé (principal, vivier, difficile, miroir PPO ou GRPO) ; résultats chiffrés inchangés (resultats.json identique).
  Tous les autres chiffres relus concordent avec les fichiers de résultats.
- Restructuration (demande de l'utilisateur) : l'étude préliminaire devient un chapitre 2 court (résultats, conclusion,
  limites qui motivent l'étude principale) ; son texte complet passe en annexe A ; l'introduction pose une seule
  question. Le cœur commence page 8 au lieu de 27. Dates retirées des textes publiés (titres de section, amendements,
  pages de titre, README) ; les amendements restent décrits comme « écrits avant les données ». Le journal et le carnet,
  qui sont des registres datés, gardent leurs dates. GitHub : aucun contributeur « Claude » dans l'API, les statistiques
  ni la page publique (seul valentinproux) ; 13 messages de commit citent le fichier CLAUDE.md.

