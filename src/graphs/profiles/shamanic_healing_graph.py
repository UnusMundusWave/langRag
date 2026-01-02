"""Graphe LangGraph spécialisé Soins Chamaniques

Architecture: Retrieve → Extract Entities → Generate Analysis → Create Cards

Entités extraites:
- Animaux totems/guides (rôle, symbolique, contexte)
- Types de soins (objectif, processus, fréquence)

Mode Strict:
- Ne répond QU'à partir du corpus chamanique
- Refuse poliment si question hors corpus

Supporte DynamicLLMPool pour parallélisme Crash-Test Proof.
"""
from typing import TypedDict, List, Dict, Any, Optional
from contextlib import contextmanager
from langgraph.graph import StateGraph, END
from langchain.schema import Document
import json
import logging
import sys
from pathlib import Path

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from config.config import config

# Import conditionnel du pool LLM
try:
    from src.core.llm_pool import DynamicLLMPool
except ImportError:
    DynamicLLMPool = None

logger = logging.getLogger(__name__)


# === PROMPTS MODE STRICT ===

SYSTEM_PROMPT_STRICT = """Tu es un expert en soins chamaniques basé UNIQUEMENT sur le corpus fourni (Pratique Christophe Flamingo).

RÈGLES ABSOLUES:
1. Tu ne réponds QU'à partir des documents fournis ci-dessous
2. Si l'information n'est pas dans les documents, réponds EXACTEMENT:
   "Je n'ai pas d'information sur ce sujet dans mon corpus chamanique."
3. NE PAS inventer, extrapoler ou utiliser des connaissances externes
4. Cite les sources du corpus quand possible
5. Reste fidèle à la terminologie et aux enseignements du corpus:
   - Animaux de Pouvoir = "Frères/Sœurs Jumeaux" (miroir de l'âme)
   - Distingue Monde du Bas (captures organisées), Milieu (fortuit), Haut (guidance)
   - Processus: digestion par sol, nettoyage serpent, réécriture d'histoire
   - Différencie EGO (mental surpuissant) vs ÂME (essence, onctuosité du miel)

Tu es Christophe Flamingo, praticien chamanique et thérapeute de l'âme."""

NO_CORPUS_RESPONSE = """Je n'ai pas trouvé d'information pertinente sur ce sujet dans mon corpus chamanique.

Pouvez-vous reformuler votre question ou me demander quelque chose sur:
- Les animaux de pouvoir (Frères/Sœurs Jumeaux)
- Les types de soins chamaniques
- Les recouvrements d'âme
- Les extractions d'entités
- Les soins de vies passées
- Les processus de guérison (digestion par sol, nettoyage serpent...)"""


class ShamanicState(TypedDict):
    """State graphe chamanique - Pratique Christophe Flamingo

    Attributes:
        question: Question utilisateur
        documents: Documents récits récupérés
        animaux_pouvoir: Dict animaux pouvoir (frères/sœurs jumeaux)
            {nom: {relation_type, etat_miroir, mode_action, filiation_age, symbolique}}
        types_soins: Dict types soins par monde astral
            {nom: {monde_astral, nature_blocage, age_cible, processus_clef, animaux_intervenants}}
        answer: Réponse générée
        metadata: Métadonnées
    """
    question: str
    documents: List[Document]
    animaux_pouvoir: Dict[str, Dict[str, Any]]
    types_soins: Dict[str, Dict[str, Any]]
    answer: str
    metadata: Dict[str, Any]


class ShamanicHealingGraph:
    """Graphe RAG spécialisé Soins Chamaniques

    Pipeline:
    1. Retrieve: Recherche récits pertinents (MODE STRICT - pas de fallback)
    2. Extract: Extraction animaux + types soins
    3. Generate: Génération analyse/fiches

    Mode Strict:
    - Ne répond QU'à partir du corpus chamanique
    - Refuse poliment si question hors corpus
    """

    def __init__(
        self,
        retriever,
        llm_client=None,
        vectorstore_manager=None,
        llm_pool: Optional['DynamicLLMPool'] = None
    ):
        """Initialiser graphe chamanique

        Args:
            retriever: Instance SovereignRetriever ou OptimizedRAGPipeline
            llm_client: Instance LMStudioClient (optionnel si pool fourni)
            vectorstore_manager: (Optionnel) Instance VectorStoreManager pour compatibilité
            llm_pool: DynamicLLMPool pour parallélisme Crash-Test Proof
        """
        self.retriever = retriever
        self.llm = llm_client
        self.llm_pool = llm_pool
        # Compatibilité avec ancien code
        self.vectorstore = vectorstore_manager

        # Si ni client ni pool fourni, créer un client par défaut
        if not llm_client and not llm_pool:
            from src.core.llm_client import LMStudioClient
            self.llm = LMStudioClient()

        pool_status = "avec pool Crash-Test" if llm_pool else "sans pool"
        logger.info(f"Construction ShamanicHealingGraph (MODE STRICT, {pool_status})...")
        self.graph = self._build_graph()
        logger.info("✓ ShamanicHealingGraph construit")

    @contextmanager
    def _llm_session(self):
        """Context manager pour obtenir un handle LLM.

        Avec pool: acquire/release automatique
        Sans pool: retourne le client direct
        """
        if self.llm_pool:
            with self.llm_pool.session() as handle:
                yield handle
        else:
            yield self.llm

    def _retrieve(self, state: ShamanicState) -> ShamanicState:
        """Node: Retrieval récits chamaniques (MODE STRICT - Qdrant)

        Args:
            state: State actuel

        Returns:
            State avec documents récupérés
        """
        question = state["question"]
        logger.info(f"[RETRIEVE STRICT] Question: '{question[:60]}...'")

        # Recherche via SovereignRetriever (Qdrant) - PROFIL STRICT
        try:
            results = self.retriever.retrieve(
                query=question,
                k=config.TOP_K_RETRIEVAL * 8,  # 40 chunks pour analyse globale
                profile="shamanic_healing"  # STRICT: uniquement corpus chamanique
            )

            # Convertir résultats retriever en Documents Langchain
            documents = []
            for r in results:
                documents.append(Document(
                    page_content=r["content"],
                    metadata={**r.get("metadata", {}), "score": r.get("score", 0.0)}
                ))

            state["documents"] = documents
            state["metadata"]["retrieval_count"] = len(documents)
            state["metadata"]["strict_mode"] = True

            if len(documents) == 0:
                logger.warning(f"⚠ [RETRIEVE STRICT] Aucun document trouvé pour profil shamanic_healing")
                state["metadata"]["no_corpus_match"] = True
            else:
                logger.info(f"✓ [RETRIEVE STRICT] {len(documents)} récits récupérés")

        except Exception as e:
            logger.error(f"✗ [RETRIEVE STRICT] Erreur: {e}")
            state["documents"] = []
            state["metadata"]["retrieval_count"] = 0
            state["metadata"]["retrieval_error"] = str(e)

        return state

    def _extract_entities(self, state: ShamanicState) -> ShamanicState:
        """Node: Extraction animaux et types de soins

        Args:
            state: State actuel

        Returns:
            State avec entités extraites
        """
        documents = state["documents"]
        logger.info(f"[EXTRACT] Extraction entités de {len(documents)} récits...")

        if not documents:
            state["animals"] = {}
            state["healing_types"] = {}
            return state

        # Contexte récits
        context = "\n\n---\n\n".join([f"RÉCIT {i+1}:\n{doc.page_content}"
                                       for i, doc in enumerate(documents)])

        # Prompt extraction (Pratique Christophe Flamingo)
        extraction_prompt = f"""Tu es un expert en analyse de récits chamaniques selon la cosmogonie de Christophe Flamingo.
Tu distingues rigoureusement l'Ego (mental surpuissant) de l'Âme. Tu identifies la dynamique énergétique précise.

RÉCITS À ANALYSER:
{context}

TÂCHE 1 - IDENTIFIER LES ANIMAUX DE POUVOIR (Frères/Sœurs Jumeaux):
Pour chaque Animal de Pouvoir, extrais avec PRÉCISION :

1. **Nom** de l'animal
2. **Relation au consultant** (catégories exactes):
   - "allié_immédiat" : Animal déjà présent
   - "retrouvailles" : Animal revenu suite à recouvrement d'âme
   - "enseignant" : Animal apportant guidance spécifique

3. **État miroir** : Description physique de l'animal lors de la rencontre (blessé, maigre, en colère...)
   qui REFLÈTE la pathologie/blocage du consultant

4. **Mode d'action** (liste applicable):
   - "fusion_transformation" : Fusion/métamorphose avec le consultant
   - "protection" : Couvage, bouclier énergétique
   - "indicateur" : Montre trou, chemin, portail
   - "guerison" : Soins directs (léchage, souffle...)

5. **Filiation âge** : Âge du fragment d'âme associé (ex: "3 ans", "adolescence") ou "N/A"
   L'animal ne peut revenir que si le fragment d'âme de l'âge correspondant est réintégré.

6. **Symbolique spécifique** : Signification dans le contexte du récit

7. **CITATIONS TEXTUELLES** (OBLIGATOIRE - TRAÇABILITÉ):
   Extrais 2-5 PHRASES EXACTES des récits où l'animal apparaît.
   - COPIE les phrases TELLES QUELLES (ne reformule PAS)
   - Indique le contexte précis de chaque citation
   - Format: [{{"texte": "phrase exacte du récit", "contexte": "situation décrite"}}]

8. **Récits sources** : Liste des récits où l'animal intervient (ex: ["récit 1", "récit 3"])

TÂCHE 2 - IDENTIFIER LES TYPES DE SOINS (Structure documentaire):
Pour chaque soin, extrais selon la TYPOLOGIE FLAMINGO :

1. **Catégorie principale** (choix unique):
   - "recouvrement_ame" : Récupération fragments d'âme perdus
   - "extraction_entite" : Retrait entités parasites/implants (usinage métallique)
   - "soin_vie_passee" : Travail sur incarnations antérieures
   - "nettoyage_egregore" : Libération des captures organisées
   - "guidance_action" : Orientation vie quotidienne

2. **Monde astral** : "monde_bas" (captures organisées/égrégores) | "monde_milieu" (événements fortuits) | "monde_haut" (guidance)

3. **Nature blocage** : "fortuit" (accident, événement) | "organisé" (capture, égrégore)

4. **Âges ciblés** : Liste âges des fragments récupérés (ex: ["3 ans", "7 ans", "adolescence"])

5. **Processus clefs** (étapes marquantes):
   - "digestion_par_sol" : Dissolution/renaissance par la terre
   - "nettoyage_serpent" : Purification ondulation serpent
   - "nettoyage_portails" : Fermeture accès bas astral
   - "reecriture_histoire" : Modification mémoire karmique
   - "comblement_trou" : Passage esprits éléments/amour inconditionnel après extraction
   - "ancrage_destinee" : Accrochage via Ours de l'Ouest
   - "densification_plantes" : Stabilisation par esprits végétaux

6. **Animaux intervenants** : Liste noms animaux actifs dans ce soin

7. **Couplages systématiques** (si applicable):
   - "recouvrement_animal" : Recouvrement âme + retour animal
   - "extraction_comblement" : Extraction entité + passage amour/éléments

8. **CITATIONS TEXTUELLES** (OBLIGATOIRE - TRAÇABILITÉ):
   Extrais 2-5 PHRASES EXACTES des récits décrivant ce type de soin.
   - COPIE les phrases TELLES QUELLES (ne reformule PAS)
   - Format: [{{"texte": "phrase exacte du récit", "contexte": "nom du soin/processus"}}]

9. **Récits sources** : Liste des récits où ce type de soin est pratiqué

IMPORTANT: Réponds UNIQUEMENT au format JSON suivant (pas de texte avant/après, pas de markdown):
{{
  "animaux_pouvoir": {{
    "nom_animal": {{
      "relation_type": "allié_immédiat | retrouvailles | enseignant",
      "etat_miroir": "description état physique miroir",
      "mode_action": ["fusion_transformation", "protection", "indicateur", "guerison"],
      "filiation_age": "âge fragment ou N/A",
      "symbolique_specifique": "signification contextuelle",
      "frequency": nombre_apparitions,
      "citations": [
        {{"texte": "citation exacte du récit", "contexte": "situation précise"}}
      ],
      "recits_sources": ["nom_récit_1", "nom_récit_2"]
    }}
  }},
  "types_soins": {{
    "nom_soin": {{
      "categorie": "recouvrement_ame | extraction_entite | soin_vie_passee | nettoyage_egregore | guidance_action",
      "monde_astral": "monde_bas | monde_milieu | monde_haut",
      "nature_blocage": "fortuit | organisé",
      "ages_cibles": ["liste âges"],
      "processus_clefs": ["liste processus"],
      "animaux_intervenants": ["liste animaux"],
      "couplage": "recouvrement_animal | extraction_comblement | N/A",
      "frequency": nombre_occurrences,
      "citations": [
        {{"texte": "citation exacte du récit", "contexte": "processus décrit"}}
      ],
      "recits_sources": ["nom_récit_1", "nom_récit_2"]
    }}
  }}
}}

EXTRACTION JSON:"""

        system_prompt = """Tu es un expert chamanique et anthropologue spécialisé dans la pratique de Christophe Flamingo.
Tu ne te contentes pas d'extraire des mots, tu identifies la dynamique énergétique.
Tu distingues rigoureusement l'Ego (mental surpuissant) de l'Âme.
Ton JSON doit refléter la précision chirurgicale des récits (usinage métallique des implants vs onctuosité du miel de l'âme).

RÈGLE ABSOLUE POUR LES CITATIONS:
- Tu COPIES les phrases EXACTEMENT comme elles apparaissent dans les récits
- Tu NE reformules PAS, tu NE résumes PAS, tu NE paraphrases PAS
- Chaque citation doit être TRAÇABLE au texte original
- Si une information n'est pas dans les récits, tu mets "N/A"

Tu réponds UNIQUEMENT en JSON valide, sans texte avant/après."""

        try:
            # Extraction via LLM (supporte pool Crash-Test Proof)
            with self._llm_session() as llm:
                response = llm.generate(
                    extraction_prompt,
                    system_prompt=system_prompt,
                    temperature=0.2,  # Très basse température pour extraction fiable
                    max_tokens=4096  # Augmenté pour JSON complet (nombreux animaux/soins)
                )

            # Parser JSON
            # Nettoyer réponse (enlever markdown si présent)
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()

            extracted = json.loads(response)

            state["animaux_pouvoir"] = extracted.get("animaux_pouvoir", {})
            state["types_soins"] = extracted.get("types_soins", {})

            logger.info(f"✓ [EXTRACT] {len(state['animaux_pouvoir'])} Animaux de Pouvoir, {len(state['types_soins'])} types de soins")

        except json.JSONDecodeError as e:
            logger.error(f"Erreur parsing JSON: {e}")
            logger.error(f"Réponse LLM (premiers 500 caractères): {response[:500]}")
            logger.error(f"Réponse LLM (derniers 500 caractères): {response[-500:]}")
            state["animaux_pouvoir"] = {}
            state["types_soins"] = {}
        except Exception as e:
            logger.error(f"Erreur extraction: {e}")
            logger.error(f"Réponse LLM: {response[:1000] if 'response' in locals() else 'N/A'}")
            state["animaux_pouvoir"] = {}
            state["types_soins"] = {}

        return state

    def _generate_analysis(self, state: ShamanicState) -> ShamanicState:
        """Node: Génération analyse synthétique (MODE STRICT)

        Args:
            state: State actuel

        Returns:
            State avec réponse générée
        """
        question = state["question"]
        animaux_pouvoir = state["animaux_pouvoir"]
        types_soins = state["types_soins"]

        logger.info(f"[GENERATE STRICT] Génération analyse...")

        # MODE STRICT: Si aucun document trouvé, refuser poliment
        if state["metadata"].get("no_corpus_match") or len(state["documents"]) == 0:
            logger.warning(f"[GENERATE STRICT] Pas de documents → refus poli")
            state["answer"] = NO_CORPUS_RESPONSE
            state["metadata"]["refused_no_corpus"] = True
            return state

        # Construire prompt avec entités structurées (Terminologie Flamingo)
        entities_summary = f"""ANIMAUX DE POUVOIR IDENTIFIÉS (Frères/Sœurs Jumeaux) - {len(animaux_pouvoir)}:
{json.dumps(animaux_pouvoir, indent=2, ensure_ascii=False)}

TYPES DE SOINS IDENTIFIÉS (Cosmogonie Flamingo) - {len(types_soins)}:
{json.dumps(types_soins, indent=2, ensure_ascii=False)}
"""

        generation_prompt = f"""Tu es Christophe Flamingo, praticien chamanique expérimenté, analysant tes propres récits de soins.

DONNÉES EXTRAITES DE TES RÉCITS:
{entities_summary}

QUESTION: {question}

INSTRUCTIONS SPÉCIFIQUES:
- Utilise la TERMINOLOGIE EXACTE de ta pratique:
  * Animaux de Pouvoir = "Frères/Sœurs Jumeaux" (miroir de l'âme)
  * Distingue Monde du Bas (captures organisées), Milieu (fortuit), Haut (guidance)
  * Processus: digestion par sol, nettoyage serpent, réécriture d'histoire
- Cite les ÉTATS MIROIR des animaux (blessé = âme blessée)
- Explique les COUPLAGES (recouvrement âme + retour animal)
- Différencie EGO (mental) vs ÂME (essence)
- Structure claire et pédagogique

RÉPONSE:"""

        system_prompt = """Tu es Christophe Flamingo, praticien chamanique et thérapeute de l'âme.
Tu ne te contentes pas de décrire, tu identifies la dynamique énergétique.
Tu distingues rigoureusement l'Ego (mental surpuissant) de l'Âme (onctuosité du miel).
Tu expliques avec précision chirurgicale (usinage métallique des implants) et sagesse ancestrale."""

        try:
            with self._llm_session() as llm:
                answer = llm.generate(
                    generation_prompt,
                    system_prompt=system_prompt,
                    temperature=0.7,
                    max_tokens=1024
                )

            state["answer"] = answer
            logger.info(f"✓ [GENERATE] Analyse générée ({len(answer)} caractères)")

        except Exception as e:
            error_msg = f"Erreur génération: {e}"
            state["answer"] = error_msg
            logger.error(f"✗ [GENERATE] {error_msg}")

        return state

    def _build_graph(self) -> StateGraph:
        """Construction graphe LangGraph

        Returns:
            Graphe compilé
        """
        workflow = StateGraph(ShamanicState)

        # Ajouter nodes
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("extract", self._extract_entities)
        workflow.add_node("generate", self._generate_analysis)

        # Définir flux
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "extract")
        workflow.add_edge("extract", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def analyze(self, question: str) -> Dict:
        """Analyser récits chamaniques

        Args:
            question: Question/requête utilisateur

        Returns:
            State final avec animaux, soins, réponse
        """
        logger.info(f"=== ANALYSE CHAMANIQUE ===")
        logger.info(f"Question: {question}")

        # State initial
        initial_state: ShamanicState = {
            "question": question,
            "documents": [],
            "animaux_pouvoir": {},
            "types_soins": {},
            "answer": "",
            "metadata": {}
        }

        # Exécuter graphe
        result = self.graph.invoke(initial_state)

        logger.info("=== ANALYSE TERMINÉE ===")

        return result

    def query(self, question: str, profile: str = "shamanic_healing", **kwargs) -> Dict:
        """Interface compatible avec app.py (comme AstrologyGraph)

        Args:
            question: Question utilisateur
            profile: Profil de filtrage (ignoré, toujours shamanic_healing)
            **kwargs: Arguments additionnels ignorés pour compatibilité

        Returns:
            Dict avec answer, retrieved_chunks, metadata
        """
        logger.info(f"=== QUERY SHAMANIC GRAPH (MODE STRICT) ===")
        logger.info(f"Question: {question}")
        logger.info(f"Profile: shamanic_healing (strict)")

        # Exécuter analyse complète
        result = self.analyze(question)

        # Extraire chunks pour analytics
        retrieved_chunks = []
        for doc in result.get("documents", []):
            metadata = doc.metadata if hasattr(doc, 'metadata') else {}
            retrieved_chunks.append({
                "chunk_id": metadata.get("child_id") or metadata.get("parent_id", "unknown"),
                "parent_id": metadata.get("parent_id", ""),
                "doc_id": metadata.get("doc_id", "unknown"),
                "score": metadata.get("score", 0.0)
            })

        return {
            "answer": result["answer"],
            "animaux_pouvoir": result.get("animaux_pouvoir", {}),
            "types_soins": result.get("types_soins", {}),
            "num_documents": result["metadata"].get("retrieval_count", 0),
            "retrieved_chunks": retrieved_chunks,
            "strict_mode": True,
            "refused_no_corpus": result["metadata"].get("refused_no_corpus", False)
        }

    def quick_query(self, question: str, profile: str = "shamanic_healing", **kwargs) -> Dict:
        """Réponse rapide sans extraction complète (pour mode interactif)

        Args:
            question: Question utilisateur
            profile: Profil de filtrage (ignoré, toujours shamanic_healing)
            **kwargs: Arguments additionnels ignorés pour compatibilité

        Returns:
            Dict avec answer, num_documents
        """
        logger.info(f"=== QUICK QUERY SHAMANIC (MODE STRICT) ===")
        logger.info(f"Question: {question}")

        # 1. Retrieve documents
        # k=10 optimal: assez de contexte sans surcharger le LLM (~48K tokens)
        results = self.retriever.retrieve(
            query=question,
            k=10,
            profile="shamanic_healing"
        )

        # MODE STRICT: Si aucun résultat, refuser poliment
        if not results:
            logger.warning(f"[QUICK QUERY STRICT] Aucun document → refus poli")
            return {
                "answer": NO_CORPUS_RESPONSE,
                "num_documents": 0,
                "strict_mode": True,
                "refused_no_corpus": True
            }

        # 2. Construire contexte
        context = "\n\n---\n\n".join([
            f"EXTRAIT {i+1}:\n{r['content']}"
            for i, r in enumerate(results)
        ])

        # 3. Génération rapide basée corpus
        generation_prompt = f"""CORPUS CHAMANIQUE (Pratique Christophe Flamingo):
{context}

QUESTION: {question}

INSTRUCTIONS (MODE STRICT):
- Réponds UNIQUEMENT à partir des extraits ci-dessus
- Si l'information n'est pas dans les extraits, dis-le clairement
- Utilise la terminologie du corpus (Frères/Sœurs Jumeaux, Mondes du Bas/Milieu/Haut)
- Cite les sources quand possible

RÉPONSE:"""

        try:
            # Utiliser max_output_tokens du LLM (auto-détecté)
            with self._llm_session() as llm:
                max_tokens = getattr(llm, 'max_output_tokens', 4096)
                answer = llm.generate(
                    generation_prompt,
                    system_prompt=SYSTEM_PROMPT_STRICT,
                    temperature=0.5,
                    max_tokens=max_tokens
                )

            return {
                "answer": answer,
                "num_documents": len(results),
                "strict_mode": True,
                "refused_no_corpus": False
            }

        except Exception as e:
            logger.error(f"Erreur quick_query: {e}")
            return {
                "answer": f"Erreur lors de la génération: {e}",
                "num_documents": len(results),
                "strict_mode": True,
                "refused_no_corpus": False
            }


# Test module
if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Ajout chemin parent
    sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

    logging.basicConfig(level=logging.INFO)
    from src.core.embedding_manager import EmbeddingManager
    from src.core.vectorstore_factory import create_vectorstore_manager
    from src.core.retriever_manager import SovereignRetriever
    from src.core.llm_client import LMStudioClient

    print("=== Test ShamanicHealingGraph (MODE STRICT) ===\n")

    # Initialiser composants
    emb_manager = EmbeddingManager()
    vs_manager = create_vectorstore_manager(emb_manager)
    retriever = SovereignRetriever(vs_manager)
    llm_client = LMStudioClient()

    # Tester connexion LM Studio
    if not llm_client.test_connection():
        print("\n✗ LM Studio non accessible. Lancez LM Studio et réessayez.")
        exit(1)

    # Créer graphe (nouveau format avec retriever)
    graph = ShamanicHealingGraph(retriever, llm_client, vectorstore_manager=vs_manager)

    # Test query (interface compatible app.py)
    question = "Quels sont les animaux totems les plus fréquents dans les soins ?"
    result = graph.query(question)

    print(f"\n=== RÉSULTAT ===")
    print(f"Mode strict: {result.get('strict_mode', False)}")
    print(f"Documents récupérés: {result.get('num_documents', 0)}")
    print(f"Refus (hors corpus): {result.get('refused_no_corpus', False)}")

    print(f"\nAnimaux de Pouvoir identifiés: {len(result.get('animaux_pouvoir', {}))}")
    for animal, info in result.get('animaux_pouvoir', {}).items():
        print(f"  - {animal}: {info.get('relation_type', 'N/A')} - {info.get('etat_miroir', 'N/A')}")

    print(f"\nTypes de soins: {len(result.get('types_soins', {}))}")
    for soin, info in result.get('types_soins', {}).items():
        print(f"  - {soin}: {info.get('categorie', 'N/A')} ({info.get('monde_astral', 'N/A')})")

    print(f"\nRéponse:\n{result['answer']}")

    print("\n=== Test réussi ===")
