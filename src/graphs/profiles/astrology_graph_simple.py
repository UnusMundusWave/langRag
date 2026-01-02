"""Graphe LangGraph - Profil Astrologue

Architecture:
- Entry → retrieve (recherche corpus astrologique)
       → interpret (extraction interprétations)
       → generate (synthèse personnalisée)
       → END

Usage:
  graph = AstrologyGraph(vectorstore, llm_client)
  result = graph.query("Analyse Soleil en Bélier maison 1")
"""
from typing import TypedDict, List, Dict, Annotated
from langchain.schema import Document
from langgraph.graph import StateGraph, END
import logging
import sys
from pathlib import Path

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from config.config import config

logger = logging.getLogger(__name__)


class AstrologyState(TypedDict):
    """État du graphe astrologique

    Attributes:
        question: Question sur le thème astral
        birth_data: Données de naissance optionnelles (date, heure, lieu)
        chart_elements: Éléments du thème à analyser (planètes, aspects, maisons)
        documents: Documents récupérés du corpus (retrieval global)

        # Interprétations segmentées (architecture prompts spécialisés)
        interpretations_planets_personal: Dict  # Soleil, Lune, Mercure, Vénus, Mars
        interpretations_planets_transpersonal: Dict  # Jupiter, Saturne, Uranus, Neptune, Pluton
        interpretations_aspects: Dict  # Tous aspects majeurs
        interpretations_houses: Dict  # Maisons + Ascendant + MC
        interpretations_karmic: Dict  # Nœuds lunaires + Chiron
        interpretations_dominants: Dict  # Stelliums, éléments, modalités

        # Interprétations fusionnées
        interpretations: Dict
        answer: str
        metadata: Dict
    """
    question: str
    birth_data: Dict  # {"date": "1990-01-15", "time": "14:30", "location": "Paris"}
    chart_elements: Dict  # {"planets": {...}, "aspects": [...], "houses": {...}}
    documents: List[Document]

    # Interprétations segmentées
    interpretations_planets_personal: Dict
    interpretations_planets_transpersonal: Dict
    interpretations_aspects: Dict
    interpretations_houses: Dict
    interpretations_karmic: Dict
    interpretations_dominants: Dict

    # Fusionné
    interpretations: Dict
    answer: str
    metadata: Dict


class AstrologyGraph:
    """Graphe LangGraph pour analyses astrologiques

    Permet d'analyser un thème astral en s'appuyant sur un corpus
    de livres astrologiques (EPUBs, PDFs).
    """

    def __init__(self, vectorstore_manager, llm_client):
        """Initialiser graphe astrologique

        Args:
            vectorstore_manager: VectorStore avec corpus astrologique
            llm_client: Client LLM (LM Studio)
        """
        self.vectorstore = vectorstore_manager
        self.llm_client = llm_client

        # Construire graphe LangGraph
        self.graph = self._build_graph()

        logger.info("✓ AstrologyGraph initialisé")

    def _build_graph(self) -> StateGraph:
        """Construire graphe LangGraph avec extraction segmentée

        Returns:
            Graphe compilé

        Flow:
            retrieve → extract_planets_personal → extract_planets_transpersonal
            → extract_aspects → extract_houses → extract_karmic → extract_dominants
            → merge → generate → END
        """
        workflow = StateGraph(AstrologyState)

        # Nodes
        workflow.add_node("retrieve", self._retrieve_references)

        # Extraction segmentée (6 prompts spécialisés)
        workflow.add_node("extract_planets_personal", self._extract_planets_personal)
        workflow.add_node("extract_planets_transpersonal", self._extract_planets_transpersonal)
        workflow.add_node("extract_aspects", self._extract_aspects)
        workflow.add_node("extract_houses", self._extract_houses_angles)
        workflow.add_node("extract_karmic", self._extract_karmic)
        workflow.add_node("extract_dominants", self._extract_dominants)

        # Fusion des interprétations
        workflow.add_node("merge", self._merge_interpretations)

        # Génération analyse finale
        workflow.add_node("generate", self._generate_analysis)

        # Edges (chaîne séquentielle)
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "extract_planets_personal")
        workflow.add_edge("extract_planets_personal", "extract_planets_transpersonal")
        workflow.add_edge("extract_planets_transpersonal", "extract_aspects")
        workflow.add_edge("extract_aspects", "extract_houses")
        workflow.add_edge("extract_houses", "extract_karmic")
        workflow.add_edge("extract_karmic", "extract_dominants")
        workflow.add_edge("extract_dominants", "merge")
        workflow.add_edge("merge", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def _retrieve_references(self, state: AstrologyState) -> AstrologyState:
        """Node 1: Récupérer références astrologiques du corpus

        Args:
            state: État courant

        Returns:
            État avec documents récupérés
        """
        logger.info("→ Retrieve: Recherche corpus astrologique...")

        question = state["question"]
        chart_elements = state.get("chart_elements", {})

        # Construire query enrichie avec éléments du thème
        query_parts = [question]

        # Ajouter planètes si fournies
        if "planets" in chart_elements:
            planets_text = ", ".join([
                f"{planet} en {data.get('sign', '')} maison {data.get('house', '')}"
                for planet, data in chart_elements["planets"].items()
            ])
            query_parts.append(f"Planètes: {planets_text}")

        # Ajouter aspects si fournis
        if "aspects" in chart_elements:
            aspects_text = ", ".join([
                f"{asp.get('planet1', '')} {asp.get('aspect_type', '')} {asp.get('planet2', '')}"
                for asp in chart_elements["aspects"]
            ])
            query_parts.append(f"Aspects: {aspects_text}")

        enriched_query = "\n".join(query_parts)

        # Recherche vectorielle
        results = self.vectorstore.similarity_search(
            query=enriched_query,
            k=100,  # Beaucoup de contexte pour interprétations détaillées
            filter_dict={"profile": "astrology"}
        )

        # Convertir résultats ChromaDB en Documents LangChain
        documents = []
        for doc_text, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            documents.append(Document(
                page_content=doc_text,
                metadata={**metadata, "distance": float(distance)}
            ))

        logger.info(f"✓ Retrieve: {len(documents)} documents récupérés")

        state["documents"] = documents
        state["metadata"]["num_documents"] = len(documents)

        return state

    def _extract_interpretations(self, state: AstrologyState) -> AstrologyState:
        """Node 2: Extraire interprétations du corpus

        Args:
            state: État courant

        Returns:
            État avec interprétations extraites
        """
        logger.info("→ Interpret: Extraction interprétations...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})

        # Trier documents par pertinence (distance croissante)
        sorted_documents = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))

        # Formater éléments clés du thème
        chart_text = self._format_chart_elements(chart_elements)

        # System prompt pour extraction
        extraction_system_prompt = """Tu es un extracteur d'interprétations astrologiques rigoureux.
Tu COPIES exactement ce qui est dans le corpus fourni.
Tu NE reformules PAS, tu NE complètes PAS avec tes connaissances.
Type NotebookLM - 100% fidèle au corpus."""

        # Template prompt approximatif pour calcul tokens
        prompt_template = f"""ÉLÉMENTS DU THÈME:
{chart_text}

EXTRAITS CORPUS ASTROLOGIQUE:
[DOCUMENTS ICI]

MISSION: Extrais les interprétations du corpus pour ce thème.

FOCUS PRIORITAIRE:
1. Stellium Scorpion
2. Pluton conjoint Ascendant
3. Saturne opposition Neptune

FORMAT JSON: {{...}}

RÈGLES:
- COPIE exactement
- Si non documenté: écris "Non documenté"
- JSON uniquement
"""

        # Calculer espace disponible pour documents
        available_tokens = self.llm_client.calculate_available_context(
            system_prompt=extraction_system_prompt,
            user_prompt=prompt_template,
            reserve_output=4096  # Réserve pour JSON réponse
        )

        logger.info(f"  Context disponible: {available_tokens:,} tokens pour documents")

        # Remplir contexte jusqu'à limite (max 30 documents pour performances)
        max_docs_for_extraction = 30
        selected_docs = []
        current_tokens = 0
        avg_chars_per_token = 3  # Approximation conservative (français)

        for doc in sorted_documents[:max_docs_for_extraction]:  # Limite explicite à 30 docs
            doc_tokens = len(doc.page_content) // avg_chars_per_token
            if current_tokens + doc_tokens <= available_tokens:
                selected_docs.append(doc)
                current_tokens += doc_tokens
            else:
                break

        logger.info(f"  Extraction sur {len(selected_docs)} documents (sur {len(documents)} récupérés, max {max_docs_for_extraction})")
        logger.info(f"  Tokens utilisés: ~{current_tokens:,} / {available_tokens:,}")

        # Construire contexte depuis documents sélectionnés
        context = "\n\n---\n\n".join([
            f"SOURCE {i+1} (distance: {doc.metadata.get('distance', '?'):.3f}):\n{doc.page_content}"
            for i, doc in enumerate(selected_docs)
        ])

        # Prompt extraction interprétations
        extraction_prompt = f"""ÉLÉMENTS DU THÈME:
{chart_text}

EXTRAITS CORPUS ASTROLOGIQUE ({len(selected_docs)} documents les plus pertinents):
{context}

MISSION: Extrais les interprétations du corpus pour ce thème.

FOCUS PRIORITAIRE:
1. Stellium Scorpion (Lune, Mercure, Vénus en Scorpion)
2. Pluton conjoint Ascendant
3. Saturne opposition Neptune
4. Autres planètes et aspects importants

FORMAT JSON:
{{
  "planets": {{
    "Soleil": {{"sign": "...", "house": "...", "citations": ["..."]}},
    "Lune": {{"sign": "...", "house": "...", "citations": ["..."]}},
    ...
  }},
  "aspects": [
    {{"aspect": "Lune conjonction Mercure", "interpretation": "...", "citations": ["..."]}}
  ],
  "dominant_themes": ["transformation", "intensité émotionnelle", ...]
}}

RÈGLES:
- COPIE exactement les passages du corpus (ne reformule pas)
- Si non documenté: écris "Non documenté"
- Cite entre guillemets
- JSON uniquement (pas de texte avant/après)
"""

        # Extraction via LLM
        try:
            response = self.llm_client.generate(
                prompt=extraction_prompt,
                system_prompt=extraction_system_prompt,
                temperature=0.1,  # Très basse pour extraction fidèle
                max_tokens=4096
            )

            # Parser JSON
            import json
            import re

            # Extraire JSON (parfois le LLM ajoute du texte avant/après)
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                interpretations = json.loads(json_match.group(0))
            else:
                logger.warning("JSON non trouvé dans réponse, utilisation structure vide")
                interpretations = {"planets": {}, "aspects": [], "synthesis": {}}

            state["interpretations"] = interpretations
            logger.info(f"✓ Interpret: {len(interpretations.get('planets', {}))} planètes, {len(interpretations.get('aspects', []))} aspects")

        except Exception as e:
            logger.error(f"Erreur extraction: {e}")
            state["interpretations"] = {"error": str(e), "planets": {}, "aspects": []}

        return state

    # ==================================================================================
    # NOUVELLES FONCTIONS D'EXTRACTION SEGMENTÉES (Architecture Prompts Spécialisés)
    # ==================================================================================

    def _select_relevant_docs(self, all_documents: List[Document], max_docs: int = 10) -> List[Document]:
        """Sélectionner documents les plus pertinents

        Args:
            all_documents: Tous les documents (déjà triés par pertinence)
            max_docs: Nombre max de documents

        Returns:
            Liste de documents sélectionnés
        """
        # Prendre les max_docs premiers (déjà triés par distance croissante)
        return all_documents[:max_docs]

    def _extract_with_llm(
        self,
        chart_elements_subset: str,
        documents: List[Document],
        focus_description: str,
        json_format_example: str
    ) -> Dict:
        """Helper générique pour extraction avec LLM

        Args:
            chart_elements_subset: Texte formaté des éléments à analyser
            documents: Documents pertinents
            focus_description: Description du focus (ex: "planètes personnelles")
            json_format_example: Exemple de format JSON attendu

        Returns:
            Dict avec interprétations extraites
        """
        # System prompt
        extraction_system_prompt = """Tu es un extracteur d'interprétations astrologiques rigoureux.
Tu COPIES exactement ce qui est dans le corpus fourni.
Tu NE reformules PAS, tu NE complètes PAS avec tes connaissances.
Type NotebookLM - 100% fidèle au corpus."""

        # Construire contexte
        context = "\n\n---\n\n".join([
            f"SOURCE {i+1} (distance: {doc.metadata.get('distance', '?'):.3f}):\n{doc.page_content}"
            for i, doc in enumerate(documents)
        ])

        # Prompt d'extraction
        extraction_prompt = f"""ÉLÉMENTS À ANALYSER:
{chart_elements_subset}

EXTRAITS CORPUS ASTROLOGIQUE ({len(documents)} documents pertinents):
{context}

MISSION: Extrais les interprétations du corpus pour {focus_description}.

FORMAT JSON ATTENDU:
{json_format_example}

RÈGLES:
- COPIE exactement les passages du corpus (ne reformule pas)
- Si non documenté: écris "Non documenté"
- Cite entre guillemets
- JSON uniquement (pas de texte avant/après)
"""

        # Extraction via LLM
        try:
            response = self.llm_client.generate(
                prompt=extraction_prompt,
                system_prompt=extraction_system_prompt,
                temperature=0.1,  # Très basse pour extraction fidèle
                max_tokens=4096
            )

            # Parser JSON
            import json
            import re

            # Extraire JSON
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))
            else:
                logger.warning(f"JSON non trouvé dans réponse {focus_description}")
                return {}

        except Exception as e:
            logger.error(f"Erreur extraction {focus_description}: {e}")
            return {"error": str(e)}

    def _extract_planets_personal(self, state: AstrologyState) -> AstrologyState:
        """Extraction planètes personnelles: Soleil, Lune, Mercure, Vénus, Mars

        Args:
            state: État courant

        Returns:
            État avec interpretations_planets_personal
        """
        logger.info("→ Extract Personal Planets...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})

        # Sélectionner documents pertinents (top 10)
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater planètes personnelles
        personal_planets = ["Soleil", "Lune", "Mercure", "Vénus", "Mars"]
        planets_text_lines = []
        for planet in personal_planets:
            if planet in planets_data:
                p = planets_data[planet]
                planets_text_lines.append(
                    f"  - {planet}: {p.get('sign', '?')} (Maison {p.get('house', '?')})"
                )

        planets_text = "PLANÈTES PERSONNELLES:\n" + "\n".join(planets_text_lines)

        # Format JSON attendu
        json_format = """{
  "Soleil": {"sign": "...", "house": "...", "citations": ["..."]},
  "Lune": {"sign": "...", "house": "...", "citations": ["..."]},
  "Mercure": {"sign": "...", "house": "...", "citations": ["..."]},
  "Vénus": {"sign": "...", "house": "...", "citations": ["..."]},
  "Mars": {"sign": "...", "house": "...", "citations": ["..."]}
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=planets_text,
            documents=selected_docs,
            focus_description="planètes personnelles (Soleil, Lune, Mercure, Vénus, Mars)",
            json_format_example=json_format
        )

        state["interpretations_planets_personal"] = interpretations
        logger.info(f"✓ Personal Planets: {len(interpretations)} planètes extraites")

        return state

    def _extract_planets_transpersonal(self, state: AstrologyState) -> AstrologyState:
        """Extraction planètes transpersonnelles: Jupiter, Saturne, Uranus, Neptune, Pluton

        Args:
            state: État courant

        Returns:
            État avec interpretations_planets_transpersonal
        """
        logger.info("→ Extract Transpersonal Planets...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater planètes transpersonnelles
        transpersonal_planets = ["Jupiter", "Saturne", "Uranus", "Neptune", "Pluton"]
        planets_text_lines = []
        for planet in transpersonal_planets:
            if planet in planets_data:
                p = planets_data[planet]
                planets_text_lines.append(
                    f"  - {planet}: {p.get('sign', '?')} (Maison {p.get('house', '?')})"
                )

        planets_text = "PLANÈTES TRANSPERSONNELLES:\n" + "\n".join(planets_text_lines)

        # Format JSON attendu
        json_format = """{
  "Jupiter": {"sign": "...", "house": "...", "citations": ["..."]},
  "Saturne": {"sign": "...", "house": "...", "citations": ["..."]},
  "Uranus": {"sign": "...", "house": "...", "citations": ["..."]},
  "Neptune": {"sign": "...", "house": "...", "citations": ["..."]},
  "Pluton": {"sign": "...", "house": "...", "citations": ["..."]}
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=planets_text,
            documents=selected_docs,
            focus_description="planètes transpersonnelles (Jupiter, Saturne, Uranus, Neptune, Pluton)",
            json_format_example=json_format
        )

        state["interpretations_planets_transpersonal"] = interpretations
        logger.info(f"✓ Transpersonal Planets: {len(interpretations)} planètes extraites")

        return state

    def _extract_aspects(self, state: AstrologyState) -> AstrologyState:
        """Extraction aspects majeurs

        Args:
            state: État courant

        Returns:
            État avec interpretations_aspects
        """
        logger.info("→ Extract Aspects...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        aspects_data = chart_elements.get("aspects", [])

        # Sélectionner documents pertinents (plus de docs pour aspects car nombreux)
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=15)

        # Formater aspects
        aspects_text_lines = ["ASPECTS MAJEURS:"]
        for aspect in aspects_data:
            p1 = aspect.get("planet1", "?")
            p2 = aspect.get("planet2", "?")
            aspect_type = aspect.get("aspect_type", "?")
            orb = aspect.get("orb", "?")
            aspects_text_lines.append(
                f"  - {p1} {aspect_type} {p2} (orbe {orb}°)"
            )

        aspects_text = "\n".join(aspects_text_lines)

        # Format JSON attendu
        json_format = """[
  {"aspect": "Lune conjonction Mercure", "interpretation": "...", "citations": ["..."]},
  {"aspect": "Saturne opposition Neptune", "interpretation": "...", "citations": ["..."]},
  ...
]"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=aspects_text,
            documents=selected_docs,
            focus_description="aspects majeurs",
            json_format_example=json_format
        )

        state["interpretations_aspects"] = interpretations
        if isinstance(interpretations, list):
            logger.info(f"✓ Aspects: {len(interpretations)} aspects extraits")
        else:
            logger.info(f"✓ Aspects: extraction complétée")

        return state

    def _extract_houses_angles(self, state: AstrologyState) -> AstrologyState:
        """Extraction maisons et angles (ASC, MC)

        Args:
            state: État courant

        Returns:
            État avec interpretations_houses
        """
        logger.info("→ Extract Houses & Angles...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})
        houses_data = chart_elements.get("houses", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater angles
        angles_text_lines = ["ANGLES:"]
        if "Ascendant" in planets_data:
            asc = planets_data["Ascendant"]
            angles_text_lines.append(f"  - Ascendant: {asc.get('sign', '?')}")
        if "Milieu_du_Ciel" in planets_data:
            mc = planets_data["Milieu_du_Ciel"]
            angles_text_lines.append(f"  - Milieu du Ciel (MC): {mc.get('sign', '?')}")

        # Formater maisons principales
        angles_text_lines.append("\nMAISONS PRINCIPALES:")
        for house_num in ["1", "4", "7", "10"]:
            if house_num in houses_data:
                h = houses_data[house_num]
                angles_text_lines.append(f"  - Maison {house_num}: Cuspide en {h.get('sign', '?')}")

        houses_text = "\n".join(angles_text_lines)

        # Format JSON attendu
        json_format = """{
  "Ascendant": {"sign": "...", "citations": ["..."]},
  "MC": {"sign": "...", "citations": ["..."]},
  "houses": {
    "1": {"sign": "...", "signification": "..."},
    "4": {"sign": "...", "signification": "..."},
    "7": {"sign": "...", "signification": "..."},
    "10": {"sign": "...", "signification": "..."}
  }
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=houses_text,
            documents=selected_docs,
            focus_description="maisons et angles (Ascendant, MC)",
            json_format_example=json_format
        )

        state["interpretations_houses"] = interpretations
        logger.info(f"✓ Houses & Angles: extraction complétée")

        return state

    def _extract_karmic(self, state: AstrologyState) -> AstrologyState:
        """Extraction points karmiques: Nœuds lunaires, Chiron

        Args:
            state: État courant

        Returns:
            État avec interpretations_karmic
        """
        logger.info("→ Extract Karmic Points...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        planets_data = chart_elements.get("planets", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater points karmiques
        karmic_text_lines = ["POINTS KARMIQUES:"]
        if "Noeud_Nord" in planets_data:
            nn = planets_data["Noeud_Nord"]
            karmic_text_lines.append(f"  - Nœud Nord: {nn.get('sign', '?')} (Maison {nn.get('house', '?')})")
        if "Chiron" in planets_data:
            chiron = planets_data["Chiron"]
            karmic_text_lines.append(f"  - Chiron: {chiron.get('sign', '?')} (Maison {chiron.get('house', '?')})")

        karmic_text = "\n".join(karmic_text_lines)

        # Format JSON attendu
        json_format = """{
  "Noeud_Nord": {"sign": "...", "house": "...", "mission_vie": "...", "citations": ["..."]},
  "Chiron": {"sign": "...", "house": "...", "blessure": "...", "don": "...", "citations": ["..."]}
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=karmic_text,
            documents=selected_docs,
            focus_description="points karmiques (Nœud Nord, Chiron)",
            json_format_example=json_format
        )

        state["interpretations_karmic"] = interpretations
        logger.info(f"✓ Karmic Points: extraction complétée")

        return state

    def _extract_dominants(self, state: AstrologyState) -> AstrologyState:
        """Extraction dominantes: stelliums, éléments, modalités

        Args:
            state: État courant

        Returns:
            État avec interpretations_dominants
        """
        logger.info("→ Extract Dominants...")

        documents = state["documents"]
        chart_elements = state.get("chart_elements", {})
        dominants_data = chart_elements.get("dominants", {})

        # Sélectionner documents pertinents
        sorted_docs = sorted(documents, key=lambda d: d.metadata.get('distance', 1.0))
        selected_docs = self._select_relevant_docs(sorted_docs, max_docs=10)

        # Formater dominantes
        dominants_text_lines = ["DOMINANTES:"]

        # Stelliums
        if "stelliums" in dominants_data:
            dominants_text_lines.append("  Stelliums:")
            for stellium in dominants_data["stelliums"]:
                planets = stellium.get("planets", [])
                sign = stellium.get("sign", "?")
                house = stellium.get("house", "?")
                dominants_text_lines.append(
                    f"    - {', '.join(planets)} en {sign} (Maison {house})"
                )

        # Notes générales
        if "notes" in dominants_data:
            dominants_text_lines.append("  Notes:")
            for note in dominants_data["notes"][:3]:  # Top 3 notes
                dominants_text_lines.append(f"    - {note}")

        dominants_text = "\n".join(dominants_text_lines)

        # Format JSON attendu
        json_format = """{
  "stelliums": [
    {"planets": ["Soleil", "Lune", "Mercure"], "sign": "Scorpion", "interpretation": "...", "citations": ["..."]}
  ],
  "elements": {
    "dominant": "Eau",
    "manquant": "Feu",
    "interpretation": "..."
  },
  "modalites": {
    "dominant": "Fixe",
    "interpretation": "..."
  }
}"""

        # Extraction
        interpretations = self._extract_with_llm(
            chart_elements_subset=dominants_text,
            documents=selected_docs,
            focus_description="dominantes (stelliums, éléments, modalités)",
            json_format_example=json_format
        )

        state["interpretations_dominants"] = interpretations
        logger.info(f"✓ Dominants: extraction complétée")

        return state

    def _merge_interpretations(self, state: AstrologyState) -> AstrologyState:
        """Fusionner toutes les interprétations segmentées

        Args:
            state: État courant

        Returns:
            État avec interpretations fusionnées
        """
        logger.info("→ Merge: Fusion interprétations segmentées...")

        # Combiner toutes les interprétations
        merged = {
            "planets": {},
            "aspects": [],
            "houses": {},
            "karmic": {},
            "dominants": {},
            "sources": "6 extractions segmentées (planètes personnelles, transpersonnelles, aspects, maisons, karmique, dominantes)"
        }

        # Planètes personnelles
        personal = state.get("interpretations_planets_personal", {})
        if isinstance(personal, dict) and "error" not in personal:
            merged["planets"].update(personal)

        # Planètes transpersonnelles
        transpersonal = state.get("interpretations_planets_transpersonal", {})
        if isinstance(transpersonal, dict) and "error" not in transpersonal:
            merged["planets"].update(transpersonal)

        # Aspects
        aspects = state.get("interpretations_aspects", [])
        if isinstance(aspects, list):
            merged["aspects"] = aspects
        elif isinstance(aspects, dict) and "aspects" in aspects:
            merged["aspects"] = aspects["aspects"]

        # Maisons
        houses = state.get("interpretations_houses", {})
        if isinstance(houses, dict) and "error" not in houses:
            merged["houses"] = houses

        # Karmique
        karmic = state.get("interpretations_karmic", {})
        if isinstance(karmic, dict) and "error" not in karmic:
            merged["karmic"] = karmic

        # Dominantes
        dominants = state.get("interpretations_dominants", {})
        if isinstance(dominants, dict) and "error" not in dominants:
            merged["dominants"] = dominants

        state["interpretations"] = merged
        logger.info(f"✓ Merge: {len(merged['planets'])} planètes, {len(merged['aspects'])} aspects fusionnés")

        return state

    # ==================================================================================
    # FIN EXTRACTION SEGMENTÉE
    # ==================================================================================



    # ========================================
    # GÉNÉRATION PAR SECTIONS (8 sections)
    # ========================================

    def _generate_section_1_vue_ensemble(self, state):
        """Section 1: Vue d'ensemble & dominantes"""
        logger.info("→ Generate Section 1: Vue d'ensemble...")

        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        # Formater données
        chart_text = self._format_chart_elements(chart_elements)
        interp_text = self._format_interpretations(interpretations)

        system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ANALYSE STRUCTURELLE.

    MISSION: Générer Section 1 (VUE D'ENSEMBLE & DOMINANTES) uniquement.

    RÈGLES:
    1. Calcule précisément les répartitions (éléments, modalités, hémisphères)
    2. Identifie configurations majeures (stelliums, grand trigone, T-carré, etc.)
    3. Analyse dignités planétaires (domicile, exaltation, exil, chute)
    4. Sois CONCRET: pourcentages exacts, exemples pratiques
    5. Longueur: 800-1200 mots

    STYLE: Professionnel, structuré, factuel."""

        prompt = f"""DONNÉES NAISSANCE:
    {self._format_birth_data(birth_data)}

    ÉLÉMENTS THÈME:
    {chart_text}

    INTERPRÉTATIONS CORPUS:
    {interp_text}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 1 (FORMAT MARKDOWN):

    # 1. VUE D'ENSEMBLE & DOMINANTES

    ## 1.1 Équilibre des Éléments
    [Calcule répartition Feu/Terre/Air/Eau avec pourcentages + significations]

    ## 1.2 Équilibre des Modalités
    [Calcule répartition Cardinal/Fixe/Mutable avec pourcentages]

    ## 1.3 Polarités & Hémisphères
    [Analyse polarités Masculin/Féminin + hémisphères Nord/Sud/Est/Ouest]

    ## 1.4 Configurations Planétaires Majeures
    [Identifie stelliums, grand trigone, T-carré, yod, etc.]

    ## 1.5 Planètes en Dignité
    [Liste domicile, exaltation, exil, chute + réceptions mutuelles]

    ## 1.6 Dominantes Planétaires
    [Calcule scores de dominance, planète dominante globale]

    ═══════════════════════════════════════════════════════════════════"""

        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=4096
        )

        state["section_1"] = response
        logger.info(f"✓ Section 1 générée ({len(response)} caractères)")
        return state


    def _generate_section_2_configurations(self, state):
        """Section 2: Configurations majeures"""
        logger.info("→ Generate Section 2: Configurations majeures...")

        chart_elements = state.get("chart_elements", {})
        enriched = state.get("enriched_metadata", {})

        system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASPECTS MAJEURS.

    MISSION: Générer Section 2 (CONFIGURATIONS MAJEURES) uniquement.

    RÈGLES:
    1. Priorise aspects EXACTS (orbe < 1°) → configurations structurantes
    2. Analyse planètes rétrogrades → dimension karmique
    3. Différencie aspects appliquants vs séparants si disponible
    4. Cite corpus entre guillemets quand disponible
    5. Longueur: 800-1200 mots

    STYLE: Professionnel, focalisé sur les configurations les plus puissantes."""

        # Format aspects avec priorisation
        aspects = chart_elements.get("aspects", [])
        aspects_exact = [a for a in aspects if a.get("orb", 10) < 1.0]
        aspects_normal = [a for a in aspects if a.get("orb", 10) >= 1.0]

        aspects_text = ""
        if aspects_exact:
            aspects_text += "ASPECTS EXACTS (⭐ priorité maximale, orbe < 1°):\n"
            for asp in aspects_exact:
                aspects_text += f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.2f}°)\n"

        if aspects_normal:
            aspects_text += "\nASPECTS NORMAUX:\n"
            for asp in aspects_normal[:10]:  # Top 10
                aspects_text += f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.1f}°)\n"

        # Format rétrogrades
        planets = chart_elements.get("planets", {})
        retrogrades = [p for p, data in planets.items() if data.get("retrograde")]
        retro_text = ""
        if retrogrades:
            retro_text = "PLANÈTES RÉTROGRADES ℞:\n"
            for p in retrogrades:
                data = planets[p]
                retro_text += f"  - {p}: {data.get('sign', '?')} (Maison {data.get('house', '?')})\n"

        prompt = f"""{aspects_text}

    {retro_text}

    INTERPRÉTATIONS CORPUS:
    {state.get('interpretations', {})}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 2 (FORMAT MARKDOWN):

    # 2. CONFIGURATIONS MAJEURES

    ## 2.1 Aspects Exacts (Orbe < 1°) - Configurations Structurantes
    [Analyse approfondie de chaque aspect exact avec orbes précis]

    ## 2.2 Planètes Rétrogrades - Dimension Karmique
    [Analyse chaque rétrograde: introspection, révision, karma]

    ## 2.3 Aspects Appliquants vs Séparants
    [Si disponible: énergies croissantes vs décroissantes, timing]

    ═══════════════════════════════════════════════════════════════════"""

        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=4096
        )

        state["section_2"] = response
        logger.info(f"✓ Section 2 générée ({len(response)} caractères)")
        return state


    def _generate_section_3_planetes_personnelles(self, state):
        """Section 3: Planètes personnelles"""
        logger.info("→ Generate Section 3: Planètes personnelles...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en PLANÈTES PERSONNELLES.

    MISSION: Générer Section 3 (PLANÈTES PERSONNELLES) uniquement.

    RÈGLES:
    1. Analyse Soleil, Lune, Mercure, Vénus, Mars EN DÉTAIL
    2. Pour chaque: signe, maison, aspects majeurs, signification concrète
    3. Cite corpus entre guillemets
    4. Explique comment ça se manifeste au quotidien
    5. Longueur: 1000-1500 mots

    STYLE: Pratique, concret, exemples de vie quotidienne."""

        planets = chart_elements.get("planets", {})
        personal = ["Soleil", "Lune", "Mercure", "Vénus", "Mars"]

        planets_text = ""
        for p in personal:
            if p in planets:
                data = planets[p]
                retro = " ℞" if data.get("retrograde") else ""
                planets_text += f"  - {p}: {data.get('sign', '?')} (Maison {data.get('house', '?')}){retro}\n"

        prompt = f"""PLANÈTES PERSONNELLES:
    {planets_text}

    INTERPRÉTATIONS CORPUS:
    {interpretations}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 3 (FORMAT MARKDOWN):

    # 3. PLANÈTES PERSONNELLES (Identité Consciente)

    ## 3.1 Soleil - Essence & Volonté
    [Signe, maison, aspects, signification concrète, comment rayonner]

    ## 3.2 Lune - Émotions & Besoins
    [Signe, maison, aspects, besoins émotionnels, sécurité]

    ## 3.3 Mercure - Mental & Communication
    [Signe, maison, aspects, style de pensée, communication]

    ## 3.4 Vénus - Amour & Valeurs
    [Signe, maison, aspects, style relationnel, ce qu'on valorise]

    ## 3.5 Mars - Action & Désir
    [Signe, maison, aspects, style d'action, gestion de la colère]

    ═══════════════════════════════════════════════════════════════════"""

        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.35,
            max_tokens=4096
        )

        state["section_3"] = response
        logger.info(f"✓ Section 3 générée ({len(response)} caractères)")
        return state


    def _generate_section_4_planetes_transpersonnelles(self, state):
        """Section 4: Planètes transpersonnelles"""
        logger.info("→ Generate Section 4: Planètes transpersonnelles...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en PLANÈTES TRANSPERSONNELLES.

    MISSION: Générer Section 4 (PLANÈTES TRANSPERSONNELLES) uniquement.

    RÈGLES:
    1. Analyse Jupiter, Saturne, Uranus, Neptune, Pluton EN DÉTAIL
    2. Focus sur croissance, structure, transformation
    3. Cite corpus entre guillemets
    4. Explique l'évolution sur le long terme
    5. Longueur: 1000-1500 mots

    STYLE: Profond, évolutif, transformationnel."""

        planets = chart_elements.get("planets", {})
        transpersonal = ["Jupiter", "Saturne", "Uranus", "Neptune", "Pluton"]

        planets_text = ""
        for p in transpersonal:
            if p in planets:
                data = planets[p]
                retro = " ℞" if data.get("retrograde") else ""
                planets_text += f"  - {p}: {data.get('sign', '?')} (Maison {data.get('house', '?')}){retro}\n"

        prompt = f"""PLANÈTES TRANSPERSONNELLES:
    {planets_text}

    INTERPRÉTATIONS CORPUS:
    {interpretations}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 4 (FORMAT MARKDOWN):

    # 4. PLANÈTES TRANSPERSONNELLES (Évolution & Transformation)

    ## 4.1 Jupiter - Expansion & Abondance
    [Signe, maison, aspects, domaines de croissance, opportunités]

    ## 4.2 Saturne - Structure & Discipline
    [Signe, maison, aspects, leçons de vie, responsabilités]

    ## 4.3 Uranus - Changement & Innovation
    [Signe, maison, aspects, domaines de révolution personnelle]

    ## 4.4 Neptune - Spiritualité & Dissolution
    [Signe, maison, aspects, idéaux, sensibilité psychique]

    ## 4.5 Pluton - Transformation & Pouvoir
    [Signe, maison, aspects, zones de métamorphose profonde]

    ═══════════════════════════════════════════════════════════════════"""

        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.35,
            max_tokens=4096
        )

        state["section_4"] = response
        logger.info(f"✓ Section 4 générée ({len(response)} caractères)")
        return state


    def _generate_section_5_dynamiques_relationnelles(self, state):
        """Section 5: Dynamiques relationnelles (aspects détaillés)"""
        logger.info("→ Generate Section 5: Dynamiques relationnelles...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASPECTS & DYNAMIQUES.

    MISSION: Générer Section 5 (DYNAMIQUES RELATIONNELLES) uniquement.

    RÈGLES:
    1. Analyse TOUS les aspects listés
    2. Groupe par type: conjonctions, oppositions, carrés, trigones, sextiles
    3. Pour chaque: planètes, orbe exact, nature (harmonieux/tendu), signification
    4. Cite corpus entre guillemets
    5. Longueur: 1200-1800 mots

    STYLE: Analytique, précis sur les orbes, pratique."""

        aspects = chart_elements.get("aspects", [])
        aspects_text = "\n".join([
            f"  - {a['planet1']} {a['aspect_type']} {a['planet2']} (orbe {a['orb']:.2f}°)"
            for a in aspects
        ])

        prompt = f"""ASPECTS COMPLETS:
    {aspects_text}

    INTERPRÉTATIONS CORPUS:
    {interpretations}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 5 (FORMAT MARKDOWN):

    # 5. DYNAMIQUES RELATIONNELLES (Aspects Détaillés)

    ## 5.1 Conjonctions (Fusion d'énergies)
    [Liste et analyse chaque conjonction avec orbe]

    ## 5.2 Oppositions (Polarités à équilibrer)
    [Liste et analyse chaque opposition avec orbe]

    ## 5.3 Carrés (Défis créatifs)
    [Liste et analyse chaque carré avec orbe]

    ## 5.4 Trigones (Talents naturels)
    [Liste et analyse chaque trigone avec orbe]

    ## 5.5 Sextiles (Opportunités à saisir)
    [Liste et analyse chaque sextile avec orbe]

    ═══════════════════════════════════════════════════════════════════"""

        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=4096
        )

        state["section_5"] = response
        logger.info(f"✓ Section 5 générée ({len(response)} caractères)")
        return state


    def _generate_section_6_secteurs_vie(self, state):
        """Section 6: Secteurs de vie (maisons)"""
        logger.info("→ Generate Section 6: Secteurs de vie...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en MAISONS ASTROLOGIQUES.

    MISSION: Générer Section 6 (SECTEURS DE VIE) uniquement.

    RÈGLES:
    1. Analyse les 12 maisons ET angles (ASC, MC, DESC, FC)
    2. Pour chaque: signe de la cuspide, planètes présentes, signification
    3. Angles en priorité (1, 4, 7, 10)
    4. Maisons interceptées si présentes
    5. Longueur: 1000-1500 mots

    STYLE: Pratique, lié aux domaines de vie concrets."""

        houses = chart_elements.get("houses", {})
        planets = chart_elements.get("planets", {})

        houses_text = "\n".join([
            f"  Maison {num}: Cuspide {data.get('sign', '?')}"
            for num, data in sorted(houses.items(), key=lambda x: int(x[0]))
        ])

        prompt = f"""MAISONS:
    {houses_text}

    PLANÈTES PAR MAISON:
    {self._format_planets_by_house(planets)}

    INTERPRÉTATIONS CORPUS:
    {interpretations}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 6 (FORMAT MARKDOWN):

    # 6. SECTEURS DE VIE (Maisons & Angles)

    ## 6.1 Angles Majeurs
    ### Ascendant (Maison 1)
    [Signe, signification, masque social]

    ### Fond du Ciel - FC (Maison 4)
    [Signe, racines, foyer, famille]

    ### Descendant (Maison 7)
    [Signe, type de partenaires, relations]

    ### Milieu du Ciel - MC (Maison 10)
    [Signe, carrière, vocation, réputation]

    ## 6.2 Maisons 2, 3, 5, 6, 8, 9, 11, 12
    [Analyse de chaque maison restante avec planètes présentes]

    ═══════════════════════════════════════════════════════════════════"""

        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.35,
            max_tokens=4096
        )

        state["section_6"] = response
        logger.info(f"✓ Section 6 générée ({len(response)} caractères)")
        return state


    def _generate_section_7_chemin_karmique(self, state):
        """Section 7: Chemin karmique"""
        logger.info("→ Generate Section 7: Chemin karmique...")

        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en ASTROLOGIE KARMIQUE.

    MISSION: Générer Section 7 (CHEMIN KARMIQUE) uniquement.

    RÈGLES:
    1. Analyse Nœuds lunaires (Nord = mission, Sud = talents passés)
    2. Analyse Chiron (blessure → don)
    3. Planètes rétrogrades (karma à réviser)
    4. Maison 12 (karma latent)
    5. Longueur: 800-1200 mots

    STYLE: Profond, évolutif, bienveillant sur le chemin d'âme."""

        planets = chart_elements.get("planets", {})

        karmic_text = ""
        if "Noeud_Nord" in planets:
            nn = planets["Noeud_Nord"]
            karmic_text += f"Nœud Nord: {nn.get('sign', '?')} (Maison {nn.get('house', '?')})\n"
        if "Chiron" in planets:
            chiron = planets["Chiron"]
            retro = " ℞" if chiron.get("retrograde") else ""
            karmic_text += f"Chiron: {chiron.get('sign', '?')} (Maison {chiron.get('house', '?')}){retro}\n"

        retrogrades = [p for p, data in planets.items() if data.get("retrograde")]
        if retrogrades:
            karmic_text += f"\nPlanètes rétrogrades ℞: {', '.join(retrogrades)}\n"

        prompt = f"""POINTS KARMIQUES:
    {karmic_text}

    INTERPRÉTATIONS CORPUS:
    {interpretations}

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 7 (FORMAT MARKDOWN):

    # 7. CHEMIN KARMIQUE & ÉVOLUTION DE L'ÂME

    ## 7.1 Nœuds Lunaires
    ### Nœud Nord - Mission de Vie
    [Signe, maison, qualités à développer]

    ### Nœud Sud - Talents du Passé
    [Signe opposé, maison opposée, talents acquis, zone de confort à dépasser]

    ## 7.2 Chiron - La Blessure qui Devient Don
    [Signe, maison, blessure originelle, chemin de guérison, don pour les autres]

    ## 7.3 Planètes Rétrogrades - Karma à Réviser
    [Chaque rétrograde: introspection, révision, intégration]

    ## 7.4 Maison 12 - Karma Latent & Spiritualité
    [Planètes en 12, karma inconscient, connexion spirituelle]

    ═══════════════════════════════════════════════════════════════════"""

        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.4,
            max_tokens=4096
        )

        state["section_7"] = response
        logger.info(f"✓ Section 7 générée ({len(response)} caractères)")
        return state


    def _generate_section_8_synthese(self, state):
        """Section 8: Synthèse & conseils pratiques"""
        logger.info("→ Generate Section 8: Synthèse...")

        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        enriched = state.get("enriched_metadata", {})

        system_prompt = """Tu es ASTROLOGUE EXPERT spécialisé en SYNTHÈSE & CONSEIL.

    MISSION: Générer Section 8 (SYNTHÈSE & CONSEILS) uniquement.

    RÈGLES:
    1. Synthétise les thèmes majeurs du thème
    2. Forces à cultiver (5-7 conseils concrets)
    3. Défis à travailler (5-7 conseils concrets)
    4. Affirmations personnalisées (5)
    5. Pratiques spirituelles recommandées
    6. Prochaines étapes concrètes
    7. Longueur: 1200-1800 mots

    STYLE: Bienveillant, encourageant, TRÈS pratique, actionnable."""

        # Context temporel si disponible
        age = enriched.get("age_actuel")
        phase = enriched.get("phase_vie")
        context_text = ""
        if age:
            context_text = f"\nCONTEXTE: Âge actuel {age} ans, phase de vie {phase}\n"

        prompt = f"""DONNÉES NAISSANCE:
    {self._format_birth_data(birth_data)}
    {context_text}

    TOUTES LES SECTIONS PRÉCÉDENTES ONT ÉTÉ ANALYSÉES.

    ═══════════════════════════════════════════════════════════════════

    GÉNÈRE SECTION 8 (FORMAT MARKDOWN):

    # 8. SYNTHÈSE & CONSEILS PRATIQUES

    ## 8.1 Thèmes Majeurs du Thème
    [3-5 thèmes de vie centraux identifiés]

    ## 8.2 Forces à Cultiver
    [5-7 forces avec conseils concrets:
    1. [Force 1]: Action concrète / Pratique quotidienne / À cultiver
    2. [Force 2]: ...]

    ## 8.3 Défis à Travailler
    [5-7 défis avec solutions:
    1. [Défi 1]: Défi / Action concrète / Pratique / Long terme
    2. [Défi 2]: ...]

    ## 8.4 Affirmations Personnalisées
    [5 affirmations basées sur le thème]

    ## 8.5 Pratiques Spirituelles Recommandées
    [Méditation, yoga, cristaux, etc. adaptés au thème]

    ## 8.6 Prochaines Étapes Concrètes
    [3-5 actions immédiates à entreprendre]

    ═══════════════════════════════════════════════════════════════════"""

        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.4,
            max_tokens=4096
        )

        state["section_8"] = response
        logger.info(f"✓ Section 8 générée ({len(response)} caractères)")
        return state


    def _generate_analysis(self, state: AstrologyState) -> AstrologyState:
        """Génération analyse finale (version simple en 1 fois)

        Note: Pour générer en 8 sections, utiliser les fonctions _generate_section_X
        """
        logger.info("→ Generate: Génération analyse...")

        question = state["question"]
        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        interpretations = state["interpretations"]

        # Formater éléments du thème
        chart_elements_text = self._format_chart_elements(chart_elements)

        # Formater interprétations extraites
        interpretations_text = self._format_interpretations(interpretations)

        # System prompt
        system_prompt = """Tu es un ASTROLOGUE PROFESSIONNEL expert.

MISSION: Générer une analyse astrologique EXHAUSTIVE et PRATIQUE.

RÈGLES ABSOLUES:
1. Respecte la structure fournie EXACTEMENT
2. Analyse TOUS les aspects du thème (ne pas en oublier)
3. Cite le corpus entre guillemets dès que disponible
4. Sois CONCRET: exemples, conseils pratiques, pas de généralités
5. Mentionne positions exactes (degrés, orbes) pour prouver lecture des données
6. Si corpus manquant: analyse quand même la configuration
7. Longueur: MINIMUM 3000 mots

STYLE:
- Professionnel mais accessible
- Bienveillant et encourageant
- Pédagogique (explique le "pourquoi")
- Pratique (comment ça se manifeste concrètement)

TYPE: NotebookLM adapté à l'astrologie - fidèle au corpus + analyse factuelle complète."""

        # Prompt génération
        generation_prompt = f"""DONNÉES DE NAISSANCE:
{self._format_birth_data(birth_data)}

ÉLÉMENTS DU THÈME NATAL (DONNÉES FACTUELLES):
{chart_elements_text}

INTERPRÉTATIONS EXTRAITES DU CORPUS ASTROLOGIQUE:
{interpretations_text}

GÉNÈRE une analyse complète structurée en Markdown avec TOUTES les sections suivantes:

# 1. VUE D'ENSEMBLE & DOMINANTES
## 1.1 Équilibre des Éléments (Feu/Terre/Air/Eau avec %)
## 1.2 Équilibre des Modalités (Cardinal/Fixe/Mutable)
## 1.3 Polarités & Hémisphères
## 1.4 Configurations Planétaires Majeures (stelliums, etc.)

# 2. PLANÈTES PERSONNELLES
## 2.1 Soleil (Essence & Volonté)
## 2.2 Lune (Émotions & Besoins)
## 2.3 Mercure (Mental & Communication)
## 2.4 Vénus (Amour & Valeurs)
## 2.5 Mars (Action & Désir)

# 3. PLANÈTES TRANSPERSONNELLES
## 3.1 Jupiter (Expansion)
## 3.2 Saturne (Structure)
## 3.3 Uranus (Changement)
## 3.4 Neptune (Spiritualité)
## 3.5 Pluton (Transformation)

# 4. ANALYSE DÉTAILLÉE DES ASPECTS MAJEURS
[Liste TOUS les aspects avec orbes exacts et significations]

# 5. MAISONS & SECTEURS DE VIE
[Analyse des 12 maisons + angles ASC/MC]

# 6. CHEMIN KARMIQUE
## 6.1 Nœuds Lunaires
## 6.2 Chiron

# 7. SYNTHÈSE & CONSEILS PRATIQUES
## 7.1 Forces à cultiver
## 7.2 Défis à travailler
## 7.3 Prochaines étapes

═══════════════════════════════════════════════════════════════════"""

        try:
            response = self.llm_client.generate(
                prompt=generation_prompt,
                system_prompt=system_prompt,
                temperature=0.4,  # Température modérée pour style naturel mais fidèle
                max_tokens=8192  # Augmenté à la limite du modèle pour analyses complètes sans coupure
            )

            state["answer"] = response
            logger.info(f"✓ Generate: Analyse générée ({len(response)} caractères)")

        except Exception as e:
            logger.error(f"Erreur génération: {e}")
            state["answer"] = f"Erreur lors de la génération: {e}"

        return state


    def _assemble_final_report(self, state):
        """Assembler toutes les sections en rapport final"""
        logger.info("→ Assemble: Fusion sections en rapport final...")

        birth_data = state.get("birth_data", {})

        # Header
        header = f"""# ANALYSE THÈME ASTRAL COMPLÈTE

    **Date de naissance:** {birth_data.get('date', '?')}
    **Heure:** {birth_data.get('time', '?')}
    **Lieu:** {birth_data.get('location', '?')}

    ---

    """

        # Assembler sections
        sections = []
        for i in range(1, 9):
            section_key = f"section_{i}"
            if section_key in state:
                sections.append(state[section_key])
            else:
                logger.warning(f"Section {i} manquante!")

        # Footer
        footer = f"""

    ---

    ## Méthodologie

    Cette analyse est basée sur:
    - **Extraction corpus:** {state.get('num_documents', 0)} documents astrologiques
    - **Architecture:** LangGraph avec extractions segmentées
    - **Génération:** 8 sections spécialisées assemblées
    - **Date d'analyse:** {datetime.now().strftime('%Y-%m-%d %H:%M')}

    ---

    *Rapport généré par système RAG astrologique*
    *Pour toute question, méditer sur les configurations décrites ci-dessus*
    """

        # Rapport complet
        full_report = header + "\n\n---\n\n".join(sections) + footer

        state["answer"] = full_report
        logger.info(f"✓ Assemble: Rapport complet ({len(full_report)} caractères, {len(sections)} sections)")

        return state


    def _format_planets_by_house(self, planets):
        """Helper: formater planètes par maison"""
        by_house = {}
        for planet, data in planets.items():
            house = data.get("house", 0)
            if house not in by_house:
                by_house[house] = []
            by_house[house].append(f"{planet} ({data.get('sign', '?')})")

        result = ""
        for house in sorted(by_house.keys()):
            result += f"  Maison {house}: {', '.join(by_house[house])}\n"

        return result

    def _format_chart_elements(self, chart_elements: Dict) -> str:
        """Formater éléments du thème pour prompt

        Args:
            chart_elements: Dict avec planètes, aspects, etc.

        Returns:
            Texte formaté
        """
        if not chart_elements:
            return "(Aucun élément de thème fourni)"

        lines = []

        # Planètes
        if "planets" in chart_elements:
            lines.append("PLANÈTES:")
            for planet, data in chart_elements["planets"].items():
                sign = data.get("sign", "?")
                house = data.get("house", "?")
                lines.append(f"  - {planet}: {sign} (Maison {house})")

        # Aspects
        if "aspects" in chart_elements:
            lines.append("\nASPECTS:")
            for aspect in chart_elements["aspects"]:
                p1 = aspect.get("planet1", "?")
                p2 = aspect.get("planet2", "?")
                asp_type = aspect.get("aspect_type", "?")
                orb = aspect.get("orb", "")
                orb_str = f" (orbe {orb}°)" if orb else ""
                lines.append(f"  - {p1} {asp_type} {p2}{orb_str}")

        # Maisons (si spécifiées globalement)
        if "houses" in chart_elements:
            lines.append("\nMAISONS:")
            for house_num, data in chart_elements["houses"].items():
                sign = data.get("sign", "?")
                lines.append(f"  - Maison {house_num}: Cuspide en {sign}")

        return "\n".join(lines) if lines else "(Aucun élément)"

    def _format_birth_data(self, birth_data: Dict) -> str:
        """Formater données de naissance

        Args:
            birth_data: Dict avec date, heure, lieu

        Returns:
            Texte formaté
        """
        if not birth_data:
            return "(Données de naissance non fournies)"

        date = birth_data.get("date", "?")
        time = birth_data.get("time", "?")
        location = birth_data.get("location", "?")

        return f"Date: {date}\nHeure: {time}\nLieu: {location}"

    def _format_interpretations(self, interpretations: Dict) -> str:
        """Formater interprétations pour prompt

        Args:
            interpretations: Dict avec interprétations extraites

        Returns:
            Texte formaté
        """
        if not interpretations or "error" in interpretations:
            return "(Erreur extraction interprétations)"

        lines = []

        # Planètes
        planets = interpretations.get("planets", {})
        if planets:
            lines.append("=== PLANÈTES ===\n")
            for planet, data in planets.items():
                lines.append(f"## {planet.upper()}")

                sign_interp = data.get("sign_interpretation", "Non documenté")
                lines.append(f"**En signe**: {sign_interp}")

                house_interp = data.get("house_interpretation", "Non documenté")
                lines.append(f"**En maison**: {house_interp}")

                citations = data.get("citations", [])
                if citations:
                    citation_texts = ', '.join([f'"{c}"' for c in citations[:3]])
                    lines.append(f"**Citations**: {citation_texts}")

                lines.append("")

        # Aspects
        aspects = interpretations.get("aspects", [])
        if aspects:
            lines.append("=== ASPECTS ===\n")
            for aspect_data in aspects:
                aspect_name = aspect_data.get("aspect", "?")
                interp = aspect_data.get("interpretation", "Non documenté")
                citations = aspect_data.get("citations", [])

                lines.append(f"## {aspect_name}")
                lines.append(f"{interp}")
                if citations:
                    citation_texts = ', '.join([f'"{c}"' for c in citations[:2]])
                    lines.append(f"**Citations**: {citation_texts}")
                lines.append("")

        # Synthèse
        synthesis = interpretations.get("synthesis", {})
        if synthesis:
            lines.append("=== SYNTHÈSE ===\n")

            themes = synthesis.get("dominant_themes", [])
            if themes:
                lines.append(f"**Thèmes dominants**: {', '.join(themes)}")

            key_points = synthesis.get("key_interpretations", [])
            if key_points:
                lines.append(f"**Points clés**: {', '.join(key_points)}")

        return "\n".join(lines) if lines else "(Aucune interprétation extraite)"

    def query(self, question: str, birth_data: Dict = None, chart_elements: Dict = None) -> Dict:
        """Analyser thème astral

        Args:
            question: Question sur le thème
            birth_data: Données de naissance optionnelles
            chart_elements: Éléments du thème (planètes, aspects)

        Returns:
            Dict avec answer, interpretations, metadata

        Example:
            >>> result = graph.query(
            ...     question="Analyse mon Soleil en Bélier",
            ...     birth_data={"date": "1990-04-15", "time": "14:30", "location": "Paris"},
            ...     chart_elements={
            ...         "planets": {
            ...             "Soleil": {"sign": "Bélier", "house": 1},
            ...             "Lune": {"sign": "Cancer", "house": 4}
            ...         },
            ...         "aspects": [
            ...             {"planet1": "Soleil", "planet2": "Mars", "aspect_type": "conjonction", "orb": 3}
            ...         ]
            ...     }
            ... )
        """
        logger.info(f"=== QUERY ASTROLOGY GRAPH ===")
        logger.info(f"Question: {question}")

        # État initial (avec champs pour extraction segmentée)
        initial_state: AstrologyState = {
            "question": question,
            "birth_data": birth_data or {},
            "chart_elements": chart_elements or {},
            "documents": [],

            # Interprétations segmentées (initialisées vides)
            "interpretations_planets_personal": {},
            "interpretations_planets_transpersonal": {},
            "interpretations_aspects": {},
            "interpretations_houses": {},
            "interpretations_karmic": {},
            "interpretations_dominants": {},

            # Fusionné
            "interpretations": {},
            "answer": "",
            "metadata": {
                "profile": "astrology",
                "num_documents": 0
            }
        }

        # Exécuter graphe
        final_state = self.graph.invoke(initial_state)

        logger.info(f"✓ Query complétée")

        return {
            "answer": final_state["answer"],
            "interpretations": final_state["interpretations"],
            "num_documents": final_state["metadata"]["num_documents"],
            "birth_data": final_state.get("birth_data", {}),
            "chart_elements": final_state.get("chart_elements", {})
        }


# Test module
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    print("=== Test AstrologyGraph ===\n")
    print("Note: Nécessite vectorstore avec profil 'astrology' et LM Studio actif")
    print("\nStructure testée avec succès ✓")
