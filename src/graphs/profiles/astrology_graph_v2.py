"""Graphe LangGraph - Profil Astrologue V2 (métadonnées enrichies)

VERSION AMÉLIORÉE exploitant:
- Planètes rétrogrades (retrograde: true/false)
- Aspects exacts vs normaux (priority: "exact"/"normal")
- Aspects appliquants vs séparants (applying: true/false)
- Contexte temporel (age_actuel, phase_vie)
- Stelliums pré-calculés (dominants.stelliums)

Architecture:
- Entry → enrich_metadata (analyse métadonnées)
       → retrieve (recherche corpus)
       → extract_retrogrades (focus rétrogradations)
       → extract_planets_personal
       → extract_planets_transpersonal
       → extract_aspects_exact (priorité aspects exacts)
       → extract_aspects_applying
       → extract_houses
       → extract_karmic
       → extract_dominants
       → merge
       → generate_contextual (adapté âge/phase vie)
       → END
"""
from typing import TypedDict, List, Dict, Annotated
from langchain.schema import Document
from langgraph.graph import StateGraph, END
import logging
import sys
from pathlib import Path
import json

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from config.config import config

logger = logging.getLogger(__name__)


class AstrologyStateV2(TypedDict):
    """État du graphe astrologique V2 avec métadonnées enrichies"""
    question: str
    birth_data: Dict
    chart_elements: Dict

    # NOUVEAU: Métadonnées enrichies extraites
    enriched_metadata: Dict  # {
    #   "retrogrades": ["Saturne", "Noeud_Nord"],
    #   "aspects_exact": [...],
    #   "aspects_applying": [...],
    #   "stelliums": [...],
    #   "age_actuel": 54,
    #   "phase_vie": "adulte"
    # }

    documents: List[Document]

    # Interprétations segmentées
    interpretations_retrogrades: Dict  # NOUVEAU: Analyse rétrogradations
    interpretations_planets_personal: Dict
    interpretations_planets_transpersonal: Dict
    interpretations_aspects_exact: Dict  # NOUVEAU: Aspects exacts prioritaires
    interpretations_aspects_applying: Dict  # NOUVEAU: Aspects appliquants
    interpretations_houses: Dict
    interpretations_karmic: Dict
    interpretations_dominants: Dict

    # Fusionné
    interpretations: Dict
    answer: str
    metadata: Dict


class AstrologyGraphV2:
    """Graphe LangGraph V2 - exploite métadonnées enrichies"""

    def __init__(self, vectorstore_manager, llm_client):
        self.vectorstore = vectorstore_manager
        self.llm_client = llm_client
        self.graph = self._build_graph()
        logger.info("✓ AstrologyGraphV2 initialisé (métadonnées enrichies)")

    def _enrich_metadata(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """Enrichir métadonnées depuis chart_elements

        Extrait:
        - Planètes rétrogrades
        - Aspects exacts (orbe < 1°)
        - Aspects appliquants vs séparants
        - Stelliums pré-calculés
        - Contexte temporel (âge, phase vie)
        """
        logger.info("→ Enrich Metadata: Analyse métadonnées enrichies...")

        chart_elements = state.get("chart_elements", {})
        birth_data = state.get("birth_data", {})

        enriched = {
            "retrogrades": [],
            "aspects_exact": [],
            "aspects_normal": [],
            "aspects_applying": [],
            "aspects_separating": [],
            "stelliums": [],
            "age_actuel": None,
            "phase_vie": None
        }

        # === PLANÈTES RÉTROGRADES ===
        planets = chart_elements.get("planets", {})
        for planet_name, planet_data in planets.items():
            if planet_data.get("retrograde", False):
                enriched["retrogrades"].append({
                    "name": planet_name,
                    "sign": planet_data.get("sign", ""),
                    "house": planet_data.get("house", 0)
                })

        logger.info(f"  Planètes rétrogrades détectées: {len(enriched['retrogrades'])}")

        # === ASPECTS PAR PRIORITÉ ===
        aspects = chart_elements.get("aspects", [])
        for aspect in aspects:
            orb = aspect.get("orb", 0.0)
            priority = aspect.get("priority", "normal")
            applying = aspect.get("applying", False)

            # Classifier par priorité
            if priority == "exact" or orb < 1.0:
                enriched["aspects_exact"].append(aspect)
            else:
                enriched["aspects_normal"].append(aspect)

            # Classifier par type (appliquant/séparant)
            if applying:
                enriched["aspects_applying"].append(aspect)
            else:
                enriched["aspects_separating"].append(aspect)

        logger.info(f"  Aspects exacts: {len(enriched['aspects_exact'])}")
        logger.info(f"  Aspects appliquants: {len(enriched['aspects_applying'])}")

        # === STELLIUMS ===
        dominants = chart_elements.get("dominants", {})
        stelliums_data = dominants.get("stelliums", [])

        if stelliums_data:
            enriched["stelliums"] = stelliums_data
            logger.info(f"  Stelliums pré-calculés: {len(stelliums_data)}")

        # === CONTEXTE TEMPOREL ===
        context = birth_data.get("context", {})
        enriched["age_actuel"] = context.get("age_actuel")
        enriched["phase_vie"] = context.get("phase_vie")

        if enriched["age_actuel"]:
            logger.info(f"  Âge actuel: {enriched['age_actuel']} ans ({enriched['phase_vie']})")

        state["enriched_metadata"] = enriched
        logger.info("✓ Metadata enrichies extraites")

        return state

    def _retrieve_references(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """Retrieval global corpus astrologique"""
        logger.info("→ Retrieve: Recherche corpus astrologique...")

        question = state["question"]

        # Embedding query
        query_embedding = self.vectorstore.embedding_manager.embed_query(question)

        # Retrieval (top 100 pour avoir assez pour tous les extracts)
        results = self.vectorstore.collection.query(
            query_embeddings=[query_embedding],
            n_results=100,
            where={"profile": "astrology"},
            include=["documents", "metadatas", "distances"]
        )

        # Convertir en Documents LangChain
        documents = []
        for i in range(len(results["documents"][0])):
            doc = Document(
                page_content=results["documents"][0][i],
                metadata={
                    **results["metadatas"][0][i],
                    "distance": results["distances"][0][i]
                }
            )
            documents.append(doc)

        state["documents"] = documents
        logger.info(f"✓ Retrieve: {len(documents)} documents récupérés")

        return state

    def _extract_retrogrades(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """NOUVEAU: Extraction spécifique planètes rétrogrades

        Focus sur signification rétrogradations (introspection, révision, karma)
        """
        logger.info("→ Extract Retrogrades: Analyse rétrogradations...")

        enriched = state.get("enriched_metadata", {})
        retrogrades = enriched.get("retrogrades", [])

        if not retrogrades:
            logger.info("  Aucune planète rétrograde")
            state["interpretations_retrogrades"] = {}
            return state

        # Construire liste planètes rétrogrades
        retro_list = "\n".join([
            f"  - {r['name']}: {r['sign']} (Maison {r['house']})"
            for r in retrogrades
        ])

        # Sélectionner top 10 docs pertinents pour rétrogradations
        documents = state.get("documents", [])
        top_docs = documents[:10] if documents else []

        # Prompt extraction
        chart_elements_str = f"PLANÈTES RÉTROGRADES:\n{retro_list}"

        try:
            result = self._extract_with_llm(
                chart_elements_subset=chart_elements_str,
                documents=top_docs,
                focus_description="planètes rétrogrades (sens karmique, introspection, révision)",
                json_format_example='{"Saturne_R": {"signification": "...", "citations": ["..."]}}'
            )
            state["interpretations_retrogrades"] = result
            logger.info(f"✓ Retrogrades: {len(result)} planètes analysées")
        except Exception as e:
            logger.error(f"Erreur extraction rétrogrades: {e}")
            state["interpretations_retrogrades"] = {}

        return state

    def _extract_aspects_exact(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """NOUVEAU: Extraction aspects EXACTS prioritaires (orbe < 1°)

        Ces aspects sont les plus puissants et structurants du thème
        """
        logger.info("→ Extract Aspects Exact: Aspects exacts (orbe < 1°)...")

        enriched = state.get("enriched_metadata", {})
        aspects_exact = enriched.get("aspects_exact", [])

        if not aspects_exact:
            logger.info("  Aucun aspect exact")
            state["interpretations_aspects_exact"] = []
            return state

        # Construire liste aspects exacts
        aspects_list = "\n".join([
            f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.2f}°) ⭐ EXACT"
            for asp in aspects_exact
        ])

        # Top 15 docs
        documents = state.get("documents", [])
        top_docs = documents[:15] if documents else []

        chart_elements_str = f"ASPECTS EXACTS (priorité maximale):\n{aspects_list}"

        try:
            result = self._extract_with_llm(
                chart_elements_subset=chart_elements_str,
                documents=top_docs,
                focus_description="aspects EXACTS (orbe < 1°) - configurations majeures du thème",
                json_format_example='[{"aspect": "Lune conj Mercure", "interpretation": "...", "citations": ["..."]}]'
            )
            state["interpretations_aspects_exact"] = result if isinstance(result, list) else []
            logger.info(f"✓ Aspects Exact: {len(aspects_exact)} aspects analysés")
        except Exception as e:
            logger.error(f"Erreur extraction aspects exacts: {e}")
            state["interpretations_aspects_exact"] = []

        return state

    def _extract_aspects_applying(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """NOUVEAU: Extraction aspects APPLIQUANTS

        Aspects qui se forment (énergies croissantes, événements à venir)
        """
        logger.info("→ Extract Aspects Applying: Aspects appliquants...")

        enriched = state.get("enriched_metadata", {})
        aspects_applying = enriched.get("aspects_applying", [])

        if not aspects_applying:
            logger.info("  Aucun aspect appliquant")
            state["interpretations_aspects_applying"] = []
            return state

        # Construire liste
        aspects_list = "\n".join([
            f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.2f}°) → APPLIQUANT"
            for asp in aspects_applying
        ])

        # Top 10 docs
        documents = state.get("documents", [])
        top_docs = documents[:10] if documents else []

        chart_elements_str = f"ASPECTS APPLIQUANTS (énergies croissantes):\n{aspects_list}"

        try:
            result = self._extract_with_llm(
                chart_elements_subset=chart_elements_str,
                documents=top_docs,
                focus_description="aspects APPLIQUANTS (énergies croissantes, potentiel futur)",
                json_format_example='[{"aspect": "...", "interpretation": "...", "timing": "...", "citations": ["..."]}]'
            )
            state["interpretations_aspects_applying"] = result if isinstance(result, list) else []
            logger.info(f"✓ Aspects Applying: {len(aspects_applying)} aspects analysés")
        except Exception as e:
            logger.error(f"Erreur extraction aspects appliquants: {e}")
            state["interpretations_aspects_applying"] = []

        return state

    def _extract_with_llm(
        self,
        chart_elements_subset: str,
        documents: List[Document],
        focus_description: str,
        json_format_example: str
    ) -> Dict:
        """Helper extraction LLM (réutilisé de V1)"""

        extraction_system_prompt = """Tu es un extracteur d'interprétations astrologiques rigoureux.
Tu COPIES exactement ce qui est dans le corpus fourni.
Tu NE reformules PAS, tu NE complètes PAS avec tes connaissances.
Type NotebookLM - 100% fidèle au corpus."""

        # Construire contexte
        context = "\n\n---\n\n".join([
            f"SOURCE {i+1} (distance: {doc.metadata.get('distance', '?'):.3f}):\n{doc.page_content}"
            for i, doc in enumerate(documents)
        ])

        prompt = f"""ÉLÉMENTS À ANALYSER:
{chart_elements_subset}

EXTRAITS CORPUS ASTROLOGIQUE ({len(documents)} documents pertinents):
{context}

INSTRUCTIONS:
1. Pour chaque élément listé ci-dessus, EXTRAIRE les interprétations trouvées dans le corpus
2. CITER exactement entre guillemets ce qui est dit dans le corpus
3. Si corpus manquant pour un élément: mettre "Non documenté"
4. Focus: {focus_description}

RÉPONDRE EN JSON STRICT (format: {json_format_example})"""

        # Extraction LLM
        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=extraction_system_prompt,
            temperature=0.1,
            max_tokens=4096
        )

        # Parse JSON
        try:
            result = json.loads(response)
            return result
        except json.JSONDecodeError as e:
            logger.error(f"Erreur parsing JSON: {e}")
            return {}

    # === FONCTIONS EXTRACTION STANDARDS (de V1) ===
    # Je vais réutiliser les mêmes fonctions que V1 pour planets, houses, karmic, dominants
    # Pour éviter duplication, je les importe ou copie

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

    def _extract_planets_personal(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """Extraction planètes personnelles: Soleil, Lune, Mercure, Vénus, Mars"""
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
                retro_mark = " ℞" if p.get("retrograde") else ""
                planets_text_lines.append(
                    f"  - {planet}: {p.get('sign', '?')} (Maison {p.get('house', '?')}){retro_mark}"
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
        try:
            interpretations = self._extract_with_llm(
                chart_elements_subset=planets_text,
                documents=selected_docs,
                focus_description="planètes personnelles (Soleil, Lune, Mercure, Vénus, Mars)",
                json_format_example=json_format
            )
            state["interpretations_planets_personal"] = interpretations
            logger.info(f"✓ Personal Planets: {len(interpretations)} planètes extraites")
        except Exception as e:
            logger.error(f"Erreur extraction planètes personnelles: {e}")
            state["interpretations_planets_personal"] = {}

        return state

    def _extract_planets_transpersonal(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """Extraction planètes transpersonnelles: Jupiter, Saturne, Uranus, Neptune, Pluton"""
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
                retro_mark = " ℞" if p.get("retrograde") else ""
                planets_text_lines.append(
                    f"  - {planet}: {p.get('sign', '?')} (Maison {p.get('house', '?')}){retro_mark}"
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
        try:
            interpretations = self._extract_with_llm(
                chart_elements_subset=planets_text,
                documents=selected_docs,
                focus_description="planètes transpersonnelles (Jupiter, Saturne, Uranus, Neptune, Pluton)",
                json_format_example=json_format
            )
            state["interpretations_planets_transpersonal"] = interpretations
            logger.info(f"✓ Transpersonal Planets: {len(interpretations)} planètes extraites")
        except Exception as e:
            logger.error(f"Erreur extraction planètes transpersonnelles: {e}")
            state["interpretations_planets_transpersonal"] = {}

        return state

    def _extract_houses(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """Extraction maisons et angles (ASC, MC)"""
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
                intercepted_mark = " [Interceptée]" if h.get("intercepted") else ""
                angles_text_lines.append(f"  - Maison {house_num}: Cuspide en {h.get('sign', '?')}{intercepted_mark}")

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
        try:
            interpretations = self._extract_with_llm(
                chart_elements_subset=houses_text,
                documents=selected_docs,
                focus_description="maisons et angles (Ascendant, MC)",
                json_format_example=json_format
            )
            state["interpretations_houses"] = interpretations
            logger.info(f"✓ Houses & Angles: extraction complétée")
        except Exception as e:
            logger.error(f"Erreur extraction maisons: {e}")
            state["interpretations_houses"] = {}

        return state

    def _extract_karmic(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """Extraction points karmiques: Nœuds lunaires, Chiron"""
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
            retro_mark = " ℞" if nn.get("retrograde") else ""
            karmic_text_lines.append(f"  - Nœud Nord: {nn.get('sign', '?')} (Maison {nn.get('house', '?')}){retro_mark}")
        if "Chiron" in planets_data:
            chiron = planets_data["Chiron"]
            retro_mark = " ℞" if chiron.get("retrograde") else ""
            karmic_text_lines.append(f"  - Chiron: {chiron.get('sign', '?')} (Maison {chiron.get('house', '?')}){retro_mark}")

        karmic_text = "\n".join(karmic_text_lines)

        # Format JSON attendu
        json_format = """{
  "Noeud_Nord": {"sign": "...", "house": "...", "mission_vie": "...", "citations": ["..."]},
  "Chiron": {"sign": "...", "house": "...", "blessure": "...", "don": "...", "citations": ["..."]}
}"""

        # Extraction
        try:
            interpretations = self._extract_with_llm(
                chart_elements_subset=karmic_text,
                documents=selected_docs,
                focus_description="points karmiques (Nœud Nord, Chiron)",
                json_format_example=json_format
            )
            state["interpretations_karmic"] = interpretations
            logger.info(f"✓ Karmic Points: extraction complétée")
        except Exception as e:
            logger.error(f"Erreur extraction karmique: {e}")
            state["interpretations_karmic"] = {}

        return state

    def _extract_dominants(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """Extraction dominantes: stelliums, éléments, modalités"""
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
        try:
            interpretations = self._extract_with_llm(
                chart_elements_subset=dominants_text,
                documents=selected_docs,
                focus_description="dominantes (stelliums, éléments, modalités)",
                json_format_example=json_format
            )
            state["interpretations_dominants"] = interpretations
            logger.info(f"✓ Dominants: extraction complétée")
        except Exception as e:
            logger.error(f"Erreur extraction dominants: {e}")
            state["interpretations_dominants"] = {}

        return state

    def _merge_interpretations(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """Fusionner toutes interprétations segmentées"""
        logger.info("→ Merge: Fusion interprétations segmentées...")

        merged = {
            "retrogrades": state.get("interpretations_retrogrades", {}),
            "planets": {},
            "aspects_exact": state.get("interpretations_aspects_exact", []),
            "aspects_applying": state.get("interpretations_aspects_applying", []),
            "houses": {},
            "karmic": {},
            "dominants": {},
            "sources": "Extractions segmentées V2"
        }

        # Merge planets
        personal = state.get("interpretations_planets_personal", {})
        transpersonal = state.get("interpretations_planets_transpersonal", {})
        if isinstance(personal, dict):
            merged["planets"].update(personal)
        if isinstance(transpersonal, dict):
            merged["planets"].update(transpersonal)

        state["interpretations"] = merged
        logger.info("✓ Merge: Interprétations fusionnées")

        return state

    def _generate_contextual_analysis(self, state: AstrologyStateV2) -> AstrologyStateV2:
        """NOUVEAU: Génération analyse adaptée au contexte (âge, phase vie)"""
        logger.info("→ Generate: Génération analyse contextuelle...")

        enriched = state.get("enriched_metadata", {})
        age = enriched.get("age_actuel")
        phase = enriched.get("phase_vie")

        # System prompt adapté au contexte
        if age and phase:
            context_info = f"\n\nCONTEXTE TEMPOREL:\n- Âge actuel: {age} ans\n- Phase de vie: {phase}\n\nADAPTE ton analyse à cette phase de vie (défis, opportunités, transits pertinents)."
        else:
            context_info = ""

        system_prompt = f"""Tu es un ASTROLOGUE PROFESSIONNEL expert.

MISSION: Générer une analyse astrologique EXHAUSTIVE, PRATIQUE et CONTEXTUALISÉE.

RÈGLES ABSOLUES:
1. Respecte la structure fournie EXACTEMENT
2. Analyse TOUS les aspects du thème
3. PRIORISE les configurations majeures:
   - Planètes rétrogrades (introspection karmique)
   - Aspects exacts (orbe < 1°) → configurations structurantes
   - Aspects appliquants → énergies croissantes
4. Cite le corpus entre guillemets dès que disponible
5. Sois CONCRET: exemples, conseils pratiques
6. Mentionne positions exactes (degrés, orbes)
7. Longueur: MINIMUM 3500 mots{context_info}

STYLE: Professionnel, bienveillant, pédagogique, pratique."""

        # Construire prompt user avec toutes données
        birth_data = state.get("birth_data", {})
        chart_elements = state.get("chart_elements", {})
        interpretations = state.get("interpretations", {})

        # Format données naissance
        birth_str = f"""Date: {birth_data.get('date', '?')}
Heure: {birth_data.get('time', '?')}
Lieu: {birth_data.get('location', '?')}"""

        if age:
            birth_str += f"\nÂge actuel: {age} ans ({phase})"

        # Format planètes
        planets = chart_elements.get("planets", {})
        planets_str = "\n".join([
            f"  - {name}: {data.get('sign', '?')} (Maison {data.get('house', '?')}){' ℞' if data.get('retrograde') else ''}"
            for name, data in planets.items()
        ])

        # Format aspects avec priorité
        aspects_exact = enriched.get("aspects_exact", [])
        aspects_normal = enriched.get("aspects_normal", [])

        aspects_str = ""
        if aspects_exact:
            aspects_str += "\nASPECTS EXACTS (⭐ priorité maximale):\n"
            aspects_str += "\n".join([
                f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.1f}°)"
                for asp in aspects_exact
            ])

        if aspects_normal:
            aspects_str += "\n\nASPECTS NORMAUX:\n"
            aspects_str += "\n".join([
                f"  - {asp['planet1']} {asp['aspect_type']} {asp['planet2']} (orbe {asp['orb']:.1f}°)"
                for asp in aspects_normal
            ])

        # Prompt complet
        prompt = f"""DONNÉES DE NAISSANCE:
{birth_str}

ÉLÉMENTS DU THÈME NATAL:
PLANÈTES:
{planets_str}

{aspects_str}

INTERPRÉTATIONS EXTRAITES DU CORPUS:
{json.dumps(interpretations, ensure_ascii=False, indent=2)}

GÉNÈRE une analyse complète en Markdown, structure:
# 1. VUE D'ENSEMBLE
# 2. CONFIGURATIONS MAJEURES (rétrogrades, aspects exacts)
# 3. PLANÈTES PERSONNELLES
# 4. PLANÈTES TRANSPERSONNELLES
# 5. DYNAMIQUES RELATIONNELLES (aspects)
# 6. SECTEURS DE VIE (maisons)
# 7. CHEMIN KARMIQUE
# 8. SYNTHÈSE & CONSEILS PRATIQUES"""

        # Génération
        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.4,
            max_tokens=8192  # Augmenté à la limite du modèle pour analyses complètes sans coupure
        )

        state["answer"] = response
        logger.info(f"✓ Generate: Analyse générée ({len(response)} caractères)")

        return state

    def _build_graph(self) -> StateGraph:
        """Construire graphe LangGraph V2"""
        workflow = StateGraph(AstrologyStateV2)

        # Nodes
        workflow.add_node("enrich_metadata", self._enrich_metadata)
        workflow.add_node("retrieve", self._retrieve_references)
        workflow.add_node("extract_retrogrades", self._extract_retrogrades)
        workflow.add_node("extract_planets_personal", self._extract_planets_personal)
        workflow.add_node("extract_planets_transpersonal", self._extract_planets_transpersonal)
        workflow.add_node("extract_aspects_exact", self._extract_aspects_exact)
        workflow.add_node("extract_aspects_applying", self._extract_aspects_applying)
        workflow.add_node("extract_houses", self._extract_houses)
        workflow.add_node("extract_karmic", self._extract_karmic)
        workflow.add_node("extract_dominants", self._extract_dominants)
        workflow.add_node("merge", self._merge_interpretations)
        workflow.add_node("generate", self._generate_contextual_analysis)

        # Flow
        workflow.set_entry_point("enrich_metadata")
        workflow.add_edge("enrich_metadata", "retrieve")
        workflow.add_edge("retrieve", "extract_retrogrades")
        workflow.add_edge("extract_retrogrades", "extract_planets_personal")
        workflow.add_edge("extract_planets_personal", "extract_planets_transpersonal")
        workflow.add_edge("extract_planets_transpersonal", "extract_aspects_exact")
        workflow.add_edge("extract_aspects_exact", "extract_aspects_applying")
        workflow.add_edge("extract_aspects_applying", "extract_houses")
        workflow.add_edge("extract_houses", "extract_karmic")
        workflow.add_edge("extract_karmic", "extract_dominants")
        workflow.add_edge("extract_dominants", "merge")
        workflow.add_edge("merge", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def query(
        self,
        question: str,
        birth_data: Dict = None,
        chart_elements: Dict = None
    ) -> Dict:
        """Exécuter analyse astrologique V2

        Args:
            question: Question sur le thème
            birth_data: {"date": "...", "time": "...", "location": "...", "context": {...}}
            chart_elements: {"planets": {...}, "aspects": [...], "houses": {...}, "dominants": {...}}

        Returns:
            {"answer": "...", "interpretations": {...}, "enriched_metadata": {...}}
        """
        logger.info("=== QUERY ASTROLOGY GRAPH V2 ===")
        logger.info(f"Question: {question}")

        # État initial
        initial_state: AstrologyStateV2 = {
            "question": question,
            "birth_data": birth_data or {},
            "chart_elements": chart_elements or {},
            "enriched_metadata": {},
            "documents": [],
            "interpretations_retrogrades": {},
            "interpretations_planets_personal": {},
            "interpretations_planets_transpersonal": {},
            "interpretations_aspects_exact": [],
            "interpretations_aspects_applying": [],
            "interpretations_houses": {},
            "interpretations_karmic": {},
            "interpretations_dominants": {},
            "interpretations": {},
            "answer": "",
            "metadata": {"profile": "astrology_v2", "num_documents": 0}
        }

        # Exécution graphe
        result = self.graph.invoke(initial_state)

        # Retourner résultat
        return {
            "answer": result.get("answer", ""),
            "interpretations": result.get("interpretations", {}),
            "enriched_metadata": result.get("enriched_metadata", {}),
            "birth_data": result.get("birth_data", {}),
            "chart_elements": result.get("chart_elements", {}),
            "num_documents": len(result.get("documents", []))
        }


# Test module
if __name__ == "__main__":
    print("=== AstrologyGraphV2 - Version avec métadonnées enrichies ===")
    print("Fonctionnalités:")
    print("  - Analyse planètes rétrogrades")
    print("  - Priorisation aspects exacts (orbe < 1°)")
    print("  - Différenciation aspects appliquants/séparants")
    print("  - Adaptation contexte temporel (âge, phase vie)")
    print("  - Exploitation stelliums pré-calculés")
