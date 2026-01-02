"""Intent Router - Classifier queries et router vers stratégie optimale

Analyse la complexité d'une query et décide de la stratégie de retrieval:
- 1 intent → vector (70% queries)
- 2 intents → hybrid (20% queries)
- 3+ intents → decompose (10% queries)

Usage:
    router = IntentRouter(llm_client)
    analysis = router.classify("Compare iPhone vs Samsung")
    # → IntentAnalysis(n_intents=2, strategy="hybrid", subqueries=[...])
"""

import json
import re
import logging
from typing import List
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


class IntentAnalysis(BaseModel):
    """Schema Pydantic pour validation stricte de l'analyse d'intents

    Attributes:
        n_intents: Nombre d'intents détectés (1, 2, ou 3+)
        subqueries: Liste de sous-queries atomiques
        strategy: Stratégie de retrieval recommandée ("vector"|"hybrid"|"decompose")
    """
    n_intents: int = Field(..., ge=1, description="Nombre d'intents (minimum 1)")
    subqueries: List[str] = Field(..., min_length=1, description="Sous-queries atomiques")
    strategy: str = Field(..., description="Stratégie de retrieval")

    @field_validator('strategy')
    @classmethod
    def validate_strategy(cls, v):
        """Valider que strategy est dans les valeurs autorisées"""
        allowed = ["vector", "hybrid", "decompose"]
        if v not in allowed:
            raise ValueError(f"Strategy must be one of {allowed}, got: {v}")
        return v


class IntentRouter:
    """Route queries vers stratégie optimale basée sur complexité

    Utilise un LLM pour analyser la query et décider:
    - Simple (1 intent) → vector search
    - Comparaison (2 intents) → hybrid search (BM25 + vector)
    - Complexe (3+ intents) → decompose + parallel retrieval

    Examples:
        >>> router = IntentRouter(llm_client)
        >>> router.classify("Prix iPhone?")
        IntentAnalysis(n_intents=1, strategy="vector", ...)

        >>> router.classify("iPhone vs Samsung?")
        IntentAnalysis(n_intents=2, strategy="hybrid", ...)

        >>> router.classify("Prix, specs, avis iPhone")
        IntentAnalysis(n_intents=3, strategy="decompose", ...)
    """

    def __init__(self, llm_client):
        """Initialize Intent Router

        Args:
            llm_client: LLM client (LMStudioClient) avec méthode generate()
        """
        self.llm = llm_client
        self.prompt_template = self._build_prompt()
        logger.info("IntentRouter initialized")

    def classify(self, query: str) -> IntentAnalysis:
        """Analyze query complexity et return routing decision

        Pipeline:
            1. Format prompt avec query
            2. Call LLM pour analyse JSON
            3. Parse et valide JSON avec Pydantic
            4. Fallback gracieux si erreur

        Args:
            query: User query à analyser

        Returns:
            IntentAnalysis avec:
                - n_intents: 1 (simple), 2 (comparison), 3+ (complex)
                - subqueries: Atomic questions breakdown
                - strategy: "vector" | "hybrid" | "decompose"

        Examples:
            >>> classify("Prix iPhone?")
            IntentAnalysis(n_intents=1, strategy="vector", subqueries=["Prix iPhone?"])

            >>> classify("iPhone vs Samsung?")
            IntentAnalysis(n_intents=2, strategy="hybrid", subqueries=["iPhone", "Samsung"])

            >>> classify("Prix, specs, avis iPhone")
            IntentAnalysis(n_intents=3, strategy="decompose",
                          subqueries=["Prix iPhone", "Specs iPhone", "Avis iPhone"])
        """
        try:
            # Format prompt
            prompt = self.prompt_template.format(query=query)

            # Call LLM
            response = self.llm.generate(
                prompt=prompt,
                max_tokens=200,
                temperature=0.1  # Low for consistency
            )

            # Extract JSON from response (robust parsing)
            json_data = self._extract_json(response)

            # Parse et valide avec Pydantic
            analysis = IntentAnalysis(**json_data)

            logger.debug(f"Query classified: n_intents={analysis.n_intents}, strategy={analysis.strategy}")
            return analysis

        except (json.JSONDecodeError, ValueError, Exception) as e:
            # Fallback gracieux: default to simple vector search
            logger.warning(f"Intent classification failed ({type(e).__name__}: {e}), falling back to vector strategy")
            return IntentAnalysis(
                n_intents=1,
                subqueries=[query],
                strategy="vector"
            )

    def _extract_json(self, response: str) -> dict:
        """Extract JSON from LLM response (robust parsing)

        Gère les cas où le LLM ajoute du texte avant/après le JSON:
        - "Voici l'analyse: {JSON} (fin)" → extrait {JSON}
        - Texte multi-lignes avec JSON noyé → extrait première occurrence

        Args:
            response: LLM response (peut contenir du texte)

        Returns:
            Parsed JSON dict

        Raises:
            json.JSONDecodeError: Si aucun JSON valide trouvé
        """
        # Try direct JSON parsing first (fastest path)
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # Extract JSON using regex (fallback for text-wrapped JSON)
        json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))  # May raise JSONDecodeError

        # No valid JSON found
        raise json.JSONDecodeError(
            "No valid JSON found in response",
            response,
            0
        )

    def _build_prompt(self) -> str:
        """Build prompt template pour intent classification

        Returns:
            Prompt template avec {query} placeholder
        """
        return """Analyse cette query et retourne STRICTEMENT un JSON valide:

Query: {query}

JSON Schema:
{{
  "n_intents": <int>,
  "subqueries": [<str>, ...],
  "strategy": "<vector|hybrid|decompose>"
}}

RÈGLES DE CLASSIFICATION:

1. INTENT SIMPLE (n_intents=1) → strategy="vector"
   - Question factuelle unique
   - Pas de comparaison, pas de "ET", pas de virgules multiples
   - Ex: "Quel est le prix de l'iPhone?", "Définition de l'astrologie?"

2. INTENTS DOUBLES (n_intents=2) → strategy="hybrid"
   - Comparaison A vs B
   - Deux éléments à contraster
   - Ex: "iPhone vs Samsung?", "Différence Soleil/Lune?"

3. INTENTS MULTIPLES (n_intents≥3) → strategy="decompose"
   - Liste de critères (3+)
   - Présence de "ET", virgules multiples, énumérations
   - Ex: "Prix, specs ET avis iPhone", "Maison 1, 2, 3 en Bélier?"
   - subqueries: Décomposer en questions atomiques

EXEMPLES:

Input: "Quelle est l'influence de Saturne en maison 10?"
Output: {{"n_intents": 1, "subqueries": ["Quelle est l'influence de Saturne en maison 10?"], "strategy": "vector"}}

Input: "Compare Mars en Bélier vs Mars en Balance"
Output: {{"n_intents": 2, "subqueries": ["Mars en Bélier", "Mars en Balance"], "strategy": "hybrid"}}

Input: "Saturne en maison 10: signification, défis et opportunités"
Output: {{"n_intents": 3, "subqueries": ["Saturne maison 10 signification", "Saturne maison 10 défis", "Saturne maison 10 opportunités"], "strategy": "decompose"}}

Analyse maintenant la query et retourne UNIQUEMENT le JSON (pas de texte avant/après):"""
