"""Multi-Query Generator - Générer reformulations de queries pour robustesse retrieval

Génère n variantes sémantiquement équivalentes d'une query pour améliorer le recall.

Principe:
- Query originale: "Prix iPhone?"
- Variants: ["Prix iPhone?", "Combien coûte l'iPhone?", "Quel est le tarif de l'iPhone?"]
- Retrieval union: Top-K de chaque variant → union → dedup → top-K final

Usage:
    generator = MultiQueryGenerator(llm_client)
    variants = generator.generate_variants("Prix iPhone?", n=3)
    # → ["Prix iPhone?", "Combien coûte l'iPhone?", "Quel est le tarif de l'iPhone?"]
"""

import json
import logging
from typing import List

logger = logging.getLogger(__name__)


class MultiQueryGenerator:
    """Generate query variations for multi-query retrieval

    Utilise un LLM pour générer n reformulations sémantiquement équivalentes
    d'une query, permettant d'améliorer le recall du retrieval.

    Examples:
        >>> generator = MultiQueryGenerator(llm_client)
        >>> generator.generate_variants("Prix iPhone?", n=3)
        ["Prix iPhone?", "Combien coûte l'iPhone?", "Quel est le tarif de l'iPhone?"]

        >>> generator.generate_variants("Saturne maison 10?", n=3)
        ["Saturne maison 10?", "Influence de Saturne en maison 10?", "Saturne en 10ème maison signification?"]
    """

    def __init__(self, llm_client):
        """Initialize Multi-Query Generator

        Args:
            llm_client: LLM client (LMStudioClient) avec méthode generate()
        """
        self.llm = llm_client
        logger.info("MultiQueryGenerator initialized")

    def generate_variants(self, query: str, n: int = 3) -> List[str]:
        """Generate n query reformulations

        Pipeline:
            1. Si n=1 → retourne [query] sans appel LLM
            2. Génère n-1 reformulations via LLM
            3. Retourne [query_original, variant1, variant2, ...]
            4. Fallback gracieux si erreur

        Args:
            query: Original user query
            n: Number of total variants (default: 3)
                n=1 → [original]
                n=3 → [original, variant1, variant2]
                n=5 → [original, variant1, variant2, variant3, variant4]

        Returns:
            List of query variants including original (length ≤ n)

        Examples:
            >>> generate_variants("Prix iPhone?", n=3)
            ["Prix iPhone?", "Combien coûte l'iPhone?", "Quel est le tarif de l'iPhone?"]

            >>> generate_variants("Test", n=1)
            ["Test"]  # No LLM call

            >>> generate_variants("", n=3)  # Empty query
            [""]  # Fallback gracieux
        """
        # Optimization: si n=1, pas besoin de LLM
        if n <= 1:
            return [query]

        try:
            # Format prompt
            prompt = self._build_prompt(query, n-1)  # n-1 car original sera ajouté

            # Call LLM
            response = self.llm.generate(
                prompt=prompt,
                max_tokens=150,
                temperature=0.7  # Medium for diversity
            )

            # Parse JSON variants (expect list)
            variants_list = json.loads(response)

            # Build final variants: [original] + [variants from LLM]
            # If variants_list is not a list, [:n-1] will raise TypeError (caught below)
            final_variants = [query] + variants_list[:n-1]  # Take only n-1 variants

            # Deduplication (case-sensitive)
            seen = set()
            unique_variants = []
            for v in final_variants:
                if v not in seen:
                    seen.add(v)
                    unique_variants.append(v)

            logger.debug(f"Generated {len(unique_variants)} unique variants from {n} requested")
            return unique_variants

        except (json.JSONDecodeError, ValueError, Exception) as e:
            # Fallback gracieux: retourne seulement query originale
            logger.warning(f"Multi-query generation failed ({type(e).__name__}: {e}), falling back to original query")
            return [query]

    def _build_prompt(self, query: str, num_variants: int) -> str:
        """Build prompt pour génération de variants

        Args:
            query: Query originale
            num_variants: Nombre de variants à générer (n-1)

        Returns:
            Prompt string
        """
        return f"""Reformule cette question en {num_variants} variations différentes (garde sens identique):

Question originale: {query}

Retourne UNIQUEMENT une liste JSON de {num_variants} reformulations (pas de texte avant/après):
["variation 1", "variation 2", ...]

CONSIGNES:
- Garde exactement le même sens
- Varie la formulation, les mots-clés, la structure
- Reste concis et naturel
- N'ajoute pas de contexte supplémentaire

Reformulations:"""
