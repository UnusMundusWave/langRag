"""
Module de validation et retry pour générations LLM.

Fournit:
- Validation longueur minimale des réponses (legacy mode - caractères)
- Génération itérative avec comptage de mots (nouveau mode - mots)
- Retry automatique avec backoff exponentiel
- Exceptions personnalisées pour gestion erreurs
- Nettoyage protocole Harmony (GPT-OSS) avant validation

Deux modes disponibles:
1. generate_with_retry() - Mode legacy (validation caractères)
2. generate_iterative() - Nouveau mode (comptage mots français, itérations)
"""

import logging
import time
from dataclasses import dataclass
from typing import Optional, Callable

from src.core.word_counter import (
    count_words_french,
    is_within_tolerance,
    truncate_to_word_limit,
    calculate_missing_words
)

# Import du nettoyeur Harmony pour défense en profondeur
# Note: Le nettoyage principal est fait dans llm_client.generate()
# Cet import sert de sécurité si validate_generation_response() est appelé directement
from src.core.llm_client import clean_harmony_output

logger = logging.getLogger(__name__)


# ============================================================================
# Exceptions Personnalisées
# ============================================================================

class GenerationTooShortError(Exception):
    """Levée quand génération trop courte ou vide."""
    pass


class GenerationFailedError(Exception):
    """Levée après max_retries échecs."""
    pass


# ============================================================================
# Fonction de Validation
# ============================================================================

def validate_generation_response(
    response: str,
    expected_length: int,
    section_name: str,
    min_ratio: float = 0.5
) -> str:
    """
    Valide qu'une réponse LLM respecte longueur minimale.

    Applique un nettoyage Harmony (GPT-OSS) avant validation pour s'assurer
    que la longueur mesurée correspond au contenu visible (sans artefacts).

    Args:
        response: Texte généré par LLM
        expected_length: Longueur attendue en caractères
        section_name: Nom section pour logging (ex: "Section 1")
        min_ratio: Ratio minimal accepté (défaut: 50% de expected_length)

    Returns:
        response nettoyé si valide

    Raises:
        GenerationTooShortError: Si len(response) < expected_length * min_ratio

    Example:
        >>> validate_generation_response("Hello", 2400, "Section 1")
        GenerationTooShortError: Section 1 trop courte: 5 caractères (attendu: 2400)
    """
    # Nettoyage Harmony (défense en profondeur - déjà fait dans llm_client.generate())
    response = clean_harmony_output(response)

    actual_length = len(response)
    min_length = int(expected_length * min_ratio)

    # Log métriques
    logger.info(
        f"Validation {section_name}: {actual_length} caractères "
        f"(attendu: {expected_length})"
    )

    # Vérifier longueur
    if actual_length < min_length:
        error_msg = (
            f"{section_name} trop courte: {actual_length} caractères "
            f"(attendu: {expected_length}, minimum: {min_length})"
        )
        logger.error(error_msg)
        raise GenerationTooShortError(error_msg)

    logger.info(f"[OK] {section_name} valide ({actual_length} caractères)")
    return response


# ============================================================================
# Fonction de Génération avec Retry
# ============================================================================

def generate_with_retry(
    llm_client,
    prompt: str,
    expected_length: int,
    section_name: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    max_retries: int = 3,
    initial_backoff: float = 1.0
) -> str:
    """
    Génère texte avec validation + retry exponentiel.

    Args:
        llm_client: Instance LMStudioClient
        prompt: Prompt utilisateur
        expected_length: Longueur attendue (chars)
        section_name: Nom section pour logs
        system_prompt: Prompt système optionnel
        temperature: Température génération
        max_tokens: Tokens maximum
        max_retries: Nombre tentatives max
        initial_backoff: Délai initial entre retries (doublé à chaque échec)

    Returns:
        Texte généré valide

    Raises:
        GenerationFailedError: Si échec après max_retries tentatives

    Example:
        >>> from src.core.llm_client import LMStudioClient
        >>> client = LMStudioClient()
        >>> text = generate_with_retry(
        ...     client,
        ...     prompt="Analyse thème...",
        ...     expected_length=2400,
        ...     section_name="Section 1"
        ... )
    """
    for attempt in range(1, max_retries + 1):
        logger.info(f"{section_name} - Tentative {attempt}/{max_retries}...")

        try:
            # Génération LLM
            response = llm_client.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens
            )

            # Validation
            validated = validate_generation_response(
                response,
                expected_length,
                section_name
            )

            # Succès!
            if attempt > 1:
                logger.warning(
                    f"{section_name} réussie après {attempt} tentatives"
                )
            return validated

        except GenerationTooShortError as e:
            logger.warning(f"{section_name} échec tentative {attempt}: {e}")

            # Dernier essai → lever exception
            if attempt == max_retries:
                error_msg = (
                    f"{section_name} échec après {max_retries} tentatives. "
                    f"Dernière erreur: {e}"
                )
                logger.error(error_msg)
                raise GenerationFailedError(error_msg)

            # Backoff exponentiel: 1s, 2s, 4s...
            backoff = initial_backoff * (2 ** (attempt - 1))
            logger.info(f"Retry dans {backoff}s...")
            time.sleep(backoff)

    # Ne devrait jamais arriver (safety)
    raise GenerationFailedError(f"{section_name} échec (raison inconnue)")


# ============================================================================
# Génération Itérative avec Comptage de Mots (NOUVEAU)
# ============================================================================

@dataclass
class IterativeGenerationConfig:
    """Configuration pour génération itérative par comptage de mots.

    Attributes:
        target_words: Cible de mots (ex: 800)
        tolerance: Tolérance ±% (0.05 = ±5%)
        max_iterations: Nombre max d'itérations
        first_pass_ratio: Ratio 1ère passe (0.85 = 85% de la cible)
        context_window_words: Taille sliding window pour continuation
        min_progress_words: Progrès minimum par itération
        backoff_seconds: Délai entre retries en cas d'erreur
    """
    target_words: int = 800
    tolerance: float = 0.05
    max_iterations: int = 5
    first_pass_ratio: float = 0.85
    context_window_words: int = 200
    min_progress_words: int = 50
    backoff_seconds: float = 0.5


def detect_repetition(previous: str, new_text: str, threshold: float = 0.3) -> bool:
    """
    Détecte si new_text contient trop de répétitions de previous.

    Utilise une comparaison de n-grams (trigrammes) pour détecter
    si le nouveau texte réutilise >30% du contenu existant.

    Args:
        previous: Texte précédent (brouillon)
        new_text: Nouveau texte ajouté
        threshold: Seuil de répétition (0.3 = 30%)

    Returns:
        True si répétition détectée au-dessus du seuil
    """
    if not previous or not new_text:
        return False

    # Créer des trigrammes pour chaque texte
    def get_trigrams(text: str) -> set:
        words = text.lower().split()
        if len(words) < 3:
            return set()
        return {tuple(words[i:i+3]) for i in range(len(words) - 2)}

    prev_trigrams = get_trigrams(previous)
    new_trigrams = get_trigrams(new_text)

    if not new_trigrams:
        return False

    # Calculer le chevauchement
    overlap = len(prev_trigrams & new_trigrams)
    ratio = overlap / len(new_trigrams)

    return ratio > threshold


def generate_iterative(
    llm_client,
    base_prompt: str,
    target_words: int,
    section_name: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    config: Optional[IterativeGenerationConfig] = None,
    on_progress: Optional[Callable[[int, int, int], None]] = None
) -> str:
    """
    Génère du texte itérativement pour atteindre une cible de mots exacte.

    Algorithme Optimisé:
    1. Passe 1: Génère 85% de target_words (minimise itérations)
    2. Compte les mots (compteur français)
    3. Si dans tolérance (95%-105%): TERMINÉ ✓
    4. Si TROP LONG (>105%): Troncation intelligente (fin de phrase)
    5. Si trop court: Injecte prompt avec sliding window (200 derniers mots)
    6. Si répétition détectée: Retry avec température augmentée
    7. Répète jusqu'à target ou max_iterations

    Args:
        llm_client: Instance LMStudioClient
        base_prompt: Prompt original (utilisé pour 1ère passe)
        target_words: Cible de mots (ex: 800)
        section_name: Nom section pour logs
        system_prompt: Prompt système optionnel
        temperature: Température génération (0.3 par défaut)
        max_tokens: Tokens maximum par génération
        config: Configuration itérative (valeurs par défaut si None)
        on_progress: Callback optionnel (iteration, current_words, target_words)

    Returns:
        Texte généré dans la tolérance de mots

    Raises:
        GenerationFailedError: Si échec après max_iterations

    Example:
        >>> from src.core.llm_client import LMStudioClient
        >>> client = LMStudioClient()
        >>> text = generate_iterative(
        ...     client,
        ...     base_prompt="Analyse le thème natal...",
        ...     target_words=800,
        ...     section_name="Section 1"
        ... )
        >>> count_words_french(text)
        812  # Dans tolérance ±5%
    """
    config = config or IterativeGenerationConfig(target_words=target_words)

    logger.info(
        f"{section_name} - Génération itérative "
        f"(cible: {target_words} mots, tolérance: ±{int(config.tolerance * 100)}%)"
    )

    current_text = ""
    current_temp = temperature
    repetition_retries = 0
    max_repetition_retries = 2

    for iteration in range(1, config.max_iterations + 1):
        # 1. Calculer état actuel
        current_word_count = count_words_french(current_text)
        words_needed = calculate_missing_words(current_word_count, target_words)

        # Callback de progrès
        if on_progress:
            on_progress(iteration, current_word_count, target_words)

        # 2. Vérifier si cible atteinte (dans tolérance)
        if is_within_tolerance(current_word_count, target_words, config.tolerance):
            logger.info(
                f"✅ {section_name} TERMINÉ - Itération {iteration}: "
                f"{current_word_count} mots (cible: {target_words})"
            )
            return current_text

        # 3. Vérifier si trop long → Troncation intelligente
        max_allowed = int(target_words * (1 + config.tolerance))
        if current_word_count > max_allowed:
            logger.warning(
                f"✂️ {section_name}: Trop long ({current_word_count} mots), "
                f"troncation à {max_allowed}..."
            )
            return truncate_to_word_limit(current_text, target_words, config.tolerance)

        # 4. Construire le prompt pour cette itération
        if iteration == 1:
            # Premier passage - viser 85% de la cible
            first_pass_target = int(target_words * config.first_pass_ratio)
            prompt = f"{base_prompt}\n\n(Consigne: Rédige environ {first_pass_target} mots pour cette partie)."
            logger.info(
                f"{section_name} - Itération 1: génération initiale "
                f"(cible: ~{first_pass_target} mots)"
            )
        else:
            # Passages suivants - SLIDING WINDOW (200 derniers mots)
            context_words = current_text.split()[-config.context_window_words:]
            context_window = " ".join(context_words)

            prompt = f"""
CONTEXTE PRÉCÉDENT (Fin du texte):
"...{context_window}"

══════════════════════════════════════════════════════════════════
📝 ITÉRATION {iteration}/{config.max_iterations}
État: {current_word_count} mots | Cible: {target_words} mots | Manque: {words_needed} mots
══════════════════════════════════════════════════════════════════

CONSIGNE:
Le texte ci-dessus est incomplet. Il manque environ **{words_needed} mots**.
CONTINUE le développement de manière fluide:
- NE RÉPÈTE PAS ce qui a déjà été dit
- Développe de nouveaux aspects ou approfondis les points
- Ajoute environ {words_needed} mots supplémentaires

══════════════════════════════════════════════════════════════════
"""
            logger.info(
                f"{section_name} - Itération {iteration}/{config.max_iterations}: "
                f"{current_word_count} mots, besoin ~{words_needed}"
            )

        # 5. Génération LLM
        try:
            new_chunk = llm_client.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=current_temp,
                max_tokens=max_tokens
            )

            if not new_chunk or not new_chunk.strip():
                logger.warning(f"{section_name} - Itération {iteration}: réponse vide")
                time.sleep(config.backoff_seconds)
                continue

        except Exception as e:
            logger.error(f"{section_name} - Itération {iteration} erreur: {e}")
            time.sleep(config.backoff_seconds * (2 ** (iteration - 1)))
            continue

        # 6. Vérification répétition (itérations > 1)
        if iteration > 1 and detect_repetition(current_text, new_chunk):
            repetition_retries += 1
            logger.warning(
                f"🔄 {section_name}: Répétition détectée "
                f"({repetition_retries}/{max_repetition_retries})"
            )

            if repetition_retries >= max_repetition_retries:
                # Augmenter température pour forcer variation
                current_temp = min(0.8, current_temp + 0.2)
                logger.info(f"Température augmentée à {current_temp}")
                repetition_retries = 0

            time.sleep(config.backoff_seconds)
            continue

        # 7. Assemblage du texte
        if iteration == 1:
            current_text = new_chunk.strip()
        else:
            current_text = current_text.strip() + "\n\n" + new_chunk.strip()

        # Vérifier progrès minimum
        new_word_count = count_words_french(current_text)
        progress = new_word_count - current_word_count

        if progress < config.min_progress_words // 2:
            logger.warning(
                f"{section_name} - Itération {iteration}: progrès insuffisant "
                f"(+{progress} mots, minimum: {config.min_progress_words // 2})"
            )

    # Max iterations atteint - vérifier si acceptable
    final_words = count_words_french(current_text)

    # Tolérance étendue (±10%) en dernier recours
    if is_within_tolerance(final_words, target_words, config.tolerance * 2):
        logger.warning(
            f"⚠️ {section_name} - Terminé avec tolérance étendue: "
            f"{final_words} mots (cible: {target_words})"
        )
        return current_text

    # Échec
    error_msg = (
        f"{section_name} échec après {config.max_iterations} itérations. "
        f"Atteint: {final_words} mots (cible: {target_words})"
    )
    logger.error(error_msg)
    raise GenerationFailedError(error_msg)
