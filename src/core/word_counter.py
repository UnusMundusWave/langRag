"""
Compteur de mots français pour génération LLM itérative.

Implémente un comptage compatible avec Microsoft Word (standard éditorial français).

Règles:
- Les apostrophes séparent les mots (ex: "l'arbre" = 2 mots : "l" et "arbre")
- Les traits d'union séparent les mots (ex: "c'est-à-dire" = 4 mots)
- La ponctuation seule ne compte pas
- Les nombres comptent comme des mots
"""

import re
from typing import List


def count_words_french(text: str) -> int:
    """
    Compte les mots selon la logique éditoriale française standard (proche de MS Word).

    Règles :
    - Les apostrophes séparent les mots (ex: "l'arbre" = 2 mots : "l" et "arbre")
    - Les traits d'union séparent les mots (ex: "c'est-à-dire" = 4 mots)
    - La ponctuation seule ne compte pas
    - Les nombres comptent comme des mots

    Args:
        text: Le texte à analyser

    Returns:
        Le nombre de mots

    Examples:
        >>> count_words_french("L'amour est beau")
        4
        >>> count_words_french("C'est-à-dire")
        4
    """
    if not text or not text.strip():
        return 0

    # 1. Normalisation : Remplacer apostrophes et traits d'union par des espaces
    # On gère l'apostrophe droite (') et courbe (')
    # On gère le trait d'union standard (-)
    clean_text = text.replace("'", " ").replace("'", " ").replace("-", " ")

    # 2. Extraction : Ne garder que les séquences alphanumériques
    # \w+ inclut les lettres (avec accents) et les chiffres
    # On ignore donc la ponctuation pure (.,;?!) qui se retrouve isolée
    words = re.findall(r'\w+', clean_text)

    return len(words)


def is_within_tolerance(current: int, target: int, tolerance: float = 0.05) -> bool:
    """
    Vérifie si le nombre de mots est dans la fourchette de tolérance.

    Args:
        current: Nombre actuel de mots
        target: Cible de mots
        tolerance: Pourcentage de tolérance (0.05 = ±5%)

    Returns:
        True si current est dans [target * (1-tolerance), target * (1+tolerance)]

    Examples:
        >>> is_within_tolerance(812, 800, 0.05)  # +1.5%
        True
        >>> is_within_tolerance(750, 800, 0.05)  # -6.25%
        False
    """
    lower_bound = int(target * (1 - tolerance))
    upper_bound = int(target * (1 + tolerance))
    return lower_bound <= current <= upper_bound


def calculate_missing_words(current: int, target: int) -> int:
    """
    Calcule le nombre de mots manquants pour atteindre la cible.

    Args:
        current: Nombre actuel de mots
        target: Cible de mots

    Returns:
        Nombre de mots à ajouter (0 si déjà atteint ou dépassé)
    """
    return max(0, target - current)


def truncate_to_word_limit(text: str, target: int, tolerance: float = 0.05) -> str:
    """
    Tronque le texte pour respecter la limite haute, en coupant proprement à la fin d'une phrase.

    Stratégie :
    1. On découpe en phrases.
    2. On empile les phrases tant qu'on ne dépasse pas la limite haute (target + tolerance).
    3. Si la première phrase seule dépasse déjà la limite (cas rare), on coupe aux mots.

    Args:
        text: Texte à tronquer
        target: Cible de mots
        tolerance: Pourcentage de tolérance (0.05 = 5%)

    Returns:
        Texte tronqué à la limite haute (fin de phrase propre)
    """
    max_words = int(target * (1 + tolerance))
    current_count = count_words_french(text)

    # Si on est déjà bon, on ne touche à rien
    if current_count <= max_words:
        return text

    # Découpage en phrases (tient compte de . ! ? suivis d'espace ou fin de ligne)
    # Le split garde les délimiteurs grâce aux parenthèses dans la regex
    parts = re.split(r'([.!?]+(?:\s+|$))', text)

    # Reconstruction intelligente
    result_sentences = []
    current_accumulated_words = 0

    # On itère par paire (Phrase + Ponctuation) car le split sépare les deux
    i = 0
    while i < len(parts) - 1:
        sentence_part = parts[i] + parts[i + 1]  # Phrase + Ponctuation

        sentence_words = count_words_french(sentence_part)

        # Si ajouter cette phrase dépasse le max absolu, on arrête
        if current_accumulated_words + sentence_words > max_words:
            break

        result_sentences.append(sentence_part)
        current_accumulated_words += sentence_words
        i += 2

    final_text = "".join(result_sentences).strip()

    # Fallback critique : Si le résultat est vide (ex: une seule phrase géante de 1000 mots)
    # On coupe brutalement aux mots pour respecter la contrainte technique
    if not final_text and text:
        words = text.replace("'", " ").replace("'", " ").split()
        # On prend une approximation (moins précise mais sûre)
        cutoff_index = int(len(words) * (max_words / current_count))
        # On essaie de retrouver la position caractère (approximatif)
        return " ".join(text.split()[:cutoff_index]) + "."

    return final_text


def analyze_text(text: str) -> dict:
    """
    Analyse complète d'un texte.

    Args:
        text: Texte à analyser

    Returns:
        Dict avec word_count, char_count, avg_word_length
    """
    word_count = count_words_french(text)
    char_count = len(text) if text else 0
    avg_len = char_count / word_count if word_count > 0 else 0

    return {
        "word_count": word_count,
        "char_count": char_count,
        "avg_word_length": round(avg_len, 2)
    }
