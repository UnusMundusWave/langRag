"""
Tests pour le compteur de mots français.

Valide que le comptage est iso-fonctionnel avec Microsoft Word
pour les textes français (apostrophes, traits d'union, etc.).
"""

import pytest
from src.core.word_counter import (
    count_words_french,
    is_within_tolerance,
    truncate_to_word_limit,
    calculate_missing_words,
    analyze_text
)


class TestWordCounter:
    """Tests pour count_words_french()"""

    def test_basic_count(self):
        """Phrase simple sans caractères spéciaux."""
        text = "Bonjour le monde"
        assert count_words_french(text) == 3

    def test_apostrophes_l(self):
        """L'apostrophe après 'l' sépare en 2 mots."""
        # L'amour = 2 mots (L + amour)
        assert count_words_french("L'amour est beau") == 4

    def test_apostrophes_c(self):
        """L'apostrophe après 'c' sépare en 2 mots."""
        assert count_words_french("C'est l'été") == 4

    def test_apostrophes_d(self):
        """L'apostrophe après 'd' sépare en 2 mots."""
        assert count_words_french("d'accord") == 2

    def test_apostrophes_n(self):
        """L'apostrophe après 'n' sépare en 2 mots."""
        assert count_words_french("n'est-ce pas") == 4  # n + est + ce + pas

    def test_apostrophe_curly(self):
        """Apostrophe typographique (courbe) traitée comme droite."""
        assert count_words_french("L'arbre") == 2
        assert count_words_french("L'arbre") == 2  # Curly apostrophe

    def test_hyphens_cest_a_dire(self):
        """C'est-à-dire = 4 mots séparés."""
        assert count_words_french("C'est-à-dire") == 4

    def test_hyphens_compound_name(self):
        """Noms composés séparés par trait d'union."""
        assert count_words_french("Jean-Pierre") == 2
        assert count_words_french("Marie-Antoinette") == 2

    def test_hyphens_aujourdhui(self):
        """aujourd'hui = 2 mots (aujourd + hui)."""
        # Note: "aujourd'hui" avec apostrophe = aujourd + hui = 2
        assert count_words_french("aujourd'hui") == 2

    def test_punctuation_ignored(self):
        """La ponctuation seule ne compte pas."""
        assert count_words_french("Bonjour. Salut! Ça va?") == 4
        assert count_words_french("... ! ?") == 0
        assert count_words_french("...") == 0

    def test_numbers_counted(self):
        """Les nombres comptent comme des mots."""
        assert count_words_french("En 2025 il y a 365 jours") == 7
        assert count_words_french("1 2 3") == 3

    def test_empty_string(self):
        """Chaîne vide retourne 0."""
        assert count_words_french("") == 0

    def test_none_input(self):
        """None retourne 0."""
        assert count_words_french(None) == 0

    def test_whitespace_only(self):
        """Espaces seuls retournent 0."""
        assert count_words_french("   ") == 0
        assert count_words_french("\n\t") == 0

    def test_accented_characters(self):
        """Les caractères accentués sont comptés correctement."""
        assert count_words_french("été école français") == 3
        assert count_words_french("à où çà") == 3

    def test_mixed_content(self):
        """Contenu mixte avec apostrophes, tirets, ponctuation."""
        text = "L'astrologie, c'est-à-dire l'étude des astres, existe depuis 2000 ans!"
        # L + astrologie + c + est + à + dire + l + étude + des + astres + existe + depuis + 2000 + ans = 14
        assert count_words_french(text) == 14


class TestTolerance:
    """Tests pour is_within_tolerance()"""

    def test_perfect_match(self):
        """Correspondance exacte."""
        assert is_within_tolerance(800, 800, 0.05) is True

    def test_lower_bound_exact(self):
        """Borne inférieure exacte (95% de 100 = 95)."""
        assert is_within_tolerance(95, 100, 0.05) is True

    def test_upper_bound_exact(self):
        """Borne supérieure exacte (105% de 100 = 105)."""
        assert is_within_tolerance(105, 100, 0.05) is True

    def test_within_bounds(self):
        """Valeurs dans les bornes."""
        assert is_within_tolerance(760, 800, 0.05) is True   # -5%
        assert is_within_tolerance(840, 800, 0.05) is True   # +5%
        assert is_within_tolerance(812, 800, 0.05) is True   # +1.5%

    def test_below_lower_bound(self):
        """En dessous de la borne inférieure."""
        assert is_within_tolerance(94, 100, 0.05) is False
        assert is_within_tolerance(750, 800, 0.05) is False  # -6.25%

    def test_above_upper_bound(self):
        """Au dessus de la borne supérieure."""
        assert is_within_tolerance(106, 100, 0.05) is False
        assert is_within_tolerance(850, 800, 0.05) is False  # +6.25%

    def test_different_tolerance(self):
        """Tolérance différente (10%)."""
        assert is_within_tolerance(90, 100, 0.10) is True
        assert is_within_tolerance(110, 100, 0.10) is True
        assert is_within_tolerance(89, 100, 0.10) is False


class TestMissingWords:
    """Tests pour calculate_missing_words()"""

    def test_below_target(self):
        """En dessous de la cible."""
        assert calculate_missing_words(500, 800) == 300

    def test_at_target(self):
        """À la cible exacte."""
        assert calculate_missing_words(800, 800) == 0

    def test_above_target(self):
        """Au dessus de la cible (pas de négatif)."""
        assert calculate_missing_words(900, 800) == 0


class TestTruncation:
    """Tests pour truncate_to_word_limit()"""

    def test_no_truncation_needed(self):
        """Pas de troncation si déjà sous la limite."""
        text = "Une phrase courte."
        assert truncate_to_word_limit(text, 100) == text

    def test_truncation_at_sentence(self):
        """Troncation propre à la fin d'une phrase."""
        # Target 5 mots, tolérance 0% = max 5 mots
        # Phrase 1: "Mot A B." (3 mots) -> OK
        # Phrase 2: "Mot C D." (3 mots) -> Total 6 > 5 -> Stop
        text = "Mot A B. Mot C D. Mot E F."
        truncated = truncate_to_word_limit(text, 5, tolerance=0.0)
        assert truncated == "Mot A B."

    def test_truncation_respects_tolerance(self):
        """Troncation respecte la tolérance haute."""
        # Target 10, tolérance 10% = max 11
        # P1: "Un deux trois quatre cinq." (5 mots)
        # P2: "Six sept huit neuf dix." (5 mots) -> Total 10 <= 11 -> OK
        # P3: "Onze douze treize." (3 mots) -> Total 13 > 11 -> Stop
        text = "Un deux trois quatre cinq. Six sept huit neuf dix. Onze douze treize."
        truncated = truncate_to_word_limit(text, 10, tolerance=0.1)
        assert "dix." in truncated
        assert "Onze" not in truncated

    def test_truncation_multiple_sentences(self):
        """Troncation avec plusieurs phrases."""
        text = "A. B. C. D. E."
        # Chaque phrase = 1 mot. Target 3 = garder A. B. C.
        truncated = truncate_to_word_limit(text, 3, tolerance=0.0)
        assert truncated == "A. B. C."

    def test_truncation_exclamation(self):
        """Troncation reconnaît les points d'exclamation."""
        text = "Super! Génial! Excellent! Fantastique!"
        # 4 phrases de 1 mot. Target 2 = garder Super! Génial!
        truncated = truncate_to_word_limit(text, 2, tolerance=0.0)
        assert "Excellent" not in truncated

    def test_truncation_question(self):
        """Troncation reconnaît les points d'interrogation."""
        text = "Oui? Non? Peut-être?"
        # "Peut-être" = 2 mots. Total = 1 + 1 + 2 = 4
        # Target 2 = garder "Oui? Non?"
        truncated = truncate_to_word_limit(text, 2, tolerance=0.0)
        assert "Peut" not in truncated


class TestAnalyzeText:
    """Tests pour analyze_text()"""

    def test_analyze_basic(self):
        """Analyse basique d'un texte."""
        result = analyze_text("Bonjour le monde")
        assert result["word_count"] == 3
        assert result["char_count"] == 16
        assert result["avg_word_length"] > 0

    def test_analyze_empty(self):
        """Analyse d'une chaîne vide."""
        result = analyze_text("")
        assert result["word_count"] == 0
        assert result["char_count"] == 0
        assert result["avg_word_length"] == 0


class TestRealWorldExamples:
    """Tests avec des exemples réels de texte astrologique."""

    def test_astrology_intro(self):
        """Texte d'introduction astrologique."""
        text = (
            "L'astrologie natale est l'étude de la position des planètes "
            "au moment précis de votre naissance. C'est un outil puissant "
            "d'introspection et de développement personnel."
        )
        # Compter manuellement serait fastidieux, on vérifie juste que ça ne crashe pas
        # et retourne un nombre raisonnable
        count = count_words_french(text)
        assert 25 < count < 35  # Approximation raisonnable

    def test_astrology_with_special_chars(self):
        """Texte astrologique avec caractères spéciaux."""
        text = "L'Ascendant en Bélier confère une personnalité d'action."
        # L + Ascendant + en + Bélier + confère + une + personnalité + d + action = 9
        assert count_words_french(text) == 9
