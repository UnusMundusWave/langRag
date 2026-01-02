"""Générateur LaTeX pour rapports astrologiques.

Convertit les sections de rapport en document LaTeX professionnel
avec citations en bas de page.

Usage:
    from src.export.latex_generator import LaTeXGenerator

    generator = LaTeXGenerator()
    latex_content = generator.generate(
        client_name="Marie Dupont",
        birth_date="15 avril 1990",
        birth_place="Paris, France",
        sections=[
            {"title": "Vue d'Ensemble", "content": "...", "citations": [...]}
        ]
    )
"""
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from jinja2 import Environment, FileSystemLoader, select_autoescape
from datetime import datetime
import re
import logging

logger = logging.getLogger(__name__)


class LaTeXGenerator:
    """Convertit sections de rapport en LaTeX."""

    # Syntaxe Jinja2 modifiée pour éviter conflits avec LaTeX
    JINJA_BLOCK_START = '((*'
    JINJA_BLOCK_END = '*))'
    JINJA_VAR_START = '((('
    JINJA_VAR_END = ')))'
    JINJA_COMMENT_START = '((#'
    JINJA_COMMENT_END = '#))'

    def __init__(self, template_dir: Optional[Path] = None):
        """Initialise le générateur.

        Args:
            template_dir: Répertoire des templates LaTeX
                         Par défaut: src/export/templates/
        """
        if template_dir is None:
            template_dir = Path(__file__).parent / "templates"

        self.template_dir = Path(template_dir)

        # Configurer Jinja2 avec syntaxe alternative
        self.env = Environment(
            loader=FileSystemLoader(str(self.template_dir)),
            autoescape=False,  # Pas d'échappement auto (on gère manuellement)
            block_start_string=self.JINJA_BLOCK_START,
            block_end_string=self.JINJA_BLOCK_END,
            variable_start_string=self.JINJA_VAR_START,
            variable_end_string=self.JINJA_VAR_END,
            comment_start_string=self.JINJA_COMMENT_START,
            comment_end_string=self.JINJA_COMMENT_END,
        )

        # Ajouter filtres personnalisés
        self._register_custom_filters()

        logger.info(f"LaTeXGenerator initialisé (templates: {self.template_dir})")

    def _register_custom_filters(self) -> None:
        """Enregistre les filtres Jinja2 personnalisés."""

        def lettrine_safe(text: str, length: int = 50) -> str:
            """Extrait le texte pour la lettrine de manière sécurisée.

            Utilisé pour le deuxième argument de \\lettrine{X}{texte}
            où X est la lettre drop-cap et texte est le reste du mot/phrase.

            IMPORTANT: Supprime les sauts de ligne qui cassent \\lettrine.

            Args:
                text: Texte après la première lettre
                length: Nombre de caractères à extraire

            Returns:
                Texte tronqué et propre pour LaTeX
            """
            if not text:
                return ""

            # CRITICAL: Remplacer les sauts de ligne par des espaces
            # \lettrine ne peut pas contenir de paragraphe
            text = text.replace('\n\n', ' ').replace('\n', ' ')
            text = ' '.join(text.split())  # Normaliser espaces multiples

            # Extraire les premiers caractères
            extracted = text[:length] if len(text) > length else text

            # Trouver une coupure naturelle (espace) pour éviter de couper un mot
            if len(text) > length:
                last_space = extracted.rfind(' ')
                if last_space > length // 2:  # Si on a un espace dans la 2e moitié
                    extracted = extracted[:last_space]

            return extracted.strip()

        def first_paragraph(text: str) -> str:
            """Extrait le premier paragraphe d'un texte.

            Utilisé pour la lettrine - ne prend que le premier bloc.
            """
            if not text:
                return ""

            # Trouver le premier saut de paragraphe
            para_break = text.find('\n\n')
            if para_break > 0:
                return text[:para_break].replace('\n', ' ').strip()

            # Pas de saut de paragraphe, retourner tout (nettoyé)
            return text.replace('\n', ' ').strip()

        def after_first_paragraph(text: str) -> str:
            """Retourne le texte après le premier paragraphe."""
            if not text:
                return ""

            para_break = text.find('\n\n')
            if para_break > 0:
                return text[para_break:].strip()

            return ""

        # Enregistrer les filtres
        self.env.filters['lettrine_safe'] = lettrine_safe
        self.env.filters['first_paragraph'] = first_paragraph
        self.env.filters['after_first_paragraph'] = after_first_paragraph

    def generate(
        self,
        client_name: str,
        birth_date: str,
        birth_place: str,
        sections: List[Dict[str, Any]],
        birth_data: Optional[Dict] = None,
        planets: Optional[Dict] = None,
        aspects: Optional[List[Dict]] = None,
        charts: Optional[List[Dict]] = None,
        generation_date: Optional[str] = None,
        template_name: str = "astrology_report.tex"
    ) -> str:
        """Génère le document LaTeX complet.

        Args:
            client_name: Nom du client
            birth_date: Date de naissance formatée
            birth_place: Lieu de naissance
            sections: Liste de {"title": str, "content": str, "citations": List}
            birth_data: Données de naissance complètes (optionnel)
            planets: Positions planétaires (optionnel)
            aspects: Aspects majeurs (optionnel)
            charts: Graphiques astrologiques (optionnel)
                    Liste de {"filename": str, "caption": str, "width_cm": float}
            generation_date: Date de génération (défaut: aujourd'hui)
            template_name: Nom du fichier template

        Returns:
            Code LaTeX complet
        """
        template = self.env.get_template(template_name)

        # Échapper et traiter les sections avec footnotes intégrées
        processed_sections = []
        for section in sections:
            # Convertir le contenu Markdown en LaTeX
            content_latex = self._escape_latex(section.get("content", ""))

            # Intégrer les citations comme footnotes académiques
            citations = section.get("citations", [])
            if citations:
                content_latex = self._embed_citations_as_footnotes(
                    content_latex,
                    citations
                )

            processed_sections.append({
                "title": self._escape_latex_simple(section.get("title", "Section")),
                "content": content_latex
            })

        # Traiter les charts si fournis
        processed_charts = None
        if charts:
            processed_charts = []
            for chart in charts:
                processed_charts.append({
                    "filename": chart.get("filename", ""),
                    "caption": self._escape_latex(chart.get("caption", "")),
                    "width_cm": chart.get("width_cm", 8.0)
                })

        # Échapper les données de naissance
        processed_birth_data = None
        if birth_data:
            processed_birth_data = {
                "date": self._escape_latex(str(birth_data.get("date", ""))),
                "time": self._escape_latex(str(birth_data.get("time", ""))),
                "location": self._escape_latex(str(birth_data.get("location", "")))
            }

        # Échapper les planètes (contient des _ comme Noeud_Nord)
        processed_planets = None
        if planets:
            processed_planets = {}
            for planet_name, planet_data in planets.items():
                escaped_name = self._escape_latex(str(planet_name))
                processed_planets[escaped_name] = {
                    "sign": self._escape_latex(str(planet_data.get("sign", ""))),
                    "house": str(planet_data.get("house", "")),
                    "degree": planet_data.get("degree", "")
                }

        # Échapper les aspects
        processed_aspects = None
        if aspects:
            processed_aspects = []
            for aspect in aspects:
                processed_aspects.append({
                    "planet1": self._escape_latex(str(aspect.get("planet1", ""))),
                    "aspect_type": self._escape_latex(str(aspect.get("aspect_type", ""))),
                    "planet2": self._escape_latex(str(aspect.get("planet2", ""))),
                    "orb": aspect.get("orb", "")
                })

        # Rendre le template
        latex_content = template.render(
            client_name=self._escape_latex(client_name),
            birth_date=self._escape_latex(birth_date),
            birth_place=self._escape_latex(birth_place),
            sections=processed_sections,
            birth_data=processed_birth_data,
            planets=processed_planets,
            aspects=processed_aspects,
            charts=processed_charts,
            generation_date=generation_date or datetime.now().strftime("%d/%m/%Y à %H:%M")
        )

        logger.info(f"LaTeX généré: {len(latex_content)} caractères, {len(sections)} sections")
        return latex_content

    def generate_from_markdown(
        self,
        markdown_content: str,
        client_name: str,
        birth_date: str = "",
        birth_place: str = "",
        chart_elements: Optional[Dict] = None
    ) -> str:
        """Génère LaTeX depuis un rapport Markdown existant.

        Parse le Markdown pour extraire les sections et convertit en LaTeX.

        Args:
            markdown_content: Contenu Markdown du rapport
            client_name: Nom du client
            birth_date: Date de naissance
            birth_place: Lieu de naissance
            chart_elements: Éléments du thème (planets, aspects)

        Returns:
            Code LaTeX complet
        """
        sections = self._parse_markdown_sections(markdown_content)

        planets = None
        aspects = None
        if chart_elements:
            planets = chart_elements.get("planets")
            aspects = chart_elements.get("aspects")

        return self.generate(
            client_name=client_name,
            birth_date=birth_date,
            birth_place=birth_place,
            sections=sections,
            planets=planets,
            aspects=aspects
        )

    def _parse_markdown_sections(self, markdown: str) -> List[Dict[str, Any]]:
        """Parse un document Markdown en sections.

        Args:
            markdown: Contenu Markdown

        Returns:
            Liste de {"title": str, "content": str, "citations": List}
        """
        sections = []

        # Pattern pour titres de section (## ou ###)
        section_pattern = r'^##\s+(.+?)$'

        lines = markdown.split('\n')
        current_section = None
        current_content = []

        for line in lines:
            match = re.match(section_pattern, line, re.MULTILINE)

            if match:
                # Sauvegarder section précédente
                if current_section:
                    content = '\n'.join(current_content).strip()
                    content_clean, citations = self.extract_citations_from_content(content)
                    sections.append({
                        "title": current_section,
                        "content": content_clean,
                        "citations": citations
                    })

                # Nouvelle section
                current_section = match.group(1).strip()
                current_content = []
            else:
                if current_section:
                    current_content.append(line)

        # Dernière section
        if current_section:
            content = '\n'.join(current_content).strip()
            content_clean, citations = self.extract_citations_from_content(content)
            sections.append({
                "title": current_section,
                "content": content_clean,
                "citations": citations
            })

        return sections

    def extract_citations_from_content(self, content: str) -> Tuple[str, List[Dict]]:
        """Extrait citations inline et les convertit en footnotes.

        Transforme les références [Document X - Source: ...] en citations.

        Args:
            content: Texte avec citations inline

        Returns:
            (content_sans_citations, liste_citations)
        """
        citations = []

        # Pattern: [Document X - Source: ...]
        pattern = r'\[Document\s+(\d+)\s*-\s*Source:\s*([^\]]+)\]'

        def replace_citation(match):
            doc_num = match.group(1)
            source = match.group(2).strip()
            citations.append({
                "num": doc_num,
                "source": source,
                "details": ""
            })
            # Ne pas ajouter de footnotemark ici - on utilise \footnote dans le template
            return ""

        cleaned = re.sub(pattern, replace_citation, content)

        # Nettoyer les espaces multiples
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        cleaned = cleaned.strip()

        return cleaned, citations

    def _embed_citations_as_footnotes(
        self,
        content: str,
        citations: List[Dict]
    ) -> str:
        """Intègre les citations comme notes de bas de page académiques.

        Insère les footnotes directement dans le contenu LaTeX.

        Args:
            content: Contenu LaTeX
            citations: Liste de citations à insérer

        Returns:
            Contenu avec footnotes intégrées
        """
        if not citations:
            return content

        # Construire les footnotes formatées
        footnotes_latex = []
        for citation in citations:
            source = citation.get("source", "")
            details = citation.get("details", "")

            # Format académique: Source, détails
            if details:
                footnote_text = f"{source}, {details}"
            else:
                footnote_text = source

            # Échapper les caractères LaTeX dans la footnote
            footnote_text = self._escape_latex_simple(footnote_text)
            footnotes_latex.append(f"\\footnote{{{footnote_text}}}")

        # Insérer les footnotes à la fin du premier paragraphe
        # ou après le premier point si le contenu est court
        if footnotes_latex:
            # Chercher la fin du premier paragraphe ou première phrase
            first_para_end = content.find('\n\n')
            first_sentence_end = content.find('.')

            if first_sentence_end > 0 and (first_para_end < 0 or first_sentence_end < first_para_end):
                # Insérer après la première phrase
                insert_pos = first_sentence_end + 1
            elif first_para_end > 0:
                # Insérer à la fin du premier paragraphe
                insert_pos = first_para_end
            else:
                # Insérer à la fin
                insert_pos = len(content)

            # Insérer toutes les footnotes
            footnotes_str = ''.join(footnotes_latex)
            content = content[:insert_pos] + footnotes_str + content[insert_pos:]

        return content

    def _format_academic_citation(self, citation: Dict) -> str:
        """Formate une citation en style académique.

        Format: Auteur, *Titre*, Année, p. XX

        Args:
            citation: Dictionnaire avec source, details, etc.

        Returns:
            Citation formatée pour LaTeX
        """
        parts = []

        source = citation.get("source", "")
        details = citation.get("details", "")
        author = citation.get("author", "")
        year = citation.get("year", "")
        page = citation.get("page", "")

        # Si on a un auteur séparé
        if author:
            parts.append(author)

        # Titre en italique
        if source:
            parts.append(f"\\textit{{{self._escape_latex_simple(source)}}}")

        # Année
        if year:
            parts.append(str(year))

        # Page ou détails
        if page:
            parts.append(f"p.~{page}")
        elif details:
            parts.append(self._escape_latex_simple(details))

        return ", ".join(parts) if parts else ""

    def _escape_latex_simple(self, text: str) -> str:
        """Échappe les caractères spéciaux LaTeX (sans conversion Markdown).

        Args:
            text: Texte brut

        Returns:
            Texte échappé pour LaTeX
        """
        if not text:
            return ""

        # Supprimer les emojis et caractères Unicode problématiques
        text = self._remove_problematic_unicode(text)

        # Ordre important: & doit être échappé avant les autres
        replacements = [
            ('\\', r'\textbackslash{}'),
            ('&', r'\&'),
            ('%', r'\%'),
            ('$', r'\$'),
            ('#', r'\#'),
            ('_', r'\_'),
            ('{', r'\{'),
            ('}', r'\}'),
            ('~', r'\textasciitilde{}'),
            ('^', r'\textasciicircum{}'),
            ('°', r'\textdegree{}'),
            ('€', r'\texteuro{}'),
            ('©', r'\textcopyright{}'),
            ('®', r'\textregistered{}'),
            ('™', r'\texttrademark{}'),
        ]

        # Appliquer les remplacements
        for char, replacement in replacements:
            text = text.replace(char, replacement)

        # Convertir les guillemets français
        text = text.replace('«', r'\og{}')
        text = text.replace('»', r'\fg{}')

        return text

    def _clean_llm_artifacts(self, text: str) -> str:
        """Nettoie les artefacts générés par LLM/RAG.

        Supprime les marqueurs de citation, placeholders, balises Harmony (GPT-OSS),
        et formatages incorrects typiques des sorties LLM.

        Args:
            text: Texte avec artefacts potentiels

        Returns:
            Texte nettoyé
        """
        if not text:
            return ""

        # === Balises Protocole Harmony (GPT-OSS) ===
        # Défense en profondeur - normalement nettoyé en amont dans llm_client
        # Supprime les blocs analysis (raisonnement interne)
        text = re.sub(
            r'<\|?channel\|?>?\s*analysis\s*<\|?message\|?>?.*?<\|?end\|?>?',
            '',
            text,
            flags=re.DOTALL | re.IGNORECASE
        )
        # Nettoie les balises résiduelles
        text = re.sub(r'<\|?channel\|?>?\s*\w+\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'<\|?message\|?>?', '', text, flags=re.IGNORECASE)
        text = re.sub(r'<\|?end\|?>?', '', text, flags=re.IGNORECASE)
        text = re.sub(r'<\|?start\|?>?', '', text, flags=re.IGNORECASE)

        # === Marqueurs de citation RAG ===
        # [cite_start], [cite_end], [cite:X]
        text = re.sub(r'\[cite_start\]', '', text)
        text = re.sub(r'\[cite_end\]', '', text)
        text = re.sub(r'\[cite:\d+\]', '', text)
        text = re.sub(r'\[citation\s*needed\]', '', text, flags=re.IGNORECASE)

        # === Marqueurs de placeholder ===
        # <<<...>>>, <<...>>, [[...]]
        text = re.sub(r'<<<[^>]*>>>', '', text)
        text = re.sub(r'<<[^>]*>>', '', text)
        text = re.sub(r'\[\[[^\]]*\]\]', '', text)

        # === Artefacts de prompt/template ===
        # {variable}, {{variable}}
        text = re.sub(r'\{\{[^}]+\}\}', '', text)

        # === Répétitions de mots (Soleil Soleil) ===
        # Détecte un mot répété immédiatement
        text = re.sub(r'\b(\w+)\s+\1\b', r'\1', text)

        # === Formatage des degrés ===
        # Convertir 25.21025983492342° → 25.2°
        def format_degree(match):
            value = float(match.group(1))
            return f"{value:.1f}"

        text = re.sub(r'(\d+\.\d{3,})(°|ř|deg)', format_degree, text)

        # === Caractères corrompus ===
        text = text.replace('ř', '°')  # ř souvent utilisé à la place de °

        # === Espaces manquants après nombres ===
        # "Maison12" → "Maison 12"
        text = re.sub(r'([a-zA-Zéèêëàâäùûüôöîï])(\d)', r'\1 \2', text)

        # === Nettoyage des espaces multiples ===
        text = re.sub(r'  +', ' ', text)
        text = re.sub(r'\n\n\n+', '\n\n', text)

        return text.strip()

    def _remove_problematic_unicode(self, text: str) -> str:
        """Supprime ou remplace les caractères Unicode problématiques pour LaTeX.

        Args:
            text: Texte avec caractères Unicode

        Returns:
            Texte nettoyé
        """
        if not text:
            return ""

        # Remplacements Unicode → équivalents ASCII/LaTeX
        unicode_replacements = {
            # Emojis numériques
            '1️⃣': '(1)',
            '2️⃣': '(2)',
            '3️⃣': '(3)',
            '4️⃣': '(4)',
            '5️⃣': '(5)',
            '6️⃣': '(6)',
            '7️⃣': '(7)',
            '8️⃣': '(8)',
            '9️⃣': '(9)',
            '0️⃣': '(0)',
            # Flèches
            '→': r'$\rightarrow$',
            '←': r'$\leftarrow$',
            '↔': r'$\leftrightarrow$',
            '↑': r'$\uparrow$',
            '↓': r'$\downarrow$',
            '⇒': r'$\Rightarrow$',
            '⇐': r'$\Leftarrow$',
            '⇔': r'$\Leftrightarrow$',
            # Symboles astrologiques
            '☉': 'Soleil',
            '☽': 'Lune',
            '☿': 'Mercure',
            '♀': 'Venus',
            '♂': 'Mars',
            '♃': 'Jupiter',
            '♄': 'Saturne',
            '♅': 'Uranus',
            '♆': 'Neptune',
            '♇': 'Pluton',
            '℞': '(R)',  # Rétrograde
            # Symboles de check/croix
            '✓': r'$\checkmark$',
            '✗': 'X',
            '✔': r'$\checkmark$',
            '✘': 'X',
            '✅': '[OK]',
            '❌': '[X]',
            # Symboles divers
            '•': r'$\bullet$',
            '·': r'$\cdot$',
            '…': '...',
            '—': '--',
            '–': '-',
            ''': "'",
            ''': "'",
            '"': '"',
            '"': '"',
            '„': '"',
            # Symboles mathématiques courants
            '±': r'$\pm$',
            '×': r'$\times$',
            '÷': r'$\div$',
            '≈': r'$\approx$',
            '≠': r'$\neq$',
            '≤': r'$\leq$',
            '≥': r'$\geq$',
            '∞': r'$\infty$',
            # Exposants
            '¹': r'$^1$',
            '²': r'$^2$',
            '³': r'$^3$',
            'ᵉ': 'e',
            'ᵗʰ': 'th',
            # Autres symboles problématiques
            '‑': '-',  # Tiret insécable
            '\u200b': '',  # Zero-width space
            '\u00a0': ' ',  # Non-breaking space
            '\ufeff': '',  # BOM
        }

        for char, replacement in unicode_replacements.items():
            text = text.replace(char, replacement)

        # Supprimer les emojis restants (tout caractère au-delà de BMP sauf math)
        # Garder les caractères latins étendus, grec, etc.
        cleaned_chars = []
        for char in text:
            code = ord(char)
            # Garder: ASCII, Latin étendu, Grec, quelques symboles
            if code < 0x2000 or (0x2000 <= code < 0x2100):  # Ponctuation générale
                cleaned_chars.append(char)
            elif 0x2100 <= code < 0x2200:  # Symboles letterlike (attention)
                cleaned_chars.append(char)
            elif code >= 0x10000:  # Emojis et autres caractères supplementary
                cleaned_chars.append('')  # Supprimer
            else:
                cleaned_chars.append(char)

        return ''.join(cleaned_chars)

    def _escape_latex(self, text: str) -> str:
        """Convertit Markdown en LaTeX et échappe les caractères spéciaux.

        Pipeline complet: Markdown → LaTeX avec échappement.

        Args:
            text: Texte Markdown ou brut

        Returns:
            Texte LaTeX propre
        """
        if not text:
            return ""

        # Convertir Markdown en LaTeX d'abord
        text = self._markdown_to_latex(text)

        return text

    def _markdown_to_latex(self, text: str) -> str:
        """Convertit le Markdown en LaTeX.

        Gère:
        - Tableaux Markdown → tableaux LaTeX
        - **bold** → \\textbf{}
        - *italic* → \\textit{}
        - Listes à puces → itemize
        - Listes numérotées → enumerate
        - Sous-titres ### → subsection
        - Séparateurs ---
        - Blockquotes > → quote environment

        Args:
            text: Texte Markdown

        Returns:
            Texte LaTeX
        """
        if not text:
            return ""

        # Nettoyer les artefacts LLM/RAG d'abord
        text = self._clean_llm_artifacts(text)

        # Nettoyer les caractères Unicode problématiques
        text = self._remove_problematic_unicode(text)

        lines = text.split('\n')
        result_lines = []
        in_list = False
        list_type = None  # 'itemize' ou 'enumerate'
        in_table = False
        table_lines = []

        i = 0
        while i < len(lines):
            line = lines[i]

            # === TABLEAUX MARKDOWN ===
            if '|' in line and not in_table:
                # Vérifier si c'est un vrai tableau (au moins 2 |)
                if line.count('|') >= 2:
                    # Collecter toutes les lignes du tableau
                    table_lines = [line]
                    j = i + 1
                    while j < len(lines) and '|' in lines[j]:
                        table_lines.append(lines[j])
                        j += 1
                    # Convertir le tableau
                    latex_table = self._convert_markdown_table(table_lines)
                    result_lines.append(latex_table)
                    i = j
                    continue

            # === FERMER LISTE SI NÉCESSAIRE ===
            if in_list and not line.strip().startswith(('-', '*', '•')) and not re.match(r'^\d+\.', line.strip()):
                if line.strip():  # Ligne non vide qui n'est pas un item
                    result_lines.append(f'\\end{{{list_type}}}')
                    in_list = False
                    list_type = None

            # === SOUS-TITRES ===
            if line.startswith('#### '):
                title = line[5:].strip()
                title = self._escape_latex_simple(title)
                result_lines.append(f'\\paragraph{{{title}}}')
                i += 1
                continue
            elif line.startswith('### '):
                title = line[4:].strip()
                title = self._escape_latex_simple(title)
                result_lines.append(f'\\subsubsection*{{{title}}}')
                i += 1
                continue
            elif line.startswith('## '):
                title = line[3:].strip()
                title = self._escape_latex_simple(title)
                result_lines.append(f'\\subsection*{{{title}}}')
                i += 1
                continue

            # === SÉPARATEURS ===
            if re.match(r'^-{3,}$', line.strip()) or re.match(r'^\*{3,}$', line.strip()):
                result_lines.append('\\vspace{1em}\\hrule\\vspace{1em}')
                i += 1
                continue

            # === BLOCKQUOTES ===
            if line.strip().startswith('>'):
                # Collecter toutes les lignes de citation
                quote_lines = []
                while i < len(lines) and lines[i].strip().startswith('>'):
                    quote_text = lines[i].strip()[1:].strip()  # Enlever le >
                    quote_lines.append(quote_text)
                    i += 1
                # Convertir en environnement quote LaTeX
                quote_content = ' '.join(quote_lines)
                quote_content = self._convert_inline_markdown(quote_content)
                result_lines.append('\\begin{quote}')
                result_lines.append(f'\\textit{{{quote_content}}}')
                result_lines.append('\\end{quote}')
                continue

            # === LISTES À PUCES ===
            bullet_match = re.match(r'^(\s*)[-*•]\s+(.+)$', line)
            if bullet_match:
                if not in_list or list_type != 'itemize':
                    if in_list:
                        result_lines.append(f'\\end{{{list_type}}}')
                    result_lines.append('\\begin{itemize}')
                    in_list = True
                    list_type = 'itemize'
                item_content = bullet_match.group(2)
                item_content = self._convert_inline_markdown(item_content)
                result_lines.append(f'  \\item {item_content}')
                i += 1
                continue

            # === LISTES NUMÉROTÉES ===
            num_match = re.match(r'^(\s*)\d+\.\s+(.+)$', line)
            if num_match:
                if not in_list or list_type != 'enumerate':
                    if in_list:
                        result_lines.append(f'\\end{{{list_type}}}')
                    result_lines.append('\\begin{enumerate}')
                    in_list = True
                    list_type = 'enumerate'
                item_content = num_match.group(2)
                item_content = self._convert_inline_markdown(item_content)
                result_lines.append(f'  \\item {item_content}')
                i += 1
                continue

            # === LIGNE NORMALE ===
            # Fermer liste si ligne vide
            if not line.strip() and in_list:
                result_lines.append(f'\\end{{{list_type}}}')
                in_list = False
                list_type = None
                result_lines.append('')
                i += 1
                continue

            # Convertir inline markdown et échapper
            converted_line = self._convert_inline_markdown(line)
            result_lines.append(converted_line)
            i += 1

        # Fermer liste ouverte à la fin
        if in_list:
            result_lines.append(f'\\end{{{list_type}}}')

        return '\n'.join(result_lines)

    def _convert_inline_markdown(self, text: str) -> str:
        """Convertit le Markdown inline en LaTeX.

        Gère: **bold**, *italic*, `code`, [liens]

        Args:
            text: Ligne de texte

        Returns:
            Texte avec LaTeX inline
        """
        if not text:
            return ""

        # D'abord nettoyer les caractères Unicode problématiques
        text = self._remove_problematic_unicode(text)

        # Protéger les commandes LaTeX existantes
        # (Ne pas toucher aux \ déjà présents)

        # **bold** → \textbf{} (avant *italic* pour éviter conflits)
        text = re.sub(r'\*\*([^*]+)\*\*', r'\\textbf{\1}', text)

        # *italic* → \textit{} (seulement avec astérisques, pas underscores)
        # Les underscores sont trop ambigus (variables, noms techniques)
        text = re.sub(r'\*([^*]+)\*', r'\\textit{\1}', text)

        # `code` → \texttt{}
        text = re.sub(r'`([^`]+)`', r'\\texttt{\1}', text)

        # Échapper les caractères spéciaux restants
        # (après conversion Markdown pour ne pas casser les commandes)
        text = self._escape_remaining_chars(text)

        return text

    def _escape_remaining_chars(self, text: str) -> str:
        """Échappe les caractères spéciaux LaTeX restants.

        Appelé APRÈS la conversion Markdown pour ne pas casser les commandes.
        Protège les formules mathématiques $...$ avant l'échappement.
        """
        if not text:
            return ""

        # Protéger les formules mathématiques $...$ en les remplaçant temporairement
        # Utiliser des marqueurs sans underscores pour éviter l'échappement
        math_formulas = []
        def protect_math(match):
            math_formulas.append(match.group(0))
            return f'PROTECTEDMATHFORMULA{len(math_formulas) - 1}ENDPROTECTED'

        # Protéger $...$ (mode math inline)
        text = re.sub(r'\$[^$]+\$', protect_math, text)

        # Ne pas toucher aux commandes LaTeX (\textbf, \textit, etc.)
        # Échapper seulement les caractères isolés

        # & → \& (sauf si déjà échappé)
        text = re.sub(r'(?<!\\)&', r'\\&', text)

        # % → \% (sauf si déjà échappé)
        text = re.sub(r'(?<!\\)%', r'\\%', text)

        # $ → \$ (sauf si déjà échappé) - maintenant les formules sont protégées
        text = re.sub(r'(?<!\\)\$', r'\\$', text)

        # # → \# (sauf si déjà échappé)
        text = re.sub(r'(?<!\\)#', r'\\#', text)

        # _ → \_ (TOUS les underscores sauf si déjà échappé)
        # En LaTeX, tous les underscores doivent être échappés en dehors du mode math
        text = re.sub(r'(?<!\\)_', r'\\_', text)

        # ^ → \textasciicircum{}
        text = re.sub(r'(?<!\\)\^', r'\\textasciicircum{}', text)

        # ° → \textdegree{}
        text = text.replace('°', r'\textdegree{}')

        # Guillemets français
        text = text.replace('«', r'\og{}')
        text = text.replace('»', r'\fg{}')

        # Restaurer les formules mathématiques
        for i, formula in enumerate(math_formulas):
            text = text.replace(f'PROTECTEDMATHFORMULA{i}ENDPROTECTED', formula)

        return text

    def _convert_markdown_table(self, table_lines: list) -> str:
        """Convertit un tableau Markdown en tableau LaTeX.

        Args:
            table_lines: Lignes du tableau Markdown

        Returns:
            Code LaTeX du tableau
        """
        if not table_lines:
            return ""

        # Parser les lignes
        rows = []
        has_header = False

        for i, line in enumerate(table_lines):
            # Nettoyer la ligne
            line = line.strip()
            if line.startswith('|'):
                line = line[1:]
            if line.endswith('|'):
                line = line[:-1]

            # Vérifier si c'est la ligne de séparation (|---|---|)
            if re.match(r'^[\s\-:|]+$', line):
                has_header = True
                continue

            # Parser les cellules
            cells = [cell.strip() for cell in line.split('|')]
            rows.append(cells)

        if not rows:
            return ""

        # Déterminer le nombre de colonnes
        num_cols = max(len(row) for row in rows)

        # Construire le tableau LaTeX
        col_spec = 'l' * num_cols  # Alignement à gauche par défaut
        latex_lines = []

        latex_lines.append('\\begin{center}')
        latex_lines.append(f'\\begin{{tabular}}{{{col_spec}}}')
        latex_lines.append('\\toprule')

        for i, row in enumerate(rows):
            # Compléter avec des cellules vides si nécessaire
            while len(row) < num_cols:
                row.append('')

            # Échapper le contenu des cellules
            escaped_cells = [self._escape_latex_simple(cell) for cell in row]
            latex_lines.append(' & '.join(escaped_cells) + ' \\\\')

            # Ajouter ligne après header
            if i == 0 and has_header:
                latex_lines.append('\\midrule')

        latex_lines.append('\\bottomrule')
        latex_lines.append('\\end{tabular}')
        latex_lines.append('\\end{center}')

        return '\n'.join(latex_lines)

    # =========================================================================
    # EPIC BIOGRAPHY GENERATION
    # =========================================================================

    def generate_epic(
        self,
        epic_name: str,
        acts: List[Dict[str, Any]],
        invocation: Optional[str] = None,
        colophon: Optional[str] = None,
        prologue: Optional[str] = None,
        original_biography: Optional[str] = None,
        sources: Optional[Dict[str, str]] = None,
        generation_date: Optional[str] = None,
        template_name: str = "epic_biography_report.tex"
    ) -> str:
        """Génère le document LaTeX pour une épopée biographique.

        Args:
            epic_name: Nom du héros de l'épopée
            acts: Liste des actes [{"title": str, "content": str, "prophecy": str, "citations": List}]
            invocation: Invocation d'ouverture (style Muse)
            colophon: Texte de clôture
            prologue: Prologue optionnel (généalogie, contexte)
            original_biography: Biographie originale pour appendice
            sources: Dict chunk_id -> citation source
            generation_date: Date de génération
            template_name: Nom du fichier template

        Returns:
            Code LaTeX complet style parchemin
        """
        template = self.env.get_template(template_name)

        # Échapper et traiter les actes
        processed_acts = []
        for act in acts:
            processed_acts.append({
                "title": self._escape_latex(act.get("title", "Acte")),
                "content": self._escape_latex(act.get("content", "")),
                "prophecy": self._escape_latex(act.get("prophecy", "")),
                "citations": [
                    {
                        "source": self._escape_latex(c.get("source", "")),
                        "ref": self._escape_latex(c.get("ref", ""))
                    }
                    for c in act.get("citations", [])
                ]
            })

        # Échapper les sources
        processed_sources = {}
        if sources:
            for src_id, citation in sources.items():
                processed_sources[self._escape_latex(src_id)] = self._escape_latex(citation)

        # Rendre le template
        latex_content = template.render(
            epic_name=self._escape_latex(epic_name),
            acts=processed_acts,
            invocation=self._escape_latex(invocation or ""),
            colophon=self._escape_latex(colophon or ""),
            prologue=self._escape_latex(prologue or ""),
            original_biography=self._escape_latex(original_biography or ""),
            sources=processed_sources,
            generation_date=generation_date or datetime.now().strftime("%d/%m/%Y")
        )

        logger.info(
            f"LaTeX épique généré: {len(latex_content)} caractères, "
            f"{len(acts)} actes"
        )
        return latex_content


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test LaTeXGenerator ===\n")

    generator = LaTeXGenerator()

    # Test sections
    sections = [
        {
            "title": "Vue d'Ensemble",
            "content": "Votre thème natal révèle une personnalité dynamique & créative.",
            "citations": [
                {"source": "L'Astrologie Karmique", "details": "Ch. 3 - Les Noeuds Lunaires"}
            ]
        },
        {
            "title": "Le Soleil en Bélier",
            "content": "Le Soleil en Bélier (25°) indique un tempérament de pionnier.",
            "citations": []
        }
    ]

    # Générer LaTeX
    latex = generator.generate(
        client_name="Marie Dupont",
        birth_date="15 avril 1990",
        birth_place="Paris, France",
        sections=sections
    )

    print(f"LaTeX généré: {len(latex)} caractères")
    print("\nExtrait (500 premiers caractères):")
    print(latex[:500])
    print("...")

    # Test extraction citations
    content_with_citations = """
    Votre Soleil en Bélier [Document 1 - Source: L'Astrologie Karmique, Ch. 3]
    montre une grande énergie. La Lune en Cancer [Document 2 - Source: Sun Signs]
    apporte sensibilité.
    """

    content_clean, citations = generator.extract_citations_from_content(content_with_citations)
    print(f"\n\nExtraction citations: {len(citations)} trouvées")
    for c in citations:
        print(f"  - {c}")

    print("\n=== Test terminé ===")
