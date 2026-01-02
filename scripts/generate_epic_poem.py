#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generateur de poeme de gloire.

Transforme une biographie en poeme epique d'une page, style Bible/Iliade.
Utilise les sources epiques pour l'inspiration stylistique.

Usage:
    python scripts/generate_epic_poem.py --file chemin/vers/bio.md
    python scripts/generate_epic_poem.py --file bio.txt --name "Jean Dupont"

    # Mode parallele par defaut (DynamicLLMPool)
    # Pour desactiver: --no-parallel
"""

import sys
import argparse
import logging
import re
from pathlib import Path
from datetime import datetime

# Ajouter le projet au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.llm_client import LMStudioClient

# Import DynamicLLMPool pour parallélisme (défaut)
try:
    from src.core.llm_pool import get_llm_pool
    HAS_LLM_POOL = True
except ImportError:
    HAS_LLM_POOL = False

# Configuration logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# =============================================================================
# PROMPTS
# =============================================================================

SYSTEM_BARD = """Tu es un BARDE EPIQUE maitre de la poesie heroique.
Tu composes des poemes de gloire dans le style des grands textes:
- Psaumes bibliques: louanges, rythme solennel
- Iliade: epithetes heroiques, similes
- Odes pindariques: celebration des exploits

Tu ecris en francais avec un style archaique mais lisible.
Chaque vers doit etre musical et memorable."""

PROMPT_POEM = """ECRIS UNIQUEMENT LE POEME, RIEN D'AUTRE.

Poeme de gloire pour {name} en 24 vers.

Bio: {biography_short}

STRUCTURE (4 strophes de 6 vers):
1. Origines heroiques
2. Epreuves et parcours
3. Victoires majeures
4. Gloire eternelle

STYLE: solennel, archaique, epithetes heroiques.

IMPORTANT: Commence directement par le titre en majuscules.
Ne numérote pas les vers. Pas d'explications.

POEME:"""

PROMPT_REDUCE = """REECRIS CE POEME EN 24 VERS MAXIMUM.

Poeme actuel ({lines} vers):
{poem}

INSTRUCTIONS:
- 4 strophes de 6 vers chacune
- Garde l'essentiel, condense le reste
- NE PAS expliquer, NE PAS numeroter
- Commence directement par le titre

POEME CONDENSE:"""

# =============================================================================
# FONCTIONS
# =============================================================================

def read_biography(file_path: str) -> str:
    """Lit la biographie depuis un fichier."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier non trouve: {file_path}")

    try:
        return path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        return path.read_text(encoding='latin-1')


def extract_name_from_bio(llm_client: LMStudioClient, bio_text: str) -> str:
    """Extrait le nom de la personne depuis la biographie."""
    # Essayer d'abord par regex
    patterns = [
        r'# Biographie de ([A-ZÀ-Ÿ][a-zà-ÿ]+ [A-ZÀ-Ÿ][a-zà-ÿ]+)',
        r'\*\*([A-ZÀ-Ÿ][a-zà-ÿ]+ [A-ZÀ-Ÿ][a-zà-ÿ]+)\*\*',
        r'^([A-ZÀ-Ÿ][a-zà-ÿ]+ [A-ZÀ-Ÿ][a-zà-ÿ]+)',
    ]

    for pattern in patterns:
        match = re.search(pattern, bio_text, re.MULTILINE)
        if match:
            return match.group(1)

    # Fallback LLM
    prompt = f"""Extrait le nom complet de la personne de cette biographie.
Reponds avec UNIQUEMENT le prenom et nom.

BIOGRAPHIE:
{bio_text[:1000]}

Nom:"""

    response = llm_client.generate(prompt=prompt, temperature=0.0, max_tokens=30)
    name = response.strip().strip('"\'').split('\n')[0]

    if len(name) < 3 or len(name) > 50 or '<|' in name:
        return "Heros Inconnu"

    return name


def get_epic_samples() -> str:
    """Retourne des exemples de style epique pour inspiration."""
    # Exemples integres (pas de dependance fichiers)
    samples = [
        """--- Style Psaume ---
Louez le Seigneur, vous tous les peuples!
Car sa bonte s'etend sur nous,
Et sa fidelite demeure a jamais.
Qu'il soit beni pour ses hauts faits,
Lui qui eleve les humbles et renverse les puissants.""",

        """--- Style Iliade ---
Chante, deesse, la colere d'Achille, fils de Pelee,
Colere funeste qui causa mille maux aux Acheens.
Tel un lion rugissant dans la plaine,
Il s'elanca, semant l'effroi parmi les rangs ennemis,
Et sa lance brillait comme l'eclair dans la nuit.""",

        """--- Style Ode Pindarique ---
O toi qui portes la couronne des vainqueurs,
Que ta gloire resplendisse comme le soleil levant!
Car tes exploits traverseront les ages,
Graves dans le marbre de la memoire eternelle.
Les Muses chanteront ton nom aux generations futures."""
    ]

    return "\n\n".join(samples)


def generate_poem(llm_client: LMStudioClient, name: str, biography: str) -> str:
    """Genere le poeme de gloire avec controle de longueur."""
    MAX_LINES = 28  # Max pour tenir sur une page
    MAX_ATTEMPTS = 2  # Reduit car on tronque a la fin

    # Resume bio pour prompt plus court
    bio_short = biography[:1500] if len(biography) > 1500 else biography

    prompt = PROMPT_POEM.format(
        name=name,
        biography_short=bio_short
    )

    response = llm_client.generate(
        prompt=prompt,
        system_prompt=SYSTEM_BARD,
        temperature=0.7,
        max_tokens=2000
    )

    poem = _clean_poem(response)

    # Boucle de reduction si trop long
    attempt = 0
    while attempt < MAX_ATTEMPTS:
        line_count = len([l for l in poem.split('\n') if l.strip()])
        logger.info(f"Poeme: {line_count} vers (max {MAX_LINES})")

        if line_count <= MAX_LINES:
            break

        logger.info(f"Reduction du poeme (tentative {attempt + 1})...")
        reduce_prompt = PROMPT_REDUCE.format(lines=line_count, poem=poem)

        response = llm_client.generate(
            prompt=reduce_prompt,
            system_prompt=SYSTEM_BARD,
            temperature=0.5,
            max_tokens=1500
        )

        poem = _clean_poem(response)
        attempt += 1

    # TRONCATURE FORCEE si toujours trop long
    lines = poem.split('\n')
    non_empty = [l for l in lines if l.strip()]
    if len(non_empty) > MAX_LINES:
        logger.info(f"Troncature forcee: {len(non_empty)} -> {MAX_LINES} vers")
        # Garder titre + les premiers vers jusqu'a MAX_LINES
        kept_lines = []
        count = 0
        for line in lines:
            if line.strip():
                count += 1
                if count > MAX_LINES:
                    break
            kept_lines.append(line)
        poem = '\n'.join(kept_lines)

    return poem


def _clean_poem(text: str) -> str:
    """Nettoie le poeme des artefacts LLM."""
    poem = text.strip()

    # Enlever artefacts LLM type <|channel|>
    poem = re.sub(r'<\|[^|]+\|>', '', poem)

    # Enlever balises assistant/final/etc
    poem = re.sub(r'(assistant|final|user|system)\s*', '', poem, flags=re.IGNORECASE)

    # Normaliser les caractères Unicode problématiques
    unicode_replacements = [
        ('\u2011', '-'),   # Non-breaking hyphen
        ('\u2013', '-'),   # En dash
        ('\u2014', '-'),   # Em dash
        ('\u202f', ' '),   # Narrow no-break space
        ('\u00a0', ' '),   # No-break space
        ('\u2019', "'"),   # Right single quote
        ('\u2018', "'"),   # Left single quote
        ('\u201c', '"'),   # Left double quote
        ('\u201d', '"'),   # Right double quote
    ]
    for old, new in unicode_replacements:
        poem = poem.replace(old, new)

    lines = poem.split('\n')

    # STRATEGIE: Trouver le DERNIER titre en majuscules (le vrai poeme)
    # et prendre tout ce qui suit
    last_title_idx = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Un titre est une ligne courte en majuscules (ou presque)
        if stripped and len(stripped) > 5 and len(stripped) < 60:
            upper_ratio = sum(1 for c in stripped if c.isupper()) / max(len(stripped.replace(' ', '')), 1)
            if upper_ratio > 0.7:
                last_title_idx = i

    # Si on a trouve un titre, prendre a partir de la
    if last_title_idx >= 0:
        lines = lines[last_title_idx:]

    # Patterns de raisonnement LLM a exclure
    reasoning_patterns = [
        # Anglais
        "let's", "we need", "we must", "we can", "we should",
        "i will", "i'll", "here is", "this matches", "might add",
        "but we", "it is", "it's", "good.", "okay.", "so we",
        "they said", "total lines", "title line", "output:",
        # Instructions
        "stanza1", "stanza2", "stanza3", "stanza4",
        "strophe 1", "strophe 2", "strophe 3", "strophe 4",
        "[strophe", "invocation", "parcours", "victoires",
        "gloire eternelle", "structure", "style archaic",
        "ensure", "condense", "preserve", "draft",
        "6 lines yes", "lines yes", "current poem",
        # Tirets de liste
        "- né", "- de l", "- à ", "- son", "- sa", "- il",
        "- fondateur", "- concepteur", "- sous", "- ses",
    ]

    # Enlever lignes de raisonnement
    clean_lines = []
    for line in lines:
        stripped = line.strip().lower()
        # Ignorer lignes vides au debut
        if not stripped and not clean_lines:
            continue
        # Ignorer lignes de raisonnement
        if any(x in stripped for x in reasoning_patterns):
            continue
        # Ignorer lignes qui commencent par "- " (listes)
        if line.strip().startswith('- '):
            continue
        clean_lines.append(line)

    # Nettoyer les numéros en début de vers si présents
    final_lines = []
    for line in clean_lines:
        # Enlever "1. ", "2. ", etc. au début
        cleaned = re.sub(r'^\d+\.\s*', '', line)
        # Enlever espaces excessifs en fin de ligne
        cleaned = cleaned.rstrip()
        if cleaned:
            final_lines.append(cleaned)

    return '\n'.join(final_lines).strip()


def generate_poem_latex(name: str, poem: str, date: str) -> str:
    """Genere le code LaTeX pour le poeme - une page elegante."""

    def escape_latex(text):
        """Echappe les caracteres speciaux LaTeX."""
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
            # Tirets speciaux
            ('\u2011', '-'),  # Non-breaking hyphen
            ('\u2013', '--'),  # En dash
            ('\u2014', '---'),  # Em dash
        ]
        for char, replacement in replacements:
            text = text.replace(char, replacement)
        return text

    name_escaped = escape_latex(name)

    # Traiter le poeme ligne par ligne
    lines = poem.split('\n')
    formatted_lines = []

    for line in lines:
        line_escaped = escape_latex(line)
        if line.strip():
            # Ligne avec contenu
            formatted_lines.append(line_escaped + r'\\[0.3em]')
        else:
            # Ligne vide = separateur de strophe
            formatted_lines.append(r'\vspace{0.8em}')

    poem_formatted = '\n'.join(formatted_lines)

    # Calculer la taille de police selon le nombre de vers
    num_lines = len([l for l in lines if l.strip()])
    if num_lines > 28:
        font_size = r'\normalsize'
        line_stretch = '1.3'
    elif num_lines > 24:
        font_size = r'\large'
        line_stretch = '1.4'
    else:
        font_size = r'\Large'
        line_stretch = '1.5'

    return rf"""\documentclass[11pt,a4paper]{{article}}

% Encodage et langue
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage[french]{{babel}}

% Police elegante
\usepackage{{palatino}}
\usepackage{{microtype}}

% Couleurs parchemin
\usepackage{{xcolor}}
\definecolor{{parchment}}{{RGB}}{{253, 245, 230}}
\definecolor{{gold}}{{RGB}}{{184, 134, 11}}
\definecolor{{ink}}{{RGB}}{{40, 30, 20}}
\definecolor{{wine}}{{RGB}}{{128, 0, 32}}

\pagecolor{{parchment}}
\color{{ink}}

% Mise en page une seule page
\usepackage[top=2cm, bottom=2cm, left=2.5cm, right=2.5cm]{{geometry}}
\usepackage{{setspace}}

% Pas de numero de page
\pagestyle{{empty}}

% Ornement simple
\newcommand{{\orn}}{{\textcolor{{gold}}{{$\diamond$}}}}

\begin{{document}}

% === TITRE ===
\begin{{center}}
\textcolor{{wine}}{{\rule{{0.5\textwidth}}{{0.8pt}}}}
\vspace{{0.6cm}}

{{\fontsize{{18}}{{22}}\selectfont\textcolor{{gold}}{{ODE À}}}}

\vspace{{0.2cm}}

{{\fontsize{{26}}{{32}}\selectfont\textsc{{\textcolor{{gold}}{{{name_escaped}}}}}}}

\vspace{{0.6cm}}
\textcolor{{wine}}{{\rule{{0.5\textwidth}}{{0.8pt}}}}
\end{{center}}

\vspace{{0.8cm}}

% === POEME ===
\begin{{center}}
\begin{{minipage}}{{0.9\textwidth}}
\centering
{font_size}\itshape
\setstretch{{{line_stretch}}}

{poem_formatted}

\end{{minipage}}
\end{{center}}

\vfill

% === COLOPHON ===
\begin{{center}}
\orn\quad\orn\quad\orn
\vspace{{0.4cm}}

{{\small\textcolor{{wine}}{{
Composé en l'honneur du héros\\[0.2em]
\textit{{{date}}}
}}}}
\end{{center}}

\end{{document}}
"""


def compile_pdf(latex_content: str, output_path: Path) -> Path:
    """Compile le LaTeX en PDF."""
    from src.export.pdf_exporter import PDFExporter

    exporter = PDFExporter()
    return exporter.export(latex_content, output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Genere un poeme de gloire depuis une biographie"
    )
    parser.add_argument(
        '--file', '-f',
        type=str,
        required=True,
        help="Chemin vers le fichier de biographie"
    )
    parser.add_argument(
        '--name', '-n',
        type=str,
        help="Nom du heros (extrait automatiquement si non fourni)"
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        help="Chemin de sortie pour le PDF"
    )
    parser.add_argument(
        '--no-parallel',
        action='store_true',
        help="Desactive le mode parallele (utilise client LLM unique)"
    )

    args = parser.parse_args()

    # Lire la biographie
    print(f"\n[1/5] Lecture de la biographie: {args.file}")
    biography = read_biography(args.file)
    print(f"      {len(biography)} caracteres")

    # Initialiser LLM (parallele par defaut)
    print("[2/5] Initialisation du LLM...")
    use_parallel = not args.no_parallel and HAS_LLM_POOL
    llm_pool = None

    if use_parallel:
        print("      Mode PARALLELE: DynamicLLMPool")
        llm_pool = get_llm_pool()
        llm_client = None
    else:
        print("      Mode SEQUENTIEL: client unique")
        llm_client = LMStudioClient()

    # Obtenir un client LLM (depuis pool ou direct)
    def get_llm():
        if llm_pool:
            return llm_pool.acquire()
        return llm_client

    def release_llm(handle):
        if llm_pool and handle:
            llm_pool.release(handle)

    # Extraire le nom
    if args.name:
        name = args.name
    else:
        print("[3/5] Extraction du nom...")
        handle = get_llm()
        try:
            name = extract_name_from_bio(handle, biography)
        finally:
            release_llm(handle)
    print(f"      Heros: {name}")

    # Generer le poeme
    print("[4/5] Generation du poeme de gloire...")
    handle = get_llm()
    try:
        poem = generate_poem(handle, name, biography)
    finally:
        release_llm(handle)
    print(f"      {len(poem.split(chr(10)))} vers generes")

    # Generer PDF
    print("[5/5] Generation du PDF...")
    date = datetime.now().strftime("%d %B %Y")
    latex_content = generate_poem_latex(name, poem, date)

    # Chemin de sortie
    if args.output:
        output_path = Path(args.output)
    else:
        output_dir = Path(config.PDF_OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        output_path = output_dir / f"poeme_{safe_name}_{datetime.now():%Y%m%d_%H%M}.pdf"

    try:
        pdf_path = compile_pdf(latex_content, output_path)
        print(f"\n{'='*60}")
        print(f"PDF genere: {pdf_path}")
        print(f"{'='*60}")

        # Afficher le poeme
        print(f"\n--- POEME DE GLOIRE ---\n")
        print(poem)
        print(f"\n{'-'*40}")

    except Exception as e:
        logger.error(f"Erreur compilation PDF: {e}")

        # Sauvegarder le texte quand meme
        txt_path = output_path.with_suffix('.txt')
        txt_path.write_text(poem, encoding='utf-8')
        print(f"\nPoeme sauvegarde (texte): {txt_path}")

        # Sauvegarder le LaTeX pour debug
        tex_path = output_path.with_suffix('.tex')
        tex_path.write_text(latex_content, encoding='utf-8')
        print(f"LaTeX sauvegarde: {tex_path}")

    # Cleanup pool si utilisé
    if llm_pool:
        llm_pool.shutdown()


if __name__ == "__main__":
    main()
