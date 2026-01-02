"""Analyse de thème astral basée sur corpus astrologique

Script pour analyser un thème natal en utilisant le corpus de livres astrologiques ingérés.

Usage:
  # Analyse complète d'un thème (génère rapport)
  python scripts/analyze_astrology_chart.py --chart data/my_chart.json --output data/analysis.md

  # Analyse avec export PDF professionnel
  python scripts/analyze_astrology_chart.py --chart data/my_chart.json --pdf

  # Discussion interactive sur un thème spécifique
  python scripts/analyze_astrology_chart.py --chart data/dalila.json --interactive

  # Question directe (sans thème complet)
  python scripts/analyze_astrology_chart.py --question "Explique Soleil en Bélier maison 1"

  # Mode interactif général (sans thème spécifique)
  python scripts/analyze_astrology_chart.py --interactive
"""
import argparse
import logging
from pathlib import Path
import sys
import json
from datetime import datetime
from typing import Dict

# Ajout chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.docstore_manager import DocStoreManager
from src.core.retriever_manager import SovereignRetriever, RetrievalMode
from src.core.llm_client import LMStudioClient
from src.graphs.profiles.astrology_graph import AstrologyGraph

# Import DynamicLLMPool pour parallélisme Crash-Test Proof
try:
    from src.core.llm_pool import DynamicLLMPool, get_llm_pool, reset_global_pool
    HAS_LLM_POOL = True
except ImportError:
    HAS_LLM_POOL = False
    reset_global_pool = None
    DynamicLLMPool = None

# PDF Export (optional - graceful degradation if LaTeX not installed)
PDF_EXPORT_AVAILABLE = False
try:
    from src.export.latex_generator import LaTeXGenerator
    from src.export.pdf_exporter import PDFExporter
    PDF_EXPORT_AVAILABLE = True
except ImportError:
    pass

# Chart Generation (optional - graceful degradation if dependencies not installed)
CHARTS_AVAILABLE = False
try:
    from src.astro import AstrologyChartEngine, Granularity
    CHARTS_AVAILABLE = True
except ImportError:
    pass

# Structured Logging (optional - fallback to standard if structlog not available)
try:
    from src.core.logging_config import setup_logging, get_logger
    setup_logging(level=config.LOG_LEVEL)
    logger = get_logger(__name__)
except ImportError:
    # Fallback to standard logging
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.INFO),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)

# Feedback Manager (optional - graceful degradation if not available)
FEEDBACK_AVAILABLE = False
feedback_manager = None
try:
    from src.analytics.feedback_manager import FeedbackManager
    feedback_manager = FeedbackManager()
    FEEDBACK_AVAILABLE = True
except ImportError:
    pass


def collect_feedback(query: str, response: str, profile: str = "astrology") -> None:
    """Collecte le feedback utilisateur après une réponse.

    Args:
        query: Question posée
        response: Réponse générée
        profile: Profil utilisé
    """
    if not FEEDBACK_AVAILABLE or feedback_manager is None:
        return

    try:
        print("\n" + "=" * 60)
        print("📊 Votre feedback nous aide à améliorer les réponses!")
        print("=" * 60)
        print("Évaluez cette réponse:")
        print("  [1] 👍 Utile et pertinente")
        print("  [0] 😐 Neutre / Passable")
        print("  [-1] 👎 Pas utile / Incorrecte")
        print("  [s] Passer (skip)")

        user_input = input("\nVotre choix: ").strip().lower()

        if user_input == 's':
            print("Feedback ignoré.")
            return

        rating_map = {'1': 1, '0': 0, '-1': -1}
        if user_input not in rating_map:
            print("Choix invalide, feedback ignoré.")
            return

        rating = rating_map[user_input]

        comment = None
        if rating == -1:
            comment = input("Commentaire optionnel (ou Entrée pour passer): ").strip() or None

        feedback_id = feedback_manager.add_feedback(
            query=query[:500],  # Tronquer
            response=response[:2000],  # Tronquer
            rating=rating,
            comment=comment,
            profile=profile
        )
        print(f"✅ Merci! Feedback #{feedback_id} enregistré.")

    except (KeyboardInterrupt, EOFError):
        print("\nFeedback annulé.")


def load_chart_from_json(chart_path: Path) -> Dict:
    """Charger thème astral depuis fichier JSON

    Args:
        chart_path: Chemin fichier JSON

    Returns:
        Dict avec birth_data, chart_elements, question

    Format JSON attendu:
        {
          "birth_data": {
            "date": "1990-04-15",
            "time": "14:30",
            "location": "Paris, France"
          },
          "chart_elements": {
            "planets": {
              "Soleil": {"sign": "Bélier", "house": 1, "degree": 25.3},
              "Lune": {"sign": "Cancer", "house": 4, "degree": 12.8},
              ...
            },
            "aspects": [
              {"planet1": "Soleil", "planet2": "Mars", "aspect_type": "conjonction", "orb": 3.2},
              {"planet1": "Lune", "planet2": "Vénus", "aspect_type": "trigone", "orb": 5.1},
              ...
            ]
          },
          "question": "Analyse complète de mon thème natal"
        }
    """
    with open(chart_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data


def format_analysis_report(result: Dict, output_path: Path = None) -> str:
    """Formater résultat en rapport Markdown

    Args:
        result: Résultat de graph.query()
        output_path: Chemin optionnel pour sauvegarder

    Returns:
        Rapport formaté en Markdown
    """
    birth_data = result.get("birth_data", {})
    chart_elements = result.get("chart_elements", {})
    answer = result.get("answer", "")
    num_documents = result.get("num_documents", 0)

    # Construire rapport
    report = f"""# ANALYSE THÈME ASTRAL

**Date d'analyse**: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## Données de Naissance

- **Date**: {birth_data.get('date', 'Non spécifiée')}
- **Heure**: {birth_data.get('time', 'Non spécifiée')}
- **Lieu**: {birth_data.get('location', 'Non spécifié')}

## Éléments du Thème

"""

    # Planètes
    planets = chart_elements.get("planets", {})
    if planets:
        report += "### Planètes\n\n"
        report += "| Planète | Signe | Maison | Degré |\n"
        report += "|---------|-------|--------|-------|\n"

        for planet, data in planets.items():
            sign = data.get("sign", "?")
            house = data.get("house", "?")
            degree = data.get("degree", "")
            degree_str = f"{degree:.1f}°" if degree else "-"
            report += f"| {planet} | {sign} | {house} | {degree_str} |\n"

        report += "\n"

    # Aspects
    aspects = chart_elements.get("aspects", [])
    if aspects:
        report += "### Aspects Majeurs\n\n"
        report += "| Planète 1 | Aspect | Planète 2 | Orbe |\n"
        report += "|-----------|--------|-----------|------|\n"

        for aspect in aspects:
            p1 = aspect.get("planet1", "?")
            p2 = aspect.get("planet2", "?")
            asp_type = aspect.get("aspect_type", "?")
            orb = aspect.get("orb", "")
            orb_str = f"{orb:.1f}°" if orb else "-"
            report += f"| {p1} | {asp_type} | {p2} | {orb_str} |\n"

        report += "\n"

    # Analyse
    report += "## Analyse Astrologique\n\n"
    report += answer
    report += "\n\n"

    # Métadonnées
    report += "---\n\n"
    report += f"*Analyse basée sur {num_documents} extraits du corpus astrologique*\n"
    report += f"*Source: Corpus de livres astrologiques (EPUBs, PDFs)*\n"

    # Sauvegarder si path fourni
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(f"[OK] Rapport sauvegardé: {output_path}")

    return report


def generate_astro_charts(
    client_name: str,
    birth_data: Dict,
    chart_level: str = "standard",
    output_dir: Path = None
) -> list:
    """Génère les graphiques astrologiques.

    Args:
        client_name: Nom du client
        birth_data: Données de naissance (date, time, location, lat, lng)
        chart_level: Niveau de détail (none, minimal, standard, complete, vedic, vedic-full, all)
        output_dir: Répertoire de sortie

    Returns:
        Liste de dicts avec filename, caption, width_cm
    """
    if not CHARTS_AVAILABLE:
        logger.warning("Génération de charts non disponible (kerykeion/swisseph non installés)")
        return []

    if chart_level == "none":
        return []

    # Parser les coordonnées depuis birth_data
    # Format attendu: "Paris, France (2.3522, 48.8566)" ou lat/lng séparés
    latitude = birth_data.get("lat") or birth_data.get("latitude")
    longitude = birth_data.get("lng") or birth_data.get("longitude")

    # Essayer de parser depuis location si pas de lat/lng explicite
    if latitude is None or longitude is None:
        location = birth_data.get("location", "")
        import re
        # Pattern: (lng, lat) ou (lat, lng) - on suppose (lng, lat) comme Kerykeion
        match = re.search(r'\(([+-]?\d+\.?\d*),\s*([+-]?\d+\.?\d*)\)', location)
        if match:
            longitude = float(match.group(1))
            latitude = float(match.group(2))
        else:
            # Défaut: Paris
            latitude = 48.8566
            longitude = 2.3522
            logger.warning(f"Coordonnées non trouvées, utilisation défaut Paris: {latitude}, {longitude}")

    # Parser la date/heure
    date_str = birth_data.get("date", "1990-01-01")
    time_str = birth_data.get("time", "12:00")

    try:
        # Formats possibles: YYYY-MM-DD, DD/MM/YYYY, etc.
        if "-" in date_str:
            parts = date_str.split("-")
            if len(parts[0]) == 4:  # YYYY-MM-DD
                year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
            else:  # DD-MM-YYYY
                day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
        elif "/" in date_str:
            parts = date_str.split("/")
            day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
        else:
            year, month, day = 1990, 1, 1

        # Parser l'heure
        time_parts = time_str.replace("h", ":").split(":")
        hour = int(time_parts[0])
        minute = int(time_parts[1]) if len(time_parts) > 1 else 0

        birth_datetime = datetime(year, month, day, hour, minute)
    except Exception as e:
        logger.warning(f"Erreur parsing date/heure: {e}, utilisation défaut")
        birth_datetime = datetime(1990, 1, 1, 12, 0)

    # Timezone (essayer de détecter)
    timezone = birth_data.get("timezone", "Europe/Paris")

    # Mapper chart_level vers Granularity
    granularity_map = {
        "minimal": Granularity.MINIMAL,
        "standard": Granularity.STANDARD,
        "complete": Granularity.COMPLETE,
        "vedic": Granularity.VEDIC_BASIC,
        "vedic-full": Granularity.VEDIC_FULL,
    }

    # Déterminer output_dir
    if output_dir is None:
        output_dir = Path(config.PDF_OUTPUT_DIR) / "charts"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    charts_data = []

    # Générer charts selon le niveau
    engine = AstrologyChartEngine(output_dir=output_dir, convert_to_png=False)

    if chart_level == "all":
        # Western + Vedic
        granularities = [Granularity.STANDARD, Granularity.VEDIC_BASIC]
    else:
        granularities = [granularity_map.get(chart_level, Granularity.STANDARD)]

    for granularity in granularities:
        try:
            charts = engine.generate(
                name=client_name,
                birth_datetime=birth_datetime,
                latitude=float(latitude),
                longitude=float(longitude),
                timezone=timezone,
                granularity=granularity
            )

            for chart in charts:
                if chart.svg_path and chart.svg_path.exists():
                    charts_data.append({
                        "path": chart.svg_path,
                        "filename": chart.svg_path.name,
                        "caption": chart.caption,
                        "width_cm": chart.width_cm
                    })
                    logger.info(f"Chart généré: {chart.svg_path.name}")

        except Exception as e:
            logger.error(f"Erreur génération charts ({granularity}): {e}")

    return charts_data


def export_to_pdf(
    result: Dict,
    client_name: str,
    output_path: Path = None,
    chart_level: str = "standard"
) -> Path:
    """Exporte le rapport en PDF professionnel via LaTeX.

    Args:
        result: Résultat de graph.query()
        client_name: Nom du client
        output_path: Chemin optionnel (défaut: data/exports/rapport_<client>_<date>.pdf)
        chart_level: Niveau de graphiques (none, minimal, standard, complete, vedic, all)

    Returns:
        Path du PDF généré

    Raises:
        RuntimeError: Si LaTeX n'est pas installé
    """
    if not PDF_EXPORT_AVAILABLE:
        raise RuntimeError(
            "Export PDF non disponible. Installez les dépendances:\n"
            "  pip install jinja2\n"
            "  sudo apt-get install texlive-latex-recommended texlive-fonts-recommended "
            "texlive-lang-french texlive-xetex"
        )

    birth_data = result.get("birth_data", {})
    chart_elements = result.get("chart_elements", {})
    answer = result.get("answer", "")

    # Générer chemin de sortie
    if output_path is None:
        output_dir = Path(config.PDF_OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        safe_name = "".join(c for c in client_name if c.isalnum() or c in " -_")[:30]
        output_path = output_dir / f"rapport_{safe_name}_{timestamp}.pdf"

    # Parser le rapport en sections
    sections = []
    current_section = None
    current_content = []

    for line in answer.split('\n'):
        # Détecter titres de section (## ou lignes en majuscules)
        if line.startswith('## ') or (line.isupper() and len(line) > 10):
            # Sauvegarder section précédente
            if current_section:
                sections.append({
                    "title": current_section,
                    "content": '\n'.join(current_content).strip(),
                    "citations": []
                })
            current_section = line.lstrip('#').strip()
            current_content = []
        else:
            if current_section:
                current_content.append(line)

    # Dernière section
    if current_section:
        sections.append({
            "title": current_section,
            "content": '\n'.join(current_content).strip(),
            "citations": []
        })

    # Si pas de sections trouvées, créer une section unique
    if not sections:
        sections = [{
            "title": "Analyse Astrologique",
            "content": answer,
            "citations": []
        }]

    # Générer graphiques astrologiques
    charts_data = []
    if chart_level != "none" and CHARTS_AVAILABLE:
        logger.info(f"Génération des graphiques ({chart_level})...")
        charts_output_dir = Path(config.PDF_OUTPUT_DIR) / "charts"
        charts_data = generate_astro_charts(
            client_name=client_name,
            birth_data=birth_data,
            chart_level=chart_level,
            output_dir=charts_output_dir
        )
        if charts_data:
            # Filtrer les SVG (non supportés par XeLaTeX sans conversion)
            svg_charts = [c for c in charts_data if str(c.get("path", "")).endswith(".svg")]
            compatible_charts = [c for c in charts_data if not str(c.get("path", "")).endswith(".svg")]

            if svg_charts and not compatible_charts:
                logger.warning(
                    f"{len(svg_charts)} graphique(s) SVG générés mais non inclus dans le PDF. "
                    "Installez Cairo pour la conversion: pip install cairosvg"
                )
                charts_data = []  # Ne pas inclure les SVG
            else:
                charts_data = compatible_charts
                logger.info(f"{len(charts_data)} graphique(s) inclus dans le PDF")

    # Générer LaTeX
    generator = LaTeXGenerator()
    latex_content = generator.generate(
        client_name=client_name,
        birth_date=birth_data.get('date', 'Non spécifiée'),
        birth_place=birth_data.get('location', 'Non spécifié'),
        sections=sections,
        birth_data=birth_data,
        planets=chart_elements.get("planets"),
        aspects=chart_elements.get("aspects"),
        charts=charts_data if charts_data else None
    )

    # Compiler en PDF
    # Note: PDFExporter doit copier les charts dans le répertoire temporaire
    exporter = PDFExporter(latex_engine=config.PDF_LATEX_ENGINE or None)
    pdf_path = exporter.export(
        latex_content,
        output_path,
        chart_files=[c["path"] for c in charts_data] if charts_data else None
    )

    logger.info(f"[OK] PDF généré: {pdf_path}")
    return pdf_path


def interactive_mode(graph: AstrologyGraph, chart_data: Dict = None, input_path: str = None):
    """Mode interactif pour analyses astrologiques

    Args:
        graph: Graphe astrologique initialisé
        chart_data: Données du thème natal (optionnel)
        input_path: Chemin fichier JSON (pour données prédictives)
    """
    print("\n" + "=" * 70)
    print("  MODE INTERACTIF - ANALYSES ASTROLOGIQUES")
    print("=" * 70)

    if chart_data:
        birth_data = chart_data.get("birth_data", {})
        chart_elements = chart_data.get("chart_elements", {})

        print("\n[THEME] Thème chargé:")
        print(f"  Naissance: {birth_data.get('date', '?')} à {birth_data.get('time', '?')}")
        print(f"  Lieu: {birth_data.get('location', '?')}")

        # Afficher planètes principales
        planets = chart_elements.get("planets", {})
        if planets:
            print("\n  Planètes principales:")
            for planet in ["Soleil", "Lune", "Mercure", "Vénus", "Mars", "Ascendant"]:
                if planet in planets:
                    p = planets[planet]
                    print(f"    {planet}: {p.get('sign', '?')} maison {p.get('house', '?')}")

        print("\nPosez des questions sur ce thème spécifique!")
        print("Exemples:")
        print("  - Analyse mon Soleil en détail")
        print("  - Que dit mon thème sur mes relations?")
        print("  - Explique l'aspect Lune opposition Mercure")
        print("  - Quel est mon chemin de vie avec ce Noeud Nord?")
    else:
        print("\nPosez vos questions sur l'astrologie (tapez 'quit' pour quitter)")
        print("Exemples:")
        print("  - Explique Soleil en Bélier")
        print("  - Que signifie Lune en Cancer maison 4?")
        print("  - Interprète Mars carré Saturne")

    print()

    while True:
        try:
            question = input("\nQuestion: ").strip()

            if question.lower() in ["quit", "exit", "q"]:
                print("\nAu revoir!")
                break

            if not question:
                continue

            # Analyser
            print("\n⏳ Analyse en cours...\n")

            if chart_data:
                # Mode interactif: utiliser quick_query pour réponse rapide
                result = graph.quick_query(
                    question=question,
                    birth_data=birth_data,
                    chart_elements=chart_elements
                )
            else:
                # Sans thème: quick_query aussi
                result = graph.quick_query(
                    question=question,
                    birth_data={},
                    chart_elements={}
                )

            # Afficher réponse
            print("-" * 70)
            print(result["answer"])
            print("-" * 70)
            print(f"\n[SOURCE] Basé sur {result['num_documents']} extraits du corpus")

            # Collecter feedback (optionnel)
            if FEEDBACK_AVAILABLE:
                collect_feedback(
                    query=question,
                    response=result["answer"],
                    profile="astrology"
                )

        except KeyboardInterrupt:

            print("\n\nInterrompu. Au revoir!")
            break
        except Exception as e:
            logger.error(f"Erreur: {e}", exc_info=True)
            print(f"\n[ERROR] Erreur: {e}")


def main():
    """Point d'entrée CLI analyse thème astral"""

    parser = argparse.ArgumentParser(
        description="Analyse thème astral avec corpus astrologique",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  # Analyse complète d'un thème (génère rapport Markdown)
  python scripts/analyze_astrology_chart.py --chart data/christophe.json --output data/christophe_analysis.md

  # Discussion interactive sur un thème spécifique
  python scripts/analyze_astrology_chart.py --chart data/dalila.json --interactive

  # Question directe sur astrologie générale
  python scripts/analyze_astrology_chart.py --question "Explique Lune en Cancer maison 10"

  # Mode interactif général (questions astrologie sans thème spécifique)
  python scripts/analyze_astrology_chart.py --interactive
        """
    )

    parser.add_argument(
        "--chart",
        type=str,
        help="Chemin fichier JSON contenant le thème astral"
    )

    parser.add_argument(
        "--question",
        type=str,
        help="Question directe sur astrologie (sans thème complet)"
    )

    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Mode interactif (questions/réponses). Peut être combiné avec --chart pour discuter d'un thème spécifique"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Chemin fichier output (rapport Markdown, optionnel)"
    )

    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Générer un PDF professionnel via LaTeX (en plus du Markdown)"
    )

    parser.add_argument(
        "--pdf-output",
        type=str,
        help="Chemin fichier PDF (défaut: data/exports/rapport_<nom>_<date>.pdf)"
    )

    parser.add_argument(
        "--charts",
        type=str,
        choices=["none", "minimal", "standard", "complete", "vedic", "vedic-full", "all"],
        default="standard",
        help="Niveau de graphiques dans le PDF: none, minimal (roue), standard (roue+aspects), "
             "complete (tout Western), vedic (Rasi+Navamsa), vedic-full, all (Western+Vedic)"
    )

    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Désactive la génération de graphiques (équivalent à --charts none)"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Mode verbose: affiche tous les prompts LLM et statistiques détaillées"
    )

    # === Performance arguments (optional overrides) ===
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Nombre de chunks à récupérer (défaut: config)"
    )

    parser.add_argument(
        "--reranker-k",
        type=int,
        default=None,
        help="Reranker top-k (moins = plus rapide, défaut: 10)"
    )

    parser.add_argument(
        "--multi-query",
        type=int,
        default=None,
        help="Nombre de variantes multi-query (moins = plus rapide, défaut: 3)"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["CHILD_ONLY", "PARENT_CONTEXT", "FULL_DOCUMENT"],
        default=None,
        help="Mode retrieval (défaut: PARENT_CONTEXT)"
    )

    parser.add_argument(
        "--fast",
        action="store_true",
        help="Mode rapide: reranker-k=5, multi-query=2 (latence minimale)"
    )

    parser.add_argument(
        "--no-parallel",
        action="store_true",
        help="Desactive le mode parallele (utilise un seul client LLM)"
    )

    args = parser.parse_args()

    # Validation
    if not (args.chart or args.question or args.interactive):
        parser.error("Spécifiez --chart, --question, ou --interactive")

    # Si --chart et --interactive ensemble, c'est valide (mode interactif avec thème)
    # Si --chart et --question ensemble, erreur
    if args.chart and args.question:
        parser.error("--chart et --question sont mutuellement exclusifs")

    # Affichage config
    print("=" * 70)
    print("  ANALYSE ASTROLOGIQUE")
    print("=" * 70)

    if args.chart:
        print(f"Thème:        {args.chart}")
    elif args.question:
        print(f"Question:     {args.question}")
    elif args.interactive:
        print("Mode:         Interactif")

    if args.output:
        print(f"Output:       {args.output}")

    if args.verbose:
        print(f"Verbose:      ACTIVÉ (logs détaillés + stats)")

    # === Apply CLI performance overrides ===
    if args.fast:
        # Mode rapide: latence minimale
        config.RERANKER_TOP_K = 5
        config.MULTI_QUERY_VARIANTS = 2
        print(f"Mode:         FAST (reranker-k=5, multi-query=2)")

    if args.reranker_k is not None:
        config.RERANKER_TOP_K = args.reranker_k
        print(f"Reranker-K:   {args.reranker_k}")

    if args.multi_query is not None:
        config.MULTI_QUERY_VARIANTS = args.multi_query
        print(f"Multi-Query:  {args.multi_query}")

    if args.mode is not None:
        config.SOVEREIGN_RETRIEVAL_MODE = args.mode
        print(f"Mode Retrieval: {args.mode}")

    print("=" * 70)
    print()

    # Initialisation
    print("[1/3] Initialisation composants...")
    llm_pool = None  # Sera initialisé si --parallel
    try:
        embedding_manager = EmbeddingManager()
        vectorstore = create_vectorstore_manager(
            embedding_manager,
            collection_mode="hierarchical"
        )
        print(f"      Backend: {config.VECTORSTORE_BACKEND}")
        docstore = DocStoreManager(config.DOCSTORE_DIR)

        # Retriever Mode (configurable via config or CLI)
        retrieval_mode_map = {
            "CHILD_ONLY": RetrievalMode.CHILD_ONLY,
            "PARENT_CONTEXT": RetrievalMode.PARENT_CONTEXT,
            "FULL_DOCUMENT": RetrievalMode.FULL_DOCUMENT
        }
        retrieval_mode = retrieval_mode_map.get(
            config.SOVEREIGN_RETRIEVAL_MODE,
            RetrievalMode.PARENT_CONTEXT
        )

        # Initialize LLM: pool parallèle par défaut, ou client simple si --no-parallel
        use_parallel = not args.no_parallel and HAS_LLM_POOL

        if use_parallel:
            print("      Mode PARALLELE: DynamicLLMPool Crash-Test Proof")
            # Reset pool pour synchroniser avec instances LM Studio existantes
            if reset_global_pool:
                reset_global_pool()
            llm_pool = get_llm_pool()
            print(f"      Pool: {len(llm_pool._instances)} instance(s) LM Studio")
            llm_client = None  # Le pool gère les instances
        elif not args.no_parallel and not HAS_LLM_POOL:
            print("      [WARN] DynamicLLMPool non disponible, fallback client simple")
            llm_client = LMStudioClient(verbose=args.verbose)
        else:
            print("      Mode SEQUENTIEL: client LLM unique")
            llm_client = LMStudioClient(verbose=args.verbose)

        retriever = SovereignRetriever(
            vectorstore=vectorstore,
            docstore=docstore,
            mode=retrieval_mode,
            llm_client=llm_client if llm_client else None
        )

        # Créer le graphe avec pool ou client
        graph = AstrologyGraph(
            retriever,
            llm_client=llm_client,
            llm_pool=llm_pool
        )

        pool_info = f" (pool actif)" if llm_pool else ""
        print(f"[OK] Composants initialisés{pool_info}\n")

    except Exception as e:
        logger.error(f"Erreur initialisation: {e}", exc_info=True)
        print(f"\n[ERROR] Erreur: {e}")
        return 1

    # Test LM Studio
    print("[2/3] Test connexion LM Studio...")
    if llm_pool:
        # En mode pool, on fait un test rapide d'acquisition
        try:
            test_handle = llm_pool.acquire(timeout=30)
            llm_pool.release(test_handle)
            print(f"[OK] LM Studio OK (pool: {llm_pool.instance_count} instance(s))\n")
        except Exception as e:
            print(f"\n[ERROR] LM Studio inaccessible via pool: {e}")
            return 1
    else:
        if not llm_client.test_connection():
            print("\n[ERROR] LM Studio inaccessible")
            print("   Lancez LM Studio avec un modèle chargé et serveur actif")
            return 1
        print("[OK] LM Studio OK\n")

    # Mode interactif
    if args.interactive:
        # Charger chart si spécifié
        chart_data = None
        if args.chart:
            print("[3/3] Chargement thème pour mode interactif...")
            chart_path = Path(args.chart)
            if not chart_path.exists():
                print(f"\n[ERROR] Fichier introuvable: {chart_path}")
                return 1

            chart_data = load_chart_from_json(chart_path)
            print("[OK] Thème chargé\n")

        interactive_mode(graph, chart_data, input_path=args.chart if args.chart else None)

        # Afficher statistiques si verbose
        if args.verbose:
            if llm_pool:
                stats = llm_pool.get_stats()
                print(f"\n[POOL] Stats: {stats.total_instances} instances, {stats.total_requests} requetes")
            elif llm_client:
                llm_client.print_stats()

        # Cleanup pool si utilisé
        if llm_pool:
            print("\n[CLEANUP] Fermeture du pool LLM...")
            llm_pool.shutdown()

        return 0

    # Analyse non-interactive
    print("[3/3] Analyse thème...")

    try:
        # Charger données
        if args.chart:
            chart_path = Path(args.chart)
            if not chart_path.exists():
                print(f"\n[ERROR] Fichier introuvable: {chart_path}")
                return 1

            chart_data = load_chart_from_json(chart_path)
            birth_data = chart_data.get("birth_data", {})
            chart_elements = chart_data.get("chart_elements", {})

            # Parser question (support format objet V2 ou string V1)
            question_data = chart_data.get("question", "Analyse complète du thème natal")
            if isinstance(question_data, dict):
                # Format V2 enrichi: objet avec main, focus_areas, etc.
                question = question_data.get("main", "Analyse complète")
                focus = question_data.get("focus_areas", [])
                if focus:
                    question += f". Focus: {', '.join(focus)}"
            else:
                # Format V1: simple string
                question = question_data

        else:  # args.question
            question = args.question
            birth_data = {}
            chart_elements = {}

        # Exécuter analyse
        result = graph.query(
            question=question,
            birth_data=birth_data,
            chart_elements=chart_elements,
            birth_json_path=args.chart if args.chart else None
        )

        # Générer rapport
        output_path = Path(args.output) if args.output else None
        report = format_analysis_report(result, output_path)

        # Export PDF si demandé
        if args.pdf:
            print("\n[4/4] Génération PDF professionnel...")

            if not PDF_EXPORT_AVAILABLE:
                print("[WARNING] Export PDF non disponible (modules manquants)")
                print("  Installez: pip install jinja2")
                print("  Et LaTeX: sudo apt-get install texlive-latex-recommended "
                      "texlive-fonts-recommended texlive-lang-french texlive-xetex")
            else:
                try:
                    # Extraire nom client depuis les données
                    client_name = birth_data.get('name', 'Client')
                    if not client_name or client_name == 'Client':
                        # Essayer d'extraire du chemin du chart
                        if args.chart:
                            client_name = Path(args.chart).stem

                    pdf_output_path = Path(args.pdf_output) if args.pdf_output else None

                    # Déterminer niveau de charts
                    chart_level = "none" if args.no_charts else args.charts
                    if chart_level != "none" and CHARTS_AVAILABLE:
                        print(f"     Graphiques: {chart_level}")

                    pdf_path = export_to_pdf(
                        result,
                        client_name,
                        pdf_output_path,
                        chart_level=chart_level
                    )

                    print(f"[OK] PDF généré: {pdf_path}")
                    print(f"     Taille: {pdf_path.stat().st_size / 1024:.1f} KB")

                except RuntimeError as e:
                    print(f"[ERROR] Export PDF échoué: {e}")
                except Exception as e:
                    logger.error(f"Erreur export PDF: {e}", exc_info=True)
                    print(f"[ERROR] Erreur inattendue export PDF: {e}")

        # Afficher
        print("\n" + "=" * 70)
        print("  ANALYSE TERMINÉE")
        print("=" * 70)
        print()
        print(report)
        print()

        # Afficher statistiques si verbose
        if args.verbose:
            if llm_pool:
                stats = llm_pool.get_stats()
                print(f"\n[POOL] Statistiques:")
                print(f"       Instances: {stats.total_instances} (idle: {stats.idle_count}, busy: {stats.busy_count})")
                print(f"       Requetes: {stats.total_requests}")
                print(f"       VRAM saturee: {stats.vram_saturated}")
            elif llm_client:
                llm_client.print_stats()

        # Cleanup pool si utilisé
        if llm_pool:
            print("\n[CLEANUP] Fermeture du pool LLM...")
            llm_pool.shutdown()

        return 0

    except Exception as e:
        logger.error(f"Erreur analyse: {e}", exc_info=True)
        print(f"\n[ERROR] Erreur: {e}")

        # Afficher statistiques même en cas d'erreur si verbose
        if args.verbose:
            try:
                if llm_pool:
                    stats = llm_pool.get_stats()
                    print(f"\n[POOL] Stats: {stats.total_instances} instances, {stats.total_requests} requetes")
                elif llm_client:
                    llm_client.print_stats()
            except:
                pass

        # Cleanup pool même en cas d'erreur
        if llm_pool:
            try:
                llm_pool.shutdown()
            except:
                pass

        return 1


if __name__ == "__main__":
    exit(main())
