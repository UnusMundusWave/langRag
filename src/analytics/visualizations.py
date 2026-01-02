"""Visualisations interactives pour analytics RAG

Utilise Plotly pour générer graphiques HTML embedables dans Gradio :
- Histogrammes distribution tailles chunks
- Heatmaps utilisation
- Distribution scores similarité
- Time series temporel
"""

import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)


def plot_chunk_size_histogram(data: Dict[str, Any], chunk_type: str) -> str:
    """Générer histogramme distribution tailles chunks

    Args:
        data: Output de ChunkDistributionAnalyzer.analyze_chunk_sizes()
        chunk_type: "parent" ou "child"

    Returns:
        HTML string Plotly embedable dans Gradio
    """
    try:
        stats = data.get(chunk_type, {})

        if stats.get("count", 0) == 0:
            return _empty_plot(f"Aucun chunk {chunk_type} disponible")

        # Récupérer données histogram
        histogram = stats.get("histogram", {})
        bins = histogram.get("bins", [])
        counts = histogram.get("counts", [])

        if not bins or not counts:
            return _empty_plot(f"Données histogram {chunk_type} manquantes")

        # Créer histogram
        # Bins : convertir edges en midpoints pour affichage
        bin_midpoints = [(bins[i] + bins[i+1]) / 2 for i in range(len(bins) - 1)]

        fig = go.Figure()

        # Histogram bars
        fig.add_trace(go.Bar(
            x=bin_midpoints,
            y=counts,
            name=f"{chunk_type.capitalize()} Chunks",
            marker_color='#3498db',
            hovertemplate='<b>Taille</b>: %{x:.0f} chars<br><b>Fréquence</b>: %{y}<extra></extra>'
        ))

        # Lignes verticales pour percentiles
        percentiles = stats.get("percentiles", {})
        colors = {
            25: '#95a5a6',
            50: '#e74c3c',  # Median en rouge
            75: '#95a5a6',
            95: '#e67e22'   # P95 en orange
        }

        for p in [25, 50, 75, 95]:
            if p in percentiles:
                fig.add_vline(
                    x=percentiles[p],
                    line_dash="dash",
                    line_color=colors.get(p, '#95a5a6'),
                    line_width=2,
                    annotation_text=f"P{p}",
                    annotation_position="top"
                )

        # Layout
        fig.update_layout(
            title=f"Distribution Tailles {chunk_type.capitalize()} Chunks",
            xaxis_title="Taille (caractères)",
            yaxis_title="Fréquence",
            template="plotly_dark",
            height=450,
            hovermode='x unified',
            showlegend=True,
            margin=dict(l=50, r=50, t=80, b=50)
        )

        # Annotations stats
        mean = stats.get("mean", 0)
        median = stats.get("median", 0)
        std = stats.get("std", 0)
        outliers_count = len(stats.get("outliers", []))

        annotation_text = (
            f"<b>Stats:</b> Mean={mean:.0f}, Median={median:.0f}, "
            f"Std={std:.0f}, Outliers={outliers_count}"
        )

        fig.add_annotation(
            text=annotation_text,
            xref="paper", yref="paper",
            x=0.5, y=-0.15,
            showarrow=False,
            font=dict(size=10, color="#95a5a6"),
            xanchor='center'
        )

        return fig.to_html(include_plotlyjs='cdn', div_id=f"hist_{chunk_type}")

    except Exception as e:
        logger.error(f"Erreur plot_chunk_size_histogram ({chunk_type}): {e}")
        return _empty_plot(f"Erreur génération histogram {chunk_type}")


def plot_usage_heatmap(usage_data: List[Dict[str, Any]], max_chunks: int = 50) -> str:
    """Générer heatmap utilisation chunks

    Args:
        usage_data: Liste top chunks de UsageTracker.get_top_chunks()
        max_chunks: Nombre maximum de chunks à afficher

    Returns:
        HTML string Plotly heatmap
    """
    try:
        if not usage_data:
            return _empty_plot("Aucune donnée d'utilisation disponible")

        # Préparer données pour heatmap
        # Axes: X=doc_id, Y=chunk_id, Color=retrieval_count

        # Limiter à max_chunks
        data = usage_data[:max_chunks]

        # Extraire valeurs
        chunk_labels = [d["chunk_id"][:15] + "..." for d in data]
        doc_labels = [d["doc_id"][:20] + "..." for d in data]
        counts = [d["retrieval_count"] for d in data]
        scores = [d["avg_score"] for d in data]

        # Créer simple bar chart (heatmap nécessiterait matrice 2D)
        # Pour heatmap véritable, nécessite regroupement par doc_id
        # Utiliser bar chart horizontal pour top chunks

        fig = go.Figure()

        fig.add_trace(go.Bar(
            y=chunk_labels,
            x=counts,
            orientation='h',
            marker=dict(
                color=scores,
                colorscale='Viridis',
                colorbar=dict(title="Score Moyen"),
                showscale=True
            ),
            hovertemplate='<b>Chunk</b>: %{y}<br><b>Utilisations</b>: %{x}<br><b>Score</b>: %{marker.color:.3f}<extra></extra>'
        ))

        fig.update_layout(
            title=f"Top {len(data)} Chunks les Plus Utilisés",
            xaxis_title="Nombre d'Utilisations",
            yaxis_title="Chunk ID",
            template="plotly_dark",
            height=max(400, len(data) * 15),
            margin=dict(l=150, r=50, t=80, b=50),
            yaxis=dict(autorange="reversed")  # Top chunk en haut
        )

        return fig.to_html(include_plotlyjs='cdn', div_id="usage_heatmap")

    except Exception as e:
        logger.error(f"Erreur plot_usage_heatmap: {e}")
        return _empty_plot("Erreur génération heatmap")


def plot_score_distribution(similarity_data: Dict[str, Any]) -> str:
    """Générer histogramme distribution scores similarité

    Args:
        similarity_data: Output de VectorspaceAnalyzer.analyze_similarity_distribution()

    Returns:
        HTML string Plotly histogram
    """
    try:
        if similarity_data.get("total_scores", 0) == 0:
            return _empty_plot("Aucune donnée de similarité disponible")

        # Récupérer histogram
        histogram = similarity_data.get("histogram", {})
        bins = histogram.get("bins", [])
        counts = histogram.get("counts", [])

        if not bins or not counts:
            return _empty_plot("Données histogram manquantes")

        # Bins midpoints
        bin_midpoints = [(bins[i] + bins[i+1]) / 2 for i in range(len(bins) - 1)]

        fig = go.Figure()

        # Histogram
        fig.add_trace(go.Bar(
            x=bin_midpoints,
            y=counts,
            name="Scores Similarité",
            marker_color='#2ecc71',
            hovertemplate='<b>Score</b>: %{x:.3f}<br><b>Fréquence</b>: %{y}<extra></extra>'
        ))

        # Ligne verticale pour seuil low-quality (0.5)
        fig.add_vline(
            x=0.5,
            line_dash="dash",
            line_color="#e74c3c",
            line_width=2,
            annotation_text="Seuil Low-Quality",
            annotation_position="top"
        )

        # Ligne pour mean
        mean_score = similarity_data.get("mean_score", 0)
        if mean_score > 0:
            fig.add_vline(
                x=mean_score,
                line_dash="dot",
                line_color="#f39c12",
                line_width=2,
                annotation_text=f"Mean: {mean_score:.3f}",
                annotation_position="bottom"
            )

        # Layout
        fig.update_layout(
            title="Distribution Scores Similarité",
            xaxis_title="Score Similarité",
            yaxis_title="Fréquence",
            template="plotly_dark",
            height=450,
            hovermode='x unified',
            margin=dict(l=50, r=50, t=80, b=50),
            xaxis=dict(range=[0, 1])
        )

        # Annotations stats
        mean = similarity_data.get("mean_score", 0)
        median = similarity_data.get("median_score", 0)
        low_quality_rate = similarity_data.get("low_quality_rate", 0)

        annotation_text = (
            f"<b>Stats:</b> Mean={mean:.3f}, Median={median:.3f}, "
            f"Low-Quality={low_quality_rate*100:.1f}%"
        )

        fig.add_annotation(
            text=annotation_text,
            xref="paper", yref="paper",
            x=0.5, y=-0.15,
            showarrow=False,
            font=dict(size=10, color="#95a5a6"),
            xanchor='center'
        )

        return fig.to_html(include_plotlyjs='cdn', div_id="score_distribution")

    except Exception as e:
        logger.error(f"Erreur plot_score_distribution: {e}")
        return _empty_plot("Erreur génération distribution scores")


def plot_temporal_usage(temporal_data: Dict[str, List[int]]) -> str:
    """Générer time series utilisation temporelle

    Args:
        temporal_data: {
            "timestamps": List[str],  # ISO datetime strings
            "query_counts": List[int]
        }

    Returns:
        HTML string Plotly line chart
    """
    try:
        timestamps = temporal_data.get("timestamps", [])
        query_counts = temporal_data.get("query_counts", [])

        if not timestamps or not query_counts:
            return _empty_plot("Aucune donnée temporelle disponible")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=timestamps,
            y=query_counts,
            mode='lines+markers',
            name='Requêtes',
            line=dict(color='#3498db', width=2),
            marker=dict(size=6),
            hovertemplate='<b>Timestamp</b>: %{x}<br><b>Requêtes</b>: %{y}<extra></extra>'
        ))

        fig.update_layout(
            title="Évolution Temporelle Utilisation RAG",
            xaxis_title="Timestamp",
            yaxis_title="Nombre de Requêtes",
            template="plotly_dark",
            height=400,
            hovermode='x unified',
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig.to_html(include_plotlyjs='cdn', div_id="temporal_usage")

    except Exception as e:
        logger.error(f"Erreur plot_temporal_usage: {e}")
        return _empty_plot("Erreur génération time series")


def plot_profile_comparison(profile_stats: Dict[str, Dict]) -> str:
    """Générer bar chart comparaison stats par profil

    Args:
        profile_stats: {
            "astrology": {"parent_count": int, "child_count": int, "avg_size": float},
            "lawyer": {...},
            ...
        }

    Returns:
        HTML string Plotly grouped bar chart
    """
    try:
        if not profile_stats:
            return _empty_plot("Aucune donnée profil disponible")

        profiles = list(profile_stats.keys())
        parent_counts = [profile_stats[p].get("parent_count", 0) for p in profiles]
        child_counts = [profile_stats[p].get("child_count", 0) for p in profiles]

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=profiles,
            y=parent_counts,
            name='Parent Chunks',
            marker_color='#3498db'
        ))

        fig.add_trace(go.Bar(
            x=profiles,
            y=child_counts,
            name='Child Chunks',
            marker_color='#2ecc71'
        ))

        fig.update_layout(
            title="Comparaison Chunks par Profil",
            xaxis_title="Profil",
            yaxis_title="Nombre de Chunks",
            template="plotly_dark",
            height=400,
            barmode='group',
            margin=dict(l=50, r=50, t=80, b=50)
        )

        return fig.to_html(include_plotlyjs='cdn', div_id="profile_comparison")

    except Exception as e:
        logger.error(f"Erreur plot_profile_comparison: {e}")
        return _empty_plot("Erreur génération comparaison profils")


def _empty_plot(message: str) -> str:
    """Générer plot vide avec message

    Args:
        message: Message à afficher

    Returns:
        HTML string Plotly plot vide
    """
    fig = go.Figure()

    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=16, color="#95a5a6"),
        xanchor='center',
        yanchor='middle'
    )

    fig.update_layout(
        template="plotly_dark",
        height=400,
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        margin=dict(l=50, r=50, t=50, b=50)
    )

    return fig.to_html(include_plotlyjs='cdn', div_id="empty_plot")


# === Test visualisations ===
if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    from src.analytics.rag_analytics import ChunkDistributionAnalyzer
    from config.config import config
    from src.core.embedding_manager import EmbeddingManager
    from src.core.vectorstore_factory import create_vectorstore_manager

    logging.basicConfig(level=logging.INFO)

    logger.info("=== Test Visualizations Module ===")

    # Init composants
    embedding_mgr = EmbeddingManager()
    vectorstore = create_vectorstore_manager(embedding_mgr, "hierarchical")

    # Test histogram chunks
    logger.info("\n--- Test Chunk Size Histogram ---")
    analyzer = ChunkDistributionAnalyzer()
    stats = analyzer.analyze_chunk_sizes(vectorstore)

    parent_html = plot_chunk_size_histogram(stats, "parent")
    child_html = plot_chunk_size_histogram(stats, "child")

    # Sauvegarder HTMLs
    output_dir = Path("data/analytics/test_visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "parent_histogram.html").write_text(parent_html, encoding="utf-8")
    (output_dir / "child_histogram.html").write_text(child_html, encoding="utf-8")

    logger.info(f"Histograms sauvegardés dans {output_dir}")

    # Test empty plot
    logger.info("\n--- Test Empty Plot ---")
    empty_html = _empty_plot("Test message vide")
    (output_dir / "empty_plot.html").write_text(empty_html, encoding="utf-8")

    logger.info("\n=== Tests terminés ===")
    logger.info(f"Ouvrir les fichiers HTML dans {output_dir} pour visualiser")
