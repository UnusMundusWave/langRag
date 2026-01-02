"""Gestionnaire de feedback utilisateur.

Collecte et stocke les évaluations des utilisateurs sur les réponses RAG.
Utilise SQLite pour persistance légère.

Usage:
    from src.analytics.feedback_manager import FeedbackManager

    manager = FeedbackManager()

    # Enregistrer feedback
    feedback_id = manager.add_feedback(
        query="Explique mon Soleil en Bélier",
        response="Votre Soleil en Bélier...",
        rating=1,  # 1=positif, 0=neutre, -1=négatif
        profile="astrology"
    )

    # Statistiques
    stats = manager.get_stats()
    print(f"Taux de satisfaction: {stats['satisfaction_rate']:.1%}")
"""
import sqlite3
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any
import json
import logging

logger = logging.getLogger(__name__)


class FeedbackManager:
    """Collecte et stocke le feedback utilisateur."""

    def __init__(self, db_path: Optional[Path] = None):
        """Initialise le gestionnaire de feedback.

        Args:
            db_path: Chemin vers la base SQLite
                    Par défaut: data/feedback/feedback.db
        """
        if db_path is None:
            db_path = Path("data/feedback/feedback.db")

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_db()
        logger.info(f"FeedbackManager initialisé: {self.db_path}")

    def _init_db(self) -> None:
        """Initialise le schéma de la base de données."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    response TEXT NOT NULL,
                    rating INTEGER CHECK(rating IN (-1, 0, 1)),
                    comment TEXT,
                    profile TEXT,
                    documents_used TEXT,
                    retrieval_time_ms INTEGER,
                    generation_time_ms INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Index pour requêtes fréquentes
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_rating
                ON feedback(rating)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_profile
                ON feedback(profile)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_created
                ON feedback(created_at)
            """)

            conn.commit()

    def add_feedback(
        self,
        query: str,
        response: str,
        rating: int,
        comment: Optional[str] = None,
        profile: Optional[str] = None,
        documents_used: Optional[List[str]] = None,
        retrieval_time_ms: Optional[int] = None,
        generation_time_ms: Optional[int] = None
    ) -> int:
        """Enregistre un feedback utilisateur.

        Args:
            query: Question posée
            response: Réponse générée
            rating: Évaluation (-1=négatif, 0=neutre, 1=positif)
            comment: Commentaire optionnel
            profile: Profil utilisé (astrology, etc.)
            documents_used: Liste des sources utilisées
            retrieval_time_ms: Temps de retrieval en ms
            generation_time_ms: Temps de génération en ms

        Returns:
            ID du feedback créé

        Raises:
            ValueError: Si rating n'est pas -1, 0 ou 1
        """
        if rating not in (-1, 0, 1):
            raise ValueError(f"Rating invalide: {rating}. Doit être -1, 0 ou 1")

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                INSERT INTO feedback (
                    query, response, rating, comment, profile,
                    documents_used, retrieval_time_ms, generation_time_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                query,
                response[:10000],  # Tronquer réponses très longues
                rating,
                comment,
                profile,
                json.dumps(documents_used) if documents_used else None,
                retrieval_time_ms,
                generation_time_ms
            ))
            conn.commit()

            feedback_id = cursor.lastrowid
            logger.info(f"Feedback enregistré: id={feedback_id}, rating={rating}")
            return feedback_id

    def get_feedback(self, feedback_id: int) -> Optional[Dict[str, Any]]:
        """Récupère un feedback par son ID.

        Args:
            feedback_id: ID du feedback

        Returns:
            Dict avec les données du feedback ou None
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM feedback WHERE id = ?",
                (feedback_id,)
            ).fetchone()

            if row:
                return dict(row)
            return None

    def get_recent_feedback(
        self,
        limit: int = 50,
        profile: Optional[str] = None,
        rating: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Récupère les feedbacks récents.

        Args:
            limit: Nombre maximum de résultats
            profile: Filtrer par profil
            rating: Filtrer par rating

        Returns:
            Liste de feedbacks
        """
        query = "SELECT * FROM feedback WHERE 1=1"
        params = []

        if profile:
            query += " AND profile = ?"
            params.append(profile)

        if rating is not None:
            query += " AND rating = ?"
            params.append(rating)

        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def get_stats(self, profile: Optional[str] = None) -> Dict[str, Any]:
        """Calcule les statistiques globales.

        Args:
            profile: Filtrer par profil (optionnel)

        Returns:
            Dict avec statistiques
        """
        where_clause = ""
        params = []

        if profile:
            where_clause = "WHERE profile = ?"
            params.append(profile)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            # Comptages
            total = conn.execute(
                f"SELECT COUNT(*) as count FROM feedback {where_clause}",
                params
            ).fetchone()["count"]

            positive = conn.execute(
                f"SELECT COUNT(*) as count FROM feedback {where_clause} {'AND' if where_clause else 'WHERE'} rating = 1",
                params
            ).fetchone()["count"]

            negative = conn.execute(
                f"SELECT COUNT(*) as count FROM feedback {where_clause} {'AND' if where_clause else 'WHERE'} rating = -1",
                params
            ).fetchone()["count"]

            # Temps moyens
            avg_times = conn.execute(f"""
                SELECT
                    AVG(retrieval_time_ms) as avg_retrieval,
                    AVG(generation_time_ms) as avg_generation
                FROM feedback {where_clause}
            """, params).fetchone()

            return {
                "total": total,
                "positive": positive,
                "negative": negative,
                "neutral": total - positive - negative,
                "satisfaction_rate": round(positive / total, 4) if total > 0 else 0.0,
                "avg_retrieval_ms": round(avg_times["avg_retrieval"] or 0, 1),
                "avg_generation_ms": round(avg_times["avg_generation"] or 0, 1),
                "profile_filter": profile
            }

    def get_low_rated_queries(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Récupère les requêtes mal notées pour analyse.

        Args:
            limit: Nombre maximum de résultats

        Returns:
            Liste des requêtes avec rating négatif
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT query, response, comment, profile, created_at
                FROM feedback
                WHERE rating = -1
                ORDER BY created_at DESC
                LIMIT ?
            """, (limit,)).fetchall()

            return [dict(row) for row in rows]

    def export_to_json(self, output_path: Path) -> int:
        """Exporte tous les feedbacks en JSON.

        Args:
            output_path: Chemin du fichier de sortie

        Returns:
            Nombre de feedbacks exportés
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM feedback ORDER BY created_at").fetchall()

            feedbacks = [dict(row) for row in rows]

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(feedbacks, f, indent=2, ensure_ascii=False, default=str)

            logger.info(f"Exporté {len(feedbacks)} feedbacks vers {output_path}")
            return len(feedbacks)

    def clear_old_feedback(self, days: int = 90) -> int:
        """Supprime les feedbacks plus vieux que N jours.

        Args:
            days: Âge maximum en jours

        Returns:
            Nombre de feedbacks supprimés
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                DELETE FROM feedback
                WHERE created_at < datetime('now', ?)
            """, (f'-{days} days',))
            conn.commit()

            deleted = cursor.rowcount
            logger.info(f"Supprimé {deleted} feedbacks > {days} jours")
            return deleted


# ============================================================================
# Singleton pour accès global
# ============================================================================

_manager: Optional[FeedbackManager] = None


def get_feedback_manager() -> FeedbackManager:
    """Récupère l'instance singleton du FeedbackManager."""
    global _manager
    if _manager is None:
        _manager = FeedbackManager()
    return _manager


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)

    print("=== Test FeedbackManager ===\n")

    # Utiliser base temporaire pour test
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_feedback.db"
        manager = FeedbackManager(db_path)

        # Ajouter feedbacks test
        id1 = manager.add_feedback(
            query="Explique mon Soleil en Bélier",
            response="Votre Soleil en Bélier indique une personnalité...",
            rating=1,
            profile="astrology"
        )
        print(f"Feedback 1 créé: id={id1}")

        id2 = manager.add_feedback(
            query="Interprète ma Lune",
            response="Réponse trop courte",
            rating=-1,
            comment="Pas assez détaillé",
            profile="astrology"
        )
        print(f"Feedback 2 créé: id={id2}")

        id3 = manager.add_feedback(
            query="Test neutre",
            response="Réponse moyenne",
            rating=0,
            profile="generic"
        )
        print(f"Feedback 3 créé: id={id3}")

        # Statistiques
        stats = manager.get_stats()
        print(f"\nStatistiques globales: {stats}")

        stats_astro = manager.get_stats(profile="astrology")
        print(f"Statistiques astrology: {stats_astro}")

        # Récent
        recent = manager.get_recent_feedback(limit=10)
        print(f"\nFeedbacks récents: {len(recent)}")

        # Low rated
        low = manager.get_low_rated_queries()
        print(f"Requêtes mal notées: {len(low)}")

    print("\n=== Test terminé ===")
