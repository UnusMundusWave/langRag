"""Core analytics engine pour analyse approfondie du système RAG

Fournit trois composants principaux :
- ChunkDistributionAnalyzer : Statistiques distribution tailles chunks
- UsageTracker : Tracking chunks utilisés dans prompts (SQLite)
- VectorspaceAnalyzer : Analyse espace vectoriel et scores similarité
"""

import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path
import sqlite3
from datetime import datetime
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class ChunkDistributionAnalyzer:
    """Analyse statistique de la distribution des tailles de chunks

    Calcule métriques avancées : mean, median, std, percentiles, histogrammes, outliers
    """

    def analyze_chunk_sizes(self, vectorstore) -> Dict[str, Any]:
        """Analyser distribution tailles chunks (parent et child)

        Args:
            vectorstore: Instance VectorStoreManager ou QdrantVectorStoreManager

        Returns:
            {
                "parent": {
                    "count": int,
                    "mean": float,
                    "median": float,
                    "std": float,
                    "min": int,
                    "max": int,
                    "percentiles": {25: float, 50: float, 75: float, 90: float, 95: float, 99: float},
                    "histogram": {"bins": List[float], "counts": List[int]},
                    "outliers": List[int],
                    "outlier_threshold": float
                },
                "child": {...}  # Même structure
            }
        """
        logger.info("Analyse distribution tailles chunks...")

        result = {}

        # Analyser parent chunks
        if hasattr(vectorstore, 'parent_collection'):
            parent_sizes = self._extract_chunk_sizes(vectorstore, "parent")
            if parent_sizes:
                result["parent"] = self._compute_statistics(parent_sizes, "parent")
            else:
                result["parent"] = self._empty_stats("parent")
        else:
            result["parent"] = self._empty_stats("parent")

        # Analyser child chunks
        if hasattr(vectorstore, 'child_collection'):
            child_sizes = self._extract_chunk_sizes(vectorstore, "child")
            if child_sizes:
                result["child"] = self._compute_statistics(child_sizes, "child")
            else:
                result["child"] = self._empty_stats("child")
        else:
            result["child"] = self._empty_stats("child")

        logger.info(f"Analyse terminée : {result['parent']['count']} parents, {result['child']['count']} children")
        return result

    def _extract_chunk_sizes(self, vectorstore, chunk_type: str) -> List[int]:
        """Extraire tailles de tous les chunks d'un type

        Args:
            vectorstore: VectorStore manager
            chunk_type: "parent" ou "child"

        Returns:
            Liste longueurs chunks (en caractères)
        """
        try:
            if chunk_type == "parent":
                collection = vectorstore.parent_collection
            else:
                collection = vectorstore.child_collection

            # Détection backend (ChromaDB vs Qdrant)
            if hasattr(collection, 'get'):  # ChromaDB
                # ChromaDB: récupérer tous les documents
                try:
                    data = collection.get(include=["documents"])
                    documents = data.get("documents", [])
                    sizes = [len(doc) for doc in documents if doc]
                    logger.debug(f"ChromaDB: {len(sizes)} {chunk_type} chunks extraits")
                    return sizes
                except Exception as e:
                    logger.error(f"Erreur extraction ChromaDB {chunk_type}: {e}")
                    return []

            elif hasattr(collection, 'scroll'):  # Qdrant
                # Qdrant: scroll pour récupérer tous les points
                sizes = []
                offset = None
                batch_size = 1000

                while True:
                    try:
                        result = collection.scroll(
                            limit=batch_size,
                            offset=offset,
                            with_payload=True,
                            with_vectors=False
                        )

                        points, next_offset = result

                        if not points:
                            break

                        for point in points:
                            # Taille = longueur du texte dans payload
                            text = point.payload.get("text", "")
                            if text:
                                sizes.append(len(text))

                        if next_offset is None:
                            break

                        offset = next_offset

                    except Exception as e:
                        logger.error(f"Erreur scroll Qdrant {chunk_type}: {e}")
                        break

                logger.debug(f"Qdrant: {len(sizes)} {chunk_type} chunks extraits")
                return sizes

            else:
                logger.warning(f"Backend vectoriel non reconnu pour {chunk_type}")
                return []

        except Exception as e:
            logger.error(f"Erreur extraction tailles {chunk_type}: {e}")
            return []

    def _compute_statistics(self, sizes: List[int], chunk_type: str) -> Dict[str, Any]:
        """Calculer statistiques complètes sur liste de tailles

        Args:
            sizes: Liste longueurs chunks
            chunk_type: "parent" ou "child" (pour logs)

        Returns:
            Dict avec toutes les métriques
        """
        if not sizes:
            return self._empty_stats(chunk_type)

        sizes_array = np.array(sizes)

        # Statistiques de base
        mean = float(np.mean(sizes_array))
        median = float(np.median(sizes_array))
        std = float(np.std(sizes_array))
        min_size = int(np.min(sizes_array))
        max_size = int(np.max(sizes_array))

        # Percentiles
        percentiles = {}
        for p in [25, 50, 75, 90, 95, 99]:
            percentiles[p] = float(np.percentile(sizes_array, p))

        # Histogramme (bins automatiques avec Freedman-Diaconis rule)
        try:
            counts, bins = np.histogram(sizes_array, bins='fd')
            histogram = {
                "bins": bins.tolist(),
                "counts": counts.tolist()
            }
        except Exception as e:
            logger.warning(f"Erreur calcul histogramme {chunk_type}: {e}, fallback à 30 bins")
            counts, bins = np.histogram(sizes_array, bins=30)
            histogram = {
                "bins": bins.tolist(),
                "counts": counts.tolist()
            }

        # Outliers (> mean + 3*std)
        outlier_threshold = mean + 3 * std
        outliers = sizes_array[sizes_array > outlier_threshold].tolist()

        return {
            "count": len(sizes),
            "mean": mean,
            "median": median,
            "std": std,
            "min": min_size,
            "max": max_size,
            "percentiles": percentiles,
            "histogram": histogram,
            "outliers": [int(o) for o in outliers],
            "outlier_threshold": outlier_threshold
        }

    def _empty_stats(self, chunk_type: str) -> Dict[str, Any]:
        """Retourner structure stats vide pour collection vide"""
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0,
            "max": 0,
            "percentiles": {p: 0.0 for p in [25, 50, 75, 90, 95, 99]},
            "histogram": {"bins": [], "counts": []},
            "outliers": [],
            "outlier_threshold": 0.0
        }

    def analyze_by_profile(self, vectorstore) -> Dict[str, Dict]:
        """Analyser distribution tailles par profil

        Args:
            vectorstore: VectorStore manager

        Returns:
            {
                "astrology": {"parent": {...}, "child": {...}},
                "lawyer": {...},
                ...
            }
        """
        logger.info("Analyse distribution par profil...")

        # TODO: Implémenter filtrage par profil
        # Nécessite accès aux métadonnées de chaque chunk
        logger.warning("analyze_by_profile() non encore implémenté")
        return {}


class UsageTracker:
    """Track chunks récupérés et utilisés dans les prompts

    Utilise SQLite pour persistence avec 3 tables :
    - retrievals : historique requêtes
    - chunk_usage : métriques par chunk
    - retrieval_chunks : relation many-to-many
    """

    def __init__(self, db_path: Path):
        """Initialiser tracker avec base SQLite

        Args:
            db_path: Chemin base de données SQLite
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Créer schema si nécessaire
        self._init_database()

        logger.info(f"UsageTracker initialisé : {self.db_path}")

    def _init_database(self):
        """Créer tables SQLite si non existantes"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Table retrievals : historique requêtes
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS retrievals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                query TEXT NOT NULL,
                profile TEXT,
                mode TEXT,
                chunk_count INTEGER,
                avg_score REAL
            )
        """)

        # Table chunk_usage : métriques par chunk
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunk_usage (
                chunk_id TEXT PRIMARY KEY,
                parent_id TEXT,
                doc_id TEXT,
                profile TEXT,
                retrieval_count INTEGER DEFAULT 0,
                avg_score REAL,
                last_used DATETIME,
                first_used DATETIME
            )
        """)

        # Table retrieval_chunks : relation many-to-many
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS retrieval_chunks (
                retrieval_id INTEGER,
                chunk_id TEXT,
                score REAL,
                rank INTEGER,
                FOREIGN KEY (retrieval_id) REFERENCES retrievals(id)
            )
        """)

        # Index pour performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_usage_count ON chunk_usage(retrieval_count)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_usage_profile ON chunk_usage(profile)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_retrieval_chunks_id ON retrieval_chunks(retrieval_id)")

        conn.commit()
        conn.close()

        logger.debug("Schema SQLite initialisé")

    def log_retrieval(self, query: str, results: List[Dict], profile: str, mode: str = "quick"):
        """Logger un événement de retrieval

        Args:
            query: Query utilisateur
            results: Liste chunks récupérés avec métadonnées
                     Format: [{"chunk_id": str, "parent_id": str, "doc_id": str, "score": float}, ...]
            profile: Profil utilisé (astrology, lawyer, etc.)
            mode: Mode retrieval ("quick" ou "deep")
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Calculer métriques globales retrieval
            chunk_count = len(results)
            avg_score = np.mean([r.get("score", 0.0) for r in results]) if results else 0.0

            # INSERT retrieval
            cursor.execute("""
                INSERT INTO retrievals (query, profile, mode, chunk_count, avg_score)
                VALUES (?, ?, ?, ?, ?)
            """, (query, profile, mode, chunk_count, avg_score))

            retrieval_id = cursor.lastrowid

            # INSERT/UPDATE chunk_usage et retrieval_chunks
            for rank, result in enumerate(results, 1):
                chunk_id = result.get("chunk_id", "")
                parent_id = result.get("parent_id", "")
                doc_id = result.get("doc_id", "")
                score = result.get("score", 0.0)

                if not chunk_id:
                    continue

                # UPSERT chunk_usage
                cursor.execute("""
                    INSERT INTO chunk_usage (chunk_id, parent_id, doc_id, profile, retrieval_count, avg_score, first_used, last_used)
                    VALUES (?, ?, ?, ?, 1, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        retrieval_count = retrieval_count + 1,
                        avg_score = (avg_score * retrieval_count + ?) / (retrieval_count + 1),
                        last_used = CURRENT_TIMESTAMP
                """, (chunk_id, parent_id, doc_id, profile, score, score))

                # INSERT retrieval_chunks
                cursor.execute("""
                    INSERT INTO retrieval_chunks (retrieval_id, chunk_id, score, rank)
                    VALUES (?, ?, ?, ?)
                """, (retrieval_id, chunk_id, score, rank))

            conn.commit()
            conn.close()

            logger.debug(f"Retrieval logged : {chunk_count} chunks, score moyen {avg_score:.3f}")

        except Exception as e:
            logger.error(f"Erreur logging retrieval: {e}")

    def get_usage_stats(self) -> Dict[str, Any]:
        """Obtenir statistiques globales utilisation

        Returns:
            {
                "total_queries": int,
                "unique_chunks_retrieved": int,
                "coverage_rate": float,  # Placeholder (nécessite total chunks vectorstore)
                "avg_chunks_per_query": float,
                "never_used_chunks": int,  # Placeholder
                "total_retrievals": int
            }
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Total queries
            cursor.execute("SELECT COUNT(*) FROM retrievals")
            total_queries = cursor.fetchone()[0]

            # Chunks uniques récupérés
            cursor.execute("SELECT COUNT(DISTINCT chunk_id) FROM chunk_usage")
            unique_chunks_retrieved = cursor.fetchone()[0]

            # Moyenne chunks par query
            cursor.execute("SELECT AVG(chunk_count) FROM retrievals")
            avg_chunks_per_query = cursor.fetchone()[0] or 0.0

            # Total retrievals (sum retrieval_count)
            cursor.execute("SELECT SUM(retrieval_count) FROM chunk_usage")
            total_retrievals = cursor.fetchone()[0] or 0

            conn.close()

            return {
                "total_queries": total_queries,
                "unique_chunks_retrieved": unique_chunks_retrieved,
                "coverage_rate": 0.0,  # Calculé ultérieurement avec vectorstore
                "avg_chunks_per_query": float(avg_chunks_per_query),
                "never_used_chunks": 0,  # Calculé ultérieurement
                "total_retrievals": total_retrievals
            }

        except Exception as e:
            logger.error(f"Erreur get_usage_stats: {e}")
            return {
                "total_queries": 0,
                "unique_chunks_retrieved": 0,
                "coverage_rate": 0.0,
                "avg_chunks_per_query": 0.0,
                "never_used_chunks": 0,
                "total_retrievals": 0
            }

    def get_top_chunks(self, k: int = 20) -> List[Dict[str, Any]]:
        """Obtenir top-K chunks les plus utilisés

        Args:
            k: Nombre de chunks à retourner

        Returns:
            Liste dicts avec chunk_id, retrieval_count, avg_score, doc_id, last_used
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute("""
                SELECT chunk_id, parent_id, doc_id, profile, retrieval_count, avg_score, last_used
                FROM chunk_usage
                ORDER BY retrieval_count DESC
                LIMIT ?
            """, (k,))

            rows = cursor.fetchall()
            conn.close()

            return [
                {
                    "chunk_id": row[0],
                    "parent_id": row[1],
                    "doc_id": row[2],
                    "profile": row[3],
                    "retrieval_count": row[4],
                    "avg_score": row[5],
                    "last_used": row[6]
                }
                for row in rows
            ]

        except Exception as e:
            logger.error(f"Erreur get_top_chunks: {e}")
            return []

    def get_coverage_rate(self, vectorstore) -> float:
        """Calculer taux de coverage (% chunks ever used)

        Args:
            vectorstore: VectorStore manager

        Returns:
            Coverage rate (0.0-1.0)
        """
        try:
            # Total chunks dans vectorstore
            total_chunks = 0

            if hasattr(vectorstore, 'child_collection'):
                collection = vectorstore.child_collection

                if hasattr(collection, 'count'):  # ChromaDB
                    total_chunks = collection.count()
                elif hasattr(collection, 'scroll'):  # Qdrant
                    # Count via scroll
                    result = collection.scroll(limit=1, with_payload=False, with_vectors=False)
                    # Qdrant ne fournit pas count direct, approximation via scroll
                    # Pour précision, nécessiterait full scroll (coûteux)
                    logger.warning("Qdrant: count approximatif via scroll")
                    total_chunks = 1000  # Placeholder, TODO: implémenter count précis

            if total_chunks == 0:
                return 0.0

            # Chunks uniques utilisés
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(DISTINCT chunk_id) FROM chunk_usage")
            unique_chunks = cursor.fetchone()[0]
            conn.close()

            coverage = unique_chunks / total_chunks
            return min(coverage, 1.0)

        except Exception as e:
            logger.error(f"Erreur get_coverage_rate: {e}")
            return 0.0


class VectorspaceAnalyzer:
    """Analyse espace vectoriel et distribution scores similarité

    Permet d'évaluer qualité du retrieval et distribution sémantique
    """

    def analyze_similarity_distribution(
        self,
        vectorstore,
        embedding_manager,
        sample_size: int = 100
    ) -> Dict[str, Any]:
        """Analyser distribution scores similarité via sampling

        Args:
            vectorstore: VectorStore manager
            embedding_manager: EmbeddingManager pour encoder queries
            sample_size: Nombre de queries test à générer

        Returns:
            {
                "sample_size": int,
                "mean_score": float,
                "median_score": float,
                "std_score": float,
                "histogram": {"bins": List, "counts": List},
                "low_quality_count": int,  # Score < 0.5
                "low_quality_rate": float
            }
        """
        logger.info(f"Analyse distribution similarité (sample_size={sample_size})...")

        try:
            # Générer queries test via sampling documents
            sample_queries = self._generate_sample_queries(vectorstore, sample_size)

            if not sample_queries:
                logger.warning("Aucune query générée pour sampling")
                return self._empty_similarity_stats()

            # Récupérer scores pour chaque query
            all_scores = []

            for query in sample_queries:
                try:
                    results = vectorstore.search_children(query, k=5)

                    # Extraire scores
                    if results and len(results) > 0:
                        for result_list in results:
                            for result in result_list:
                                score = result.get("score", 0.0)
                                if score > 0:
                                    all_scores.append(score)

                except Exception as e:
                    logger.debug(f"Erreur retrieval query sample: {e}")
                    continue

            if not all_scores:
                logger.warning("Aucun score récupéré")
                return self._empty_similarity_stats()

            # Calculer statistiques
            scores_array = np.array(all_scores)

            mean_score = float(np.mean(scores_array))
            median_score = float(np.median(scores_array))
            std_score = float(np.std(scores_array))

            # Histogramme
            counts, bins = np.histogram(scores_array, bins=30, range=(0, 1))
            histogram = {
                "bins": bins.tolist(),
                "counts": counts.tolist()
            }

            # Low quality (score < 0.5)
            low_quality_count = int(np.sum(scores_array < 0.5))
            low_quality_rate = low_quality_count / len(all_scores)

            logger.info(f"Analyse terminée : mean={mean_score:.3f}, low_quality={low_quality_rate*100:.1f}%")

            return {
                "sample_size": len(sample_queries),
                "total_scores": len(all_scores),
                "mean_score": mean_score,
                "median_score": median_score,
                "std_score": std_score,
                "histogram": histogram,
                "low_quality_count": low_quality_count,
                "low_quality_rate": low_quality_rate
            }

        except Exception as e:
            logger.error(f"Erreur analyze_similarity_distribution: {e}")
            return self._empty_similarity_stats()

    def _generate_sample_queries(self, vectorstore, sample_size: int) -> List[str]:
        """Générer queries test via sampling documents

        Args:
            vectorstore: VectorStore manager
            sample_size: Nombre queries à générer

        Returns:
            Liste queries (sous-chaînes documents)
        """
        try:
            # Extraire sample documents depuis child collection
            collection = vectorstore.child_collection

            sample_texts = []

            if hasattr(collection, 'get'):  # ChromaDB
                data = collection.get(limit=sample_size, include=["documents"])
                sample_texts = data.get("documents", [])

            elif hasattr(collection, 'scroll'):  # Qdrant
                result = collection.scroll(limit=sample_size, with_payload=True, with_vectors=False)
                points, _ = result
                sample_texts = [p.payload.get("text", "") for p in points if p.payload.get("text")]

            # Générer queries : prendre premiers 200 caractères de chaque document
            queries = []
            for text in sample_texts:
                if text and len(text) > 50:
                    query = text[:200].strip()
                    if query:
                        queries.append(query)

            logger.debug(f"{len(queries)} queries générées pour sampling")
            return queries[:sample_size]

        except Exception as e:
            logger.error(f"Erreur génération sample queries: {e}")
            return []

    def _empty_similarity_stats(self) -> Dict[str, Any]:
        """Retourner stats vides"""
        return {
            "sample_size": 0,
            "total_scores": 0,
            "mean_score": 0.0,
            "median_score": 0.0,
            "std_score": 0.0,
            "histogram": {"bins": [], "counts": []},
            "low_quality_count": 0,
            "low_quality_rate": 0.0
        }


# === Tests unitaires ===
if __name__ == "__main__":
    import sys
    from pathlib import Path

    # Ajout chemin parent
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    from config.config import config
    from src.core.embedding_manager import EmbeddingManager
    from src.core.vectorstore_factory import create_vectorstore_manager

    logging.basicConfig(level=logging.INFO)

    logger.info("=== Test Analytics Module ===")

    # Init composants
    embedding_mgr = EmbeddingManager()
    vectorstore = create_vectorstore_manager(embedding_mgr, "hierarchical")

    # Test ChunkDistributionAnalyzer
    logger.info("\n--- Test ChunkDistributionAnalyzer ---")
    analyzer = ChunkDistributionAnalyzer()
    stats = analyzer.analyze_chunk_sizes(vectorstore)

    print("\nParent Chunks:")
    print(f"  Count: {stats['parent']['count']:,}")
    print(f"  Mean: {stats['parent']['mean']:.0f} chars")
    print(f"  Median: {stats['parent']['median']:.0f} chars")
    print(f"  Std: {stats['parent']['std']:.0f}")
    print(f"  P95: {stats['parent']['percentiles'][95]:.0f}")
    print(f"  Outliers: {len(stats['parent']['outliers'])}")

    print("\nChild Chunks:")
    print(f"  Count: {stats['child']['count']:,}")
    print(f"  Mean: {stats['child']['mean']:.0f} chars")
    print(f"  Median: {stats['child']['median']:.0f} chars")

    # Test UsageTracker
    logger.info("\n--- Test UsageTracker ---")
    db_path = config.PROJECT_ROOT / "data" / "analytics" / "usage_metrics_test.db"
    tracker = UsageTracker(db_path)

    usage_stats = tracker.get_usage_stats()
    print(f"\nUsage Stats:")
    print(f"  Total queries: {usage_stats['total_queries']}")
    print(f"  Unique chunks: {usage_stats['unique_chunks_retrieved']}")
    print(f"  Avg chunks/query: {usage_stats['avg_chunks_per_query']:.1f}")

    # Test VectorspaceAnalyzer
    logger.info("\n--- Test VectorspaceAnalyzer ---")
    vs_analyzer = VectorspaceAnalyzer()
    sim_stats = vs_analyzer.analyze_similarity_distribution(vectorstore, embedding_mgr, sample_size=10)

    print(f"\nSimilarity Distribution:")
    print(f"  Sample size: {sim_stats['sample_size']}")
    print(f"  Mean score: {sim_stats['mean_score']:.3f}")
    print(f"  Median score: {sim_stats['median_score']:.3f}")
    print(f"  Low quality rate: {sim_stats['low_quality_rate']*100:.1f}%")

    logger.info("\n=== Tests terminés ===")
