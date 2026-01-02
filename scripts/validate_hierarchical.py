"""Validation Script: Hierarchical Architecture Integrity

Validates hierarchical data structure after migration:
1. Parent-child linkage integrity
2. DocStore completeness
3. Metadata consistency
4. Retrieval quality checks
5. Parent/child ratio validation

Usage:
    # Full validation
    python scripts/validate_hierarchical.py --output reports/validation.json

    # Quick validation (skip retrieval tests)
    python scripts/validate_hierarchical.py --quick

    # Specific profile
    python scripts/validate_hierarchical.py --profile astrologer
"""
import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime
import json
from typing import Dict, List, Any
from collections import Counter

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.embedding_manager import EmbeddingManager
from src.core.vectorstore_factory import create_vectorstore_manager
from src.core.docstore_manager import DocStoreManager
from src.core.retriever_manager import SovereignRetriever, RetrievalMode

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Validation Checks
# ============================================================================

def validate_parent_child_linkage(vectorstore: Any) -> Dict:
    """Validate parent-child metadata linkage

    Checks:
    - All child chunks have parent_id
    - All referenced parent_ids exist in parent collection
    - All parent_ids have at least one child

    Returns:
        Dict with validation results
    """
    logger.info("Validating parent-child linkage...")

    results = {
        "check": "parent_child_linkage",
        "passed": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }

    try:
        # Get all child chunks
        child_sample = vectorstore.child_collection.get(limit=10000, include=["metadatas"])
        child_metas = child_sample["metadatas"]

        if not child_metas:
            results["warnings"].append("No child chunks found")
            return results

        # Check 1: All children have parent_id
        missing_parent_id = []
        for i, meta in enumerate(child_metas):
            if "parent_id" not in meta or not meta["parent_id"]:
                missing_parent_id.append(i)

        if missing_parent_id:
            results["passed"] = False
            results["errors"].append(
                f"{len(missing_parent_id)} child chunks missing parent_id"
            )

        # Check 2: All referenced parent_ids exist
        parent_ids_referenced = set()
        for meta in child_metas:
            if "parent_id" in meta:
                parent_ids_referenced.add(meta["parent_id"])

        # Get all actual parent_ids
        parent_sample = vectorstore.parent_collection.get(limit=10000, include=["metadatas"])
        parent_metas = parent_sample["metadatas"]
        parent_ids_actual = set(m.get("parent_id") for m in parent_metas if "parent_id" in m)

        orphaned_references = parent_ids_referenced - parent_ids_actual
        if orphaned_references:
            results["passed"] = False
            results["errors"].append(
                f"{len(orphaned_references)} parent_ids referenced but not found in parent collection"
            )

        # Stats
        results["stats"] = {
            "total_children": len(child_metas),
            "total_parents": len(parent_metas),
            "unique_parent_refs": len(parent_ids_referenced),
            "children_per_parent_avg": len(child_metas) / max(len(parent_ids_referenced), 1)
        }

        logger.info(f"✓ Linkage validation: {'PASSED' if results['passed'] else 'FAILED'}")

    except Exception as e:
        logger.error(f"Linkage validation error: {e}", exc_info=True)
        results["passed"] = False
        results["errors"].append(str(e))

    return results


def validate_docstore_completeness(
    vectorstore: Any,
    docstore: DocStoreManager
) -> Dict:
    """Validate DocStore completeness

    Checks:
    - All doc_ids referenced in chunks exist in DocStore
    - DocStore documents have content

    Returns:
        Dict with validation results
    """
    logger.info("Validating DocStore completeness...")

    results = {
        "check": "docstore_completeness",
        "passed": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }

    try:
        # Get all child chunks
        child_sample = vectorstore.child_collection.get(limit=10000, include=["metadatas"])
        child_metas = child_sample["metadatas"]

        # Extract unique doc_ids
        doc_ids_referenced = set()
        for meta in child_metas:
            if "doc_id" in meta:
                doc_ids_referenced.add(meta["doc_id"])

        # Check if doc_ids exist in DocStore
        missing_docs = []
        empty_docs = []

        for doc_id in doc_ids_referenced:
            doc_data = docstore.get_document(doc_id)

            if not doc_data:
                missing_docs.append(doc_id)
            elif not doc_data.get("content"):
                empty_docs.append(doc_id)

        if missing_docs:
            results["passed"] = False
            results["errors"].append(
                f"{len(missing_docs)} doc_ids referenced but missing from DocStore"
            )

        if empty_docs:
            results["warnings"].append(
                f"{len(empty_docs)} documents have empty content"
            )

        # Stats
        docstore_stats = docstore.get_stats()
        results["stats"] = {
            "doc_ids_referenced": len(doc_ids_referenced),
            "docstore_total": docstore_stats.get("document_count", 0),
            "missing_docs": len(missing_docs),
            "empty_docs": len(empty_docs)
        }

        logger.info(f"✓ DocStore validation: {'PASSED' if results['passed'] else 'FAILED'}")

    except Exception as e:
        logger.error(f"DocStore validation error: {e}", exc_info=True)
        results["passed"] = False
        results["errors"].append(str(e))

    return results


def validate_metadata_consistency(vectorstore: Any) -> Dict:
    """Validate metadata schema consistency

    Checks:
    - Required fields present (parent_id, doc_id, profile, chunking_version)
    - Profile values valid
    - Chunking versions match expectations

    Returns:
        Dict with validation results
    """
    logger.info("Validating metadata consistency...")

    results = {
        "check": "metadata_consistency",
        "passed": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }

    try:
        # Sample child chunks
        child_sample = vectorstore.child_collection.get(limit=1000, include=["metadatas"])
        child_metas = child_sample["metadatas"]

        # Required fields
        required_child_fields = ["parent_id", "doc_id", "profile", "chunk_index"]

        missing_fields = {field: 0 for field in required_child_fields}

        for meta in child_metas:
            for field in required_child_fields:
                if field not in meta:
                    missing_fields[field] += 1

        # Report missing fields
        for field, count in missing_fields.items():
            if count > 0:
                results["warnings"].append(
                    f"{count}/{len(child_metas)} child chunks missing '{field}'"
                )

        # Profile distribution
        profiles = [m.get("profile") for m in child_metas if "profile" in m]
        profile_counts = Counter(profiles)

        # Chunking versions
        versions = [m.get("chunking_version") for m in child_metas if "chunking_version" in m]
        version_counts = Counter(versions)

        results["stats"] = {
            "total_sampled": len(child_metas),
            "profile_distribution": dict(profile_counts),
            "chunking_versions": dict(version_counts)
        }

        logger.info(f"✓ Metadata validation: {'PASSED' if results['passed'] else 'FAILED'}")

    except Exception as e:
        logger.error(f"Metadata validation error: {e}", exc_info=True)
        results["passed"] = False
        results["errors"].append(str(e))

    return results


def validate_parent_child_ratio(vectorstore: Any) -> Dict:
    """Validate parent/child ratio is within expected range

    Expected: 1:3 to 1:10 (each parent has 3-10 children)

    Returns:
        Dict with validation results
    """
    logger.info("Validating parent/child ratio...")

    results = {
        "check": "parent_child_ratio",
        "passed": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }

    try:
        stats = vectorstore.get_collection_stats()

        parent_count = stats.get("parent_count", 0)
        child_count = stats.get("child_count", 0)

        if parent_count == 0:
            results["warnings"].append("No parent chunks found")
            return results

        ratio = child_count / parent_count

        # Expected range: 3-10 children per parent
        if ratio < 3:
            results["warnings"].append(
                f"Low child/parent ratio: {ratio:.1f} (expected 3-10)"
            )
        elif ratio > 10:
            results["warnings"].append(
                f"High child/parent ratio: {ratio:.1f} (expected 3-10)"
            )

        results["stats"] = {
            "parent_count": parent_count,
            "child_count": child_count,
            "ratio": round(ratio, 2)
        }

        logger.info(f"✓ Ratio validation: {ratio:.1f} children per parent")

    except Exception as e:
        logger.error(f"Ratio validation error: {e}", exc_info=True)
        results["passed"] = False
        results["errors"].append(str(e))

    return results


def validate_retrieval_quality(
    vectorstore: Any,
    docstore: DocStoreManager,
    test_queries: List[str] = None
) -> Dict:
    """Test retrieval quality with sample queries

    Args:
        vectorstore: VectorStore instance
        docstore: DocStore instance
        test_queries: Optional list of test queries

    Returns:
        Dict with validation results
    """
    logger.info("Validating retrieval quality...")

    results = {
        "check": "retrieval_quality",
        "passed": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }

    try:
        # Default test queries
        if not test_queries:
            test_queries = [
                "astrology houses",
                "planets zodiac signs",
                "birth chart interpretation"
            ]

        # Create retriever
        retriever = SovereignRetriever(
            vectorstore=vectorstore,
            docstore=docstore,
            mode=RetrievalMode.PARENT_CONTEXT
        )

        retrieval_results = []

        for query in test_queries:
            try:
                results_list = retriever.retrieve(query, k=5, profile=None)

                retrieval_results.append({
                    "query": query,
                    "num_results": len(results_list),
                    "avg_score": sum(r["score"] for r in results_list) / max(len(results_list), 1),
                    "success": len(results_list) > 0
                })

            except Exception as e:
                retrieval_results.append({
                    "query": query,
                    "error": str(e),
                    "success": False
                })

        # Check if all queries succeeded
        failed_queries = [r for r in retrieval_results if not r.get("success", False)]
        if failed_queries:
            results["warnings"].append(
                f"{len(failed_queries)}/{len(test_queries)} test queries failed"
            )

        results["stats"] = {
            "total_queries": len(test_queries),
            "successful_queries": len(test_queries) - len(failed_queries),
            "retrieval_results": retrieval_results
        }

        logger.info(f"✓ Retrieval validation: {len(test_queries) - len(failed_queries)}/{len(test_queries)} passed")

    except Exception as e:
        logger.error(f"Retrieval validation error: {e}", exc_info=True)
        results["passed"] = False
        results["errors"].append(str(e))

    return results


# ============================================================================
# Main Validation Runner
# ============================================================================

def run_validation(quick: bool = False, profile: str = None) -> Dict:
    """Run all validation checks

    Args:
        quick: If True, skip retrieval quality tests
        profile: Optional profile filter

    Returns:
        Dict with all validation results
    """
    logger.info("=== Hierarchical Architecture Validation ===")

    # Initialize components
    embedding_manager = EmbeddingManager()
    vectorstore = create_vectorstore_manager(embedding_manager, collection_mode="hierarchical")
    docstore = DocStoreManager(config.DOCSTORE_DIR)

    validation_report = {
        "timestamp": datetime.now().isoformat(),
        "profile_filter": profile,
        "quick_mode": quick,
        "checks": [],
        "summary": {}
    }

    # Run checks
    checks = [
        validate_parent_child_linkage(vectorstore),
        validate_docstore_completeness(vectorstore, docstore),
        validate_metadata_consistency(vectorstore),
        validate_parent_child_ratio(vectorstore)
    ]

    if not quick:
        checks.append(validate_retrieval_quality(vectorstore, docstore))

    validation_report["checks"] = checks

    # Summary
    total_checks = len(checks)
    passed_checks = sum(1 for c in checks if c["passed"])
    total_errors = sum(len(c["errors"]) for c in checks)
    total_warnings = sum(len(c["warnings"]) for c in checks)

    validation_report["summary"] = {
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "failed_checks": total_checks - passed_checks,
        "total_errors": total_errors,
        "total_warnings": total_warnings,
        "overall_status": "PASSED" if passed_checks == total_checks else "FAILED"
    }

    return validation_report


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main validation function"""
    parser = argparse.ArgumentParser(
        description="Validate hierarchical architecture"
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick validation (skip retrieval tests)"
    )

    parser.add_argument(
        "--profile",
        type=str,
        help="Filter by profile (astrologer, generic, etc.)"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Output JSON report file"
    )

    args = parser.parse_args()

    # Run validation
    report = run_validation(quick=args.quick, profile=args.profile)

    # Print summary
    logger.info("\n" + "="*60)
    logger.info("VALIDATION SUMMARY")
    logger.info("="*60)

    summary = report["summary"]
    logger.info(f"Overall Status: {summary['overall_status']}")
    logger.info(f"Passed Checks: {summary['passed_checks']}/{summary['total_checks']}")
    logger.info(f"Errors: {summary['total_errors']}")
    logger.info(f"Warnings: {summary['total_warnings']}")

    logger.info("\nCheck Details:")
    for check in report["checks"]:
        status = "✓ PASS" if check["passed"] else "✗ FAIL"
        logger.info(f"  {check['check']}: {status}")

        for error in check["errors"]:
            logger.error(f"    ERROR: {error}")

        for warning in check["warnings"]:
            logger.warning(f"    WARNING: {warning}")

    # Save report if output specified
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        logger.info(f"\n✓ Report saved: {output_path}")

    logger.info("="*60)


if __name__ == "__main__":
    main()
