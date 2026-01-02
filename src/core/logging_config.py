"""Configuration centralisée du logging avec structlog.

Usage:
    from src.core.logging_config import setup_logging, get_logger

    # Au démarrage de l'application
    setup_logging(level="INFO", json_output=False)

    # Dans chaque module
    logger = get_logger(__name__)
    logger.info("message", key1=val1, key2=val2)
"""
import structlog
import logging
import sys
from pathlib import Path
from typing import Optional

# Flag pour éviter double configuration
_logging_configured = False


def setup_logging(
    level: str = "INFO",
    json_output: bool = False,
    log_file: Optional[Path] = None
) -> None:
    """Configure structlog pour toute l'application.

    Args:
        level: Niveau de log (DEBUG, INFO, WARNING, ERROR)
        json_output: True pour sortie JSON (production)
        log_file: Fichier de log optionnel
    """
    global _logging_configured

    if _logging_configured:
        return

    # Processors communs
    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if json_output:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=True))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper())
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configurer aussi logging standard (pour libs tierces)
    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))

    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=getattr(logging, level.upper()),
        handlers=handlers,
        force=True  # Remplacer config existante
    )

    # Supprimer logs verbeux des libs tierces
    noisy_loggers = [
        'unstructured',
        'PIL',
        'httpx',
        'httpcore',
        'sentence_transformers',
        'transformers',
        'urllib3',
        'filelock'
    ]
    for noisy in noisy_loggers:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _logging_configured = True


def get_logger(name: str) -> structlog.BoundLogger:
    """Retourne un logger structlog.

    Args:
        name: Nom du module (typiquement __name__)

    Returns:
        Logger structlog configuré
    """
    return structlog.get_logger(name)


def reset_logging() -> None:
    """Reset la configuration du logging (pour tests)."""
    global _logging_configured
    _logging_configured = False
    structlog.reset_defaults()


# ============================================================================
# Test Module
# ============================================================================

if __name__ == "__main__":
    # Test configuration
    setup_logging(level="DEBUG", json_output=False)

    logger = get_logger(__name__)

    print("=== Test Logging Structuré ===\n")

    logger.debug("Message debug", extra_field="valeur")
    logger.info("Message info", user="test", action="login")
    logger.warning("Message warning", count=42)
    logger.error("Message erreur", error_code=500)

    print("\n=== Test terminé ===")
