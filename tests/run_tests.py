"""Test runner for langRag adaptive chunking tests

Usage:
    # Run all tests
    python tests/run_tests.py

    # Run specific test file
    python tests/run_tests.py test_chunk_config.py

    # Run with coverage
    python tests/run_tests.py --coverage

    # Run in verbose mode
    python tests/run_tests.py --verbose

    # Run in parallel
    python tests/run_tests.py --parallel
"""

import sys
import argparse
from pathlib import Path

# Add parent path
sys.path.insert(0, str(Path(__file__).parent.parent))


def run_tests(
    test_path: str = None,
    coverage: bool = False,
    verbose: bool = False,
    parallel: bool = False
):
    """Run pytest with specified options

    Args:
        test_path: Specific test file to run (None = all tests)
        coverage: Generate coverage report
        verbose: Verbose output
        parallel: Run tests in parallel
    """
    import pytest

    args = []

    # Test path
    if test_path:
        args.append(str(Path(__file__).parent / test_path))
    else:
        args.append(str(Path(__file__).parent))

    # Coverage
    if coverage:
        args.extend([
            "--cov=src/ingestion",
            "--cov-report=html",
            "--cov-report=term-missing"
        ])

    # Verbose
    if verbose:
        args.append("-v")

    # Parallel execution
    if parallel:
        args.extend(["-n", "auto"])

    # Always show summary
    args.append("--tb=short")

    print(f"Running pytest with args: {' '.join(args)}\n")
    exit_code = pytest.main(args)

    if coverage:
        print("\n✓ Coverage report generated: htmlcov/index.html")

    return exit_code


def main():
    parser = argparse.ArgumentParser(description="Run langRag tests")

    parser.add_argument(
        "test_path",
        nargs="?",
        default=None,
        help="Specific test file to run (e.g., test_chunk_config.py)"
    )

    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Generate coverage report"
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output"
    )

    parser.add_argument(
        "--parallel",
        "-p",
        action="store_true",
        help="Run tests in parallel"
    )

    args = parser.parse_args()

    exit_code = run_tests(
        test_path=args.test_path,
        coverage=args.coverage,
        verbose=args.verbose,
        parallel=args.parallel
    )

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
