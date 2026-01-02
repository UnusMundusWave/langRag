# Test Suite - LangRag Adaptive Chunking

Comprehensive test suite for the LLM-guided adaptive chunking implementation following TDD (Test-Driven Development) principles.

## Test Coverage

### Phase 1: Core Components
- **test_chunk_config.py**: ChunkConfig dataclass validation, serialization, and factory methods
  - ✅ Validation (chunk size bounds, overlap ranges, enum validation)
  - ✅ Serialization (save/load JSON, computed fields)
  - ✅ Factory methods (from_profile_defaults)
  - ✅ Helper functions (get_config_filename)

- **test_adaptive_splitter.py**: AdaptiveTextSplitter functionality
  - ✅ Adaptive splitting with ChunkConfig
  - ✅ Metadata enrichment (10+ fields)
  - ✅ Backward compatibility (split_documents method)
  - ✅ Edge cases (small/large chunks, all types/structures)

### Phase 2-4: Integration (Planned)
- **test_llm_analyzer.py**: LLM document analysis (mocked LLM calls)
- **test_corpus_analysis.py**: Batch analysis workflow
- **test_adaptive_ingestion.py**: End-to-end ingestion with adaptive chunking
- **test_migration.py**: Migration orchestration workflow

## Setup

Install test dependencies:

```bash
pip install -r tests/requirements-test.txt
```

## Running Tests

### Run all tests
```bash
python tests/run_tests.py
```

### Run specific test file
```bash
python tests/run_tests.py test_chunk_config.py
```

### Run with coverage report
```bash
python tests/run_tests.py --coverage
```

### Run in parallel (faster)
```bash
python tests/run_tests.py --parallel
```

### Run in verbose mode
```bash
python tests/run_tests.py --verbose
```

## Test Structure

```
tests/
├── README.md                    # This file
├── requirements-test.txt        # Test dependencies
├── run_tests.py                 # Test runner script
│
├── test_chunk_config.py         # Phase 1: ChunkConfig tests
├── test_adaptive_splitter.py    # Phase 1: AdaptiveTextSplitter tests
├── test_llm_analyzer.py         # Phase 1: LLMDocumentAnalyzer tests (planned)
│
├── test_corpus_analysis.py      # Phase 2: analyze_corpus.py tests (planned)
├── test_adaptive_ingestion.py   # Phase 3: ingest_documents.py tests (planned)
└── test_migration.py            # Phase 4: migrate_to_adaptive.py tests (planned)
```

## TDD Workflow

1. **Write tests first** - Define expected behavior before implementation
2. **Run tests** - Verify they fail (red phase)
3. **Write code** - Implement minimal code to pass tests (green phase)
4. **Refactor** - Improve code quality while keeping tests green
5. **Repeat** - Continue cycle for each feature

## Coverage Goals

- **Core components**: 90%+ coverage
- **Integration scripts**: 70%+ coverage
- **Edge cases**: All known edge cases tested

## Current Coverage Status

```bash
# Generate coverage report
python tests/run_tests.py --coverage

# View HTML report
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
start htmlcov/index.html  # Windows
```

## Test Categories

### Unit Tests
- Individual component testing in isolation
- Mocked external dependencies (LLM, ChromaDB)
- Fast execution (<1s per test)

### Integration Tests
- Multiple components working together
- Real ChromaDB interactions (test collection)
- Moderate execution time (1-5s per test)

### End-to-End Tests
- Full workflow testing (analyze → ingest → validate)
- Real LLM calls (optional, can be mocked)
- Slower execution (5-30s per test)

## Continuous Integration

Tests are designed to run in CI/CD pipelines:

```yaml
# Example GitHub Actions workflow
- name: Run tests
  run: |
    pip install -r tests/requirements-test.txt
    python tests/run_tests.py --coverage --parallel
```

## Troubleshooting

### Import errors
Ensure parent directory is in path:
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
```

### ChromaDB conflicts
Tests use isolated test collections - won't affect production data.

### LLM mock failures
LLMDocumentAnalyzer tests should mock LM Studio calls to avoid network dependencies.

## Contributing

When adding new features:
1. Write tests first (TDD)
2. Ensure >80% coverage for new code
3. Run full test suite before committing
4. Update this README with new test files

## Next Steps

- [ ] Implement test_llm_analyzer.py (Phase 1 completion)
- [ ] Implement test_corpus_analysis.py (Phase 2 validation)
- [ ] Implement test_adaptive_ingestion.py (Phase 3 validation)
- [ ] Implement test_migration.py (Phase 4 validation)
- [ ] Add performance benchmarks (test execution time tracking)
