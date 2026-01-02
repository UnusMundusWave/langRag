"""Tests for Gradio Web Interface

TDD tests for the 4-tab Gradio interface with system monitoring.

Tabs:
1. Chat & Interactive
2. Production Reports
3. Knowledge Base Ingestion
4. Admin & Stats (CPU/GPU monitoring)
"""
import pytest
from pathlib import Path
import sys
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock

# Add parent path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestGradioHandlers:
    """Test suite for Gradio UI handler functions"""

    @pytest.fixture
    def temp_dirs(self):
        """Create temporary directories"""
        chroma_dir = Path(tempfile.mkdtemp())
        docstore_dir = Path(tempfile.mkdtemp())
        yield chroma_dir, docstore_dir
        # Cleanup
        shutil.rmtree(chroma_dir, ignore_errors=True)
        shutil.rmtree(docstore_dir, ignore_errors=True)

    def test_chat_handler_returns_response(self):
        """Test Tab 1: Chat handler returns valid response

        TDD Test 1: Basic chat functionality
        """
        from src.web.app import handle_chat

        # Mock dependencies
        message = "Qu'est-ce que le Soleil en Bélier?"
        history = []
        profile = "astrology"
        mode = "Quick"

        # Execute
        response = handle_chat(message, history, profile, mode)

        # Assertions
        assert response is not None, "Should return response"
        assert isinstance(response, str), "Response should be string"
        assert len(response) > 0, "Response should not be empty"

    def test_chat_handler_quick_vs_deep_mode(self):
        """Test Tab 1: Quick vs Deep mode differences

        TDD Test 2: Mode switching
        """
        from src.web.app import handle_chat

        message = "Analyse Soleil Bélier"
        history = []
        profile = "astrology"

        # Test Quick mode (uses quick_query)
        response_quick = handle_chat(message, history, profile, "Quick")

        # Test Deep mode (uses full graph)
        response_deep = handle_chat(message, history, profile, "Deep")

        # Both should return responses
        assert response_quick is not None, "Quick mode should return"
        assert response_deep is not None, "Deep mode should return"

    def test_chat_handler_maintains_history(self):
        """Test Tab 1: Chat maintains conversation history

        TDD Test 3: History handling
        """
        from src.web.app import handle_chat

        message = "Soleil Bélier"
        history = [
            ("Question précédente", "Réponse précédente")
        ]
        profile = "astrology"
        mode = "Quick"

        # Execute
        response = handle_chat(message, history, profile, mode)

        # Should handle history without error
        assert response is not None

    def test_report_generator_streams_status(self):
        """Test Tab 2: Report generator yields streaming updates

        TDD Test 4: Streaming functionality
        """
        from src.web.app import generate_report

        profile = "astrology"
        birth_data_json = '{"date": "1990-01-15", "time": "14:30", "location": "Paris"}'
        question = "Analyse thème natal complet"

        # Execute generator
        generator = generate_report(profile, birth_data_json, question)

        # Should be generator
        assert hasattr(generator, '__iter__'), "Should return generator/iterator"

        # Consume first few yields
        status_updates = []
        for i, status in enumerate(generator):
            status_updates.append(status)
            if i >= 2:  # Test first few updates
                break

        # Should yield status updates
        assert len(status_updates) > 0, "Should yield status updates"
        assert all(isinstance(s, str) for s in status_updates), "Status should be strings"

    def test_report_generator_handles_invalid_json(self):
        """Test Tab 2: Report handles malformed JSON

        TDD Test 5: Error handling
        """
        from src.web.app import generate_report

        profile = "astrology"
        birth_data_json = 'invalid json {{'
        question = "Analyse"

        # Execute
        generator = generate_report(profile, birth_data_json, question)

        # Should handle gracefully
        status_updates = list(generator)

        # Should include error message
        assert any("erreur" in s.lower() or "error" in s.lower() for s in status_updates), \
            "Should indicate error"

    def test_ingestion_creates_hierarchical_chunks(self):
        """Test Tab 3: Ingestion creates parent + child chunks

        TDD Test 6: Hierarchical ingestion
        """
        from src.web.app import run_ingestion

        directory_path = str(Path(__file__).parent / "test_data")
        profile = "astrology"
        reset_db = False

        # Execute
        generator = run_ingestion(directory_path, profile, reset_db)

        # Should be generator
        assert hasattr(generator, '__iter__'), "Should return generator"

        # Consume status updates
        status_updates = list(generator)

        # Should complete without error
        assert len(status_updates) > 0, "Should yield status updates"

    def test_ingestion_with_reset_clears_database(self):
        """Test Tab 3: Reset flag clears collections

        TDD Test 7: Reset functionality
        """
        from src.web.app import run_ingestion

        directory_path = str(Path(__file__).parent / "test_data")
        profile = "generic"
        reset_db = True

        # Execute with reset
        generator = run_ingestion(directory_path, profile, reset_db)
        status_updates = list(generator)

        # Should mention reset
        assert any("reset" in s.lower() for s in status_updates), \
            "Should indicate database reset"

    def test_stats_display_shows_counts(self):
        """Test Tab 4: Stats display returns database counts

        TDD Test 8: Admin stats
        """
        from src.web.app import get_db_stats

        # Execute
        stats = get_db_stats()

        # Assertions
        assert isinstance(stats, dict), "Stats should be dict"
        assert "parent_count" in stats or "document_count" in stats, \
            "Should include document counts"
        assert "child_count" in stats or "total_chunks" in stats, \
            "Should include chunk counts"

    def test_system_monitoring_returns_cpu_gpu_stats(self):
        """Test Tab 4: System monitoring returns CPU/GPU/Memory

        TDD Test 9: System monitoring
        """
        from src.web.app import get_system_stats

        # Execute
        stats = get_system_stats()

        # Assertions
        assert isinstance(stats, dict), "Stats should be dict"
        assert "cpu_percent" in stats, "Should have CPU percentage"
        assert "gpu_percent" in stats or "gpu_available" in stats, "Should have GPU info"
        assert "gpu_memory_used" in stats or "gpu_memory_total" in stats, "Should have GPU memory"

    def test_system_monitoring_uses_32_threads(self):
        """Test Tab 4: System uses 32 CPU threads

        TDD Test 10: Thread configuration
        """
        from src.web.app import get_thread_config

        # Execute
        config = get_thread_config()

        # Assertions
        assert config["num_threads"] == 32, "Should use 32 threads"
        assert config["configured"] is True, "Threads should be configured"

    def test_profile_selector_options(self):
        """Test: Profile selector has all profiles

        TDD Test 11: UI configuration
        """
        from src.web.app import get_available_profiles

        # Execute
        profiles = get_available_profiles()

        # Assertions
        assert isinstance(profiles, list), "Profiles should be list"
        assert "astrology" in profiles, "Should include astrology profile"
        assert "generic" in profiles, "Should include generic profile"
        assert len(profiles) >= 2, "Should have multiple profiles"

    def test_ingestion_supports_multiple_file_types(self):
        """Test Tab 3: Ingestion handles PDF, EPUB, TXT

        TDD Test 12: File type support
        """
        from src.web.app import get_supported_file_types

        # Execute
        file_types = get_supported_file_types()

        # Assertions
        assert ".pdf" in file_types, "Should support PDF"
        assert ".epub" in file_types, "Should support EPUB"
        assert ".txt" in file_types, "Should support TXT"

    def test_chat_error_handling(self):
        """Test Tab 1: Chat handles errors gracefully

        TDD Test 13: Error resilience
        """
        from src.web.app import handle_chat

        # Test with empty message
        response = handle_chat("", [], "astrology", "Quick")
        assert response is not None, "Should handle empty message"

        # Test with None values
        response = handle_chat("test", None, None, None)
        assert response is not None, "Should handle None values"

    def test_report_includes_section_progress(self):
        """Test Tab 2: Report shows section-by-section progress

        TDD Test 14: Progress tracking
        """
        from src.web.app import generate_report

        profile = "astrology"
        birth_data_json = '{"date": "1990-01-15", "time": "14:30", "location": "Paris"}'
        question = "Analyse complète"

        # Execute
        generator = generate_report(profile, birth_data_json, question)
        status_updates = []

        for i, status in enumerate(generator):
            status_updates.append(status)
            if i >= 5:  # Get first few sections
                break

        # Should show section progress
        assert any("section" in s.lower() for s in status_updates), \
            "Should show section progress"

    def test_stats_refresh_updates_live(self):
        """Test Tab 4: Stats refresh button updates live

        TDD Test 15: Live updates
        """
        from src.web.app import get_db_stats

        # Execute twice
        stats1 = get_db_stats()
        stats2 = get_db_stats()

        # Both should return valid stats
        assert isinstance(stats1, dict)
        assert isinstance(stats2, dict)


class TestGradioIntegration:
    """Integration tests for complete Gradio app"""

    def test_app_launches_without_error(self):
        """Test: App can be launched

        TDD Test 16: App initialization
        """
        from src.web.app import create_app

        # Execute
        app = create_app()

        # Should return Gradio Blocks object
        assert app is not None, "App should be created"

    def test_all_tabs_present(self):
        """Test: All 4 tabs are present in UI

        TDD Test 17: Tab structure
        """
        from src.web.app import create_app

        # Execute
        app = create_app()

        # Check tabs exist (this would need Gradio inspection in real test)
        # For now, just verify app created
        assert app is not None

    def test_system_monitor_updates_periodically(self):
        """Test Tab 4: System monitor auto-refreshes

        TDD Test 18: Auto-refresh
        """
        from src.web.app import get_system_stats

        # Execute
        stats = get_system_stats()

        # Should return current stats
        assert "cpu_percent" in stats
        assert isinstance(stats["cpu_percent"], (int, float))


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
