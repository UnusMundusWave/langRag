"""Tests TDD pour DynamicLLMPool - Crash-Test Proof.

Tests unitaires pour le pool LLM dynamique avec auto-scaling
et détection empirique de la limite VRAM.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import threading
import time
from datetime import datetime


class TestDynamicLLMPoolBasics:
    """Tests basiques du pool LLM"""

    @pytest.fixture
    def mock_lmstudio_sdk(self):
        """Mock le SDK LM Studio pour les tests"""
        with patch.dict('sys.modules', {'lmstudio': MagicMock()}):
            mock_model = MagicMock()
            mock_model.respond.return_value = MagicMock(content="Test response")

            mock_client = MagicMock()
            mock_client.llm.load_new_instance.return_value = mock_model
            mock_client.llm.list_loaded.return_value = []

            with patch('lmstudio.Client', return_value=mock_client):
                yield mock_client, mock_model

    @pytest.fixture
    def pool(self, mock_lmstudio_sdk):
        """Crée un pool de test"""
        from src.core.llm_pool import DynamicLLMPool
        pool = DynamicLLMPool(model_id="test-model", safety_limit=5)
        yield pool
        pool.shutdown()

    def test_acquire_creates_first_instance(self, pool):
        """Premier acquire() crée une instance"""
        handle = pool.acquire()
        assert handle is not None
        assert pool.instance_count == 1
        pool.release(handle)

    def test_acquire_reuses_idle_instance(self, pool):
        """Acquire() réutilise une instance idle"""
        h1 = pool.acquire()
        pool.release(h1)  # Retourne en idle

        h2 = pool.acquire()
        assert pool.instance_count == 1  # Pas de nouvelle instance
        pool.release(h2)

    def test_acquire_creates_new_when_all_busy(self, pool):
        """Acquire() crée nouvelle instance si toutes occupées"""
        h1 = pool.acquire()  # Instance 1 BUSY
        h2 = pool.acquire()  # Doit créer Instance 2
        assert pool.instance_count == 2
        pool.release(h1)
        pool.release(h2)

    def test_release_makes_instance_idle(self, pool):
        """Release() remet l'instance en idle"""
        handle = pool.acquire()
        stats_busy = pool.get_stats()
        assert stats_busy.busy_count == 1

        pool.release(handle)
        stats_idle = pool.get_stats()
        assert stats_idle.idle_count == 1
        assert stats_idle.busy_count == 0

    def test_get_stats_returns_correct_counts(self, pool):
        """get_stats() retourne les compteurs corrects"""
        h1 = pool.acquire()
        h2 = pool.acquire()
        pool.release(h1)

        stats = pool.get_stats()
        assert stats.total_instances == 2
        assert stats.idle_count == 1
        assert stats.busy_count == 1
        assert stats.total_requests == 2

        pool.release(h2)


class TestCrashTestProof:
    """Tests du mode Crash-Test Proof - Détection VRAM"""

    @pytest.fixture
    def mock_lmstudio_sdk(self):
        """Mock le SDK LM Studio"""
        with patch.dict('sys.modules', {'lmstudio': MagicMock()}):
            mock_model = MagicMock()
            mock_model.respond.return_value = MagicMock(content="Response")

            mock_client = MagicMock()
            mock_client.llm.load_new_instance.return_value = mock_model
            mock_client.llm.list_loaded.return_value = []

            with patch('lmstudio.Client', return_value=mock_client):
                yield mock_client, mock_model

    @pytest.fixture
    def pool(self, mock_lmstudio_sdk):
        """Pool de test avec cooldown court pour tests"""
        from src.core.llm_pool import DynamicLLMPool
        pool = DynamicLLMPool(
            model_id="test-model",
            safety_limit=10,
            vram_cooldown=5  # 5 secondes pour tests
        )
        yield pool
        pool.shutdown()

    def test_vram_saturated_flag_initially_false(self, pool):
        """Le flag vram_saturated est False initialement"""
        assert pool.is_vram_saturated() is False
        stats = pool.get_stats()
        assert stats.vram_saturated is False

    def test_can_try_creation_when_not_saturated(self, pool):
        """_can_try_creation() retourne True si pas saturé"""
        assert pool._can_try_creation() is True

    def test_can_try_creation_false_when_saturated_and_cooldown(self, pool):
        """_can_try_creation() retourne False pendant cooldown"""
        pool._vram_saturated = True
        pool._vram_retry_timer = time.time() + 300  # 5 min dans le futur

        assert pool._can_try_creation() is False

    def test_can_try_creation_true_after_cooldown_expires(self, pool):
        """_can_try_creation() retourne True après expiration cooldown"""
        pool._vram_saturated = True
        pool._vram_retry_timer = time.time() - 1  # Cooldown passé

        assert pool._can_try_creation() is True

    def test_safety_limit_blocks_creation(self, pool):
        """Safety limit empêche création même si VRAM ok"""
        pool.safety_limit = 2
        # Simuler 2 instances existantes
        pool._instances = {
            "a": MagicMock(),
            "b": MagicMock()
        }

        assert pool._can_try_creation() is False

    def test_is_vram_error_detects_memory_keywords(self, pool):
        """_is_vram_error() détecte les mots-clés mémoire"""
        assert pool._is_vram_error(Exception("Out of memory")) is True
        assert pool._is_vram_error(Exception("VRAM allocation failed")) is True
        assert pool._is_vram_error(Exception("insufficient GPU memory")) is True
        assert pool._is_vram_error(Exception("CUDA OOM error")) is True
        assert pool._is_vram_error(Exception("cannot allocate")) is True

    def test_is_vram_error_false_for_other_errors(self, pool):
        """_is_vram_error() retourne False pour autres erreurs"""
        assert pool._is_vram_error(Exception("Network timeout")) is False
        assert pool._is_vram_error(Exception("Model not found")) is False
        assert pool._is_vram_error(Exception("Connection refused")) is False

    def test_stats_include_vram_status(self, pool):
        """get_stats() inclut état VRAM et cooldown"""
        pool._vram_saturated = True
        pool._vram_retry_timer = time.time() + 60

        stats = pool.get_stats()
        assert stats.vram_saturated is True
        assert stats.cooldown_remaining > 0
        assert stats.cooldown_remaining <= 60

    def test_stats_cooldown_zero_when_not_saturated(self, pool):
        """Cooldown est 0 quand pas saturé"""
        stats = pool.get_stats()
        assert stats.cooldown_remaining == 0

    def test_shutdown_resets_vram_flags(self, pool):
        """shutdown() reset les flags VRAM"""
        pool._vram_saturated = True
        pool._vram_retry_timer = time.time() + 300

        pool.shutdown()

        assert pool._vram_saturated is False
        assert pool._vram_retry_timer == 0.0


class TestCrashTestVRAMSimulation:
    """Tests simulant échec VRAM"""

    @pytest.fixture
    def mock_lmstudio_sdk_vram_limited(self):
        """Mock le SDK avec limite VRAM après 2 instances"""
        with patch.dict('sys.modules', {'lmstudio': MagicMock()}):
            mock_model = MagicMock()
            mock_model.respond.return_value = MagicMock(content="Response")

            mock_client = MagicMock()

            # Compteur pour simuler limite VRAM
            call_count = [0]

            def load_with_limit(model_id, instance_id, ttl=None):
                call_count[0] += 1
                if call_count[0] > 2:
                    raise Exception("Out of VRAM memory - cannot allocate")
                return mock_model

            mock_client.llm.load_new_instance.side_effect = load_with_limit
            mock_client.llm.list_loaded.return_value = []

            with patch('lmstudio.Client', return_value=mock_client):
                yield mock_client, mock_model

    @pytest.fixture
    def pool_vram_limited(self, mock_lmstudio_sdk_vram_limited):
        """Pool avec limite VRAM simulée"""
        from src.core.llm_pool import DynamicLLMPool
        pool = DynamicLLMPool(
            model_id="test-model",
            safety_limit=10,
            vram_cooldown=2  # Court pour tests
        )
        yield pool
        pool.shutdown()

    def test_acquire_hits_vram_wall_activates_flag(self, pool_vram_limited):
        """Échec VRAM active le flag vram_saturated"""
        pool = pool_vram_limited

        h1 = pool.acquire()  # OK
        h2 = pool.acquire()  # OK (limite)
        assert pool.instance_count == 2
        assert pool.is_vram_saturated() is False

        # 3ème tentative dans un thread (va bloquer en queue)
        result = []
        error = []

        def waiting_thread():
            try:
                h3 = pool.acquire(timeout=1)
                result.append(h3)
            except TimeoutError:
                error.append("timeout")

        t = threading.Thread(target=waiting_thread)
        t.start()
        time.sleep(0.3)

        # Le flag doit être actif maintenant
        assert pool.is_vram_saturated() is True

        # Libérer pour débloquer le thread
        pool.release(h1)
        t.join(timeout=2)

        pool.release(h2)
        if result:
            pool.release(result[0])

    def test_successful_creation_resets_vram_flag(self, pool_vram_limited):
        """Création réussie après cooldown reset le flag"""
        pool = pool_vram_limited

        # Forcer état saturé avec cooldown expiré
        pool._vram_saturated = True
        pool._vram_retry_timer = time.time() - 1

        # La prochaine création devrait réussir et reset le flag
        h1 = pool.acquire()
        assert pool.is_vram_saturated() is False
        pool.release(h1)


class TestDynamicLLMPoolGenerate:
    """Tests de génération"""

    @pytest.fixture
    def mock_lmstudio_sdk(self):
        """Mock le SDK LM Studio"""
        with patch.dict('sys.modules', {'lmstudio': MagicMock()}):
            mock_model = MagicMock()
            mock_model.respond.return_value = MagicMock(content="Generated text")

            mock_client = MagicMock()
            mock_client.llm.load_new_instance.return_value = mock_model
            mock_client.llm.list_loaded.return_value = []

            with patch('lmstudio.Client', return_value=mock_client):
                yield mock_client, mock_model

    @pytest.fixture
    def pool(self, mock_lmstudio_sdk):
        """Pool de test"""
        from src.core.llm_pool import DynamicLLMPool
        pool = DynamicLLMPool(model_id="test-model", safety_limit=5)
        yield pool
        pool.shutdown()

    def test_generate_auto_acquires_releases(self, pool):
        """generate() acquiert et libère automatiquement"""
        result = pool.generate("Hello world")
        assert result is not None
        stats = pool.get_stats()
        assert stats.busy_count == 0
        assert stats.idle_count == 1

    def test_context_manager_releases_on_exit(self, pool):
        """with pool.session() as llm: libère à la sortie"""
        with pool.session() as llm:
            result = llm.generate("Test prompt")
            assert result is not None
            stats = pool.get_stats()
            assert stats.busy_count == 1

        stats = pool.get_stats()
        assert stats.busy_count == 0

    def test_context_manager_releases_on_exception(self, pool, mock_lmstudio_sdk):
        """Context manager libère même en cas d'exception"""
        _, mock_model = mock_lmstudio_sdk
        mock_model.respond.side_effect = Exception("Generation error")

        with pytest.raises(Exception):
            with pool.session() as llm:
                llm.generate("Bad prompt")

        stats = pool.get_stats()
        assert stats.busy_count == 0


class TestDynamicLLMPoolConcurrency:
    """Tests de concurrence"""

    @pytest.fixture
    def mock_lmstudio_sdk(self):
        """Mock le SDK LM Studio"""
        with patch.dict('sys.modules', {'lmstudio': MagicMock()}):
            mock_model = MagicMock()
            mock_model.respond.return_value = MagicMock(content="Response")

            mock_client = MagicMock()
            mock_client.llm.load_new_instance.return_value = mock_model
            mock_client.llm.list_loaded.return_value = []

            with patch('lmstudio.Client', return_value=mock_client):
                yield mock_client, mock_model

    @pytest.fixture
    def pool(self, mock_lmstudio_sdk):
        """Pool de test"""
        from src.core.llm_pool import DynamicLLMPool
        pool = DynamicLLMPool(model_id="test-model", safety_limit=3)
        yield pool
        pool.shutdown()

    def test_concurrent_access_thread_safe(self, pool):
        """Accès concurrent est thread-safe"""
        results = []
        errors = []

        def worker(i):
            try:
                with pool.session() as llm:
                    time.sleep(0.05)
                    result = llm.generate(f"Prompt {i}")
                    results.append(result)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert len(errors) == 0
        assert len(results) == 10

    def test_queue_releases_waiting_threads(self, pool):
        """La queue libère les threads en attente"""
        pool.safety_limit = 2  # Limiter à 2 instances

        h1 = pool.acquire()
        h2 = pool.acquire()
        assert pool.instance_count == 2

        result = []

        def waiting_thread():
            h3 = pool.acquire(timeout=5)
            result.append(h3)

        t = threading.Thread(target=waiting_thread)
        t.start()
        time.sleep(0.1)

        pool.release(h1)
        t.join(timeout=2)

        assert len(result) == 1
        pool.release(h2)
        pool.release(result[0])


class TestDynamicLLMPoolFallback:
    """Tests de fallback OpenAI-compatible"""

    def test_fallback_to_openai_api_when_sdk_unavailable(self):
        """Fallback vers API OpenAI si SDK non disponible"""
        import sys

        # Sauvegarder et supprimer lmstudio si présent
        lmstudio_backup = sys.modules.pop('lmstudio', None)

        try:
            # Forcer ImportError pour lmstudio
            with patch.dict('sys.modules', {'lmstudio': None}):
                # Recharger le module pour forcer la détection
                from importlib import reload
                import src.core.llm_pool as pool_module
                reload(pool_module)

                pool = pool_module.DynamicLLMPool(model_id="test-model")
                assert pool._backend == "openai_compatible"
                pool.shutdown()
        finally:
            if lmstudio_backup:
                sys.modules['lmstudio'] = lmstudio_backup


class TestDynamicLLMPoolShutdown:
    """Tests de shutdown"""

    @pytest.fixture
    def mock_lmstudio_sdk(self):
        """Mock le SDK LM Studio"""
        with patch.dict('sys.modules', {'lmstudio': MagicMock()}):
            mock_model = MagicMock()
            mock_model.respond.return_value = MagicMock(content="Response")
            mock_model.unload = MagicMock()

            mock_client = MagicMock()
            mock_client.llm.load_new_instance.return_value = mock_model
            mock_client.llm.list_loaded.return_value = []

            with patch('lmstudio.Client', return_value=mock_client):
                yield mock_client, mock_model

    def test_shutdown_unloads_all_instances(self, mock_lmstudio_sdk):
        """shutdown() décharge toutes les instances"""
        _, mock_model = mock_lmstudio_sdk

        from src.core.llm_pool import DynamicLLMPool
        pool = DynamicLLMPool(model_id="test-model", safety_limit=5)

        h1 = pool.acquire()
        h2 = pool.acquire()
        pool.release(h1)
        pool.release(h2)

        assert pool.instance_count == 2

        pool.shutdown()

        assert mock_model.unload.call_count == 2
        assert pool.instance_count == 0


class TestDynamicLLMPoolSingleton:
    """Tests du singleton global"""

    @pytest.fixture
    def mock_lmstudio_sdk(self):
        """Mock le SDK LM Studio"""
        with patch.dict('sys.modules', {'lmstudio': MagicMock()}):
            mock_model = MagicMock()
            mock_model.respond.return_value = MagicMock(content="Response")

            mock_client = MagicMock()
            mock_client.llm.load_new_instance.return_value = mock_model
            mock_client.llm.list_loaded.return_value = []

            with patch('lmstudio.Client', return_value=mock_client):
                yield mock_client, mock_model

    def test_get_llm_pool_returns_singleton(self, mock_lmstudio_sdk):
        """get_llm_pool() retourne toujours la même instance"""
        from src.core import llm_pool
        llm_pool.reset_global_pool()

        with patch.object(llm_pool, 'config') as mock_config:
            mock_config.LM_STUDIO_MODEL = "test-model"
            mock_config.LLM_POOL_SAFETY_LIMIT = 20
            mock_config.LLM_POOL_TTL = 7200
            mock_config.LLM_POOL_ACQUIRE_TIMEOUT = 60
            mock_config.LLM_POOL_VRAM_COOLDOWN = 300

            pool1 = llm_pool.get_llm_pool()
            pool2 = llm_pool.get_llm_pool()

            assert pool1 is pool2

            llm_pool.reset_global_pool()


class TestLLMHandle:
    """Tests du LLMHandle"""

    @pytest.fixture
    def mock_lmstudio_sdk(self):
        """Mock le SDK LM Studio"""
        with patch.dict('sys.modules', {'lmstudio': MagicMock()}):
            mock_model = MagicMock()
            mock_model.respond.return_value = MagicMock(content="Handle response")

            mock_client = MagicMock()
            mock_client.llm.load_new_instance.return_value = mock_model
            mock_client.llm.list_loaded.return_value = []

            with patch('lmstudio.Client', return_value=mock_client):
                yield mock_client, mock_model

    @pytest.fixture
    def pool(self, mock_lmstudio_sdk):
        """Pool de test"""
        from src.core.llm_pool import DynamicLLMPool
        pool = DynamicLLMPool(model_id="test-model", safety_limit=5)
        yield pool
        pool.shutdown()

    def test_handle_generate_calls_sdk(self, pool, mock_lmstudio_sdk):
        """LLMHandle.generate() appelle le SDK"""
        _, mock_model = mock_lmstudio_sdk

        with pool.session() as handle:
            result = handle.generate("Test prompt", system_prompt="Be helpful")

        assert result == "Handle response"
        mock_model.respond.assert_called_once()

    def test_handle_generate_with_kwargs(self, pool, mock_lmstudio_sdk):
        """LLMHandle.generate() passe les kwargs"""
        _, mock_model = mock_lmstudio_sdk

        with pool.session() as handle:
            handle.generate("Test", temperature=0.7, max_tokens=100)

        mock_model.respond.assert_called()


class TestPoolStats:
    """Tests des statistiques"""

    @pytest.fixture
    def mock_lmstudio_sdk(self):
        """Mock le SDK LM Studio"""
        with patch.dict('sys.modules', {'lmstudio': MagicMock()}):
            mock_model = MagicMock()
            mock_model.respond.return_value = MagicMock(content="Response")

            mock_client = MagicMock()
            mock_client.llm.load_new_instance.return_value = mock_model
            mock_client.llm.list_loaded.return_value = []

            with patch('lmstudio.Client', return_value=mock_client):
                yield mock_client, mock_model

    @pytest.fixture
    def pool(self, mock_lmstudio_sdk):
        """Pool de test"""
        from src.core.llm_pool import DynamicLLMPool
        pool = DynamicLLMPool(model_id="test-model", safety_limit=5)
        yield pool
        pool.shutdown()

    def test_stats_tracks_total_requests(self, pool):
        """Les stats comptent toutes les requêtes"""
        pool.generate("Request 1")
        pool.generate("Request 2")
        pool.generate("Request 3")

        stats = pool.get_stats()
        assert stats.total_requests == 3

    def test_stats_tracks_queue_length(self, pool):
        """Les stats montrent la longueur de queue"""
        stats = pool.get_stats()
        assert stats.queue_length == 0


# Tests d'intégration (skip si SDK non installé)
@pytest.mark.integration
class TestDynamicLLMPoolIntegration:
    """Tests d'intégration avec LM Studio réel"""

    @pytest.fixture
    def check_lmstudio(self):
        """Vérifie si LM Studio SDK est disponible"""
        try:
            import lmstudio
            return True
        except ImportError:
            pytest.skip("LM Studio SDK not installed")

    def test_real_pool_creation(self, check_lmstudio):
        """Test création pool avec LM Studio réel"""
        from src.core.llm_pool import DynamicLLMPool
        from config.config import config

        pool = DynamicLLMPool(
            model_id=config.LM_STUDIO_MODEL,
            safety_limit=2
        )

        try:
            with pool.session() as llm:
                result = llm.generate("Say hello in French")
                assert result is not None
                assert len(result) > 0
        finally:
            pool.shutdown()
