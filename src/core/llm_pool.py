"""Dynamic LLM Pool - Crash-Test Proof Auto-Scaling.

Pool LLM qui découvre empiriquement sa limite VRAM:
- Essaie de créer des instances jusqu'à toucher le mur physique
- Active un flag VRAM saturée avec cooldown 5 min
- Fallback gracieux en file d'attente

Usage:
    from src.core.llm_pool import DynamicLLMPool, get_llm_pool

    # Option 1: Pool explicite
    pool = DynamicLLMPool(model_id="openai-gpt-oss-20b")
    with pool.session() as llm:
        result = llm.generate("Hello world")

    # Option 2: Singleton global
    pool = get_llm_pool()
    result = pool.generate("Hello world")

    # Vérifier état VRAM
    stats = pool.get_stats()
    print(f"Saturé: {stats.vram_saturated}, Cooldown: {stats.cooldown_remaining}s")
"""
from threading import RLock, Event
from queue import Queue, Empty
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any
from datetime import datetime
import logging
import uuid
import time
import os

logger = logging.getLogger(__name__)


# ============================================================================
# Constantes
# ============================================================================

# Mots-clés pour détecter erreurs VRAM dans les exceptions
VRAM_ERROR_KEYWORDS = [
    "memory", "vram", "out of", "allocation failed",
    "insufficient", "cuda", "gpu memory", "oom",
    "cannot allocate", "not enough", "failed to allocate"
]


# ============================================================================
# Types et DataClasses
# ============================================================================

class InstanceState(Enum):
    """État d'une instance du pool"""
    IDLE = "idle"
    BUSY = "busy"


@dataclass
class PooledInstance:
    """Instance LLM dans le pool"""
    id: str
    handle: Any  # LLM handle from SDK or LMStudioClient
    state: InstanceState
    created_at: datetime
    last_used: datetime
    request_count: int = 0


@dataclass
class PoolStats:
    """Statistiques du pool avec état VRAM"""
    total_instances: int
    idle_count: int
    busy_count: int
    queue_length: int
    total_requests: int
    vram_saturated: bool
    cooldown_remaining: int  # Secondes avant retry possible


# ============================================================================
# DynamicLLMPool - Crash-Test Proof
# ============================================================================

class DynamicLLMPool:
    """Pool LLM Crash-Test Proof avec auto-scaling.

    Philosophie: "Try, Fail, Queue"
    - Essaie de créer des instances jusqu'à toucher le mur VRAM
    - Active un flag avec cooldown 5 min après échec VRAM
    - Fallback en file d'attente si saturé

    Args:
        model_id: Identifiant du modèle LM Studio
        safety_limit: Limite sécurité absolue (évite crash OS, défaut: 20)
        ttl: Durée de vie des instances en secondes (défaut: 7200 = 2h)
        acquire_timeout: Timeout pour acquérir une instance (défaut: 60s)
        vram_cooldown: Cooldown après erreur VRAM (défaut: 300s = 5min)
    """

    # Cooldown par défaut après erreur VRAM (5 minutes)
    DEFAULT_VRAM_COOLDOWN_SEC = 300

    def __init__(
        self,
        model_id: str,
        safety_limit: int = 20,
        ttl: int = 7200,
        acquire_timeout: int = 60,
        vram_cooldown: int = None
    ):
        self.model_id = model_id
        self.safety_limit = safety_limit
        self.ttl = ttl
        self.acquire_timeout = acquire_timeout
        self.vram_cooldown = vram_cooldown or self.DEFAULT_VRAM_COOLDOWN_SEC

        self._lock = RLock()
        self._instances: Dict[str, PooledInstance] = {}
        self._wait_queue: Queue[Event] = Queue()
        self._total_requests = 0

        # État VRAM - Crash Test Proof
        self._vram_saturated = False
        self._vram_retry_timer = 0.0

        # Backend: SDK natif ou OpenAI-compatible
        self._client = None
        self._sdk_module = None  # Sera défini par _detect_backend()
        self._backend = self._detect_backend()

        # Sync avec instances existantes dans LM Studio
        self._sync_with_lm_studio()

        logger.info(
            f"DynamicLLMPool Crash-Test Proof initialisé: "
            f"model={model_id}, safety_limit={safety_limit}, "
            f"backend={self._backend}, vram_cooldown={self.vram_cooldown}s"
        )

    def _sync_with_lm_studio(self) -> None:
        """Synchronise avec les instances déjà chargées dans LM Studio.

        Stratégie: Ne PAS décharger les instances d'autres processus.
        On log seulement leur présence. Chaque processus gère ses propres
        instances (identifiées par PID dans le nom).
        """
        if self._backend != "sdk_native":
            return

        try:
            if self._client is None:
                self._client = self._sdk_module.Client(api_host="localhost:1234")

            loaded = self._client.llm.list_loaded()

            if not loaded:
                return

            my_pid = os.getpid()
            my_prefix = f"pool_{my_pid}_"

            other_instances = []
            for llm_handle in loaded:
                instance_id = llm_handle.identifier

                if instance_id.startswith(my_prefix):
                    # Instance de CE processus (redémarrage?) - adopter
                    instance = PooledInstance(
                        id=instance_id,
                        handle=llm_handle,
                        state=InstanceState.IDLE,
                        created_at=datetime.now(),
                        last_used=datetime.now()
                    )
                    self._instances[instance_id] = instance
                    logger.info(f"Instance récupérée (même PID): {instance_id}")
                elif instance_id.startswith("pool_"):
                    # Instance d'un AUTRE processus - ne pas toucher
                    other_instances.append(instance_id)
                # else: instance non-pool, ignorée

            if other_instances:
                logger.info(
                    f"LM Studio: {len(other_instances)} instance(s) d'autres processus "
                    f"(non touchées): {other_instances[:3]}..."
                )

        except Exception as e:
            logger.warning(f"Sync LM Studio échoué (non bloquant): {e}")

    def _detect_backend(self) -> str:
        """Détecte le backend disponible (SDK natif ou OpenAI-compatible)."""
        try:
            import lmstudio
            self._sdk_module = lmstudio
            logger.debug("SDK lmstudio détecté")
            return "sdk_native"
        except ImportError:
            logger.info("SDK lmstudio non disponible, fallback OpenAI-compatible")
            return "openai_compatible"

    def _is_vram_error(self, error: Exception) -> bool:
        """Détecte si l'erreur est liée à la VRAM/mémoire.

        Args:
            error: Exception à analyser

        Returns:
            True si c'est une erreur de mémoire
        """
        error_str = str(error).lower()
        return any(kw in error_str for kw in VRAM_ERROR_KEYWORDS)

    def _can_try_creation(self) -> bool:
        """Vérifie si on peut tenter de créer une instance.

        Returns:
            True si création autorisée
        """
        current_time = time.time()

        # Limite de sécurité absolue (évite crash OS)
        if len(self._instances) >= self.safety_limit:
            logger.warning(f"Safety limit atteint ({self.safety_limit} instances)")
            return False

        # Si pas saturé, on peut essayer
        if not self._vram_saturated:
            return True

        # Si saturé mais cooldown passé, on peut réessayer
        if current_time > self._vram_retry_timer:
            logger.info("Cooldown VRAM terminé, nouvelle tentative autorisée")
            return True

        # Encore en cooldown
        remaining = int(self._vram_retry_timer - current_time)
        logger.debug(f"VRAM saturée, cooldown restant: {remaining}s")
        return False

    def _create_instance(self) -> Optional[PooledInstance]:
        """Tente de créer une nouvelle instance LLM (CRASH TEST).

        Cette méthode essaie vraiment de créer une instance pour
        découvrir empiriquement la limite VRAM de la machine.

        Returns:
            PooledInstance si succès, None si échec VRAM

        Raises:
            Exception: Pour les erreurs non liées à la VRAM
        """
        # Inclure PID pour identifier le processus propriétaire
        instance_id = f"pool_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        logger.info(
            f"CRASH TEST: Tentative création instance {instance_id} "
            f"(actuel: {len(self._instances)} instances)"
        )

        try:
            if self._backend == "sdk_native":
                # SDK LM Studio natif
                if self._client is None:
                    self._client = self._sdk_module.Client(api_host="localhost:1234")
                    logger.debug("Client LM Studio SDK initialisé")

                handle = self._client.llm.load_new_instance(
                    self.model_id,
                    instance_id,
                    ttl=self.ttl
                )
                logger.info(f"✓ Instance SDK créée: {instance_id}")

            else:
                # Fallback OpenAI-compatible (pas de vraie instance parallèle)
                from src.core.llm_client import LMStudioClient
                handle = LMStudioClient()
                logger.info(f"✓ Instance OpenAI-compatible créée: {instance_id}")

            instance = PooledInstance(
                id=instance_id,
                handle=handle,
                state=InstanceState.IDLE,
                created_at=datetime.now(),
                last_used=datetime.now()
            )

            return instance

        except Exception as e:
            if self._is_vram_error(e):
                # MUR VRAM ATTEINT - comportement attendu du Crash Test
                logger.error(
                    f"MUR VRAM ATTEINT après {len(self._instances)} instances: {e}"
                )
                return None  # Signal pour activer _vram_saturated

            else:
                # Erreur technique (réseau, modèle introuvable, etc.)
                logger.error(f"Erreur technique création instance: {e}")
                raise  # Propager les erreurs non-VRAM

    def acquire(self, timeout: Optional[int] = None) -> 'LLMHandle':
        """Acquiert une instance LLM (Crash-Test Proof).

        1. Cherche une instance idle
        2. Si VRAM saturée + cooldown actif → queue directe
        3. Sinon, tente création (CRASH TEST)
        4. Si échec VRAM → active flag + queue

        Args:
            timeout: Timeout en secondes (défaut: acquire_timeout)

        Returns:
            LLMHandle vers l'instance

        Raises:
            TimeoutError: Si aucune instance disponible dans le timeout
        """
        timeout = timeout if timeout is not None else self.acquire_timeout

        with self._lock:
            self._total_requests += 1

            # 1. Priorité absolue: Réutiliser instance IDLE
            for inst in self._instances.values():
                if inst.state == InstanceState.IDLE:
                    inst.state = InstanceState.BUSY
                    inst.last_used = datetime.now()
                    inst.request_count += 1
                    logger.debug(f"Réutilisation instance idle: {inst.id}")
                    return LLMHandle(inst, self)

            # 2. Tenter création si autorisé (CRASH TEST)
            if self._can_try_creation():
                try:
                    new_instance = self._create_instance()

                    if new_instance:
                        # SUCCÈS: La machine peut encore supporter plus!
                        # Reset flag VRAM (peut-être de la RAM libérée ailleurs)
                        self._vram_saturated = False
                        new_instance.state = InstanceState.BUSY
                        new_instance.request_count = 1
                        self._instances[new_instance.id] = new_instance
                        logger.info(
                            f"Pool étendu à {len(self._instances)} instances"
                        )
                        return LLMHandle(new_instance, self)

                    else:
                        # ÉCHEC VRAM: On a touché le mur physique
                        self._vram_saturated = True
                        self._vram_retry_timer = time.time() + self.vram_cooldown
                        logger.warning(
                            f"VRAM saturée à {len(self._instances)} instances. "
                            f"Mode Queue exclusif pour {self.vram_cooldown}s"
                        )

                except Exception:
                    # Erreur non-VRAM → propager
                    raise

        # 3. Queue sur instance existante
        cooldown_remaining = max(0, int(self._vram_retry_timer - time.time()))
        logger.info(
            f"Mise en queue (instances={len(self._instances)}, "
            f"vram_saturated={self._vram_saturated}, "
            f"cooldown={cooldown_remaining}s, timeout={timeout}s)"
        )

        wait_event = Event()
        self._wait_queue.put(wait_event)

        if wait_event.wait(timeout=timeout):
            # Une instance s'est libérée
            return self.acquire(timeout=1)  # Retry rapide
        else:
            raise TimeoutError(
                f"Timeout {timeout}s - aucune instance disponible "
                f"(pool: {len(self._instances)}, vram_saturated: {self._vram_saturated})"
            )

    def release(self, handle: 'LLMHandle') -> None:
        """Libère une instance.

        Args:
            handle: Le handle à libérer
        """
        with self._lock:
            inst = self._instances.get(handle._instance.id)
            if inst:
                inst.state = InstanceState.IDLE
                inst.last_used = datetime.now()
                logger.debug(f"Instance libérée: {inst.id}")

                # Notifier thread en attente
                try:
                    event = self._wait_queue.get_nowait()
                    event.set()
                except Empty:
                    pass

    def generate(self, prompt: str, **kwargs) -> str:
        """Génère du texte avec acquire/release automatique.

        Args:
            prompt: Le prompt à envoyer
            **kwargs: Arguments supplémentaires (system_prompt, temperature, etc.)

        Returns:
            Texte généré
        """
        handle = self.acquire()
        try:
            return handle.generate(prompt, **kwargs)
        finally:
            self.release(handle)

    def session(self) -> 'LLMHandle':
        """Acquiert une instance pour utilisation en context manager.

        Usage:
            with pool.session() as llm:
                result = llm.generate("Hello")

        Returns:
            LLMHandle (context manager)
        """
        return self.acquire()

    def is_vram_saturated(self) -> bool:
        """Retourne l'état de saturation VRAM.

        Returns:
            True si VRAM saturée (mur atteint)
        """
        return self._vram_saturated

    def get_stats(self) -> PoolStats:
        """Retourne les statistiques du pool avec état VRAM.

        Returns:
            PoolStats avec compteurs et état VRAM
        """
        with self._lock:
            idle = sum(
                1 for i in self._instances.values()
                if i.state == InstanceState.IDLE
            )
            busy = sum(
                1 for i in self._instances.values()
                if i.state == InstanceState.BUSY
            )
            cooldown = max(0, int(self._vram_retry_timer - time.time()))

            return PoolStats(
                total_instances=len(self._instances),
                idle_count=idle,
                busy_count=busy,
                queue_length=self._wait_queue.qsize(),
                total_requests=self._total_requests,
                vram_saturated=self._vram_saturated,
                cooldown_remaining=cooldown
            )

    @property
    def instance_count(self) -> int:
        """Nombre d'instances dans le pool."""
        return len(self._instances)

    def shutdown(self) -> None:
        """Ferme le pool et décharge toutes les instances."""
        with self._lock:
            for inst in self._instances.values():
                try:
                    if hasattr(inst.handle, 'unload'):
                        inst.handle.unload()
                        logger.debug(f"Instance déchargée: {inst.id}")
                except Exception as e:
                    logger.warning(f"Erreur déchargement {inst.id}: {e}")

            count = len(self._instances)
            self._instances.clear()
            self._vram_saturated = False
            self._vram_retry_timer = 0.0
            logger.info(f"Pool LLM fermé ({count} instances déchargées)")


# ============================================================================
# LLMHandle
# ============================================================================

class LLMHandle:
    """Handle vers une instance du pool.

    Utilisable comme context manager pour auto-release.

    Usage:
        with pool.session() as handle:
            result = handle.generate("Hello")
    """

    def __init__(self, instance: PooledInstance, pool: DynamicLLMPool):
        self._instance = instance
        self._pool = pool

    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        temperature: float = None,
        max_tokens: int = None,
        **kwargs
    ) -> str:
        """Génère du texte.

        Args:
            prompt: Prompt utilisateur
            system_prompt: Prompt système (optionnel)
            temperature: Température de génération
            max_tokens: Limite de tokens
            **kwargs: Arguments supplémentaires

        Returns:
            Texte généré
        """
        handle = self._instance.handle

        if hasattr(handle, 'respond'):
            # SDK natif LM Studio
            messages = {"messages": []}
            if system_prompt:
                messages["messages"].append({
                    "role": "system",
                    "content": system_prompt
                })
            messages["messages"].append({
                "role": "user",
                "content": prompt
            })

            config = {}
            if temperature is not None:
                config["temperature"] = temperature
            if max_tokens is not None:
                config["maxPredictedTokens"] = max_tokens

            response = handle.respond(
                messages,
                config=config if config else None
            )

            # Extraire contenu de la réponse
            if hasattr(response, 'content'):
                return response.content
            elif hasattr(response, 'text'):
                return response.text
            else:
                return str(response)

        else:
            # OpenAI-compatible (LMStudioClient)
            return handle.generate(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs
            )

    def __enter__(self) -> 'LLMHandle':
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._pool.release(self)


# ============================================================================
# Singleton Global
# ============================================================================

_global_pool: Optional[DynamicLLMPool] = None


def get_llm_pool(
    model_id: str = None,
    safety_limit: int = None,
    **kwargs
) -> DynamicLLMPool:
    """Obtient le pool LLM global (singleton).

    Args:
        model_id: ID du modèle (utilise config par défaut)
        safety_limit: Limite sécurité (utilise config par défaut)
        **kwargs: Arguments supplémentaires pour DynamicLLMPool

    Returns:
        Instance singleton du DynamicLLMPool
    """
    global _global_pool

    if _global_pool is None:
        from config.config import config

        model_id = model_id or config.LM_STUDIO_MODEL
        safety_limit = safety_limit or getattr(config, 'LLM_POOL_SAFETY_LIMIT', 20)
        ttl = getattr(config, 'LLM_POOL_TTL', 7200)
        acquire_timeout = getattr(config, 'LLM_POOL_ACQUIRE_TIMEOUT', 120)
        vram_cooldown = getattr(config, 'LLM_POOL_VRAM_COOLDOWN', 300)

        _global_pool = DynamicLLMPool(
            model_id=model_id,
            safety_limit=safety_limit,
            ttl=ttl,
            acquire_timeout=acquire_timeout,
            vram_cooldown=vram_cooldown,
            **kwargs
        )
        logger.info(f"Pool global créé: {model_id}")

    return _global_pool


def reset_global_pool() -> None:
    """Reset le pool global (utile pour les tests)."""
    global _global_pool
    if _global_pool is not None:
        _global_pool.shutdown()
        _global_pool = None
        logger.info("Pool global reset")
