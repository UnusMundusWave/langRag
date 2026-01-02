"""Client API LM Studio (compatible OpenAI)"""
from openai import OpenAI
from typing import Optional, List, Dict, Generator
import logging
import sys
import json
import httpx
import re
from pathlib import Path
from datetime import datetime


# ============================================================================
# Nettoyage Protocole Harmony (GPT-OSS)
# ============================================================================
# Le modèle GPT-OSS utilise le format "Harmony" avec des canaux séparés:
# - <|channel|>analysis: Raisonnement interne (Chain-of-Thought) - À SUPPRIMER
# - <|channel|>final: Réponse destinée à l'utilisateur - À CONSERVER
# Référence: https://github.com/openai/harmony

# Pattern pour détecter et supprimer les blocs analysis
HARMONY_ANALYSIS_PATTERN = r"<\|?channel\|?>?\s*analysis\s*<\|?message\|?>?.*?<\|?end\|?>?"

# Pattern pour extraire le contenu du canal final
HARMONY_FINAL_PATTERN = r"<\|?channel\|?>?\s*final\s*<\|?message\|?>?(.*)"

# Patterns pour nettoyer les balises résiduelles
HARMONY_TAG_PATTERNS = [
    r"<\|?channel\|?>?\s*\w+\s*",  # <|channel|>xxx
    r"<\|?message\|?>?",           # <|message|>
    r"<\|?end\|?>?",               # <|end|>
    r"<\|?start\|?>?",             # <|start|>
]


def clean_harmony_output(raw_text: str) -> str:
    """Nettoie les artefacts du protocole Harmony (GPT-OSS).

    Le modèle GPT-OSS génère du texte avec des canaux séparés:
    - Canal 'analysis': Raisonnement interne en anglais (Chain-of-Thought)
    - Canal 'final': Réponse destinée à l'utilisateur

    Cette fonction supprime le canal 'analysis' et extrait uniquement
    le contenu du canal 'final' pour obtenir une sortie propre.

    Args:
        raw_text: Texte brut généré par le LLM

    Returns:
        Texte nettoyé sans artefacts Harmony
    """
    if not raw_text:
        return raw_text

    # 1. Supprimer tous les blocs analysis (raisonnement interne)
    cleaned = re.sub(
        HARMONY_ANALYSIS_PATTERN,
        "",
        raw_text,
        flags=re.DOTALL | re.IGNORECASE
    )

    # 2. Extraire le contenu du canal final si présent
    match = re.search(HARMONY_FINAL_PATTERN, cleaned, flags=re.DOTALL | re.IGNORECASE)
    if match:
        cleaned = match.group(1)

    # 3. Nettoyer les balises résiduelles
    for pattern in HARMONY_TAG_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    # 4. Nettoyer les espaces multiples et lignes vides
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)  # Max 2 sauts de ligne
    cleaned = re.sub(r'[ \t]+', ' ', cleaned)     # Espaces multiples -> simple

    return cleaned.strip()

# Ajout du chemin parent pour imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.config import config
from src.core.interfaces import LLMProvider

logger = logging.getLogger(__name__)


class LMStudioClient(LLMProvider):
    """Client pour LM Studio local (API OpenAI-compatible)

    LM Studio gère automatiquement:
    - Offload GPU Radeon 8060S (via interface LM Studio)
    - Gestion mémoire unifiée (64-128GB RAM)
    - Context window du modèle

    Pas de gestion CUDA/ROCm côté Python, juste API REST.

    Référence: https://lmstudio.ai/docs/api
    """

    def __init__(self, verbose: bool = False, log_prompts_dir: Optional[Path] = None):
        """Initialiser client OpenAI pointant vers LM Studio

        Args:
            verbose: Si True, log détaillé de chaque prompt + stats
            log_prompts_dir: Répertoire pour sauvegarder les prompts (optionnel)

        Note:
            - base_url = localhost:1234 (serveur LM Studio)
            - api_key = "not-needed" (pas d'auth en local)
        """
        logger.info(f"Initialisation LM Studio client...")
        logger.info(f"  API URL: {config.LM_STUDIO_API_URL}")
        logger.info(f"  Modèle: {config.LM_STUDIO_MODEL}")

        # Configurer timeout explicite pour modèles lents (GPT-OSS 20B)
        # timeout_seconds = temps total max pour une requête
        # Le timeout par défaut d'OpenAI est 10min mais les retries internes peuvent raccourcir
        timeout_seconds = config.LM_STUDIO_TIMEOUT
        custom_timeout = httpx.Timeout(
            connect=30.0,           # Connexion au serveur
            read=timeout_seconds,   # Lecture réponse (le plus long pour LLM)
            write=30.0,             # Envoi requête
            pool=30.0               # Attente pool connexion
        )

        self.client = OpenAI(
            base_url=config.LM_STUDIO_API_URL,
            api_key="not-needed",  # LM Studio local sans auth
            timeout=custom_timeout,
            max_retries=0  # Désactiver retries auto (on gère manuellement si besoin)
        )
        self.model = config.LM_STUDIO_MODEL

        # Mode verbose et logging
        self.verbose = verbose
        self.log_prompts_dir = log_prompts_dir or (Path(config.DATA_DIR) / "logs" / "prompts")

        # Statistiques tracking
        self.stats = {
            "prompt_count": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "prompts": []  # Historique des prompts
        }

        if verbose:
            logger.info(f"  Mode VERBOSE activé")
            logger.info(f"  Prompts sauvegardés dans: {self.log_prompts_dir}")
            self.log_prompts_dir.mkdir(parents=True, exist_ok=True)

        # Récupérer capacités du modèle au démarrage
        self.model_info = self._get_model_info()

        # Override manuel si configuré (config > 0), sinon auto-détection
        if config.LM_STUDIO_CONTEXT_WINDOW > 0:
            self._context_window = config.LM_STUDIO_CONTEXT_WINDOW
            logger.info(f"  Context window: {self._context_window} tokens (MANUEL via config)")
        else:
            self._context_window = self.model_info.get("context_window", 8192)
            logger.info(f"  Context window: {self._context_window} tokens (auto-détecté)")

        if config.LM_STUDIO_MAX_OUTPUT_TOKENS > 0:
            self.max_output_tokens = config.LM_STUDIO_MAX_OUTPUT_TOKENS
            logger.info(f"  Max output: {self.max_output_tokens} tokens (MANUEL via config)")
        else:
            self.max_output_tokens = self.model_info.get("max_output_tokens", 2048)
            logger.info(f"  Max output: {self.max_output_tokens} tokens (auto-détecté)")

        logger.info(f"✓ Client LM Studio initialisé")

    def _get_model_info(self) -> Dict:
        """Récupérer infos du modèle chargé dans LM Studio

        Tente de récupérer:
        - context_window (taille fenêtre contexte)
        - max_output_tokens (longueur max génération)

        Returns:
            Dict avec infos modèle (valeurs par défaut si API non supportée)
        """
        try:
            # Appel API /v1/models pour lister modèles chargés
            models_response = self.client.models.list()

            if models_response.data:
                # Chercher le modèle configuré dans la liste
                model_data = None
                configured_model = config.LM_STUDIO_MODEL.lower()

                for m in models_response.data:
                    if m.id.lower() == configured_model:
                        model_data = m
                        break

                # Fallback au premier modèle si non trouvé
                if model_data is None:
                    model_data = models_response.data[0]
                    logger.warning(f"Modèle configuré '{config.LM_STUDIO_MODEL}' non trouvé, utilisation de: {model_data.id}")

                logger.info(f"Détection modèle: {model_data.id}")

                # Tenter extraction depuis metadata (si LM Studio expose ces infos)
                # Format varie selon version LM Studio, donc valeurs par défaut robustes
                info = {
                    "id": getattr(model_data, 'id', 'unknown'),
                    "context_window": 8192,  # Défaut conservateur
                    "max_output_tokens": 2048  # Défaut conservateur
                }

                # Tentative détection selon nom du modèle (heuristique)
                model_id = info["id"].lower()

                if "llama-3" in model_id or "llama3" in model_id:
                    if "70b" in model_id or "405b" in model_id:
                        info["context_window"] = 128000  # Llama 3 large: 128k
                        info["max_output_tokens"] = 4096
                    else:
                        info["context_window"] = 8192  # Llama 3 8B: 8k (version standard)
                        info["max_output_tokens"] = 2048

                elif "mistral" in model_id:
                    info["context_window"] = 32000  # Mistral: généralement 32k
                    info["max_output_tokens"] = 4096

                elif "qwen" in model_id:
                    info["context_window"] = 32768  # Qwen2.5: 32k
                    info["max_output_tokens"] = 4096

                elif "gpt-oss" in model_id or "gptoss" in model_id:
                    # GPT-OSS modèles (souvent 20B avec long context)
                    if "20b" in model_id:
                        info["context_window"] = 131072  # GPT-OSS 20B: 128k-131k
                        info["max_output_tokens"] = 8192
                    else:
                        info["context_window"] = 32768  # Défaut GPT-OSS
                        info["max_output_tokens"] = 4096

                elif "gemma" in model_id:
                    info["context_window"] = 8192  # Gemma: 8k
                    info["max_output_tokens"] = 2048

                elif "phi" in model_id:
                    info["context_window"] = 16384  # Phi-3: 16k
                    info["max_output_tokens"] = 4096

                elif "nemotron" in model_id:
                    # NVIDIA Nemotron models (optimized for structured tasks)
                    if "nano" in model_id:
                        info["context_window"] = 4096  # Nemotron-3-nano: 4k (fast inference)
                        info["max_output_tokens"] = 1024
                    else:
                        info["context_window"] = 8192  # Other Nemotron variants
                        info["max_output_tokens"] = 2048

                logger.info(f"Détection modèle: {info['id']}")
                logger.info(f"  Context détecté: {info['context_window']:,} tokens")
                return info
            else:
                logger.warning("Aucun modèle détecté via API, utilisation valeurs par défaut")
                return {"context_window": 8192, "max_output_tokens": 2048}

        except Exception as e:
            logger.warning(f"Impossible récupérer infos modèle: {e}, utilisation valeurs par défaut")
            return {"context_window": 8192, "max_output_tokens": 2048}

    @property
    def model_name(self) -> str:
        """Nom du modèle actif (requis par interface LLMProvider)."""
        return self.model

    @property
    def context_window(self) -> int:
        """Taille de la fenêtre de contexte en tokens (requis par interface LLMProvider)."""
        return self._context_window

    def calculate_available_context(
        self,
        system_prompt: str = "",
        user_prompt: str = "",
        reserve_output: int = None
    ) -> int:
        """Calculer espace contexte disponible pour documents

        Args:
            system_prompt: Prompt système
            user_prompt: Prompt utilisateur (sans documents)
            reserve_output: Tokens réservés pour output (défaut: self.max_output_tokens)

        Returns:
            Nombre de tokens disponibles pour documents/contexte
        """
        reserve_output = reserve_output or self.max_output_tokens

        # Estimation tokens (rough: 1 token ≈ 4 caractères en anglais, 2-3 en français)
        # Utiliser approximation conservative: 1 token = 3 caractères
        system_tokens = len(system_prompt) // 3
        user_tokens = len(user_prompt) // 3

        # Espace disponible = context_window - (prompts + output réservé + marge sécurité)
        safety_margin = 200  # Marge pour structure JSON, etc.
        available = self.context_window - system_tokens - user_tokens - reserve_output - safety_margin

        logger.debug(f"Contexte disponible: {available} tokens (total: {self.context_window}, prompts: {system_tokens + user_tokens}, output: {reserve_output})")

        return max(0, available)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = None,
        max_tokens: int = None,
        stream: bool = False
    ) -> str:
        """Génération texte

        Args:
            prompt: Prompt utilisateur (avec contexte RAG)
            system_prompt: Prompt système (optionnel, ex: profil métier)
            temperature: Créativité (défaut: config.GENERATION_TEMPERATURE)
            max_tokens: Longueur max (défaut: config.GENERATION_MAX_TOKENS)
            stream: Streaming réponse (défaut: False)

        Returns:
            Texte généré

        Raises:
            RuntimeError: Si LM Studio inaccessible
        """
        temperature = temperature if temperature is not None else config.GENERATION_TEMPERATURE
        # Utiliser max_output_tokens du modèle détecté si non spécifié (optimisation automatique)
        max_tokens = max_tokens or self.max_output_tokens

        # Ajouter instruction de langue au system_prompt
        lang_instruction = config.LANGUAGE_INSTRUCTION
        if system_prompt:
            system_prompt = f"{lang_instruction}\n\n{system_prompt}"
        else:
            system_prompt = lang_instruction

        # Incrémenter compteur de prompts
        self.stats["prompt_count"] += 1
        prompt_id = self.stats["prompt_count"]

        # Estimer tokens input
        system_tokens = len(system_prompt) // 3 if system_prompt else 0
        user_tokens = len(prompt) // 3
        input_tokens = system_tokens + user_tokens
        self.stats["total_input_tokens"] += input_tokens

        # Verbose logging
        if self.verbose:
            logger.info(f"\n{'='*80}")
            logger.info(f"PROMPT #{prompt_id}")
            logger.info(f"{'='*80}")
            logger.info(f"Temperature: {temperature}")
            logger.info(f"Max tokens: {max_tokens}")
            logger.info(f"Input tokens estimés: {input_tokens:,} ({system_tokens:,} system + {user_tokens:,} user)")
            logger.info(f"\n--- SYSTEM PROMPT ({len(system_prompt or '')} chars) ---")
            logger.info(system_prompt or "(None)")
            logger.info(f"\n--- USER PROMPT ({len(prompt)} chars) ---")
            logger.info(prompt[:2000] + ("..." if len(prompt) > 2000 else ""))
            logger.info(f"{'='*80}\n")

        # Construction messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        logger.debug(f"Génération (temp={temperature}, max_tokens={max_tokens})...")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream
            )

            if stream:
                # Pour streaming futur (Phase 2)
                return response
            else:
                generated_text = response.choices[0].message.content

                # Nettoyage protocole Harmony (GPT-OSS)
                # Supprime les canaux 'analysis' et extrait le canal 'final'
                raw_length = len(generated_text) if generated_text else 0
                generated_text = clean_harmony_output(generated_text)
                cleaned_length = len(generated_text) if generated_text else 0

                if raw_length != cleaned_length:
                    logger.debug(
                        f"Harmony nettoyé: {raw_length} -> {cleaned_length} chars "
                        f"(-{raw_length - cleaned_length} chars d'artefacts)"
                    )

                output_tokens = len(generated_text) // 3
                self.stats["total_output_tokens"] += output_tokens

                # Sauvegarder prompt info
                prompt_info = {
                    "id": prompt_id,
                    "timestamp": datetime.now().isoformat(),
                    "system_prompt": system_prompt,
                    "user_prompt": prompt,
                    "response": generated_text,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }
                self.stats["prompts"].append(prompt_info)

                # Sauvegarder dans fichier si verbose
                if self.verbose:
                    prompt_file = self.log_prompts_dir / f"prompt_{prompt_id:03d}.json"
                    with open(prompt_file, "w", encoding="utf-8") as f:
                        json.dump(prompt_info, f, ensure_ascii=False, indent=2)
                    logger.info(f"\n{'='*80}")
                    logger.info(f"RESPONSE #{prompt_id}")
                    logger.info(f"{'='*80}")
                    logger.info(f"Output tokens estimés: {output_tokens:,}")
                    logger.info(f"Output length: {len(generated_text)} chars")
                    logger.info(f"\n--- RESPONSE ---")
                    logger.info(generated_text[:1000] + ("..." if len(generated_text) > 1000 else ""))
                    logger.info(f"{'='*80}\n")
                    logger.info(f"✓ Prompt sauvegardé: {prompt_file}")

                logger.info(f"✓ Génération réussie ({len(generated_text)} caractères, ~{output_tokens:,} tokens)")
                return generated_text

        except Exception as e:
            error_msg = (
                f"Erreur LM Studio API: {e}\n"
                f"Vérifiez:\n"
                f"  1. LM Studio lancé\n"
                f"  2. Modèle chargé ({self.model})\n"
                f"  3. Serveur local actif (localhost:1234)\n"
                f"  4. Onglet 'Local Server' → Start Server"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024
    ):
        """Génération en streaming token par token.

        Permet d'afficher la réponse progressivement pendant la génération.

        Args:
            prompt: Prompt utilisateur
            system_prompt: Prompt système optionnel
            temperature: Température de génération (créativité)
            max_tokens: Limite de tokens générés

        Yields:
            str: Tokens au fur et à mesure de la génération

        Example:
            for token in llm.generate_stream("Explique le Soleil en Bélier"):
                print(token, end="", flush=True)
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        logger.info(f"[STREAM] Démarrage génération streaming...")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True  # STREAMING ACTIVÉ
            )

            total_tokens = 0
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    total_tokens += 1
                    yield token

            logger.info(f"[STREAM] Génération terminée (~{total_tokens} tokens)")

        except Exception as e:
            error_msg = f"Erreur streaming LM Studio: {e}"
            logger.error(error_msg)
            yield f"\n[Erreur: {e}]"

    def test_connection(self) -> bool:
        """Test connexion LM Studio

        Returns:
            True si LM Studio accessible, False sinon
        """
        logger.info("Test connexion LM Studio...")

        try:
            # Test génération simple
            response = self.generate(
                "Test",
                max_tokens=5
            )

            logger.info("✓ Connexion LM Studio OK")
            return True

        except Exception as e:
            logger.error(f"✗ LM Studio inaccessible: {e}")
            return False

    def get_available_models(self) -> List[str]:
        """Liste modèles disponibles (si API supporte)

        Returns:
            Liste noms modèles
        """
        try:
            models = self.client.models.list()
            model_names = [model.id for model in models.data]
            logger.info(f"Modèles disponibles: {model_names}")
            return model_names
        except Exception as e:
            logger.warning(f"Impossible lister modèles: {e}")
            return []

    def get_stats(self) -> Dict:
        """Récupérer statistiques d'utilisation

        Returns:
            Dict avec prompt_count, total_input_tokens, total_output_tokens, prompts
        """
        return self.stats

    def print_stats(self):
        """Afficher statistiques d'utilisation de manière formatée"""
        stats = self.stats

        print("\n" + "="*80)
        print("  STATISTIQUES LLM - SESSION")
        print("="*80)
        print(f"Nombre total de prompts:     {stats['prompt_count']}")
        print(f"Total tokens INPUT:          {stats['total_input_tokens']:,} tokens")
        print(f"Total tokens OUTPUT:         {stats['total_output_tokens']:,} tokens")
        print(f"Total tokens GLOBAL:         {stats['total_input_tokens'] + stats['total_output_tokens']:,} tokens")
        print()
        print(f"Détail par prompt:")
        print("-"*80)

        for prompt_info in stats["prompts"]:
            print(f"  Prompt #{prompt_info['id']}")
            print(f"    Timestamp:      {prompt_info['timestamp']}")
            print(f"    Input tokens:   {prompt_info['input_tokens']:,}")
            print(f"    Output tokens:  {prompt_info['output_tokens']:,}")
            print(f"    Temperature:    {prompt_info['temperature']}")
            print(f"    System prompt:  {len(prompt_info['system_prompt'] or '')} chars")
            print(f"    User prompt:    {len(prompt_info['user_prompt'])} chars")
            print(f"    Response:       {len(prompt_info['response'])} chars")
            print()

        print("="*80)

        # Sauvegarder stats globales si verbose activé
        if self.verbose:
            stats_file = self.log_prompts_dir / "session_stats.json"
            with open(stats_file, "w", encoding="utf-8") as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            print(f"✓ Statistiques sauvegardées: {stats_file}")

        print()


# Test module
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Test LMStudioClient ===\n")

    # Initialisation
    llm = LMStudioClient()

    # Test connexion
    if llm.test_connection():
        print("\n✓ LM Studio accessible\n")

        # Test génération
        prompt = "Explique en une phrase ce qu'est l'intelligence artificielle."
        system_prompt = "Tu es un assistant pédagogique concis."

        print(f"Prompt: {prompt}")
        print(f"System: {system_prompt}\n")

        response = llm.generate(prompt, system_prompt=system_prompt)
        print(f"Réponse:\n{response}")

        # Modèles disponibles
        models = llm.get_available_models()
        if models:
            print(f"\nModèles disponibles: {models}")

    else:
        print("\n✗ LM Studio non accessible")
        print("Lancez LM Studio avec un modèle chargé et serveur actif.")

    print("\n=== Test terminé ===")
