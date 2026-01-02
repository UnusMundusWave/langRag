"""Test détection context window LLM"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.llm_client import LMStudioClient
from config.config import config

print("="*70)
print("  TEST DÉTECTION CONTEXT WINDOW")
print("="*70)

print(f"\nConfiguration:")
print(f"  LM_STUDIO_API_URL: {config.LM_STUDIO_API_URL}")
print(f"  LM_STUDIO_MODEL: {config.LM_STUDIO_MODEL}")
print(f"  LM_STUDIO_CONTEXT_WINDOW: {config.LM_STUDIO_CONTEXT_WINDOW:,} (0 = auto)")
print(f"  LM_STUDIO_MAX_OUTPUT_TOKENS: {config.LM_STUDIO_MAX_OUTPUT_TOKENS:,} (0 = auto)")

print(f"\n[1/2] Initialisation LM Studio client...")
try:
    llm = LMStudioClient()
    print("✓ Client initialisé")
except Exception as e:
    print(f"❌ Erreur: {e}")
    sys.exit(1)

print(f"\n[2/2] Capacités détectées:")
print(f"  Modèle ID: {llm.model_info.get('id', 'unknown')}")
print(f"  Context window: {llm.context_window:,} tokens")
print(f"  Max output: {llm.max_output_tokens:,} tokens")

# Test calcul contexte disponible
test_system = "Tu es un assistant astrologue expert."
test_user = """Analyse ce thème natal:
Soleil: Balance 26.1° maison 2
Lune: Scorpion 4.6° maison 2
Mercure: Scorpion 3.8° maison 2
...
"""

available = llm.calculate_available_context(
    system_prompt=test_system,
    user_prompt=test_user,
    reserve_output=4096
)

print(f"\n=== TEST CALCUL CONTEXTE DISPONIBLE ===")
print(f"System prompt: {len(test_system)} chars (~{len(test_system)//3} tokens)")
print(f"User prompt: {len(test_user)} chars (~{len(test_user)//3} tokens)")
print(f"Output réservé: 4,096 tokens")
print(f"Marge sécurité: 200 tokens")
print(f"\n→ DISPONIBLE POUR DOCUMENTS: {available:,} tokens")

# Estimation nombre de documents
avg_doc_size = 1000  # chars
avg_doc_tokens = avg_doc_size // 3
max_docs = available // avg_doc_tokens

print(f"\nEstimation:")
print(f"  Document moyen: ~{avg_doc_size:,} chars (~{avg_doc_tokens} tokens)")
print(f"  Nombre max documents: ~{max_docs} documents")

if max_docs < 20:
    print(f"\n⚠️  WARNING: Seulement {max_docs} documents possibles!")
    print(f"  Recommandation: Augmenter context window dans config.py")
elif max_docs < 50:
    print(f"\n✓ Context suffisant pour analyses basiques ({max_docs} docs)")
elif max_docs < 100:
    print(f"\n✓✓ Bon context pour analyses détaillées ({max_docs} docs)")
else:
    print(f"\n✓✓✓ EXCELLENT context pour analyses exhaustives ({max_docs} docs)!")

print("\n" + "="*70)
print("  TEST TERMINÉ")
print("="*70)

if config.LM_STUDIO_CONTEXT_WINDOW == 0:
    print("\n💡 TIP: Pour forcer une valeur spécifique, modifiez:")
    print("  config/config.py → LM_STUDIO_CONTEXT_WINDOW = 131072  # Par exemple")
    print("  Voir: docs/CONFIGURE_CONTEXT_WINDOW.md")
