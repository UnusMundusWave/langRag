# Configuration Context Window LLM

## Problème

Par défaut, le système détecte automatiquement le context window de votre LLM via heuristiques basées sur le nom du modèle.

**Exemple de détection automatique:**
- `openai/gpt-oss-20b` → 131,072 tokens (128k)
- `llama-3.1-8b-instruct` → 8,192 tokens
- `mistral-7b-instruct` → 32,000 tokens

**Problème:** Si votre modèle n'est pas reconnu, ou si vous avez modifié la configuration dans LM Studio, le système peut détecter une valeur incorrecte.

---

## Solution: Override Manuel

Vous pouvez forcer manuellement le context window et max output tokens dans `config/config.py`.

### Étape 1: Vérifier Capacités Réelles de Votre LLM

**Dans LM Studio:**
1. Onglet "Model" (ou icône modèle en haut)
2. Vérifier "Context Length" et "Max Tokens"

**Ou tester avec API:**
```batch
curl http://localhost:1234/v1/models
```

Cherchez dans le JSON retourné les valeurs de context window.

---

### Étape 2: Configurer Override Manuel

**Fichier:** `config/config.py`

Modifiez les lignes suivantes:

```python
# === LM STUDIO ===
LM_STUDIO_API_URL: str = Field(
    default="http://localhost:1234/v1",
    description="URL API LM Studio local"
)

LM_STUDIO_MODEL: str = Field(
    default="llama-3.1-8b-instruct",  # ← Changez si besoin
    description="Nom modèle chargé dans LM Studio (à adapter)"
)

LM_STUDIO_TIMEOUT: int = Field(
    default=120,
    description="Timeout requêtes API (secondes)"
)

LM_STUDIO_CONTEXT_WINDOW: int = Field(
    default=0,  # ← Changez ici! 0 = auto-détection
    description="Context window manuel (tokens). Si 0, détection automatique. Pour override: mettre valeur exacte (ex: 130000)"
)

LM_STUDIO_MAX_OUTPUT_TOKENS: int = Field(
    default=0,  # ← Changez ici! 0 = auto-détection
    description="Max output tokens manuel. Si 0, détection automatique. Pour override: mettre valeur (ex: 8192)"
)
```

---

### Étape 3: Exemples Configurations

#### Exemple 1: GPT-OSS 20B (130k context)

```python
LM_STUDIO_MODEL: str = Field(
    default="openai/gpt-oss-20b",
    description="Nom modèle chargé dans LM Studio"
)

LM_STUDIO_CONTEXT_WINDOW: int = Field(
    default=131072,  # 128k tokens
    description="Context window manuel (GPT-OSS 20B)"
)

LM_STUDIO_MAX_OUTPUT_TOKENS: int = Field(
    default=8192,  # 8k output
    description="Max output tokens manuel"
)
```

#### Exemple 2: Llama 3.1 70B (128k context)

```python
LM_STUDIO_MODEL: str = Field(
    default="llama-3.1-70b-instruct",
    description="Nom modèle chargé dans LM Studio"
)

LM_STUDIO_CONTEXT_WINDOW: int = Field(
    default=128000,  # 128k tokens
    description="Context window manuel (Llama 3.1 70B)"
)

LM_STUDIO_MAX_OUTPUT_TOKENS: int = Field(
    default=4096,  # 4k output
    description="Max output tokens manuel"
)
```

#### Exemple 3: Mistral 7B (32k context)

```python
LM_STUDIO_MODEL: str = Field(
    default="mistral-7b-instruct-v0.2",
    description="Nom modèle chargé dans LM Studio"
)

LM_STUDIO_CONTEXT_WINDOW: int = Field(
    default=32768,  # 32k tokens
    description="Context window manuel (Mistral 7B)"
)

LM_STUDIO_MAX_OUTPUT_TOKENS: int = Field(
    default=4096,  # 4k output
    description="Max output tokens manuel"
)
```

---

## Vérification

Après modification de `config.py`, relancez un script et vérifiez les logs:

```batch
python scripts\analyze_astrology_chart.py --chart data\christophe.json
```

**Logs attendus:**

```
[1/3] Initialisation composants...
...
  Context window: 131,072 tokens (MANUEL via config)  ← Devrait afficher "MANUEL"
  Max output: 8,192 tokens (MANUEL via config)
✓ Client LM Studio initialisé

...
→ Interpret: Extraction interprétations...
  Context disponible: 120,000 tokens pour documents  ← Beaucoup plus qu'avant!
  Extraction sur 98 documents (sur 100 récupérés)  ← Presque tous les docs!
  Tokens utilisés: ~118,500 / 120,000
```

---

## Impact sur Analyses Astrologiques

### Avant (8k context):
- Extraction sur **20 documents** seulement
- ~6,000 tokens de contexte
- Beaucoup d'interprétations "Non documenté"

### Après (130k context):
- Extraction sur **95-100 documents** (presque tous!)
- ~120,000 tokens de contexte
- Maximum d'interprétations du corpus

**Résultat:** Analyses BEAUCOUP plus riches et détaillées! 🎯

---

## Détection Automatique Améliorée

Si vous ne voulez pas d'override manuel, le système détecte maintenant automatiquement ces modèles:

| Pattern Modèle | Context Détecté | Max Output |
|----------------|-----------------|------------|
| `llama-3.*70b` ou `llama-3.*405b` | 128,000 | 4,096 |
| `llama-3.*8b` | 8,192 | 2,048 |
| `mistral` | 32,000 | 4,096 |
| `qwen` | 32,768 | 4,096 |
| `gpt-oss-20b` | **131,072** | **8,192** |
| `gemma` | 8,192 | 2,048 |
| `phi` | 16,384 | 4,096 |
| Défaut (inconnu) | 8,192 | 2,048 |

**Votre modèle `openai/gpt-oss-20b` devrait maintenant être auto-détecté à 131k!**

---

## Troubleshooting

### Problème: "Context disponible: 120,000 tokens mais extraction sur 20 documents"

**Cause:** Documents très longs (>6,000 caractères chacun)

**Solution:** Normal, le système remplit jusqu'à la limite. Si 20 docs = 120k tokens, c'est optimal.

### Problème: "Context window: 8,192 tokens (auto-détecté)" alors que j'ai 130k

**Cause:** Nom modèle non reconnu par heuristiques

**Solution:** Override manuel dans `config.py` (voir Étape 2)

### Problème: Erreur "Context too long" de LM Studio

**Cause:** Override manuel trop élevé, dépasse capacité réelle du modèle

**Solution:** Réduire `LM_STUDIO_CONTEXT_WINDOW` à la vraie valeur

---

*Documentation créée: 2025-12-25*
*Configuration Context Window - Détection Auto + Override Manuel*
