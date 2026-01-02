#!/usr/bin/env python
"""Generateur d'epopee biographique.

Transforme une biographie en epopee 50k tokens style Bible/Iliade.
Accepte un texte colle ou un chemin vers fichier.

Usage:
    python scripts/generate_epic_biography.py
    python scripts/generate_epic_biography.py --file chemin/vers/bio.txt
    python scripts/generate_epic_biography.py --bio "Jean Dupont, ne en 1970..."

    # Mode parallele par defaut (instance LLM dediee)
    # Pour desactiver: --no-parallel
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

# Ajouter le projet au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.config import config
from src.core.llm_client import LMStudioClient, clean_harmony_output
from src.graphs.profiles.epic_biography_graph import create_epic_biography_graph

# Import SDK LM Studio pour instances parallèles
try:
    import lmstudio as lms
    HAS_LMS_SDK = True
except ImportError:
    HAS_LMS_SDK = False

# Configuration logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LMStudioSDKClient:
    """Client LLM utilisant le SDK natif LM Studio (instance dédiée).

    Permet le parallélisme avec d'autres instances LM Studio en utilisant
    load_new_instance() avec un identifiant unique.
    """

    def __init__(self, instance_id: str = "epic_bio_instance"):
        """Initialise une nouvelle instance LLM dédiée.

        Args:
            instance_id: Identifiant unique pour cette instance
        """
        if not HAS_LMS_SDK:
            raise ImportError("SDK lmstudio non installé. pip install lmstudio")

        logger.info(f"Chargement instance LLM dédiée: {instance_id}")
        self.instance_id = instance_id

        # Connexion au client LM Studio avec host explicite
        # LM Studio écoute par défaut sur localhost:1234
        api_host = "localhost:1234"
        logger.info(f"Connexion au serveur LM Studio ({api_host})...")
        self.client = lms.Client(api_host=api_host)

        # Attendre que la connexion WebSocket soit établie
        import time

        # Délai initial pour laisser le WebSocket se connecter
        logger.info("Attente connexion WebSocket...")
        time.sleep(1.0)

        max_retries = 10
        for i in range(max_retries):
            try:
                # Tester la connexion en listant les modèles chargés
                models = self.client.llm.list_loaded()
                logger.info(f"Connexion établie. Modèles chargés: {len(models)}")
                break
            except lms.LMStudioRuntimeError as e:
                if "not yet resolved" in str(e) and i < max_retries - 1:
                    logger.info(f"Attente résolution port... ({i+1}/{max_retries})")
                    time.sleep(1.0)
                else:
                    raise RuntimeError(f"Impossible de se connecter à LM Studio: {e}")
            except Exception as e:
                if i < max_retries - 1:
                    logger.debug(f"Attente connexion... ({i+1}/{max_retries})")
                    time.sleep(1.0)
                else:
                    raise RuntimeError(f"Impossible de se connecter à LM Studio: {e}")

        # Charger nouvelle instance avec identifiant unique
        # API: load_new_instance(model_key, instance_identifier, *, ttl, config, ...)
        logger.info(f"Chargement nouvelle instance: {config.LM_STUDIO_MODEL}")
        self.model = self.client.llm.load_new_instance(
            config.LM_STUDIO_MODEL,  # model_key
            instance_id,              # instance_identifier
            ttl=7200                  # 2 heures
        )
        logger.info(f"✓ Instance '{instance_id}' chargée: {config.LM_STUDIO_MODEL}")

        # Propriétés pour compatibilité avec LMStudioClient
        self._context_window = 131072  # GPT-OSS 20B
        self.max_output_tokens = 8192

    @property
    def context_window(self) -> int:
        return self._context_window

    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        temperature: float = None,
        max_tokens: int = None,
        **kwargs
    ) -> str:
        """Génère une réponse (interface compatible LMStudioClient).

        Args:
            prompt: Prompt utilisateur
            system_prompt: Prompt système (optionnel)
            temperature: Température de génération
            max_tokens: Limite de tokens

        Returns:
            Texte généré
        """
        temperature = temperature if temperature is not None else config.GENERATION_TEMPERATURE
        max_tokens = max_tokens or self.max_output_tokens

        # Ajouter instruction de langue
        lang_instruction = config.LANGUAGE_INSTRUCTION
        if system_prompt:
            full_system = f"{lang_instruction}\n\n{system_prompt}"
        else:
            full_system = lang_instruction

        # Construire le prompt complet (SDK attend un string ou dict avec 'messages')
        # Format dict avec clé 'messages' pour le SDK
        chat_input = {
            "messages": []
        }
        if full_system:
            chat_input["messages"].append({"role": "system", "content": full_system})
        chat_input["messages"].append({"role": "user", "content": prompt})

        logger.debug(f"[SDK] Génération avec instance {self.instance_id}...")

        try:
            # Utiliser le SDK natif avec format dict
            response = self.model.respond(
                chat_input,
                config={
                    "temperature": temperature,
                    "maxPredictedTokens": max_tokens
                }
            )

            # Extraire le contenu de la réponse
            if hasattr(response, 'content'):
                result = response.content
            elif hasattr(response, 'text'):
                result = response.text
            else:
                result = str(response)

            # Nettoyage protocole Harmony (GPT-OSS) - supprime canaux analysis
            result = clean_harmony_output(result)

            logger.info(f"✓ Génération terminée ({len(result)} chars)")
            return result

        except Exception as e:
            logger.error(f"Erreur génération SDK: {e}")
            raise

    def unload(self):
        """Décharge l'instance pour libérer la mémoire."""
        try:
            self.model.unload()
            logger.info(f"Instance '{self.instance_id}' déchargée")
        except Exception as e:
            logger.warning(f"Erreur déchargement: {e}")


def extract_name_from_bio(llm_client: LMStudioClient, bio_text: str) -> str:
    """Extrait le nom de la personne depuis la biographie via LLM.

    Args:
        llm_client: Client LLM
        bio_text: Texte de la biographie

    Returns:
        Nom extrait (prenom + nom)
    """
    # Nettoyer le texte bio des balises HTML/markdown
    import re
    clean_bio = re.sub(r'<[^>]+>', '', bio_text)  # Enlever HTML
    clean_bio = re.sub(r'\*\*([^*]+)\*\*', r'\1', clean_bio)  # Enlever **bold**
    clean_bio = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', clean_bio)  # Enlever [text](url)

    prompt = f"""Tu dois extraire le nom complet de la personne principale de cette biographie.
Reponds avec UNIQUEMENT le prenom et le nom. Pas d'explication.

Exemple:
- Input: "Jean Dupont est ne en 1970..."
- Output: Jean Dupont

BIOGRAPHIE:
{clean_bio[:1500]}

Le nom complet est:"""

    try:
        response = llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=30
        )

        # Nettoyage Harmony (défense en profondeur)
        response = clean_harmony_output(response)

        # Nettoyer la reponse
        name = response.strip()
        # Enlever les guillemets si presents
        name = name.strip('"\'')
        # Prendre la premiere ligne si plusieurs
        name = name.split('\n')[0].strip()

        # Filtrer les artefacts du modele
        if '<|' in name or '|>' in name or len(name) < 3 or len(name) > 50:
            # Fallback: chercher pattern "Prenom Nom" dans le texte
            match = re.search(r'\*\*([A-Z][a-zéèêëàâäùûüôöîïç]+ [A-Z][a-zéèêëàâäùûüôöîïç]+)\*\*', bio_text)
            if match:
                name = match.group(1)
                logger.info(f"Nom extrait par regex: {name}")
                return name
            # Autre pattern sans bold
            match = re.search(r'([A-Z][a-zéèêëàâäùûüôöîïç]+ [A-Z][a-zéèêëàâäùûüôöîïç]+),? n[ée]', bio_text)
            if match:
                name = match.group(1)
                logger.info(f"Nom extrait par pattern naissance: {name}")
                return name
            return "Heros Inconnu"

        logger.info(f"Nom extrait: {name}")
        return name

    except Exception as e:
        logger.error(f"Erreur extraction nom: {e}")
        return "Heros Inconnu"


def read_biography(source: str) -> str:
    """Lit la biographie depuis un fichier ou retourne le texte direct.

    Args:
        source: Chemin vers fichier ou texte de bio

    Returns:
        Texte de la biographie
    """
    # Verifier si c'est un chemin de fichier
    path = Path(source)
    if path.exists() and path.is_file():
        logger.info(f"Lecture du fichier: {path}")
        try:
            return path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            return path.read_text(encoding='latin-1')

    # Sinon, c'est du texte direct
    return source


def get_biography_interactive() -> str:
    """Demande la biographie de maniere interactive.

    Returns:
        Texte de la biographie
    """
    print("\n" + "=" * 60)
    print("GENERATEUR D'EPOPEE BIOGRAPHIQUE")
    print("=" * 60)
    print("\nEntrez la biographie (terminez par une ligne vide puis Ctrl+D ou Ctrl+Z):")
    print("Ou entrez le chemin vers un fichier .txt:")
    print("-" * 60)

    lines = []
    try:
        while True:
            line = input()
            if not line and lines:
                # Ligne vide apres du contenu = fin
                break
            lines.append(line)
    except EOFError:
        pass

    text = '\n'.join(lines).strip()

    # Verifier si c'est un chemin
    if text and Path(text).exists():
        return read_biography(text)

    return text


def generate_epic(bio_text: str, epic_name: str = None, parallel: bool = True) -> dict:
    """Genere l'epopee complete.

    Args:
        bio_text: Texte de la biographie
        epic_name: Nom du heros (extrait automatiquement si None)
        parallel: Si True (defaut), utilise une instance LLM dediee (SDK natif)

    Returns:
        Dict avec epic, pdf_path, stats
    """
    print("\n[1/5] Initialisation du LLM...")

    if parallel and HAS_LMS_SDK:
        print("      Mode PARALLELE: Instance LLM dediee (epic_bio_instance)")
        llm_client = LMStudioSDKClient(instance_id="epic_bio_instance")
    else:
        if parallel and not HAS_LMS_SDK:
            print("      [WARN] SDK lmstudio non disponible, fallback API OpenAI")
        llm_client = LMStudioClient()

    # Extraire le nom si non fourni
    if not epic_name:
        print("[2/5] Extraction du nom depuis la biographie...")
        epic_name = extract_name_from_bio(llm_client, bio_text)
    else:
        print(f"[2/5] Nom fourni: {epic_name}")

    print(f"\n      Heros de l'epopee: {epic_name}")

    print("[3/5] Creation du graphe EpicBiography...")
    graph = create_epic_biography_graph(llm_client=llm_client)

    print("[4/5] Generation de l'epopee (cela peut prendre plusieurs minutes)...")
    print("      - Recuperation du corpus epique (Bible, Iliade, etc.)")
    print("      - Extraction des faits biographiques")
    print("      - Mapping vers 7 actes epiques")
    print("      - Generation du draft")
    print("      - Validation de coherence")
    print("      - Enrichissement mythologique")
    print("      - Formatage poetique")
    print("      - Generation PDF")

    result = graph.query(bio_raw=bio_text, epic_name=epic_name)

    print("[5/5] Generation terminee!")

    # Nettoyer l'instance SDK si mode parallèle
    if parallel and hasattr(llm_client, 'unload'):
        print("      Déchargement de l'instance LLM dédiée...")
        llm_client.unload()

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Genere une epopee biographique style Bible/Iliade"
    )
    parser.add_argument(
        '--file', '-f',
        type=str,
        help="Chemin vers le fichier de biographie"
    )
    parser.add_argument(
        '--bio', '-b',
        type=str,
        help="Texte de la biographie (entre guillemets)"
    )
    parser.add_argument(
        '--name', '-n',
        type=str,
        help="Nom du heros (extrait automatiquement si non fourni)"
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        help="Repertoire de sortie pour le PDF"
    )
    parser.add_argument(
        '--no-parallel',
        action='store_true',
        help="Desactive le mode parallele (utilise client LLM standard)"
    )

    args = parser.parse_args()

    # Obtenir la biographie
    if args.file:
        bio_text = read_biography(args.file)
        if not bio_text:
            print(f"Erreur: Fichier vide ou introuvable: {args.file}")
            sys.exit(1)
    elif args.bio:
        bio_text = args.bio
    else:
        bio_text = get_biography_interactive()

    if not bio_text or len(bio_text) < 50:
        print("Erreur: Biographie trop courte (minimum 50 caracteres)")
        sys.exit(1)

    print(f"\nBiographie recue: {len(bio_text)} caracteres")
    print(f"Extrait: {bio_text[:200]}...")

    # Mode parallele par defaut
    use_parallel = not args.no_parallel and HAS_LMS_SDK
    if use_parallel:
        print("\n[PARALLEL] Mode parallele actif - Instance LLM dediee")
    elif args.no_parallel:
        print("\n[SEQUENTIEL] Mode sequentiel (--no-parallel)")

    # Generer l'epopee
    try:
        result = generate_epic(bio_text, args.name, parallel=use_parallel)

        # Afficher resultats
        print("\n" + "=" * 60)
        print("RESULTATS")
        print("=" * 60)

        stats = result.get("stats", {})
        print(f"\nStatistiques:")
        print(f"  - Mots generes: {stats.get('words', 'N/A')}")
        print(f"  - Iterations de coherence: {stats.get('iterations', 'N/A')}")
        print(f"  - Coherence validee: {stats.get('coherence_passed', 'N/A')}")

        pdf_path = result.get("pdf_path")
        if pdf_path:
            print(f"\nPDF genere: {pdf_path}")
        else:
            print("\nPDF: Non genere (verifier installation LaTeX)")

        # Sauvegarder le texte de l'epopee
        epic_text = result.get("epic", "")
        if epic_text:
            # Determiner nom de fichier
            bio_facts = result.get("bio_facts", {})
            safe_name = "".join(
                c if c.isalnum() or c in "-_" else "_"
                for c in args.name or "epopee"
            )
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")

            output_dir = Path(args.output) if args.output else Path(config.PDF_OUTPUT_DIR)
            output_dir.mkdir(parents=True, exist_ok=True)

            txt_path = output_dir / f"epopee_{safe_name}_{timestamp}.txt"
            txt_path.write_text(epic_text, encoding='utf-8')
            print(f"Texte sauvegarde: {txt_path}")

            # Afficher extrait
            print(f"\n--- Extrait de l'epopee ({len(epic_text)} caracteres) ---")
            print(epic_text[:1500])
            print("...")

    except Exception as e:
        logger.error(f"Erreur generation: {e}", exc_info=True)
        print(f"\nErreur: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Generation terminee avec succes!")
    print("=" * 60)


if __name__ == "__main__":
    main()
