# **Audit Technique et Stratégies de Remédiation pour l'Infrastructure RAG de Génération de Rapports Astrologiques**

## **Résumé Exécutif : Diagnostic de la Détérioration Systémique**

Le déploiement de modèles de langage de grande taille (LLM) au sein d'architectures RAG (Retrieval-Augmented Generation) locales présente des défis uniques en matière de stabilité des sorties, de respect des formats et de fidélité linguistique. La dégradation observée dans le rapport astrologique généré (Ambroise\_natal.pdf) constitue une étude de cas critique sur la désynchronisation entre l'architecture du modèle sélectionné et la configuration du pipeline d'inférence. Les artefacts observés dans la sortie — spécifiquement l'exposition des chaînes de raisonnement interne, le mélange de logique algorithmique en anglais avec la narration en français, et l'effondrement du formatage Markdown — indiquent une défaillance fondamentale dans l'analyse du protocole de réponse spécifique au modèle actif, identifié comme openai-gpt-oss-20b-heretic-uncensored-neo-imatrix.

L'analyse confirme que la "détérioration de la qualité" n'est pas strictement un problème d'hallucination, mais une **défaillance de l'analyse syntaxique (parsing)** inhérente au protocole "Harmony" utilisé par la famille de modèles GPT-OSS. Ce modèle sépare son processus cognitif en canaux distincts — analysis (pour le raisonnement Chain-of-Thought) et final (pour la sortie destinée à l'utilisateur). L'infrastructure actuelle, utilisant LM Studio sans couche intermédiaire spécialisée ("middleware"), agit comme un simple "passe-plat", traitant l'intégralité du flux de tokens comme la réponse finale. Par conséquent, les étapes de raisonnement brutes en anglais (ex: "Compute element counts...", "Let's list each planet...") sont rendues directement dans le PDF final, violant les contraintes système "Français Uniquement" et disloquant la structure documentaire.1

Ce rapport fournit une feuille de route technique exhaustive pour rectifier ces problèmes au sein d'un environnement local sans outils externes (sans MCP ni function calling). Il se concentre sur l'ingénierie de prompt avancée, l'assainissement des sorties par expressions régulières (Regex), et les stratégies de sélection de modèles optimisés pour la synthèse astrologique en langue française.

## ---

**1\. Pathologie Diagnostique des Artefacts de Sortie**

Une analyse forensique du rapport défectueux (Ambroise\_natal.pdf) révèle trois classes distinctes d'erreurs qui pointent vers des défaillances spécifiques dans le pipeline d'inférence. Comprendre ces pathologies est un prérequis indispensable à la mise en œuvre de stratégies correctives au niveau des prompts.

### **1.1 Le Phénomène de Fuite "Harmony"**

L'erreur la plus prédominante est la fuite du monologue interne du modèle. Le texte contient des balises explicites de type XML telles que \< channel \>analysis, suivies de longs paragraphes en anglais détaillant le traitement arithmétique et logique du modèle.1 Par exemple, le rapport affiche :

*"Compute element counts: Terre: Soleil, Vénus... That's 4... But we need to compute percentages precisely..."*.1

Ce texte n'est pas une hallucination au sens traditionnel ; c'est le **Raisonnement par Chaîne de Pensée (Chain-of-Thought \- CoT)** que le modèle GPT-OSS exécute dans son canal analysis avant de générer la réponse finale.3 Le modèle fonctionne correctement en effectuant ces calculs, mais l'application consommatrice (le pipeline RAG) échoue à filtrer ce canal. La présence de ces artefacts confirme que le modèle adhère au **Format de Réponse Harmony**, un protocole structuré où le modèle produit plusieurs types de messages (analyse, commentaire, final) au sein d'un seul flux de génération.3 La "détérioration" est simplement la visibilité de la "logique de cuisine" qui était destinée à rester cachée.

Dans le contexte d'une infrastructure locale utilisant LM Studio, ce phénomène est exacerbé par l'absence de parsers natifs pour le format Harmony, contrairement aux API hébergées qui nettoient automatiquement ces segments.3 Le flux de tokens brut est transmis tel quel au générateur de PDF, incluant les balises de contrôle et les réflexions intermédiaires qui n'ont aucune valeur pour l'utilisateur final et qui, au contraire, détruisent la crédibilité de l'analyse astrologique.

### **1.2 Contamination Linguistique (La Dissonance Pensée-Langue)**

Malgré le prompt système imposant strictement une sortie en français (\`\`), le raisonnement divulgué est entièrement en anglais.1 Cela met en lumière un comportement critique des modèles de raisonnement "open-weights" actuels : ils "pensent" principalement en anglais en raison de la composition de leurs données de pré-entraînement, même lorsque la sortie finale est demandée dans une autre langue.6

Lorsque le raisonnement interne fuite, il brise l'immersion linguistique du rapport. Le canal de sortie final bascule souvent correctement vers le français (ex: *"Le trépied de la personnalité se compose..."*), mais il se retrouve enseveli sous des paragraphes de calculs en anglais, créant un artefact bilingue discordant qui rend le rapport inutilisable pour l'utilisateur final francophone.1 Cette contamination n'est pas seulement esthétique ; elle dilue la densité informationnelle du document, forçant le lecteur à naviguer entre des calculs techniques bruts et l'interprétation poétique attendue d'un thème astral.

### **1.3 Effondrement Structurel et Formatage**

Le rapport affiche des tableaux Markdown brisés et des flux de texte brut là où des données structurées sont attendues. La logique de raisonnement interne inclut souvent des notes de type "brouillon" (ex: *"Wait we had 12 planets..."*) qui perturbent le flux du document.1 De plus, la gestion interne des erreurs par le modèle (ex: *"\[Erreur génération section 4: Model load error...\]"*) est capturée comme faisant partie du contenu narratif.1

Cela suggère que le pipeline manque d'une couche de validation capable d'intercepter et de réessayer les générations échouées ou d'assainir la sortie avant de la transmettre au générateur PDF. L'analyse du fichier ASTROLOGY\_PACKAGE.md indique l'existence d'un GenerationValidator basé sur le comptage de mots, mais celui-ci semble inefficace contre l'injection de tokens de raisonnement qui gonflent artificiellement le volume de texte sans apporter de valeur sémantique pertinente pour le rapport final.1

## ---

**2\. Cadre Théorique : Le Protocole Harmony dans l'Inférence Locale**

Pour corriger l'ingénierie des prompts, il est impératif de comprendre d'abord le protocole sous-jacent de la famille de modèles gpt-oss. Contrairement aux modèles instructionnels standards (comme Llama 3 ou Mistral) qui utilisent généralement une structure de tour simple User: / Assistant:, les modèles GPT-OSS sont entraînés sur le format **Harmony**.2

### **2.1 L'Architecture Multi-Canaux**

Le format Harmony introduit le concept de **Canaux** dans le flux de sortie. Il s'agit d'un choix architectural délibéré pour séparer la "pensée" de la "parole".3 Cette séparation permet au modèle d'effectuer des calculs complexes ou de planifier ses actions sans polluer la réponse finale, à condition que le système récepteur sache interpréter ces canaux.

Le tableau ci-dessous synthétise les différents canaux utilisés par ce protocole et leur fonction au sein du processus génératif :

| Canal | Objectif | Visibilité | Contenu Typique |
| :---- | :---- | :---- | :---- |
| **analysis** | Raisonnement (Chain-of-Thought) | **Interne** (Caché) | *"User asks for X. Plan: 1\. Calculate Y. 2\. Retrieve Z..."* |
| **commentary** | Méta-commentaire | **Interne/Log** | Explications sur l'utilisation d'outils ou préambules techniques. |
| **final** | Réponse Finale | **Utilisateur** | *"La réponse à votre question est X..."* |

Dans un environnement API standard (comme les services hébergés d'OpenAI), l'infrastructure analyse automatiquement ces balises et ne renvoie que le contenu du canal final à l'utilisateur. Cependant, dans une configuration locale utilisant LM Studio sans parseur ou "adaptateur" spécialisé, le flux brut de tokens est transmis directement à l'application.3 Le modèle produit une séquence de type :  
\<|channel|\>analysis\<|message|\> Processus de pensée... \<|end|\> \<|channel|\>final\<|message|\> Réponse Finale... \<|end|\>  
Le pipeline RAG actuel, ignorant cette structure, concatène simplement l'ensemble de la chaîne, résultant en la sortie désordonnée observée dans Ambroise\_natal.pdf.1 C'est cette "transparence non désirée" qui est au cœur de la dégradation de la qualité.

### **2.2 La Variance "Heretic" et ses Implications**

La configuration mentionne l'utilisation du modèle openai-gpt-oss-20b-heretic-uncensored-neo-imatrix.1 Les versions "Heretic" (souvent des *finetunes* ou des fusions de modèles destinés à supprimer les censures ou les garde-fous moraux) peuvent altérer la stabilité des tokens d'alignement. Bien que l'architecture de base reste celle de GPT-OSS, l'entraînement "uncensored" peut affaiblir l'adhérence aux contraintes de formatage si le prompt système n'applique pas explicitement la structure attendue.9

De plus, la quantification "neo-imatrix" suggère un format haute efficacité, mais la quantification elle-même n'altère pas l'exigence fondamentale du modèle en matière de template de prompt/réponse. Le risque majeur ici est que le modèle, libéré de certaines contraintes de sécurité, soit également plus enclin à "bavarder" dans son canal d'analyse ou à ignorer les instructions de séparation des canaux si elles ne sont pas rigoureusement définies dans le rôle developer.

## ---

**3\. Stratégies Avancées d'Ingénierie de Prompt pour RAG Local**

L'optimisation des prompts pour cette architecture nécessite de dépasser les instructions simples du type "Tu es un astrologue". Nous devons concevoir des prompts qui gèrent spécifiquement le format Harmony, imposent des contraintes linguistiques durant la phase de *raisonnement* (dans la mesure du possible), et fournissent des "garde-fous" pour la structure de sortie.

### **3.1 Application Structurelle via le Rôle "Developer"**

Le format Harmony reconnaît une hiérarchie de rôles : system, developer, user, et assistant.3 Dans de nombreux moteurs d'inférence locaux, le champ "System Prompt" de l'interface utilisateur correspond au rôle system. Cependant, les modèles GPT-OSS accordent souvent une attention plus stricte au rôle developer pour les contraintes comportementales complexes.2

**Recommandation Stratégique :** Il est crucial de restructurer l'injection de prompt pour utiliser le rôle developer si le backend d'inférence le supporte, ou de le simuler au sein du message système. Cette distinction permet de "sanctuariser" les instructions techniques (format, langue) par rapport aux instructions contextuelles (données du thème astral).

**Structure de Prompt Système Optimisée :**

\<|start|\>system\<|message|\>  
Knowledge cutoff: 2025-04  
Current date: 2026-01-01  
Reasoning: high

# **Valid channels: analysis, final.**

Channel must be included for every message.  
\<|end|\>  
\<|start|\>developer\<|message|\>

# **Rôle & Objectif**

Vous êtes un astrologue expert français spécialisé en astrologie karmique et évolutive. Votre tâche est de générer des analyses astrologiques profondes, psychologiques et rigoureuses basées strictement sur le contexte fourni.

# **Langue & Terminologie (CRITIQUE)**

* Vous DEVEZ répondre UNIQUEMENT en français dans le canal 'final'.  
* Le canal 'final' DOIT être 100% en français impeccable.  
* TERMES INTERDITS : "chart" (utiliser "thème"), "ruler" (utiliser "maître"), "house" (utiliser "maison"), "node" (utiliser "nœud").

# **Format de Réponse (Harmony Strict)**

1. Utilisez le canal 'analysis' pour effectuer les calculs d'aspects et la structuration logique.  
2. Utilisez le canal 'final' pour produire le rapport destiné à l'utilisateur.  
3. SEUL le contenu à l'intérieur du canal 'final' sera vu par l'utilisateur. Assurez-vous qu'il est soigné, formaté en Markdown, et exempt de tout artefact de "pensée".

# **Utilisation du Contexte**

* Basez votre analyse UNIQUEMENT sur les segments de contexte fournis.  
* Si le contexte est insuffisant, indiquez-le clairement en français ; n'hallucinez pas de positions planétaires.  
  \<|end|\>

*Justification :* La définition explicite des canaux valides (\# Valid channels: analysis, final) signale au modèle qu'il opère dans un environnement conscient du format Harmony.2 Cela augmente la probabilité qu'il encapsule correctement son raisonnement dans des balises qui pourront être filtrées par regex ultérieurement, plutôt que de les laisser "fuir" dans le texte principal.

### **3.2 "Forçage Linguistique" dans la Chaîne de Raisonnement**

L'analyse de Ambroise\_natal.pdf montre le modèle raisonnant en anglais (*"Compute element counts..."*).1 Bien qu'il soit difficile de forcer un LLM à *penser* dans une langue non native sans dégrader ses performances cognitives, nous pouvons amorcer la sortie final pour qu'elle soit en français en "pré-remplissant" le tour de l'assistant.11

Technique : Pré-remplissage du Tour Assistant  
Dans le prompt envoyé à LM Studio, il est recommandé d'ajouter le début de la réponse de l'assistant :  
... \<|end|\>\<|start|\>assistant\<|channel|\>final\<|message|\>Voici l'analyse détaillée du thème natal :  
Cette technique force le modèle à contourner le token de début du canal analysis (si l'on souhaite supprimer entièrement le raisonnement, bien que cela réduise l'intelligence de l'analyse) ou, plus efficacement, elle définit immédiatement le contexte linguistique. Cependant, puisque nous *avons besoin* que le modèle raisonne (pour calculer les aspects et synthétiser les données correctement), une meilleure approche consiste à instruire le modèle d'effectuer son analyse, mais de garantir la transition linguistique.

Instruction Raffinée :  
"Effectuez votre analyse dans le canal 'analysis'. Vous pouvez penser en anglais ou en français, mais la sortie dans le canal 'final' DOIT être un français impeccable."  
Les preuves suggèrent que permettre au modèle de penser en anglais (sa langue la plus forte) produit souvent de meilleurs résultats de raisonnement, à condition que l'étape de traduction vers le canal final soit robuste.6 L'accent doit donc être mis sur la *séparation* des canaux plutôt que sur le forçage du raisonnement en français, qui pourrait dégrader la précision astrologique.

### **3.3 Injection de Contexte et Stratégies de Délimitation**

La configuration actuelle du prompt déverse probablement les segments RAG directement dans le contexte. Pour empêcher le modèle de confondre les documents récupérés avec ses propres connaissances ou instructions, il est impératif d'utiliser des délimiteurs stricts de type XML.4

**Modèle d'Injection de Contexte :**

# **Données Contextuelles**

Les données suivantes représentent les positions planétaires et les aspects pour le sujet. Ceci est la VÉRITÉ TERRAIN.

# **Tâche**

En utilisant les informations dans , générez la Section 3 du rapport...  
L'utilisation de balises spécifiques comme \<context\> aide le modèle à distinguer entre la "connaissance du monde" qu'il a internalisée et les "données natales" spécifiques qu'il doit analyser, réduisant ainsi les hallucinations liées aux positions planétaires.13

## ---

**4\. Remédiation Algorithmique : Logique de Parsing et Regex**

Puisque l'utilisateur opère dans un environnement "LLM local sans outils" (ce qui implique l'absence d'utilisation d'agents ou de function calling, mais un accès au code Python exécutant le RAG), la correction la plus efficace pour les problèmes de qualité de Ambroise\_natal.pdf est le **Parsing de Sortie**. Nous ne pouvons pas nous fier uniquement au modèle pour cacher ses pensées ; nous devons les supprimer par programmation.

### **4.1 Le Motif de Nettoyage "Harmony"**

La présence de balises \<channel\>analysis 1 indique que le flux brut est capturé. Un modèle d'expression régulière (Regex) robuste en Python est nécessaire pour identifier et supprimer ces blocs avant qu'ils n'atteignent le document final.

Logique Regex :  
Le motif doit identifier le bloc analysis, qui commence par une balise spécifique et se termine par un token \<|end|\>, tout en préservant le bloc final. Il est crucial de gérer les variations de formatage (espaces, pipes) souvent observées dans l'inférence locale.  
**Implémentation Python Recommandée :**

Python

import re

def clean\_harmony\_output(raw\_text):  
    \# Motif pour supprimer les blocs d'analyse : correspond à \<|channel|\>analysis... \<|end|\>  
    \# Le flag re.DOTALL est essentiel pour correspondre aux nouvelles lignes dans le bloc de raisonnement.  
    \# Nous gérons les variations de format de balise (espaces, pipes) vues dans l'inférence locale.  
    analysis\_pattern \= r"(\<\\|?channel\\|?\>?analysis\<\\|?message\\|?\>?.\*?\<\\|?end\\|?\>?)"  
      
    \# Suppression du bloc d'analyse  
    cleaned\_text \= re.sub(analysis\_pattern, "", raw\_text, flags=re.DOTALL)  
      
    \# Motif pour extraire le contenu du canal final  
    \# Correspond à \<|channel|\>final\<|message|\>... (jusqu'à la fin de la chaîne ou la prochaine balise)  
    final\_pattern \= r"\<\\|?channel\\|?\>?final\<\\|?message\\|?\>?(.\*)"  
      
    match \= re.search(final\_pattern, cleaned\_text, flags=re.DOTALL)  
    if match:  
        return match.group(1).strip()  
      
    \# Repli : si aucune balise finale n'est trouvée, retourner le texte nettoyé (il pourrait s'agir de texte brut)  
    return cleaned\_text.strip()

Ce script traite directement les artefacts vus dans le PDF. Il supprime la "logique de cuisine" 1 et isole le contenu narratif destiné à l'utilisateur. Intégrer cette fonction dans la classe GenerationValidator ou LLMClient dans le répertoire src/core/ 1 résoudrait immédiatement la qualité "ni fait ni à faire" du rapport.

### **4.2 Gestion des Boucles de "Pensée" et Répétitions**

Le rapport montre des signes de boucles répétitives (ex: répétition des définitions d'aspects). Cela se produit souvent lorsqu'un modèle reste "coincé" dans une boucle de raisonnement ou lorsque la température est trop élevée pour les contraintes de la fenêtre contextuelle.14

**Ajustement de la Configuration :**

* **Pénalité de Répétition :** Augmenter repeat\_penalty dans LM Studio à **1.1** ou **1.15**. Cela décourage le modèle de générer les mêmes tokens (comme "Aspect...") de manière répétitive.  
* **Top-P / Top-K :** Abaisser top\_p à **0.9** et top\_k à **40**. Cela réduit légèrement la "créativité" mais augmente significativement la stabilité et l'adhérence au formatage, ce qui est crucial pour des rapports structurés.15  
* **Chaînes d'Arrêt (Stop Strings) :** Configurer LM Studio pour s'arrêter strictement à \<|end|\> ou User:. Cela empêche le modèle d'halluciner une suite à la conversation une fois le rapport terminé.15

## ---

**5\. Stratégie de Sélection de Modèle : Le Cas du Pivot**

Le choix du modèle openai-gpt-oss-20b-heretic-uncensored-neo-imatrix est un facteur significatif dans la dégradation de la qualité. Bien que les modèles "non censurés" soient attrayants pour éviter les refus, ils manquent souvent de la stabilité de *fine-tuning* de leurs homologues de base, en particulier concernant des protocoles de formatage spécifiques comme Harmony.17 De plus, 20B paramètres est une taille bâtarde : suffisamment lourde pour être lente sur du matériel grand public, mais souvent moins capable en *suivi d'instructions* que des modèles denses plus petits, optimisés pour des tâches spécifiques.

### **5.1 L'Alternative Mistral : La Souveraineté Française**

Pour un rapport astrologique en langue française, les modèles **Mistral** sont statistiquement supérieurs en raison de leur entraînement natif sur des corpus français et de leur ratio élevé raisonnement/taille.

**Recommandation Prioritaire :** **Mistral Small 3 (24B)** ou **Mistral Nemo (12B)**.19

* **Justification Technique :** Les modèles Mistral sont natifs français. Ils n'utilisent pas le format complexe Harmony par défaut (sauf si spécifiquement promptés ou utilisant un *finetune* spécifique), ce qui signifie qu'ils produisent du texte standard qui ne nécessite pas de parsing complexe. Cela élimine *de facto* le risque de fuite de balises \<channel\>.  
* **Performance :** Mistral Small 24B surpasse GPT-OSS 20B en suivi d'instructions et en "densité de connaissances".22 Il est spécifiquement optimisé pour les applications RAG à faible latence.23  
* **Implémentation :** Passer à Mistral-Small-24B-Instruct-2501-GGUF dans LM Studio éliminerait probablement entièrement les problèmes de fuite de canal, car le modèle adhère à un template plus simple ... qui est nativement géré par LM Studio.24

### **5.2 L'Alternative Qwen : La Puissance Brute**

**Qwen 2.5 32B Instruct** 20 représente une autre alternative robuste.

* **Avantages :** Il possède des capacités de raisonnement de pointe (battant souvent Llama 3 70B) et un excellent support multilingue.  
* **Inconvénients :** Il est légèrement plus volumineux (32B), ce qui pourrait taxer le matériel (GMKtec EVO X2) davantage que le modèle 20B.1  
* **Verdict :** Si la VRAM le permet, Qwen 2.5 32B est actuellement l'étalon-or pour "l'intelligence locale", mais Mistral reste le meilleur choix pour la nuance de la *langue française* et la stabilité du formatage dans ce contexte précis.

## ---

**6\. Raffinements de l'Architecture & du Workflow**

Pour résoudre de manière permanente les problèmes de qualité, l'architecture langRag nécessite des ajustements spécifiques dans son flux d'exécution Deep Mode.

### **6.1 Optimisation du Routeur d'Intention (Intent Router)**

Le IntentRouter classifie les requêtes pour déterminer la stratégie.1 Le prompt actuel "Analyze this query..." déclenche probablement le raisonnement verbeux qui fuit dans la sortie finale.

* **Action :** Modifier le prompt du IntentRouter pour imposer une sortie JSON stricte utilisant un schéma de **Structured Output** (si supporté) ou un exemple "one-shot" rigide.  
* Ajustement du Prompt :  
  "You are a router. Return ONLY a JSON object: {"intent": "factual", "strategy": "vector"}. Do not explain."  
  Cela empêche le monologue "Let's analyze..." d'être généré dès l'étape de routage, réduisant ainsi le bruit dans les logs et le risque de contamination du contexte ultérieur.

### **6.2 Injection de Contexte & Reranking**

Le "Deep Mode" utilise un CrossEncoder pour réorganiser les segments.1 C'est excellent pour la pertinence mais peut introduire de la latence.

* **Observation :** La "Détérioration de la Qualité" pourrait aussi être liée à la *fragmentation du contexte*. Si le SemanticChunker brise les aspects astrologiques (ex: "Soleil carré Mars") en segments séparés, le modèle perd la vue holistique du thème.  
* **Action :** Augmenter le chunk\_overlap dans le SemanticChunker (actuellement 200 caractères) pour s'assurer que les configurations astrologiques (qui sont des phrases longues et complexes) ne sont pas coupées au milieu.1 Assurer que les parent\_chunks sont priorisés dans le contexte du prompt par rapport aux child\_chunks pour donner au modèle un contexte narratif plus large pour sa synthèse.

### **6.3 Boucle de Validation de Génération (Compteur de Mots)**

Le système dispose d'un GenerationValidator qui réessaie la génération si le nombre de mots diffère de ±5%.1

* **Risque :** Si le modèle produit beaucoup de tokens analysis (pensée), le compteur de mots pourrait comptabiliser *ces* tokens dans le total. Si la logique de nettoyage n'est pas appliquée *avant* la validation, le validateur pourrait accepter un rapport qui est 50% "pensée" et 50% "contenu" car le nombre total de mots semble correct.  
* **Correction :** S'assurer que le nettoyage par regex (Section 4.1) se produit **avant** que le GenerationValidator ne vérifie la longueur. Cela force le modèle à générer suffisamment de *texte propre et visible* pour satisfaire l'exigence de longueur, plutôt que de le remplir avec du raisonnement caché.

## ---

**7\. Feuille de Route Stratégique d'Implémentation**

Pour transformer la sortie actuelle "ni fait ni à faire" en un rapport astrologique professionnel, il est recommandé de suivre cette séquence d'interventions :

1. **Stabilisation Immédiate (Le "Pansement") :**  
   * Implémenter le **Nettoyeur Regex Python** (Section 4.1) dans src/core/llm\_client.py pour supprimer toutes les balises \<channel\>analysis et leur contenu. Cela arrête l'hémorragie immédiatement et rend les rapports lisibles.  
2. **Durcissement du Prompt :**  
   * Mettre à jour l'LANGUAGE\_INSTRUCTION dans config.py pour gérer explicitement les canaux Harmony : *"Utilisez le canal 'analysis' pour le calcul. Utilisez le canal 'final' pour le rapport en français. Ne les mélangez pas."*  
   * Ajouter le **Pré-remplissage Assistant** : Commencer la génération avec \<|channel|\>final\<|message|\>.  
3. **Migration de Modèle (La Solution Long Terme) :**  
   * Télécharger Mistral-Small-24B-Instruct-2501.Q4\_K\_M.gguf.  
   * Mettre à jour config.py pour pointer vers ce modèle.  
   * Simplifier le prompt système pour supprimer les instructions spécifiques à Harmony (Mistral n'en a pas besoin) et se concentrer purement sur le rôle ("Astrologue Expert") et la langue ("Français").  
4. **Correction de la Boucle de Validation :**  
   * Déplacer la vérification du GenerationValidator pour qu'elle se produise *après* le nettoyage. Cela garantit que si le modèle génère 500 mots de raisonnement et seulement 100 mots de texte français, le validateur le rejettera (comme trop court) et forcera un nouvel essai, conduisant à un rapport final plus riche.

## **Conclusion**

La dégradation du rapport Ambroise\_natal.pdf est un artefact classique de l'utilisation d'un modèle de raisonnement spécialisé (gpt-oss) sans l'infrastructure de parsing nécessaire. Le modèle fait exactement ce pour quoi il a été entraîné — penser avant de parler — mais l'application publie par erreur ses pensées. En implémentant une couche d'assainissement basée sur des regex et en imposant une séparation stricte des canaux dans les prompts, le système peut restaurer la qualité professionnelle des rapports. Cependant, la migration vers un modèle natif français comme **Mistral Small 3** offre une solution plus robuste et pérenne, s'alignant mieux avec les contraintes "locales et sans outils" du système, éliminant la complexité du format Harmony tout en améliorant la fluidité linguistique.

#### **Sources des citations**

1. Ambroise\_natal.pdf  
2. openai/harmony: Renderer for the harmony response format to be used with gpt-oss \- GitHub, consulté le janvier 1, 2026, [https://github.com/openai/harmony](https://github.com/openai/harmony)  
3. OpenAI Harmony Response Format, consulté le janvier 1, 2026, [https://cookbook.openai.com/articles/openai-harmony](https://cookbook.openai.com/articles/openai-harmony)  
4. ChatML vs Harmony: Understanding the new Format from OpenAI \- Hugging Face, consulté le janvier 1, 2026, [https://huggingface.co/blog/kuotient/chatml-vs-harmony](https://huggingface.co/blog/kuotient/chatml-vs-harmony)  
5. How is everyone dealing with the OpenAI Harmony format on gpt-oss? \- Reddit, consulté le janvier 1, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/1mj6y6j/how\_is\_everyone\_dealing\_with\_the\_openai\_harmony/](https://www.reddit.com/r/LocalLLaMA/comments/1mj6y6j/how_is_everyone_dealing_with_the_openai_harmony/)  
6. Making LLMs Fluent in Any Language With This ONE PROMPT \- YouTube, consulté le janvier 1, 2026, [https://www.youtube.com/watch?v=UawLH1xHvsc](https://www.youtube.com/watch?v=UawLH1xHvsc)  
7. Pensez: Less Data, Better Reasoning – Rethinking French LLM \- arXiv, consulté le janvier 1, 2026, [https://arxiv.org/html/2503.13661v1](https://arxiv.org/html/2503.13661v1)  
8. OpenAI Hidden Formatting: Harmony vs. ChatML | by Minhajul Hoque \- Medium, consulté le janvier 1, 2026, [https://medium.com/data-science-collective/openai-secret-formatting-harmony-vs-chatml-e9a893396e53](https://medium.com/data-science-collective/openai-secret-formatting-harmony-vs-chatml-e9a893396e53)  
9. openai/gpt-oss-20b · Content Policy Obsessed Model at Expense of Intelligence and Context Following \- Hugging Face, consulté le janvier 1, 2026, [https://huggingface.co/openai/gpt-oss-20b/discussions/20](https://huggingface.co/openai/gpt-oss-20b/discussions/20)  
10. GPT-OSS-20B jailbreak prompt vs. abliterated version safety benchmark \- Reddit, consulté le janvier 1, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/1ngyu5e/gptoss20b\_jailbreak\_prompt\_vs\_abliterated\_version/](https://www.reddit.com/r/LocalLLaMA/comments/1ngyu5e/gptoss20b_jailbreak_prompt_vs_abliterated_version/)  
11. How to force French output? \- Prompting \- OpenAI Developer Community, consulté le janvier 1, 2026, [https://community.openai.com/t/how-to-force-french-output/22141](https://community.openai.com/t/how-to-force-french-output/22141)  
12. Pensez: Less Data, Better Reasoning – Rethinking French LLM \- ACL Anthology, consulté le janvier 1, 2026, [https://aclanthology.org/2025.jeptalnrecital-taln.35.pdf](https://aclanthology.org/2025.jeptalnrecital-taln.35.pdf)  
13. Reduce prompt leak \- Claude Docs, consulté le janvier 1, 2026, [https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-prompt-leak](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-prompt-leak)  
14. How do you stop LLM from looping when it can't solve the issue? \- Reddit, consulté le janvier 1, 2026, [https://www.reddit.com/r/ChatGPTCoding/comments/1go81so/how\_do\_you\_stop\_llm\_from\_looping\_when\_it\_cant/](https://www.reddit.com/r/ChatGPTCoding/comments/1go81so/how_do_you_stop_llm_from_looping_when_it_cant/)  
15. lms load | LM Studio Docs, consulté le janvier 1, 2026, [https://lmstudio.ai/docs/cli/local-models/load](https://lmstudio.ai/docs/cli/local-models/load)  
16. vinhnx/openai-gpt-oss-20b-preset \- LM Studio, consulté le janvier 1, 2026, [https://lmstudio.ai/vinhnx/openai-gpt-oss-20b-preset](https://lmstudio.ai/vinhnx/openai-gpt-oss-20b-preset)  
17. GPT-OSS:20b reasoning loop when reasoning==high · Issue \#12606 \- GitHub, consulté le janvier 1, 2026, [https://github.com/ollama/ollama/issues/12606](https://github.com/ollama/ollama/issues/12606)  
18. openai/gpt-oss-20b · This model is unbelievably ignorant. \- Hugging Face, consulté le janvier 1, 2026, [https://huggingface.co/openai/gpt-oss-20b/discussions/14](https://huggingface.co/openai/gpt-oss-20b/discussions/14)  
19. How can it be that mistral Nemo instruct q6\_k is slower than gpt\_oss-q6\_k\_l \- Reddit, consulté le janvier 1, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/1n3gzv2/how\_can\_it\_be\_that\_mistral\_nemo\_instruct\_q6\_k\_is/](https://www.reddit.com/r/LocalLLaMA/comments/1n3gzv2/how_can_it_be_that_mistral_nemo_instruct_q6_k_is/)  
20. Mistral NeMo Instruct vs Qwen2.5-Coder 32B Instruct \- LLM Stats, consulté le janvier 1, 2026, [https://llm-stats.com/models/compare/mistral-nemo-instruct-2407-vs-qwen-2.5-coder-32b-instruct](https://llm-stats.com/models/compare/mistral-nemo-instruct-2407-vs-qwen-2.5-coder-32b-instruct)  
21. Mistral Small 3 24B Instruct vs Qwen2.5 VL 32B Instruct \- LLM Stats, consulté le janvier 1, 2026, [https://llm-stats.com/models/compare/mistral-small-24b-instruct-2501-vs-qwen2.5-vl-32b](https://llm-stats.com/models/compare/mistral-small-24b-instruct-2501-vs-qwen2.5-vl-32b)  
22. mistralai/Mistral-Small-24B-Instruct-2501 \- Hugging Face, consulté le janvier 1, 2026, [https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501)  
23. Mistral Small 3, consulté le janvier 1, 2026, [https://mistral.ai/news/mistral-small-3](https://mistral.ai/news/mistral-small-3)  
24. Mistral 3 14b against the competition ? : r/LocalLLaMA \- Reddit, consulté le janvier 1, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/1peql6c/mistral\_3\_14b\_against\_the\_competition/](https://www.reddit.com/r/LocalLLaMA/comments/1peql6c/mistral_3_14b_against_the_competition/)  
25. Ultimate Guide \- The Best Open Source LLM for French in 2025 \- SiliconFlow, consulté le janvier 1, 2026, [https://www.siliconflow.com/articles/en/best-open-source-LLM-for-French](https://www.siliconflow.com/articles/en/best-open-source-LLM-for-French)