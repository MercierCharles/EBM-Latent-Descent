---
type: applications
level: 1
parent: "[[00 - Cerveau EBM (Carte Centrale)]]"
tags: [ebm, agents, routing, arc-challenge, roadmap]
---

# 🚀 06 - Applications Réelles & Pipelines IA Agentiques

> **En une phrase :** Même sans casser `d2` sur des modulos synthétiques, notre EBM apporte déjà un **gain massif sur le monde réel** : routage adaptatif ultra-rentable (`97.7%` pour 2.5× moins de tokens) et amélioration directe sur des benchmarks de langage naturel (`ARC-Challenge`).

---

## 1. Ce qui marche DÉJÀ aujourd'hui (prouvé par nos runs)

### A. Routeur Adaptatif « System 1.5 → System 2 » (`EBM → CoT`)
Grâce à l'`AUROC = 0.9457` de notre EBM :
- **60% des requêtes** (cas confiants) → réponse directe en **1 token** (~10 ms, fast-path EBM).
- **40% des requêtes** (cas incertains) → escalade automatique vers un CoT complet (ou un gros modèle API).
- **Résultat mesuré** : **`97.66%` d'accuracy globale pour `59.4%` de tokens économisés** (vs seulement `62.50%` si on route avec la confiance du LLM brut — **+35.2 pts** !). À `50%` d'escalade : **`99.22%`** (qualité quasi-CoT à moitié prix).

### B. Raisonnement naturel & Calibration (`ARC-Challenge`, 1 172 questions) vs `B0 LoRA`
Avec notre [[03b - EBM Pre-entraine et LoRA|LoRA EBM léger]] entraîné en **~70 secondes** (comparé honnêtement à un adaptateur `B0 LoRA` classique sur la Coda) :
- **`Qwen3-0.6B` gelé** : Greedy `48.04%` → `B0 LoRA` `53.75%` (`ECE 0.089`, `-2.93 pts` d'oubli sur `multihop`) → **`LoRA EBM` `54.52%`** (**`-27%` d'ECE**, `0%` oubli).
- **`Qwen3-1.7B` gelé** : Greedy `72.87%` → `B0 LoRA` `73.55%` (`ECE 0.061`) → **`LoRA EBM` `74.23%`** (**`-57%` d'ECE** : `0.026`).

### C. Composition Zéro-Shot de Guardrails découplés (2-Énergies & 3-Énergies simultanées)
Avec notre `MultimodalPretrainedEBM` + `SemanticBarrierEBM` en espace partagé `L=28` (**zéro ré-entraînement joint, zéro concaténation de prompt, `< 1 ms`/requête**), l'EBM **écrase `LoRA Merge`** aux deux tailles :
- **`Qwen3-0.6B`** : Scénario A **`74.57%`** (`100%` compliance, idem en 3-Énergies) vs `71.08%` (`LoRA Merge`) ; Conflit Top-1 **`92.32%`** de récup. Top-2 vs `66.72%` (**`+25.6 pts`**).
- **`Qwen3-1.7B`** : Scénario A **`86.86%`** (**`100.0%` du plafond bayésien théorique**, `86.60%` en 3-Énergies) vs `83.45%` (`LoRA Merge`) ; Conflit Top-1 **`96.08%`** vs `64.76%` (**`+31.3 pts`**).
- **Barrière Universelle Open-Vocab** (anti-overfit) : **`86.3%`** sur paraphrases EN/FR jamais vues et **`75.0%`** sur tokens `{X, Y, Z, W}` jamais vus ; validée zéro-shot sur **`MMLU` 57 matières** (`63.6%` A / `82.8%` B).

### D. Retrieval / RAG Réel (`HotpotQA` Multi-Hop & `SQuAD v2` Anti-Hallucination)
- **`HotpotQA` Multi-Hop (`800` val, 4 passages Wikipédia)** : Hop-1 passe de `70.6%` → **`90.62%`** (bat `B0-LoRA` `90.0%`), et le **retrieval itératif 2-hop compositionnel** (`E_ret + w·E_exclude(d1)` sur paraphrases jamais vues, **zéro ré-encodage des passages**) retrouve **les 2 documents gold exacts à `60.12%`** (~2× Greedy `31.0%`, en **`0.62 ms`/question** !).
- **`SQuAD v2` Gate Anti-Hallucination (`800` val, 50% réponse impossible)** : Greedy `50.0%` (`ECE 0.447`) → `B0-LoRA` `69.5%` (`ECE 0.066`) → **`L28-MM-EBM` `71.13%`** (**`-55%` ECE : `0.0297`**, moins d'overfit que `B0-LoRA`).

### E. Positionnement vs Concurrents 2025–2026 (`Pause Tokens`, `Looped Huginn`, `B0 LoRA`) sur 10 Benchmarks
Testé sur **>10 000 questions** (5 Logique Pure : `FOLIO`, `Formal Fallacies`, `Shuffled Objects`, `Logical Deduction`, `ZebraLogic CSP` + 5 Généralistes : `ARC`, `HellaSwag`, `WinoGrande`, `CommonsenseQA`, `BoolQ`) sur **`Qwen3-0.6B` & `1.7B`** :
- **`B2 Looped (Huginn-style)`** s'effondre en *overthinking* à `T=6` sur **13 runs sur 14 (93%)** (`-3.15 pts` en moyenne sur `0.6B`, jusqu'à `-8.6 pts` sur `CommonsenseQA`) ; notre **`RecLogic-EBM`** est **9× plus stable** et son **arrêt par énergie (`Halt`)** sauve jusqu'à `+5.9 pts` sur `1.7B`.
- **`L28-MM-EBM`** est **#1 sur `ZebraLogic CSP 1.7B` (`43.0%` → `58.8%` CSP)**, **#1 sur `Logical Deduction 1.7B` (`36.7%` → `43.0%` CSP)**, **#1 sur `HellaSwag 0.6B` (`44.0%`)**, et **#1 en `AUROC`/`ECE`** pour le routage `EBM → CoT` (`0.804` sur `Logical Deduction 1.7B`, `0.679` sur `FOLIO 1.7B`).

---

## 2. Les 4 usages concrets dans un pipeline agentique

1. **Dispatcher d'agent (Fast-Path local vs Escalade API)** : un petit `Qwen3-1.7B + EBM` local filtre 60% des micro-décisions d'agent en 10 ms et n'appelle Claude/GPT/CoT que sur les cas ambigus.
2. **Sélection d'outil en 1 step (`tool_choice`)** : décider quel outil appeler (`search / edit / bash / finish`) à partir d'un long historique sans payer un bloc `<think>` à chaque tour.
3. **Guardrail & Steering compositionnel au test-time** : additionner plusieurs petites énergies ($E_{\text{sécurité}} + E_{\text{format JSON}} + E_{\text{objectif}}$) sur un même LLM gelé sans jamais le ré-entraîner.
4. **Détecteur RAG anti-hallucination** : utiliser la confiance calibrée + énergie pour savoir si les documents récupérés suffisent à répondre ou s'il faut relancer une recherche.

---

## 3. Comment faire évoluer l'entraînement à terme
1. **Multi-tokens sélectif** : déclencher la descente EBM uniquement sur les tokens « pivots » (haute entropie) pendant une vraie génération de texte/code.
2. **Données vérifiables (RLVR)** : code (tests unitaires), math, RAG multi-hop (HotpotQA), tool-calling (BFCL) — toujours **sans besoin de traces CoT humaines**.
3. **Compatibilité mesurée** : validé sur les checkpoints Qwen3 (0.6B / 1.7B / 4B / 8B-AWQ) uniquement. Aucun autre moteur d'inférence (vLLM, SGLang) n'a été exécuté : aucune compatibilité « production » n'est revendiquée.

---
⬆️ Retour à la carte centrale : [[00 - Cerveau EBM (Carte Centrale)]]
