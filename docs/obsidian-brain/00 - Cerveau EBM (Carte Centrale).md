---
type: moc
level: 0
tags: [ebm, moc, overview, tree]
---

# 🧠 00 - Cerveau EBM — Carte Centrale (Arbre du Projet)

> **En une phrase :** On veut permettre à un **LLM gelé** de « réfléchir » plusieurs étapes **en silence dans son espace interne (latent)** grâce à une fonction d'énergie, au lieu d'écrire 100 à 500 tokens de Chain-of-Thought.

---

## 🌳 L'Arbre complet des briques (du Problème jusqu'aux Sous-Briques)

```mermaid
flowchart TD
    Root["🎯 01 - Le Problème : Raisonner sans CoT sur un LLM gelé"]

    Root --> B1["🧱 02 - Brique 1 : Où intervenir dans le LLM ?"]
    Root --> B2["⚡ 03 - Brique 2 : Comment réfléchir en latent (EBM) ?"]
    Root --> B3["🎓 04 - Brique 3 : Comment entraîner ce module ?"]
    Root --> B4["🔬 05 - Les Murs Théoriques (d0, d1, d2, Parité)"]
    Root --> B5["🚀 06 - Applications Réelles & Pipelines Agentiques"]

    B1 --> B1a["02a - Residual Stream & Bottleneck h0"]
    B1 --> B1b["02b - La Coupe L=22 (Plafond Oracle 100%)"]

    B2 --> B2a["03a - Descente de Gradient Latente (K et eps)"]
    B2 --> B2b["03b - EBM Pré-entraîné & LoRA léger"]
    B2 --> B2c["03c - Composition d'Énergies & Factor-Graph"]

    B3 --> B3a["04a - Lire les Métriques (Acc, CE, ECE, AUROC)"]
    B3 --> B3b["04b - Pourquoi le Curriculum + Replay change tout"]
```

---

## 🧭 Ordre de lecture recommandé (15 min pour tout maîtriser)

1. **Comprendre le « Pourquoi »** → [[01 - Le Probleme Fondamental]]
2. **Brique 1 — L'anatomie du LLM** → [[02 - Brique 1 - Le LLM Gele et la Coupe]]
   - Sous-brique 1a → [[02a - Residual Stream et Bottleneck]]
   - Sous-brique 1b → [[02b - Pourquoi la Couche L22 (Plafond Oracle)]]
3. **Brique 2 — Le moteur EBM** → [[03 - Brique 2 - La Fonction d Energie (EBM)]]
   - Sous-brique 2a → [[03a - Descente de Gradient Latente (K et eps)]]
   - Sous-brique 2b → [[03b - EBM Pre-entraine et LoRA]]
   - Sous-brique 2c → [[03c - Composition et Graphe de Facteurs]]
4. **Brique 3 — L'entraînement & les métriques** → [[04 - Brique 3 - Apprendre sans CoT]]
   - Sous-brique 3a → [[04a - Metriques (Acc, CE, ECE, AUROC)]]
   - Sous-brique 3b → [[04b - Pourquoi le Curriculum et le Replay]]
5. **Ce que la science nous a appris (les murs)** → [[05 - Les Murs Theoriques Decouverts]]
6. **À quoi ça sert en vrai** → [[06 - Applications Reelles et Agents IA]]

---

## 🏆 Les chiffres clés à retenir (avec comparaison honnête `B0 LoRA`)

| Benchmark (LLM 100% gelé, zéro CoT) | Baseline | Avec notre EBM | Gain / Verdict |
| --- | ---: | ---: | ---: |
| **`multihop D=4`** (`Qwen3-0.6B`, 512 test) | `28.9%` (Greedy) | **`65.8%`** (`K=32`) | **`+36.9 pts`** |
| **Routage `EBM → CoT`** (40% fallback) | `62.5%` (`Greedy→CoT`) | **`97.7%`** | **`+35.2 pts` (2.5× moins de tokens)** |
| **`ARC-Challenge` (`0.6B`)** vs `B0 LoRA` | `48.0%` Greedy / `53.8%` LoRA (`ECE 0.089`) | **`54.5%`** (`ECE 0.065`) | **`+0.8 pt` vs LoRA, `-27%` ECE, `0%` oubli** |
| **`ARC-Challenge` (`1.7B`)** vs `B0 LoRA` | `72.9%` Greedy / `73.6%` LoRA (`ECE 0.061`) | **`74.2%`** (`ECE 0.026`) | **`+0.7 pt` vs LoRA, `-57%` ECE** |
| **Composition 2-Én. / 3-Én. (`0.6B`)** | `71.1%` / `66.7%` (`LoRA Merge` concat) | **`74.6%` / `92.3%`** (zéro concat) | **`+3.5 pts` A, `+25.6 pts` B, `100%` comp.** |
| **Composition 2-Én. / 3-Én. (`1.7B`)** | `83.5%` / `64.8%` (`LoRA Merge` concat) | **`86.9%` / `96.1%`** (zéro concat) | **`100%` plafond A, `+31.3 pts` B, `0.95 ms`/ex** |
| **OOD Zéro-Shot `OpenBookQA` (`0.6B`)** | `46.0%` Greedy / `50.6%` B0-LoRA | **`54.4%`** (entraîné sur ARC seul !) | **`+8.4 pts` OOD (`+3.8 pts` vs LoRA, zéro overfit)** |
| **RAG `HotpotQA` 2-Hop (`0.6B`)** | `70.6%` H1 / `31.0%` 2-hop (Greedy) | **`90.6%` H1 / `60.1%` 2-hop** (`0.62 ms`) | **Retrieval itératif compositionnel zéro ré-encodage** |
| **RAG `SQuAD v2` Anti-Halluc. (`0.6B`)** | `50.0%` Greedy / `69.5%` B0-LoRA | **`71.1%` (`ECE 0.030`)** | **`+1.6 pt` & `-55%` ECE vs LoRA (moins d'overfit)** |
| **SOTA Logique Pure (`1.7B`, 6 méthodes)** | `B2 Looped` crash sur **13/14** tâches | **`L28-MM-EBM` #1 `ZebraLogic` (`43.0%`→`58.8%`) & `Deduction` (`36.7%`→`43.0%`)** | **`RecLogic` 9× plus stable, `AUROC 0.804` #1** |
| **SOTA Généraliste (`0.6B`, 5 tâches)** | `HellaSwag` `41.8%` LoRA / `30.2%` Looped | **`L28-MM-EBM` #1 `44.0%`** (+CSP `66.0%`), **`RecLogic` `ECE 0.007`** (`Wino`) | **Domine calibration, stabilité & composition** |
