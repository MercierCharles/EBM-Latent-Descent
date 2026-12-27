---
type: pillar
level: 1
parent: "[[01 - Le Probleme Fondamental]]"
tags: [ebm, training, unrolled, dsm, contrastive]
---

# 🎓 04 - Brique 3 : Comment Apprendre l'Énergie (sans CoT !)

> **En une phrase :** On a testé 3 façons d'entraîner $E_\theta$. La grande surprise : entraîner l'EBM en **déroulant la descente à travers la `Coda` gelée** uniquement sur la réponse finale bat tout — et **n'a même plus besoin de traces Chain-of-Thought** !

---

## 1. Les 3 recettes d'entraînement comparées dans ce projet

| Recette | Ce qu'on supervise | Besoin d'un CoT teacher ? | Résultat `multihop D=4` | Verdict |
| --- | --- | --- | ---: | --- |
| **1. Contrastive + CD** | $E(h_{\text{pos}}) < E(h_{\text{neg}})$ | Oui (CoT juste + CoT faux) | `32.0%` | ❌ Overshoot, mal aligné avec la `Coda` |
| **2. Pure DSM (Score Matching)** | $-\nabla_h E(h_t) \approx h_{\text{pos}} - h_t$ | Oui (CoT juste) | `29.5%` | ❌ MSE noyée à 99% par le « style CoT » |
| **3. Unrolled EBM + Frozen Coda CE** | On fait $K$ pas différentiables $h_0 \to h_K$ puis `CE(Coda(hK), réponse)` | **Non !** (juste `(question, réponse)`) | **`37.9% → 65.8%`** | ✅ **Vainqueur absolu** |

## 2. Pourquoi la recette 3 (« Unrolled Coda CE ») fonctionne si bien ?
- Dans un vecteur de `1 024` dimensions, la réponse exacte (le chiffre `0..9` ou la lettre `A..D`) ne vit que dans un petit sous-espace d'environ 10 dimensions lu par `Coda`.
- La perte `DSM` gaspille 99% de ses gradients à copier le style général d'un CoT.
- En passant `h_K` dans la `Coda` gelée et en calculant la Cross-Entropy (`CE`) sur la bonne réponse, **100% du gradient dit à l'énergie comment déplacer `h0` dans la direction qui fait sortir la bonne réponse**.
- **Bonus énorme** : contrairement à la distillation Flow/CoT, on n'a besoin **d'aucune trace de raisonnement CoT** pour entraîner l'EBM — juste `(question, bonne réponse)` !

---

## 🔩 Les 2 sous-briques de l'entraînement

1. Comment lire tous nos chiffres (`Acc`, `CE`, `ECE`, `AUROC`) sans se faire piéger :
   → [[04a - Metriques (Acc, CE, ECE, AUROC)]]
2. Pourquoi l'ordre dans lequel on montre les exemples (**Curriculum + Replay**) fait passer de `38%` à **`65.8%`** :
   → [[04b - Pourquoi le Curriculum et le Replay]]

---
⬆️ Parent : [[01 - Le Probleme Fondamental]] | ➡️ Suivant : [[05 - Les Murs Theoriques Decouverts]]
