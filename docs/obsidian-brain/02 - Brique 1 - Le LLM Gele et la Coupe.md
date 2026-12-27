---
type: pillar
level: 1
parent: "[[01 - Le Probleme Fondamental]]"
tags: [ebm, backbone, architecture, prelude-core-coda]
---

# 🧱 02 - Brique 1 : Le LLM Gelé et la Coupe (`Prelude → Core → Coda`)

> **En une phrase :** Un LLM est une chaîne de 28 étages (couches Transformer). Pour modifier sa « pensée » avant qu'il ne parle, il faut couper au bon étage.

---

## 1. L'anatomie d'un LLM (`Qwen3-0.6B`, 28 couches)

On découpe le LLM **gelé** en 3 blocs fixes (sans changer un seul poids) :

```mermaid
flowchart LR
    T["Texte d'entrée"] --> P["Prelude (couches 0..5)\nLit les mots"]
    P --> C["Core (couches 6..21)\nComprend le contexte"]
    C --> M["⚡ NOTRE MODULE EBM\nRaffine le vecteur h0 -> hK"]
    M --> D["Coda (couches 22..27)\nTraduit hK en mot de sortie"]
```

- **`Prelude`** : transforme les tokens en représentations de base.
- **`Core`** : construit la compréhension riche du prompt (`ctx_seq`) et produit l'état de pensée initial **`h0`** sur le dernier token (`Answer:`).
- **`Coda`** : les dernières couches + la tête de vocabulaire (`lm_head`) qui transforment `hK` en probabilités sur tous les mots possibles.

## 2. Pourquoi garder le LLM 100% gelé ?
- **Zéro oubli catastrophique** : le LLM garde 100% de ses compétences générales.
- **KV-Cache intact en production** : les 22 premières couches ne changent pas, on peut réutiliser tout le cache du prompt.
- **Modularité** : on peut brancher plusieurs petits EBM différents sur un seul gros LLM gelé en VRAM.

---

## 🔩 Les 2 sous-briques nécessaires pour maîtriser cette partie

1. Qu'est-ce que ce vecteur `h0` et pourquoi on ne touche qu'au dernier token ?
   → [[02a - Residual Stream et Bottleneck]]
2. **Découverte critique du projet** : pourquoi couper à la couche 18 échoue totalement alors que couper à la couche 22 débloque un plafond à 100% ?
   → [[02b - Pourquoi la Couche L22 (Plafond Oracle)]]

---
⬆️ Parent : [[01 - Le Probleme Fondamental]] | ➡️ Brique suivante : [[03 - Brique 2 - La Fonction d Energie (EBM)]]
