---
type: finding
level: 2
parent: "[[02 - Brique 1 - Le LLM Gele et la Coupe]]"
tags: [ebm, layer-split, oracle, finding]
---

# 🔍 02b - Pourquoi la Couche L=22 ? (Le Test du Plafond Oracle)

> **En une phrase :** Avant d'entraîner quoi que ce soit, il faut vérifier que si un « dieu » (oracle) nous donnait le vecteur parfait `h_pos` à la couche `L`, la `Coda` réussirait bien à lire la bonne réponse.

---

## 1. Le bug silencieux du début du projet
Au tout début, la coupe par défaut était à la **couche 18** (`Coda = 10 couches`).
On a fait un test diagnostique de 10 secondes : prendre le vecteur parfait `h_pos` (issu d'un CoT correct qui fait 100%) et le greffer dans le prompt direct à chaque couche `L` :

| Couche `L` | Couches `Coda` restantes | Norme `‖h‖` | **Plafond Oracle (Acc)** | CE Oracle |
| ---: | ---: | ---: | ---: | ---: |
| `14` | 14 | `44` | `25.0%` | `2.24` |
| `18` *(ancien défaut)* | 10 | `82` | **`28.1%` ❌** | `2.30` |
| `20` | 8 | `124` | `82.8%` | `0.72` |
| **`22` *(notre choix)*** | **6** | **`189`** | **`100.0%` ✅** | **`0.11`** |
| `24` | 4 | `255` | `100.0%` | `0.06` |

## 2. Le Théorème des 3 Profondeurs (`L=18` vs `L=22` vs `L=28`)
Nos diagnostics forensiques montrent trois régimes distincts dans un LLM 28 couches gelé :

| Profondeur | Plafond Oracle | Accord 1-token vs Coda complète | Usage optimal |
| --- | ---: | ---: | --- |
| **`L=18`** *(mi-Core)* | `28.1%` ❌ | faible | Trop tôt : le Core/Coda écrase l'édition latente. |
| **`L=22`** *(frontière Core/Coda)* | **`100.0%` ✅** | **`55.5%`** *(fuite de `h_seq[:-1]`)* | Parfait pour **EBM mono-tâche + routage `EBM → CoT`** (`65.8%` multihop, `ECE -57%`), mais la fuite de contexte limite la composition découplée. |
| **`L=28`** *(post-Coda, pré-`lm_head`)* | **`100.0%` ✅** | **`100.0%` ✅** | **Variété sémantique universelle** : `0%` dérive cross-domaine, décodage `0.02 ms`, permet la **composition multi-énergies bayésienne exacte** (`86.86%` = 100% du plafond sur `1.7B` !). |

> **Règle d'or pour n'importe quel nouveau LLM :** utilise `L ≈ 80%` (couche 22) pour le raisonnement latent pré-Coda, et la **couche finale pré-`lm_head` (`L=28`)** dès que tu composes plusieurs énergies issues de prompts/domaines séparés.

---
⬆️ Parent : [[02 - Brique 1 - Le LLM Gele et la Coupe]] | ➡️ Brique suivante : [[03 - Brique 2 - La Fonction d Energie (EBM)]]
