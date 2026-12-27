---
type: theory
level: 1
parent: "[[00 - Cerveau EBM (Carte Centrale)]]"
tags: [ebm, theory, parity, multihop, diagnostics]
---

# 🔬 05 - Les Murs Théoriques Découverts (Notre Laboratoire `multihop`)

> **En une phrase :** En disséquant les erreurs de nos modèles par profondeur réelle (`d0, d1, d2, d3`), on a mis au jour **4 lois fondamentales** du raisonnement latent qui expliquent tous nos résultats.

---

## 1. Le laboratoire `multihop D=4` et les profondeurs `d0, d1, d2, d3`

Exemple de problème :
```text
mod 10; init a=3, b=7, c=2, d=5
a = (b + 4) mod 10      # 1 hop (d1)
c = (a - 2) mod 10      # 2 hops (d2)
b = (d + 3) mod 10      # 1 hop (d1)
c = (c + 5) mod 10      # 3 hops (d3)
What is X? Answer:
```
- **`d0`** (si `X = d`) : jamais modifié → simple recopie (`28.9%` du test).
- **`d1`** (si `X = a` ou `b`) : 1 calcul modulaire (`43.6%` du test).
- **`d2`** : 2 calculs en chaîne (`23.2%` du test).
- **`d3 / d4`** : 3–4 calculs en chaîne (`4.3%` du test).

---

## 2. Les 4 Murs Scientifiques prouvés expérimentalement

### Mur #1 — La couche de coupe (`L=18` vs `L=22`) → **RÉSOLU ✅**
- À `L=18`, le plafond oracle n'était que de `28.1%`. À `L=22`, il passe à **`100.0%`** (voir [[02b - Pourquoi la Couche L22 (Plafond Oracle)]]).

### Mur #2 — L'incompatibilité géométrique des étapes intermédiaires CoT → **PROUVÉ ❌**
- Les états internes des lignes intermédiaires d'un CoT sont à **153% de distance perpendiculaire** du chemin direct `h0 → h_pos`. On ne peut donc pas forcer la descente latente à passer naïvement par les états cachés d'un CoT.

### Mur #3 — La barrière de parité d'ordre 2 (`d1`) → **CASSÉ ✅ (`9.9% → 78.0%`)**
- L'addition modulaire `(x + y) mod 10` a une corrélation marginale **strictement nulle** avec `x` seul et avec `y` seul (comme un XOR).
- Un réseau initialisé aléatoirement (même un Transformer RoPE 6 couches en 1er ordre sur 32k exemples !) reste bloqué à `d1 = 11%`.
- **Solution qui l'a cassé** : couches **pré-entraînées `Qwen3`** + **Curriculum continu avec Replay** (`D1=100%`, `D4 d1=78%`, total **`65.82%`**).

### Mur #4 — La barrière de parité d'ordre 3 (`d2`) → **FRONTIÈRE ACTUELLE 🔬**
- Même avec notre checkpoint à `65.8%` (`D1=100%`), demander à un vecteur statique `mu(ctx)` à la position finale de résoudre 2 hops en un coup revient à une **parité d'ordre 3** `(a ± d1 ± d2) mod 10` → reste à `~10%` sur `L2-pure-d2`.
- **Piste théorique en cours** : décomposer le calcul en **états latents intermédiaires par étape** via un **Factor-Graph EBM** ([[03c - Composition et Graphe de Facteurs]]) où chaque transition locale ne fait jamais plus que 1 hop (parité d'ordre 2, déjà résolue !).

---
⬆️ Retour : [[00 - Cerveau EBM (Carte Centrale)]] | ➡️ Suivant : [[06 - Applications Reelles et Agents IA]]
