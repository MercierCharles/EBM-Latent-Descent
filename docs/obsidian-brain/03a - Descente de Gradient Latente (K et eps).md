---
type: mechanism
level: 2
parent: "[[03 - Brique 2 - La Fonction d Energie (EBM)]]"
tags: [ebm, gradient-descent, K-steps, epsilon-ball]
---

# ⛷️ 03a - Descente de Gradient Latente (`K` et `eps`)

> **En une phrase :** À chaque pas `k = 1..K`, on calcule la pente $-\nabla_h E$ qui fait baisser l'énergie, on déplace `h` dans cette direction, et on le garde dans une boule de sécurité de rayon `eps` autour de `h0`.

---

## 1. Les 3 paramètres physiques de la descente
- **`K` (nombre de pas de réflexion)** :
  - `K=0` = aucune descente (le LLM gelé brut, baseline Greedy).
  - `K=1, 2, 4, 8, 16, 32` = de plus en plus de « réflexion silencieuse ».
  - Sur notre run flagship (`65.8%`) : `K=0: 28.9%` → `K=1: 52.0%` → `K=2: 64.7%` → `K=4: 65.6%` → `K=32: 65.8%` (coût total pour `K=4` : seulement **~0.25 ms/exemple** sur RX 7900 GRE !).
- **`eps` (`eps_rel`, rayon de la boule L2)** :
  - Empêche `h` de s'éloigner trop loin de `h0` (sinon la `Coda` gelée ne reconnaît plus le vecteur et hallucine).
  - Exprimé en proportion de `‖h0‖` (`eps_rel = 0.8` veut dire `‖hK - h0‖ ≤ 0.8 × ‖h0‖`).
- **`step_size` ($\eta$)** : la longueur de chaque pas de descente.

## 2. Deux garanties mathématiques qu'on a mises en place
1. **Identité Zero-Init (`< 1e-5` à l'étape 0)** :
   - Avant tout entraînement, la pente en `h0` vaut **exactement zéro** ($\nabla_u E(u_0) = 0$). Donc à l'initialisation, même avec `K=8`, l'EBM ne dégrade jamais le LLM gelé !
2. **Puits d'énergie coercitif** :
   - En ajoutant un terme quadratique doux $\frac{1}{2D}\|u - \mu_\theta(\text{ctx})\|^2$ + un résidu non-linéaire cross-attention $E_{\text{xattn}}$, l'énergie remonte forcément vers $+\infty$ si on s'éloigne → **la bille ne diverge jamais**, même à `K=32` !

## 3. Pourquoi la descente par gradient écrase le *Best-of-N*
- En **Best-of-16**, on jette 16 points au hasard dans une boule de dimension `1 024` et on garde celui d'énergie minimale → en dimension `1 024`, le hasard ne trouve jamais la vallée (`29.1%`, quasi identique à Greedy `28.9%`).
- En **descente de gradient**, on suit la pente exacte $-\nabla_h E$ → **`65.8%`** (**+36.7 pts** au-dessus du Best-of-16 sur la **même** fonction d'énergie !).

---
⬆️ Parent : [[03 - Brique 2 - La Fonction d Energie (EBM)]] | ➡️ Sœur : [[03b - EBM Pre-entraine et LoRA]]
