---
type: technique
level: 2
parent: "[[04 - Brique 3 - Apprendre sans CoT]]"
tags: [ebm, curriculum, replay, optimization, breakthrough]
---

# 📈 04b - Pourquoi le Curriculum + Replay fait passer de `38%` à `65.8%`

> **En une phrase :** Si tu donnes directement des problèmes à 4 étapes mélangés, l'optimiseur se bloque sur le raccourci facile (`d0`). En apprenant progressivement `1 étape → 2 → 3 → 4` **sans réinitialiser l'optimiseur et avec du replay**, on débloque le vrai calcul (`d1 : 9.9% → 78.0%`).

---

## 1. Le piège de l'entraînement direct sur `D=4`
Sur `multihop D=4`, un problème aléatoire a :
- `29%` de cas `d0` (variable jamais modifiée → simple recopie, gradient immédiat).
- `44%` de cas `d1` (1 addition modulaire → nécessite de combiner 2 infos).
- `27%` de cas `d2/d3/d4` (2 à 4 opérations en chaîne → bruit total au début).

Si on entraîne directement sur `D=4` : le réseau résout `d0` à `100%` en 200 steps, puis les `27%` de `d2/d3/d4` noient le signal fragile de `d1` → **plateau définitif à `37–38%`**.

## 2. Les 3 ingrédients exacts de notre percée (`run_replay_curriculum.py`)
1. **Démarrer par `D=1` (1 seule ligne de calcul) avec les mêmes 4 variables (`a, b, c, d`)** :
   - Zéro bruit de lignes distractrices → le modèle maîtrise `(src ± delta) mod 10` jusqu'à **`100.0%`** (`CE = 0.005`) !
2. **Un seul optimiseur AdamW persistant** :
   - Quand on créait un nouvel optimiseur à chaque stage, le pic de learning rate faisait **oublier** l'arithmétique apprise au stage précédent (`40.4%` seulement).
3. **Replay progressif (`S1: 100% D1` → `S2: 30% D1 + 70% D2` → `S3: D1/D2/D3` → `S4: D1/D2/D3/D4`)** :
   - Garder un peu de `D1/D2/D3` à chaque stage verrouille le circuit arithmétique :
     - Après `S3` (**zéro-shot**, avant même d'avoir vu `D=4` !) : déjà **`56.05%`** sur `D=4` (`d1 = 56.0%`) !
     - Après `S4` : **`65.82%`** sur `D=4` (**`d0 = 100%`, `d1 = 78.0%`**) !

---
⬆️ Parent : [[04 - Brique 3 - Apprendre sans CoT]] | ➡️ Suivant : [[05 - Les Murs Theoriques Decouverts]]
