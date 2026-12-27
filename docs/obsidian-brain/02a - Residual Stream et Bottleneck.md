---
type: concept
level: 2
parent: "[[02 - Brique 1 - Le LLM Gele et la Coupe]]"
tags: [ebm, residual-stream, bottleneck, geometry]
---

# 🧬 02a - Residual Stream et Bottleneck `h0`

> **En une phrase :** À chaque couche du LLM, chaque token est représenté par une liste de 1 024 nombres (un vecteur). Le vecteur du tout dernier token (`Answer: `) est le **goulot d'étranglement (`h0`)** qui décide directement du mot que le modèle va dire.

---

## 1. Le Residual Stream (l'autoroute de l'information)
Imagine un Transformer comme une autoroute à 1 024 voies (`hidden_size = 1024` sur `Qwen3-0.6B`, `2048` sur `1.7B`) :
- Chaque token du prompt avance sur son propre couloir.
- À chaque étage (couche), les couches d'attention lisent les autres tokens et **ajoutent** des informations au couloir.
- Tout l'historique du prompt à l'étage 22 forme une matrice **`ctx_seq`** de taille `(longueur_prompt × 1024)`.

## 2. Pourquoi ne modifier que le dernier token `h0` ?
- Si on modifiait tous les tokens du prompt, on casserait les clés/valeurs (KV-cache) que les couches suivantes (`Coda`) relisent → le LLM sortirait du charabia (« off-manifold »).
- En ne raffinant **que le dernier vecteur `h0 → hK`** (à la position `Answer: `), tout le préfixe reste 100% propre et on-manifold !

## 3. L'échelle géométrique (piège corrigé)
À la couche 22 de `Qwen3-0.6B`, les nombres ne sont pas autour de `1` :
- La norme moyenne est **`||h0|| ≈ 189`** (soit un RMS d'environ **`5.9`** par coordonnée).
- La distance entre une pensée confuse `h0` et la bonne pensée `h_pos` est d'environ **`105`**.
- **Solution propre dans notre code** : on divise toujours par `h_rms_scale` (`u = h / 5.9`) pour travailler en coordonnées normalisées de taille `~1`, ce qui rend les réglages valables sur `tiny`, `0.6B` et `1.7B` !

---
⬆️ Parent : [[02 - Brique 1 - Le LLM Gele et la Coupe]] | ➡️ Sœur : [[02b - Pourquoi la Couche L22 (Plafond Oracle)]]
