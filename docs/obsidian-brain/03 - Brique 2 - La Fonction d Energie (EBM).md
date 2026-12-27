---
type: pillar
level: 1
parent: "[[01 - Le Probleme Fondamental]]"
tags: [ebm, energy, descent, core-idea]
---

# ⚡ 03 - Brique 2 : La Fonction d'Énergie (EBM)

> **En une phrase :** Au lieu de prédire directement une réponse en un coup, un EBM définit un **paysage de collines et de vallées** $E_\theta(\text{contexte}, h)$ où les bonnes pensées sont tout au fond de la vallée (énergie basse) et les mauvaises en haut (énergie haute).

---

## 1. L'analogie de la bille dans une vallée
- Tu poses une bille à la position de départ **`h0`** (la pensée intuitive, parfois fausse, du LLM gelé).
- La fonction d'énergie $E_\theta(\text{ctx}, h)$ retourne un **seul nombre réel** : la « hauteur » (l'incohérence) de cette pensée `h` vis-à-vis de la question `ctx`.
- Laisser la bille rouler vers le bas pendant **$K$ pas** = faire de la **descente de gradient** sur $h$ :
  $$h_{k+1} = \text{proj}\big(h_k - \eta \nabla_h E_\theta(\text{ctx}, h_k)\big)$$
- Quand la bille arrive au fond ($h_K$), la pensée est alignée avec le contexte → on la passe à la `Coda` gelée qui lit la réponse !

## 2. Pourquoi une « Énergie » et pas un réseau classique ?
1. **Compute réglable au test-time** : tu choisis $K = 0, 1, 2, 4, 8, 16\dots$ selon le budget de latence.
2. **Double rôle gratuit** : le même modèle **améliore** la pensée (`h0 → hK`) ET **mesure son incertitude** (pour savoir quand escalader vers un CoT).
3. **Composition additive** : on peut additionner plusieurs énergies $E_{\text{total}} = w_1 E_1 + w_2 E_2$ sans ré-entraîner le LLM.

---

## 🔩 Les 3 sous-briques qui rendent l'EBM réellement efficace

1. Comment la bille roule sans sortir de l'espace du LLM (`K`, `eps`, normalisation) :
   → [[03a - Descente de Gradient Latente (K et eps)]]
2. **Notre percée architecturale** : pourquoi cloner des couches pré-entraînées de `Qwen3` (+ LoRA) change radicalement la donne :
   → [[03b - EBM Pre-entraine et LoRA]]
3. **La théorie avancée** : comment décomposer un problème en plusieurs facteurs liés (Graphe de Facteurs) :
   → [[03c - Composition et Graphe de Facteurs]]

---
⬆️ Parent : [[01 - Le Probleme Fondamental]] | ➡️ Brique suivante : [[04 - Brique 3 - Apprendre sans CoT]]
