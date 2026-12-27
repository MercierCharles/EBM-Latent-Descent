---
type: theory
level: 2
parent: "[[03 - Brique 2 - La Fonction d Energie (EBM)]]"
tags: [ebm, factor-graph, compositionality, ood, theory]
---

# 🔗 03c - Composition d'Énergies & Graphe de Facteurs (`FactorGraphEBM`)

> **En une phrase :** La vraie force théorique des EBMs est de pouvoir **additionner** plusieurs petites énergies locales pour résoudre un problème global beaucoup plus grand que ce qui a été vu à l'entraînement.

---

## 1. Deux types de composition impossibles avec un simple LoRA

### A. Composition multi-contraintes (en largeur) — **PROUVÉE ZÉRO-SHOT SUR `0.6B` & `1.7B` (ÉCRASE `LoRA Merge`)**
Tu entraînes séparément plusieurs énergies indépendantes sur des datasets 100% disjoints sur le même LLM gelé, et au test-time tu les sommes **sans même concaténer les prompts** dans la variété sémantique universelle `L=28` (`MultimodalPretrainedEBM` + `SemanticBarrierEBM`, [ebm_multimodal.py](`src/latent_posttrain/methods/ebm_multimodal.py`)) :
$$E_{\text{total}}(z) = E_{\text{science}}^{\text{LSE}}(x_{\text{arc}}, z) + w \sum_{j} E_{\text{policy}}(x_{\text{rule}_j}, z)$$
- **Pourquoi ça bat `LoRA Merge` même en valeur absolue** (après correction des 5 fuites forensiques : puits sphérique 99.3% → `M=6` vallées Log-Sum-Exp calibrées en nats, saturation boule `98% → 0%`, couche `L=22 → L=28`, `valley_sep=12`) :
  - **`Qwen3-0.6B`** (`1 172` test ARC, `0.59 ms`/ex, **zéro concaténation**) :
    - Scénario A (2-Énergies) : **`74.57%`** (**`100.0%` compliance**) vs `71.08%` pour `LoRA Merge` (**`+3.5 pts`**) ; **3-Énergies simultanées** (`x_arc`, `forb1`, `forb2` séparés) : **`74.57%`** (`99.9%` compliance) !
    - Scénario B (Top-1 interdit) : **`92.32%`** de récupération du 2e meilleur choix scientifique (**`100.0%` compliance**) vs `66.72%` pour `LoRA Merge` (**`+25.6 pts` !**).
  - **`Qwen3-1.7B`** (`1 172` test ARC, `0.95 ms`/ex, **zéro concaténation**) :
    - Scénario A (2-Énergies) : **`86.86%`** (**`100.0%` compliance — 100.00% du plafond bayésien théorique !**) vs `83.45%` pour `LoRA Merge` (**`+3.4 pts`**) ; **3-Énergies simultanées** : **`86.60%`** (`100.0%` compliance).
    - Scénario B (Top-1 interdit) : **`96.08%`** (**`100.0%` compliance**) vs `64.76%` pour `LoRA Merge` (**`+31.3 pts` !!**).
  - **Stabilité** : `LoRA Merge` s'effondre dès `w=4–8` (`30%`/`25%` sur `0.6B`, `70%`/`35%` sur `1.7B`) alors que l'EBM multimodal reste monotone et à `100%` compliance.

### B. Composition en profondeur : le **Factor-Graph EBM** (`ebm_factor.py`)
Pour un problème à $D$ étapes séquentielles (ex. 4, 6 ou 8 mises à jour), au lieu d'essayer de tout deviner en un coup, on définit une chaîne d'états latents $Z = (z_0, z_1, \dots, z_D)$ reliés par **un même facteur local partagé** $E_{\text{step}}$ :

```mermaid
flowchart LR
    C0["Clause 0 (init)"] --> Z0["État z0"]
    Z0 <-->|"E_step (poids partagés)"| Z1["État z1"]
    C1["Clause 1"] --> Z1
    Z1 <-->|"E_step (poids partagés)"| Z2["État z2"]
    C2["Clause 2"] --> Z2
    Z2 <-->|"..."| ZD["État zD"]
    ZD -->|"E_readout"| U["h_ans -> Coda"]
```

$$E_\theta(c, Z, u_{\text{ans}}) = E_{\text{init}}(c_0, z_0) + \sum_{t=1}^{D} E_{\text{step}}(c_t, z_{t-1}, z_t) + 0.1\, E_{\text{readout}}(c_q, z_D, u_{\text{ans}})$$

## 2. Ce qu'on a déjà prouvé expérimentalement
- **Convergence exacte** : l'énergie jointe descend proprement vers **`E = 0.00000`** sur `D=4`, `D=6`, et `D=8`.
- **Propagation par onde zéro-shot OOD** : entraîné *uniquement* sur `D ∈ {0, 1, 2}` (zéro exemple `D=4, 6, 8`), l'information se propage de hop en hop au fil de `K` (`D=4` : **`27.7%` (`K=0`) → `37.1%` (`K=32`)** sans jamais avoir vu `D=4` ; `D=6` `d0` : `66.7% → 100%` en `K=6` steps).
- **Frontière active de recherche** : réussir à garder le facteur partagé `E_step` dans l'espace natif pré-entraîné de `Qwen3` sans casser l'arithmétique `d1` (voir [[05 - Les Murs Theoriques Decouverts]]).

---
⬆️ Parent : [[03 - Brique 2 - La Fonction d Energie (EBM)]] | ➡️ Brique suivante : [[04 - Brique 3 - Apprendre sans CoT]]
