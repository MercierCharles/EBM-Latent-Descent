---
type: architecture
level: 2
parent: "[[03 - Brique 2 - La Fonction d Energie (EBM)]]"
tags: [ebm, pretrained, lora, arc-challenge, gsm8k]
---

# 🧠 03b - EBM Pré-entraîné (`PretrainedEnergyModule`) & LoRA Léger

> **En une phrase :** Un petit réseau d'énergie initialisé avec des poids aléatoires ne connaît ni l'anglais ni les maths — cloner 4 couches pré-entraînées de `Qwen3` (avec LoRA optionnel) lui donne instantanément tout le savoir du LLM dès le step 0.

---

## 1. Pourquoi les EBM initialisés aléatoirement plafonnaient
- Nos premiers EBM (`ebm.py`, `ebm_slots.py`) construisaient leur encodeur de contexte à partir de poids aléatoires (`nn.Linear`).
- Résultat :
  - Sur `multihop D=4` : bloqué à **`37.9% – 38.1%`** (incapable d'apprendre `(a + 3) mod 10`, voir [[05 - Les Murs Theoriques Decouverts]]).
  - Sur `GSM8K` (vrais problèmes en anglais) : seulement **`+0.8 pt`** (`27.15% → 27.93%`) car 4 couches aléatoires ne parlent pas anglais !

## 2. La solution : `PretrainedEnergyModule`
Dans `src/latent_posttrain/methods/ebm_pretrained.py` :
1. On **clone 4 couches** directement depuis la `Coda` pré-entraînée de `Qwen3` (le backbone original reste **100% gelé**).
2. Elles encodent `ctx_seq` **une seule fois** (avec RoPE + attention causale) → produisent un centre de vallée $\mu_\theta(\text{ctx})$ (initialisé exactement en `u0`) + une mémoire `ctx_mem`.
3. Une petite tête énergie `fp32` calcule $E_\theta(\text{ctx}, u)$ pendant les `K` pas de descente.

## 3. Quand utiliser **Full** vs **LoRA (`r=16`)** sur ces couches clonées ?

| Régime | Params entraînables | Quand l'utiliser | Résultat vérifié |
| --- | ---: | --- | --- |
| **Full (4 couches)** | `71.6M` | Gros dataset synthétique (32k–80k ex.) pour apprendre de nouveaux circuits | **`multihop D=4` : `28.9% → 65.8%`** |
| **LoRA (`r=16`)** | `9.3M` (`0.6B`) / `16.9M` (`1.7B`) | Petits datasets réels (1k–4k ex.) → **zéro overfitting** ! | **`ARC-Challenge` : `48.0% → 54.7%` (`0.6B`)** et **`72.9% → 74.2%` (`1.7B`)** ; **`GSM8K` : `27.2% → 28.3%`** |

---
⬆️ Parent : [[03 - Brique 2 - La Fonction d Energie (EBM)]] | ➡️ Sœur : [[03c - Composition et Graphe de Facteurs]]
