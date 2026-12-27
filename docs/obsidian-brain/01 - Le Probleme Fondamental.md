---
type: problem
level: 1
parent: "[[00 - Cerveau EBM (Carte Centrale)]]"
tags: [ebm, problem, cot, latent-reasoning]
---

# 🎯 01 - Le Problème Fondamental

> **En une phrase :** Aujourd'hui, pour qu'un LLM réfléchisse, on doit le forcer à écrire des centaines de mots à voix haute (Chain-of-Thought) — c'est lent et cher. On veut qu'il fasse ce calcul **en silence, en quelques millisecondes, sans modifier ses poids**.

---

## 1. Le dilemme actuel des LLMs

Un LLM classique fonctionne de deux façons extrêmes :
- **Mode Direct (« Réflexe / System 1 »)** : il lit la question et sort la réponse en **1 seul token** (~10 ms). Rapide, pas cher, mais mauvais dès qu'il y a plusieurs étapes logiques (`28.9%` sur notre benchmark `multihop D=4`).
- **Mode Chain-of-Thought (« Parler à voix haute / System 2 »)** : il génère 100 à 1 000 tokens d'étapes intermédiaires (`Step 1... Step 2...`) avant de répondre. Très précis (`100%` sur `multihop D=4`), mais **100× plus lent et plus cher**.

## 2. Notre objectif : le « System 1.5 » (Calcul Latent)

Peut-on garder un **LLM 100% gelé** (aucun poids modifié, zéro risque de casser ses capacités générales) et insérer **un petit module de réflexion interne** juste avant qu'il sorte son mot ?

```text
Question ──► [LLM gelé] ──► pensée brute h0 ──► [⚡ EBM : K pas de réflexion silencieuse] ──► pensée raffinée hK ──► Réponse (1 token)
```

---

## 🧱 De quelles 3 grandes briques ce problème a-t-il besoin ?

Pour que ça marche vraiment, il faut résoudre **3 sous-problèmes indépendants** :

1. **Où brancher notre module dans le LLM ?**
   → [[02 - Brique 1 - Le LLM Gele et la Coupe]]
2. **Comment transformer une pensée confuse `h0` en bonne pensée `hK` ?**
   → [[03 - Brique 2 - La Fonction d Energie (EBM)]]
3. **Comment entraîner ce module sans avoir besoin d'écrire des CoT humains ?**
   → [[04 - Brique 3 - Apprendre sans CoT]]

Et pour tester rigoureusement si ça marche vraiment (sans illusion), on utilise un laboratoire contrôlé :
→ [[05 - Les Murs Theoriques Decouverts]]

---
⬆️ Retour : [[00 - Cerveau EBM (Carte Centrale)]]
