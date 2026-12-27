---
type: reference
level: 2
parent: "[[04 - Brique 3 - Apprendre sans CoT]]"
tags: [ebm, metrics, ce, ece, auroc]
---

# 📊 04a - Lire les Métriques (`Acc`, `CE`, `ECE`, `AUROC`)

> **En une phrase :** L'accuracy seule ne suffit jamais — `CE`, `ECE` et `AUROC` nous disent *pourquoi* un modèle progresse et si on peut lui faire confiance.

---

## 1. `Acc` (Accuracy — Exactitude)
- Pourcentage de réponses exactes (plus c'est haut, mieux c'est).
- Sur 10 chiffres `0..9`, le hasard pur vaut **`10%`**. Sur 4 choix `A..D` (`ARC-Challenge`), le hasard pur vaut **`25%`**.

## 2. `CE` (Cross-Entropy — Perte de prédiction)
- Mesure à quel point la probabilité donnée à la *vraie* réponse est élevée (plus c'est bas, mieux c'est ; `0.00` = parfait).
- **Repères mathématiques magiques sur `multihop` (10 classes)** :
  - Hésitation totale uniforme (10% sur chaque chiffre) : $\ln(10) = \mathbf{2.303}$.
  - Résoudre parfaitement `d0` (29% du dataset, CE=0) et hésiter au hasard sur le reste (71%) : $0.71 \times 2.303 = \mathbf{1.637}$ *(c'est exactement ce chiffre qui nous a révélé le mur `d0` !)*
  - Notre run flagship (`65.8%`) : **`CE = 0.952`**.

## 3. `ECE` (Expected Calibration Error — Honnêteté de la confiance)
- Mesure l'écart entre ce que le modèle **croit** savoir et ce qu'il **sait vraiment** (plus proche de `0`, mieux c'est).
- Exemple : si le modèle dit « sûr à 90% » sur 100 questions et a raison 90 fois → `ECE = 0.00`. S'il n'a raison que 60 fois → `ECE = 0.30` (trop confiant).
- Notre EBM fait chuter l'`ECE` de `0.120` → **`0.002 à 0.022`** (jusqu'à **×50 mieux calibré** !).

## 4. `AUROC` (Détection d'erreur / Abstention)
- Probabilité que le modèle donne un score de confiance plus élevé à une bonne réponse qu'à une mauvaise (`0.50` = hasard, `1.00` = détecteur parfait).
- Notre run flagship atteint **`AUROC = 0.9457`** → c'est ce qui rend le routage adaptatif **`EBM → CoT`** ultra-efficace (`97.7%` d'accuracy en économisant `59.4%` des tokens, voir [[06 - Applications Reelles et Agents IA]]).

---
⬆️ Parent : [[04 - Brique 3 - Apprendre sans CoT]] | ➡️ Sœur : [[04b - Pourquoi le Curriculum et le Replay]]
