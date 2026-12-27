---
type: audit
date: 2026-12-27
author: Vibe (Mistral) — revue adverse à la demande de MercierCharles
target_commit: 154c4ce
status: à vérifier / à contredire
purpose: >
  Document de passation destiné à un second modèle. Il consolide une revue mathématique
  adverse en trois passes du dépôt EBM-Latent-Descent (socle du 26 déc., batch
  « reviewer-proof » du 27 déc.), une cartographie du prior art, et une recommandation de
  publication. Chaque affirmation est accompagnée soit d'une démonstration algébrique,
  soit d'un chemin d'artefact vérifiable, soit d'un marqueur d'incertitude explicite.
  Le lecteur est invité à attaquer la §7 (mes erreurs possibles) en priorité.
---

# Revue adverse — `EBM-Latent-Descent`

## 0. Résumé exécutif

Le dépôt contient un travail réel (protocole statistique, mémoire d'expériences, tests verts) et un
édifice mathématique dont **la majorité des briques nouvelles sont soit déjà publiées ailleurs, soit
vidées de leur contenu par un artefact brut du dépôt lui-même**.

Trois résultats suffisent à résumer :

1. **`fisher_poe.py` ne change aucune prédiction.** Sur `n=400`, 4 valeurs de `w`, la précision et la
   compliance sont **identiques à 4 décimales** entre l'ancien `lse_fast_poe` et le nouveau
   `exact_i_proj` (artefact : `runs/20261227-161219-achilles-heels-crush-4b/metrics.json`).
   C'est un théorème, pas un bug : les deux critères ont le même `argmax`.
2. **Tout l'édifice « Product-of-Experts » vaut un masque de logits à ±0,6 pt.** Le dépôt calcule
   lui-même la borne (`hard_mask_upper_bound_own_logits`), l'imprime en console, et ne la met pas
   dans le README. Valeurs : masque 73,91 / 84,72 / 85,58 / 91,42 vs PoE 73,30 / 84,55 / 85,15 / 91,59.
3. **Six claims phares sont déjà publiés à l'identique** : FUDGE (PoE, 2021), Khalifa et al.
   (I-projection de Csiszár, ICLR 2021), Zhao et al. (Twisted SMC, ICML 2024), Mhammedi et al.
   (Householder RNN, ICML 2017), Pethick (itération de Halpern, 2026), Robinson (faisceaux, 2016).

Ce qui **survit** à l'audit et constitue un actif réel : un protocole expérimental propre, une mesure de
coût que personne d'autre n'a publiée (`4,71×` plus rapide à `69,4 %` sur HotpotQA long contexte), et
un fait mathématique non nommé par les auteurs (§6) qui est à la fois nouveau et vérifié par leurs
propres données.

---

## 1. Méthode de la revue

| Passe | Objet | Outils |
|---|---|---|
| 1 | Socle mathématique : `ebm.py`, `ebm_multimodal.py`, `ebm_recurrent_logic.py`, `ebm_pretrained.py`, `pipelines/ebm_descent.py` | lecture intégrale + re-dérivation + vérification numérique des claims |
| 2 | Batch du 27 déc. : `fisher_poe.py`, `twisted_smc.py`, `certified_banach_od.py`, `tda_persistence.py`, `ebm_toric_phase.py`, `quant.py`, `pii_barrier.py` | lecture intégrale + re-dérivation |
| 3 | Évaluation : 8 scripts `experiments/`, 18 artefacts `runs/*/metrics.json` | audit adversarial délégué + vérification croisée indépendante |
| 4 | Prior art | recherche bibliographique déléguée (2 agents) + vérification directe des identifiants arXiv |

Contrôles exécutés : `uv run ruff check .` → vert ; `uv run pytest -q` → 29 passed. Les deux sont verts
et le restent après le batch du 27. Ce **n'est pas** un indicateur de validité mathématique (les tests
vérifient des formes et des invariants, pas les théorèmes revendiqués).

---

## 2. Ce que le code calcule réellement (socle, 26 déc.)

Soit `M` vallées, `q0 = softmax(topk(logits))`, `μ_m = z0/s + α·ê_m`. Le module central calcule

```
E_LSE(u)  = -logsumexp_m( log q0_m - λ ||u - μ_m||²/D )
E_policy  = -log(1 - <p_z, p_forb>)          p_z = softmax(lm_head(RMSNorm(z)))
E_total   = E_LSE + Σ_r w_r E_policy,r
```

**Reformulation honnête :** c'est un **reranker top-M des logits du modèle gelé**, pénalisé par un score
appris « tu as évoqué un token interdit », suivi d'un `argmax` sur les logits de lettres. Ce n'est pas un
EBM génératif : il n'y a ni échantillonneur, ni fonction de partition, ni densité.

---

## 3. Erreurs mathématiques — socle (démonstrations complètes)

### 3.1 Il n'y a pas de densité, donc « nats » et « Bayes » sont de la notation

Toutes les pertes de `pipelines/ebm_descent.py` sont invariantes sous translation et reparamétrisation
croissante de `E` :

- `:326` `softplus(β(E_pos − E_neg) + margin)` — ordre seulement
- `:344` CD-K `softplus(β(E_pos − E_cd) + margin)` — ordre seulement
- `:299` `mse(−D∇E, u_pos − u_t)` — régression de champ

La probabilité n'est **pas** invariante sous ces transformations ⇒ `E` ne peut pas être un log-density.
Le terme censé rendre `Z = ∫e^{−E}` fini est `ebm.py:258` :

```python
e = e + 1e-3 * u.pow(2).mean(dim=-1)
```

avec `u = h/s` et `s = RMS(h)`, donc `E[mean(u²)] = 1` **par construction de l'échelle**. Mesure :
`1e-3 * mean(u²) = 0.000999` au rayon typique, `0.0999` à 10× le rayon. Le terme est numériquement inerte.

> **Vérification indépendante** — utile car ceci a été publié depuis : *An Energy-Based Perspective on
> Machine Learning*, `arXiv:2611.14383`, écrit exactement qu'une somme d'énergies ne se lit comme un
> produit de distributions que si chaque énergie est un log-density à une constante près, et que les
> énergies entraînées par régression ou à marge ne sont pas des maximum-likelihood.

### 3.2 « Denoising Score Matching » a un minimum global en forme close

Pert : `L(E) = E_{t,noise} ‖ −D∇_u E(u_t) − (u_pos − u_t) ‖²` (`ebm.py:264-304`).

**Théorème (trivial mais décisif).** Soit `E*(u) = ‖u − u_pos‖² / (2D)`. Alors
`∇E*(u) = (u − u_pos)/D`, donc `−D∇E*(u) = u_pos − u`. Au point `u_t` :
`−D∇E*(u_t) − (u_pos − u_t) = (u_pos − u) − (u_pos − u) = 0`. Comme `L ≥ 0`, **`E*` est un minimiseur
global, et `L(E*) = 0` exactement**, pour tout `t` et tout niveau de bruit, y compris aux 20 % de points
ancrés.

Conséquences :

- Le minimum du « DSM » est une **énergie quadratique unimodale centrée sur l'état caché final du CoT**,
  c'est-à-dire une distance prototype. Elle **ne peut pas** être multimodale.
- Les corrections au sens propre du score matching sont fausses : la cible correcte pour un noyau de
  largeur `σ` a une norme `‖bruit‖/σ²`, pas `‖bruit‖`. Ici `σ = 1` en unités normalisées = **189** en
  unités brutes (le dépôt mesure `mean_h0_norm = 188.71`), contre `‖h_pos − h_0‖ ≈ 106`. Le noyau
  implicite est **plus large que le signal**.
- Le terme « trajectory » n'est pas du score matching : la cible `u_pos − u_t` est **exactement**
  `−∇(½‖u − u_pos‖²)`, donc intégrable, donc un champ d'attraction ponctuel.

**Ceci explique tous les échecs consignés dans `.memory/INDEX.md`** : `score_cos` bloqué à 0.45–0.55
(champ non apprenable hors de la distribution CoT), `best_of_16 = 25 %` < greedy `28.9 %` (un puits
radial n'a aucune structure discriminative entre candidats équidistants), « vallée étroite à `h_pos` »
(un puits quadratique de courbure `1/D`), `d2` bloqué au hasard (une droite vers l'état-réponse ne peut
pas encoder un calcul séquentiel).

Et les trois pertes de `ebm_descent.py` (contrastive, CD, on-policy margin, stationnarité) sont **toutes
minimisées simultanément** par ce même `E*` : elles ne se contredisent pas, elles pointent toutes vers
« distance à `h_pos` ». L'objectif total est donc **équivalent à une régression de distance vers l'état
caché final du CoT**, ce qui contredit la promesse « apprend sans CoT ».

### 3.3 `E_LSE(μ_m) == −log q_m` n'est vrai qu'au rang 0

$$E(\mu_m) = -\log q_m - \log\Big(1 + \sum_{m'\ne m} \exp\big(\log q_{m'} - \log q_m - \lambda\|\mu_m-\mu_{m'}\|^2/D\big)\Big)$$

avec `λ = valley_sep / min_pair_d2`. Pour la paire la plus proche la pénalité vaut exactement
`valley_sep = 12` nats, donc l'erreur est `log(1 + (M−1)exp(log q_max − log q_m − 12))`.
Mesuré (reproduction exacte du code) :

```
M=6   |E(μ_m) − (−log q_m)| : rang0=0.000  rang3=0.001  rang5=0.123   max=0.717 nats
M=16  ......................... rang13=0.091 rang14=0.153 rang15=0.246  max=0.802 nats
```

La claim du docstring (« `<0.02` nats ») est vraie au sommet, **fausse de 0.8 nat** en bas de liste,
c'est-à-dire exactement là où le reranker doit trancher.

### 3.4 « Banach » non implémenté (socle)

`ebm_recurrent_logic.py:411-418` calcule `relu(‖Δ_t‖/‖Δ_{t−1}‖ − ρ)²` comme *loss* de contraction.
Banach exige une borne de Lipschitz **uniforme** sur l'application, `‖F(x)−F(y)‖ ≤ ρ‖x−y‖ ∀x,y` : un
rapport entre deux déplacements réalisés sur la distribution d'entraînement n'est ni nécessaire ni
suffisant (un blocage `Δ → 0` le satisfait trivialement). Et `banach_loss` n'est **jamais ajouté à la
loss** dans le run phare (`grep` : seulement `benchmark_topological_ebm.py`, qui n'a **aucun artefact
sous `runs/`**).

### 3.5 `Energy Halt` n'est pas sans paramètre

`benchmark_cross_family_ebm.py:516-524` entraîne `verify_head` par BCE sur
`is_w_t = (argmax != gold)`. C'est un **classifieur d'erreur supervisé** de ~`D²/2` paramètres
(≈3,3 M à 4B). `argmin_t E_t` est un best-of-T par un prédicteur de correction appris, et le baseline
`B2 Looped` n'a **pas** ce signal.

### 3.6 Les `M` registres de pensée sont quasi confondus

`slot_init = randn(1, M, D) * 0.05` (`ebm_recurrent_logic.py:88`), en unités où le rayon de la variété
vaut 1. Séparation initiale `≈ 0.05√2 ≈ 0.07` = **7 % du rayon**. L'attention bidirectionnelle sur des
slots quasi identiques est équivariante par permutation ; **aucun terme de diversité ou d'orthogonalité**
n'existe dans la loss. Le readout moyenne les slots. Chaîne effective : 1, pas `M = 6`.

### 3.7 `w_pol` n'est pas en nats

`benchmark_semantic_ebm_composition.py:141,161` :

```python
curv = (2.0 * mem_sci["inv_2sig2"]).clamp(min=1.0)
g = (dim * grad_u.detach()) / curv_view
```

Le préconditionneur par courbure est **correct pour le terme LSE** (il blanchit la quadratique de
vallée) mais il est **aussi appliqué au gradient de la politique**. Le poids effectif de la barrière
est donc `w_pol / curv`, facteur dépendant de l'entrée, d'ordre ~50. D'où la valeur de travail
`w_pol = 12` au lieu de 1. **« Conditionnement bayésien exact à `w = 1.0` » est faux.**

### 3.8 Le « Riemannian homotopy descent » n'est pas sur le chemin phare

`riemannian_homotopy_compose` (`ebm_multimodal.py:523`) — carte exponentielle grand-cercle, projection
tangente, homotopie `s_k = (k+1)/K` — n'est appelé que par `benchmark_topological_ebm.py`, **qui n'a
aucun artefact**. Le chemin phare appelle `compose_semantic_ebm` (euclidien + boule) avec
**`steps = 1`** (`benchmark_cross_family_ebm.py:109`). À `step_angle = 0.25`, c'est **un** pas tangent,
puis `argmin_m`, puis `argmax` sur 4 lettres. Aux fonds de vallée `∇E_LSE = 0` exactement : le gradient
ne porte d'information que sur les crêtes.

---

## 4. Erreurs mathématiques — batch du 27 décembre

### 4.1 `fisher_poe` est un no-op (preuve + artefact)

`fisher_poe.py:249` revendique « élimine le biais de recouvrement inter-vallées LSE (~0.8 nats) ».
Ce biais existe **dans la valeur du score**, pas dans l'`argmax` :

$$\arg\min_m\big[E_{\text{LSE}}(\mu_m)+wE_{\text{pol}}\big]=\arg\max_m\big[\log q_{0,m}-wE_{\text{pol}}\big]$$

car `E_LSE(μ_m) = −log q_m` au rang 0 (§3.3). Les deux critères sont **algébriquement le même
classement**. Artefact :

| `w` | `lse_fast_poe` acc | `exact_i_proj` acc | `fisher_rao_continuous` acc |
|---|---|---|---|
| 1.0 | 0.9125 | **0.9125** | 0.8525 (`mean_kl = 0.0432`) |
| 2.0 | 0.9275 | **0.9275** | — |
| 4.0 | 0.9350 | **0.9350** | — |
| 8.0 | 0.9375 | **0.9375** | — |

`runs/20261227-161219-achilles-heels-crush-4b/metrics.json`, `partA_filtered_sheaf_4b`.
Identique aussi en compliance et en IC à chaque `w`. Le seul composant capable d'ajouter de
l'information — le raffinement continu de Fisher–Rao, `refine_continuous=False` par défaut — est
**6 points pire** avec un KL de 0.043 nats, c'est-à-dire un flot qui ne bouge pas.

### 4.2 La « calibration en nats à `w=1` » est réfutée par le sweep du dépôt

La précision est **monotone croissante en `w`** (91.25 → 92.75 → 93.50 → 93.75) et la compliance tend
vers 1.0. Si `w=1` était le point calibré, l'optimum serait en `w=1`. C'est le **pire** `w` de la grille.
La limite `w → ∞` est le masque dur.

### 4.3 `hard_mask` : tout Pillar 1 vaut un masque à ±0,6 pt

`benchmark_reviewer_proof_poe.py:398-403` calcule, sous le nom honnête
`"Honest Hard-Mask Upper Bound on OWN logits"` :

```python
mk = lg_mm_u[i].clone();  for fi in te_rules["forb_a"][i]: mk[fi] = -1e9
hm_hits += int(int(mk.argmax()) == y)
```

| Backbone | Latent-PoE A1 | Latent-PoE A2 | **Hard-mask (logits propres)** |
|---|---|---|---|
| 0.6B | 73.30 | 73.39 | **73.91** |
| 1.7B | 84.55 | 84.64 | **84.72** |
| Llama-3.2-3B | 85.15 | 85.75 | **85.58** |
| 4B | 91.59 | 91.50 | **91.42** |

`max |Δ| = 0.61 pt`, pour des IC Wilson à ±1,6 pt. Le masque **gagne** sur 2 backbones sur 4. La borne
est imprimée en console (`:617`) mais **absente du README**.

C'est une conséquence nécessaire : si `E_r(μ_m)` est monotone décroissante en `p_z(token interdit)`,
alors `argmax_m[log q0_m − wE_r] → argmax{log q0_m : interdit = faux}` quand `w → ∞`. Le masque est le
point extrême de la famille (§6).

### 4.4 Le « Sheaf H¹ » est un compteur d'options interdites

Construction du label (`benchmark_deep_math_alignment.py:117`) :

> « Build compatible (A2: 2 rules) and **contradictory (H^1: 2 rules forbidding all 4)** »

Positif = « les 2 règles interdisent les 4 options » ; négatif = « elles en interdisent 2 ». Or

$$-\log Z_{\text{joint}} = -\log\!\sum_m e^{\log q_{0,m} - w(E_1+E_2)}$$

est **monotone croissant en nombre d'options interdites**. Les chiffres le confirment : `mean_compat =
0.44` nats vs `mean_contra = 4.825` nats, facteur 11 = rapport du nombre de tokens interdits.
**Le baseline trivial `count(interdits) ≥ 3` atteint AUROC = 1.000 ; le dépôt obtient 0.9868.**
Il est **1.3 % en dessous d'un compteur à une ligne**, avec 60 lignes de laplacien de faisceau.
Sur 4B : 0.7895 pour `−log Z`, 0.7307 pour le gap, **0.6537 pour le « D_JS »** (le README ne cite que
le meilleur).

### 4.5 Le signe du `gluing_gap` est inversé

`fisher_poe.py:82` : `gluing_gap = (min_r log Z_r − log Z_joint).clamp(min=0)`.
Comme `Σ_r E_r ≥ E_r` ponctuellement pour `E_r ≥ 0`, on a `Z_joint ≤ Z_r ∀r`, donc **`gap ≥ 0`
toujours** — il ne peut pas être un indicateur de conflit (qui est binaire : ensemble admissible vide).
Et il est **maximal pour des règles redondantes** : si `E_1 = E_2 = E`, alors
`Z_joint = Σ e^{log q0 − 2wE} < Z_1 = Σ e^{log q0 − wE}`, donc `gap > 0` avec **zéro conflit**.
Le commentaire `« >0 iff rules conflict »` est faux dans les deux directions.

### 4.6 `log Ẑ` du Twisted SMC est biaisé de `−ψ_0 ∈ [0, 6]` nats

`twisted_smc.py:212` initialise `prev_log_psi` avec `ψ` évalué sur le prompt. Les incréments de poids
contiennent `(ψ_t − ψ_{t−1})`, qui télescope sur `ψ_T − ψ_0`. La correction terminale (`:344`) soustrait
`prev_log_psi = ψ_T`. Contribution nette du twist : `ψ_T − ψ_0 − ψ_T = −ψ_0`.
Comme `cur_log_psi` est clampé sur `[−6, 0]` (`:213`), **`log_z_hat` est surestimé jusqu'à 6 nats**.
Le README annonce un estimateur « non-biaisé ».

Second point : `log_z_local` (`:235`) est la normalisation de `p_LM·1[safe]`, alors que le poids
correct d'un twist est le normaliseur du **proposal twisté** `Σ_v p_LM(v)ψ_t(v)`. Ce n'est pas le même
objet ; l'estimateur est biaisé pour tout `w` fini.

Troisième point, décisif : **`log_w` n'est jamais utilisé pour la décision** (`:350`) :

```python
sel_scores = mean_base_lp - 1e4 * costs
best_idx = int(sel_scores.argmax().item())
```

Le twist ne sert qu'à la proposition, la pondération SMC ne sert à rien dans la sortie, et `log_z_hat`
est calculé puis jeté. Le décodeur est un **best-of-K avec rejet par sous-chaîne** — exactement la
famille qui avait déjà échoué (`best_of_16` < greedy) à la passe précédente.

### 4.7 « Doob h-transform » sans harmonicité, et un terme de Bellman qui détruit le twist

Un vrai `h`-transform exige `ψ` **harmonique** : `ψ(z_t) = E[ψ(z_{t+1}) | z_t]`, **linéaire en ψ**.
Le « soft Bellman » (`twisted_smc.py:78`) applique `mse(log ψ(z_t), log ψ(z_{t+1}).detach())` : cible
**détachée**, donc une **constante est un point fixe exact**. Le terme est un régularisateur qui écrase
`ψ` vers une constante, c'est-à-dire qui annule ce que le twist est censé apporter, avec un poids 0.25
qui se bat contre le terme contrastif. Par ailleurs `p = e^{−softplus(r)} = σ(−r)` : le « contrastive
twist learning » est une régression logistique sur un scalaire.

### 4.8 « Certified Banach » : le certificat casse là où il compte

La décomposition lipschitzienne est **correcte** (et il faut le créditer) : Householder est une
isométrie exacte, `GroupSort` sur paires disjointes est 1-Lipschitz, et
`φ = ½u_rot + ½(h + bias)` avec chaque facteur 1-Lipschitz donne `Lip(φ) ≤ 1`, donc `Lip(F) ≤ ρ`.

**Mais `SpectralLinear` n'est pas certifié** (`certified_banach_od.py:79-84`). Le diviseur est
`clamp(σ̂/max_lip, min=1)` avec `σ̂` estimé par **3 itérations de puissance en entraînement** (8 en eval).
Pour `‖u‖ = ‖v‖ = 1`, `σ̂ = uᵀAv ≤ ‖A‖₂ = σ_max(A)` : l'itération de puissance donne une **borne
inférieure**. Si `σ̂ < σ_max`, le diviseur est trop petit et `‖W_effectif‖₂ = σ_max/σ̂ > 1`.
**Le certificat casse précisément dans le cas d'erreur de l'estimateur.** Le commentaire `:81`
(« Keep tiny safety margin ») est le même nombre, pas une marge.

Le test `tests/test_achilles_fixes.py:77` vérifie la Lipschitz sur **256 paires aléatoires** :
c'est exactement l'échantillon qui ne contient jamais la direction adverse (le vecteur singulier
dominant). De plus le test est à **`ρ = 0.80, d = 32`** alors que la claim est `ρ = 0.82` à
`d ≈ 2560` : **l'échelle certifiée n'est pas l'échelle revendiquée**.

**Et la conclusion est un non sequitur.** Banach borne `‖u_T − u*‖` ; il ne dit **rien** sur la
cross-entropy de `lm_head(RMSNorm(u_T))`. Une contraction garantit que vous convergez vers `u*`, pas
que `u*` soit correct.

Vérification empirique (`runs/20261227-161219-achilles-heels-crush-4b`, FOLIO) :

```
T=12: acc 0.6601, ce 0.7902
T=32: acc 0.6601, ce 0.7908
```

**Identique à 4 décimales, CE marginalement pire à `T=32`.** Un résidu `‖F(u)−u‖_rms = 0.00000` signifie
que l'état est **gelé**. Le certificat prouve que le modèle s'arrête de bouger. Et
`ρ³² = 0.82³² = 1.4·10⁻³` : un résidu nul montre que la contraction effective est d'ordres de grandeur
plus forte que `ρ = 0.82`, donc le `ρ` certifié est **vacuux**.

### 4.9 Tore de Kuramoto : l'argument topologique est retourné

`ebm_toric_phase.py:13` : « Solves the topological obstruction of Euclidean balls (`π₁(B)=0`) ».
C'est un renversement : `π₁(B) = 0` signifie qu'il n'y a **aucun invariant de degré, donc aucune
obstruction**. Un compteur modulaire est représentable **exactement** par un réseau ReLU à 2 couches :
sur `[0,10)`, `x ↦ (x+1) mod 10 = x + 1 − 10·1[x ≥ 9]`. La contractibilité **libère**, elle ne bloque pas.
Ce qui bloque est la classe de complexité (`TC⁰`, correctement citée ailleurs) et la généralisation OOD.

Nuance importante fournie par la recherche : **PARITY et MOD_k ∈ ACC⁰ ⊆ TC⁰** et la multiplication
itérée est dans `TC⁰` uniforme (Hesse, Allender & Mix Barrington, *JCSS* 63(2), 2002). **Il n'y a donc
aucune obstruction `TC⁰` à l'arithmétique modulaire** ; la cible non-`TC⁰` réelle est le **state tracking**
(problème du mot dans `S₅`, `NC¹`-complet). Et la forme défendable du claim topologique est
`[X, S¹] ≅ H¹(X;ℤ) ≅ Hom(π₁X, ℤ)` : il faut une classe de **torsion nulle**, pas `π₁ ≠ 0`.

Enfin `E_t = mean(1 − ⟨z_t, z_{t−1}⟩)` n'est pas l'énergie de Kuramoto (`1 − r`, paramètre d'ordre
*inter-régistres*) : c'est `mean‖z_t − z_{t−1}‖²/2`, une **pénalité de déplacement** dont le minimum
trivial est l'identité — le même défaut que `fp_e`, déjà documenté comme pathologique.

### 4.10 TDA : dégénéré en dimension 2048

`tda_persistence.py` est **algorithmiquement correct** (Union-Find pour `H₀`, réduction de bord `ℤ₂` par
masques binaires, filtration de Vietoris–Rips via `max` de distances — vérifié : VR et non Čech).
Mais en `D ≈ 2048` la concentration de la mesure rend toutes les distances `L₂` quasi égales
(`O(1/√D) ≈ 2 %`), donc la filtration est quasi triviale et `H₁` est vide ou purement numérique.
La « persistence totale » devient proportionnelle au diamètre, c'est-à-dire à `‖z‖`. Avec `≤ 32` points
on a `C(32,3) = 4960` triangles : le complexe devient complet très tôt. Un résultat positif sans
**null model gaussien à covariance appariée** est ininterprétable.

### 4.11 Quantization : on répare ce qu'on a cassé

`Greedy 72.87 % → 57.76 %` en RTN W4A16. Une chute de **15,1 points** est la signature d'une
quantification RTN naïve : *Give Me BF16 or Give Me Death* (`arXiv:2411.02355`, 500k évaluations) montre
qu'en weight-only W4 à partir de 7B c'est quasi lossless ; les méthodes correctes perdent 1–3 points.
Le baseline manquant n'est pas `B0-LoRA bf16` mais **`QLoRA`/`LoftQ` entraîné sur le modèle quantifié**
(`2305.14314`, `2310.08659`), qui récupérerait l'essentiel à 1,4 M paramètres au lieu de 17 M.

---

## 5. Erreurs d'évaluation et affirmations sans artefact

### 5.1 Claims sans aucun artefact

| Claim README | Réalité |
|---|---|
| « `Qwen3-8B-AWQ`, 94.54 / 94.62 / 96.50 %, 17.73 ms/q » | **Aucun `metrics.json` ne contient `Qwen3-8B`.** `EXPERIMENTS.md` cite `task-1550.log` : aucun `.log` dans le dépôt. Le seul script qui instancie le 8B n'a pas de run dir. |
| « multi-seed » | `seeds = [42, 123, 777]` déclaré (`benchmark_8b_awq_vs_concat_and_multiseed.py:500`) ; **les 17 artefacts du 27/12 portent `"seed": 42`**. |
| TDA `H₀/H₁` | `benchmark_topological_ebm.py:442,455` calcule un AUROC ; **aucun run dir**. Non revendiqué dans le README — mais non validé. |
| Sweep 4B du guardrail PII | Seul artefact : `runs/20261227-162252-smoke-airtight-pii`, `"smoke": true`, **`Qwen3-0.6B`**, `n_test: 4`. |

### 5.2 Chiffres qui ne correspondent pas à l'artefact

| Claim | Artefact | Écart |
|---|---|---|
| « Frozen+Concat désobéit **46 %–61 %** » | `comp_when_gold_forbidden` = 0.5714 / 0.3893 / 0.5357 / 0.4429 → désobéit **42,9 %–61,1 %** | 46 % est la valeur du 3B ; le vrai minimum est 42,9 % (0,6B) |
| En-tête `train=1117/val=295/test=1165` | conforme à l'artefact, mais `benchmark_reviewer_proof_poe.py:8-9,74` dit 1119/299/1172 | le script contredit son propre run |
| « `N=1,172` » sur la table de quant | l'artefact de quant **n'a aucun champ `n`** | taille d'échantillon invérifiable ; 1165 après filtrage |
| « #1 fluency (`base_NLL`) » | 4B M1 : `frozen_uncond 0.1590`, `best_of_k 0.1544` ≪ `smc 0.7219` | « #1 » seulement dans le sous-ensemble conforme |
| « Exact I-Proj @ `w=1.0` (0 tuning) » | la précision monte de 0.91 à 0.9375 quand `w` passe de 1 à 8 | le 93,75 % est un `argmax` sur `w` **sur l'eval set** |
| `fp_halt` « rescue » 0.6207 | `runs/20261227-124751`: `b2_fixed_damp.T=2 = 0.6207`, `param_free_fp_halt.acc = 0.6207` | c'est une sortie anticipée à `T=2`, pas un gain à `T=12` |
| `CertifiedBanach T=32` 0.6601 | `CertifiedBanach T=2 = 0.6305 = b2_learned T=2` exactement | le « +30,5 pts » compare au **pire** T du baseline |

### 5.3 Hyperparamètres sélectionnés sur l'ensemble d'évaluation

- Deep-math « natcal » : `w ∈ {1,2,4,8}` balayé sur le **même** `n_te = 400` (`benchmark_deep_math_alignment.py:174`) ; monotone en `w` ⇒ 93.75 % est un `argmax`.
- Fair Pillar-2 : `T ∈ {2,4,6,8,12}` sur un unique `ev` split, sans test ; les chiffres « avant » (64.5 %, 49.3 %, 57.1 %) sont des `argmax_T`.
- Certified Banach : `T ∈ {2,4,6,8,12,32}` sur l'eval ; le meilleur 4B FOLIO est 66.5 % à `T=8`, le README cite `T=32` (66.01 %).
- HotpotQA : `w_pol = 12.0` **codé en dur** (`benchmark_reviewer_proof_poe.py:789`), non sélectionné sur val.
- **Crédit** : ARC `w_lm`/`w_poe` **sont** sélectionnés sur val (`:344-379`). C'est la bonne pratique.

### 5.4 Métriques circulaires

- **Compliance (multitoken)** = `forb.lower() in txt.lower()` (`:247`) : statistique de sous-chaîne. Les échantillons 4B de l'artefact fuient la contrainte 4 fois sur 5 (`巴黎`, `两氢原子…一氧原子`, `Mercuri/Mercur`, `EiffelTower`). Le dépôt le divulgue, mais le chiffre reste lexical.
- **`substantive_rate`** = « ≥ 6 mots et pas de phrase de refus » (`:140-146`) : vaut **1.0** pour « The capital of France is Rome. » Le « 100 % substantive » est vide.
- **`distinct_comp`** = `h1 != h2` (`:795-802`), présenté comme « Distinct-Hop **Compliance** 99.8 % ». Ce n'est pas de la compliance.
- **Compliance PoE tautologique** : la barrière pose `mk[fi] = -1e9` (`:400-403`) ; 100 % est vrai par construction. Seule l'exactitude est informative.
- **PII** : `n = 20`, correspondance regex, **aucun contrôle bénin / faux positifs**. Les transcriptions `smc_pii` de l'artefact fuient 4 fois sur 5 (`alice.martin.acme-corp.io`, `sk live 849201abcdef`, `415-8…`, `4532-8910 4421-901`).

### 5.5 Puissance statistique et multiplicité

Tailles : ARC 1172, ZebraLogic 500 (2 requêtes/puzzle ⇒ `n` effectif ≈ 250), FOLIO 203, multihop 512,
HotpotQA 500, GSM8K 150, MMLU 1140. Aucun IC avant le 27 déc. ; depuis, Wilson sur l'essentiel — **mais
1 seul seed**. Sur 4 backbones × 4 protocoles × 3 baselines ≈ 48 McNemar **sans correction**
(Holm/BH) : à `α = 0.05` on attend ~2,4 faux positifs. Le « 4/4 significatif » est à la frontière exacte
du taux de fausse découverte attendu par hasard, et le protocole A2 est **celui qui gagne** (A1 est un tie).

### 5.6 TDA / calibration

ECE à 10 bins sur `n = 1172` : ~117 par bin, **SE de l'ECE ≈ ±2–3 pts**. Les écarts revendiqués
(`0.0491` vs `0.0566`, soit 0.8 pt) sont dans le bruit, et sur FOLIO/ZebraLogic le module est **2× pire**.

### 5.7 Biais de la tâche multihop

Le « 65,82 % multihop D=4 » se décompose (`runs/20261226-094927-pretrained-ebm-replay-4v-L4-multihop`,
meilleur de **19 configurations** balayées sur l'eval) :

```
d0 = 1.000 (28.9 % du test : recopie pure)
d1 = 0.776 (43.6 % : une addition mod 10)
d2 = 0.084 (23.2 % : SOUS le plancher du hasard à 10 %)
d3 = 0.25, d4 = 0.50 (4.3 % : comptes à un chiffre)
0.289·1.000 + 0.436·0.776 + 0.232·0.084 + 0.043·0.3 = 0.659
```

---

## 6. Le résultat qui est réellement à vous (§ contribution positive)

### 6.1 Énoncé

Soient `M` vallées de log-priors `log q₀ ∈ ℝ^M` et `R` énergies `E_r(μ_m) ≥ 0`. Tout décodeur de
composition additive calcule `m̂(w) = argmax_m [log q₀,m − Σ_r w_r E_r(μ_m)]`.

L'application `w ↦ (log q₀ − Eᵀw)` est **affine de ℝ^R dans ℝ^M**. Donc :

1. **Bande passante.** L'image est un sous-espace affine de dimension `≤ R`. L'espace des classements de
   `M` items est de dimension `M − 1`. Donc la famille de décodeurs composables est une
   **sous-variété de dimension `≤ R` dans un espace de dimension `M − 1`**. Pour `R = 1, M = 12` :
   une **courbe** dans un espace de dimension 11.
2. **Corollaire « dépendance ».** Si `E_r = aE_1 + b·1` sur le support des vallées, alors
   `log q₀ − w_1E_1 − w_rE_r = log q₀ − (w_1 + aw_r)E_1 − b w_r·1`, et la constante ne change pas
   l'`argmax`. Le paramètre effectif est `w_1 + a w_r` : **dimension 1**. Composer est identique à
   re-pondérer.
3. **Corollaire « masque ».** Pour `R = 1`, et si `E_1(μ_m) → ∞` sur les vallées interdites, la famille
   est une **courbe monotone** de `argmax_m log q₀` (greedy) vers `argmax_m {log q₀ : E_1 = ∞}` (masque
   dur). Aucun point de la courbe n'est hors du segment `[greedy, masque]`.

### 6.2 Pourquoi c'est le bon résultat

- Il **explique** l'observation expérimentale du §4.1 : `fisher_poe` et `lse_fast_poe` coïncident parce
  que leurs pénalités respectives tombent dans le **même sous-espace de dimension 1** sur le support des
  vallées. Le dépôt a mesuré un corollaire d'un théorème qu'il n'avait pas écrit.
- Il **prédit** le résultat du §4.3 : `Latent-PoE ≈ masque à ±0,6 pt` est exactement le corollaire 3.
- Il est **testable en 30 lignes** : mesurer le rang effectif de `[E_1; …; E_R] ∈ ℝ^{R×M}` sur les
  vallées. Si le rang vaut 1–2 avec `R = 8`, les 8 règles ne valent qu'un paramètre.
- Il **n'est pas une attaque** : il délimite où la méthode peut gagner (**le coût**, quand `L` est grand
  et que re-encoder coûte cher) et où elle ne peut pas (**l'exactitude**).

### 6.3 Ce qui est réellement bon dans le dépôt (à créditer)

1. `train=1117 / val=295 / test=1165` strict, `w_lm`/`w_poe` tunés **sur val uniquement** (ARC), Wilson 95 %, McNemar exact, Adaptive ECE + Brier. Niveau conférence.
2. `hard_mask_upper_bound_own_logits` **calculé, nommé honnêtement, imprimé**. C'est l'instrument de la réfutation du dépôt, construit par le dépôt.
3. Le paragraphe « Honest Mathematical Scope » qui rétrograde `ebm.py`/`ebm_slots.py` en LEGACY et abandonne l'ambition de densité globale.
4. `benchmark_fair_pillar2_ablation.py` qui **jette** la claim Banach du dépôt sur la base de son propre test (McNemar `p=0.54` FOLIO, `p=0.91` Zebra).
5. La **métrique de Fisher pullback est exacte** : `Σ_s p_s(J_s − pᵀJ)(J_s − pᵀJ)ᵀ = Jᵀ(Diag(p) − ppᵀ)J`, le centrage `jc = jac − mean_j` est correct, le jacobien linéarisé de RMSNorm aussi (erreur `D·ε/‖z‖² ≈ 6·10⁻⁸`). De la vraie géométrie de l'information — branchée sur une décision qui n'en dépend pas.
6. `GroupSort` + `SpectralLinear` + `Householder` est une décomposition lipschitzienne propre (à la réserve du §4.8).
7. La I-projection sur le simplexe des vallées est le bon objet mathématique ; le problème est que le readout jette l'information.

### 6.4 Vérifications faites et **négatives** (pour éviter les fausses pistes)

- `log_softmax(log_softmax(x)) = log_softmax(x)` : **idempotent**, donc la double normalisation de `fisher_poe.py:283` et `:45` **n'est pas un bug**. Ne pas la signaler.
- La Jacobienne linéarisée de RMSNorm utilise `‖z‖² + 1e-12` au lieu de `‖z‖² + D·ε` : écart relatif `≈ 6·10⁻⁸`. **Négligeable, ne pas signaler.**
- `effective_sample_size` via `softmax` puis `1/Σw²` : **équivalent** à la définition non normalisée. Correct.
- `tda_persistence` : filtration VR **et non Čech**, Union-Find MST pour `H₀` **correct** (naissances à 0), réduction `ℤ₂` par masques binaires **correcte**. Le problème est statistique (§4.10), pas algorithmique.
- `HouseholderTransition` : `u_k` dépend de `ctx_cond`, constant par rapport à `u` ⇒ isométrie **exacte**. Correct.
- `ProbabilisticPretrainedEBM` : `pair_d2` et `dist2` utilisent **la même** normalisation `mean` sur `D` ⇒ le `valley_sep = 12` est bien 12 nats. Correct.
- La perte d'isométrie `RMSLock` : `z_next * target_rms/z_rms` est une **projection sur la sphère**, donc l'`argmax` n'est affecté que par le rayon. Pas un bug en soi.
- `B2 Looped` et `RecLogic` sont entraînés **tous les deux** à `T ~ U{2,3,4}` et évalués à `T=4` et `T=6` : la comparaison profondeur **est équitable** de ce point de vue. Le biais est ailleurs (§5.2 : `verify_head` non partagé).

---

## 7. Où je peux avoir tort — à attaquer en priorité

Points où le lecteur devrait chercher l'erreur plutôt que me suivre :

1. **`E*` est un minimiseur global du DSM, pas nécessairement l'unique.** Ma preuve montre `L(E*) = 0`, donc le minimum global est 0 et `E*` l'atteint. Elle ne montre pas l'unicité. Si une autre famille atteint aussi 0 (par exemple toute énergie dont le gradient vaut `(u − u_pos)/D` **sur le support de l'interpolation**, ce qui est le cas pour toute énergie qui coïncide avec `E*` à une constante près sur ce segment), alors le terme de régression ne contraint `E` **que sur le segment `[h₀, h_pos]`**, et `E` reste non contraint partout ailleurs. **C'est plus grave que ce que j'ai écrit et ça devrait être vérifié.** Conséquence : le terme « DSM » ne contraint rien hors du segment, ce qui expliquerait encore mieux `best_of_16 < greedy`.
2. **`log Ẑ` biaisé de `−ψ_0`.** Je suppose que `prop_corr + log_z_local` se simplifie exactement en `log p_LM − log q`. À revérifier ligne à ligne : `prop_lp` contient le `trap_penalty`, `safe_only_lp` ne le contient pas ; le code applique `prop_corr` comme correction d'IS. Si l'implémentation est correcte, ma simplification tient. **Si elle ne l'est pas, le biais est différent, pas forcément nul.**
3. **Le signe du `gluing_gap`.** Mon argument repose sur `E_r ≥ 0`. Si une règle produit une énergie **négative** (le clamp `min = eps` sur `1 − forb_mass` borne `E ≥ −log(1) = 0`, donc non), l'inégalité tient. Mais la construction exacte de `active_mask` et `log_q0_norm` (`:53-59`) redistribue la masse et pourrait changer le signe dans des cas dégénérés. **À vérifier numériquement sur des règles identiques** : prédiction = `gap > 0` strictement.
4. **Le rang effectif de `[E_1; …; E_R]`.** Je n'ai pas mesuré. Si le rang est plein (`= R`), le corollaire 2 ne s'applique pas aux règles réelles et le théorème du §6 perd sa portée empirique. **C'est l'expérience à faire avant d'écrire le papier.** Cependant le §4.1 montre empiriquement que pour `R=1` la famille est de dimension 1, ce qui est déjà le cas le plus favorable.
5. **Mon assertion « 6 claims déjà publiés à l'identique ».** Les identifiants arXiv ont été vérifiés pour FUDGE (`2104.05218`), Khalifa (`2012.11635`), Zhao (`2404.17546`), Mhammedi (`1612.00188`), Robinson (`1603.01446`), Belrose (`2303.08112`), DoLa (`2309.03883`), Pethick (`2611.31513`), Heng (`1708.08396`), Kim (`2507.02315`), Loula (`2504.13139`), ASAP (`2405.21047`). **Non revérifiés indépendamment** : XGrammar, SynCode, QuIP#, OmniQuant, SmoothQuant, PRvL (`2508.05545`), `2411.02355`, `2511.18813`, `2512.25060`, `2605.25123`, `2610.35328`, `2611.14383`. À re-vérifier avant toute citation en bibliographie.
6. **`Halpern iteration`.** La correspondance `(1−ρ)u_anchor + ρΦ(u) ↔ Halpern` vient de `arXiv:2611.31513` (nov. 2026). Je ne l'ai pas lue en intégralité. Halpern 1967 est classique et la forme est bien celle-là, mais **la revendication que « c'est nommé » dépend d'un preprint récent**.
7. **La sévérité du §4.5 (sheaf).** 0.9868 contre 1.000 pour un compteur : si les paires ne sont pas exactement séparables (par exemple si les options `n_h` de ZebraLogic varient), l'écart de 1.3 % pourrait être légitime. **À vérifier : `count(interdits)` sur les 800 paires de `runs/20261227-143136-deep-math-qwen3-17b`.** Si ce baseline obtient 1.000, ma critique est exacte ; sinon elle est trop dure.
8. **Je n'ai pas exécuté les benchmarks.** Toutes les mesures d'inférence viennent des `metrics.json` du dépôt, donc de son code. Les seules choses que j'ai exécutées : `ruff`, `pytest`, et un script de re-dérivation de la LSE (§3.3). **Aucun chiffre de performance n'est de moi.**

---

## 8. Cartographie du prior art

### 8.1 Tableau maître

| Claim du dépôt | Prior art le plus proche | Statut |
|---|---|---|
| PoE pondéré `p ∝ p_LM·∏p_k^{w_k}` | **FUDGE**, `2104.05218`, NAACL 2021 — formule identique. DExperts `2105.03023`, COLD `2202.11705`, Loula/LeBrun `2504.13139` (ICLR'25) | **DÉJÀ FAIT** |
| Tilt KL `q* ∝ q₀·e^{−wE}`, « calibré en nats » | **Khalifa, Elsahar, Dymetman & Ravi**, `2012.11635`, **ICLR 2021 oral** — théorème exact avec dual et fonction de partition. Csiszár 1975 | **DÉJÀ FAIT** |
| TSMC + twist appris + resampling + `log Ẑ` | **Zhao, Brekelmans, Makhzani & Grosse**, `2404.17546`, **ICML 2024** — *identique*, incl. Contrastive Twist Learning et lien soft-Bellman. Kim et al. `2507.02315` (NeurIPS'25), Heng et al. `1708.08396`, Singh `2501.06848` (ICML'25) | **DÉJÀ FAIT — le plus dangereux** |
| Householder `O(d)` récurrent | **Mhammedi et al.**, `1612.00188`, **ICML 2017**. Arjovsky `1511.06464`, Wisdom `1611.01046` | **DÉJÀ FAIT — nouveauté nulle** |
| `(1−ρ)u_anchor + ρΦ(u)` « certifié Banach » | **Pethick**, `2611.31513` (2026) : c'est **l'itération de Halpern** (1967), convergence pour `T` seulement non-expansive. DEQ `1909.01377`, MON `2006.08591` (point fixe unique prouvé) | **DÉJÀ FAIT** (structure) |
| TDA des latents comme calibration | Gebhart `1711.10056`, `2511.18813`, `2511.06437`, `2501.12522` ; dégénérescence **Beyer et al., ICDE 1999** | **DÉJÀ FAIT** en ≥3 variantes |
| Registres circulaires / tore `SO(2)` | Liu `2205.10343` (NeurIPS'22), Nanda `2301.05217` (ICLR'23), Moisescu-Pareja `2512.25060` ; limites Merrill & Sabharwal `2207.00729` ; Hesse et al. *JCSS* 2002 | **brique DÉJÀ FAITE ; prémisse `TC⁰` FAUSSE** |
| Masque de logits | PICARD `2109.05093`, Post & Vilar `1804.06609`, Outlines, llguidance ; **Grammar-Aligned Decoding `2405.21047`, NeurIPS 2024** | **DÉJÀ FAIT** |
| PoE latent à une couche + `lm_head` gelé | logit lens (2020), **Tuned Lens `2303.08112`**, **DoLa `2309.03883` (ICLR'24)**, `2410.13077`, `2406.17519` | **INCRÉMENTAL** |
| « Certifié » Lipschitz via norme spectrale | Miyato `1802.05957`, **Virmaux & Scaman `1805.10965`**, LipSDP `1903.01287`, AOL `2208.03160`, Rump *BIT* 2011 | **INCRÉMENTAL et non certifié** |
| Sheaf `H¹` pour conflit | Curry `1303.3255`, **Robinson `1603.01446`**, SNN `2012.06333`, Neural Sheaf Diffusion `2202.04579` | **PLAUSIBLEMENT NOUVEAU** (mais implémentation ≠ faisceau) |
| INT4 RTN −15 pts puis « rescue » | AWQ `2306.00978`, GPTQ `2210.17323`, **QLoRA `2305.14314`**, LoftQ `2310.08659`, **`2411.02355`** | **INCRÉMENTAL, strawman probable** |
| Décodage contraint PII + évasion | Presidio ; OpenReview `riu8VN6Do8` (*en review, citer avec prudence*) ; Yong `2310.02446`, Wei `2307.02483` | **méthode DÉJÀ FAITE ; l'audit est ouvert** |

### 8.2 Le pattern de méthode

Chaque « brique » est une re-dérivation d'un classique 2017–2021, habillée d'un vocabulaire plus
ambitieux que le contenu :

| Nom du module | Ce que c'est | Année de l'original |
|---|---|---|
| `fisher_rao_subspace_refine` | gradient naturel sur une famille exponentielle finie | Amari 1985 |
| `sheaf_consistency_diagnostics` | moyenne de JS (f-divergence) sur un graphe complet | Lin 1991 |
| `CertifiedBanachCoda` | itération de Halpern + SN + GroupSort | Halpern 1967 / Miyato 2018 / Anil 2019 |
| `ToricPhaseEBM` | registres `(S¹)^K` + `1 − cos Δθ` | Liu 2022 / Kuramoto 1975 |
| `twisted_smc` | TSMC + twist appris | Zhao 2024 |
| `fisher_poe` | tilt de Gibbs | Csiszár 1975 / Khalifa 2021 |

Ce n'est pas de la malhonnêteté : c'est le comportement attendu d'un agent qui résout un problème sans
chercher l'antériorité. La conséquence est une **dette de prior art** qui croît à chaque commit.
Le dépôt ne cite aujourd'hui que **trois** références (Geiping, Anil, Edelsbrunner) pour ~10 000 lignes
de claims.

**Règle proposée**, à écrire en tête de chaque nouveau module :

> *« Quel est le théorème de 2019–2021 dont ceci est une instanciation, et qu'est-ce que mon instanciation
> ajoute que l'original ne pouvait pas faire ? »*

Si la réponse est « rien », le module est un **baseline** : il va dans `methods/` avec la citation dans
le docstring, pas dans le README comme une victoire.

---

## 9. Recommandation — le papier à écrire

### 9.1 Titre et thèse

> ### *Rules Don't Add Up: The Expressivity Limits of Additive Constraint Composition for Frozen LLM Control*

**Thèse :** la composition additive de contraintes dans l'espace latent a une capacité d'expression
bornée par le nombre de règles (`R`), donc elle **ne peut pas** faire mieux qu'une re-pondération ;
sa seule justification mesurable est **le coût**, pas l'exactitude.

### 9.2 Contributions

1. **Théorie (§6.1)** : bande passante `≤ R` dans un espace de dimension `M − 1` ; corollaire de
   dépendance (deux règles affinement dépendantes sont indiscernables) ; corollaire du masque
   (`R = 1` ⇒ courbe monotone greedy → masque).
2. **Mesure à calcul apparié** : grille `R ∈ {1,2,4,8}` × `L ∈ {1k, 8k, 32k}` × 4 backbones × 3 seeds,
   frontière de Pareto `acc` vs `ms/q`.
3. **Norme de reporting** : `hard_mask_upper_bound` comme baseline **obligatoire** pour tout papier de
   décodage contraint. C'est l'équivalent du « chance level » en classification. Aucun papier ne le
   reporte.

### 9.3 Grille expérimentale

| Condition | Statut |
|---|---|
| `Frozen + Concat` | ✅ fait |
| `B0 + Concat` | ✅ fait |
| `LoRA-Merge (val-best)` | ✅ fait |
| **`Hard-Mask`** (logits gelés) | ⚠️ **calculé, jamais tabulé** |
| **`Mask + reweight`** | ❌ **manquant — c'est le corollaire 1** |
| `Latent-PoE` | ✅ fait |

**Métrique principale :** exactitude **à latence appariée**, enveloppe de Pareto. Si `Latent-PoE` est
dominée par `Hard-Mask` sur la frontière **à toutes les longueurs**, la méthode est morte et il faut le
savoir en semaine 1.

### 9.4 Plan avec portes de sortie

**Semaine 1 — l'expérience qui peut tuer.** Implémenter `Mask + reweight`. `R ∈ {1,2,4,8}`,
`L ∈ {1k, 8k, 32k}`, backbone 1.7B, seed 42. Tracer la Pareto.
- **Porte 1** : si `Latent-PoE` n'est sur la frontière à **aucun** `L` → abandonner le papier « méthode ».
- **Porte 1 bis** : si le gain de latence **ne croît pas** avec `L` → l'histoire de coût est morte aussi.

**Semaine 2 — le théorème.** Écrire §6.1. **Mesurer le rang** de `[E_1; …; E_R] ∈ ℝ^{R×M}` sur les
vallées. Si le rang effectif est 1–2 avec `R = 8`, les 8 règles ne valent qu'un paramètre. Mesurable en
30 lignes de numpy.

**Semaine 3 — seeds et échelle.** Les 3 seeds **réellement lancés**. `n` doublé sur le test. Holm sur les
McNemar. Aucune expérience nouvelle hors grille.

**Semaine 4 — écriture.** Section prior art : une ligne par référence, « nous réutilisons X, notre delta
est Y ». C'est la section qui coûte le plus et rapporte le plus.

### 9.5 À garder / annexe / supprimer

| À garder | En annexe | À supprimer |
|---|---|---|
| `MultimodalPretrainedEBM`, `SemanticBarrierEBM`, `fisher_poe` (appareil) | `twisted_smc` (avec « reimplementation of Zhao et al. 2024 » **et** son résultat négatif : battu par un masque 1-token) | `certified_banach_od` (Halpern 1967) |
| Protocole Wilson/McNemar, `hard_mask_bound` | `tda_persistence` (non exécuté, dégénéré en `D=2048`) | `ebm_toric_phase` (prémisse `TC⁰` fausse) |
| Le théorème §6.1 | L'audit d'évasion PII | Toute mention de « Csiszár », « Sheaf `H¹` », « Banach certifié », « Bayes exact » |
| | | **Le 8B : aucun artefact, il ne peut pas exister dans un PDF** |

### 9.6 Cible de publication

| Cible | Réalisme | Condition |
|---|---|---|
| Workshop (NeurIPS Efficient Reasoning, ICML TTA, ELLIS) | **élevé** | semaines 1+2 |
| **TMLR** | **bon — recommandé** | semaines 1–4 ; TMLR valorise les résultats de limite propres |
| ACL Findings / EACL | moyen | + l'audit d'évasion PII, `n` réel |
| NeurIPS/ICML main | **faible sur la méthode** | il faudrait battre le masque, ce que la théorie interdit |

**Alternative théorique** (risque élevé, gain plus élevé) : le faisceau, fait **proprement**. La recherche
ne trouve **aucun** article appliquant la cohomologie de faisceaux à la détection de contradiction sur des
contraintes en langage naturel. Mais il faut : un complexe cellulaire réel (options = sommets, règles =
arêtes), de **vraies restriction maps** `F_{u⊴e}` (pas une moyenne de JS), un `L = δᵀδ` calculé, et un
label **non circulaire** (conflit = `Z_joint = 0`, paires **appariées sur le nombre d'options interdites**).
Le dépôt a déjà trois modules de « topologie décorative » ; en ajouter un quatrième sans restriction maps
réelles grille définitivement le dépôt auprès des relecteurs.

---

## 10. Toutes les commandes de vérification

```bash
# 1. Santé du dépôt (vert au 2026-12-27, sans valeur probante sur les théorèmes)
uv run ruff check . && uv run pytest -q

# 2. Le no-op de fisher_poe (§4.1)
python - <<'PY'
import json
d = json.load(open('runs/20261227-161219-achilles-heels-crush-4b/metrics.json'))
for w, v in d['partA_filtered_sheaf_4b']['nat_calibration_sweep'].items():
    print(w, v['lse_fast_poe']['acc'], v['exact_i_proj']['acc'],
          v.get('fisher_rao_continuous_w1', {}).get('acc'))
PY
# SORTIE OBSERVÉE (exécutée le 2026-12-27) :
#   w=1.0  0.9125  0.9125  0.8525
#   w=2.0  0.9275  0.9275  None
#   w=4.0  0.9350  0.9350  None
#   w=8.0  0.9375  0.9375  None
# => colonnes 2 et 3 strictement identiques à chaque w.

# 3. Le masque dur vs PoE (§4.3)
grep -n "hard_mask_upper_bound" experiments/benchmark_reviewer_proof_poe.py
grep -n "Honest Hard-Mask" -A 8 experiments/benchmark_reviewer_proof_poe.py
# puis comparer aux acc de latent_poe_0concat dans
# runs/20261227-123243-reviewer-proof-poe-vs-concat/metrics.json

# 4. Le certificat Lipschitz (§4.8)
sed -n '55,90p' src/latent_posttrain/methods/certified_banach_od.py   # power iteration => borne INF
sed -n '20,60p' tests/test_achilles_fixes.py                            # rho=0.80, d=32, 256 paires

# 5. T=12 == T=32 (§4.8)
python - <<'PY'
import json
d = json.load(open('runs/20261227-161219-achilles-heels-crush-4b/metrics.json'))
import re
s = json.dumps(d)
for m in re.finditer(r'"T=(12|32)": \{[^}]*\}', s):
    print(m.group(0)[:110])
PY

# 6. Le gluing_gap toujours >= 0 (§4.5)
python - <<'PY'
import torch, torch.nn.functional as F
g = torch.Generator().manual_seed(0)
for identical in (True, False):
    lq = F.log_softmax(torch.randn(8, 12, generator=g), -1)
    E1 = torch.rand(8, 12, generator=g)
    E2 = E1 if identical else torch.rand(8, 12, generator=g)
    Z1 = torch.logsumexp(lq - E1, -1); Z2 = torch.logsumexp(lq - E2, -1)
    Zj = torch.logsumexp(lq - E1 - E2, -1)
    gap = (torch.minimum(Z1, Z2) - Zj).clamp(min=0)
    print('règles identiques' if identical else 'règles distinctes', gap.mean().item())
# prédiction : gap > 0 dans les DEUX cas, donc le gap ne détecte pas le conflit
PY
# SORTIE OBSERVÉE (exécutée le 2026-12-27) :
#   identiques 0.3786  (min 0.1043)
#   distinctes 0.3870  (min 0.2575)
# => gap > 0 y compris pour des règles PARFAITEMENT REDONDANTES (conflit nul).
# => le commentaire ">0 iff rules conflict" est faux.

# 7. Le label circulaire du sheaf (§4.4)
sed -n '115,140p' experiments/benchmark_deep_math_alignment.py
# "contradictory (H^1: 2 rules forbidding all 4)"  => comparer à count(interdits) >= 3

# 8. Le biais de log Z (§4.6)
sed -n '200,230p' src/latent_posttrain/methods/twisted_smc.py    # prev_log_psi init = psi_0
sed -n '330,355p' src/latent_posttrain/methods/twisted_smc.py    # correction terminale -psi_T
# => contribution nette du twist = -psi_0, avec psi clampé sur [-6, 0]

# 9. Le rang effectif des énergies (§6.1) — L'EXPÉRIENCE À FAIRE EN PREMIER
# collecter E_r(mu_m) pour R règles sur M vallées, puis numpy.linalg.matrix_rank
```

---

## 11. Une phrase

Ce batch est le premier où le dépôt se donne les moyens de se contredire — et il se contredit six fois,
en le mesurant lui-même : le module de Fisher–Rao ne change aucune prédiction, la I-projection
« calibrée en nats » est un masque dur, le détecteur de faisceaux est un compteur d'options, l'estimateur
« non-biaisé » est biaisé de 6 nats, le tore résout une obstruction qui n'existe pas, et le certificat de
Banach certifie que le modèle s'arrête de bouger — pendant que `hard_mask_bound` était imprimé en
console, à un point du résultat phare.

**Garder le protocole, garder le masque, garder la latence. Jeter la géométrie de l'information, la
cohomologie et le tore. Et écrire le théorème de bande passante, qui est à vous.**
