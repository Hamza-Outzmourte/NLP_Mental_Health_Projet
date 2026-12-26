# P3.2 : classification non supervisée K-means

> **Garde-fou éthique (exigence du Groupe 7).** Ce travail est une étude expérimentale de classification de textes (analyse linguistique et thématique globale). Il ne fournit aucun diagnostic médical, aucun profilage individuel et aucun conseil médical automatisé. Les classes `0` et `1` décrivent des textes du corpus, pas l'état de leurs auteurs.

## 1. Objectif
Comparer K-means sur TF-IDF réduit et Word2Vec sans utiliser les labels pendant l'entraînement ou la sélection de $k$.
Les clusters décrivent une structure géométrique expérimentale du corpus ; ils ne constituent ni des profils
psychologiques, ni des catégories médicales, ni une classification de personnes.

## 2. Protocole
- Split vérifié : train = **22372**, test = **5594**.
- Corpus prétraité : **régénéré dans un espace privé puis supprimé**.
- TF-IDF existant rechargé, puis `TruncatedSVD(n_components=100, random_state=42)` ajusté sur le train uniquement.
- Word2Vec existant rechargé ; documents représentés par moyenne des vecteurs de mots.
- Les deux représentations sont normalisées en norme L2 avant K-means.
- K-means standard utilise la **distance euclidienne** avec `n_init=20`. La normalisation ne transforme pas
  cette méthode en spherical K-means.
- Les bibliothèques numériques sont limitées à **un thread** pendant l'expérience pour renforcer la reproductibilité.
- Valeurs comparées : $k \in [2, 3, 4, 5, 6]$.
- Entraînement sur tous les documents train valides.
- Silhouette, Davies-Bouldin et Calinski-Harabasz sur le même échantillon non supervisé de **2000** documents train communs.
- Stabilité : ARI entre les affectations obtenues avec les graines [42, 43, 44].
- Critère prédéfini : silhouette maximale ; dans une tolérance de 0.005, stabilité moyenne,
  taille minimale des clusters, puis plus petit $k$.
- Les labels ne sont utilisés qu'après la sélection, pour ARI, NMI et tableaux agrégés sur le test.
- Les inerties ne sont jamais comparées directement entre les deux espaces vectoriels.

## 3. Couverture
| Représentation | Train total | Train valide | Train exclu | Couverture train (%) | Test total | Test valide | Test exclu | Couverture test (%) |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + SVD | 22372 | 22355 | 17 | 99.92 | 5594 | 5591 | 3 | 99.95 |
| Word2Vec | 22372 | 22356 | 16 | 99.93 | 5594 | 5591 | 3 | 99.95 |

Les vecteurs nuls sont exclus de l'entraînement et de l'évaluation. Le sous-ensemble commun comprend
**22355 documents train** et **5591 documents test**.

## 4. Sélection de k sur le train
| Représentation | k | Inertie | Silhouette train | Davies-Bouldin | Calinski-Harabasz | Stabilité ARI moyenne | Stabilité ARI minimum | Cluster minimum | Cluster minimum (%) | Cluster maximum | Durée (s) | Retenu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + SVD | 2 | 18182.4883 | 0.0227 | 2.6983 | 74.2671 | 0.3251 | -0.0123 | 2102 | 9.4028 | 20253 | 1.0575 | False |
| TF-IDF + SVD | 3 | 17543.0254 | 0.0295 | 4.3104 | 73.1915 | 0.9936 | 0.9905 | 2080 | 9.3044 | 11211 | 1.5540 | True |
| TF-IDF + SVD | 4 | 17335.3125 | 0.0208 | 5.1926 | 56.9062 | 0.7515 | 0.6276 | 2066 | 9.2418 | 8821 | 2.8729 | False |
| TF-IDF + SVD | 5 | 17140.6816 | 0.0218 | 4.8718 | 49.6754 | 0.9889 | 0.9837 | 1523 | 6.8128 | 8161 | 5.1435 | False |
| TF-IDF + SVD | 6 | 16972.8223 | 0.0258 | 4.2596 | 44.2664 | 0.7603 | 0.6964 | 191 | 0.8544 | 8146 | 5.5350 | False |
| Word2Vec | 2 | 3592.7307 | 0.2019 | 2.6692 | 246.5311 | 0.9974 | 0.9962 | 6775 | 30.3051 | 15581 | 1.4470 | False |
| Word2Vec | 3 | 3319.0706 | 0.1977 | 2.5292 | 214.9173 | 0.9979 | 0.9969 | 2504 | 11.2006 | 14064 | 1.8791 | True |
| Word2Vec | 4 | 3213.6343 | 0.1947 | 2.1832 | 172.5774 | 0.9992 | 0.9989 | 211 | 0.9438 | 13732 | 4.5271 | False |
| Word2Vec | 5 | 3128.8564 | 0.1613 | 2.7073 | 148.1514 | 0.9959 | 0.9939 | 207 | 0.9259 | 12162 | 9.0453 | False |
| Word2Vec | 6 | 3065.4441 | 0.0518 | 2.9579 | 130.1915 | 0.9898 | 0.9851 | 199 | 0.8901 | 7970 | 8.2675 | False |

![Sélection de k](../figures/07_selection_k.png)

Configurations retenues :
- **TF-IDF + SVD : k=3** ;
- **Word2Vec : k=3**.

Pour Word2Vec, **k=2 maximise la silhouette**
(0.2019). **k=3 est retenu** avec une silhouette de
0.1977, car l'écart de 0.0042 reste inférieur à la
tolérance prédéfinie de 0.005 et sa stabilité ARI moyenne est supérieure
(0.9979 contre 0.9974
pour la configuration de silhouette maximale).

La sélection résulte des critères internes du train et ne force ni le nombre de labels binaires, ni les quatre thèmes
éducatifs initiaux. Les **faibles silhouettes, particulièrement pour TF-IDF**, ne prouvent pas que les clusters sont
nettement ou parfaitement séparés. Les interprétations définitives doivent être validées par le groupe.

## 5. Évaluation finale sur le test
| Représentation | k retenu | Documents test valides | Documents test exclus | ARI externe | NMI externe | Silhouette test | Documents silhouette test |
|---|---|---|---|---|---|---|---|
| TF-IDF + SVD | 3 | 5591 | 3 | 0.3230 | 0.3066 | 0.0314 | 2000 |
| Word2Vec | 3 | 5591 | 3 | 0.3383 | 0.3602 | 0.1999 | 2000 |

### Comparaison sur le sous-ensemble commun
| Représentation | k retenu | Documents communs | ARI commun | NMI commun |
|---|---|---|---|---|
| TF-IDF + SVD | 3 | 5591 | 0.3230 | 0.3066 |
| Word2Vec | 3 | 5591 | 0.3383 | 0.3602 |

ARI et NMI mesurent seulement le recouvrement exploratoire avec les labels existants, dont la signification officielle
reste non vérifiée. Ils ne constituent aucune validation clinique.

## 6. Distributions agrégées clusters × labels
### TF-IDF + SVD
| Cluster | Label 0 | Label 1 | Total | Label 1 (%) |
|---|---|---|---|---|
| 0 | 496 | 1 | 497 | 0.20 |
| 1 | 2012 | 695 | 2707 | 25.67 |
| 2 | 317 | 2070 | 2387 | 86.72 |

### Word2Vec
| Cluster | Label 0 | Label 1 | Total | Label 1 (%) |
|---|---|---|---|---|
| 0 | 887 | 2698 | 3585 | 75.26 |
| 1 | 584 | 12 | 596 | 2.01 |
| 2 | 1354 | 56 | 1410 | 3.97 |

Aucun identifiant, texte ou membre individuel de cluster n'est exporté.

## 7. Profils lexicaux agrégés
Seuls les termes présents dans au moins **20 documents train** et passant un filtre prudent sont publiés.
Ils servent à formuler des hypothèses de lecture, pas à nommer automatiquement les clusters.

### TF-IDF + SVD
| Cluster | Documents train | Termes agrégés (df ≥ 20) |
|---|---|---|
| 0 | 2080 | movie, film, see, character, one, watch, story, great |
| 1 | 11211 | get, like, want, fuck, post, know, say, guy |
| 2 | 9064 | feel, want, get, know, life, like, think, cant |

### Word2Vec
| Cluster | Documents train | Termes agrégés (df ≥ 20) |
|---|---|---|
| 0 | 14064 | know, think, want, honestly, really, drastic, bearable, legitimately |
| 1 | 2504 | one, think, heartbreaking, really, know, blur, intensely, worthwhile |
| 2 | 5788 | know, think, asap, like, really, want, say, jokingly |

![Profils agrégés](../figures/07_profils_clusters.png)

## 8. Projection 2D agrégée
![Densités et centroïdes](../figures/07_clusters_projection.png)

La figure affiche des contours de densité et des centroïdes. Aucune coordonnée individuelle n'est enregistrée ou publiée.
TF-IDF utilise les deux premières composantes SVD ; Word2Vec utilise une PCA ajustée sur le train uniquement pour la visualisation.

## 9. Tests et intégrité
- Tests `unittest` : **16 réussis** en **3.97 s**.
- Reproductibilité, sélection sans labels, absence d'ajustement sur le test, vecteurs nuls, tailles des clusters,
  métriques, stabilité, permutation des clusters et intégrité des artefacts sont contrôlés.
- Aucun modèle K-means, SVD ou PCA n'est sauvegardé.
- Les **13 artefacts existants** sont inchangés.
- Durée totale : **60.85 s**.

## 10. Limites
1. K-means minimise une inertie euclidienne et suppose des groupes approximativement convexes.
2. La réduction SVD et la normalisation modifient la géométrie TF-IDF.
3. La moyenne Word2Vec ignore l'ordre et la portée des négations.
4. La silhouette est estimée sur 2000 documents, pas sur toutes les paires du train.
5. La stabilité dépend des graines et de `n_init=20`.
6. Les termes dominants peuvent refléter des artefacts ou des différences de source.
7. Les labels externes sont binaires et leur définition officielle exacte reste non vérifiée.
8. Aucun texte réel n'est publié ; les hypothèses lexicales doivent être relues et validées humainement.

## 11. Reproduction
```bash
.venv/bin/python -m unittest discover -s tests -p "test_kmeans_clustering.py" -v
.venv/bin/python src/07_kmeans_clustering.py
```

Si le corpus prétraité est absent, il est régénéré dans un répertoire privé temporaire puis supprimé. Aucun nouvel
artefact de modèle n'est conservé.
