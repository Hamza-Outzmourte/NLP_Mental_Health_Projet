# P3.3 : classification ascendante hiérarchique

> **Garde-fou éthique (exigence du Groupe 7).** Ce travail est une étude expérimentale de classification de textes (analyse linguistique et thématique globale). Il ne fournit aucun diagnostic médical, aucun profilage individuel et aucun conseil médical automatisé. Les classes `0` et `1` décrivent des textes du corpus, pas l'état de leurs auteurs.

## 1. Objectif
Comparer Ward, Single, Complete et Average avec une distance euclidienne, sur le même échantillon train de
**2000 documents** et dans les mêmes espaces TF-IDF+SVD et Word2Vec. Les clusters sont des structures
géométriques exploratoires, pas des catégories médicales ou des profils psychologiques.

## 2. Protocole
- Split historique vérifié : train=22372, test=5594.
- Corpus prétraité : **régénéré dans un espace privé puis supprimé**.
- TF-IDF existant transformé, SVD 100 dimensions ajustée sur le train uniquement, puis normalisation L2.
- Word2Vec existant, moyenne des mots connus, puis normalisation L2.
- Échantillon commun de 2000 documents train sélectionné sans labels, `random_state=42`.
- Distance exclusivement euclidienne ; Ward respecte donc sa contrainte métrique.
- Un vecteur condensé de **1,999,000 distances**, environ **15.25 Mio**, est construit par représentation et réutilisé par arbre.
- Un arbre est construit par représentation et linkage, puis réutilisé pour k=[2, 3, 4, 5, 6].
- `fcluster(..., criterion="maxclust")` peut produire moins de k groupes en cas d'égalités ; le nombre effectif est toujours vérifié.
- Partition éligible : nombre exact de clusters, au moins 20 documents et 1.0 % dans le plus petit cluster.
- Sélection : silhouette principale ; à moins de 0.005 du maximum, corrélation cophénétique,
  part du plus petit cluster, plus petit k, puis priorité déterministe du linkage.
- Aucun label original n'intervient avant la sélection.

## 3. Qualité des arbres
| Représentation | Linkage | Corrélation cophénétique | Temps arbre (s) |
|---|---|---|---|
| TF-IDF + SVD | Ward | 0.1020 | 0.1114 |
| TF-IDF + SVD | Single | 0.3895 | 0.0906 |
| TF-IDF + SVD | Complete | 0.3290 | 0.1132 |
| TF-IDF + SVD | Average | 0.6567 | 0.1136 |
| Word2Vec | Ward | 0.5511 | 0.1193 |
| Word2Vec | Single | 0.8212 | 0.0913 |
| Word2Vec | Complete | 0.5686 | 0.1225 |
| Word2Vec | Average | 0.9106 | 0.1161 |

La corrélation cophénétique mesure la fidélité de l'arbre aux distances d'origine ; elle ne mesure pas la qualité
sémantique ou clinique des groupes.

## 4. Résultats des coupes
| Représentation | Linkage | k demandé | Clusters effectifs | Nombre exact | Distance basse | Distance haute | Seuil | Égalité | Silhouette | Davies-Bouldin | Calinski-Harabasz | Cluster minimum | Cluster minimum (%) | Cluster maximum | Partition dégénérée | Corrélation cophénétique | Temps arbre (s) | Temps partition (s) | Retenue |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + SVD | Ward | 2 | 2 | True | 8.5084 | 10.8039 | 9.6561 | False | 0.0203 | 2.6421 | 71.5168 | 175 | 8.7500 | 1825 | False | 0.1020 | 0.1114 | 0.0408 | True |
| TF-IDF + SVD | Ward | 3 | 3 | True | 5.6940 | 8.5084 | 7.1012 | False | 0.0169 | 4.9447 | 59.2218 | 175 | 8.7500 | 1161 | False | 0.1020 | 0.1114 | 0.0364 | False |
| TF-IDF + SVD | Ward | 4 | 4 | True | 5.2111 | 5.6940 | 5.4526 | False | 0.0230 | 4.0528 | 46.7015 | 17 | 0.8500 | 1144 | True | 0.1020 | 0.1114 | 0.0370 | False |
| TF-IDF + SVD | Ward | 5 | 5 | True | 4.9649 | 5.2111 | 5.0880 | False | 0.0253 | 5.2199 | 39.6410 | 17 | 0.8500 | 811 | True | 0.1020 | 0.1114 | 0.0361 | False |
| TF-IDF + SVD | Ward | 6 | 6 | True | 4.8078 | 4.9649 | 4.8863 | False | 0.0278 | 5.0959 | 35.1153 | 17 | 0.8500 | 733 | True | 0.1020 | 0.1114 | 0.0364 | False |
| TF-IDF + SVD | Single | 2 | 2 | True | 1.1050 | 1.1269 | 1.1160 | False | 0.0813 | 1.1927 | 20.5665 | 17 | 0.8500 | 1983 | True | 0.3895 | 0.0906 | 0.0415 | False |
| TF-IDF + SVD | Single | 3 | 3 | True | 1.0879 | 1.1050 | 1.0965 | False | 0.0546 | 1.0914 | 10.9167 | 1 | 0.0500 | 1982 | True | 0.3895 | 0.0906 | 0.0410 | False |
| TF-IDF + SVD | Single | 4 | 4 | True | 1.0861 | 1.0879 | 1.0870 | False | 0.0315 | 1.0471 | 7.6770 | 1 | 0.0500 | 1981 | True | 0.3895 | 0.0906 | 0.0410 | False |
| TF-IDF + SVD | Single | 5 | 5 | True | 1.0852 | 1.0861 | 1.0856 | False | 0.0210 | 1.0151 | 6.0756 | 1 | 0.0500 | 1980 | True | 0.3895 | 0.0906 | 0.0409 | False |
| TF-IDF + SVD | Single | 6 | 6 | True | 1.0684 | 1.0852 | 1.0768 | False | 0.0080 | 0.9970 | 5.1041 | 1 | 0.0500 | 1979 | True | 0.3895 | 0.0906 | 0.0410 | False |
| TF-IDF + SVD | Complete | 2 | 2 | True | 1.5880 | 1.6260 | 1.6070 | False | 0.0128 | 11.6700 | 12.8558 | 644 | 32.2000 | 1356 | False | 0.3290 | 0.1132 | 0.0394 | False |
| TF-IDF + SVD | Complete | 3 | 3 | True | 1.5723 | 1.5880 | 1.5802 | False | 0.0127 | 9.4606 | 11.1913 | 76 | 3.8000 | 1280 | False | 0.3290 | 0.1132 | 0.0380 | False |
| TF-IDF + SVD | Complete | 4 | 4 | True | 1.5602 | 1.5723 | 1.5662 | False | 0.0151 | 8.7366 | 21.6186 | 76 | 3.8000 | 978 | False | 0.3290 | 0.1132 | 0.0363 | False |
| TF-IDF + SVD | Complete | 5 | 5 | True | 1.5507 | 1.5602 | 1.5555 | False | 0.0140 | 7.6595 | 17.6989 | 20 | 1.0000 | 958 | False | 0.3290 | 0.1132 | 0.0366 | False |
| TF-IDF + SVD | Complete | 6 | 6 | True | 1.5412 | 1.5507 | 1.5460 | False | 0.0133 | 7.9495 | 15.2388 | 20 | 1.0000 | 958 | False | 0.3290 | 0.1132 | 0.0367 | False |
| TF-IDF + SVD | Average | 2 | 2 | True | 1.3746 | 1.3999 | 1.3873 | False | 0.0813 | 1.1927 | 20.5665 | 17 | 0.8500 | 1983 | True | 0.6567 | 0.1136 | 0.0435 | False |
| TF-IDF + SVD | Average | 3 | 3 | True | 1.3565 | 1.3746 | 1.3655 | False | 0.0646 | 1.8527 | 16.5008 | 17 | 0.8500 | 1964 | True | 0.6567 | 0.1136 | 0.0397 | False |
| TF-IDF + SVD | Average | 4 | 4 | True | 1.3526 | 1.3565 | 1.3546 | False | 0.0516 | 2.0762 | 14.9829 | 17 | 0.8500 | 1942 | True | 0.6567 | 0.1136 | 0.0403 | False |
| TF-IDF + SVD | Average | 5 | 5 | True | 1.3520 | 1.3526 | 1.3523 | False | 0.0432 | 2.3822 | 12.9116 | 17 | 0.8500 | 1925 | True | 0.6567 | 0.1136 | 0.0399 | False |
| TF-IDF + SVD | Average | 6 | 6 | True | 1.3511 | 1.3520 | 1.3516 | False | 0.0398 | 2.4932 | 11.9787 | 17 | 0.8500 | 1904 | True | 0.6567 | 0.1136 | 0.0405 | False |
| Word2Vec | Ward | 2 | 2 | True | 6.5475 | 8.2298 | 7.3887 | False | 0.2037 | 2.7951 | 207.8931 | 519 | 25.9500 | 1481 | False | 0.5511 | 0.1193 | 0.0391 | True |
| Word2Vec | Ward | 3 | 3 | True | 4.3673 | 6.5475 | 5.4574 | False | 0.1879 | 2.4937 | 181.6161 | 168 | 8.4000 | 1481 | False | 0.5511 | 0.1193 | 0.0387 | False |
| Word2Vec | Ward | 4 | 4 | True | 4.3042 | 4.3673 | 4.3358 | False | 0.1946 | 2.1222 | 146.4819 | 17 | 0.8500 | 1481 | True | 0.5511 | 0.1193 | 0.0392 | False |
| Word2Vec | Ward | 5 | 5 | True | 3.1177 | 4.3042 | 3.7110 | False | 0.1058 | 3.0839 | 129.5700 | 17 | 0.8500 | 930 | True | 0.5511 | 0.1193 | 0.0363 | False |
| Word2Vec | Ward | 6 | 6 | True | 2.9898 | 3.1177 | 3.0538 | False | 0.1099 | 3.2163 | 112.3130 | 17 | 0.8500 | 930 | True | 0.5511 | 0.1193 | 0.0371 | False |
| Word2Vec | Single | 2 | 2 | True | 0.7331 | 0.9450 | 0.8391 | False | 0.5123 | 0.3591 | 6.8058 | 1 | 0.0500 | 1999 | True | 0.8212 | 0.0913 | 0.0411 | False |
| Word2Vec | Single | 3 | 3 | True | 0.7175 | 0.7331 | 0.7253 | False | 0.3799 | 0.4419 | 5.2863 | 1 | 0.0500 | 1998 | True | 0.8212 | 0.0913 | 0.0400 | False |
| Word2Vec | Single | 4 | 4 | True | 0.7170 | 0.7175 | 0.7173 | False | 0.3705 | 0.4382 | 5.1275 | 1 | 0.0500 | 1997 | True | 0.8212 | 0.0913 | 0.0404 | False |
| Word2Vec | Single | 5 | 5 | True | 0.7146 | 0.7170 | 0.7158 | False | 0.3549 | 0.4484 | 4.7792 | 1 | 0.0500 | 1996 | True | 0.8212 | 0.0913 | 0.0405 | False |
| Word2Vec | Single | 6 | 6 | True | 0.7098 | 0.7146 | 0.7122 | False | 0.3464 | 0.4441 | 4.8037 | 1 | 0.0500 | 1995 | True | 0.8212 | 0.0913 | 0.0406 | False |
| Word2Vec | Complete | 2 | 2 | True | 1.2673 | 1.3811 | 1.3242 | False | 0.5082 | 0.8713 | 26.8517 | 5 | 0.2500 | 1995 | True | 0.5686 | 0.1225 | 0.0421 | False |
| Word2Vec | Complete | 3 | 3 | True | 1.2352 | 1.2673 | 1.2513 | False | 0.1517 | 2.4972 | 102.8333 | 5 | 0.2500 | 1222 | True | 0.5686 | 0.1225 | 0.0370 | False |
| Word2Vec | Complete | 4 | 4 | True | 1.2134 | 1.2352 | 1.2243 | False | 0.1432 | 2.7844 | 90.9352 | 5 | 0.2500 | 1222 | True | 0.5686 | 0.1225 | 0.0380 | False |
| Word2Vec | Complete | 5 | 5 | True | 1.1693 | 1.2134 | 1.1914 | False | 0.1404 | 3.0181 | 90.7909 | 5 | 0.2500 | 1222 | True | 0.5686 | 0.1225 | 0.0377 | False |
| Word2Vec | Complete | 6 | 6 | True | 1.1597 | 1.1693 | 1.1645 | False | 0.1384 | 2.8244 | 74.8326 | 4 | 0.2000 | 1222 | True | 0.5686 | 0.1225 | 0.0375 | False |
| Word2Vec | Average | 2 | 2 | True | 1.0304 | 1.1429 | 1.0866 | False | 0.4977 | 0.9623 | 29.2163 | 6 | 0.3000 | 1994 | True | 0.9106 | 0.1161 | 0.0415 | False |
| Word2Vec | Average | 3 | 3 | True | 1.0152 | 1.0304 | 1.0228 | False | 0.4930 | 0.6973 | 16.7112 | 1 | 0.0500 | 1994 | True | 0.9106 | 0.1161 | 0.0400 | False |
| Word2Vec | Average | 4 | 4 | True | 0.9839 | 1.0152 | 0.9996 | False | 0.4354 | 0.6292 | 12.7803 | 1 | 0.0500 | 1993 | True | 0.9106 | 0.1161 | 0.0404 | False |
| Word2Vec | Average | 5 | 5 | True | 0.9638 | 0.9839 | 0.9739 | False | 0.4187 | 0.6407 | 27.8541 | 1 | 0.0500 | 1976 | True | 0.9106 | 0.1161 | 0.0405 | False |
| Word2Vec | Average | 6 | 6 | True | 0.9567 | 0.9638 | 0.9603 | False | 0.3975 | 0.6081 | 23.2179 | 1 | 0.0500 | 1975 | True | 0.9106 | 0.1161 | 0.0406 | False |

Les colonnes `Clusters effectifs`, `Nombre exact` et `Égalité` empêchent d'assimiler automatiquement une demande k
à une partition réellement composée de k groupes. Une partition dégénérée est signalée et exclue de la sélection.

![Sélection CAH](../figures/08_selection_cah.png)

## 5. Configurations retenues
- **TF-IDF + SVD** : Ward, k=2, silhouette=0.0203, cluster minimum=175 (8.75 %), corrélation cophénétique=0.1020.
- **Word2Vec** : Ward, k=2, silhouette=0.2037, cluster minimum=519 (25.95 %), corrélation cophénétique=0.5511.

Les silhouettes faibles ne prouvent pas une séparation nette. Les interprétations scientifiques définitives doivent
être validées par les membres du groupe.

## 6. Dendrogrammes tronqués
![Dendrogrammes](../figures/08_dendrogrammes.png)

Les dendrogrammes n'affichent aucun document ni identifiant. Le trait horizontal reprend le seuil calculé entre les
fusions encadrant la coupe. En cas d'égalité des hauteurs, le seuil est marqué ambigu et la limitation est signalée.

## 7. Évaluation externe sur l'échantillon d'ajustement
| Représentation | Linkage | k | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Cluster minimum | Cluster minimum (%) | Cluster maximum | ARI labels | NMI labels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + SVD | Ward | 2 | 2 | 0.0203 | 2.6421 | 71.5168 | 175 | 8.7500 | 1825 | 0.0254 | 0.1135 |
| Word2Vec | Ward | 2 | 2 | 0.2037 | 2.7951 | 207.8931 | 519 | 25.9500 | 1481 | 0.2150 | 0.2659 |

Cette évaluation ARI/NMI est **exploratoire sur les mêmes 2 000 documents ayant servi à construire l'arbre**. Elle
n'est pas une évaluation indépendante sur le test et n'intervient pas dans la sélection.

### Distributions clusters × labels (petits effectifs et valeurs complémentaires masqués)
### TF-IDF + SVD
| Cluster | Label 0 | Label 1 | Total | Label 1 (%) |
|---|---|---|---|---|
| 0 | masqué | <5 | masqué | masqué |
| 1 | 837 | 988 | 1825 | 54.14 |

### Word2Vec
| Cluster | Label 0 | Label 1 | Total | Label 1 (%) |
|---|---|---|---|---|
| 0 | 513 | 968 | 1481 | 65.36 |
| 1 | 496 | 23 | 519 | 4.43 |

Lorsqu'une cellule contient entre 1 et 4 documents, cette cellule, l'autre cellule de la ligne,
le total et le pourcentage sont masqués afin d'empêcher une reconstruction directe par soustraction.

## 8. Profils lexicaux agrégés
Termes présents dans au moins 20 documents train et filtrés selon les règles P3.2. Aucun texte réel n'est publié.

### TF-IDF + SVD
| Cluster | Documents train | Termes agrégés (df ≥ 20) |
|---|---|---|
| 0 | 175 | film, movie, see, great, one, watch, good, character |
| 1 | 1825 | like, want, get, feel, know, life, think, cant |

### Word2Vec
| Cluster | Documents train | Termes agrégés (df ≥ 20) |
|---|---|---|
| 0 | 1481 | know, think, want, honestly, really, drastic, like, legitimately |
| 1 | 519 | know, think, really, like, one, polite, whatnot, say |

## 9. Comparaison contrôlée CAH / K-means
| Scénario | Représentation | CAH linkage | CAH k | K-means k | CAH silhouette | K-means silhouette | CAH ARI labels | K-means ARI labels | CAH NMI labels | K-means NMI labels | CAH cluster min | K-means cluster min | CAH temps (s) | K-means temps (s) | ARI CAH/K-means |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k=3 fixé | TF-IDF + SVD | Complete | 3 | 3 | 0.0127 | 0.0307 | 0.0004 | 0.3731 | 0.0076 | 0.3371 | 76 | 189 | 0.1512 | 0.0441 | -0.0110 |
| sélections internes | TF-IDF + SVD | Ward | 2 | 3 | 0.0203 | 0.0307 | 0.0254 | 0.3731 | 0.1135 | 0.3371 | 175 | 189 | 0.1522 | 0.0450 | 0.2276 |
| k=3 fixé | Word2Vec | Ward | 3 | 3 | 0.1879 | 0.1979 | 0.1637 | 0.3532 | 0.2420 | 0.3652 | 168 | 225 | 0.1580 | 0.0449 | 0.5998 |
| sélections internes | Word2Vec | Ward | 2 | 3 | 0.2037 | 0.1979 | 0.2150 | 0.3532 | 0.2659 | 0.3652 | 519 | 225 | 0.1584 | 0.0453 | 0.5562 |

![Comparaison contrôlée](../figures/08_comparaison_kmeans_cah.png)

- Scénario `k=3 fixé` : les deux méthodes utilisent k=3 sur les mêmes 2 000 documents et le même espace.
- Scénario `sélections internes` : chaque méthode utilise sa configuration retenue sans labels.
- `ARI CAH/K-means` compare les partitions sans dépendre de la numérotation des clusters.
- Les temps CAH incluent la construction de l'arbre réutilisable ; les temps K-means correspondent à un ajustement
  `n_init=20`. Ils décrivent cette exécution contrôlée et non le protocole historique sur tout le train.
- Les résultats historiques P3.2 restent documentés séparément dans `07_kmeans_clustering.md` et ne sont pas remplacés.

## 10. Tests et intégrité
- Tests CAH : **18 réussis** en **0.50 s**.
- Les 37 tests P3.1/P3.2 sont exécutés séparément comme tests de non-régression.
- Nombre réel de clusters, égalités, partitions dégénérées, échantillon sans labels, comparaison contrôlée,
  mémoire, autonomie et confidentialité sont vérifiés.
- Aucun arbre, modèle, matrice de distance, représentation ou affectation individuelle n'est sauvegardé.
- Les 13 artefacts existants sont inchangés.
- Durée totale : **19.85 s**.

## 11. Limites
1. La CAH est quadratique et limitée à un échantillon de 2000 documents.
2. Les égalités de distance peuvent rendre une coupe horizontale ambiguë ou produire moins de k groupes.
3. Single linkage est sensible aux chaînes de points et aux clusters déséquilibrés.
4. Ward optimise une inertie euclidienne ; les autres linkages répondent à des critères différents.
5. La SVD, la moyenne Word2Vec et la normalisation modifient la géométrie des textes.
6. L'évaluation externe porte sur l'échantillon d'ajustement et utilise des labels non documentés officiellement.
7. Les faibles silhouettes ne démontrent pas des thèmes nettement séparés.
8. Les profils lexicaux peuvent refléter des artefacts ou des différences de source.

## 12. Reproduction
```bash
.venv/bin/python -m unittest discover -s tests -p "test_cah_clustering.py" -v
.venv/bin/python src/08_cah_clustering.py
```

Si le corpus prétraité est absent, il est régénéré dans un répertoire privé temporaire puis supprimé.
