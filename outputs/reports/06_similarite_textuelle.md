# Tâche P3.1 : similarité textuelle entre documents

> **Garde-fou éthique (exigence du Groupe 7).** Ce travail est une étude expérimentale de classification de textes (analyse linguistique et thématique globale). Il ne fournit aucun diagnostic médical, aucun profilage individuel et aucun conseil médical automatisé. Les classes `0` et `1` décrivent des textes du corpus, pas l'état de leurs auteurs.

## 1. Objectif
Comparer la similarité cosinus de représentations **TF-IDF** et **Word2Vec** déjà entraînées par le pipeline.
Cette expérience mesure une proximité entre vecteurs textuels ; elle ne mesure ni une proximité entre personnes,
ni un état psychologique, ni une probabilité médicale.

## 2. Similarité cosinus
Pour deux vecteurs $x$ et $y$ :

$$\operatorname{cos}(x,y)=\frac{x \cdot y}{\lVert x\rVert_2\,\lVert y\rVert_2}$$

TF-IDF mesure surtout le recouvrement lexical pondéré. Word2Vec représente chaque document par la moyenne des
vecteurs de ses mots connus et peut rapprocher des formulations au vocabulaire différent. La moyenne Word2Vec
ignore cependant l'ordre des mots et peut diluer des termes importants. Un vecteur de norme nulle est déclaré
**non représentable** : aucun score ne lui est attribué.

## 3. Protocole reproductible
- Artefacts locaux rechargés : `tfidf_vectorizer.joblib`, `word2vec.model`, `split_ids.joblib`.
- Corpus prétraité : **régénéré dans un répertoire privé puis supprimé**.
- Aucun appel à `fit` ou `fit_transform`, aucun réentraînement.
- Split vérifié par égalité ordonnée des identifiants : train = **22372**, test = **5594**.
- Banque : **2000 documents train**, requêtes : **500 documents test**.
- Échantillonnage stratifié identique pour les deux représentations, `random_state=42`.
- Chevauchement train/test : **0 document**.
- Calcul par blocs de 64 requêtes ; matrice maximale d'un bloc : 64 × 2000.
- `top_k=5` ; égalités départagées par l'ordre déterministe des références.
- Aucun texte, identifiant ou voisin réel n'est exporté.

### Distribution des échantillons
| Ensemble | Classe 0 | Classe 1 | Total |
|---|---|---|---|
| Références train | 1010 | 990 | 2000 |
| Requêtes test | 253 | 247 | 500 |

## 4. Phrases fictives
| Code | Phrase fictive | Après prétraitement | TF-IDF valide | Word2Vec valide |
|---|---|---|---|---|
| A | The student plans a quiet walk in the park after class. | student plan quiet walk park class | True | True |
| B | After class, the student plans a calm walk through the park. | class student plan calm walk park | True | True |
| C | A learner schedules a peaceful outdoor stroll when lessons end. | learner schedule peaceful outdoor stroll lesson end | True | True |
| D | A small robot sorts blue blocks on a factory table. | small robot sort blue block factory table | True | True |
| E | The student does not plan a quiet walk in the park after class. | student not plan quiet walk park class | True | True |
| F | [chaîne vide] | [vide] | False | False |
| G | qzxvplm brontaf glimbrax | qzxvplm brontaf glimbrax | False | False |

### Scores réellement mesurés
| Relation testée | Paire | TF-IDF | Word2Vec |
|---|---|---|---|
| Proximité lexicale | A–B | 0.7786 | 0.9739 |
| Paraphrase | A–C | 0.0000 | 0.7484 |
| Sans rapport | A–D | 0.0000 | 0.6020 |
| Effet de la négation | A–E | 0.9433 | 0.9901 |
| Texte vide | A–F | non calculable | non calculable |
| Hors vocabulaire | A–G | non calculable | non calculable |

![Matrices fictives](../figures/06_matrice_similarite_fictive.png)

Les résultats peuvent être contre-intuitifs : ils reflètent les vocabulaires et géométries appris sur ce corpus.
Ils ne permettent pas d'affirmer qu'une représentation est systématiquement supérieure à l'autre.

## 5. Couverture du corpus échantillonné
| Représentation | Références représentables | Références nulles | Couverture références (%) | Requêtes représentables | Requêtes nulles | Couverture requêtes (%) |
|---|---|---|---|---|---|---|
| TF-IDF | 1998 | 2 | 99.90 | 500 | 0 | 100.00 |
| Word2Vec | 1998 | 2 | 99.90 | 500 | 0 | 100.00 |

Les proportions sont calculées séparément sur 2000 références et 500 requêtes.
Les vecteurs nuls sont comptés mais exclus des scores moyens et des diagnostics de voisinage.

## 6. Résultats agrégés
| Représentation | requêtes totales | requêtes valides | références totales | références valides | k effectif | requêtes utilisées | comparaisons de labels | top-1 moyen | top-1 médian | top-1 P05 | top-1 P95 | moyenne top-k | même label top-1 (%) | même label top-k (%) | référence aléatoire (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF | 500 | 500 | 2000 | 1998 | 5 | 500 | 2500 | 0.2307 | 0.2156 | 0.1385 | 0.3963 | 0.1904 | 78.8000 | 76.4400 | 50.0066 |
| Word2Vec | 500 | 500 | 2000 | 1998 | 5 | 500 | 2500 | 0.9492 | 0.9614 | 0.8713 | 0.9882 | 0.9439 | 80.4000 | 79.0800 | 50.0066 |

- Le **top-1** est le meilleur score parmi les références valides.
- La **moyenne top-k** agrège les 5 meilleurs scores par requête, lorsque des références valides existent.
- Le taux « même label » est calculé sur les voisins disponibles et comparé à une référence aléatoire qui tient
  compte de la distribution des labels dans la banque valide.
- Ce taux est un **diagnostic exploratoire non clinique**. Il ne prouve ni qualité sémantique, ni validité médicale.

![Distribution](../figures/06_distribution_similarites.png)

## 7. Comparaison appariée sur le sous-ensemble commun
| Mesure | TF-IDF | Word2Vec |
|---|---|---|
| Références valides communes | 1998.0000 | 1998.0000 |
| Requêtes valides communes | 500.0000 | 500.0000 |
| Top-1 moyen | 0.2307 | 0.9492 |
| Moyenne top-5 | 0.1904 | 0.9439 |
| Même label top-1 (%) | 78.8000 | 80.4000 |
| Même label top-5 (%) | 76.4400 | 79.0800 |

- Corrélation de Pearson entre les meilleurs scores : **-0.2107** (500 requêtes).
- Accord top-1 : **6.80 %**.
- Jaccard@5 moyen : **0.0831**.

L'accord top-1 est la proportion de requêtes dont le premier voisin de référence est identique. Jaccard@5
est la moyenne de $|A\cap B|/|A\cup B|$ entre les ensembles de 5 voisins des deux représentations.
Les indices restent en mémoire et ne sont jamais publiés.

![Comparaison appariée](../figures/06_comparaison_tfidf_word2vec.png)

Sur cet échantillon, **Word2Vec** obtient le top-1 moyen le plus élevé. Il s'agit d'un résultat mesuré,
pas d'une preuve de supériorité générale. Les différences peuvent provenir du recouvrement lexical, de la moyenne
Word2Vec, des artefacts du corpus ou de l'échantillonnage.

## 8. Tests et intégrité
- Tests `unittest` exécutés automatiquement : **21**, tous réussis en **2.38 s**.
- Calcul direct et par blocs comparés sur de petites matrices.
- Équivalence dense/creux, vecteurs nuls, égalités, top-k excessif et banque invalide testés.
- Sous-ensemble commun et reproductibilité des agrégats testés.
- Empreintes des trois artefacts avant/après : **inchangées**.
- Durée totale de cette exécution : **12.04 s**.

## 9. Limites
1. La similarité dépend du prétraitement et du vocabulaire appris sur le train.
2. TF-IDF favorise le recouvrement lexical et représente mal certaines paraphrases.
3. La moyenne Word2Vec perd l'ordre, la structure et l'importance relative des mots.
4. Les meilleurs scores dépendent d'une banque échantillonnée de 2000 documents.
5. Le taux de même label dépend de labels dont la signification officielle exacte reste non vérifiée.
6. Les labels et similarités peuvent refléter des différences de source ou des raccourcis lexicaux.
7. Aucun voisin réel n'est publié ; l'interprétation qualitative repose uniquement sur les phrases fictives.

## 10. Reproduction
Depuis la racine, avec `data/mental_health.csv` et les artefacts locaux déjà générés :

```bash
python -m unittest discover -s tests -p "test_text_similarity.py" -v
python src/06_text_similarity.py
```

Si `outputs/data_preprocessed.csv` est absent, le script le régénère dans un répertoire privé temporaire,
le charge en mémoire puis le supprime automatiquement. Le corpus brut et les artefacts restent locaux et ignorés par Git.
