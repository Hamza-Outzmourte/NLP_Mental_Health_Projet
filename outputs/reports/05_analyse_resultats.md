# Tâche 6 : analyse des résultats et interprétation

> **Garde-fou éthique (exigence du Groupe 7).** Ce travail est une étude expérimentale de classification de textes (analyse linguistique et thématique globale). Il ne fournit aucun diagnostic médical, aucun profilage individuel et aucun conseil médical automatisé. Les classes `0` et `1` décrivent des publications publiques, pas l'état de leurs auteurs.

Tous les chiffres ci-dessous proviennent de l'exécution réelle du pipeline (`04_classification_eval.py`).
Jeu de test : **5594 textes** (split stratifié 80/20, `random_state=42`), une seule évaluation par
combinaison (pas de validation croisée) : les différences de moins d'environ 1 point sont à interpréter avec prudence.

## 1. Tableau comparatif (trié par F1 macro)
| Rang (F1 macro) | Représentation | Modèle | Accuracy | Precision (classe 1) | Precision (macro) | Recall (classe 1) | Recall (macro) | F1 (classe 1) | F1 (macro) | Temps entraînement (s) | Temps prédiction (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TF-IDF | Régression logistique | 0.9146 | 0.9263 | 0.9150 | 0.8988 | 0.9144 | 0.9124 | 0.9145 | 0.1895 | 0.0085 |
| 2 | BoW | Régression logistique | 0.9078 | 0.9224 | 0.9084 | 0.8884 | 0.9076 | 0.9050 | 0.9077 | 1.2546 | 0.0065 |
| 3 | Word2Vec | Régression logistique | 0.9053 | 0.8894 | 0.9057 | 0.9234 | 0.9054 | 0.9061 | 0.9052 | 0.1649 | 0.0014 |
| 4 | TF-IDF | MultinomialNB | 0.8804 | 0.8183 | 0.8939 | 0.9747 | 0.8814 | 0.8897 | 0.8796 | 0.0567 | 0.0139 |
| 5 | TF-IDF | KNN (k=5, cosinus) | 0.8736 | 0.8929 | 0.8747 | 0.8461 | 0.8733 | 0.8689 | 0.8734 | 0.0136 | 7.1315 |
| 6 | Word2Vec | KNN (k=5, cosinus) | 0.8581 | 0.7871 | 0.8792 | 0.9776 | 0.8593 | 0.8721 | 0.8563 | 0.0070 | 2.6690 |
| 7 | BoW | MultinomialNB | 0.8575 | 0.7877 | 0.8777 | 0.9747 | 0.8587 | 0.8713 | 0.8559 | 0.0154 | 0.0032 |
| 8 | BoW | KNN (k=5, cosinus) | 0.8203 | 0.7604 | 0.8363 | 0.9299 | 0.8215 | 0.8367 | 0.8185 | 0.0053 | 9.8263 |
| 9 | Word2Vec | GaussianNB | 0.8003 | 0.7449 | 0.8146 | 0.9072 | 0.8014 | 0.8180 | 0.7984 | 0.0436 | 0.0109 |

![Comparaison des performances](../figures/05_comparaison_performances.png)

Meilleure combinaison : **TF-IDF x Régression logistique** (F1 macro = 0.9145,
accuracy = 0.9146). Moins bonne : **Word2Vec x GaussianNB**
(F1 macro = 0.7984, accuracy = 0.8003).

## 2. Comparaison des représentations : Word2Vec, TF-IDF, BoW
F1 macro moyen sur les trois modèles : TF-IDF (0.8892) > BoW (0.8607) > Word2Vec (0.8533).

| Modèle | BoW | TF-IDF | Word2Vec |
|---|---|---|---|
| Bayes naïf | 0.8559 | 0.8796 | 0.7984 |
| KNN | 0.8185 | 0.8734 | 0.8563 |
| Régression logistique | 0.9077 | 0.9145 | 0.9052 |

*(F1 macro par combinaison)*

- **TF-IDF vs BoW.** TF-IDF pondère les mots par leur rareté et atténue les mots très fréquents. Avec le Bayes naïf, l'écart
  TF-IDF - BoW est de +0.0237 ; avec le KNN, de +0.0549 ;
  avec la régression logistique, de +0.0068.
- **Word2Vec vs représentations creuses.** Word2Vec résume chaque texte en 100 dimensions (moyenne des vecteurs de mots) :
  l'ordre des mots et la longueur sont perdus et la moyenne dilue les mots rares mais décisifs. En contrepartie, la
  représentation est dense et compacte. Avec le Bayes naïf gaussien, l'écart Word2Vec - TF-IDF est de
  -0.0811 ; avec le KNN, de -0.0171 ;
  avec la régression logistique, de -0.0092.
- **Lecture.** Le gain apporté par le vecteur dense dépend du modèle : le KNN profite de la proximité cosinus entre vecteurs
  denses (comparer à BoW : +0.0378), alors que `GaussianNB` suppose des
  dimensions indépendantes et gaussiennes, hypothèse peu réaliste pour des moyennes de vecteurs Word2Vec.

## 3. Comparaison des modèles : Naïve Bayes, KNN, régression logistique
F1 macro moyen sur les trois représentations : Régression logistique (0.9091) > KNN (k=5, cosinus) (0.8494) > Bayes naïf (0.8446).

- **Régression logistique** : écart avec le Bayes naïf de +0.0518 (BoW), +0.0349 (TF-IDF),
  +0.1068 (Word2Vec) en F1 macro. Un modèle linéaire apprend un poids par mot (ou par dimension), sans
  hypothèse d'indépendance entre variables.
- **Naïve Bayes** : entraînement quasi instantané, mais l'hypothèse d'indépendance conditionnelle des mots est forte.
  `MultinomialNB` suppose des comptes (BoW, TF-IDF) ; `GaussianNB` est utilisé sur Word2Vec car les composantes sont négatives.
- **KNN** (k=5, cosinus, recherche exhaustive) : pas d'entraînement, mais chaque prédiction compare le texte à tous les
  textes d'entraînement. Temps de prédiction sur le test : BoW : 9.8 s, TF-IDF : 7.1 s, Word2Vec : 2.7 s. Le KNN subit la malédiction de la dimension sur les
  matrices creuses de 20 000 termes au maximum (BoW, TF-IDF), où les distances deviennent peu discriminantes. Dans cette
  expérience, le KNN est le moins bon en BoW (F1 macro 0.8185) et gagne +0.0549 avec la pondération TF-IDF.

## 4. Analyse des erreurs du meilleur modèle (TF-IDF x Régression logistique)
Sur 5594 textes de test : **198 faux positifs** (texte de classe `0` prédit `1`) et **280 faux négatifs**
(texte de classe `1` prédit `0`), soit un taux d'erreur de 8.54 %.

### 4.1 Erreurs selon la longueur du texte
| Quartile de longueur | min lemmes | max lemmes | textes | taux d'erreur (%) |
|---|---|---|---|---|
| Q1 (plus courts) | 1 | 14 | 1405 | 10.68 |
| Q2 | 15 | 34 | 1394 | 10.76 |
| Q3 | 35 | 80 | 1411 | 8.15 |
| Q4 (plus longs) | 81 | 2458 | 1384 | 4.55 |

Le taux d'erreur est de 10.68 % pour le quartile des textes les plus courts et de
4.55 % pour celui des plus longs. Les textes courts fournissent peu de mots pour décider, ce qui
est une explication plausible (non vérifiée par une expérience dédiée). Rappel (cf. EDA) : la classe `1` est plus longue en médiane
que la classe `0`, donc la longueur est elle-même corrélée à l'étiquette.

### 4.2 Exemples de faux positifs (classe réelle 0, prédit 1)
- (longueur : 108 lemmes) « think hit ghost deer im driving dads house am morning im older road goes county dad lives in ive driven road mom im drivers permit many times would say im decent driving age drove illegally since im driving road parallel deer infested forest deer jumped front [...] »
- (longueur : 24 lemmes) « people care die someone recently committed redflag comments photos like amazing hate see go literally people ones bullied redflag yet seem care damage done »
- (longueur : 264 lemmes) « im sick of vent im sick myself im sick nothing matter theres someone better me im sick people thinking im strong talented sociable happy opinion cannot that im sick feeling like life lie im sick feeling like words actions own better version never be yet time i [...] »

### 4.3 Exemples de faux négatifs (classe réelle 1, prédit 0)
- (longueur : 158 lemmes) « situationbonjour jai ans et depuis longtemps lenvie de redflagr pourtant je ne suis pas hyper triste douleur de jai fais une tentative il moins dun et aprs avoir pris du recul je suis rendu compte que ce passage lacte tait juste un moyen de dire famille que ja [...] »
- (longueur : 163 lemmes) « thought may helpfula good friend showed poem desiderata go placidly amid noise haste remember peace may silence far possible without surrender good terms persons speak truth quietly clearly listen others even dull ignorant story avoid loud aggressive persons v [...] »
- (longueur : 3 lemmes) « dead assrip mothafuckasssss »

*(Échantillon aléatoire reproductible, extraits tronqués ; il illustre des cas et ne représente pas toutes les erreurs.)*

Lecture prudente de ces exemples (à relire si le tirage change) : certains faux positifs sont rédigés comme des textes de
détresse, ce qui est compatible avec une étiquette `0` douteuse (bruit d'étiquetage) ou avec une frontière floue entre classes.
Sans annotation experte, il est impossible de trancher. Un des faux négatifs est rédigé en **français**, alors que le corpus est
annoncé comme anglais : l'EDA n'a pas mesuré la part de textes non anglais, et un vocabulaire anglais ne les représente pas.

### 4.4 Bruit d'étiquetage et artefacts de collecte
- **Textes d'enquête / recrutement** (repérage heuristique par mots-clés, cf. EDA) : 3 textes de test de classe `1` en
  contiennent, dont 0 sont mal classés par ce modèle. Parmi les erreurs, 0 faux négatifs et 0 faux positifs
  portent un marqueur. Les échantillons étant petits, aucune conclusion statistique n'est possible : ce repérage ne prouve ni
  n'écarte l'effet du bruit d'étiquetage.
- **Jeton `redflag`** : présent dans 21.5 % des textes de test de classe `1` et 0.8 % de ceux de classe `0`.
  Taux d'erreur du modèle : 4.52 % sur les 619 textes contenant `redflag`, contre 9.05 % sur les
  4975 autres. Il y a 16 faux négatifs et 12 faux positifs contenant `redflag`.
- **Ablation (TF-IDF x régression logistique sans le jeton `redflag`, vectoriseur ré-ajusté sur le train)** :
  accuracy 0.9122 (référence avec le jeton : 0.9146), F1 macro 0.9122
  (référence : 0.9145), soit -0.0023 d'accuracy et -0.0023 de F1 macro.
  Le retrait du jeton change le F1 macro de -0.0023 : le modèle l'utilise donc, mais il n'explique qu'une
  petite part de sa performance. Cette mesure vaut pour ce modèle et ce split uniquement. Elle ne modifie pas le tableau principal.

## 5. Limites méthodologiques
1. **Un seul split 80/20** : pas de validation croisée ni d'intervalle de confiance ; les écarts faibles ne sont pas significatifs.
2. **Pas d'optimisation d'hyperparamètres** : valeurs imposées ou par défaut (`k=5`, `max_iter=1000`, `max_features=20000`,
   `epochs=10` pour Word2Vec). Les classements peuvent évoluer avec un réglage.
3. **Word2Vec entraîné sur ~22 000 textes** : corpus de taille modeste ; des vecteurs pré-entraînés sur un grand corpus
   pourraient changer la comparaison avec TF-IDF. La moyenne des vecteurs ignore l'ordre des mots.
4. **Corpus déjà pré-nettoyé en amont** (minuscules, ponctuation retirée, apostrophes supprimées) : certaines contractions et
   mots collés (`sadi`, `lonelyi`) n'ont pas pu être restaurés et polluent le vocabulaire.
5. **Étiquettes issues de la provenance des publications** (forum de détresse ou non) et non d'une annotation experte : le
   modèle peut apprendre des marqueurs de source (style, longueur, jeton `redflag`, thèmes) plutôt qu'une « détresse » au sens
   clinique. Les scores élevés ne démontrent donc pas une capacité à évaluer l'état d'une personne.
6. **Résidus HTML supprimés** (`br`, `amp`, `nbsp`) : presque exclusivement présents en classe `0`, ils auraient constitué un
   raccourci artificiel. `redflag` a été conservé (choix documenté) et son effet est mesuré en 4.4.
7. **Usage** : étude expérimentale de classification de textes. Aucun diagnostic, profilage individuel ni conseil médical
   automatisé ne doit en être tiré.
