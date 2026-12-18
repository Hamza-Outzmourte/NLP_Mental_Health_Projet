# Tâche 3 : qualité sémantique du modèle Word2Vec

> **Garde-fou éthique (exigence du Groupe 7).** Ce travail est une étude expérimentale de classification de textes (analyse linguistique et thématique globale). Il ne fournit aucun diagnostic médical, aucun profilage individuel et aucun conseil médical automatisé. Les classes `0` et `1` décrivent des publications publiques, pas l'état de leurs auteurs.

## Configuration
- Modèle : `gensim.models.Word2Vec`, **skip-gram** (`sg=1`), `vector_size=100`, `window=5`, `min_count=2`, `epochs=10`, `seed=42`, `workers=1` (reproductibilité).
- Corpus d'entraînement : **22372 textes du jeu d'entraînement uniquement** (le jeu de test n'a jamais été vu).
- Vocabulaire appris : **21650 mots**. Couverture du jeu de test : **96.89 %** des jetons.
- Représentation d'un document : moyenne des vecteurs de ses mots connus (documents sans mot connu : vecteur nul ; train = 16, test = 3).

## Plus proches voisins (similarité cosinus)
| Thème | Mot sondé | 8 plus proches voisins |
|---|---|---|
| Bien-être | `happy` | suicidally (0.76), genuinly (0.75), dissapointed (0.74), joyful (0.73), birthdayi (0.73), sadi (0.72), happyi (0.71), mewhich (0.71) |
| Bien-être | `relax` | audiobooks (0.69), evening (0.66), sulk (0.65), calm (0.64), calmness (0.64), distract (0.63), nap (0.63), thinkingi (0.62) |
| Bien-être | `exercise` | yoga (0.75), meditation (0.75), diet (0.74), mindfulness (0.73), healthily (0.72), healthier (0.71), workout (0.71), gym (0.69) |
| Bien-être | `music` | rapper (0.71), melody (0.70), mii (0.69), playlist (0.68), prog (0.66), guitar (0.66), classical (0.65), lyric (0.65) |
| Bien-être | `friend` | friendmy (0.83), acquaintance (0.81), bestfriends (0.79), gathering (0.75), exhaustingi (0.75), someonemy (0.74), thisshe (0.74), panically (0.74) |
| Sommeil | `sleep` | wake (0.74), nap (0.74), sulk (0.73), oversleep (0.73), workschool (0.72), rinse (0.72), snooze (0.72), bed (0.71) |
| Sommeil | `insomnia` | rem (0.83), deprivation (0.77), nausea (0.75), auditory (0.74), brainfog (0.74), paralysis (0.73), comorbid (0.73), torturous (0.73) |
| Sommeil | `tire` | tiredim (0.80), endim (0.79), sick (0.79), exhaust (0.78), weakyoure (0.76), demonsand (0.76), goim (0.76), timeevery (0.75) |
| Sommeil | `nightmare` | horrify (0.65), horrific (0.65), unease (0.64), terror (0.64), paralysis (0.64), timei (0.64), uglier (0.63), hypnogogic (0.63) |
| Stress | `stress` | tiredness (0.70), overwork (0.70), everythingive (0.68), anxietydepression (0.68), inaction (0.67), fluctuate (0.67), irregular (0.67), pressure (0.66) |
| Stress | `anxiety` | phobia (0.86), anxietyi (0.83), depression (0.81), cptsd (0.78), depressionanxiety (0.78), agoraphobia (0.77), gad (0.77), severe (0.77) |
| Stress | `pressure` | stress (0.66), unprepared (0.63), overwork (0.63), redflagit (0.62), adverse (0.62), hardi (0.62), workload (0.62), hurtsi (0.62) |
| Stress | `panic` | attack (0.80), panick (0.77), fullblown (0.75), anxiety (0.72), auditory (0.69), paralysis (0.68), nausea (0.68), agoraphobia (0.68) |
| Émotions | `sad` | suicidally (0.80), lonelyi (0.74), lifeeverything (0.73), imnot (0.71), jsut (0.71), depress (0.70), postchorus (0.70), sadi (0.69) |
| Émotions | `lonely` | lonelyi (0.78), alone (0.73), friendless (0.72), gon (0.72), depress (0.71), unwanted (0.71), uncared (0.71), personim (0.71) |
| Émotions | `angry` | mad (0.74), upset (0.73), nooooooo (0.73), frustrate (0.70), anxious (0.70), confrontational (0.69), agitate (0.69), lash (0.67) |
| Émotions | `cry` | wail (0.81), sob (0.76), uncontrollably (0.75), crybaby (0.75), silently (0.75), hysterically (0.74), hyperventilate (0.73), hysteric (0.73) |
| Émotions | `hope` | hopefully (0.69), groundhog (0.68), daynight (0.67), encouragement (0.67), therell (0.67), sincerely (0.67), definitly (0.66), hopeful (0.66) |

## Similarités de paires
| Mot A | Mot B | Cosinus |
|---|---|---|
| `sad` | `depress` | 0.701 |
| `sleep` | `tire` | 0.510 |
| `anxiety` | `panic` | 0.725 |
| `sad` | `pizza` | 0.144 |

## Lecture
Les mots sondés sont des **lemmes** (par exemple `tire` pour « tired »). Les voisins reflètent le **vocabulaire du corpus**
(messages de forums), pas un sens général de la langue : ce sont des co-occurrences. Un voisin peut donc être lié
thématiquement sans être un synonyme.

Qualité observée : les voisins de `exercise` (yoga, meditation, workout, gym), `anxiety` (phobia, depression, agoraphobia),
`panic` (attack, anxiety), `cry` (wail, sob) et `angry` (mad, upset) sont cohérents. Le corpus contient aussi des
**mots collés** issus du nettoyage amont (`sadi`, `lonelyi`, `friendmy`), qui apparaissent parmi les voisins de `happy`,
`sad` et `friend` : ce bruit lexical dégrade la qualité des voisins pour ces mots. Les voisins de `happy` (`suicidally`,
`dissapointed`) suggèrent aussi que, sur ce corpus, `happy` apparaît fréquemment dans des contextes de détresse (par exemple une négation ou un contraste).
Cette vérification est qualitative et ne garantit pas la performance en classification.
