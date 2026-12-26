# Classification d'images de vêtements (Fashion-MNIST) par réseaux de neurones

![tests](https://github.com/Mo199711/classification-fashion-mnist/actions/workflows/tests.yml/badge.svg)

Reconnaître automatiquement un pull, une chemise ou une bottine à partir d'une petite image en niveaux de gris. Ce projet compare quatre familles de réseaux de neurones, du perceptron sans couche cachée au réseau de convolution, sur le jeu de données Fashion-MNIST, et analyse les erreurs du meilleur modèle.

> Projet réalisé en équipe dans le cadre du Master Ingénierie et Science des Données (ISM-AG), Université Toulouse Jean-Jaurès, module *Science des données et intelligence artificielle avancées*. La version d'origine était écrite en R (keras) ; le code a été entièrement réécrit en Python (PyTorch) et corrigé pour cette publication.

## Le problème

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research, licence MIT) contient 70 000 images de 28 x 28 pixels réparties en 10 classes équilibrées : 60 000 pour l'apprentissage, 10 000 pour le test. Les cibles sont codées de 0 à 9 ; la correspondance avec les vêtements se lit sur les premières images (question 1).

![Les 40 premières images](results/q1_exemples.png)

| Code | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Vêtement | T-shirt/haut | Pantalon | Pull | Robe | Manteau | Sandale | Chemise | Basket | Sac | Bottine |

## Méthode

Les pixels sont ramenés dans [0, 1]. Sur les 60 000 images d'apprentissage, 6 000 (10 %, tirage stratifié par classe) sont mises de côté pour la **validation** ; les 10 000 images de test ne servent qu'à l'évaluation finale. Tous les réseaux sont entraînés avec Adam (taux d'apprentissage 0,001) sur l'entropie croisée, pendant 5 epochs, comme demandé par l'énoncé.

| Question | Réseau | Architecture | Paramètres |
|---|---|---|---:|
| 2 | Perceptron de Rosenblatt | 784 entrées, 10 sorties softmax, sans couche cachée | 7 850 |
| 3 | Perceptron multicouche | 2 couches cachées ReLU de 784 neurones | 1 238 730 |
| 4 | CNN 64 puis 32 filtres | Conv 3x3 (64), Conv 3x3 (32), MaxPool 2x2, Dropout 0,25, Dense 128, Dropout 0,5 | 610 346 |
| 5 | CNN 32 puis 64 filtres | idem en permutant les tailles de sortie des deux convolutions | 1 199 882 |

Le perceptron multicouche est entraîné avec des lots de 32, 64 puis 128 images ; les autres réseaux avec des lots de 32. Chaque configuration est apprise avec **3 graines aléatoires** pour séparer les vrais écarts du bruit d'initialisation. Le meilleur modèle est choisi sur l'erreur de **validation**, puis analysé sur le test (questions 6 et 7).

## Résultats

![Comparaison des modèles](results/comparaison_modeles.png)

| Réseau | Lots | Erreur test (moyenne sur 3 graines) | Écart type | Durée d'une exécution (CPU) |
|---|---:|---:|---:|---:|
| Perceptron sans couche cachée | 32 | 16,51 % | 0,56 | 5 s |
| MLP 2 couches cachées | 32 | 13,42 % | 1,25 | 30 s |
| MLP 2 couches cachées | 64 | 12,91 % | 0,32 | 17 s |
| MLP 2 couches cachées | 128 | 12,26 % | 0,36 | 11 s |
| CNN 64 puis 32 filtres | 32 | 9,02 % | 0,16 | 158 s |
| **CNN 32 puis 64 filtres** | 32 | **8,60 %** | 0,43 | 175 s |

**Questions 2 et 3, perceptron contre MLP.** Ajouter deux couches cachées fait passer l'erreur de 16,5 % à 12,3 % ou 13,4 % selon la taille des lots : un modèle linéaire ne suffit pas à séparer des classes visuellement proches. Avec ces 5 epochs, les lots plus gros donnent ici une erreur un peu plus faible et beaucoup plus stable (écart type de 0,36 point contre 1,25 avec des lots de 32), pour un apprentissage presque trois fois plus rapide. L'écart entre 32 et 64 reste du même ordre que la variabilité entre graines.

**Le nombre d'epochs.** Les courbes ci-dessous prolongent l'apprentissage à 15 epochs (graine 0).

![Courbes d'apprentissage](results/q3_courbes_apprentissage.png)

Pour le perceptron, 5 epochs sont bien suffisants : l'erreur de validation passe de 15,9 % à l'epoch 5 à 14,7 % à l'epoch 15, un gain d'à peine un point. Pour le MLP la conclusion est plus nuancée : l'erreur de validation baisse encore de 12,5 % à 10,6 % entre les epochs 5 et 15, tandis que l'erreur d'apprentissage tombe à 6,5 %. L'écart grandissant entre les deux courbes annonce le surapprentissage ; 5 epochs constituent un compromis raisonnable mais pas l'optimum pour ce réseau.

**Questions 4 et 5, réseaux de convolution.** Les CNN descendent sous les 9,1 % d'erreur avec deux fois moins de paramètres que le MLP pour la version 64 puis 32 : exploiter la structure spatiale de l'image vaut mieux qu'empiler des neurones. Permuter les filtres (32 puis 64) gagne encore environ 0,4 point en moyenne, mais double le nombre de paramètres (la couche dense reçoit 64 cartes au lieu de 32) et l'écart reste proche de la variabilité entre graines.

**Question 6, vérification du taux d'erreur.** Pour le meilleur modèle (CNN 32 puis 64, graine 0), l'erreur calculée par la fonction d'évaluation vaut 8,39 % et l'erreur recalculée à partir des prédictions `argmax` vaut aussi 8,39 %, soit 839 images mal classées sur 10 000 ([`results/q6_verification.csv`](results/q6_verification.csv)).

**Question 7, table de confusion.**

![Table de confusion](results/q7_matrice_confusion.png)

* La **chemise** est de loin la classe la plus difficile : 34,2 % d'erreur, confondue surtout avec le T-shirt/haut (179 images), le manteau (73) et le pull (59).
* Le **pull** suit avec 16,5 % d'erreur, confondu avec le manteau (70) et la chemise (59).
* Les hauts (T-shirt, pull, manteau, chemise) forment un bloc où se concentrent la plupart des erreurs : à 28 x 28 pixels, col, boutons ou texture sont à peine visibles.
* Les chaussures se confondent entre elles (34 bottines prises pour des baskets) mais presque jamais avec les vêtements.
* Sandale (1,6 %), sac (1,8 %), basket (1,9 %) et pantalon (2,4 %) sont reconnus presque parfaitement grâce à leur silhouette caractéristique.

Tous les chiffres viennent de l'exécution de `main.py` ; les tableaux complets sont dans [`results/`](results/).

## Améliorations par rapport à la version du cours

* **Tout l'échantillon d'apprentissage est utilisé.** La version d'origine appelait `fit(..., validation_split = 0.5)` : chaque réseau n'apprenait que sur 30 000 des 60 000 images. Ici 54 000 images servent à l'apprentissage et 6 000 à la validation.
* **Question 6 réellement traitée.** La version d'origine calculait les prédictions mais ne recalculait jamais le taux d'erreur pour le comparer à celui de keras.
* **Question 7 corrigée.** La version d'origine affichait des exemples d'images d'un autre modèle (le CNN 64 puis 32) au lieu de la table de confusion commentée du meilleur modèle, et le schéma d'architecture présenté était celui du MLP. Ici : table de confusion, erreur par classe et principales confusions.
* **Choix du meilleur modèle sur la validation** et non sur le test, pour que l'erreur test reste une estimation honnête.
* **Plusieurs graines.** Une seule exécution non reproductible ne permettait pas de savoir si les écarts entre tailles de lot ou entre CNN étaient réels ; chaque configuration est répétée 3 fois avec graine fixée.
* **Nombre d'epochs justifié par des courbes** d'erreur en apprentissage et en validation au lieu d'une affirmation.
* **Affichage des 40 images corrigé** : la grille d'origine (4 x 5) ne pouvait montrer que 20 des 40 images demandées.
* Code traduit de R vers Python, modulaire, testé et exécuté en intégration continue.

Note : l'énoncé parle de « 32 batches » ; comme dans la version d'origine, on l'interprète comme des lots de 32 images (paramètre `batch_size`).

## Lancer le projet

```bash
pip install -r requirements.txt
python main.py            # télécharge les données (30 Mo), entraîne les 18 réseaux, écrit results/
python main.py --rapide   # contrôle de bout en bout en une minute sur un sous-échantillon
pytest -q                 # tests sur données synthétiques, sans téléchargement
```

L'expérience complète dure environ 25 minutes sur un processeur de portable récent, sans GPU. Les données ne sont pas versionnées : `src/data.py` les télécharge depuis le dépôt officiel de Zalando Research au premier lancement.

## Structure

```
src/data.py              téléchargement, lecture du format IDX, séparation validation
src/models.py            perceptron, MLP et CNN
src/train.py             apprentissage, évaluation, prédiction, table de confusion
main.py                  les 7 questions, tableaux CSV et figures
tests/test_pipeline.py   tests (lecture IDX, architectures, métriques, apprentissage)
results/                 tableaux CSV et figures
```

## Outils

Python, PyTorch, NumPy, pandas, matplotlib, pytest, GitHub Actions.

## Auteur

Mondir Ibrahimi, Data Scientist. [GitHub](https://github.com/Mo199711)
