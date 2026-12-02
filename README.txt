 CLASSIFICATION DES FLEURS D'IRIS AVEC UNE RÉGRESSION SOFTMAX 

AUTEURS
1. ADJIBI Kesnel-Noé Mévognon
2. CHOGOU Sègnon Blanche Joviale
3. DJISSOUKPE Sèmako Richard
4. GNIKPO Ciric Arpaillange T.
5. KANLINSOU Kevin Dèwanou Godwill

FICHIER PRINCIPAL : Classification.ipynb (notebook Jupyter / Google Colab)


1. PRÉSENTATION DU PROJET

Objectif

Prédire l'espèce d'une fleur d'Iris (setosa, versicolor ou virginica) à partir
de 4 mesures : longueur et largeur du sépale, longueur et largeur du pétale
(en cm).

Il s'agit d'un problème de CLASSIFICATION MULTICLASSE (3 classes) en
apprentissage supervisé.

Méthode
Nous utilisons une RÉGRESSION SOFTMAX (aussi appelée régression logistique
multinomiale). Elle est entièrement programmée avec NumPy : aucun modèle
prêt à l'emploi de scikit-learn n'est utilisé. Scikit-learn sert uniquement
pour :
   - découper les données en train/test (train_test_split) ;
   - calculer les métriques finales (matrice de confusion, précision, rappel,
     F1-score).

Principe de la régression Softmax
Pour une fleur x, le modèle calcule un score par classe (z = x · theta), puis
la fonction softmax transforme ces scores en probabilités dont la somme vaut 1.
La classe prédite est celle qui a la plus grande probabilité. Les paramètres
(theta) sont ajustés par DESCENTE DE GRADIENT pour minimiser la
cross-entropy (le coût).

Données utilisées
- Jeu de données Iris : 150 lignes et 5 colonnes (sepal_length, sepal_width,
  petal_length, petal_width, species).
- 3 espèces équilibrées : 50 exemples chacune.
- Aucune valeur manquante.
- Source : chargé directement depuis internet, via l'adresse
  https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv
  (aucun fichier à télécharger manuellement, mais une connexion internet est
  nécessaire).


2. PRÉREQUIS ET EXÉCUTION

Bibliothèques Python nécessaires
- numpy        : calculs matriciels (cœur du modèle)
- pandas       : lecture et manipulation des données
- matplotlib   : graphiques
- seaborn      : graphiques statistiques (pairplot, boxplots)
- scikit-learn : découpage train/test et métriques d'évaluation

Installation :
    pip install numpy pandas matplotlib seaborn scikit-learn

Comment exécuter le projet
1. Ouvrir Classification.ipynb dans Jupyter Notebook, VS Code ou Google Colab.
2. S'assurer d'avoir une connexion internet (chargement des données).
3. Exécuter les cellules DANS L'ORDRE, de la première à la dernière
   (Run All). L'ordre est important : chaque cellule utilise des variables
   créées par les précédentes.

Résultat reproductible : les graines aléatoires sont fixées (random_state=42
pour le découpage, np.random.seed(42) pour theta), donc les résultats sont
identiques à chaque exécution.


3. STRUCTURE DU CODE, ÉTAPE PAR ÉTAPE

Le notebook est organisé en 7 étapes, une cellule par étape.

ÉTAPE 1 : Importation des bibliothèques  (cellule 1)
Importe pandas, numpy, matplotlib.pyplot et seaborn, utilisés dans tout le
notebook.

ÉTAPE 2 : Chargement et exploration des données  (cellule 2)
But : comprendre les données avant de modéliser.

Ce que fait le code :
- pd.read_csv(url)        : charge les données dans un DataFrame "df".
- df.head()               : affiche les 5 premières lignes.
- df.shape                : donne la taille du tableau (150, 5).
- df.info()               : affiche les types de colonnes.
- df.describe()           : statistiques descriptives (moyenne, écart-type,
                            min, max, quartiles).
- df.isnull().sum()       : compte les valeurs manquantes (résultat : 0).
- df['species'].value_counts() : répartition des espèces (50 / 50 / 50).
- sns.pairplot(...)       : nuages de points de toutes les paires de variables,
                            colorés par espèce.
- sns.boxplot(...) x4     : un boxplot par variable, selon l'espèce.

Constat : les mesures du pétale (longueur et largeur) séparent très bien les
trois espèces ; la setosa est nettement isolée. Le problème est donc
favorable à un modèle linéaire comme la régression Softmax.

ÉTAPE 3 : Prétraitement des données  (cellule 3)
But : mettre les données sous une forme utilisable par le modèle.

1) Encodage de la cible : setosa -> 0, versicolor -> 1, virginica -> 2
   (un modèle mathématique ne manipule que des nombres).

2) Séparation des variables : X_raw contient les 4 mesures, y_encoded contient
   l'espèce encodée.

3) Découpage train/test : 80 % entraînement (120 fleurs), 20 % test (30
   fleurs). Le paramètre stratify=y_encoded garde les mêmes proportions
   d'espèces dans chaque partie.

4) Encodage one-hot (fonction one_hot) : chaque label devient un vecteur de 0
   et de 1. Exemple : 2 -> [0, 0, 1]. Ce format est nécessaire pour calculer
   la cross-entropy.

5) Standardisation : chaque variable est transformée par (x - moyenne) /
   écart-type, pour que toutes aient la même échelle et que la descente de
   gradient converge mieux. IMPORTANT : mu et sigma sont calculés uniquement
   sur le jeu d'entraînement, puis appliqués au test. On évite ainsi toute
   "fuite de données" (le test ne doit rien révéler au modèle).

6) Ajout du biais (fonction add_bias) : on ajoute une colonne de 1 à X. Le
   biais (terme constant) est ainsi appris comme un paramètre ordinaire de
   theta. Les matrices obtenues s'appellent X_train_b et X_test_b
   (120 x 5 et 30 x 5).

ÉTAPE 4 : Fonctions du modèle  (cellule 4)
Cinq fonctions codées à la main :

- softmax(z)
    Transforme les scores bruts en probabilités (entre 0 et 1, somme = 1).
    On soustrait le maximum avant d'appliquer l'exponentielle : cela évite
    les débordements numériques sans changer le résultat.

- model(theta, X)
    Calcule Z = X · theta (un score par classe), puis applique softmax.
    Renvoie une matrice de probabilités (n_fleurs x 3).

- cost_function(theta, X, Y)
    Calcule la cross-entropy moyenne : -(1/n) * somme(Y * log(P)).
    Plus elle est faible, meilleur est le modèle. Un petit 1e-12 est ajouté
    dans le log pour éviter log(0).

- gradient(theta, X, Y)
    Calcule le gradient du coût : (1/n) * X^T · (P - Y).
    Il indique dans quelle direction modifier theta pour réduire le coût.

- accuracy(theta, X, Y)
    Pourcentage de bonnes prédictions : proportion de fleurs dont la classe
    prédite (argmax des probabilités) est égale à la vraie classe.

ÉTAPE 5 : Entraînement du modèle  (cellule 5)
- Initialisation de theta (matrice 5 x 3) avec de petites valeurs aléatoires
  (loi normale x 0.01, graine 42).
- Hyperparamètres : taux d'apprentissage alpha = 0.1 ; 1000 itérations.
- Boucle de descente de gradient, répétée 1000 fois :
      theta = theta - alpha * gradient
- À chaque itération, le coût et l'accuracy sont enregistrés
  (cost_history, acc_history) pour tracer deux courbes d'apprentissage :
  le coût doit diminuer, l'accuracy doit augmenter.

Résultats obtenus :
      Coût final (train)  : 0.1172
      Accuracy (train)    : 96.67 %
      Accuracy (test)     : 93.33 %

Interprétation : l'écart train/test est faible, le modèle généralise bien
(pas de surapprentissage marqué).

ÉTAPE 6 : Prédiction sur de nouvelles fleurs  (cellules 6 et 7)
La fonction predict(x_nouveau) prend les 4 mesures d'une fleur et :
   1. les met sous forme de tableau 2D (1 ligne, 4 colonnes) ;
   2. les standardise avec le mu et le sigma du jeu d'entraînement ;
   3. ajoute la colonne de 1 (biais) ;
   4. calcule les probabilités avec model() ;
   5. renvoie le nom de l'espèce la plus probable et les probabilités.

Utilisation :
      nom, probas = predict([5.0, 3.4, 1.5, 0.2])

Test sur trois fleurs inventées (les trois sont bien classées) :
      Fleur 1 [5.0, 3.4, 1.5, 0.2] -> setosa      (confiance 99.07 %)
      Fleur 2 [6.7, 3.0, 5.2, 2.3] -> virginica   (confiance 97.65 %)
      Fleur 3 [5.8, 2.7, 4.1, 1.0] -> versicolor  (confiance 96.64 %)


5. REMARQUES
- Les valeurs de theta, mu et sigma sont conservées en mémoire pendant
  l'exécution du notebook : il faut donc lancer les cellules dans l'ordre avant
  d'utiliser predict().
- Pistes d'amélioration : tester d'autres valeurs de alpha et du nombre
  d'itérations, ajouter une régularisation, ou valider le modèle par
  validation croisée.

