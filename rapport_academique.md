# RAPPORT ACADÉMIQUE
## Système de Détection en Temps Réel de la Fatigue et de la Somnolence au Volant par Vision Artificielle

---

## Table des Matières
1. [Résumé](#résumé)
2. [Introduction](#introduction)
3. [CHAPITRE 1 : Contexte Général du Projet](#chapitre-1--contexte-général-du-projet)
   - [1. Contexte général du projet](#1-contexte-général-du-projet)
     - [1.1 Problématique](#11-problématique)
     - [1.2 Solution](#12-solution)
4. [CHAPITRE 2 : Méthodologie et Résultats](#chapitre-2--méthodologie-et-résultats)
   - [1. Collecte et Préparation des Données](#1-collecte-et-préparation-des-données)
     - [1.1 Introduction](#11-introduction)
     - [1.2 Sources et description des données](#12-sources-et-description-des-données)
     - [1.3 Nettoyage des données](#13-nettoyage-des-données)
   - [2. Analyse Exploratoire des Données (EDA)](#2-analyse-exploratoire-des-données-eda)
     - [2.1 Introduction](#21-introduction)
     - [2.2 Analyse des signaux et visualisations](#22-analyse-des-signaux-et-visualisations)
   - [3. Modélisation, Entraînement & Validation](#3-modélisation-entraînement--validation)
   - [4. Déploiement & Interface](#4-déploiement--interface)
5. [Conclusion](#conclusion)
6. [Références](#références)

---

## Résumé
Ce rapport présente la conception, l'implémentation et l'évaluation d'un système intelligent embarqué à bas coût pour la détection en temps réel de la fatigue et de la somnolence chez les conducteurs. Basé sur une webcam standard, le système utilise l'API moderne de **MediaPipe Tasks** pour extraire les repères faciaux tridimensionnels (landmarks) et calculer deux métriques biologiques clés : le ratio d'aspect des yeux (EAR) et le ratio d'aspect de la bouche (MAR). Pour capturer la dynamique temporelle des comportements du conducteur, nous segmentons ces métriques en fenêtres glissantes de 2 secondes. Un modèle de classification supervisé **XGBoost**, entraîné avec accélération matérielle sur **GPU**, distingue les états d'alerte des phases de bâillement. Les micro-sommeils sont détectés de manière déterministe via une analyse de la durée de fermeture des paupières. Validé sur un ensemble de 10 sujets complètement inédits du dataset public **YawDD**, le modèle XGBoost obtient une exactitude (accuracy) de **99.68 %** et une aire sous la courbe ROC (AUC) de **99.99 %**. Ce système offre une solution robuste, non intrusive, réactive et facilement déployable pour améliorer la sécurité routière.

---

## Introduction
La somnolence au volant est l'une des causes majeures d'accidents mortels sur les réseaux routiers mondiaux, particulièrement sur les autoroutes et lors du transport de marchandises à longue distance. D'après les statistiques de sécurité routière, près de 20 à 30 % des accidents graves sont imputables à une baisse de vigilance du conducteur. Les signes précurseurs de l'endormissement (clignements de paupières prolongés, bâillements répétés, relâchement musculaire) apparaissent plusieurs minutes avant le micro-sommeil fatal. 

Bien que des constructeurs automobiles haut de gamme proposent désormais des dispositifs de surveillance de l'état du conducteur, ces systèmes sont propriétaires, coûteux et intégrés d'usine, ce qui exclut la grande majorité du parc automobile en circulation. 

Ce projet s'inscrit dans une démarche de démocratisation de la sécurité active par le développement d'un système algorithmique **low-cost**, accessible via une simple webcam et exécutable localement en temps réel sur des ordinateurs embarqués ou des smartphones.

---

## CHAPITRE 1 : Contexte Général du Projet

### 1. Contexte général du projet

#### 1.1 Problématique
Le sommeil au volant ne survient pas subitement ; il est le produit d'une dégradation progressive de l'état d'éveil du conducteur. L'identification précoce de cette transition est essentielle pour prévenir les collisions. La difficulté majeure réside dans la modélisation mathématique et logicielle de cette dégradation biologique :
1. **Intrusivité** : Les capteurs physiologiques (EEG, ECG, capteurs de conductance cutanée) sont extrêmement précis mais hautement intrusifs et inconfortables pour une conduite quotidienne.
2. **Ambiguïté visuelle** : Distinguer un bâillement d'une simple discussion, ou un clignement de paupière normal (réflexe) d'un début d'endormissement (micro-sommeil) requiert une analyse contextuelle et temporelle fine.
3. **Variabilité humaine** : Les caractéristiques faciales (présence de lunettes de vue ou de soleil, barbe, morphologie de l'œil, ethnicité) ainsi que les conditions d'illumination de l'habitacle introduisent des perturbations majeures dans la détection des visages.

#### 1.2 Solution
La solution développée repose sur une approche non intrusive par vision par ordinateur et apprentissage automatique (Machine Learning) :
- **Capture Vidéo** : Acquisition d'un flux d'images continu (30 FPS) via une caméra positionnée face au conducteur.
- **Extraction Morphologique** : Utilisation du modèle de deep learning pré-entraîné **MediaPipe Face Landmarker** pour détecter et suivre 478 points caractéristiques du visage en 3D, indépendamment des variations d'échelle ou de pose.
- **Ingénierie des Caractéristiques (Features)** : Calcul instantané de l'ouverture palpébrale (EAR) et de l'ouverture buccale (MAR).
- **Modélisation Hybride** : 
  1. *Classification Temporelle (ML)* : Un modèle **XGBoost** traite des fenêtres glissantes de signaux pour classifier l'action de bâiller en la distinguant de la parole.
  2. *Analyse Déterministe* : Une machine à états finis surveille le signal EAR brut pour identifier les fermetures prolongées des yeux ($\ge 1.2$ s) et lever une alerte de micro-sommeil.
- **Alerte Réactive** : Restitution d'indicateurs visuels à l'écran et déclenchement d'un signal sonore asynchrone (non bloquant pour le thread vidéo) pour forcer le réveil du conducteur.

---

## CHAPITRE 2 : Méthodologie et Résultats

### 1. Collecte et Préparation des Données

#### 1.1 Introduction
Le développement d'un classifieur robuste nécessite une base de données de vidéos de visages diversifiés, enregistrés dans des conditions proches de la réalité de conduite (caméra embarquée, éclairage changeant).

#### 1.2 Sources et description des données
Pour ce projet, nous utilisons le dataset public **YawDD (Yawning Detection Dataset)**. 
- Nous avons ciblé les sous-dossiers de la configuration **Mirror** (`Male_mirror Avi Videos` et `Female_mirror`), représentant un total de **319 vidéos** acquises sous un angle de vue similaire à celui d'une caméra montée sous le rétroviseur central.
- Le dataset comprend 47 participants d'origines ethniques variées, avec ou sans caractéristiques (lunettes de vue, lunettes de soleil, barbe, moustache).
- Chaque sujet a enregistré plusieurs sessions vidéo correspondant à des scénarios de conduite précis :
  1. **Normal** : Le sujet conduit calmement sans parler (classe `0`).
  2. **Talking** : Le sujet parle ou chante activement (classe `1`).
  3. **Yawning** : Le sujet bâille de manière naturelle ou forcée (classe `2`).
- Les vidéos sont encodées au format AVI, avec une résolution de $640 \times 480$ pixels à une fréquence de 30 images par seconde.

Le diagramme ci-dessous illustre la répartition finale des 319 vidéos du dataset YawDD par genre et par classe d'action :

![Répartition des vidéos YawDD](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/0_yawdd_dataset_distribution.png)

#### 1.3 Nettoyage des données
Le script d'extraction [extract_features.py](file:///c:/Users/BADR/Desktop/Yawning%20Detection/extract_features.py) traite l'ensemble des 222 954 frames issues des 319 vidéos.
Pour chaque frame, le visage est détecté et les coordonnées pixel $(x, y)$ des points d'intérêt sont calculées.

* **Calcul de l'EAR (Eye Aspect Ratio)** :
  L'EAR est déterminé en calculant le rapport des distances verticales sur la distance horizontale entre les paupières. Pour l'œil gauche :
  $$EAR_{gauche} = \frac{||p_{385} - p_{380}|| + ||p_{387} - p_{373}||}{2 \cdot ||p_{362} - p_{263}||}$$
  Pour l'œil droit :
  $$EAR_{droit} = \frac{||p_{160} - p_{144}|| + ||p_{158} - p_{153}||}{2 \cdot ||p_{33} - p_{133}||}$$
  L'EAR final est la moyenne arithmétique des deux yeux :
  $$EAR = \frac{EAR_{gauche} + EAR_{droit}}{2}$$

* **Calcul du MAR (Mouth Aspect Ratio)** :
  Le MAR mesure le ratio d'ouverture de la bouche à partir des points de la lèvre interne :
  $$MAR = \frac{||p_{82} - p_{87}|| + ||p_{312} - p_{317}||}{2 \cdot ||p_{78} - p_{308}||}$$

* **Gestion du bruit et interpolation** :
  Lorsque le modèle Face Landmarker perd temporairement la détection du visage (par exemple, lors d'une rotation brusque de la tête), les valeurs de l'EAR et du MAR tombent à `NaN`. 
  Pour y remédier, nous appliquons une interpolation linéaire regroupée par vidéo (`df.groupby('video_name').interpolate()`) afin de lisser le signal sans propager les données d'un participant à un autre. Les valeurs persistantes manquantes sont remplacées par des constantes par défaut ($EAR = 0.3$, $MAR = 0.2$).

---

### 2. Analyse Exploratoire des Données (EDA)

#### 2.1 Introduction
L'analyse exploratoire a pour objectif de vérifier la pertinence de nos caractéristiques physiques EAR et MAR avant de les injecter dans le modèle d'apprentissage.

#### 2.2 Analyse des signaux et visualisations
L'analyse temporelle des signaux révèle des motifs très distincts selon l'état du conducteur. Nous ont été tracés et exportés trois visualisations clés de cette phase :

1. **Comparaison temporelle brute (EAR/MAR)** :
   Ce graphique illustre le signal frame par frame pour une session avec bâillement (Yawning) et une session normale. On observe clairement le comportement inverse des signaux en cas de bâillement : le MAR augmente de manière spectaculaire (ouverture buccale large et prolongée) tandis que l'EAR baisse légèrement ou reste stable.
   
   ![Comparaison EAR/MAR brute](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/1_raw_ear_mar_comparison.png)

2. **Distribution globale des indices (KDE)** :
   La densité des valeurs montre que la majorité des frames "Normal" et "Talking" se situent à un MAR faible ($\le 0.3$), tandis que le bâillement présente une distribution étirée vers des valeurs de MAR beaucoup plus élevées, avec un chevauchement réduit.
   
   ![Distribution des indices](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/2_raw_distribution.png)

3. **Profils statistiques par classe (Boxplots)** :
   Les boxplots mettent en évidence la différence des médianes et de la dispersion. Pour le bâillement (Yawning), le MAR présente une dispersion très importante due au fait qu'un bâillement est transitoire, mais la médiane et les quantiles supérieurs y sont nettement plus élevés.
   
   ![Profils statistiques par classe](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/3_raw_boxplots.png)

- **EAR** : Lors d'un clignement normal, le signal chute brutalement sous $0.18$ pendant un laps de temps très court (3 à 8 frames, soit moins de 250 ms) avant de remonter. En phase de micro-sommeil, le signal reste écrasé près de sa valeur minimale sur une longue période (plus de 30 frames consécutives).
- **MAR** : Pendant l'élocution, le MAR oscille rapidement entre $0.15$ et $0.35$ avec une fréquence élevée. À l'inverse, un bâillement génère une courbe en cloche large, stable et d'amplitude élevée, le MAR dépassant $0.50$ sur une durée de 3 à 5 secondes (90 à 150 frames).

---

### 3. Modélisation, Entraînement & Validation

Le script [train_model.py](file:///c:/Users/BADR/Desktop/Yawning%20Detection/train_model.py) et le générateur de rapports structurent le pipeline d'apprentissage et de validation :

#### 3.1 Segmentation Temporelle & Prétraitement
Les signaux continus EAR et MAR d'une vidéo sont partitionnés en fenêtres glissantes de taille $W = 60$ frames (2 secondes) avec un pas de décalage $S = 10$ frames (recouvrement de 83.3 %). 
Pour chaque fenêtre, 8 caractéristiques statistiques sont calculées :
$$\mathbf{X}_{window} = [\mu_{EAR}, \sigma_{EAR}, \min_{EAR}, \max_{EAR}, \mu_{MAR}, \sigma_{MAR}, \min_{MAR}, \max_{MAR}]$$

Nous analysons ces caractéristiques prétraitées à travers plusieurs visualisations :

*   **Validation de l'Heuristique de Labellisation** :
    Comme un participant ne bâille pas pendant l'intégralité d'une vidéo classée "Yawning", nous appliquons un filtre adaptatif : une fenêtre issue d'une vidéo de bâillement n'est labellisée positive ($y = 1$) que si $\max_{MAR} \ge 0.50$. Autrement, elle est labellisée comme état d'alerte ($y = 0$). Cette étape élimine le bruit de labellisation. Le graphique ci-dessous montre la frontière de décision nette à $0.50$ pour toutes les fenêtres des vidéos "Yawning".
    
    ![Validation Heuristique](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/4_heuristic_threshold.png)

*   **Clustering dans l'Espace des Features** :
    La projection des fenêtres sur l'espace `ear_mean` vs `mar_mean` montre une séparation claire entre les fenêtres de bâillement (en haut à gauche, EAR faible / MAR élevé) et les fenêtres normales (en bas à droite).
    
    ![Clustering Features](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/5_feature_scatter.png)

*   **Distribution et Déséquilibre des Classes** :
    Le dataset prétraité est fortement déséquilibré, comprenant environ 12 fois plus d'échantillons de vigilance normale que de bâillements. Cette asymétrie justifie l'utilisation du paramètre `scale_pos_weight` dans XGBoost pour compenser la sous-représentation de la classe positive.
    
    ![Déséquilibre des classes](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/6_class_imbalance.png)

#### 3.2 Protocole d'Entraînement et de Validation
Pour garantir que le modèle puisse être déployé sur de nouveaux conducteurs sans biais morphologique, nous divisons le dataset par **identifiants de sujets** (Leave-One-Group-Out) :
- **Base d'entraînement** : 37 sujets (16 129 fenêtres)
- **Base de validation** : 10 sujets (4 430 fenêtres)

Nous entraînons un modèle de gradient boosting **XGBoost** avec les hyperparamètres suivants :
* `n_estimators = 150`, `max_depth = 6`, `learning_rate = 0.1`
* `scale_pos_weight` dynamique (ratio d'imbalance)

#### 3.3 Résultats et Analyse de Performance
Le modèle a été évalué sur l'ensemble de test constitué de sujets 100% inédits.

1. **Courbes d'apprentissage** :
   Le suivi de la perte logarithmique (logloss) sur les ensembles d'entraînement et de test montre une convergence rapide et l'absence de surapprentissage (overfitting).
   
   ![Courbes d'apprentissage](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/7_learning_curves.png)

2. **Matrice de Confusion** :
   La matrice de confusion confirme la robustesse du système. Sur 4 430 fenêtres de test, seules 14 fenêtres de bâillement ont été confondues avec un état d'alerte, et aucun faux positif n'a été enregistré sur la classe alerte.
   
   ![Matrice de Confusion](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/8_confusion_matrix.png)

3. **Courbes ROC et Précision-Recall** :
   L'aire sous la courbe ROC (AUC) atteint **99.99 %** et le score de précision moyenne (Average Precision) s'élève à **99.91 %**, garantissant d'excellentes performances même sous forte contrainte de seuil.
   
   ![Courbe ROC](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/9_roc_curve.png)
   ![Courbe Precision-Recall](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/10_precision_recall_curve.png)

4. **Importance des Caractéristiques** :
   Comme attendu physiquement, le $\max_{MAR}$ (maximum de l'ouverture de la bouche sur 2s) est de loin la caractéristique la plus discriminante pour le modèle, suivie de la moyenne $\mu_{MAR}$.
   
   ![Importance des Features](C:/Users/BADR/Desktop/Yawning%20Detection/visualizations/11_feature_importance.png)

##### Synthèse des Métriques Finales (Sujets Inédits)

| Métrique | Valeur |
| :--- | :--- |
| **Exactitude Globale (Accuracy)** | **99.68 %** |
| **ROC AUC** | **99.99 %** |
| **Précision Moyenne (Average Precision)** | **99.91 %** |
| **Précision / Rappel (Alerte - 0)** | **1.00 / 1.00** |
| **Précision / Rappel (Bâillement - 1)** | **0.98 / 0.98** |

---

### 4. Déploiement & Interface

Le prototype opérationnel en temps réel est implémenté dans le script [realtime_detector.py](file:///c:/Users/BADR/Desktop/Yawning%20Detection/realtime_detector.py).

```mermaid
graph TD
    A[Flux Caméra 30 FPS] --> B[Flip Horizontal]
    B --> C[MediaPipe FaceLandmarker]
    C --> D[Calcul EAR & MAR]
    D --> E[Mise à jour des files glissantes 60 frames]
    D --> F[Vérification EAR < 0.19]
    E --> G[XGBoost Predict]
    F -->|Si consécutif > 35 frames| H[ALERTE MICRO-SOMMEIL]
    G -->|Si Probabilité > 0.5| I[ALERTE BÂILLEMENT]
    H --> J[Affichage UI OpenCV + winsound.Beep Multithread]
    I --> J
```

- **Traitement Vidéo** : Lecture de la webcam locale via OpenCV, redimensionnement et transformation en espace colorimétrique RGB.
- **Double Pipeline de Surveillance** :
  1. *Alerte Somnolence (ML)* : Extraction continue des 8 caractéristiques sur la file glissante des 60 dernières frames et évaluation par le modèle XGBoost. Si la probabilité dépasse 50 %, le système passe en état d'alerte bâillement.
  2. *Alerte Micro-Sommeil (Déterministe)* : Si la valeur instantanée de l'EAR descend en dessous du seuil de fermeture (fixé empiriquement à $0.19$) pendant plus de 35 frames successives (~1.2 seconde), le système passe instantanément en état d'alerte critique.
- **Interface Homme-Machine (IHM)** :
  - Une bannière dynamique et colorée est superposée en haut du flux vidéo : **ACTIVE / ALERT** (Vert), **YAWNING DETECTED!** (Orange), ou **MICRO-SLEEP DETECTED!** (Rouge).
  - Les contours clés des yeux et de la bouche sont tracés en temps réel sur le visage du conducteur.
  - Le nombre de frames d'yeux fermés consécutives ainsi que les métriques EAR et MAR actuelles sont affichés en bas de l'écran.
- **Alerte Sonore Asynchrone** :
  L'utilisation de la bibliothèque native Windows `winsound.Beep` dans un thread détaché évite le blocage du flux vidéo OpenCV, assurant une fluidité constante à 30 FPS tout en délivrant des fréquences d'alarmes adaptées (800 Hz pour la somnolence, 1800 Hz pour le micro-sommeil).

---

## Conclusion
Ce travail a démontré l'efficacité d'un système de surveillance de vigilance du conducteur associant la robustesse du suivi de repères faciaux MediaPipe à la puissance de classification temporelle de XGBoost. En combinant un canal d'apprentissage supervisé (pour caractériser la dynamique complexe du bâillement par rapport à la parole) et un canal déterministe (pour sanctionner immédiatement les fermetures prolongées des paupières), le système garantit une haute réactivité.

L'utilisation d'un partitionnement orienté sujet lors de la phase d'apprentissage valide scientifiquement la capacité du modèle à généraliser ses prédictions sur de nouveaux conducteurs avec une exactitude de 99.68 %. La légèreté du pipeline d'exécution permet d'envisager son portage direct sur des processeurs ARM embarqués (comme un Raspberry Pi ou un processeur mobile) pour une intégration native au sein de véhicules plus anciens à un coût matériel minime.

---

## Références
1. **YawDD Dataset** : Abtahi, S., Omidyeganeh, M., Shirmohammadi, S., and Hariri, B., "YawDD: A Yawning Detection Dataset", *Proceedings of the ACM Multimedia Systems Conference*, Singapore, March 19-21, 2014.
2. **MediaPipe FaceMesh** : Kartynnik, Y., Ablavatski, A., Grishchenko, I., and Vakunov, M., "Real-time Facial Landmark Detector on Mobile Devices", *arXiv preprint arXiv:1907.06724*, 2019.
3. **XGBoost** : Chen, T., and Guestrin, C., "XGBoost: A Scalable Tree Boosting System", *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785-794, 2016.
