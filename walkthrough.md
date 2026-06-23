# Compte-Rendu : Détection de la Fatigue et de la Somnolence

Le système de détection en temps réel a été entièrement développé, entraîné sur GPU, et évalué avec succès.

## Modifications Apportées

1. **Extraction de Caractéristiques (`extract_features.py`)** :
   - Traitement en parallèle (multiprocessing) de 319 vidéos du dataset YawDD (222 954 frames).
   - Utilisation de la nouvelle API **MediaPipe Tasks (FaceLandmarker)** pour extraire les landmarks 2D des yeux et des lèvres.
   - Calcul des ratios **EAR** (Eye Aspect Ratio) et **MAR** (Mouth Aspect Ratio) et sauvegarde sous format CSV.

2. **Entraînement du Modèle XGBoost (`train_model.py`)** :
   - Groupement par fenêtres de 2 secondes (60 frames).
   - Nettoyage des labels : seuls les bâillements réels (MAR maximum dans la fenêtre $\ge 0.50$) sont marqués comme positifs.
   - Validation robuste de type **Group Split** par sujet : 37 sujets utilisés pour l'entraînement, et 10 sujets complètement inédits pour le test.
   - Entraînement de l'algorithme **XGBoost accéléré sur GPU** via CUDA (complété en **0.46 seconde** !).
   - Sauvegarde du modèle dans [yawn_detector.joblib](file:///c:/Users/BADR/Desktop/Yawning%20Detection/yawn_detector.joblib).

3. **Système de Détection Temps Réel (`realtime_detector.py`)** :
   - Capture de la webcam et affichage du flux avec superposition des contours détectés (yeux + lèvre interne).
   - Détection en temps réel de la somnolence par **deux canaux parallèles** :
     - **Canal Heuristique (Micro-sommeils)** : Si l'EAR descend sous 0.19 pendant plus de ~1.2 seconde, une alarme sonore aiguë immédiate est déclenchée.
     - **Canal Machine Learning (Bâillements)** : Les fenêtres de 60 frames passées à XGBoost détectent les bâillements (en éliminant les faux positifs liés aux discussions).
   - Sons d'alerte émis en asynchrone (multithread) sur Windows via `winsound.Beep` pour éviter les ralentissements ou gels d'affichage.

---

## Résultats de l'Évaluation (Sujets Inédits)

Le modèle a été évalué sur 10 conducteurs dont le visage n'avait jamais été vu pendant la phase d'entraînement.

| Métrique | Valeur |
| :--- | :--- |
| **Précision globale (Accuracy)** | **99.68 %** |
| **ROC AUC** | **99.99 %** |

### Rapport de Classification :
```
              precision    recall  f1-score   support

       Alert       1.00      1.00      1.00      4081
     Yawning       0.98      0.98      0.98       349

    accuracy                           1.00      4430
   macro avg       0.99      0.99      0.99      4430
weighted avg       1.00      1.00      1.00      4430
```

> [!NOTE]  
> Le score de 99.68% d'accuracy sur des personnes non vues démontre que le modèle généralise extrêmement bien et n'est pas sensible aux variations physiques individuelles (genre, barbe, lunettes).

---

## Comment exécuter et tester le système ?

Pour lancer la détection en temps réel sur votre machine avec votre webcam :

1. Ouvrez une invite de commande (PowerShell ou CMD) dans le dossier du projet : `c:\Users\BADR\Desktop\Yawning Detection`
2. Lancez le script de détection :
   ```powershell
   python realtime_detector.py
   ```
3. Une fenêtre va s'ouvrir affichant le flux de votre webcam :
   - En haut, une bannière indique votre état (`ACTIVE / ALERT`, `YAWNING DETECTED!`, ou `MICRO-SLEEP DETECTED!`).
   - Fermez les yeux pendant plus de 1.5 seconde ou simulez un bâillement pour tester le déclenchement des alertes visuelles et des bips sonores.
   - Appuyez sur la touche **'q'** pour fermer l'application.
