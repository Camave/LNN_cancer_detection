# BreastMNIST Classification using Hybrid CNN-CfC Architecture

Ce projet propose une approche hybride pour la classification d'images médicales (BreastMNIST). Il combine la puissance d'extraction de caractéristiques des **Réseaux de Neurones Convolutifs (CNN)** avec la dynamique temporelle des **Liquid Neural Networks (CfC - Closed-form Continuous-time)**.



## 📌 Description du Projet

L'objectif est de classer les images d'échographies mammaires du dataset **MedMNIST** en deux catégories (bénigne ou maligne). Au lieu d'utiliser un classifieur linéaire classique en fin de réseau, nous utilisons une couche **CfC (Liquid Neural Network)** qui permet une modélisation plus robuste et flexible des données extraites.

## 📂 Structure du projet

Le projet est organisé comme suit :

* **model/** : Contient les définitions des architectures.
    * `model.py` : Implémente `LNN` et `LNN_2`.
* **train/** : Contient les scripts d'entraînement et d'évaluation.
    * `train.py` : Script principal pour charger les données, entraîner le modèle et afficher les performances.

## 🛠️ Installation

Assurez-vous d'avoir Python installé, puis installez les dépendances nécessaires :

```bash
pip install torch torchvision medmnist ncps matplotlib