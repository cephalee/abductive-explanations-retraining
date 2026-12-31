# Protocole

**Question :** une explication garantie pour un modèle reste-t-elle garantie quand on réentraîne ce modèle ?

**Modèles :** arbres de décision, puis arbres boostés.

## Hypothèses

**H1.** Pour un même client et à taille égale, on parie que les *sufficient reasons* garantissent plus souvent la prédiction sur les nouveaux modèles que les variables choisies par SHAP, parce qu'elles sont garanties sur le modèle de départ, contrairement à celles de SHAP. On a tort si les variables choisies par SHAP la garantissent autant ou plus souvent.

**H2.** Pour un même client, on parie que les *sufficient reasons* les plus grandes garantissent plus souvent la prédiction sur les nouveaux modèles que les plus petites, parce que la population couverte par une *sufficient reason* plus grande est plus faible, donc la probabilité qu'un profil soit faux est moins grande. On a tort si les plus petites la garantissent autant ou plus souvent.

**H3.** Pour les clients sur lesquels les 20 modèles sont d'accord, on parie que le coût moyen sera supérieur à V, parce que l'expérience aura 10 modèles de plus que le pilote. La probabilité que l'explication casse sur au moins un modèle est donc plus grande, et il faudra alors ajouter des variables. On a tort s'il est inférieur ou égal à V.

- Coût = taille de l'explication réparée / taille de l'explication de départ.
- V vient du pilote : 1 jeu de données, 10 modèles réentraînés.
- V est fixé après le pilote et avant l'expérience complète.
- V = 1.54
- Le jeu de données du pilote n'est pas réutilisé pour tester H3.

Une hypothèse est validée si elle est vraie sur au moins 8 jeux sur 10, et perdue si elle est vraie sur au plus 2 jeux sur 10. Sinon, on ne peut pas conclure.

## Mesure

1. On mesure le pourcentage d'ensembles de variables qui garantissent la prédiction sur le nouveau modèle.
2. On donne la moyenne et l'écart-type sur 20 modèles réentraînés.
3. On compare SHAP et la *sufficient reason* à taille égale.
4. Les variables de SHAP sont classées en valeur absolue.
5. Pour H2, chaque explication d'un client donne un point, sa taille et sa survie (la part de modèles sur lesquels elle tient). Le score du client est la pente de la droite de régression sur ces points. On exclut les clients dont toutes les explications ont la même taille. Sur un jeu, H2 est vraie si la pente moyenne des clients est positive, et fausse si elle est nulle ou négative.

## Réentraînement

On garde les réglages fixes et on change seulement les données par bootstrap, pour savoir que les cassures viennent des données.
La profondeur est choisie parmi {3, 5, 7} par validation croisée sur les données d’entraînement, en gardant le meilleur F1 macro moyen. Elle reste ensuite la même pour tous les modèles de ce jeu de données.
Le modèle de départ est aussi entraîné sur un bootstrap.

## Clients

1. Les clients viennent du test, séparé avant le bootstrap.
2. On tire 50 clients au hasard par jeu de données.
3. On tire 30 ordres de suppression au hasard par client.
4. On écarte un client quand la réponse diffère de celle du modèle de départ :
   - H1 et H2 : modèle par modèle
   - H3 : dès qu'un seul des 20 modèles change.
5. On donne toujours le nombre de clients écartés.

## Jeux de données

10 jeux de données publics, à 2 classes, avec 10 à 30 variables avant encodage et au moins 1 000 lignes.
Liste (identifiants OpenML) : 1067, 958, 1021, 847, 761, 45026, 1019, 846, 821, 42477.

## Limites

- Le bootstrap n'imite pas l'évolution des clients dans le temps.
- Pour H3, les clients gardés sont les plus faciles, ceux sur lesquels tous les modèles sont d'accord.
- V vient d'un jeu à 10 variables, où le coût maximum est plus petit que sur un jeu à 30 variables. H3 est donc un peu avantagée. On donne le nombre de variables à côté de chaque coût.

