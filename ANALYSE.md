# Analyse des résultats

Évaluation sur 154 scènes et 632 objets annotés. Le Mean IoU est calculé sur
les vrais positifs uniquement.

## 1. Choix des paramètres

| Réglage | ratio | min_matches | min_inliers |
|---|---|---|---|
| Initial | 0,75 | 10 | 8 |
| Final | 0,80 | 7 | 6 |

| Évaluation | Réglage | Precision | Recall | F1 | Mean IoU |
|---|---|---|---|---|---|
| Reconnaissance | Initial | 1,000 | 0,658 | 0,794 | - |
| Reconnaissance | Final | 0,998 | 0,752 | 0,857 | - |
| Avec IoU ≥ 0,5 | Initial | 0,981 | 0,646 | 0,779 | 0,930 |
| Avec IoU ≥ 0,5 | Final | 0,975 | 0,734 | 0,838 | 0,919 |

Le réglage initial était trop strict. Le réglage final retrouve 59 objets de
plus (475 contre 416) pour un seul faux positif de reconnaissance. Avec l'IoU,
on gagne 56 détections correctes et les faux positifs passent de 8 à 12.

## 2. Objets les plus faciles

Cereal Flakes (F1 = 0,988), Cereal Chex (0,986) et Casquette Blanche (0,975) en
reconnaissance. Les emballages imprimés sont riches en texture, ce qui donne
probablement beaucoup de points clés distinctifs à SIFT.

## 3. Objets les plus difficiles

Bol Jaune (F1 = 0,714), Bol Vert (0,731), Mug Jaune (0,744) et Mug Blanc
(0,754). Ces objets ont des surfaces unies, donc probablement peu de points
clés. SIFT travaille sur l'image en niveaux de gris : la couleur, qui
distinguerait le bol jaune du bol vert, n'est pas utilisée.

## 4. Localisation

La localisation est globalement précise (Mean IoU = 0,919). Elle est moins
bonne pour Cereal Flakes (0,799), Cereal Chex (0,840) et Canette Blanche
(0,846). Explication probable : une homographie suppose une surface plane,
alors qu'une boîte vue de biais montre plusieurs faces et qu'une canette est
cylindrique.

## 5. Influence des images de référence

Les 396 images de référence sont des découpes exactes de scènes évaluées. Pour
certaines scènes, le système compare donc un objet avec sa propre image, ce qui
rend les scores optimistes.

Test complémentaire (`python evaluation.py --sans-refs`) : pour chaque scène,
les références découpées dans celle-ci sont ignorées.

| Évaluation | Precision | Recall | F1 | Mean IoU |
|---|---|---|---|---|
| Reconnaissance | 0,995 | 0,294 | 0,454 | - |
| Avec IoU ≥ 0,5 | 0,818 | 0,242 | 0,374 | 0,723 |

Le système généralise donc mal aux vues absentes de ses références. Les
emballages résistent le mieux (F1 de reconnaissance : Cereal Flakes 0,950,
Cereal Chex 0,909), alors que Bol Vert (0), Mug Blanc (0,051) et Bol Jaune
(0,105) s'effondrent. Le dataset n'a pas été modifié : les références sont
seulement ignorées pendant ce test.

## 6. Limites

- Le système manque environ un quart des objets (Recall = 0,752), et bien plus
  quand la vue exacte n'est pas parmi les références.
- Au plus une instance de chaque classe est détectée par scène.
- La suppression des doublons peut retirer un objet presque entièrement
  recouvert par la boîte d'un autre.
- Chaque scène est comparée à toutes les images de référence, donc le temps de
  calcul augmente avec le nombre d'objets.
- Les paramètres ont été choisis sur 39 des scènes qui servent aussi à
  l'évaluation : les scores peuvent être légèrement optimistes.
