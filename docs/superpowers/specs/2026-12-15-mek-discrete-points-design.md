# mekDiscretePoints — design

## Intention

Extraire les points discrets (Benedetti, MaxMin, Goldberg) directement depuis un fichier
`{ipp}-storage.h5` produit par `flowMekPopulate`, sans repasser par les c3d ni par une instance
`Analysis`. Portage de `pyCGM2/Processing/DiscretePoints/` vers l'écosystème Mek.

## Objectifs / non-objectifs

- Objectif : un module `pyCGM2/Mek/mek/mekDiscretePoints.py` qui, à partir d'un groupe moveck
  (typiquement `Session n/Analysis k/ConditionX`), renvoie un `pandas.DataFrame`.
- Mêmes procédures, mêmes labels, mêmes colonnes que l'ancien module, plus une colonne `Trial`.
- Non-objectif : écrire les résultats dans le h5 (décision : **DataFrame seulement**).
- Non-objectif : intégration à `flowMekPopulate` ou à une commande `flow`.
- Anti-objectif : modifier le module `Processing/DiscretePoints` existant.

## Approche

Calquée sur `mekScore` (portage existant de `Processing/Scores`) :

- `DiscretePointsFilter(procedure, group, modelInfo=None, subjInfo=None, condExpInfo=None)`,
  `getOutput()` → DataFrame, avec ajout des colonnes d'infos comme aujourd'hui.
- Procédures `BenedettiProcedure`, `MaxMinProcedure`, `GoldbergProcedure`, méthode
  `detect(group)`.
- Les cycles sont lus sous `Normalize/Kinematics/Angles` et `Normalize/Kinetics/Moments` du
  groupe. Chaque cycle garde le nom de l'essai (`{trial}.c3d`) et son index `Cycle{i}`.
- Correspondance des phases :
  - `stancePhase` → attribut `footOff` du cycle,
  - `doubleStance1` → attribut `controlateral_footOff` du cycle.
  Les événements sont donc propres à chaque cycle, y compris pour la cinétique (moins de cycles,
  rognés aux plateformes).
- Un label absent du groupe (pas de moments, par ex.) est ignoré, équivalent des
  `try/except KeyError` actuels.

Approches écartées : adapter le store en objet `Analysis` (lourd, perd l'appariement cycle /
événements) ; ajouter un mode h5 dans l'ancien module (mélange deux mondes).

## Contraintes

- Environnement `dev310`, `import pyCGM2` avant moveck.
- `gatherCycles` (mekLib) perd le nom de l'essai : une lecture qui conserve le chemin est
  nécessaire (nouvelle fonction, `gatherCycles` reste inchangée).

## Décisions de l'implémenteur

- Correction du bug `HR4` (bassin, max rotation transverse) : axe Z / colonne 2 au lieu de Y /
  colonne 1.
- MaxMin sur les moments : la phase d'appui vient du `footOff` du cycle de moment lui-même
  (l'ancien code lisait le `pst` cinématique avec l'index du cycle cinétique, donc un autre cycle).
- MaxMin : `LPelvisAngles` traité une seule fois (doublon dans l'ancien `detect`).
- MaxMin : imbrication des boucles corrigée. Dans l'ancien `__getExtrema`, les blocs maxST, minSW
  et maxSW sont imbriqués dans la boucle des cycles de minST (lignes répétées, labels écrasés, lignes
  de swing nommées « Benedetti »). Version mek : pour chaque axe, quatre blocs minST, maxST, minSW,
  maxSW, une boucle sur les cycles chacun, tous nommés `MaxMin`.
- Benedetti : erreurs de codage corrigées — lignes frame `TAM1`-`TAM3` ajoutées (jamais
  ajoutées dans l'ancien code), label `TA9` au lieu de `TK9`, règle `A5` qui compare
  `values[beginFrame+ind]` (index du cycle complet), description `desc[1]` sur les lignes frame.
  Conservés tels quels (questions de convention, à trancher par l'utilisateur) : `AM3`/`AM4`
  lisent la colonne 2 avec l'axe « Y », sens min/max des moments de rotation hanche vs genou,
  valeurs « NA » (chaînes) dans `Value`.
- Goldberg : `doubleStance2` = `footOff - controlateral_footStrike` ; les cycles d'angle du genou
  associés à un cycle de moment sont ceux de même essai et même `Cycle{i}`.
- `pointSuffix` : les labels lus sont suffixés (`LKneeAngles_sfx`), mais `VariableLabel` reste
  le label sans suffixe dans les trois procédures (l'ancien Goldberg gardait le suffixe, les
  anciens Benedetti et MaxMin non).
- Événement controlatéral absent : mekNormalize écrit `controlateral_footOff` /
  `controlateral_footStrike` = 0 quand l'événement n'est pas dans le cycle. Un cycle n'est
  valide que si 0 < `controlateral_footOff` < `controlateral_footStrike` < `footOff` < 100 ;
  sur un cycle invalide, les points qui lisent `doubleStance1` ou `doubleStance2` (`H2`, `K2`,
  `A2`, `G6`) valent « NA » avec le commentaire « missing contralateral event », et un
  avertissement (LOGGER) est émis par label concerné.
- Le reste des calculs reproduit l'ancien code à l'identique.
- Colonne `Cycle` : index du cycle dans l'essai (`Cycle{i}`), colonne `Trial` : nom de l'essai.
- Test sur `Data/019110886-storage.h5`, avec comparaison à l'ancien module quand une
  `Analysis` équivalente est disponible.
