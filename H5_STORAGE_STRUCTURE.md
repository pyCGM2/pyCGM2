# Structure du fichier h5 `{ipp}-storage.h5`

Ce fichier est un data store *moveck* (`api = com.moveck.data_store/v0`). Il est produit par
la commande `flow` populate ([pyCGM2/Apps/flow/flowMekPopulate.py](pyCGM2/Apps/flow/flowMekPopulate.py))
et écrit dans le dossier sujet, c'est-à-dire le dossier parent du dossier de session.

Fichier exemple : [Data/019110886-storage.h5](Data/019110886-storage.h5) (CGM2.3, 3 sessions).

## Arborescence

```
/                                              attr: api = "com.moveck.data_store/v0"
└── Session {SessionNumber}/
    └── Analysis {analysisID}/                 attrs: flow-userSettings, userSettingsFile
        ├── Poses/
        │   └── standstill/MTUL/{muscle}_{l|r}               (101,)
        └── {Condition}/
            ├── Preparation/
            │   └── SpatioTemporalParameters/{trial}.c3d/{param}/Cycle{i}     (1,)
            ├── Extraction/
            │   ├── Kinematics/Angles/{trial}.c3d/
            │   ├── Kinetics/Forces/{trial}.c3d/
            │   ├── Kinetics/Moments/{trial}.c3d/
            │   ├── Kinetics/Powers/{trial}.c3d/
            │   ├── EMG/rectify/{trial}.c3d/
            │   ├── EMG/rectify/Envelop/{trial}.c3d/
            │   └── MuscleKinematics/MTUL/{trial}.c3d/
            │         ├── {label}                  (n_frames, 3), ou (n_frames, 1) pour l'EMG
            │         └── events/
            │               ├── Foot Strike/{Left, Right}
            │               ├── Foot Off/{Left, Right}
            │               └── ForcePlateEvents/{Left, Right}
            └── Normalize/
                └── <mêmes branches qu'Extraction>/{trial}.c3d/{label}/Cycle{i}
                                                   (101, 3), ou (101, 1) pour l'EMG
```

## Niveaux

| Niveau | Nom | Origine |
|---|---|---|
| Session | `Session {n}` | `VisitInfo/SessionNumber` des settings |
| Analyse | `Analysis {id}` | option `-a/--analysisID` (1 par défaut) |
| Condition | `Condition1`, `Condition2`… | conditions déclarées dans le fichier `.settings` |
| Essai | `{trial}.c3d` | nom du fichier c3d traité (`Processing_{settings}/`) |
| Cycle | `Cycle0`, `Cycle1`… | cycles de marche détectés sur l'essai |

## Attributs

### Groupe `Analysis {id}`

| Attribut | Type | Contenu |
|---|---|---|
| `flow-userSettings` | str (YAML) | copie complète du fichier `.settings` (Global, SubjectInfo, VisitInfo, MP, conditions…) |
| `userSettingsFile` | str | nom du fichier settings, par ex. `CGM23_v2.settings` |

> `flow-userSettings` contient des données patient (IPP, date de visite, âge, anthropométrie).

### Datasets d'`Extraction`

| Attribut | Exemple | Contenu |
|---|---|---|
| `Channel` | `LHipAngles`, `Voltage.EMG1_Rectify` | nom de la voie d'origine dans le c3d |
| `SampleRate` | `100.0` (cinématique/cinétique), `1000.0` (EMG) | fréquence d'échantillonnage (Hz) |
| `StartTime` | `11.92` | instant du premier échantillon (s) |

### Datasets `Normalize/.../Cycle{i}`

Valeurs en % du cycle (0–100) :

| Attribut | Contenu |
|---|---|
| `footOff` | décollement du pied homolatéral |
| `controlateral_footStrike` | contact du pied controlatéral |
| `controlateral_footOff` | décollement du pied controlatéral |

### Groupe `events`

Le groupe `events` est présent sous chaque `Extraction/.../{trial}.c3d/`. Les datasets sont des
vecteurs 1D d'instants en secondes, dans la même base de temps que `StartTime`.

| Groupe | Datasets |
|---|---|
| `Foot Strike` | `Left`, `Right` |
| `Foot Off` | `Left`, `Right` |
| `ForcePlateEvents` | `Left`, `Right` (contacts valides sur plateforme ; absent s'il n'y en a pas) |

## Familles de données

| Branche | Labels | Shape (Extraction / Normalize) |
|---|---|---|
| `Kinematics/Angles` | `{L,R}{Pelvis,Hip,Knee,Ankle,FootProgress}Angles` et, si le haut du corps est présent, `{L,R}{Neck,Shoulder}Angles` | (n, 3) / (101, 3) |
| `Kinetics/Forces` | `{L,R}GroundReactionForce`, `{L,R}StanGroundReactionForce` (selon les données) | (n, 3) / (101, 3) |
| `Kinetics/Moments` | `{L,R}{Hip,Knee,Ankle}Moment` | (n, 3) / (101, 3) |
| `Kinetics/Powers` | `{L,R}{Hip,Knee,Ankle}Power` | (n, 3) / (101, 3) |
| `EMG/rectify` | `{L,R}{muscle}` (par ex. `LRECFEM`, `RSOLEUS`) | (n_emg, 1) / (101, 1) |
| `EMG/rectify/Envelop` | idem, enveloppe du signal redressé | (n_emg, 1) / (101, 1) |
| `MuscleKinematics/MTUL` | `{muscle}_{l,r}[MuscleLength]` (CGM2.2 et CGM2.3 uniquement) | (n, 3) / (101, 3) |

**Cinétique normalisée.** Seuls les cycles qui tombent sur une plateforme de force sont normalisés
pour `Kinetics/Moments` et `Kinetics/Forces` (`cropToForcePlateGroups`). Ces branches ont donc moins
de cycles que les angles et les puissances.

**Labels EMG.** Ils sont construits à partir de la configuration EMG des settings : préfixe du côté
(`L`/`R`) suivi du nom du muscle.

### Paramètres spatio-temporels

`Preparation/SpatioTemporalParameters` est calculé uniquement pour les conditions dont la tâche
contient « gait ». Chaque paramètre est un groupe par côté (`L…` / `R…`), avec un dataset `(1,)`
par cycle (19 paramètres par côté) :

| Paramètre | Type | Paramètre | Type |
|---|---|---|---|
| `cadence` | float | `stanceDuration` | float |
| `duration` | float | `stancePhase` | int (%) |
| `speed` | float | `swingDuration` | float |
| `stepLength` | float | `swingPhase` | int (%) |
| `strideLength` | float | `simpleStance` | int (%) |
| `strideWidth` | float | `simpleStanceDuration` | float |
| `stepDuration` | float | `doubleStance1` | int (%) |
| `stepPhase` | int (%) | `doubleStance1Duration` | float |
| `doubleStances` | int (%) | `doubleStance2` | int (%) |
| | | `doubleStance2Duration` | float |

### Muscles (`MTUL` et `Poses/standstill/MTUL`)

Il y a 46 muscles du modèle gait2392 par côté (suffixe `_l` / `_r`), soit 92 datasets :

`add_brev`, `add_long`, `add_mag1`, `add_mag2`, `add_mag3`, `bifemlh`, `bifemsh`, `ercspn`,
`ext_dig`, `ext_hal`, `extobl`, `flex_dig`, `flex_hal`, `gem`, `glut_max1`, `glut_max2`,
`glut_max3`, `glut_med1`, `glut_med2`, `glut_med3`, `glut_min1`, `glut_min2`, `glut_min3`,
`grac`, `iliacus`, `intobl`, `lat_gas`, `med_gas`, `pect`, `per_brev`, `per_long`, `per_tert`,
`peri`, `psoas`, `quad_fem`, `rect_fem`, `sar`, `semimem`, `semiten`, `soleus`, `tfl`,
`tib_ant`, `tib_post`, `vas_int`, `vas_lat`, `vas_med`.

Le groupe `Poses/standstill/MTUL` contient les longueurs musculo-tendineuses de la pose statique.
Les labels n'ont pas le suffixe `[MuscleLength]` et les datasets sont des vecteurs `(101,)`. Il
n'est créé que si `musculoskeletal_modelling/pose_standstill/` existe dans le dossier de session.

## Contenu du fichier exemple

| Session | Condition | Essai | Particularités |
|---|---|---|---|
| 1 | Condition1 | `20220323-AB-S-NNNN-dyn 01.c3d` | 13 angles (dont `Neck` et `Shoulder`), 2 forces, 10 EMG |
| 2 | Condition1 | `20230308-AB-PONC-S-NNNN-dyn 05.c3d` | + `MuscleKinematics/MTUL` et `Poses/standstill` |
| 3 | Condition1 | `MARCHE PREB 02.c3d` | 10 angles (membres inférieurs), 4 forces (dont `*StanGroundReactionForce`), 12 EMG (+ `PERLON`) |
| 3 | Condition2 | `MARCHE POSTB 03.c3d` | pas de `Kinetics/Forces` ni de `ForcePlateEvents` |

Le contenu change d'une session à l'autre (labels, muscles EMG, présence des forces et de `MTUL`).
Un lecteur de ce fichier doit parcourir les groupes au lieu de supposer une liste de labels fixe.

## Lecture

Avec h5py :

```python
import h5py

with h5py.File("Data/019110886-storage.h5", "r") as f:
    cond = f["Session 1/Analysis 1/Condition1"]
    for trial, grp in cond["Normalize/Kinematics/Angles"].items():
        knee = grp["LKneeAngles"]
        cycles = [knee[c][()] for c in knee]          # liste d'arrays (101, 3)
        foot_off = [knee[c].attrs["footOff"] for c in knee]
```

Avec moveck, il faut importer `pyCGM2` en premier : c'est lui qui ajoute l'API moveck au `sys.path`.
Voir aussi `pyCGM2.Mek.mek.mekQuery` et `pyCGM2.Mek.mek.mekStore`.
