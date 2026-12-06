# Publier une version de pyCGM2

pyCGM2 est distribué sous forme de paquet conda (`pycgm2`, Windows 64 bits, Python 3.10 et 3.11)
sur l'[organisation pyCGM2](https://anaconda.org/pyCGM2/pycgm2) d'anaconda.org.

La recipe (`recipe/meta.yaml`) lit `__version__` dans `pyCGM2/__init__.py` et construit
le code du tag git `v<__version__>`, et non le dossier de travail.

## Vue d'ensemble

```mermaid
flowchart TD
    subgraph SETUP["Préparation (une seule fois)"]
        S1["conda create -n build<br/>conda-build + anaconda-client"]
        S2["anaconda login<br/>(choisir anaconda.org)<br/>compte membre de l'organisation pyCGM2"]
        S1 --> S2
    end

    subgraph RELEASE["À chaque version"]
        R1["1. Fixer la version<br/>__version__ = '5.0rc1' dans pyCGM2/__init__.py<br/>+ release.md"]
        R2["2. Commit et push<br/>(code + documentation)"]
        R3["3. Tag sur le dernier commit, puis push du tag<br/>git tag v5.0rc1<br/>git push origin v5.0rc1"]
        R4["4. Build<br/>conda build recipe -c opensim-org -c conda-forge --croot C:\cb"]
        R1 --> R2 --> R3 --> R4
    end

    subgraph BUILD["Ce que fait conda build (x2 : py310, py311)"]
        B1["Lit __version__ dans le dossier de travail"]
        B2["Récupère le code du tag v5.0rc1<br/>(git_rev)"]
        B3["pip install . --no-deps<br/>(pyproject.toml, MANIFEST.in :<br/>pyCGM2/Data + pyCGM2/Settings)"]
        B4["Tests : imports + run_test.py<br/>'packaged data OK'"]
        B5["C:\cb\win-64\<br/>pycgm2-5.0rc1-py310_0.conda<br/>pycgm2-5.0rc1-py311_0.conda"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    subgraph TEST["5. Test local"]
        T1["conda create -n test-pycgm2<br/>-c C:\cb -c opensim-org -c conda-forge pycgm2"]
        T2["PC avec Nexus :<br/>pyCGM2-setup_NexusPackages<br/>pyCGM2-generate_pyCGM2_Nexus"]
        T1 --> T2
    end

    subgraph PUBLISH["6. Publication"]
        P1["anaconda upload -u pyCGM2 --label rc<br/>fichiers .conda py310 + py311"]
        P2[("anaconda.org/pyCGM2<br/>label rc")]
        P1 --> P2
    end

    subgraph USER["Installation utilisateur"]
        U1["conda install -c pyCGM2/label/rc<br/>-c opensim-org -c conda-forge pycgm2"]
        U2["PC avec Nexus :<br/>pyCGM2-setup_NexusPackages<br/>pyCGM2-generate_pyCGM2_Nexus"]
        U1 --> U2
    end

    SETUP --> R1
    R4 --> B1
    B5 --> T1
    T2 -->|OK| P1
    T2 -->|problème| FIX["Corriger, puis nouvelle version<br/>(v5.0rc2) — ne jamais déplacer un tag poussé"]
    FIX --> R1
    P2 --> U1
    P1 -.->|réseau qui bloque anaconda.org<br/>inspection SSL| NET["Faire l'upload depuis un autre réseau"]
```

---

## Préparation (une seule fois)

1. Environnement de build (garde les outils de packaging à part de l'environnement de développement) :

   ```
   conda create -n build -c conda-forge conda-build anaconda-client
   ```

2. Connexion à anaconda.org (à l'invite, choisir **anaconda.org**, pas anaconda.com) :

   ```
   conda activate build
   anaconda login
   anaconda whoami
   ```

   Ton compte personnel doit être membre de l'organisation `pyCGM2`, avec le droit d'écriture.

---

## Étapes à chaque version

### 1. Fixer la version et tout pousser

- Mettre à jour `__version__` dans `pyCGM2/__init__.py` (par exemple `"5.0rc1"`) et `release.md`.
- Commit et push (y compris les modifications de la documentation).

### 2. Poser le tag sur le dernier commit et le pousser

```
git tag v5.0rc1
git push origin v5.0rc1
```

Le tag doit exister avant le build, sur le bon commit. Ne jamais déplacer un tag déjà
poussé et utilisé : une correction devient une nouvelle version (par exemple `v5.0rc2`).

### 3. Construire le paquet

Depuis la racine du dépôt, avec l'environnement `build` activé :

```
conda render recipe -c opensim-org -c conda-forge          # facultatif, contrôle rapide
conda build recipe -c opensim-org -c conda-forge --croot C:\cb
```

- Le paquet est construit et testé deux fois (Python 3.10 et 3.11). Les tests doivent afficher
  `pyCGM2 <version> - packaged data OK` pour chaque variante (`recipe/run_test.py`).
- Les paquets sont écrits dans `C:\cb\win-64\`.
- `--croot C:\cb` garde des chemins courts (limite Windows de 260 caractères).

### 4. Tester le paquet comme un utilisateur

```
conda create -n test-pycgm2 -c C:\cb -c opensim-org -c conda-forge python=3.10 pycgm2
conda activate test-pycgm2
python -c "import pyCGM2, onnxruntime; print(pyCGM2.__version__, onnxruntime.get_device())"
```

Sur un PC avec Vicon Nexus :

```
pyCGM2-setup_NexusPackages
pyCGM2-generate_pyCGM2_Nexus
```

Vérifier que les pipelines pyCGM2 apparaissent dans Nexus.

### 5. Publier sur l'organisation pyCGM2

```
anaconda upload -u pyCGM2 --label rc C:\cb\win-64\pycgm2-5.0rc1-py310_0.conda C:\cb\win-64\pycgm2-5.0rc1-py311_0.conda
```

- `-u pyCGM2` : publie sur l'organisation et non sur ton compte personnel.
- `--label rc` : les release candidates ne sont installées que si on les demande explicitement.
  Enlever cette option pour une version finale.
- Certains réseaux (inspection SSL par un proxy) bloquent la connexion à anaconda.org
  (`ServerError: API server is unavailable`). Dans ce cas, faire l'upload depuis un autre réseau.

### 6. Ménage

```
conda env remove -n test-pycgm2
rmdir /s /q C:\cb
```

---

## Installation utilisateur

Release candidate :

```
conda install -c pyCGM2/label/rc -c opensim-org -c conda-forge pycgm2
```

Version finale :

```
conda install -c pyCGM2 -c opensim-org -c conda-forge pycgm2
```

Ensuite, sur un PC avec Vicon Nexus : `pyCGM2-setup_NexusPackages` puis
`pyCGM2-generate_pyCGM2_Nexus`.

---

## Installation pour le développement

Les dépendances sont gérées uniquement par conda (`environment.yml`) :

```
conda env create -f environment.yml
conda activate pycgm310
pip install -e . --no-deps
```
