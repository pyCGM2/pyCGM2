# Releasing pyCGM2

pyCGM2 is distributed as a conda package (`pycgm2`, Windows 64-bit, Python 3.10 and 3.11)
on the [pyCGM2 organization](https://anaconda.org/pyCGM2/pycgm2) of anaconda.org.

The recipe (`recipe/meta.yaml`) reads `__version__` from `pyCGM2/__init__.py` and builds
the code of the git tag `v<__version__>`, not the working copy.

## Overview

```mermaid
flowchart TD
    subgraph SETUP["One-time setup"]
        S1["conda create -n build<br/>conda-build + anaconda-client"]
        S2["anaconda login<br/>(choose anaconda.org)<br/>member of the pyCGM2 organization"]
        S1 --> S2
    end

    subgraph RELEASE["At each release"]
        R1["1. Set the version<br/>__version__ = '5.0rc1' in pyCGM2/__init__.py<br/>+ release.md"]
        R2["2. Commit and push<br/>(code + documentation)"]
        R3["3. Tag the last commit and push the tag<br/>git tag v5.0rc1<br/>git push origin v5.0rc1"]
        R4["4. Build<br/>conda build recipe -c opensim-org -c conda-forge --croot C:\cb"]
        R1 --> R2 --> R3 --> R4
    end

    subgraph BUILD["What conda build does (x2: py310, py311)"]
        B1["Read __version__ from the working copy"]
        B2["Fetch the code of tag v5.0rc1<br/>(git_rev)"]
        B3["pip install . --no-deps<br/>(pyproject.toml, MANIFEST.in:<br/>pyCGM2/Data + pyCGM2/Settings)"]
        B4["Tests: imports + run_test.py<br/>'packaged data OK'"]
        B5["C:\cb\win-64\<br/>pycgm2-5.0rc1-py310_0.conda<br/>pycgm2-5.0rc1-py311_0.conda"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    subgraph TEST["5. Local test"]
        T1["conda create -n test-pycgm2<br/>-c C:\cb -c opensim-org -c conda-forge pycgm2"]
        T2["Nexus PC:<br/>pyCGM2-setup_NexusPackages<br/>pyCGM2-generate_pyCGM2_Nexus"]
        T1 --> T2
    end

    subgraph PUBLISH["6. Upload"]
        P1["anaconda upload -u pyCGM2 --label rc<br/>py310 + py311 .conda files"]
        P2[("anaconda.org/pyCGM2<br/>label rc")]
        P1 --> P2
    end

    subgraph USER["User installation"]
        U1["conda install -c pyCGM2/label/rc<br/>-c opensim-org -c conda-forge pycgm2"]
        U2["Nexus PC:<br/>pyCGM2-setup_NexusPackages<br/>pyCGM2-generate_pyCGM2_Nexus"]
        U1 --> U2
    end

    SETUP --> R1
    R4 --> B1
    B5 --> T1
    T2 -->|OK| P1
    T2 -->|problem| FIX["Fix, then new version<br/>(v5.0rc2) — never move a pushed tag"]
    FIX --> R1
    P2 --> U1
    P1 -.->|network blocks anaconda.org<br/>SSL inspection| NET["Upload from another network"]
```

---

## One-time setup

1. Build environment (keeps the packaging tools apart from the development environment):

   ```
   conda create -n build -c conda-forge conda-build anaconda-client
   ```

2. Log in to anaconda.org (choose **anaconda.org**, not anaconda.com, when prompted):

   ```
   conda activate build
   anaconda login
   anaconda whoami
   ```

   Your personal account must be a member of the `pyCGM2` organization with write access.

---

## Release steps

### 1. Set the version and push everything

- Update `__version__` in `pyCGM2/__init__.py` (e.g. `"5.0rc1"`) and `release.md`.
- Commit and push (including documentation changes).

### 2. Tag the last commit and push the tag

```
git tag v5.0rc1
git push origin v5.0rc1
```

The tag must exist before the build, on the right commit. Never move a tag that has
already been pushed and used: a fix becomes a new version (e.g. `v5.0rc2`).

### 3. Build the package

From the repository root, with the `build` environment activated:

```
conda render recipe -c opensim-org -c conda-forge          # optional, quick check
conda build recipe -c opensim-org -c conda-forge --croot C:\cb
```

- The package is built and tested twice (Python 3.10 and 3.11). The tests must print
  `pyCGM2 <version> - packaged data OK` for each variant (`recipe/run_test.py`).
- The packages are written to `C:\cb\win-64\`.
- `--croot C:\cb` keeps paths short (Windows 260-character path limit).

### 4. Test the package as a user

```
conda create -n test-pycgm2 -c C:\cb -c opensim-org -c conda-forge python=3.10 pycgm2
conda activate test-pycgm2
python -c "import pyCGM2, onnxruntime; print(pyCGM2.__version__, onnxruntime.get_device())"
```

On a computer with Vicon Nexus:

```
pyCGM2-setup_NexusPackages
pyCGM2-generate_pyCGM2_Nexus
```

Check that the pyCGM2 pipelines appear in Nexus.

### 5. Upload to the pyCGM2 organization

```
anaconda upload -u pyCGM2 --label rc C:\cb\win-64\pycgm2-5.0rc1-py310_0.conda C:\cb\win-64\pycgm2-5.0rc1-py311_0.conda
```

- `-u pyCGM2`: uploads to the organization instead of your personal account.
- `--label rc`: release candidates are only installed when explicitly requested.
  Omit it for a final release.
- Some networks (SSL inspection by a proxy) block the connection to anaconda.org
  (`ServerError: API server is unavailable`). Upload from another network in that case.

### 6. Clean up

```
conda env remove -n test-pycgm2
rmdir /s /q C:\cb
```

---

## User installation

Release candidate:

```
conda install -c pyCGM2/label/rc -c opensim-org -c conda-forge pycgm2
```

Final release:

```
conda install -c pyCGM2 -c opensim-org -c conda-forge pycgm2
```

Then, on a computer with Vicon Nexus: `pyCGM2-setup_NexusPackages` and
`pyCGM2-generate_pyCGM2_Nexus`.

---

## Development installation

Dependencies are managed by conda only (`environment.yml`):

```
conda env create -f environment.yml
conda activate pycgm310
pip install -e . --no-deps
```
