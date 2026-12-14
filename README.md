# pyCGM2

| Type          | Status |
|---------------|--------|
| License       | [![License: CC BY-SA 4.0](https://licensebuttons.net/l/by-sa/4.0/80x15.png)](https://creativecommons.org/licenses/by-sa/4.0/) |
| Conda package | [![Anaconda version](https://anaconda.org/pyCGM2/pycgm2/badges/version.svg)](https://anaconda.org/pyCGM2/pycgm2) |
| Documentation | [![Documentation](https://github.com/pyCGM2/pyCGM2/actions/workflows/deploy_documentation.yml/badge.svg)](https://pycgm2.github.io/pyCGM2/) |
| platforms | [![Anaconda-Server Badge](https://anaconda.org/pycgm2/pycgm2/badges/platforms.svg)](https://anaconda.org/pycgm2/pycgm2) |
| Download | [![Anaconda-Server Badge](https://anaconda.org/pycgm2/pycgm2/badges/downloads.svg)](https://anaconda.org/pycgm2/pycgm2) |
| Documentation | |



`pyCGM2` is an open-source Python library for gait analysis based on the **Conventional Gait Model (CGM)**.  
It is designed for both research and clinical use, with a particular focus on compatibility with **Vicon Nexus**, **Qualisys Track Manager (QTM)**, **OpenSim**, and **IMU-based** workflows.

---

## 🔗 Project Links

- 🌐 Main website: [pycgm2.netlify.app](https://pycgm2.netlify.app)
- 📚 API Documentation: [pyCGM2 GitHub Pages](https://pycgm2.github.io/pyCGM2/)
- 📦 Conda package: [anaconda.org/pyCGM2/pycgm2](https://anaconda.org/pyCGM2/pycgm2)

---

## 📦 Installation

**Requirements:** Windows 64-bit, [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda.  
pyCGM2 runs with Python 3.10 or 3.11. Its dependencies (OpenSim, btk, numpy…) come from the
`opensim-org` and `conda-forge` channels.

Open an **Anaconda Prompt** and create a dedicated environment:

```bash
conda create -n pycgm2 -c pyCGM2/label/rc -c opensim-org -c conda-forge python=3.10 pycgm2
conda activate pycgm2
```

> Version 5.0 is currently a release candidate, published under the `rc` label
> (`-c pyCGM2/label/rc`). Final releases are installed with `-c pyCGM2`.

Check the installation:

```bash
python -c "import pyCGM2; print(pyCGM2.__version__)"
```

To update pyCGM2 later, run the same channels with `conda update`:

```bash
conda update -n pycgm2 -c pyCGM2/label/rc -c opensim-org -c conda-forge pycgm2
```

---

## ⚙️ Integration with Vicon Nexus

On a computer with **Vicon Nexus**, run the following two commands **from the activated
pyCGM2 environment** (`conda activate pycgm2`):

```bash
pyCGM2-setup_NexusPackages
pyCGM2-generate_pyCGM2_Nexus
```

- `pyCGM2-setup_NexusPackages` finds the most recent Nexus installation and installs its
  Python packages (`viconnexusapi`, `viconnexusutils`) into the active environment.
  If the installation fails, run the Anaconda Prompt as administrator.
- `pyCGM2-generate_pyCGM2_Nexus` creates two Nexus pipelines, `pyCGM2-<env>-CGM23` and
  `pyCGM2-FLOW-<env>-CGM23`, directly in
  `C:\Users\Public\Documents\Vicon\Nexus2.x\Configurations\Pipelines`.
  The pipelines run pyCGM2 through an activation script written to `%APPDATA%\pyCGM2`.

Restart Nexus to see the pipelines.  
Run `pyCGM2-generate_pyCGM2_Nexus` again after each update of pyCGM2 or if you use another
environment.

---

## ⚙️ Integration with Qualisys Track Manager (QTM)

- **pyCGM2 menu in QTM:** add the script `pyCGM2/Apps/QtmApps/qtm-scripting/pycgm2-scripting.py`
  of your installation in QTM (*Project Options > Miscellaneous > Scripting*). It provides gap filling,
  gait event detection and a session overview.
- **CGM2 workflow (modelling and Word report):** the QTM project files (AIM models, marker set,
  project settings and processing templates) are in
  [`ressources/qualisys_CGM2_workflow`](ressources/qualisys_CGM2_workflow) — see its README.

To find where pyCGM2 is installed:

```bash
python -c "import pyCGM2, os; print(os.path.dirname(pyCGM2.__file__))"
```

---

## 🛠 Development installation

Clone the repository, then, from its folder:

```bash
conda env create -f environment.yml
conda activate pycgm310
pip install -e . --no-deps
```

Dependencies are managed by conda only (`environment.yml`), hence `--no-deps`.  
The procedure to build and publish the conda package is described in [RELEASING.md](RELEASING.md)
([version française](RELEASING_fr.md)).

---

## 📚 Building the documentation

The [online documentation](https://pycgm2.github.io/pyCGM2/) is rebuilt automatically at each
push on `Master`. To build it yourself, you need a clone of the repository and the development
environment above (`environment.yml` already contains Sphinx and its extensions).

From the repository folder, with the `pycgm310` environment activated:

```bash
sphinx-build -b html docs/source docs/_build/html
```

Then open `docs/_build/html/index.html` in your browser.

- The API pages (`docs/source/**/generated/`) are generated at each build from the docstrings
  of the code; they are not tracked by git.
- Sphinx imports pyCGM2 to read its docstrings: the code of the clone is documented, not the
  installed conda package.
- **Windows path length:** the generated pages have long file names. If the build fails with
  `FileNotFoundError` or "path too long" errors, clone the repository in a short folder
  (e.g. `C:\dev\pyCGM2`), or write the output elsewhere:
  `sphinx-build -b html docs/source C:\docs-pycgm2`.

---

## 📣 Contributions & Issues

We welcome contributions, bug reports, and feature suggestions!  
Please use the [GitHub Issue Tracker](https://github.com/pyCGM2/pyCGM2/issues) for any feedback or questions.

---

## 📜 License

This project is licensed under the [Creative Commons BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.

---

## 📜 Release notes

[See the full release notes](./release.md)
