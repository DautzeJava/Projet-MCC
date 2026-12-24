# Projet-MCC — DC Electric Motor (BA1 Annual Project)

Engineering project completed during the first year (BA1) at **École polytechnique de Bruxelles (ULB)**.  
The goal of the project was to design, model, manufacture, and test a functional **DC electric motor** (*Moteur à Courant Continu*).

---

## Contents

### Electromechanical Modeling & Calculations (`*.py`)
- **`modele_projet.py`** — Analytical DC motor model computing steady-state angular velocity, electromechanical time constant, lifted height over time, and minimum starting voltage for a given load mass and supply voltage.
- **`prediction_mcc.py`** — Performance prediction script based on the motor model parameters.
- **`calcule_inertie_reducteur.py`** — Moment of inertia calculations for the gearbox / reduction stage.
- **`calcule_inertie_stator.py`** — Moment of inertia calculations for the stator assembly.

### 3D-Printable Mechanical Parts (`*.stl`)
- **`rotor_collecteur_v3.stl`** — Rotor and commutator assembly (v3).
- **`gear-12.stl`** — 12-tooth drive gear.
- **`gear-36.stl`** — 36-tooth driven gear (3:1 reduction ratio).
- **`spool-5mm.stl`** — 5 mm spool/drum used for lifting tests.

### Documentation Assets
- `Screenshot 2026-12-02 *.png` — Project screenshots, modeling results, and CAD captures.

---

## Usage

Run any modeling script with Python 3:

```bash
python modele_projet.py
python prediction_mcc.py
python calcule_inertie_reducteur.py
python calcule_inertie_stator.py
```

---

## Context
- **Course / Program:** BA1 Annual Project — École polytechnique de Bruxelles (ULB)
- **Author:** Félix P. (`DautzeJava`)
