# Electrostatic Volume-Surface Integral Equation--Boundary Element Method Coupling

> This repository example demonstrates how to assemble and solve **Volume-Surface Integral Equation (VSIE)** system and coupled **Volume-Surface Integral Equation--Boundary Element Method (VSIE-BEM)** system for a one-interface and two-interfaces electrostatic model, and how to use the resulting solution to calculate the solvation energy of a charged molecule.

---

## Overview

This repository contains the following Jupyter notebook files `VSIE_1_Interface.ipynb`, `VSIE_2_Interfaces.ipynb` and `VSIE-BEM_Coupling.ipynb`, along with the reference surface mesh files for the molecules in the `Mesh` folder and information on the point charges of the molecules in the `PQR` folder. A `vsie` folder is included, containing all the .py files for working with VSIE and BEM.

This repository accompanies the manuscript "*Solving the Poisson-Boltzmann Equation with Volume-Surface Integral Equations*."
A preprint can be found on arXiv.

---

## Installation

Download the repository and create a [conda environment](https://docs.conda.io/projects/conda/en/latest/user-guide/install/download.html) using the `environment.yml` file as

```
conda env create -f environment.yml
```
Which contains essential libraries such as NumPy, Numba, Trimesh, and Rtree.


## Acknowledgements

- This work was financially supported by the Agencia Nacional de Investigación y Desarrollo (ANID), Chile. AAM acknowledges the support of DOCTORADO BECAS CHILE 72250237 [ANID]. CDC acknowledges the support of FONDECYT 1261879 and ANID CCTVal CIA2500027 [ANID]. EW acknowledges the support of FONDECYT 1230642 [ANID].

---

## Authors

- Mauricio Guerrero-Montero ([@MauricioGM95](https://github.com/MauricioGM95))
- Ignacio Labarca-Figueroa ([@ignacio-labarca](https://github.com/ignacio-labarca))
- Alberto Almuna-Morales ([@aalmuna](https://github.com/aalmuna))
- Danilo Aballay ([@daniloaballayf](https://github.com/daniloaballayf))
- Christopher D. Cooper ([@cdcooper84](https://github.com/cdcooper84))
- Elwin van 't Wout ([@evantwout](https://github.com/evantwout))

---


