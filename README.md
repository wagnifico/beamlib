# Beamlib

Library for performing acoustic beamforming from signal obtained with an array of microphones.

This is part of the POLA3 project.

Wagner Gonçalves Pinto

## Methods

- classical delay-and-sum algorithm
- DAMAS - https://doi.org/10.1016/j.jsv.2005.12.046
- CLEAN-PSF - https://doi.org/10.2514/6.2007-3436
- CLEAN-SC - https://doi.org/10.2514/6.2007-3436

## Implemented microphone arrays

- Rectangular grid
- Archimedean spiral
- Dougherty log-spiral array
- Arcondoulis array 
- Underbrink

# Installation

Clone this repository. You may either load the files directly (package is located in src/beamlib) or install it using pip (from this folder):

```shell
pip install .
```

