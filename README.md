# DiffRAD

An open-source library based on PyTorch for differentiable computation of radiomic features from medical images.

<p align="center">
  <img src="assets/Differentiable GLRLM.gif" alt="Differentiable GLRLM" width="600">
  <br>
  <em>Illustration of the differentiable GLRLM algorithm.</em>
</p>

## Supported Feature Families

- **First-Order Statistics** (Histogram) — 19 features
- **GLCM** (Gray Level Co-occurrence Matrix) — 24 features
- **GLRLM** (Gray Level Run Length Matrix) — 16 features
- **GLDM** (Gray Level Dependence Matrix) — 14 features
- **NGTDM** (Neighbouring Gray Tone Difference Matrix) — 5 features

Refer to `./test/` for example usage.

## Modified PyRadiomics

For better flexibility in PyRadiomics usage, we modify the PyRadiomics code to provide:

1. **Access to intermediate computation steps** — access to matrices before feature computation
2. **Direction-specific feature computation** — compute features for individual directions rather than using averaged values across all directions. PyRadiomics computes GLCM and GLRLM using 4 directions with distance 1 by default; use `angle=None` to replicate this behavior.
3. **Customized image discretization** — enhanced control over binning parameters
4. **Full mask support** — allow complete mask usage (fixed in PyRadiomics 3.1.0)

All modifications are documented in `MODIFICATIONS.md`.

**Installation:** If you want to use this modified PyRadiomics, you need to uninstall your previous PyRadiomics installation and reinstall this modified version. Refer to the installation steps for Windows in `MODIFICATIONS.md`.

Please refer to `./pyradiomics_api.py` and `./test/test_feature_computer_{first_order, glcm, glrlm, gldm}.ipynb` for usage examples of the modified package for image binning and feature computation.

## Project Structure

```
./
├── test/                         # Accuracy, Jacobian, optimization, and speed benchmarks
├── assets/                       # Demo images and fonts
├── pyradiomics-master/           # Modified PyRadiomics package
├── diffhist.py                   # Differentiable First-Order Statistics
├── diffglcm.py                   # Differentiable GLCM
├── diffglrlm.py                  # Differentiable GLRLM
├── diffgldm.py                   # Differentiable GLDM
├── diffngtdm.py                  # Differentiable NGTDM
├── kdeglcm.py                    # KDE-based GLCM (baseline)
└── pyradiomics_api.py            # Wrapper for modified PyRadiomics
```

## Citation

Yuan, Yijie, et al. "End-to-end Deep Learning Restoration of GLCM Features from Blurred and Noisy Images." *Medical Imaging 2024: Computer-Aided Diagnosis*, vol. 12927, SPIE, 2024, pp. 129271C, doi:10.1117/12.3006205.

Yuan, Yijie, et al. "Recovery of GLRLM Features in Degraded Images Using Deep Learning and Image Property Models." *Medical Imaging 2025: Image Processing*, vol. 13406, SPIE, 2025, pp. 134062B, doi:10.1117/12.3047257.

## License

[![CC BY-NC-SA 4.0][cc-by-nc-sa-shield]][cc-by-nc-sa]

This work is licensed under a
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License][cc-by-nc-sa].

[![CC BY-NC-SA 4.0][cc-by-nc-sa-image]][cc-by-nc-sa]

[cc-by-nc-sa]: http://creativecommons.org/licenses/by-nc-sa/4.0/
[cc-by-nc-sa-image]: https://licensebuttons.net/l/by-nc-sa/4.0/88x31.png
[cc-by-nc-sa-shield]: https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg