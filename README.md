# DiffRad

A differentiable computing package for radiomics feature extraction from medical images.

## Differentiable Radiomics Computing

### Currently Supported Features

- **GLCM** (Gray Level Co-occurrence Matrix)
- **GLRLM** (Gray Level Run Length Matrix)
- **First Order**

Refer to `./test/` for example usage.

## Modified PyRadiomics

For better flexibility in PyRadiomics usage, we modify the PyRadiomics code to provide:

1. **Access to intermediate computation steps** - Access to matrices before feature computation
2. **Direction-specific feature computation** - Compute features for individual directions rather than using averaged values across all directions. PyRadiomics computes GLCM and GLRLM using 4 directions with distance 1 by default; use `angle=None` to replicate this behavior.
3. **Customized image discretization** - Enhanced control over binning parameters
4. **Full mask support** - Allow complete mask usage (fixed in PyRadiomics 3.1.0)

All modifications are documented in `MODIFICATION.MD`. 

**Installation:** If you want to use this modified PyRadiomics, you need to uninstall your previous PyRadiomics installation and reinstall this modified version. Refer to the installation steps for Windows in `MODIFICATION.md`.

Please refer to `./pyradiomics_api.py` and `./test/test_feature_computer_{first_order, glcm, glrlm}.ipynb` for usage examples of the modified package for image binning and feature computation. 

## Project Structure

```
./
├── img/                          # Example demonstration images
├── pyradiomics-master/           # Modified PyRadiomics package
├── diffglcm.py                   # Proposed algorithm for differentiable GLCM computation
├── diffglrlm.py                  # Proposed algorithm for differentiable GLRLM computation
├── diffhist.py                   # Proposed algorithm for differentiable Histogram and First-order features computation 
├── kdeglcm.py                    # KDE-based GLCM implementation
└── test/
    ├── test_feature_computer_first_order.ipynb   # Validate differentiable Histogram implementation
    ├── test_feature_computer_glcm.ipynb   # Validate differentiable GLCM implementation
    ├── test_feature_computer_glrlm.ipynb   # Validate differentiable GLRLM implementation
    ├── test_gradients_glcm.ipynb          # Verify gradient computation for DiffGLCM
    └── test_speed_glcm.ipynb              # Batch processing speed comparisons for DiffGLCM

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