# Changelog

## [2025-10-16]

### Added
- **Differentiable GLRLM:** Implemented new differentiable Gray Level Run Length Matrix (GLRLM) functionality in `diffglrlm.py`
- **Differentiable Histogram:** Implemented new differentiable histogram functionality in `diffhist.py`. 
- Updated Pyradiomics First-Order API to include first-order features computation.

### Fixed
- **PyRadiomics GLRLM API - Single Angle Computation**: 
  - Fixed incorrect behavior when input GLRLM has only one angle. Previously computed 4 angles incorrectly even when the input GLRLM  is single-angle due to Nr being (1, 4)
  - Updated both `_coefficients["Nr"]` and `P_glrlm` to use correct angle indexing and ensures single-angle GLRLM matrices are processed correctly without unwanted expansion

### Changed
- **GLRLM Matrix Preservation** (`pyradiomics/radiomics/glrlm.py`):
  - Commented out lines 170-174 that previously deleted empty angles
  
    