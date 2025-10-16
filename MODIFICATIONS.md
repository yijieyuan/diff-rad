**Base Version:** PyRadiomics v3.1.0 (Released May 17, 2023)

**Repository:** https://github.com/AIM-Harvard/pyradiomics/releases

## ./radiomics/imageoperations.py

1. Image discretization (line63 - line159)

   **Modified **`getBinEdges` function: Replaced the original implementation to use only fixed bin count mode, providing precise discretization control. 

   Summary of usage:

   - All pixel values must satisfy `lowBound ≤ pixel_values ≤ highBound`
   - **Interval Behavior:** Left-closed, right-open intervals `[a, b)` except the last bin which includes the right boundary

   Bin edges defined from configuration parameters:

   ```
       # Defaults
       binCount = kwargs.get('binCount', 64)
       lowBound = kwargs.get('lowBound', 0)
       highBound = kwargs.get('highBound', 1)
   ```

   parameters are passed in as settings. when create computing class under each radiomics categori, e.g. glcm.RadiomicsGLCM(image, mask, **settings), or we can read from the parameter configuration . yaml files.

   **Details about current discretization:**

   The discretization uses `np.digitize` which has left-closed, right-open intervals `[a, b)` (see numpy documentation).

   For current usage, images must be normalized to `lowBound ≤ pixel_values ≤ highBound` , Values outside this range are assigned to overflow bins. Actual index assignment is as below:

   - Values `< lowBound` → bin index 0 (underflow)

   - Values `≥ highBound` → bin index `binCount + 1` (overflow)

   - Valid range values → bin indices 1 through `binCount`

   **Bin Boundaries:**

   - Bin 1: `lowBound ≤ value < lowBound + binWidth`
   - Bin 2: `lowBound + binWidth ≤ value < lowBound + 2×binWidth`

   - ...

   - Bin `binCount`: `highBound - binWidth ≤ value < highBound`

   This creates `binCount + 2` total indices (including underflow and overflow bins).

   E.g. Example of `np.digitize`

   ```python
   import numpy as np
   x = np.array([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5])
   bin_edges = np.array([0.0, 1, 2, 3, 4])
   
   inds = np.digitize(x, bin_edges)
   
   print(inds)
   
   for n in range(x.size):
       if inds[n] == 0:
           print("-inf <= ", x[n], "<", bin_edges[0])
       elif inds[n] == len(bin_edges):
           print(bin_edges[-1], "<=", x[n], "< inf")
       else:
           print(bin_edges[inds[n]-1], "<=", x[n], "<", bin_edges[inds[n]])
   
   # [0 1 2 3 4 5]
   # 4.0 <= -0.5 < 0.0
   # 0.0 <= 0.5 < 1.0
   # 1.0 <= 1.5 < 2.0
   # 2.0 <= 2.5 < 3.0
   # 3.0 <= 3.5 < 4.0
   ```

   ❗In our custom implementation, the final bin edge is extended by +1 to ensure that values exactly equal to `highBound` fall within the last valid bin rather than being classified as overflow.

2. Allow full mask 

   For PyRadiomics versions prior to v3.1.0, modify line 55 in `radiomics/imageoperations.py`: Change from `if len(labels) == 1:` to `if len(labels) == 1 and labels[0] == 0:`. This prevents errors when processing masks containing all non-zero values (full masks)

## ./radiomics/glcm.py

1. **Line 140:** Store angles for later access
2. **Lines 144-152:** Preserve complete GLCM matrix by commenting out gray level deletion to maintain full matrix dimensions
3. **Lines 210-212:** Modified coefficients computation for complete matrices

## ./radiomics/glrlm.py

1. **Line 108:** Store angles for later access

2. **Lines 112-118:** Preserve complete GLRLM matrix

3. **Lines 164-167:** Modified coefficients computation for complete matrices

4. **Lines 170-174:** Commented for preserving complete GLRLM matrix

**Installation Steps (Windows):**

```bash
# Note: Execute these commands in your active Python environment.
pip uninstall pyradiomics
cd path/to/pyradiomics-master
pip install -r requirements.txt (if needed)
python setup.py install
```

**Last Updated: 2025/10/16**