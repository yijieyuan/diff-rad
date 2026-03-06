import numpy as np
import SimpleITK as sitk

from PIL import Image
from radiomics import firstorder, glcm, glrlm, gldm, ngtdm

def pyradiomics_firstorder(image_array, low_bound, high_bound, bin_count, voxel_array_shift=0):
    """
    Calculate first-order features from image array.
   
    Parameters:
    -----------
    image_array : numpy.ndarray
        Input image array
    low_bound : float
        Lower bound for binning
    high_bound : float
        Upper bound for binning
    bin_count : int
        Number of bins for discretization
    voxel_array_shift : int, optional
        Shift value added to intensities to prevent negative values in Energy/RMS.
        Default is 0. For CT data with negative values, consider setting to fixed value (e.g., 2000).
        Here we don't need it as we pre-normalize to [0, 1].

    Returns:
    --------
    tuple: (discretized_image_array, features)
        - discretized_image_array : numpy.ndarray - Discretized image array (binned)
        - features : dict - First-order feature values
    """
    
    # Setup image and mask
    image = sitk.GetImageFromArray(image_array)
    mask = sitk.GetImageFromArray(np.ones(image_array.shape, dtype=np.int32))
    
    # Initialize calculator with first-order settings
    settings = {
        'lowBound': low_bound,
        'highBound': high_bound,
        'binCount': bin_count,
        'voxelArrayShift': voxel_array_shift,
        'force2D': False,
    }
    
    firstorder_calc = firstorder.RadiomicsFirstOrder(image, mask, **settings)
    firstorder_calc.enableAllFeatures()
    firstorder_calc.execute()
    
    # Extract all first-order features
    features = {
        'Energy': firstorder_calc.getEnergyFeatureValue(),
        'TotalEnergy': firstorder_calc.getTotalEnergyFeatureValue(),
        'Entropy': firstorder_calc.getEntropyFeatureValue(),
        'Minimum': firstorder_calc.getMinimumFeatureValue(),
        'Percentile10': firstorder_calc.get10PercentileFeatureValue(),
        'Percentile90': firstorder_calc.get90PercentileFeatureValue(),
        'Maximum': firstorder_calc.getMaximumFeatureValue(),
        'Mean': firstorder_calc.getMeanFeatureValue(),
        'Median': firstorder_calc.getMedianFeatureValue(),
        'InterquartileRange': firstorder_calc.getInterquartileRangeFeatureValue(),
        'Range': firstorder_calc.getRangeFeatureValue(),
        'MeanAbsoluteDeviation': firstorder_calc.getMeanAbsoluteDeviationFeatureValue(),
        'RobustMeanAbsoluteDeviation': firstorder_calc.getRobustMeanAbsoluteDeviationFeatureValue(),
        'RootMeanSquared': firstorder_calc.getRootMeanSquaredFeatureValue(),
        'StandardDeviation': firstorder_calc.getStandardDeviationFeatureValue(),
        'Skewness': firstorder_calc.getSkewnessFeatureValue(),
        'Kurtosis': firstorder_calc.getKurtosisFeatureValue(),
        'Variance': firstorder_calc.getVarianceFeatureValue(),
        'Uniformity': firstorder_calc.getUniformityFeatureValue(),
    }
    
    # Return discretized histogram and features
    return firstorder_calc.discretizedImageArray, features


def pyradiomics_glcm(image_array, low_bound, high_bound, bin_count, symmetricalGLCM, angle=None, distance=1):
    """
    Calculate GLCM (Gray Level Co-occurrence Matrix) features.
   
    Parameters:
    -----------
    image_array : numpy.ndarray
        Input image array
    low_bound : float
        Lower bound for binning
    high_bound : float
        Upper bound for binning
    bin_count : int
        Number of bins for discretization
    symmetricalGLCM : bool
        Whether to use symmetrical GLCM
    angle : list or None, optional
        Direction vector [row_offset, col_offset]. 
        - None: All angles, uses distance parameter
        - [row_offset, col_offset]: Specific direction, distance computed from angle
    distance : int, optional
        Distance for GLCM calculation. Only used when angle=None. Default is 1.
        
    Returns:
    --------
    tuple: (P_glcm, features)
        - P_glcm : numpy.ndarray - GLCM matrix
        - features : dict - GLCM feature values
    """
    
    # Validate angle
    if angle is not None and (not isinstance(angle, (list, tuple)) or len(angle) != 2):
        raise ValueError(f"Angle must be None or a list/tuple of 2 elements [row_offset, col_offset]")
    
    # Setup image and mask
    image = sitk.GetImageFromArray(image_array)
    mask = sitk.GetImageFromArray(np.ones(image_array.shape, dtype=np.int32))
    
    # Initialize GLCM calculator
    settings = {
        'lowBound': low_bound,
        'highBound': high_bound,
        'binCount': bin_count,
        'symmetricalGLCM': symmetricalGLCM,
        'force2D': False,
    }
    
    # Add distance based on angle or parameter
    if angle is not None:
        settings['distances'] = [max(abs(angle[0]), abs(angle[1]))]
    else:
        settings['distances'] = [distance]
    
    glcm_calc = glcm.RadiomicsGLCM(image, mask, **settings)
    glcm_calc.enableAllFeatures()
    glcm_calc.execute()
    
    # Handle angle selection
    if angle is not None:
        # Find and select specific angle
        angle_idx = None
        for idx, angle_vals in enumerate(glcm_calc.angles):
            if np.array_equal(angle_vals, angle):
                angle_idx = idx
                break
        
        if angle_idx is None:
            raise ValueError(f"Angle {angle} not found in {glcm_calc.angles}")
            
        # Select specific angle matrix
        glcm_calc.P_glcm = glcm_calc.P_glcm[0, :, :, angle_idx][None, :, :, None]
        
        # print(f"Available angles: {glcm_calc.angles}")
        # print(f"Selected angle: {angle} (row_offset, col_offset) at index {angle_idx}")
    else:
        print(f"Calculating mean features across all angles with distance {distance}")
    
    # Calculate coefficients and extract features
    glcm_calc._calculateCoefficients()
    
    features = {
        'Autocorrelation': glcm_calc.getAutocorrelationFeatureValue(),
        'JointAverage': glcm_calc.getJointAverageFeatureValue(),
        'ClusterProminence': glcm_calc.getClusterProminenceFeatureValue(),
        'ClusterShade': glcm_calc.getClusterShadeFeatureValue(),
        'ClusterTendency': glcm_calc.getClusterTendencyFeatureValue(),
        'Contrast': glcm_calc.getContrastFeatureValue(),
        'Correlation': glcm_calc.getCorrelationFeatureValue(),
        'DifferenceAverage': glcm_calc.getDifferenceAverageFeatureValue(),
        'DifferenceEntropy': glcm_calc.getDifferenceEntropyFeatureValue(),
        'DifferenceVariance': glcm_calc.getDifferenceVarianceFeatureValue(),
        'JointEnergy': glcm_calc.getJointEnergyFeatureValue(),
        'JointEntropy': glcm_calc.getJointEntropyFeatureValue(),
        'Imc1': glcm_calc.getImc1FeatureValue(),
        'Imc2': glcm_calc.getImc2FeatureValue(),
        'Idm': glcm_calc.getIdmFeatureValue(),
        'MCC': glcm_calc.getMCCFeatureValue(),
        'Idmn': glcm_calc.getIdmnFeatureValue(),
        'Id': glcm_calc.getIdFeatureValue(),
        'Idn': glcm_calc.getIdnFeatureValue(),
        'InverseVariance': glcm_calc.getInverseVarianceFeatureValue(),
        'MaximumProbability': glcm_calc.getMaximumProbabilityFeatureValue(),
        'SumAverage': glcm_calc.getSumAverageFeatureValue(),
        'SumEntropy': glcm_calc.getSumEntropyFeatureValue(),
        'SumSquares': glcm_calc.getSumSquaresFeatureValue()
    }
    
    return glcm_calc.P_glcm, features


def pyradiomics_glrlm(image_array, low_bound, high_bound, bin_count, angle=None):
    """
    Calculate GLRLM (Gray Level Run Length Matrix) features.
   
    Parameters:
    -----------
    image_array : numpy.ndarray
        Input image array
    low_bound : float
        Lower bound for binning
    high_bound : float
        Upper bound for binning
    bin_count : int
        Number of bins for discretization
    angle : list or None, optional
        Direction vector [row, col]. Options:
        - None: All angles, return mean values
        - [1, 1]: Diagonal down-right (↘)
        - [1, 0]: Vertical down (↓)
        - [1, -1]: Diagonal down-left (↙)
        - [0, 1]: Horizontal right (→)
        
    Returns:
    --------
    tuple: (P_glrlm, features)
        - P_glrlm : numpy.ndarray - GLRLM matrix
        - features : dict - GLRLM feature values
    """
    
    # Validate angle
    valid_angles = [[1, 1], [1, 0], [1, -1], [0, 1]]
    if angle is not None and angle not in valid_angles:
        raise ValueError(f"Invalid angle {angle}. Must be None or one of {valid_angles}")
    
    # Setup image and mask
    image = sitk.GetImageFromArray(image_array)
    mask = sitk.GetImageFromArray(np.ones(image_array.shape, dtype=np.int32))
    
    # Initialize GLRLM calculator
    settings = {'binCount': bin_count, 'lowBound': low_bound, 'highBound': high_bound, 'force2D': False}
    glrlm_calc = glrlm.RadiomicsGLRLM(image, mask, **settings)
    glrlm_calc.enableAllFeatures()
    glrlm_calc.execute()
    
    # Handle angle selection
    if angle is not None:
        # Find and select specific angle
        angle_idx = None
        for idx, angle_vals in enumerate(glrlm_calc.angles):
            if np.array_equal(angle_vals, angle):
                angle_idx = idx
                break
        
        if angle_idx is None:
            raise ValueError(f"Angle {angle} not found in {glrlm_calc.angles}")
            
        # Select specific angle matrix
        glrlm_calc.P_glrlm = glrlm_calc.P_glrlm[0, :, :, angle_idx][None, :, :, None]
        glrlm_calc.Nr = np.sum(glrlm_calc.P_glrlm, (1, 2))
        glrlm_calc.coefficients['Nr'] = glrlm_calc.Nr
        
        # Direction mapping for display
        arrows = {(1,1): "↘", (1,0): "↓", (1,-1): "↙", (0,1): "→"}
        # print(f"Selected angle: {angle} {arrows.get(tuple(angle), '')}")
    else:
        print("Calculating mean features across all angles")
    
    # Calculate coefficients and extract features
    glrlm_calc._calculateCoefficients()
    
    features = {
        'ShortRunEmphasis': glrlm_calc.getShortRunEmphasisFeatureValue(),
        'LongRunEmphasis': glrlm_calc.getLongRunEmphasisFeatureValue(),
        'GrayLevelNonUniformity': glrlm_calc.getGrayLevelNonUniformityFeatureValue(),
        'GrayLevelNonUniformityNormalized': glrlm_calc.getGrayLevelNonUniformityNormalizedFeatureValue(),
        'RunLengthNonUniformity': glrlm_calc.getRunLengthNonUniformityFeatureValue(),
        'RunLengthNonUniformityNormalized': glrlm_calc.getRunLengthNonUniformityNormalizedFeatureValue(),
        'RunPercentage': glrlm_calc.getRunPercentageFeatureValue(),
        'GrayLevelVariance': glrlm_calc.getGrayLevelVarianceFeatureValue(),
        'RunVariance': glrlm_calc.getRunVarianceFeatureValue(),
        'RunEntropy': glrlm_calc.getRunEntropyFeatureValue(),
        'LowGrayLevelRunEmphasis': glrlm_calc.getLowGrayLevelRunEmphasisFeatureValue(),
        'HighGrayLevelRunEmphasis': glrlm_calc.getHighGrayLevelRunEmphasisFeatureValue(),
        'ShortRunLowGrayLevelEmphasis': glrlm_calc.getShortRunLowGrayLevelEmphasisFeatureValue(),
        'ShortRunHighGrayLevelEmphasis': glrlm_calc.getShortRunHighGrayLevelEmphasisFeatureValue(),
        'LongRunLowGrayLevelEmphasis': glrlm_calc.getLongRunLowGrayLevelEmphasisFeatureValue(),
        'LongRunHighGrayLevelEmphasis': glrlm_calc.getLongRunHighGrayLevelEmphasisFeatureValue()
    }
    
    return glrlm_calc.P_glrlm, features


def pyradiomics_gldm(image_array, low_bound, high_bound, bin_count, gldm_a=0):
    """
    Calculate GLDM (Gray Level Dependence Matrix) features.

    Parameters:
    -----------
    image_array : numpy.ndarray
        Input image array
    low_bound : float
        Lower bound for binning
    high_bound : float
        Upper bound for binning
    bin_count : int
        Number of bins for discretization
    gldm_a : float, optional
        Alpha threshold: a neighbour is dependent if |i-j| <= gldm_a. Default is 0.

    Returns:
    --------
    tuple: (P_gldm, features)
        - P_gldm : numpy.ndarray - GLDM matrix, shape (1, Ng, Nd)
            Axes:
              axis 0 (size 1) : collapsed voxel/batch dimension
              axis 1 (size Ng): gray level index i — number of distinct gray
                                levels present in the ROI after binning; empty
                                gray levels are removed, so Ng <= bin_count
              axis 2 (size Nd): dependence count index j — ranges from 1 to
                                the maximum dependence count observed in the
                                ROI; empty dependence sizes are removed
            Entry P_gldm[0, i, j] counts the number of voxels whose
            discretized gray level is i and that have exactly (j+1) dependent
            neighbours. A neighbour is considered dependent if
            |gray_level_center - gray_level_neighbour| <= gldm_a.
        - features : dict - GLDM feature values
    """
    image = sitk.GetImageFromArray(image_array)
    mask = sitk.GetImageFromArray(np.ones(image_array.shape, dtype=np.int32))

    settings = {
        'lowBound': low_bound,
        'highBound': high_bound,
        'binCount': bin_count,
        'gldm_a': gldm_a,
        'force2D': False,
    }

    gldm_calc = gldm.RadiomicsGLDM(image, mask, **settings)
    gldm_calc.enableAllFeatures()
    gldm_calc.execute()

    features = {
        'SmallDependenceEmphasis': gldm_calc.getSmallDependenceEmphasisFeatureValue(),
        'LargeDependenceEmphasis': gldm_calc.getLargeDependenceEmphasisFeatureValue(),
        'GrayLevelNonUniformity': gldm_calc.getGrayLevelNonUniformityFeatureValue(),
        'DependenceNonUniformity': gldm_calc.getDependenceNonUniformityFeatureValue(),
        'DependenceNonUniformityNormalized': gldm_calc.getDependenceNonUniformityNormalizedFeatureValue(),
        'GrayLevelVariance': gldm_calc.getGrayLevelVarianceFeatureValue(),
        'DependenceVariance': gldm_calc.getDependenceVarianceFeatureValue(),
        'DependenceEntropy': gldm_calc.getDependenceEntropyFeatureValue(),
        'LowGrayLevelEmphasis': gldm_calc.getLowGrayLevelEmphasisFeatureValue(),
        'HighGrayLevelEmphasis': gldm_calc.getHighGrayLevelEmphasisFeatureValue(),
        'SmallDependenceLowGrayLevelEmphasis': gldm_calc.getSmallDependenceLowGrayLevelEmphasisFeatureValue(),
        'SmallDependenceHighGrayLevelEmphasis': gldm_calc.getSmallDependenceHighGrayLevelEmphasisFeatureValue(),
        'LargeDependenceLowGrayLevelEmphasis': gldm_calc.getLargeDependenceLowGrayLevelEmphasisFeatureValue(),
        'LargeDependenceHighGrayLevelEmphasis': gldm_calc.getLargeDependenceHighGrayLevelEmphasisFeatureValue(),
    }

    return gldm_calc.P_gldm, features


def pyradiomics_ngtdm(image_array, low_bound, high_bound, bin_count):
    """
    Calculate NGTDM (Neighbouring Gray Tone Difference Matrix) features.

    Parameters:
    -----------
    image_array : numpy.ndarray
        Input image array
    low_bound : float
        Lower bound for binning
    high_bound : float
        Upper bound for binning
    bin_count : int
        Number of bins for discretization

    Returns:
    --------
    tuple: (P_ngtdm, features)
        - P_ngtdm : numpy.ndarray - NGTDM matrix, shape (1, Ng, 3)
            Axes:
              axis 0 (size 1) : collapsed voxel/batch dimension
              axis 1 (size Ng): gray level index i — number of distinct gray
                                levels present in the ROI; empty gray levels
                                (n_i == 0) are removed, so Ng <= bin_count
              axis 2 (size 3) : three quantities per gray level:
                [0] n_i         : number of voxels with gray level i that have
                                  at least one valid neighbour within
                                  Chebyshev distance 1 (up to 8 in 2D / 26 in 3D)
                [1] s_i         : summed neighbourhood difference for gray
                                  level i — sum over all n_i voxels of
                                  |i - mean_neighbourhood_gray_level|.
                                  Captures how much the local average differs
                                  from the voxel's own gray level.
                [2] gray_level_i: the actual discretized gray level value for
                                  bin i (used as ivector in feature formulas,
                                  e.g. coarseness, contrast, busyness)
        - features : dict - NGTDM feature values
    """
    image = sitk.GetImageFromArray(image_array)
    mask = sitk.GetImageFromArray(np.ones(image_array.shape, dtype=np.int32))

    settings = {
        'lowBound': low_bound,
        'highBound': high_bound,
        'binCount': bin_count,
        'force2D': False,
    }

    ngtdm_calc = ngtdm.RadiomicsNGTDM(image, mask, **settings)
    ngtdm_calc.enableAllFeatures()
    ngtdm_calc.execute()

    features = {
        'Coarseness': ngtdm_calc.getCoarsenessFeatureValue(),
        'Contrast': ngtdm_calc.getContrastFeatureValue(),
        'Busyness': ngtdm_calc.getBusynessFeatureValue(),
        'Complexity': ngtdm_calc.getComplexityFeatureValue(),
        'Strength': ngtdm_calc.getStrengthFeatureValue(),
    }

    return ngtdm_calc.P_ngtdm, features
