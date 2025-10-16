import torch
import torch.nn as nn
import numpy as np

class DiffHist(nn.Module):
    """
    Differentiable Histogram computation with feature extraction.
    
    This module calculates normalized histograms from input images with support for 
    differentiable operations, making it suitable for integration in neural network 
    training pipelines.
    
    Args:
        image_size (int, optional): Size of the input images (H=W). Defaults to 64.
        low_bound (float, optional): Lower bound of pixel values. Defaults to 0.
        high_bound (float, optional): Upper bound of pixel values. Defaults to 1.
        Ng (int, optional): Number of grey levels in the histogram. Defaults to 64.
        alpha (float, optional): Steepness parameter for sigmoid function when using 
                                 differentiable mode. Defaults to 10.
        differentiable (bool, optional): Whether to use differentiable operations.
                                        Defaults to True.
        pixel_spacing (list or tuple, optional): Pixel Spacing is used in Total Energy
                                                 calculation which is scale Energy feature
                                                 by the volume of the voxel in cubic mm.
    """
    def __init__(self, image_size=64, low_bound=0, high_bound=1, Ng=64, alpha=10, differentiable=True, pixel_spacing=None):
        super(DiffHist, self).__init__()
        self.image_size = image_size
        self.low_bound = low_bound
        self.high_bound = high_bound
        self.Ng = Ng
        self.alpha = alpha
        self.differentiable = differentiable
        self.pixel_spacing = pixel_spacing
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Register the shift vector as a buffer so it's properly moved to the right device
        self.register_buffer('shift_vector', torch.arange(1, Ng+1, dtype=torch.float).to(self.device))
        
        # Initialize feature computation components
        self.ng_vector = np.arange(1, self.Ng + 1, dtype="float32")
        self.register_buffer('ng_vector_tensor', torch.from_numpy(self.ng_vector).float().to(self.device))

    def compute_histogram(self, x):
        """
        Compute the normalized histogram for the input tensor.
        
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, 1, H, W].
            
        Returns:
            torch.Tensor: Normalized histogram of shape [batch_size, 1, Ng, 1].
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Normalize input to [1, Ng+1] range
        x_normalized = (x - self.low_bound) / (self.high_bound - self.low_bound) * self.Ng + 1
        
        # Reshape shift vector for broadcasting with x
        shift_vector = self.shift_vector.view(1, -1, 1, 1)
        
        # Repeat x along channel dimension for vectorized comparison
        x_repeated = x_normalized.repeat(1, self.Ng, 1, 1)
        
        # Compute accumulation mask to determine bin membership
        accum_mask = x_repeated - shift_vector
        
        # Convert to binary mask using either hard threshold or sigmoid
        if not self.differentiable:
            accum_mask = (accum_mask >= 0).float()
        else:
            accum_mask = torch.sigmoid(self.alpha * accum_mask)
        
        # Create auxiliary matrices for proper bin handling
        ones_matrix = torch.ones((batch_size, 1, self.image_size, self.image_size), 
                                device=device, dtype=torch.float)
        zeros_matrix = torch.zeros((batch_size, 1, self.image_size, self.image_size), 
                                 device=device, dtype=torch.float)
        
        # Handle boundary cases
        accum_mask = torch.cat([ones_matrix, accum_mask[:, 1:], zeros_matrix], dim=1)

        # Compute bin membership by taking differences between consecutive accum_masks
        threshold_mask = accum_mask[:, :-1] - accum_mask[:, 1:]
        
        # Sum across spatial dimensions to get histogram
        histogram = torch.sum(threshold_mask, dim=(2, 3), keepdim=True)  # shape = (batch_size, Ng, 1, 1)
        
        # Reshape to [batch_size, Ng, 1]
        histogram = histogram.squeeze(3).permute(0, 2, 1)
        
        return histogram

    def compute_features(self, image, histogram):
        """
        Compute first-order features.
        
        Args:
            image (torch.Tensor): Input tensor of shape [batch_size, 1, H, W].
            histogram (torch.Tensor): Histogram tensor of shape [batch_size, 1, Ng].
            
        Returns:
            torch.Tensor: Histogram features of shape [batch_size, 19, 1].
        """
        eps = 1e-10
        batch_size = histogram.shape[0]
        device = histogram.device
        targetVoxelArray = image.view(batch_size, -1)  # shape = (batch_size, H*W)
        

        # Normalize to create probability distribution
        hist_sum = torch.sum(histogram, dim=-1, keepdim=True)
        hist_sum = torch.clamp(hist_sum, min=1.0)  # Prevent division by 0
        histogram = histogram / hist_sum
        
        # Reshape histogram for feature computation
        histogram = histogram.squeeze(1)  # shape = (batch_size, Ng)
        hist_sum = hist_sum.squeeze(1)  # shape = (batch_size, 1)
        p_i = histogram  # shape = (batch_size, Ng)

        # Gray level values
        gray_levels = self.ng_vector_tensor.view(1, -1)  # shape = (1, Ng)
        
        # Feature 1 - Energy
        energy = torch.sum(targetVoxelArray ** 2, dim=1)

        # Feature 2 - Total Energy
        if self.pixel_spacing is not None:
            cubicMMPerVoxel = np.multiply.reduce(self.pixel_spacing)
            total_energy = cubicMMPerVoxel * energy
        else:
            total_energy = energy

        # Feature 3 - Entropy
        entropy = -torch.sum(p_i * torch.log2(p_i + eps), dim=1)

        # Feature 4 - Minimum
        minimum = torch.min(targetVoxelArray, dim=1)[0].expand(batch_size)
        
        # Feature 5 - 10th Percentile
        percentile_10 = torch.quantile(targetVoxelArray, 0.1, dim=1)

        # Feature 6 - 90th Percentile
        percentile_90 = torch.quantile(targetVoxelArray, 0.9, dim=1)
        
        # Feature 7 - Maximum
        maximum = torch.max(targetVoxelArray, dim=1)[0].expand(batch_size)

        # Feature 8 - Mean
        mean = torch.mean(targetVoxelArray, dim=1)
        
        # Feature 9 - Median
        median = torch.median(targetVoxelArray, dim=1)[0]
        
        # Feature 10 - Interquartile Range
        iqr = torch.quantile(targetVoxelArray, 0.75, dim=1) - torch.quantile(targetVoxelArray, 0.25, dim=1)
        
        # Feature 11 - Range
        range_val = maximum - minimum

        # Feature 12 - Mean Absolute Deviation
        mean_centered = torch.mean(targetVoxelArray, dim=1, keepdim=True) - targetVoxelArray
        mad = torch.mean(torch.abs(mean_centered), dim=1)
        
        # Feature 13 - Robust Mean Absolute Deviation (10-90 percentile range)
        rmad = torch.zeros(batch_size, device=device)
        for b in range(batch_size):
            # Mask voxels that are within the 10-90 percentile range
            mask = (targetVoxelArray[b] >= percentile_10[b]) & (targetVoxelArray[b] <= percentile_90[b])
            voxel_subset = targetVoxelArray[b, mask]
            
            if voxel_subset.numel() > 0:
                mean_subset = torch.mean(voxel_subset)
                rmad[b] = torch.mean(torch.abs(voxel_subset - mean_subset))
            else:
                rmad[b] = torch.tensor(0.0, device=device)

        # Feature 14 - Root Mean Squared (RMS)
        Nvox = torch.sum(~torch.isnan(targetVoxelArray), 1).to(torch.float)
        rms = torch.sqrt(torch.nansum(targetVoxelArray ** 2, 1) / Nvox)

        # Feature 15 - Standard Deviation
        std = torch.std(targetVoxelArray, dim=1)

        # Feature 16 - Skewness
        # skewness = m3 / (m2^1.5)
        # m2 = mean((X - mean)^2), m3 = mean((X - mean)^3)
        mean_expanded = mean.unsqueeze(1)  # shape = (batch_size, 1)
        centered = targetVoxelArray - mean_expanded  # shape = (batch_size, Nvox)
        m2 = torch.mean(centered ** 2, dim=1)  # shape = (batch_size,)
        m3 = torch.mean(centered ** 3, dim=1)  # shape = (batch_size,)
        m2_clamped = torch.clamp(m2, min=eps)
        skewness = m3 / (m2_clamped ** 1.5)

        # Feature 16 - Kurtosis
        # kurtosis = m4 / (m2^2)
        # Where m2 is the 2nd central moment (variance)
        # and m4 is the 4th central moment
        m4 = torch.mean(centered ** 4, dim=1)  # shape = (batch_size,)
        m2_sq = torch.clamp(m2 ** 2, min=eps)
        kurtosis = m4 / m2_sq

        # Feature 17 - Variance
        # variance = mean((X - mean)^2)
        # Equivalent to m2 (2nd central moment)
        variance = m2

        # Feature 18 - Uniformity
        # uniformity = sum(p_i^2)
        # Where p_i is the normalized histogram (probability distribution)
        uniformity = torch.sum(p_i ** 2, dim=1)
        
        # Stack all features together
        features = torch.stack([
            energy,           # 1
            total_energy,     # 2
            entropy,          # 3
            minimum,          # 4
            percentile_10,    # 5
            percentile_90,    # 6
            maximum,          # 7
            mean,             # 8
            median,           # 9
            iqr,              # 10
            range_val,        # 11
            mad,              # 12
            rmad,             # 13
            rms,              # 14
            std,              # 15
            skewness,         # 16
            kurtosis,         # 17
            variance,         # 18
            uniformity,       # 19
        ], dim=1)
        
        return features.unsqueeze(-1).float()  # shape = (batch_size, 19, 1)
    
    def forward(self, x):
        """
        Complete forward pass to compute histogram and extract features.
        
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, 1, H, W].
            
        Returns:
            tuple: (histogram, features)
                - histogram: Normalized histogram of shape [batch_size, 1, Ng, 1]
                - features: Histogram features of shape [batch_size, 19, 1]
        """
        # Compute histogram
        histogram = self.compute_histogram(x)
        
        # Compute features from histogram
        features = self.compute_features(x, histogram)
        
        return histogram, features