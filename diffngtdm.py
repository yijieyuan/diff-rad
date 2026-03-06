import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffNGTDM(nn.Module):
    """
    Differentiable Neighbouring Gray Tone Difference Matrix (NGTDM) computation
    with feature extraction.

    NGTDM measures the absolute difference between a pixel's intensity and the
    average intensity of its surrounding neighbors for each gray level.

    Args:
        low_bound (float): Lower bound of pixel values. Defaults to 0.
        high_bound (float): Upper bound of pixel values. Defaults to 1.
        Ng (int): Number of discrete gray levels. Defaults to 32.
        window_size (int): Neighborhood window size (must be odd). Defaults to 3 (8-neighborhood).
        alpha (float): Steepness of sigmoid for soft quantization. Defaults to 10.
        differentiable (bool): Use differentiable (soft) approximations. Defaults to True.
    """

    def __init__(self, low_bound=0, high_bound=1, Ng=32, window_size=3,
                 alpha=10, differentiable=True):
        super(DiffNGTDM, self).__init__()
        self.low_bound = low_bound
        self.high_bound = high_bound
        self.Ng = Ng
        self.window_size = window_size
        self.alpha = alpha
        self.differentiable = differentiable

        # Shift vector for gray-level soft quantization
        self.register_buffer('shift_vector', torch.arange(1, Ng + 1, dtype=torch.float))

        # Unnormalized neighborhood sum kernel: center=0, surroundings=1
        # We use separate sum and count convolutions so border pixels are averaged
        # over only their valid (in-bounds) neighbours, matching PyRadiomics behaviour.
        kernel = torch.ones((1, 1, window_size, window_size), dtype=torch.float)
        center = window_size // 2
        kernel[0, 0, center, center] = 0.0
        self.register_buffer('sum_kernel', kernel)

        # Gray level values for image reconstruction
        self.register_buffer('gray_levels', torch.arange(1, Ng + 1, dtype=torch.float).view(1, Ng, 1, 1))

    def compute_ngtdm(self, x):
        """
        Compute s_i (sum of absolute differences) and n_i (pixel counts) for each gray level.

        Args:
            x (torch.Tensor): Input image of shape [B, 1, H, W].

        Returns:
            tuple:
                - s_i: shape [B, Ng] — sum of |i - A_bar| for each gray level i
                - n_i: shape [B, Ng] — number of pixels at each gray level i
        """
        B, C, H, W = x.shape
        device = x.device

        # --- Step 1: Normalize and soft-quantize gray levels ---
        x_norm = (x - self.low_bound) / (self.high_bound - self.low_bound) * self.Ng + 1

        shift_vector = self.shift_vector.view(1, -1, 1, 1)
        x_repeated = x_norm.repeat(1, self.Ng, 1, 1)
        accum_mask = x_repeated - shift_vector

        if self.differentiable:
            accum_mask = torch.sigmoid(self.alpha * accum_mask)
        else:
            accum_mask = (accum_mask >= 0).float()

        ones = torch.ones((B, 1, H, W), device=device)
        zeros = torch.zeros((B, 1, H, W), device=device)
        accum_mask = torch.cat([ones, accum_mask[:, 1:], zeros], dim=1)

        # mask: [B, Ng, H, W] — soft one-hot for each gray level
        mask = accum_mask[:, :-1] - accum_mask[:, 1:]

        # --- Step 2: Reconstruct quantized image ---
        # x_quantized keeps gradients flowing through mask
        x_quantized = torch.sum(mask * self.gray_levels, dim=1, keepdim=True)  # [B, 1, H, W]

        # --- Step 3: Compute neighborhood average A_bar via convolution ---
        # Use separate numerator (sum of neighbour values) and denominator (count of
        # valid neighbours) so border pixels are averaged correctly — matching PyRadiomics
        # which only averages neighbours that lie within the image.
        pad = self.window_size // 2
        neighbor_sum = F.conv2d(x_quantized, self.sum_kernel, padding=pad)   # [B, 1, H, W]
        neighbor_cnt = F.conv2d(torch.ones_like(x_quantized), self.sum_kernel, padding=pad)
        A_bar = neighbor_sum / (neighbor_cnt + 1e-8)  # [B, 1, H, W]

        # --- Step 4: Compute pseudo-absolute difference |x - A_bar| ---
        if self.differentiable:
            diff_matrix = torch.sqrt((x_quantized - A_bar) ** 2 + 1e-8)
        else:
            diff_matrix = torch.abs(x_quantized - A_bar)

        # --- Step 5: Aggregate s_i and n_i per gray level ---
        s_i = torch.sum(mask * diff_matrix, dim=(2, 3))  # [B, Ng]
        n_i = torch.sum(mask, dim=(2, 3))                # [B, Ng]

        return s_i, n_i

    def compute_features(self, s_i, n_i):
        """
        Compute 5 NGTDM texture features from s_i and n_i.

        Feature order matches pyradiomics RadiomicsNGTDM:
          [Coarseness, Contrast, Busyness, Complexity, Strength]

        Args:
            s_i (torch.Tensor): Shape [B, Ng] — sum of absolute differences per gray level.
            n_i (torch.Tensor): Shape [B, Ng] — pixel count per gray level.

        Returns:
            torch.Tensor: Feature vector of shape [B, 5].
        """
        B = s_i.shape[0]
        device = s_i.device
        eps = 1e-10

        ivector = self.shift_vector  # [Ng], values 1..Ng

        # Normalized probabilities p_i = n_i / Nvp
        Nvp = torch.sum(n_i, dim=1, keepdim=True)        # [B, 1]
        p_i = n_i / (Nvp + eps)                          # [B, Ng]

        # Number of active gray levels (Ngp)
        if self.differentiable:
            # All levels contribute in soft mode
            Ngp = torch.full((B,), self.Ng, dtype=torch.float, device=device)
        else:
            Ngp = torch.sum((p_i > eps).float(), dim=1)  # [B]

        # --- 1. Coarseness ---
        sum_pisi = torch.sum(p_i * s_i, dim=1)  # [B]
        coarseness = torch.where(
            sum_pisi != 0,
            1.0 / (sum_pisi + eps),
            torch.full_like(sum_pisi, 1e6)
        )

        # --- 2. Contrast ---
        # term1 = (1/(Ngp*(Ngp-1))) * sum_ij(p_i * p_j * (i-j)^2)
        ij_diff_sq = (ivector[:, None] - ivector[None, :]) ** 2  # [Ng, Ng]
        pi_pj = p_i[:, :, None] * p_i[:, None, :]                # [B, Ng, Ng]
        sum_pij_diffsq = torch.sum(pi_pj * ij_diff_sq[None, :, :], dim=(1, 2))  # [B]

        sum_si = torch.sum(s_i, dim=1)  # [B]
        contrast_div = Ngp * (Ngp - 1)

        contrast = torch.where(
            contrast_div > 0,
            (sum_pij_diffsq / (contrast_div + eps)) * (sum_si / (Nvp.squeeze() + eps)),
            torch.zeros(B, device=device)
        )

        # --- 3. Busyness ---
        i_pi = ivector[None, :] * p_i   # [B, Ng]
        # Differentiable absolute difference: sqrt((i*p_i - j*p_j)^2 + eps)
        i_pi_diff = torch.sqrt((i_pi[:, :, None] - i_pi[:, None, :]) ** 2 + eps)  # [B, Ng, Ng]

        if not self.differentiable:
            # Zero out pairs where either p is 0
            active = (p_i > eps).float()  # [B, Ng]
            pair_mask = active[:, :, None] * active[:, None, :]  # [B, Ng, Ng]
            i_pi_diff = i_pi_diff * pair_mask

        abs_diff_sum = torch.sum(i_pi_diff, dim=(1, 2))  # [B]
        busy_num = torch.sum(p_i * s_i, dim=1)           # [B]

        busyness = torch.where(
            abs_diff_sum > eps,
            busy_num / (abs_diff_sum + eps),
            torch.zeros(B, device=device)
        )

        # --- 4. Complexity ---
        # (1/Nvp) * sum_ij(|i-j| * (p_i*s_i + p_j*s_j) / (p_i + p_j))
        ij_abs_diff = torch.abs(ivector[:, None] - ivector[None, :]).float()  # [Ng, Ng]
        pi_si = p_i * s_i                                           # [B, Ng]
        numerator_c = pi_si[:, :, None] + pi_si[:, None, :]         # [B, Ng, Ng]
        divisor_c = p_i[:, :, None] + p_i[:, None, :]               # [B, Ng, Ng]

        if not self.differentiable:
            active = (p_i > eps).float()
            pair_mask = active[:, :, None] * active[:, None, :]
            numerator_c = numerator_c * pair_mask

        # Avoid division by zero when both p_i and p_j are 0
        divisor_c = torch.where(divisor_c < eps, torch.ones_like(divisor_c), divisor_c)
        complexity = torch.sum(
            ij_abs_diff[None, :, :] * numerator_c / divisor_c, dim=(1, 2)
        ) / (Nvp.squeeze() + eps)  # [B]

        # --- 5. Strength ---
        # sum_ij((p_i + p_j) * (i-j)^2) / sum_i(s_i)
        strength_num = p_i[:, :, None] + p_i[:, None, :]  # [B, Ng, Ng]

        if not self.differentiable:
            active = (p_i > eps).float()
            pair_mask = active[:, :, None] * active[:, None, :]
            strength_num = strength_num * pair_mask

        strength_num = torch.sum(strength_num * ij_diff_sq[None, :, :], dim=(1, 2))  # [B]

        strength = torch.where(
            sum_si > eps,
            strength_num / (sum_si + eps),
            torch.zeros(B, device=device)
        )

        features = torch.stack([coarseness, contrast, busyness, complexity, strength], dim=1)
        return features.float()  # [B, 5]

    def forward(self, x):
        """
        Complete forward pass: compute NGTDM and extract features.

        Args:
            x (torch.Tensor): Input image of shape [B, 1, H, W].

        Returns:
            tuple: (s_i, n_i, features)
                - s_i: shape [B, Ng]
                - n_i: shape [B, Ng]
                - features: shape [B, 5]
        """
        s_i, n_i = self.compute_ngtdm(x)
        features = self.compute_features(s_i, n_i)
        return s_i, n_i, features
