import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffGLDM(nn.Module):
    """
    Differentiable Gray Level Dependence Matrix (GLDM) computation with feature extraction.

    A gray level dependency is defined as the number of connected voxels within Chebyshev
    distance `distance` that are dependent on the center voxel. A neighbouring voxel with
    gray level m is considered dependent on center voxel with gray level i if |i-m| <= alpha_d.

    Args:
        low_bound (float): Lower bound of pixel values. Defaults to 0.
        high_bound (float): Upper bound of pixel values. Defaults to 1.
        Ng (int): Number of discrete gray levels. Defaults to 32.
        distance (int): Chebyshev distance defining the neighborhood. Defaults to 1 (8 neighbors).
                        distance=2 gives 24 neighbors, matching PyRadiomics behavior.
                        Nd (the number of dependency bins) is derived as (2*distance+1)**2.
        alpha_threshold (float): Dependency threshold alpha_d. Defaults to 0.5.
        alpha1 (float): Steepness of sigmoid for gray-level probability maps (B_i). Defaults to 10.
        alpha2 (float): Steepness of sigmoid for dependency-count bin quantization (W_j). Defaults to 10.
        alpha3 (float): Steepness of sigmoid for per-neighbor dependency detection. Defaults to 10.
        precompute (bool): Precompute binary affinity matrix for dependency checking. Defaults to True.
                           If False, uses a runtime sigmoid based on gray level differences.
        differentiable (bool): Use differentiable (soft) approximations. Defaults to True.
    """

    def __init__(self, low_bound=0, high_bound=1, Ng=32, distance=1,
                 alpha_threshold=0.5, alpha1=10, alpha2=10, alpha3=10, precompute=True, differentiable=True):
        super(DiffGLDM, self).__init__()
        self.Ng = Ng
        self.distance = distance
        self.Nd = (2 * distance + 1) ** 2  # bins for 0..max_neighbors dependency counts
        self.low_bound = low_bound
        self.high_bound = high_bound
        self.alpha_threshold = alpha_threshold
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.alpha3 = alpha3
        self.precompute = precompute
        self.differentiable = differentiable

        # Shift vector for gray-level soft quantization
        self.register_buffer('shift_vector_g', torch.arange(1, Ng + 1, dtype=torch.float))
        # Shift vector for dependency-count soft quantization (bins 0..Nd-1)
        self.register_buffer('shift_vector_d', torch.arange(0, self.Nd, dtype=torch.float))

        # Binary affinity matrix (STE): A[i,m] = 1 if |i-m| <= alpha_threshold, else 0.
        # Pre-computed once at init and used as a fixed linear transform during the forward
        # pass — no runtime sigmoid for dependency checking, keeping exactly two smoothing
        # steps: B_i (controlled by alpha1) and W_j (controlled by alpha3).
        i_idx = torch.arange(Ng, dtype=torch.float)
        m_idx = torch.arange(Ng, dtype=torch.float)
        dist = torch.abs(i_idx[:, None] - m_idx[None, :])
        alpha_band = (dist <= alpha_threshold).float()
        self.register_buffer('alpha_band', alpha_band)  # [Ng, Ng]

    def _shift_mask(self, mask, offset_r, offset_c):
        """Shift a mask tensor with zero padding.

        Out-of-bounds positions get zero probability, so they contribute
        dep_score = 0 and are not counted as dependents — matching PyRadiomics
        which only counts neighbours that lie within the image.
        """
        B, C, H, W = mask.shape
        padded = F.pad(mask, (max(0, -offset_c), max(0, offset_c),
                              max(0, -offset_r), max(0, offset_r)),
                       mode='constant', value=0)
        return padded[:, :,
                      max(0, offset_r): max(0, offset_r) + H,
                      max(0, offset_c): max(0, offset_c) + W]

    def compute_gldm(self, x):
        """
        Compute the GLDM matrix (raw counts, not normalized).

        Args:
            x (torch.Tensor): Input image of shape [B, 1, H, W].

        Returns:
            torch.Tensor: GLDM matrix of shape [B, Ng, Nd].
        """
        B, C, H, W = x.shape
        device = x.device

        # --- Step 1: Normalize and soft-quantize center gray levels (B_i, sharpness alpha1) ---
        x_norm = (x - self.low_bound) / (self.high_bound - self.low_bound) * self.Ng + 1

        accum_mask_g = x_norm.repeat(1, self.Ng, 1, 1) - self.shift_vector_g.view(1, -1, 1, 1)
        if self.differentiable:
            accum_mask_g = torch.sigmoid(self.alpha1 * accum_mask_g)
        else:
            accum_mask_g = (accum_mask_g >= 0).float()

        ones = torch.ones((B, 1, H, W), device=device)
        zeros = torch.zeros((B, 1, H, W), device=device)
        accum_mask_g = torch.cat([ones, accum_mask_g[:, 1:], zeros], dim=1)

        # mask_i: [B, Ng, H, W] — soft one-hot for gray level membership
        mask_i = accum_mask_g[:, :-1] - accum_mask_g[:, 1:]

        # --- Step 2: Compute dependency count map (K_map) ---
        # For each of 8 directions, dep_score = inner product of center and neighbour
        # distributions spread by the pre-computed binary affinity matrix (STE).
        # alpha_band is a fixed constant buffer — no runtime sigmoid for dependency checking.
        directions = [(dr, dc)
                      for dr in range(-self.distance, self.distance + 1)
                      for dc in range(-self.distance, self.distance + 1)
                      if (dr, dc) != (0, 0)]

        K_map = torch.zeros((B, 1, H, W), device=device)

        if self.precompute:
            for dr, dc in directions:
                mask_i_neighbor = self._shift_mask(mask_i, dr, dc)  # [B, Ng, H, W]
                # mask_i_spread[b, i, h, w] = sum_m alpha_band[i,m] * mask_i_neighbor[b, m, h, w]
                # = probability that this neighbor pixel falls into any gray level compatible with center level i.
                # With alpha_threshold=0 (identity alpha_band): only same-gray-level pairs contribute,
                # equivalent to a direct dot product between center and neighbor distributions.
                # With alpha_threshold>=1: neighbor distribution is smeared to adjacent gray levels,
                # so a center at level i also gets credit for a neighbor at level i±1, i±2, etc.
                mask_i_spread = torch.einsum('im, bmhw -> bihw', self.alpha_band, mask_i_neighbor)
                # dep_score = sum_i P(center is at level i) * P(neighbor is compatible with i)
                # = expected dependency between center and this neighbor, marginalized over gray levels.
                dep_score = torch.sum(mask_i * mask_i_spread, dim=1, keepdim=True)  # [B, 1, H, W]
                K_map = K_map + dep_score
        else:
            mu_hat = (mask_i * self.shift_vector_g.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)  # [B, 1, H, W]
            for dr, dc in directions:
                mu_neighbor = self._shift_mask(mu_hat, dr, dc)  # [B, 1, H, W]
                diff = torch.abs(mu_hat - mu_neighbor)
                if self.differentiable:
                    dep = torch.sigmoid(self.alpha3 * (self.alpha_threshold + 0.5 - diff))
                else:
                    dep = (diff <= self.alpha_threshold).float()
                K_map = K_map + dep

        # --- Step 3: Soft-quantize dependency counts into Nd bins (W_j, sharpness alpha2) ---
        accum_mask_d = K_map.repeat(1, self.Nd, 1, 1) - (self.shift_vector_d.view(1, -1, 1, 1) - 0.5)
        if self.differentiable:
            accum_mask_d = torch.sigmoid(self.alpha2 * accum_mask_d)
        else:
            accum_mask_d = (accum_mask_d >= 0).float()

        accum_mask_d = torch.cat([ones, accum_mask_d[:, 1:], zeros], dim=1)

        # mask_k: [B, Nd, H, W] — soft membership in each dependency bin
        mask_k = accum_mask_d[:, :-1] - accum_mask_d[:, 1:]

        # --- Step 4: Aggregate into GLDM matrix ---
        # gldm[b, i, k] = sum_{h,w} mask_i[b, i, h, w] * mask_k[b, k, h, w]
        gldm = torch.einsum('bihw, bkhw -> bik', mask_i, mask_k)

        return gldm  # [B, Ng, Nd], raw (expected) counts

    def compute_features(self, gldm):
        """
        Compute 14 GLDM texture features.

        Feature order matches pyradiomics RadiomicsGLDM:
          [SDE, LDE, GLN, DN, DNN, GLV, DV, DE,
           LGLE, HGLE, SDLGLE, SDHGLE, LDLGLE, LDHGLE]

        Args:
            gldm (torch.Tensor): GLDM matrix [B, Ng, Nd] (raw counts).

        Returns:
            torch.Tensor: Feature vector of shape [B, 14].
        """
        device = gldm.device
        eps = 1e-10

        # 1-indexed vectors to match pyradiomics convention
        ivector = self.shift_vector_g  # [Ng], values 1..Ng
        jvector = torch.arange(1, self.Nd + 1, dtype=torch.float, device=device)  # [Nd], 1..Nd

        # Marginals
        pd = torch.sum(gldm, dim=1)   # [B, Nd]
        pg = torch.sum(gldm, dim=2)   # [B, Ng]

        # Total count Nz ≈ H*W
        Nz = torch.sum(gldm, dim=(1, 2))  # [B]

        # Normalized matrix
        p_gldm = gldm / (Nz[:, None, None] + eps)
        pg_norm = pg / (Nz[:, None] + eps)
        pd_norm = pd / (Nz[:, None] + eps)

        # 1. Small Dependence Emphasis (SDE)
        sde = torch.sum(pd / (jvector[None, :] ** 2), dim=1) / (Nz + eps)

        # 2. Large Dependence Emphasis (LDE)
        lde = torch.sum(pd * (jvector[None, :] ** 2), dim=1) / (Nz + eps)

        # 3. Gray Level Non-Uniformity (GLN)
        gln = torch.sum(pg ** 2, dim=1) / (Nz + eps)

        # 4. Dependence Non-Uniformity (DN)
        dn = torch.sum(pd ** 2, dim=1) / (Nz + eps)

        # 5. Dependence Non-Uniformity Normalized (DNN)
        dnn = torch.sum(pd ** 2, dim=1) / (Nz ** 2 + eps)

        # 6. Gray Level Variance (GLV)
        u_i = torch.sum(pg_norm * ivector[None, :], dim=1, keepdim=True)
        glv = torch.sum(pg_norm * (ivector[None, :] - u_i) ** 2, dim=1)

        # 7. Dependence Variance (DV)
        u_j = torch.sum(pd_norm * jvector[None, :], dim=1, keepdim=True)
        dv = torch.sum(pd_norm * (jvector[None, :] - u_j) ** 2, dim=1)

        # 8. Dependence Entropy (DE)
        de = -torch.sum(p_gldm * torch.log2(p_gldm + eps), dim=(1, 2))

        # 9. Low Gray Level Emphasis (LGLE)
        lgle = torch.sum(pg / (ivector[None, :] ** 2), dim=1) / (Nz + eps)

        # 10. High Gray Level Emphasis (HGLE)
        hgle = torch.sum(pg * (ivector[None, :] ** 2), dim=1) / (Nz + eps)

        # 11. Small Dependence Low Gray Level Emphasis (SDLGLE)
        sdlgle = torch.sum(
            gldm / ((ivector[None, :, None] ** 2) * (jvector[None, None, :] ** 2)),
            dim=(1, 2)
        ) / (Nz + eps)

        # 12. Small Dependence High Gray Level Emphasis (SDHGLE)
        sdhgle = torch.sum(
            gldm * (ivector[None, :, None] ** 2) / (jvector[None, None, :] ** 2),
            dim=(1, 2)
        ) / (Nz + eps)

        # 13. Large Dependence Low Gray Level Emphasis (LDLGLE)
        ldlgle = torch.sum(
            gldm * (jvector[None, None, :] ** 2) / (ivector[None, :, None] ** 2),
            dim=(1, 2)
        ) / (Nz + eps)

        # 14. Large Dependence High Gray Level Emphasis (LDHGLE)
        ldhgle = torch.sum(
            gldm * (jvector[None, None, :] ** 2) * (ivector[None, :, None] ** 2),
            dim=(1, 2)
        ) / (Nz + eps)

        features = torch.stack([
            sde, lde, gln, dn, dnn, glv, dv, de,
            lgle, hgle, sdlgle, sdhgle, ldlgle, ldhgle
        ], dim=1)  # [B, 14]

        return features.float()

    def forward(self, x):
        """
        Complete forward pass: compute GLDM and extract features.

        Args:
            x (torch.Tensor): Input image of shape [B, 1, H, W].

        Returns:
            tuple: (gldm, features)
                - gldm: shape [B, Ng, Nd]
                - features: shape [B, 14]
        """
        gldm = self.compute_gldm(x)
        features = self.compute_features(gldm)
        return gldm, features
