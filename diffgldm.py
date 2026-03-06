import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum


class DiffGLDM(nn.Module):
    """
    Differentiable Gray Level Dependence Matrix (GLDM) computation with feature extraction.

    A gray level dependency is defined as the number of connected voxels within distance 1
    (8-neighborhood in 2D) that are dependent on the center voxel. A neighbouring voxel with
    gray level j is considered dependent on center voxel with gray level i if |i-j| <= alpha.

    Args:
        low_bound (float): Lower bound of pixel values. Defaults to 0.
        high_bound (float): Upper bound of pixel values. Defaults to 1.
        Ng (int): Number of discrete gray levels. Defaults to 32.
        Nd (int): Number of dependency bins (0..Nd-1 dependents). Defaults to 9 for 8-neighborhood.
        alpha_threshold (float): Dependency threshold alpha. Defaults to 0.
        alpha (float): Steepness of sigmoid for gray-level and K-map quantization. Defaults to 10.
        differentiable (bool): Use differentiable (soft) approximations. Defaults to True.
    """

    def __init__(self, low_bound=0, high_bound=1, Ng=32, Nd=9,
                 alpha_threshold=0, alpha=10, differentiable=True):
        super(DiffGLDM, self).__init__()
        self.Ng = Ng
        self.Nd = Nd
        self.low_bound = low_bound
        self.high_bound = high_bound
        self.alpha_threshold = alpha_threshold
        self.alpha = alpha
        self.differentiable = differentiable

        # Shift vector for gray-level soft quantization
        self.register_buffer('shift_vector_g', torch.arange(1, Ng + 1, dtype=torch.float))
        # Shift vector for dependency-count soft quantization (bins 0..Nd-1)
        self.register_buffer('shift_vector_d', torch.arange(0, Nd, dtype=torch.float))

        # Alpha-band matrix: alpha_band[i,j] = 1 if |i-j| <= alpha_threshold, else 0
        # Used for correct dependency scoring via mask inner product
        i_idx = torch.arange(Ng, dtype=torch.float)
        j_idx = torch.arange(Ng, dtype=torch.float)
        alpha_band = (torch.abs(i_idx[:, None] - j_idx[None, :]) <= alpha_threshold).float()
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

        # --- Step 1: Normalize and soft-quantize center gray levels ---
        x_norm = (x - self.low_bound) / (self.high_bound - self.low_bound) * self.Ng + 1

        accum_mask_g = x_norm.repeat(1, self.Ng, 1, 1) - self.shift_vector_g.view(1, -1, 1, 1)
        if self.differentiable:
            accum_mask_g = torch.sigmoid(self.alpha * accum_mask_g)
        else:
            accum_mask_g = (accum_mask_g >= 0).float()

        ones = torch.ones((B, 1, H, W), device=device)
        zeros = torch.zeros((B, 1, H, W), device=device)
        accum_mask_g = torch.cat([ones, accum_mask_g[:, 1:], zeros], dim=1)

        # mask_i: [B, Ng, H, W] — soft one-hot for gray level membership
        mask_i = accum_mask_g[:, :-1] - accum_mask_g[:, 1:]

        # --- Step 2 & 3: Compute soft dependency count map (K_map) ---
        # dep_score for each direction = inner product of center and neighbour mask_i,
        # spread by alpha_band. This correctly handles both hard and soft modes:
        #   - Hard mode: dep_score = 1 if |gray_center - gray_neighbor| <= alpha, else 0
        #   - Soft mode: smooth version of the same, fully differentiable
        directions = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1),           (0, 1),
                      (1, -1),  (1, 0),  (1, 1)]

        K_map = torch.zeros((B, 1, H, W), device=device)

        for dr, dc in directions:
            mask_i_neighbor = self._shift_mask(mask_i, dr, dc)  # [B, Ng, H, W]
            # Expand neighbor mask by alpha_band: spread[b,i,h,w] = sum_j alpha_band[i,j]*mask_nb[b,j,h,w]
            # Tells center-level i how much probability the neighbor contributes within alpha
            mask_i_spread = torch.einsum('ij, bjhw -> bihw', self.alpha_band, mask_i_neighbor)
            # dep_score: how much does this neighbor overlap with center (in gray-level space)
            dep_score = torch.sum(mask_i * mask_i_spread, dim=1, keepdim=True)  # [B, 1, H, W]
            K_map = K_map + dep_score

        # --- Step 4: Soft-quantize dependency counts into Nd bins ---
        accum_mask_d = K_map.repeat(1, self.Nd, 1, 1) - (self.shift_vector_d.view(1, -1, 1, 1) - 0.5)
        if self.differentiable:
            accum_mask_d = torch.sigmoid(self.alpha * accum_mask_d)
        else:
            accum_mask_d = (accum_mask_d >= 0).float()

        accum_mask_d = torch.cat([ones, accum_mask_d[:, 1:], zeros], dim=1)

        # mask_k: [B, Nd, H, W] — soft membership in each dependency bin
        mask_k = accum_mask_d[:, :-1] - accum_mask_d[:, 1:]

        # --- Step 5: Aggregate into GLDM matrix via einsum ---
        # gldm[b, i, k] = sum_{h,w} mask_i[b, i, h, w] * mask_k[b, k, h, w]
        gldm = einsum(mask_i, mask_k, 'b Ng h w, b Nd h w -> b Ng Nd')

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
        # Column k of gldm corresponds to j=k+1 dependent neighbors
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
