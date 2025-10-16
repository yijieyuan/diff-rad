import torch
import torch.nn as nn
from torch import cat
import torch.nn.functional as F
from einops import rearrange

class DiffGLRLM(nn.Module):
    def __init__(self, low_bound=0, high_bound=1, Ng=32, Nr=128, alpha1=100, alpha2=10, batch_size=1, differentiable=False):
        """
        Differentiable Grey Level Run Length Matrix (GLRLM) computation with feature extraction.

        This module calculates GLRLMs from input images with support for differentiable operations,
        making it suitable for integration in neural network training pipelines.

        GLRLMs are texture descriptors that capture the length of consecutive runs of pixels with the same grey level in a specified direction.

        Args:
            image_size (int, optional): Size of the input images (H=W). Defaults to 64.
            low_bound (float, optional): Lower bound of pixel values. Defaults to 0.
            high_bound (float, optional): Upper bound of pixel values. Defaults to 1.
            Ng (int, optional): Number of grey levels in the GLRLM. Defaults to 64. Note: the discretization is left <= x < right.
            Nr (int, optional): Maximum run length in the GLRLM. Defaults to 64.
            alpha1 (float, optional): Sharpness parameter for the first sigmoid in differentiable mode. Defaults to 100.
            alpha2 (float, optional): Sharpness parameter for the second sigmoid in differentiable mode. Defaults to 10.
            batch_size (int, optional): Batch size for processing images. Defaults to 1.
            differentiable (bool, optional): If True, uses differentiable approximations for step functions. Defaults to False.
                                            
        """
        super(DiffGLRLM, self).__init__()
        self.low_bound = low_bound
        self.high_bound = high_bound
        self.Ng = Ng
        self.Nr = Nr
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.batch_size = batch_size
        self.differentiable = differentiable
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.graylevels = torch.arange(1, self.Ng + 1, dtype=torch.float32, device=self.device)

        self.shift_matrix_dict = {}
        self.shift_matrix_dict[batch_size] = torch.ones((batch_size, self.Ng, self.Nr, self.Nr), dtype=torch.float, device=self.device)
        for i in range(self.Ng):
            self.shift_matrix_dict[batch_size][:, i] *= (i + 1)

        self.all_zeros_matrix_dict = {}
        self.all_zeros_matrix_dict[batch_size] = torch.zeros((batch_size, 1, self.Nr, self.Nr), dtype=torch.float, device=self.device)
        
        self.all_ones_matrix_dict = {}
        self.all_ones_matrix_dict[batch_size] = torch.ones((batch_size, 1, self.Nr, self.Nr), dtype=torch.float, device=self.device)

        self.all_kernels = []
        for j in range(1, self.Nr + 1):
            kernel_size = j + 1
            kernel_j = torch.ones([kernel_size], dtype=torch.float32, device=self.device)
            self.all_kernels.append(kernel_j)
            
    def compute_glrlm(self, x, offset_r, offset_c, differentiable=False):
        """
        Compute the GLRLM for the input tensor.
        
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, 1, H, W].
            offset_r (int): Row offset for run length calculation.
            offset_c (int): Column offset for run length calculation.

        Returns:
            torch.Tensor: Normalized GLRLM of shape [batch_size, Ng, Nr, 1].
        """

        batch_size = x.shape[0]
        device = x.device
        self.differentiable = differentiable if differentiable is not None else self.differentiable
        assert batch_size == self.batch_size, "Batch size mismatch. Please re-initialize the module with the correct batch size."
        assert (offset_r, offset_c) in [(0, 1), (1, 0), (1, 1), (1, -1)], "Only four directions are supported: (0,1), (1,0), (1,1), and (1,-1)."

        x = x.view(batch_size, 1, self.Nr, self.Nr)
        if offset_r == 1 and offset_c == 0:
            x = x.permute(0, 1, 3, 2)
        elif offset_r == 1 and offset_c == -1:
            x = torch.flip(x, [-1])

        if not batch_size in self.shift_matrix_dict.keys():
            self.shift_matrix_dict[batch_size] = torch.ones((batch_size, self.Ng, self.Nr, self.Nr), dtype=torch.float, device=device)
            for i in range(self.Ng):
                self.shift_matrix_dict[batch_size][:, i] *= (i + 1)

        if not batch_size in self.all_zeros_matrix_dict.keys():
            self.all_zeros_matrix_dict[batch_size] = torch.zeros((batch_size, 1, self.Nr, self.Nr), dtype=torch.float, device=device)

        if not batch_size in self.all_ones_matrix_dict.keys():
            self.all_ones_matrix_dict[batch_size] = torch.ones((batch_size, 1, self.Nr, self.Nr), dtype=torch.float, device=device)
            self.all_ones_matrix_dict[batch_size] = torch.ones((batch_size, 1, self.Nr, self.Nr), dtype=torch.float, device=device)

        # Normalize input to [1, Ng+1] range
        x = (x - self.low_bound) / (self.high_bound - self.low_bound) * self.Ng + 1
        x = x.repeat(1, self.Ng, 1, 1)
        
        accum_mask = x - self.shift_matrix_dict[batch_size]
        if not differentiable:
            accum_mask = (accum_mask >= 0).float()
        else:
            accum_mask = torch.sigmoid(self.alpha1 * accum_mask)
        
        accum_mask = cat([self.all_ones_matrix_dict[batch_size], accum_mask[:, 1:], self.all_zeros_matrix_dict[batch_size]], dim=1)
        threshold_mask = accum_mask[:, :-1] - accum_mask[:, 1:] # (Batch, Ng, ImageSize, ImageSize)

        if offset_r == 1 and offset_c == 0:
            directional_mask = threshold_mask
        elif offset_r == 0 and offset_c == 1:
            directional_mask = threshold_mask
        elif offset_r == 1 and offset_c == 1:
            directional_mask = torch.zeros((batch_size, self.Ng, self.Nr * 2 - 1, self.Nr), dtype=torch.float, device=device)
            offsets = torch.linspace(-self.Nr + 1, self.Nr - 1, 2 * self.Nr - 1, device=device, dtype=torch.int)
            for i in range(self.Nr * 2 - 1):
                if i < self.Nr:
                    length = i + 1
                else:
                    length = 2 * self.Nr - i - 1
                directional_mask[:, :, i, :length] = torch.diagonal(threshold_mask, offset=offsets[i], dim1=2, dim2=3)
        elif offset_r == 1 and offset_c == -1:
            directional_mask = torch.zeros((batch_size, self.Ng, self.Nr * 2 - 1, self.Nr), dtype=torch.float, device=device)
            offsets = torch.linspace(-self.Nr + 1, self.Nr - 1, 2 * self.Nr - 1, device=device, dtype=torch.int)
            for i in range(self.Nr * 2 - 1):
                if i < self.Nr:
                    length = i + 1
                else:
                    length = 2 * self.Nr - i - 1
                directional_mask[:, :, i, :length] = torch.diagonal(threshold_mask, offset=offsets[i], dim1=2, dim2=3)

        eroded_list = []
        eroded_list.append(directional_mask)
        eroded_diff_list = []

        for j in range(1, self.Nr + 1):
            '''
            j=1, we want to convolve with a kernel of size 2, which reduce every run length by 1
            j=2, we want to convolve with a kernel of size 3, which reduce every run length by 2
            ...
            j=Nr, we want to convolve with a kernel of size Nr+1, which reduce every run length by Nr, so that all runs are removed.
            '''
            kernel_size = j + 1
            padding = (0, kernel_size - 1, 0, 0, 0, 0, 0, 0)
            padded_masks = F.pad(directional_mask, padding, mode='constant', value=0).to(device)
            padded_masks = rearrange(padded_masks, 'batch Ng h w -> (batch Ng) 1 h w').float()
            eroded = F.conv2d(padded_masks, self.all_kernels[j-1].view(1, 1, 1, kernel_size))
            eroded = eroded - j

            if differentiable:
                eroded = torch.sigmoid(self.alpha2 * (eroded - 0.5))
            else:
                eroded[eroded < 0.5] = 0
                eroded[eroded >= 0.5] = 1
            
            eroded = rearrange(eroded, '(batch Ng) 1 h w -> batch Ng h w', batch=batch_size)
            eroded_diff_list.append(eroded_list[-1] - eroded)
            eroded_list.append(eroded)

        eroded_diff = torch.stack(eroded_diff_list) # [Max Run Length, Batch Size, Ng, H, W]
        eroded_diff_sum = torch.sum(eroded_diff, dim=(-2, -1))

        substract = torch.cat([eroded_diff_sum[1:], torch.zeros([1, batch_size, self.Ng], device=device)], dim=0)
        runlength = eroded_diff_sum - substract
        runlength = runlength.permute(1, 2, 0)
        runlength = F.relu(runlength).unsqueeze(-1)
        return runlength

    def compute_features(self, glrlm):
        '''
        Input: glrlm, shape = (batch_size, Ng, Nr, Na)
        Output: glrlm features, shape = (batch_size, 16)
        '''
        device = self.device

        P_glrlm = glrlm # [Batch, Ng, Nr, Na]
        pr = torch.sum(P_glrlm, 1) # [Batch, Ng, Nr, 1] -> [Batch, Nr, 1]
        pg = torch.sum(P_glrlm, 2) # [Batch, Ng, Nr, 1] -> [Batch, Ng, 1]
        ivector = self.graylevels # [Ng,]
        jvector = torch.arange(1, P_glrlm.shape[2] + 1, dtype=torch.float32, device=device) # [Nr,]
        Nr = torch.sum(P_glrlm, (1, 2)) # [Batch, Ng, Nr, 1] -> [Batch, 1]

        # Short Run Emphasis
        sre = torch.sum((pr / (jvector[None, :, None] ** 2)), 1) / Nr
        # Long Run Emphasis
        lre = torch.sum((pr * (jvector[None, :, None] ** 2)), 1) / Nr
        # Gray Level Non-Uniformity
        gln = torch.sum((pg ** 2), 1) / Nr
        # Gray Level Non-Uniformity Normalized
        glnn = torch.sum(pg ** 2, 1) / (Nr ** 2)
        # Run Length Non-Uniformity
        rln = torch.sum((pr ** 2), 1) / Nr
        # Run Length Non-Uniformity Normalized
        rlnn = torch.sum((pr ** 2), 1) / Nr ** 2
        # Run Percentage
        rp = Nr / (torch.sum(pr * jvector[None, :, None], 1))
        # Gray Level Variance
        pg_normalized = pg / Nr[:, None, :] # [Batch, Ng, 1]
        u_i = torch.sum(pg_normalized * ivector[None, :, None], 1, keepdims=True) # [Batch, 1, 1]
        glv = torch.sum(pg_normalized * (ivector[None, :, None].repeat(u_i.shape[0], 1, 1) - u_i) ** 2, 1)
        # Run Variance
        pr_normalized = pr / Nr[:, None, :] # [Batch, Nr, 1]
        u_j = torch.sum(pr_normalized * jvector[None, :, None], 1, keepdims=True) # [Batch, 1, 1]
        rv = torch.sum(pr_normalized * (jvector[None, :, None].repeat(u_j.shape[0], 1, 1) - u_j) ** 2, 1)
        # Run Entropy
        eps = torch.finfo(torch.float32).eps
        p_glrlm_normalized = P_glrlm / Nr[:, None, None, :] # [Batch, Ng, Nr, 1]
        re = -torch.sum(p_glrlm_normalized * torch.log2(p_glrlm_normalized + eps), (1, 2))
        # Low Gray Level Run Emphasis
        lglre = torch.sum((pg / (ivector[None, :, None] ** 2)), 1) / Nr
        # High Gray Level Run Emphasis
        hglre = torch.sum((pg * (ivector[None, :, None] ** 2)), 1) / Nr
        # Short Run Low Gray Level Emphasis
        srlgle = torch.sum((P_glrlm / ((ivector[None, :, None, None] ** 2) * (jvector[None, None, :, None] ** 2))), (1, 2)) / Nr
        # Short Run High Gray Level Emphasis
        srhgle = torch.sum((P_glrlm * (ivector[None, :, None, None] ** 2) / (jvector[None, None, :, None] ** 2)), (1, 2)) / Nr
        # Long Run Low Gray Level Emphasis
        lrlgle = torch.sum((P_glrlm * (jvector[None, None, :, None] ** 2) / (ivector[None, :, None, None] ** 2)), (1, 2)) / Nr
        # Long Run High Gray Level Emphasis
        lrhgle = torch.sum((P_glrlm * (jvector[None, None, :, None] ** 2) * (ivector[None, :, None, None] ** 2)), (1, 2)) / Nr
        # return the all 24 features as a tensor
        features = torch.stack([
            gln, # Gray Level Non-Uniformity
            glnn, # Gray Level Non-Uniformity Normalized
            glv, # Gray Level Variance
            hglre, # High Gray Level Run Emphasis
            lre, # Long Run Emphasis
            lrhgle, # Long Run High Gray Level Emphasis
            lrlgle, # Long Run Low Gray Level Emphasis
            lglre, # Low Gray Level Run Emphasis
            re, # Run Entropy            
            rln, # Run Length Non-Uniformity
            rlnn, # Run Length Non-Uniformity Normalized
            rp, # Run Percentage
            rv, # Run Variance
            sre, # Short Run Emphasis
            srhgle, # Short Run High Gray Level Emphasis
            srlgle, # Short Run Low Gray Level Emphasis

        ], dim=1)

        return features.float() # [Batch, 16]

    def forward(self, x, offset_r, offset_c, differentiable=False):
        """
        Complete forward pass to compute GLRLM and extract features.
        
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, 1, H, W].
            offset_r (int): Row offset for GLRLM calculation
            offset_c (int): Column offset for GLRLM calculation.
            
        Returns:
            tuple: (glrlm, features)
                - glrlm: GLRLM tensor of shape [batch_size, Ng, Nr, 1]
                - features: GLRLM features of shape [batch_size, 16,]
        """
        # Compute GLRLM
        glrlm = self.compute_glrlm(x, offset_r, offset_c, differentiable)

        # Compute features from GLRLM
        features = self.compute_features(glrlm)
        return glrlm, features

        
