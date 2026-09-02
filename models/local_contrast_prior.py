import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalContrastPrior(nn.Module):
    """Local contrast prior for infrared small target detection.

    Input:
        gray_image: [B, 1, H, W]

    Output:
        prior_map: [B, 1, H, W], normalized to [0, 1]
    """

    def __init__(
        self,
        kernel_size=7,
        eps=1e-6,
        contrast_mode="abs",
        normalize_mode="minmax",
        learnable_weights=False,
        robust_quantiles=(0.02, 0.98),
    ):
        super().__init__()

        valid_contrast_modes = {
            "abs",
            "positive",
            "snr_positive",
            "annular_snr_positive",
        }
        if contrast_mode not in valid_contrast_modes:
            raise ValueError(
                "contrast_mode must be one of: "
                f"{', '.join(sorted(valid_contrast_modes))}."
            )
        if normalize_mode not in {"minmax", "robust"}:
            raise ValueError("normalize_mode must be 'minmax' or 'robust'.")

        self.kernel_sizes = self._validate_kernel_sizes(kernel_size)
        self.paddings = tuple(kernel_size // 2 for kernel_size in self.kernel_sizes)
        self.eps = eps
        self.contrast_mode = contrast_mode
        self.normalize_mode = normalize_mode
        self.learnable_weights = learnable_weights and len(self.kernel_sizes) > 1
        self.robust_quantiles = robust_quantiles

        if self.learnable_weights:
            self.scale_logits = nn.Parameter(torch.zeros(len(self.kernel_sizes)))

    def forward(self, gray_image):
        """Compute a normalized local contrast prior map.

        Steps:
            1. Validate input shape [B, 1, H, W].
            2. Estimate local backgrounds using one or more average-pooling windows.
            3. Compute local contrast between each pixel and its local background.
            4. Normalize and fuse each prior map to [0, 1].
        """
        if gray_image.ndim != 4:
            raise ValueError(
                f"Expected input shape [B, 1, H, W], got {tuple(gray_image.shape)}"
            )
        if gray_image.shape[1] != 1:
            raise ValueError(f"Expected 1 input channel, got {gray_image.shape[1]}")

        prior_maps = []
        for kernel_size, padding in zip(self.kernel_sizes, self.paddings):
            padded = F.pad(
                gray_image,
                pad=(padding, padding, padding, padding),
                mode="replicate",
            )
            local_mean = F.avg_pool2d(
                padded,
                kernel_size=kernel_size,
                stride=1,
                padding=0,
            )

            if self.contrast_mode == "abs":
                contrast = torch.abs(gray_image - local_mean)
            elif self.contrast_mode == "positive":
                contrast = F.relu(gray_image - local_mean)
            elif self.contrast_mode == "snr_positive":
                local_square_mean = F.avg_pool2d(
                    padded * padded,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=0,
                )
                local_var = (local_square_mean - local_mean * local_mean).clamp_min(0.0)
                local_std = torch.sqrt(local_var + self.eps)
                contrast = F.relu(gray_image - local_mean) / (local_std + self.eps)
            else:
                background_mean, background_std = self._annular_background_stats(
                    gray_image,
                    outer_kernel_size=kernel_size,
                )
                contrast = F.relu(gray_image - background_mean) / (
                    background_std + self.eps
                )

            prior_maps.append(self._normalize(contrast))

        if len(prior_maps) == 1:
            return prior_maps[0]

        prior_stack = torch.cat(prior_maps, dim=1)
        if self.learnable_weights:
            weights = torch.softmax(self.scale_logits, dim=0).view(1, -1, 1, 1)
        else:
            weights = prior_stack.new_full(
                (1, len(prior_maps), 1, 1),
                1.0 / len(prior_maps),
            )

        prior_map = torch.sum(prior_stack * weights, dim=1, keepdim=True)
        return self._normalize(prior_map)

    @staticmethod
    def _validate_kernel_sizes(kernel_size):
        if isinstance(kernel_size, int):
            kernel_sizes = (kernel_size,)
        else:
            kernel_sizes = tuple(kernel_size)

        if not kernel_sizes:
            raise ValueError("kernel_size must contain at least one value.")
        for value in kernel_sizes:
            if value <= 1 or value % 2 == 0:
                raise ValueError(
                    "All kernel sizes must be odd integers greater than 1."
                )

        return kernel_sizes

    def _annular_background_stats(self, gray_image, outer_kernel_size):
        inner_kernel_size = self._inner_kernel_size(outer_kernel_size)
        outer_mean = self._local_mean(gray_image, outer_kernel_size)
        inner_mean = self._local_mean(gray_image, inner_kernel_size)
        outer_square_mean = self._local_mean(gray_image * gray_image, outer_kernel_size)
        inner_square_mean = self._local_mean(gray_image * gray_image, inner_kernel_size)

        outer_area = float(outer_kernel_size * outer_kernel_size)
        inner_area = float(inner_kernel_size * inner_kernel_size)
        background_area = outer_area - inner_area

        background_mean = (
            outer_mean * outer_area - inner_mean * inner_area
        ) / background_area
        background_square_mean = (
            outer_square_mean * outer_area - inner_square_mean * inner_area
        ) / background_area
        background_var = (
            background_square_mean - background_mean * background_mean
        ).clamp_min(0.0)
        background_std = torch.sqrt(background_var + self.eps)

        return background_mean, background_std

    @staticmethod
    def _inner_kernel_size(outer_kernel_size):
        if outer_kernel_size <= 3:
            return 1

        inner_kernel_size = outer_kernel_size // 2
        if inner_kernel_size % 2 == 0:
            inner_kernel_size += 1
        if inner_kernel_size >= outer_kernel_size:
            inner_kernel_size = outer_kernel_size - 2
        return max(1, inner_kernel_size)

    @staticmethod
    def _local_mean(x, kernel_size):
        padding = kernel_size // 2
        padded = F.pad(
            x,
            pad=(padding, padding, padding, padding),
            mode="replicate",
        )
        return F.avg_pool2d(
            padded,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
        )

    def _normalize(self, x):
        if self.normalize_mode == "robust":
            return self._robust_normalize(x)
        return self._min_max_normalize(x)

    def _min_max_normalize(self, x):
        min_value = x.amin(dim=(2, 3), keepdim=True)
        max_value = x.amax(dim=(2, 3), keepdim=True)
        return (x - min_value) / (max_value - min_value + self.eps)

    def _robust_normalize(self, x):
        low_q, high_q = self.robust_quantiles
        if not 0.0 <= low_q < high_q <= 1.0:
            raise ValueError("robust_quantiles must satisfy 0 <= low < high <= 1.")

        flat = x.flatten(start_dim=2)
        low = torch.quantile(flat, low_q, dim=2, keepdim=True).unsqueeze(-1)
        high = torch.quantile(flat, high_q, dim=2, keepdim=True).unsqueeze(-1)
        return ((x - low) / (high - low + self.eps)).clamp(0.0, 1.0)
