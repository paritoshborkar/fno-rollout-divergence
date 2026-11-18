import torch
import torch.nn.functional as F


class GMSELoss:
    """
    Gradient MSE (GMSE) loss, which is a weighted update of MSE
    """

    def __init__(
        self,
        sigma: float = 10.0,
        sigma_scale: float = 6.0,
        gamma: float = 1.0,
        offset: float = 0.2,
        eps: float = 1e-12,
        reduction: str = "mean",
    ):
        assert reduction in ("sum", "mean")
        self.sigma = sigma
        self.sigma_scale = sigma_scale
        self.gamma = gamma
        self.offset = offset
        self.eps = eps
        self.reduction = reduction

    @property
    def name(self):
        return "gradient_mse"

    def __call__(self, y_pred: torch.Tensor, y: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        y_pred, y: (B, C, H, W). The weight map for calculating MSE is derived only from the
        ground truth `y` (never from `y_pred`), so it's computed under torch.no_grad()
        """
        with torch.no_grad():
            weights = self._weight_map(y)

        per_sample = (weights * (y - y_pred) ** 2).flatten(start_dim=1).mean(dim=-1)
        return per_sample.sum() if self.reduction == "sum" else per_sample.mean()

    def _weight_map(self, field: torch.Tensor) -> torch.Tensor:
        """
        Builds a per-pixel weight map in [offset, 1], normalized independently
        per batch and channel
        """
        grad_magnitude = self._gradient_magnitude(field)
        blurred = self._gaussian_blur(grad_magnitude)
        weighted = blurred**self.gamma

        flat = weighted.flatten(start_dim=2)
        w_min = flat.min(dim=-1).values[..., None, None]
        w_max = flat.max(dim=-1).values[..., None, None]
        normalized = (weighted - w_min) / (w_max - w_min + self.eps)

        return normalized * (1 - self.offset) + self.offset

    def _gradient_magnitude(self, field: torch.Tensor) -> torch.Tensor:
        """
        Magnitude of gradient calculated with difference of adjacent values.
        Circular difference calculated since trajectory data is doubly periodic
        """
        w_x = torch.diff(field, dim=-1, append=field[..., :1])
        w_y = torch.diff(field, dim=-2, append=field[..., :1, :])

        return torch.sqrt(w_x**2 + w_y**2)

    def _gaussian_blur(self, field: torch.Tensor) -> torch.Tensor:
        """
        Isotropic Gaussian blur with kernel size sigma * sigma_scale + 1,
        applied independently per batch and channel
        """
        kernel_size = int(self.sigma * self.sigma_scale + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1

        coords = torch.arange(kernel_size, dtype=field.dtype, device=field.device)
        coords = coords - kernel_size // 2
        kernel_1d = torch.exp(-(coords**2) / (2 * self.sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d).view(
            1, 1, kernel_size, kernel_size
        )

        B, C, H, W = field.shape
        padded = F.pad(
            field.reshape(B * C, 1, H, W),
            pad=(kernel_size // 2,) * 4,
            mode="circular",
        )
        blurred = F.conv2d(padded, kernel_2d)
        return blurred.reshape(B, C, H, W)
