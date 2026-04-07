import math

import torch
from torch import Tensor, nn


class SSM(nn.Module):
    """Structured State Space Model component of Mamba-2.

    Implements the core state space transformation with selective scan.

    Args:
        d_model: Model dimension
        d_state: State dimension
        dt_rank: Rank of Δ projection
        device_manager: Device management instance
    """

    def __init__(
        self,
        d_model: int,
        d_state: int,
        dt_rank: int,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank = dt_rank

        # Initialize parameters
        self.A = nn.Parameter(torch.randn(d_state, d_state) / math.sqrt(d_state))
        self.D = nn.Parameter(torch.randn(d_model) / math.sqrt(d_model))
        self.dt_projs = nn.Parameter(torch.randn(dt_rank, d_model) / math.sqrt(dt_rank))

    def forward(self, x: Tensor, B: Tensor, C: Tensor) -> Tensor:
        """
        Forward pass of SSM.

        Args:
            x: Input tensor (batch, seq_len, d_model)
            B: B matrix (batch, seq_len, d_inner, d_state)
            C: C matrix (batch, seq_len, d_inner, d_state)

        Returns:
            Tensor: Output tensor (batch, seq_len, d_model)

        Raises:
            RuntimeError: If tensor dimensions don't match expected shapes
        """
        self._validate_input_shapes(x, B, C)

        batch, seq_len, d_model = x.shape

        # Compute Δ
        torch.einsum("rd,bsd->bsr", self.dt_projs, x)

        # Discretize A
        A_expanded = self.A.unsqueeze(0).unsqueeze(0)
        A_expanded = A_expanded.expand(batch, seq_len, -1, -1)
        dA = torch.exp(A_expanded)

        # Initialize state
        h = torch.zeros(batch, self.d_state)
        y = []

        # Selective scan
        for t in range(seq_len):
            h = torch.bmm(dA[:, t], h.unsqueeze(-1)).squeeze(-1)
            h = h + torch.einsum("bmd,bm->bd", B[:, t], x[:, t])
            y_t = torch.einsum("bd,bmd->bm", h, C[:, t])
            y.append(y_t)

        y = torch.stack(y, dim=1)
        return y + self.D.unsqueeze(0).unsqueeze(0) * x

    def _validate_input_shapes(self, x: Tensor, B: Tensor, C: Tensor):
        """Validate input tensor shapes."""
        if x.dim() != 3:
            raise ValueError(f"Expected x to have 3 dimensions, got {x.dim()}")
        if B.dim() != 4:
            raise ValueError(f"Expected B to have 4 dimensions, got {B.dim()}")
        if C.dim() != 4:
            raise ValueError(f"Expected C to have 4 dimensions, got {C.dim()}")
        if x.size(-1) != self.d_model:
            raise ValueError(f"Expected x last dim to be {self.d_model}, got {x.size(-1)}")


class Mamba2Block(nn.Module):
    """Single block of Mamba-2 architecture.

    Args:
        config: Model configuration
        device_manager: Device management instance
    """

    def __init__(
        self,
        d_model: int,
        dt_rank: int = 8,
        d_state: int = 16,
        d_conv: int = 4,
        expand_factor: int = 2,
    ) -> None:
        super().__init__()
        self.d_inner = d_model * expand_factor

        # Projections
        self.in_proj_x = nn.Linear(d_model, self.d_inner)
        self.in_proj_b = nn.Linear(d_model, self.d_inner * d_state)
        self.in_proj_c = nn.Linear(d_model, self.d_inner * d_state)

        # Conv1d
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding="same",
            groups=self.d_inner,
        )

        # SSM
        self.ssm = SSM(
            d_model=self.d_inner,
            d_state=d_state,
            dt_rank=dt_rank,
        )

        self.norm = nn.GroupNorm(num_groups=1, num_channels=self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of Mamba-2 block."""
        batch, seq_len, _ = x.shape

        # Projections
        x_projected = self.in_proj_x(x)
        b_projected = self.in_proj_b(x)
        c_projected = self.in_proj_c(x)

        # Reshape with dimension checking
        B = b_projected.view(batch, seq_len, self.d_inner, self.d_state)
        C = c_projected.view(batch, seq_len, self.d_inner, self.d_state)

        # Process
        x_conv = self.conv1d(x_projected.transpose(-1, -2)).transpose(-1, -2)
        x_ssm = self.ssm(x_conv, B, C)
        x_norm = self.norm(x_ssm.transpose(-1, -2)).transpose(-1, -2)

        return self.out_proj(x_norm)


class Mamba2(nn.Module):
    """Complete Mamba-2 architecture."""

    def __init__(
        self,
        d_model: int,
        depth: int = 1,
        dt_rank: int = 8,
        d_state: int = 16,
        d_conv: int = 4,
        expand_factor: int = 2,
    ):
        super().__init__()

        # Create blocks
        self.blocks = nn.Sequential(
            [Mamba2Block(d_model, dt_rank, d_state, d_conv, expand_factor) for _ in range(depth)]
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of complete Mamba-2 model."""

        out = self.blocks(x)

        return out
