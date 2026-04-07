from attention import MultiHeadAttention
from jaxtyping import Float
from mamba2 import Mamba2
from torch import Tensor, nn


class CliefClassifier(nn.Module):
    def __init__(self, mamba_dim: int = 256, attn_hidden_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        # TODO: replace enc with Google audio encoder
        self.enc = nn.Identity()

        # SSM
        # TODO: debug mamba implementation
        self.ssm = nn.Sequential(
            Mamba2(mamba_dim),
            Mamba2(mamba_dim),
        )

        # Attention
        self.attn = nn.Sequential(
            nn.LayerNorm(mamba_dim),
            MultiHeadAttention(mamba_dim, attn_hidden_dim),
            nn.SiLU(inplace=True),
        )

        self.fc = nn.Linear(attn_hidden_dim, num_classes)

    def forward(self, wav: Float[Tensor, "batch wav_len"]) -> Float[Tensor, "batch 1"]:
        # audio encoding
        emb = self.enc(wav)

        # SSM
        out = self.mamba1(emb)
        out = self.mamba2(out)

        # Attention
        out = self.attn(out)

        # classifier:
        return out
