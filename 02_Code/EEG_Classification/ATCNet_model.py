"""PyTorch ATCNet-style baseline for MI-EEG classification.

This implementation follows the ATCNet architecture idea without copying the
TensorFlow reference implementation: an EEGNet-style convolutional projection,
multiple overlapping temporal windows, attention, TCN blocks, and window-level
fusion. The forward interface matches CTNet_model.EEGTransformer:
(features, logits).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class SamePadTemporalConv2d(nn.Module):
    """Conv2d along time with explicit same-length padding."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        if kernel_size <= 0:
            raise ValueError("kernel_size must be positive")
        left = (kernel_size - 1) // 2
        right = kernel_size // 2
        self.pad = nn.ZeroPad2d((left, right, 0, 0))
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(1, kernel_size),
            bias=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(self.pad(x))


class EEGConvEmbedding(nn.Module):
    """EEGNet-style convolutional patch embedding for raw EEG epochs."""

    def __init__(
        self,
        *,
        n_channels: int,
        f1: int = 16,
        D: int = 2,
        kernel_size: int = 64,
        pool_size1: int = 8,
        pool_size2: int = 7,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if n_channels <= 0:
            raise ValueError("n_channels must be positive")
        if f1 <= 0 or D <= 0:
            raise ValueError("f1 and D must be positive")
        if pool_size1 <= 0 or pool_size2 <= 0:
            raise ValueError("pool sizes must be positive")

        f2 = f1 * D
        self.n_channels = n_channels
        self.out_channels = f2
        self.pool_size1 = pool_size1
        self.pool_size2 = pool_size2
        self.net = nn.Sequential(
            SamePadTemporalConv2d(1, f1, kernel_size),
            nn.BatchNorm2d(f1),
            nn.Conv2d(
                f1,
                f2,
                kernel_size=(n_channels, 1),
                groups=f1,
                bias=False,
            ),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool_size1)),
            nn.Dropout(dropout),
            SamePadTemporalConv2d(f2, f2, 16),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool_size2)),
            nn.Dropout(dropout),
        )

    def num_tokens(self, n_times: int) -> int:
        if n_times <= 0:
            raise ValueError("n_times must be positive")
        return (int(n_times) // self.pool_size1) // self.pool_size2

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError("ATCNet input must have shape (batch, 1, channels, time)")
        if x.shape[1] != 1:
            raise ValueError("ATCNet expects a singleton EEG input channel dimension")
        if x.shape[2] != self.n_channels:
            raise ValueError(f"expected {self.n_channels} EEG channels, got {x.shape[2]}")
        x = self.net(x)
        return x.squeeze(2)


class MultiHeadAttentionBlock(nn.Module):
    """Pre-norm MHA/MHLA block with a residual connection."""

    def __init__(
        self,
        embed_dim: int,
        heads: int = 2,
        dropout: float = 0.3,
        *,
        local: bool = False,
    ) -> None:
        super().__init__()
        if embed_dim % heads != 0:
            raise ValueError("embed_dim must be divisible by att_heads")
        self.local = local
        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        att_in = self.norm(x)
        attn_mask = None
        if self.local and x.shape[1] > 1:
            attn_mask = torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        att_out, _ = self.attn(
            att_in,
            att_in,
            att_in,
            attn_mask=attn_mask,
            need_weights=False,
        )
        return x + self.dropout(att_out)


class SqueezeExcitation1d(nn.Module):
    """Squeeze-and-excitation over temporal EEG tokens."""

    def __init__(self, channels: int, ratio: int = 8) -> None:
        super().__init__()
        hidden = max(1, channels // ratio)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        channel_first = x.transpose(1, 2)
        weights = self.fc(channel_first.mean(dim=-1)).unsqueeze(-1)
        return (channel_first * weights).transpose(1, 2)


class CBAM1d(nn.Module):
    """1D CBAM attention over channel and temporal token dimensions."""

    def __init__(self, channels: int, ratio: int = 8, kernel_size: int = 7) -> None:
        super().__init__()
        hidden = max(1, channels // ratio)
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
        )
        self.spatial = nn.Conv1d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        channel_first = x.transpose(1, 2)
        avg_pool = channel_first.mean(dim=-1)
        max_pool = channel_first.amax(dim=-1)
        channel_gate = torch.sigmoid(
            self.channel_mlp(avg_pool) + self.channel_mlp(max_pool)
        ).unsqueeze(-1)
        channel_first = channel_first * channel_gate

        avg_token = channel_first.mean(dim=1, keepdim=True)
        max_token = channel_first.amax(dim=1, keepdim=True)
        spatial_gate = torch.sigmoid(self.spatial(torch.cat([avg_token, max_token], dim=1)))
        return (channel_first * spatial_gate).transpose(1, 2)


def build_attention(
    attention: str | None,
    *,
    embed_dim: int,
    heads: int,
    dropout: float,
) -> nn.Module:
    if attention is None or attention == "none":
        return nn.Identity()
    if attention == "mha":
        return MultiHeadAttentionBlock(embed_dim, heads=heads, dropout=dropout)
    if attention == "mhla":
        return MultiHeadAttentionBlock(embed_dim, heads=heads, dropout=dropout, local=True)
    if attention == "se":
        return SqueezeExcitation1d(embed_dim)
    if attention == "cbam":
        return CBAM1d(embed_dim)
    raise ValueError(f"unsupported attention module: {attention}")


class CausalConv1d(nn.Module):
    """Length-preserving causal Conv1d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        if kernel_size <= 0:
            raise ValueError("kernel_size must be positive")
        if dilation <= 0:
            raise ValueError("dilation must be positive")
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            bias=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


class TemporalBlock(nn.Module):
    """Residual TCN block with two causal convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_channels, out_channels, kernel_size, dilation),
            nn.BatchNorm1d(out_channels),
            nn.ELU(),
            nn.Dropout(dropout),
            CausalConv1d(out_channels, out_channels, kernel_size, dilation),
            nn.BatchNorm1d(out_channels),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        )
        self.activation = nn.ELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.net(x) + self.residual(x))


class TCNEncoder(nn.Module):
    """Dilated temporal convolution stack."""

    def __init__(
        self,
        *,
        in_channels: int,
        filters: int = 32,
        depth: int = 2,
        kernel_size: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if filters <= 0:
            raise ValueError("filters must be positive")
        if depth <= 0:
            raise ValueError("depth must be positive")

        blocks: List[nn.Module] = []
        for idx in range(depth):
            blocks.append(
                TemporalBlock(
                    in_channels if idx == 0 else filters,
                    filters,
                    kernel_size=kernel_size,
                    dilation=2**idx,
                    dropout=dropout,
                )
            )
        self.net = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ATCWindowBranch(nn.Module):
    """One independent ATCNet sliding-window attention + TCN branch."""

    def __init__(
        self,
        *,
        embed_dim: int,
        n_classes: int,
        attention: str | None,
        att_heads: int,
        tcn_filters: int,
        tcn_depth: int,
        tcn_kernel_size: int,
        dropout: float,
        with_head: bool,
    ) -> None:
        super().__init__()
        self.attention = build_attention(
            attention,
            embed_dim=embed_dim,
            heads=att_heads,
            dropout=dropout,
        )
        self.tcn = TCNEncoder(
            in_channels=embed_dim,
            filters=tcn_filters,
            depth=tcn_depth,
            kernel_size=tcn_kernel_size,
            dropout=dropout,
        )
        self.head = nn.Linear(tcn_filters, n_classes) if with_head else None

    def forward(self, window: Tensor) -> Tuple[Tensor, Tensor | None]:
        attended = self.attention(window.transpose(1, 2))
        temporal = self.tcn(attended.transpose(1, 2))
        features = temporal[:, :, -1]
        logits = self.head(features) if self.head is not None else None
        return features, logits


class ATCNet(nn.Module):
    """ATCNet-style classifier.

    Args:
        n_channels: EEG electrode/channel count.
        n_classes: Number of MI classes.
        n_times: Nominal input time samples, stored for metadata/debugging.
        n_windows: Number of shifted attention-TCN windows over conv tokens.
    """

    def __init__(
        self,
        *,
        n_channels: int = 22,
        n_classes: int = 4,
        n_times: int = 1000,
        f1: int = 16,
        D: int = 2,
        kernel_size: int = 64,
        pool_size1: int = 8,
        pool_size: int = 7,
        n_windows: int = 5,
        attention: str | None = "mha",
        fuse: str = "average",
        att_heads: int = 2,
        tcn_filters: int = 32,
        tcn_depth: int = 2,
        tcn_kernel_size: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if n_classes <= 0:
            raise ValueError("n_classes must be positive")
        if n_times <= 0:
            raise ValueError("n_times must be positive")
        if n_windows <= 0:
            raise ValueError("n_windows must be positive")

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.n_times = n_times
        self.n_windows = n_windows
        if fuse not in {"average", "concat"}:
            raise ValueError("fuse must be 'average' or 'concat'")
        self.attention = attention
        self.fuse = fuse
        self.conv = EEGConvEmbedding(
            n_channels=n_channels,
            f1=f1,
            D=D,
            kernel_size=kernel_size,
            pool_size1=pool_size1,
            pool_size2=pool_size,
            dropout=dropout,
        )
        embed_dim = self.conv.out_channels
        self.window_branches = nn.ModuleList(
            ATCWindowBranch(
                embed_dim=embed_dim,
                n_classes=n_classes,
                attention=attention,
                att_heads=att_heads,
                tcn_filters=tcn_filters,
                tcn_depth=tcn_depth,
                tcn_kernel_size=tcn_kernel_size,
                dropout=dropout,
                with_head=fuse == "average",
            )
            for _ in range(n_windows)
        )
        self.concat_head = (
            nn.Linear(tcn_filters * n_windows, n_classes)
            if fuse == "concat"
            else None
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def conv_num_tokens(self, n_times: int) -> int:
        return self.conv.num_tokens(n_times)

    def window_length(self, n_times: int) -> int:
        seq_len = self.conv_num_tokens(n_times)
        if self.n_windows > seq_len:
            raise ValueError(
                f"n_windows={self.n_windows} exceeds available conv tokens={seq_len}"
            )
        return seq_len - self.n_windows + 1

    def _make_windows(self, tokens: Tensor) -> List[Tensor]:
        seq_len = tokens.shape[-1]
        if self.n_windows > seq_len:
            raise ValueError(
                f"n_windows={self.n_windows} exceeds available conv tokens={seq_len}"
            )
        window_len = seq_len - self.n_windows + 1
        return [tokens[:, :, start:start + window_len] for start in range(self.n_windows)]

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        self.window_length(x.shape[-1])
        tokens = self.conv(x)
        window_features = []
        window_logits = []

        for branch, window in zip(self.window_branches, self._make_windows(tokens)):
            features, logits = branch(window)
            window_features.append(features)
            if logits is not None:
                window_logits.append(logits)

        features = torch.stack(window_features, dim=1)
        if self.fuse == "average":
            logits = torch.stack(window_logits, dim=0).mean(dim=0)
        else:
            logits = self.concat_head(features.flatten(start_dim=1))
        return features, logits


__all__ = ["ATCNet"]
