"""Periodic convolution, factorized attention and a single latent bottleneck."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from .data import FRAMES, RESOLUTION


HORIZONS = (4, 8, 16)
WIDTH = 256
HEADS = 4
GRID = RESOLUTION // 16


def validate_amplitude_view(view):
    if not isinstance(view, dict) or view.keys() != {"eps"}:
        raise ValueError("model.amplitude_view must specify eps")
    eps = view["eps"]
    if type(eps) not in (int, float) or not 0 < eps < float("inf"):
        raise ValueError("model.amplitude_view.eps must be positive and finite")


def ffn(width, hidden, output):
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, output))


class Downsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        weights = torch.tensor([1., 2., 1.]) / 4
        self.register_buffer("blur", torch.outer(weights, weights).expand(in_channels, 1, 3, 3).contiguous())
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, padding_mode="circular")

    def forward(self, x):
        x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), self.blur, groups=x.shape[1])
        return F.gelu(self.conv(x))


class ConvNeXtBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.spatial = nn.Conv2d(width, width, 7, padding=3, padding_mode="circular", groups=width)
        self.norm = nn.LayerNorm(width)
        self.mlp = ffn(width, 4 * width, width)

    def forward(self, x):
        y = self.spatial(x).permute(0, 2, 3, 1)
        return x + self.mlp(self.norm(y)).permute(0, 3, 1, 2)


def relative_indices():
    coordinates = torch.cartesian_prod(torch.arange(GRID), torch.arange(GRID))
    displacement = (coordinates[:, None] - coordinates[None, :]).remainder(GRID)
    spatial = displacement[..., 0] * GRID + displacement[..., 1]
    t = torch.arange(FRAMES)
    temporal = t[:, None] - t[None, :] + FRAMES - 1
    return spatial, temporal


class RelativeAttention(nn.Module):
    def __init__(self, index, n_offsets):
        super().__init__()
        self.register_buffer("index", index, persistent=False)
        self.bias = nn.Parameter(torch.zeros(HEADS, n_offsets))
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.output = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        b, tokens, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, tokens, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        bias = self.bias[:, self.index].unsqueeze(0).to(q.dtype)
        # Automatic dispatch can select a different kernel when the mask needs gradients.
        with sdpa_kernel(SDPBackend.MATH):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.output(y.transpose(1, 2).reshape(b, tokens, WIDTH))


class FactorizedBlock(nn.Module):
    def __init__(self, spatial, temporal):
        super().__init__()
        self.spatial_norm = nn.LayerNorm(WIDTH)
        self.temporal_norm = nn.LayerNorm(WIDTH)
        self.ffn_norm = nn.LayerNorm(WIDTH)
        self.spatial = RelativeAttention(spatial, GRID**2)
        self.temporal = RelativeAttention(temporal, 2 * FRAMES - 1)
        self.mlp = ffn(WIDTH, 4 * WIDTH, WIDTH)

    def forward(self, x):
        b, t, nx, ny, width = x.shape
        x = x.reshape(b * t, nx * ny, width)
        x = x + self.spatial(self.spatial_norm(x))
        x = x.reshape(b, t, nx * ny, width).transpose(1, 2).reshape(b * nx * ny, t, width)
        x = x + self.temporal(self.temporal_norm(x))
        x = x + self.mlp(self.ffn_norm(x))
        return x.reshape(b, nx, ny, t, width).permute(0, 3, 1, 2, 4)


class Pooling(nn.Module):
    def __init__(self, kind, latent_dim):
        super().__init__()
        self.statistical = kind in ("statistical", "hybrid")
        self.attentive = kind in ("attentive", "hybrid")
        if not (self.statistical or self.attentive):
            raise ValueError(f"Unknown pooling type {kind}")
        if self.attentive:
            self.queries = nn.Parameter(torch.randn(4, WIDTH) * 0.02)
            self.query_norm = nn.LayerNorm(WIDTH)
            self.token_norm = nn.LayerNorm(WIDTH)
            self.attention = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
            self.readout_norm = nn.LayerNorm(WIDTH)
            self.mlp = ffn(WIDTH, 2 * WIDTH, WIDTH)
        dimensions = int(self.statistical) * FRAMES * 2 * WIDTH + int(self.attentive) * 4 * WIDTH
        self.fusion = ffn(dimensions, WIDTH, latent_dim)

    def forward(self, x):
        pooled = []
        if self.statistical:
            xf = x.float()
            mean = xf.mean((2, 3))
            rms = (xf.square().mean((2, 3)) + 1e-6).sqrt()
            pooled.append(torch.cat((mean, rms), dim=-1).flatten(1))
        if self.attentive:
            query = self.queries.expand(x.shape[0], -1, -1)
            tokens = self.token_norm(x.flatten(1, 3))
            with sdpa_kernel(SDPBackend.MATH):
                attended = self.attention(self.query_norm(query), tokens, tokens, need_weights=False)[0]
            result = query + attended
            pooled.append((result + self.mlp(self.readout_norm(result))).flatten(1))
        return self.fusion(torch.cat(pooled, dim=1))


class Encoder(nn.Module):
    def __init__(self, latent_dim=64, pooling="hybrid", activation_checkpointing=False, *, amplitude_view=None):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        self.amplitude_eps = None
        if amplitude_view is not None:
            validate_amplitude_view(amplitude_view)
            self.amplitude_eps = amplitude_view["eps"]
        self.stages = nn.ModuleList([
            Downsample(11 if self.amplitude_eps is None else 22, 64), Downsample(64, 64),
            nn.Sequential(ConvNeXtBlock(64), ConvNeXtBlock(64)),
            Downsample(64, 128),
            nn.Sequential(ConvNeXtBlock(128), ConvNeXtBlock(128)),
            Downsample(128, WIDTH),
        ])
        spatial, temporal = relative_indices()
        self.blocks = nn.ModuleList(FactorizedBlock(spatial, temporal) for _ in range(6))
        self.pool = Pooling(pooling, latent_dim)

    def forward_features(self, clips):
        if clips.ndim != 5 or clips.shape[1:] != (11, FRAMES, RESOLUTION, RESOLUTION):
            raise ValueError(f"Expected [B, 11, 4, 224, 224], got {tuple(clips.shape)}")
        if self.amplitude_eps is not None:
            source = clips.float() if clips.dtype in (torch.float16, torch.bfloat16) else clips
            std, mean = torch.std_mean(source, dim=(2, 3, 4), correction=0, keepdim=True)
            amplitude = (source - mean) / (std + self.amplitude_eps)
            clips = torch.cat((clips, amplitude.to(clips.dtype)), dim=1)
        x = clips.transpose(1, 2).reshape(-1, clips.shape[1], RESOLUTION, RESOLUTION)
        x = x.contiguous(memory_format=torch.channels_last)
        use_checkpoint = self.activation_checkpointing and self.training and torch.is_grad_enabled()
        for stage in self.stages:
            x = checkpoint(stage, x, use_reentrant=False) if use_checkpoint else stage(x)
        x = x.reshape(clips.shape[0], FRAMES, WIDTH, GRID, GRID).permute(0, 1, 3, 4, 2)
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False) if use_checkpoint else block(x)
        return x

    def forward(self, clips):
        return self.pool(self.forward_features(clips))


class Predictor(nn.Module):
    def __init__(self, latent_dim, *, horizon_embedding=True):
        super().__init__()
        self.horizon_embedding = horizon_embedding
        self.horizons = nn.Embedding(len(HORIZONS), 16)
        self.horizons.requires_grad_(horizon_embedding)
        self.mlp = nn.Sequential(nn.Linear(latent_dim + 16, 256), nn.GELU(),
                                 nn.Linear(256, 256), nn.GELU(), nn.Linear(256, latent_dim))

    def forward(self, z, horizon):
        return self.predict_with_vectors(z, self.horizons.weight[HORIZONS.index(horizon)])

    def predict_with_vectors(self, z, embedding):
        if not self.horizon_embedding:
            embedding = torch.zeros_like(embedding)
        embedding = embedding.expand(*z.shape[:-1], -1)
        return z + self.mlp(torch.cat((z, embedding), dim=-1))


class JEPA(nn.Module):
    def __init__(self, encoder, latent_dim, anchor_dim):
        super().__init__()
        self.encoder = encoder
        self.predictor = Predictor(latent_dim)
        self.heads = nn.ModuleDict()
        if anchor_dim:
            for horizon in (0, *HORIZONS):
                self.heads[str(horizon)] = nn.Linear(latent_dim, anchor_dim)
