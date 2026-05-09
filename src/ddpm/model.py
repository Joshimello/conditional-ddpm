import math

import torch
import torch.nn as nn


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        half_dim = self.dim // 2
        exponent = math.log(10000) / max(half_dim - 1, 1)
        frequencies = torch.exp(torch.arange(half_dim, device=time.device) * -exponent)
        embeddings = time[:, None].float() * frequencies[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        if self.dim % 2 == 1:
            embeddings = torch.nn.functional.pad(embeddings, (0, 1))
        return embeddings


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim, groups=8):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.GroupNorm(groups, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )
        self.emb = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, out_channels))
        self.block2 = nn.Sequential(
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, emb):
        h = self.block1(x)
        h = h + self.emb(emb)[:, :, None, None]
        h = self.block2(h)
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, heads=4, groups=8):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        head_dim = c // self.heads
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, head_dim, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = head_dim**-0.5
        attn = torch.einsum("bhdn,bhdm->bhnm", q * scale, k).softmax(dim=-1)
        out = torch.einsum("bhnm,bhdm->bhdn", attn, v).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class ConditionalUNet(nn.Module):
    def __init__(
        self,
        image_channels=3,
        label_dim=24,
        base_channels=128,
        channel_multipliers=(1, 2, 2, 4),
        attention_resolutions=(16,),
        image_size=64,
    ):
        super().__init__()
        self.config = {
            "image_channels": image_channels,
            "label_dim": label_dim,
            "base_channels": base_channels,
            "channel_multipliers": tuple(channel_multipliers),
            "attention_resolutions": tuple(attention_resolutions),
            "image_size": image_size,
        }
        emb_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.condition_mlp = nn.Sequential(
            nn.Linear(label_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        self.init_conv = nn.Conv2d(image_channels, base_channels, 3, padding=1)

        channels = [base_channels * mult for mult in channel_multipliers]
        resolutions = [image_size // (2**i) for i in range(len(channels))]
        self.downs = nn.ModuleList()
        in_ch = base_channels
        for i, (out_ch, resolution) in enumerate(zip(channels, resolutions)):
            self.downs.append(
                nn.ModuleDict(
                    {
                        "res": ResBlock(in_ch, out_ch, emb_dim),
                        "attn": AttentionBlock(out_ch) if resolution in attention_resolutions else nn.Identity(),
                        "down": Downsample(out_ch) if i < len(channels) - 1 else nn.Identity(),
                    }
                )
            )
            in_ch = out_ch

        self.mid1 = ResBlock(in_ch, in_ch, emb_dim)
        self.mid_attn = AttentionBlock(in_ch)
        self.mid2 = ResBlock(in_ch, in_ch, emb_dim)

        self.ups = nn.ModuleList()
        for i, (skip_ch, resolution) in enumerate(reversed(list(zip(channels, resolutions)))):
            self.ups.append(
                nn.ModuleDict(
                    {
                        "res": ResBlock(in_ch + skip_ch, skip_ch, emb_dim),
                        "attn": AttentionBlock(skip_ch) if resolution in attention_resolutions else nn.Identity(),
                        "up": Upsample(skip_ch) if i < len(channels) - 1 else nn.Identity(),
                    }
                )
            )
            in_ch = skip_ch

        self.out = nn.Sequential(
            nn.GroupNorm(8, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, image_channels, 3, padding=1),
        )

    def forward(self, x, time, condition):
        emb = self.time_mlp(time) + self.condition_mlp(condition.float())
        h = self.init_conv(x)
        skips = []
        for block in self.downs:
            h = block["res"](h, emb)
            h = block["attn"](h)
            skips.append(h)
            h = block["down"](h)

        h = self.mid1(h, emb)
        h = self.mid_attn(h)
        h = self.mid2(h, emb)

        for block in self.ups:
            skip = skips.pop()
            h = torch.cat((h, skip), dim=1)
            h = block["res"](h, emb)
            h = block["attn"](h)
            h = block["up"](h)

        return self.out(h)
