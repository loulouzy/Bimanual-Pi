"""Experimental spatial visual encoder, REDQ critic ensemble, and SAC residual edit policy.

Architecture summary (optional EXPO-FT experimental module):
- Trainable ResNet-18 top stage + 2D Spatial Softmax + ``Linear -> LayerNorm -> Tanh`` image latent.
- Dedicated ``Linear -> LayerNorm -> Tanh`` proprioception + arrival-delay embedding.
- Per-dimension normalized relative action chunk inputs so joint and gripper channels have O(1) scale.
- 10-network REDQ critic ensemble with EMA ``target_q`` and conservative REDQ-2 inference scoring.
- Bounded TanhNormal edit actor with summed 70-dim ``log_prob`` and learnable SAC temperature.
"""

from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18

C = 10
RIGHT = slice(7, 14)
# Asymmetric bounded residual edit limits:
#   - J1-J3 (arm reach position): +/-0.05 rad (~2.5-3 cm reach per chunk)
#   - J4-J6 (wrist orientation):  +/-0.02 rad (keeps cup upright, prevents wrist-flick tipping)
#   - Gripper:                    +/-0.25
BETA = (0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.25)
# Position-focused exploration mask: gently probe J1-J3 reach while damping wrist/gripper noise.
EXPLORE_DIM_MASK = (1.0, 1.0, 1.0, 0.25, 0.20, 0.20, 0.30)
DEFAULT_DELTA_SCALE = (0.05,) * 6 + (0.25,)
DEFAULT_NUM_QS = 10
DEFAULT_NUM_MIN_QS = 2
MAX_DELAY_NORM = 10.0


def augment_image_batch(x: torch.Tensor) -> torch.Tensor:
    """Apply RandomCrop(95%) + Rotate(+-5 deg) + ColorJitter on GPU, matching official EXPO-FT.

    Args:
        x: Float tensor of shape ``[B, 3, H, W]`` in ``[0, 1]``.
    """
    b, _, h, w = x.shape
    device, dtype = x.device, x.dtype

    # Affine transform combining random +-5 deg rotation and random crop-zoom (scale 0.95).
    angles = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (5.0 * math.pi / 180.0)
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    scale = 0.95
    tx = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (1.0 - scale)
    ty = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0) * (1.0 - scale)

    theta = torch.zeros(b, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = scale * cos_a
    theta[:, 0, 1] = -scale * sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = scale * sin_a
    theta[:, 1, 1] = scale * cos_a
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Color jitter: brightness, contrast, saturation (+-0.1), matching augmax.ColorJitter(0.1, 0.1, 0.1).
    bright = 1.0 + (torch.rand(b, 1, 1, 1, device=device, dtype=dtype) * 2.0 - 1.0) * 0.1
    out = (out * bright).clamp(0.0, 1.0)
    contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=device, dtype=dtype) * 2.0 - 1.0) * 0.1
    mean = out.mean(dim=(-2, -1), keepdim=True)
    out = ((out - mean) * contrast + mean).clamp(0.0, 1.0)
    sat = 1.0 + (torch.rand(b, 1, 1, 1, device=device, dtype=dtype) * 2.0 - 1.0) * 0.1
    gray = out.mean(dim=1, keepdim=True)
    out = ((out - gray) * sat + gray).clamp(0.0, 1.0)
    return out


class SpatialSoftmax(nn.Module):
    """Project a 2D conv feature map to expected (x, y) coordinates in [-1, 1]."""

    def __init__(self, in_channels: int, num_keypoints: int = 32, height: int = 7, width: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, num_keypoints, kernel_size=1)
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", xs.reshape(1, 1, height * width))
        self.register_buffer("pos_y", ys.reshape(1, 1, height * width))

    def forward(self, feat_map: torch.Tensor) -> torch.Tensor:
        logits = self.conv(feat_map)
        b, k, h, w = logits.shape
        weights = F.softmax(logits.reshape(b, k, h * w), dim=-1)
        ex = (weights * self.pos_x).sum(-1)
        ey = (weights * self.pos_y).sum(-1)
        return torch.cat((ex, ey), dim=-1)


class Vision(nn.Module):
    """ResNet-18 dual-camera encoder with Spatial Softmax and normalized 512-d latent."""

    def __init__(self, pretrained=None, *, latent_dim: int = 512, train_layer4: bool = True):
        super().__init__()
        self.latent_dim = latent_dim
        self.train_layer4 = train_layer4
        self.net = resnet18(weights=None)
        if pretrained is not None:
            self.net.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
        self.net.fc = nn.Identity()
        self.spatial = SpatialSoftmax(512, num_keypoints=32, height=7, width=7)
        self.proj = nn.Sequential(
            nn.Linear((512 + 64) * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh(),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.set_trainable(train_layer4=train_layer4)
        self.net.eval()

    def set_trainable(self, *, train_layer4: bool = True):
        self.train_layer4 = train_layer4
        self.net.requires_grad_(False)
        if train_layer4:
            # Fine-tune top conv stage while keeping BatchNorm stats frozen for RL stability.
            for name, param in self.net.layer4.named_parameters():
                if "bn" not in name:
                    param.requires_grad_(True)
        self.spatial.requires_grad_(True)
        self.proj.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep ResNet BatchNorm layers in eval mode so running statistics do not drift on RL batches.
        self.net.eval()
        return self

    def _backbone_map(self, x: torch.Tensor) -> torch.Tensor:
        n = self.net
        with torch.no_grad():
            h = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            h = n.layer1(h)
            h = n.layer2(h)
            h = n.layer3(h)
        h = n.layer4(h)
        return h

    def _encode_camera_tensor(self, imgs: torch.Tensor, *, augment: bool = False) -> torch.Tensor:
        # imgs: [B, 3, H, W] float in [0, 1]
        if imgs.shape[-2:] != (224, 224):
            imgs = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
        if augment:
            imgs = augment_image_batch(imgs)
        normed = (imgs - self.mean) / self.std
        fmap = self._backbone_map(normed)
        gap = fmap.mean(dim=(-2, -1))
        coords = self.spatial(fmap)
        return torch.cat((gap, coords), dim=-1)

    def encode_batch(
        self, front: torch.Tensor, right: torch.Tensor, *, augment: bool = False
    ) -> torch.Tensor:
        """Encode batched ``front`` and ``right`` RGB tensors ``[B, H, W, 3]`` or ``[B, 3, H, W]``."""
        device = self.mean.device

        def prep(arr):
            t = torch.as_tensor(arr, device=device)
            if t.ndim != 4:
                raise ValueError(f"Expected 4D image batch, got shape {tuple(t.shape)}")
            if t.shape[-1] == 3:
                t = t.permute(0, 3, 1, 2)
            t = t.float()
            if t.dtype == torch.uint8 or t.max() > 1.5:
                t = t / 255.0
            return t

        f_emb = self._encode_camera_tensor(prep(front), augment=augment)
        r_emb = self._encode_camera_tensor(prep(right), augment=augment)
        return self.proj(torch.cat((f_emb, r_emb), dim=-1))

    @torch.no_grad()
    def encode(self, images) -> torch.Tensor:
        """Encode one observation dict with ``front`` and ``right`` HWC or CHW RGB arrays."""
        pair = {}
        for k in ("front", "right"):
            a = np.asarray(images[k])
            if a.ndim == 3 and a.shape[0] == 3:
                a = a.transpose(1, 2, 0)
            pair[k] = a[None]
        return self.encode_batch(pair["front"], pair["right"], augment=False)[0]


def mlp(width: int, out: int, *, hidden: int = 256, depth: int = 3, zero_init_out: bool = False):
    layers = []
    for _ in range(depth):
        layers.extend([nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU()])
        width = hidden
    head = nn.Linear(width, out)
    if zero_init_out:
        nn.init.uniform_(head.weight, -1e-3, 1e-3)
        nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


class EditorQ(nn.Module):
    """Bounded right-arm edit policy + 10-network REDQ critic ensemble + learnable SAC alpha."""

    def __init__(
        self,
        *,
        feat_dim: int = 512,
        state_dim: int = 14,
        state_latent: int = 64,
        num_qs: int = DEFAULT_NUM_QS,
        num_min_qs: int = DEFAULT_NUM_MIN_QS,
        beta=BETA,
        init_temperature: float = 0.01,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.state_dim = state_dim
        self.state_latent = state_latent
        self.num_qs = num_qs
        self.num_min_qs = num_min_qs
        self.action_flat_dim = C * 7

        in_dim = feat_dim + state_latent + self.action_flat_dim
        self.actor_state_enc = nn.Sequential(
            nn.Linear(state_dim + 1, state_latent),
            nn.LayerNorm(state_latent),
            nn.Tanh(),
        )
        self.critic_state_enc = nn.Sequential(
            nn.Linear(state_dim + 1, state_latent),
            nn.LayerNorm(state_latent),
            nn.Tanh(),
        )
        self.actor = mlp(in_dim, self.action_flat_dim * 2, zero_init_out=True)
        # Start with moderate exploration std (~exp(-1.0) = 0.37) rather than saturated noise.
        with torch.no_grad():
            self.actor[-1].bias[self.action_flat_dim :].fill_(-1.0)

        self.q = nn.ModuleList([mlp(in_dim, 1) for _ in range(num_qs)])
        self.target_q = deepcopy(self.q).requires_grad_(False)
        self.target_critic_state_enc = deepcopy(self.critic_state_enc).requires_grad_(False)

        self.log_alpha = nn.Parameter(torch.tensor(math.log(max(init_temperature, 1e-6))))
        self.register_buffer("beta", torch.tensor(beta, dtype=torch.float32))
        self.register_buffer("state_mean", torch.zeros(state_dim, dtype=torch.float32))
        self.register_buffer("state_std", torch.ones(state_dim, dtype=torch.float32))
        self.register_buffer("delta_scale", torch.tensor(DEFAULT_DELTA_SCALE, dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp(1e-4, 1.0)

    def set_normalization(self, state_mean, state_std, delta_scale):
        with torch.no_grad():
            self.state_mean.copy_(torch.as_tensor(state_mean, dtype=torch.float32))
            self.state_std.copy_(torch.as_tensor(state_std, dtype=torch.float32).clamp_min(0.05))
            self.delta_scale.copy_(torch.as_tensor(delta_scale, dtype=torch.float32).clamp_min(0.02))

    def sync_target(self, tau: float = 1.0):
        with torch.no_grad():
            for t, p in zip(self.target_q.parameters(), self.q.parameters()):
                if tau >= 1.0:
                    t.copy_(p)
                else:
                    t.lerp_(p, tau)
            for t, p in zip(
                self.target_critic_state_enc.parameters(), self.critic_state_enc.parameters()
            ):
                if tau >= 1.0:
                    t.copy_(p)
                else:
                    t.lerp_(p, tau)

    def _encode_inputs(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        chunks: torch.Tensor,
        delay: torch.Tensor | None,
        state_enc: nn.Module,
    ) -> torch.Tensor:
        # features: [B, feat_dim], state: [B, 14], chunks: [B, N, 10, 7]
        b, n = chunks.shape[0], chunks.shape[1]
        s_norm = ((state - self.state_mean) / self.state_std).clamp(-5.0, 5.0)
        if delay is None:
            d_norm = torch.zeros(b, 1, device=state.device, dtype=state.dtype)
        else:
            d_norm = torch.as_tensor(delay, device=state.device, dtype=state.dtype).reshape(b, 1)
            d_norm = (d_norm / MAX_DELAY_NORM).clamp(0.0, 4.5)
        s_emb = state_enc(torch.cat((s_norm, d_norm), dim=-1))
        context = torch.cat((features, s_emb), dim=-1)[:, None].expand(-1, n, -1)
        delta = (chunks - state[:, None, None, RIGHT]) / self.delta_scale
        delta_flat = delta.clamp(-6.0, 6.0).flatten(-2)
        return torch.cat((context, delta_flat), dim=-1)

    def edit_details(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        chunks: torch.Tensor,
        delay: torch.Tensor | None = None,
        *,
        stochastic: bool = False,
        explore_scale: float = 0.0,
        clamp_gripper: bool = False,
    ):
        x = self._encode_inputs(features, state, chunks, delay, self.actor_state_enc)
        mu, log_std = self.actor(x).chunk(2, dim=-1)
        log_std = log_std.clamp(-10.0, 2.0)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        if stochastic:
            z = dist.rsample()
        elif explore_scale > 0.0 and chunks.shape[1] > 1:
            # Hardware-safe chunk-correlated exploration: keep candidate 0 purely deterministic
            # and apply one coherent smooth offset per exploratory candidate (1..N-1) across
            # all 10 steps and all arrival rows, damped on wrist orientation (J4-J6) and gripper.
            n_cand = chunks.shape[1]
            eps = torch.randn((1, n_cand, 1, 7), device=mu.device, dtype=mu.dtype)
            eps[:, 0].zero_()
            dim_mask = torch.as_tensor(EXPLORE_DIM_MASK, device=mu.device, dtype=mu.dtype).view(1, 1, 1, 7)
            std_chunk = std.reshape_as(chunks).mean(dim=2, keepdim=True)
            offset = (float(explore_scale) * dim_mask * std_chunk * eps).expand_as(chunks).reshape_as(mu)
            z = mu + offset
        else:
            z = mu
        u = torch.tanh(z)
        # Sum over all 70 action dimensions (exact TanhNormal log-prob in unit residual space).
        logp = (dist.log_prob(z) - torch.log(1.0 - u.square() + 1e-6)).sum(-1)
        u_chunk = u.reshape_as(chunks)
        edited = chunks + u_chunk * self.beta
        if clamp_gripper:
            edited = torch.cat((edited[..., :6], edited[..., 6:].clamp(0.0, 1.0)), dim=-1)
        return edited, logp, u_chunk

    def edit(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        chunks: torch.Tensor,
        delay: torch.Tensor | None = None,
        *,
        stochastic: bool = False,
        explore_scale: float = 0.0,
        clamp_gripper: bool = False,
    ):
        edited, logp, _ = self.edit_details(
            features,
            state,
            chunks,
            delay,
            stochastic=stochastic,
            explore_scale=explore_scale,
            clamp_gripper=clamp_gripper,
        )
        return edited, logp

    def scores(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        chunks: torch.Tensor,
        delay: torch.Tensor | None = None,
        *,
        use_target: bool = False,
    ) -> torch.Tensor:
        state_enc = self.target_critic_state_enc if use_target else self.critic_state_enc
        qs = self.target_q if use_target else self.q
        x = self._encode_inputs(features, state, chunks, delay, state_enc)
        return torch.stack([q(x).squeeze(-1) for q in qs])

    def conservative_scores(
        self,
        features: torch.Tensor,
        state: torch.Tensor,
        chunks: torch.Tensor,
        delay: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Deterministic expected REDQ-2 minimum over the 10-network target critic ensemble."""
        qs = self.scores(features, state, chunks, delay, use_target=True)
        m = qs.shape[0]
        if m == 1:
            return qs[0]
        ordered, _ = torch.sort(qs, dim=0)
        weights = torch.arange(m - 1, -1, -1, device=qs.device, dtype=qs.dtype) * (
            2.0 / (m * (m - 1))
        )
        return (ordered * weights[:, None, None]).sum(0)
