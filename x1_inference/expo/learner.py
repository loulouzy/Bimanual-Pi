"""Experimental PyTorch EXPO-FT learner (REDQ + SAC + CQL offline warm-start)."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .networks import (
    BETA,
    C,
    DEFAULT_NUM_MIN_QS,
    DEFAULT_NUM_QS,
    EditorQ,
    Vision,
)
from .ranking import ARTIFACT_VERSION
from .replay import DEFAULT_GAMMA, DEFAULT_TRAIN_DELAYS, ReplayBuffer

# Split whole episodes before offline fitting. The only assisted failure stays unseen.
HOLDOUT = {"015051", "014816", "015410", "episode_000020", "episode_000035", "episode_000044"}
STAGE_B_CHECKPOINT = "x1_stage_soda_water/30000"


@dataclass
class LearnerConfig:
    seed: int = 371
    batch_size: int = 64
    utd_ratio: int = 20
    num_qs: int = DEFAULT_NUM_QS
    num_min_qs: int = DEFAULT_NUM_MIN_QS
    feat_dim: int = 512
    state_latent: int = 64
    beta: tuple[float, ...] = BETA
    gamma: float = DEFAULT_GAMMA
    tau: float = 0.005
    critic_lr: float = 3e-4
    actor_lr: float = 3e-4
    temp_lr: float = 3e-4
    vision_lr: float = 1e-4
    init_temperature: float = 0.01
    target_entropy: float = -(C * 7) / 2.0
    train_layer4: bool = True
    augment: bool = True
    cql_weight: float = 0.5
    cql_margin: float = 0.05
    smooth_weight: float = 0.01
    anchor_weight: float = 0.005
    grad_clip: float = 10.0
    train_delays: tuple[int, ...] = DEFAULT_TRAIN_DELAYS


class ExpoLearner:
    """Stateful REDQ + SAC residual editor learner supporting offline warm-start and online updates."""

    def __init__(
        self,
        encoder_weights: Path | None,
        config: LearnerConfig | None = None,
        *,
        device: str = "cuda",
    ):
        self.config = config or LearnerConfig()
        self.device = torch.device(device)
        torch.manual_seed(self.config.seed)
        self.rng = np.random.default_rng(self.config.seed)

        self.vision = Vision(
            encoder_weights,
            latent_dim=self.config.feat_dim,
            train_layer4=self.config.train_layer4,
        ).to(self.device)
        self.net = EditorQ(
            feat_dim=self.config.feat_dim,
            state_latent=self.config.state_latent,
            num_qs=self.config.num_qs,
            num_min_qs=self.config.num_min_qs,
            beta=self.config.beta,
            init_temperature=self.config.init_temperature,
        ).to(self.device)
        self.net.sync_target(tau=1.0)

        critic_params = list(self.net.q.parameters()) + list(self.net.critic_state_enc.parameters())
        vision_params = [p for p in self.vision.parameters() if p.requires_grad]
        self.critic_opt = torch.optim.Adam(
            [
                {"params": critic_params, "lr": self.config.critic_lr},
                {"params": vision_params, "lr": self.config.vision_lr},
            ]
        )
        actor_params = list(self.net.actor.parameters()) + list(self.net.actor_state_enc.parameters())
        self.actor_opt = torch.optim.Adam(actor_params, lr=self.config.actor_lr)
        self.temp_opt = torch.optim.Adam([self.net.log_alpha], lr=self.config.temp_lr)
        self.critic_steps = 0
        self.actor_steps = 0

    def fit_normalization(self, buffer: ReplayBuffer):
        state_mean, state_std, delta_scale = buffer.compute_normalization()
        self.net.set_normalization(state_mean, state_std, delta_scale)

    def _encode(self, front: torch.Tensor, right: torch.Tensor, *, grad: bool) -> torch.Tensor:
        use_amp = self.device.type == "cuda"
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = self.vision.encode_batch(front, right, augment=self.config.augment)
                return out.float()
            return self.vision.encode_batch(front, right, augment=self.config.augment)

    def update_critic(
        self,
        batch: dict[str, torch.Tensor],
        *,
        cql_weight: float | None = None,
        cql_margin: float | None = None,
    ) -> dict[str, float]:
        self.vision.train()
        self.net.train()
        cql_w = self.config.cql_weight if cql_weight is None else float(cql_weight)
        cql_m = self.config.cql_margin if cql_margin is None else float(cql_margin)

        s, d = batch["state"], batch["delay"]
        ns, nd, na = batch["next_state"], batch["next_delay"], batch["next_base"]
        a_data = batch["action"]
        a_base = batch["base"]

        with torch.no_grad():
            nf = self._encode(batch["next_front"], batch["next_right"], grad=False)
            edited_next, _ = self.net.edit(nf, ns, na, nd, stochastic=True)
            next_qs = self.net.scores(nf, ns, torch.cat([na, edited_next], dim=1), nd, use_target=True)
            pair = torch.randperm(self.net.num_qs, device=self.device)[: self.net.num_min_qs]
            future = next_qs[pair].amin(0).amax(1)
            target_q = (batch["reward"] + batch["discount"] * future).clamp(0.0, 1.0)

        f = self._encode(batch["front"], batch["right"], grad=True)
        pred = self.net.scores(f, s, a_data[:, None], d, use_target=False).squeeze(-1)  # [M, B]
        td_loss = (pred - target_q[None, :]).square().mean()

        cql_loss_val = 0.0
        if cql_w > 0.0:
            with torch.no_grad():
                f_det = f.detach()
                a_edit, _ = self.net.edit(f_det, s, a_base, d, stochastic=True)
                u_rand = torch.rand_like(a_edit) * 2.0 - 1.0
                a_rand = a_data[:, None] + u_rand * self.net.beta
                # Explicitly probe gripper-closed and gripper-open counterfactuals so offline Q
                # cannot assign high value to premature closing when the dataset stays open.
                g_close = a_data[:, None].clone()
                g_close[..., 6] = (g_close[..., 6] - self.net.beta[6]).clamp(0.0, 1.0)
                g_open = a_data[:, None].clone()
                g_open[..., 6] = (g_open[..., 6] + self.net.beta[6]).clamp(0.0, 1.0)
                a_ood = torch.cat([a_edit, a_rand, g_close, g_open], dim=1)
                dist = ((a_ood - a_data[:, None]) / self.net.beta).abs().mean(dim=(-1, -2))
            q_ood = self.net.scores(f.detach(), s, a_ood, d, use_target=False)
            q_ref = pred.detach()[:, :, None]
            cql_loss = F.relu(q_ood - (q_ref - cql_m * dist[None, :, :])).square().mean()
            total_loss = td_loss + cql_w * cql_loss
            cql_loss_val = float(cql_loss.detach())
        else:
            total_loss = td_loss

        self.critic_opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for g in self.critic_opt.param_groups for p in g["params"]],
            self.config.grad_clip,
        )
        self.critic_opt.step()
        self.net.sync_target(self.config.tau)
        self.critic_steps += 1

        return {
            "td_loss": float(td_loss.detach()),
            "cql_loss": cql_loss_val,
            "critic_loss": float(total_loss.detach()),
            "q_mean": float(pred.detach().mean()),
            "target_q_mean": float(target_q.detach().mean()),
        }

    def update_edit_actor(
        self,
        batch: dict[str, torch.Tensor],
        *,
        anchor_weight: float | None = None,
    ) -> dict[str, float]:
        self.vision.eval()
        self.net.train()
        anchor_w = self.config.anchor_weight if anchor_weight is None else float(anchor_weight)

        s, d, a_base = batch["state"], batch["delay"], batch["base"]
        with torch.no_grad():
            f = self._encode(batch["front"], batch["right"], grad=False)

        self.net.q.requires_grad_(False)
        self.net.critic_state_enc.requires_grad_(False)
        try:
            edited, logp, u = self.net.edit_details(f, s, a_base, d, stochastic=True)
            q_val = self.net.scores(f, s, edited, d, use_target=False).mean(0)
            alpha = self.net.alpha.detach()
            sac_loss = (alpha * logp - q_val).mean()
            smooth_loss = u.diff(dim=2).square().mean()
            anchor_loss = u.square().mean()
            actor_loss = (
                sac_loss
                + self.config.smooth_weight * smooth_loss
                + anchor_w * anchor_loss
            )
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in self.actor_opt.param_groups for p in g["params"]],
                self.config.grad_clip,
            )
            self.actor_opt.step()
        finally:
            self.net.q.requires_grad_(True)
            self.net.critic_state_enc.requires_grad_(True)

        # Automatic SAC temperature update targeting -full_action_dim / 2.
        entropy = (-logp).detach().mean()
        temp_loss = (self.net.log_alpha.exp() * (entropy - self.config.target_entropy)).mean()
        self.temp_opt.zero_grad(set_to_none=True)
        temp_loss.backward()
        self.temp_opt.step()
        with torch.no_grad():
            self.net.log_alpha.clamp_(math.log(1e-4), math.log(0.2))

        self.actor_steps += 1
        return {
            "actor_loss": float(actor_loss.detach()),
            "edit_q": float(q_val.detach().mean()),
            "entropy": float(entropy),
            "alpha": float(self.net.alpha.detach()),
            "edit_abs_mean": float(u.detach().abs().mean()),
        }

    def update(
        self,
        buffer: ReplayBuffer,
        *,
        num_updates: int = 1,
        utd_ratio: int | None = None,
        cql_weight: float | None = None,
        anchor_weight: float | None = None,
        online_ratio: float | None = None,
    ) -> dict[str, float]:
        """Run ``num_updates`` macro updates, each doing ``utd_ratio`` critic steps + 1 actor/temp step."""
        utd = self.config.utd_ratio if utd_ratio is None else int(utd_ratio)
        last_critic: dict[str, float] = {}
        last_actor: dict[str, float] = {}
        for _ in range(num_updates):
            last_batch = None
            for _ in range(utd):
                last_batch = buffer.sample(
                    self.config.batch_size, self.device, rng=self.rng, online_ratio=online_ratio
                )
                last_critic = self.update_critic(last_batch, cql_weight=cql_weight)
            if last_batch is not None:
                last_actor = self.update_edit_actor(last_batch, anchor_weight=anchor_weight)
        return {**last_critic, **last_actor}

    def save(self, artifact: Path, *, extra: dict | None = None) -> Path:
        assert all(torch.isfinite(p).all() for p in self.net.parameters())
        assert all(torch.isfinite(p).all() for p in self.vision.parameters())
        artifact = Path(artifact)
        artifact.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": ARTIFACT_VERSION,
            "stage": "grasp_soda_and_cup",
            "checkpoint": STAGE_B_CHECKPOINT,
            "config": asdict(self.config),
            "vision": {k: v.detach().cpu() for k, v in self.vision.state_dict().items()},
            "net": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            "steps": {"critic": self.critic_steps, "actor": self.actor_steps},
        }
        if extra:
            payload["extra"] = extra
        tmp = artifact.with_name(artifact.name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(artifact)
        return artifact

    def load(self, artifact: Path, *, override_beta=None):
        payload = torch.load(artifact, map_location="cpu", weights_only=True)
        if payload.get("version") != ARTIFACT_VERSION:
            raise ValueError(f"Expected artifact version {ARTIFACT_VERSION}, got {payload.get('version')}")
        self.vision.load_state_dict(payload["vision"])
        self.net.load_state_dict(payload["net"])
        if override_beta is not None:
            new_beta = torch.as_tensor(override_beta, dtype=self.net.beta.dtype, device=self.net.beta.device)
            if new_beta.shape != self.net.beta.shape:
                raise ValueError(f"override_beta shape mismatch: {tuple(new_beta.shape)} vs {tuple(self.net.beta.shape)}")
            if not torch.allclose(self.net.beta, new_beta):
                # Smoothly rescale the actor mean head so physical edit u*beta has zero sudden jump on widening.
                ratio = (self.net.beta / new_beta.clamp_min(1e-6)).repeat(C)
                with torch.no_grad():
                    head = self.net.actor[-1]
                    dim = self.net.action_flat_dim
                    head.weight[:dim].mul_(ratio[:, None])
                    head.bias[:dim].mul_(ratio)
                    self.net.beta.copy_(new_beta)
            self.config.beta = tuple(float(x) for x in override_beta)
        self.vision.to(self.device)
        self.net.to(self.device)
        steps = payload.get("steps", {})
        self.critic_steps = int(steps.get("critic", 0))
        self.actor_steps = int(steps.get("actor", 0))


def train(
    root: Path,
    artifact: Path,
    *,
    encoder: Path,
    seed: int = 371,
    macro_updates: int = 150,
    utd_ratio: int = 20,
    cql_weight: float = 0.5,
    cql_margin: float = 0.05,
    anchor_weight: float = 0.005,
    device: str = "cuda",
    holdout: set[str] | frozenset[str] = HOLDOUT,
) -> dict:
    """Offline warm-start training over v2 replay episode archives."""
    cfg = LearnerConfig(
        seed=seed,
        utd_ratio=utd_ratio,
        cql_weight=cql_weight,
        cql_margin=cql_margin,
        anchor_weight=anchor_weight,
    )
    buf = ReplayBuffer(train_delays=cfg.train_delays, gamma=cfg.gamma)
    ep_stats = buf.load_directory(Path(root), exclude=holdout)
    learner = ExpoLearner(encoder, cfg, device=device)
    learner.fit_normalization(buf)

    log = []
    log_every = max(1, macro_updates // 15)
    for step in range(macro_updates):
        metrics = learner.update(buf, num_updates=1)
        if step % log_every == 0 or step == macro_updates - 1:
            log.append({"macro_step": step, "critic_steps": learner.critic_steps, **metrics})

    learner.save(artifact)
    return {
        "version": ARTIFACT_VERSION,
        "seed": seed,
        "macro_updates": macro_updates,
        "critic_steps": learner.critic_steps,
        "actor_steps": learner.actor_steps,
        "utd_ratio": utd_ratio,
        "cql_weight": cql_weight,
        "cql_margin": cql_margin,
        "anchor_weight": anchor_weight,
        "episodes": [[s.name, s.transitions, s.terminals, s.success] for s in ep_stats],
        "held_out": sorted(holdout),
        "transitions": len(buf),
        "success_episodes": buf.num_success_episodes,
        "failure_episodes": buf.num_failure_episodes,
        "terminal_successes": int(sum(buf._reward)),
        "normalization": {
            "state_mean": learner.net.state_mean.detach().cpu().tolist(),
            "state_std": learner.net.state_std.detach().cpu().tolist(),
            "delta_scale": learner.net.delta_scale.detach().cpu().tolist(),
        },
        "loss": log,
    }
