"""Score candidate right-arm windows at each possible arrival row on the model server."""

from pathlib import Path

import torch

from .networks import BETA, C, DEFAULT_NUM_MIN_QS, DEFAULT_NUM_QS, RIGHT, EditorQ, Vision

ARTIFACT_VERSION = 2
EXPECTED_CONTRACT = (ARTIFACT_VERSION, "x1_stage_soda_water/30000", "grasp_soda_and_cup")


class Ranker:
    def __init__(self, directory, device, *, expected_checkpoint: str | None = None):
        self.directory = Path(directory)
        self.device = device
        self.expected_contract = (
            (ARTIFACT_VERSION, str(expected_checkpoint), "grasp_soda_and_cup")
            if expected_checkpoint is not None
            else EXPECTED_CONTRACT
        )
        self.vision = None
        self.net = None
        self.artifact_meta = {}
        self.reload()

    def reload(self, artifact_path: Path | None = None):
        """Load or hot-reload ``editor.pt`` and its paired visual head weights."""
        artifact_path = Path(artifact_path) if artifact_path is not None else self.directory / "editor.pt"
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
        contract = (artifact.get("version"), artifact.get("checkpoint"), artifact.get("stage"))
        if contract != self.expected_contract:
            raise ValueError(
                f"EXPO checkpoint contract mismatch: got {contract}, expected {self.expected_contract}"
            )
        cfg = artifact.get("config", {})
        vision = Vision(
            self.directory / "resnet18.pth",
            latent_dim=int(cfg.get("feat_dim", 512)),
            train_layer4=bool(cfg.get("train_layer4", True)),
        )
        if "vision" in artifact:
            vision.load_state_dict(artifact["vision"])
        vision = vision.eval().to(self.device)

        net = EditorQ(
            feat_dim=int(cfg.get("feat_dim", 512)),
            state_latent=int(cfg.get("state_latent", 64)),
            num_qs=int(cfg.get("num_qs", DEFAULT_NUM_QS)),
            num_min_qs=int(cfg.get("num_min_qs", DEFAULT_NUM_MIN_QS)),
            beta=tuple(cfg.get("beta", BETA)),
            init_temperature=float(cfg.get("init_temperature", 0.01)),
        )
        net.load_state_dict(artifact["net"])
        net = net.eval().to(self.device)

        self.vision = vision
        self.net = net
        self.artifact_meta = {
            "version": artifact["version"],
            "config": cfg,
            "path": str(artifact_path),
        }

    @torch.no_grad()
    def rank(self, obs, candidates, *, explore_scale: float = 0.0):
        a = torch.as_tensor(candidates, device=self.device, dtype=torch.float32)
        if a.ndim != 3 or a.shape[1:] != (50, 14) or len(a) not in (4, 8) or not torch.isfinite(a).all():
            raise ValueError("Invalid Stage B candidate bank")
        # 41 possible arrival rows, N right-arm windows per row. Condition both editor
        # and critic on the arrival row offset so delayed inference stays in-distribution.
        x = a[:, :, RIGHT].unfold(1, C, 1).permute(1, 0, 3, 2)
        delays = torch.arange(len(x), device=self.device, dtype=torch.float32)
        f = self.vision.encode(obs["images"])[None].expand(len(x), -1)
        s = torch.as_tensor(obs["state"], device=self.device, dtype=torch.float32)[None].expand(len(x), -1)
        edited, _ = self.net.edit(
            f,
            s,
            x,
            delays,
            stochastic=False,
            explore_scale=max(0.0, min(1.0, float(explore_scale))),
            clamp_gripper=True,
        )
        q = self.net.conservative_scores(f, s, torch.cat([x, edited], 1), delays)
        return {"scores": q.cpu().numpy(), "edited": edited.cpu().numpy()}


class LazyRanker:
    def __init__(self, directory, device, *, auto_reload: bool = True, expected_checkpoint: str | None = None):
        self.directory = Path(directory)
        self.device = device
        self.auto_reload = auto_reload
        self.expected_checkpoint = expected_checkpoint
        self.model = None
        self._mtime_ns: int | None = None

    def _artifact_mtime(self, artifact_path: Path | None = None) -> int | None:
        path = Path(artifact_path) if artifact_path is not None else self.directory / "editor.pt"
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    def reload(self, artifact_path: Path | None = None):
        if self.model is None:
            self.model = Ranker(self.directory, self.device, expected_checkpoint=self.expected_checkpoint)
            if artifact_path is not None:
                self.model.reload(artifact_path)
        else:
            self.model.reload(artifact_path)
        self._mtime_ns = self._artifact_mtime(artifact_path)

    def rank(self, obs, candidates, *, explore_scale: float = 0.0):
        current_mtime = self._artifact_mtime()
        if self.model is None:
            self.model = Ranker(self.directory, self.device, expected_checkpoint=self.expected_checkpoint)
            self._mtime_ns = current_mtime
        elif self.auto_reload and current_mtime is not None and current_mtime != self._mtime_ns:
            self.model.reload()
            self._mtime_ns = current_mtime
        return self.model.rank(obs, candidates, explore_scale=explore_scale)
