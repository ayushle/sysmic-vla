"""Lightweight Role-Aware 3D PointNet + Action-Chunking Policy (DP3/ACT-style) for SYSMIC 2.0.

Takes:
  - scene_pcd     : (B, N, 4) float32 [x, y, z, role] in SYSMIC `base_link` frame
                    role=1 (pick target), role=2 (place target / tray), role=0 (obstacles)
  - state_history : (B, H, 13) float32 recent H frames of 13-DOF upper-body joint positions
                    (or (B, 13) single frame, automatically tiled for convenience)

Predicts:
  - action_chunk  : (B, chunk_size, 13) float32 future 13-DOF joint position targets

Zero extra dependencies beyond PyTorch + NumPy; ~5M params; trains in minutes on RTX 5050.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pcd_utils import augment_pcd_noise


class PointCloudEncoder(nn.Module):
    """Shared PointNet encoder with both local geometry (centered) and exact global XYZ."""

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Fuse max-pool + mean-pool + exact 3D geometric summary [centroid(3), min(3), max(3), valid(1)]
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 2 + 10, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, pts: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pts: (B, K, 3) points in base_link frame
            valid_mask: (B, K) bool mask (True for real points, False for padding)
        Returns:
            token: (B, d_model)
        """
        mask_f = valid_mask.float().unsqueeze(-1)              # (B, K, 1)
        count = mask_f.sum(dim=1).clamp(min=1.0)               # (B, 1)
        has_any = valid_mask.any(dim=1, keepdim=True).float()  # (B, 1)

        centroid = (pts * mask_f).sum(dim=1) / count           # (B, 3)
        rel = (pts - centroid.unsqueeze(1)) * mask_f           # (B, K, 3)

        big = torch.full_like(pts, 1e4)
        p_min = torch.where(valid_mask.unsqueeze(-1), pts, big).min(dim=1).values * has_any
        p_max = torch.where(valid_mask.unsqueeze(-1), pts, -big).max(dim=1).values * has_any

        feat_in = torch.cat([pts * mask_f, rel], dim=-1)       # (B, K, 6)
        h = self.point_mlp(feat_in)                            # (B, K, d_model)

        h_mean = (h * mask_f).sum(dim=1) / count
        h_masked = h.masked_fill(~valid_mask.unsqueeze(-1), -1e4)
        h_max = h_masked.max(dim=1).values * has_any

        geom = torch.cat([centroid * has_any, p_min, p_max, has_any], dim=-1)  # (B, 10)
        return self.fuse(torch.cat([h_max, h_mean, geom], dim=-1))


class SysmicPCDPolicy(nn.Module):
    """Role-Aware Multi-Object PointNet + Proprioceptive History + Action-Chunking Transformer."""

    def __init__(
        self,
        state_dim: int = 13,
        action_dim: int = 13,
        history_len: int = 8,
        chunk_size: int = 30,
        n_action_steps: int = 8,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        dropout: float = 0.1,
        num_roles: int = 4,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.history_len = int(history_len)
        self.chunk_size = int(chunk_size)
        self.n_action_steps = int(n_action_steps)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.num_roles = int(num_roles)

        self.pcd_encoder = PointCloudEncoder(d_model=d_model)
        self.role_embed = nn.Embedding(self.num_roles, d_model)  # 0=obs, 1=pick1, 2=place, 3=pick2

        # Current proprioceptive state token
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # Proprioceptive trajectory/velocity history token (disambiguates approach vs retreat!)
        self.hist_proj = nn.Sequential(
            nn.Linear(history_len * state_dim + 2 * state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # Pairwise geometry token: 25-d for 4-role bimanual (or 15-d for legacy 3-role v1 ckpts)
        rel_in_dim = 25 if self.num_roles >= 4 else 15
        self.rel_proj = nn.Sequential(
            nn.Linear(rel_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self.action_queries = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, action_dim),
        )

        # Dataset normalization buffers
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

        # Inference state (action queue + state history buffer + temporal ensemble buffer)
        self._queue: list[np.ndarray] = []
        self._state_hist: deque[np.ndarray] = deque(maxlen=self.history_len)
        self._ensemble_chunks: deque[tuple[int, np.ndarray]] = deque(maxlen=self.chunk_size)
        self._step_idx: int = 0
        # Purely proprioceptive mobile-base step-back state (clears counter lip before tray drop)
        self._closed_steps: int = 0
        self._stepback_rem: int = 0
        self._stepback_done: bool = False

    def set_stats(
        self,
        state_mean: np.ndarray,
        state_std: np.ndarray,
        action_mean: np.ndarray,
        action_std: np.ndarray,
    ):
        self.state_mean.copy_(torch.as_tensor(state_mean, dtype=torch.float32))
        self.state_std.copy_(torch.as_tensor(np.maximum(state_std, 1e-4), dtype=torch.float32))
        self.action_mean.copy_(torch.as_tensor(action_mean, dtype=torch.float32))
        self.action_std.copy_(torch.as_tensor(np.maximum(action_std, 1e-4), dtype=torch.float32))

    def _encode_memory(self, scene_pcd: torch.Tensor, state_hist_norm: torch.Tensor) -> torch.Tensor:
        """Build conditioning tokens: [state_now, state_hist, pick1, (pick2), place, obs, rel].

        Runs point_mlp ONCE over all N points (4x faster than 4 masked full-cloud passes)
        while preserving exact per-role local centering, mean/max pooling, and 3D bbox stats.
        """
        B = scene_pcd.shape[0]
        pts = scene_pcd[:, :, :3]
        roles = scene_pcd[:, :, 3]

        m_obs = (roles > -0.5) & (roles < 0.5)
        m_pick1 = (roles > 0.5) & (roles < 1.5)
        m_place = (roles > 1.5) & (roles < 2.5)
        m_pick2 = roles > 2.5

        def _stats(m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            mf = m.float().unsqueeze(-1)
            cnt = mf.sum(dim=1).clamp(min=1.0)
            has_any = m.any(dim=1, keepdim=True).float()
            c = (pts * mf).sum(dim=1) / cnt
            big = torch.full_like(pts, 1e4)
            p_min = torch.where(m.unsqueeze(-1), pts, big).min(dim=1).values * has_any
            p_max = torch.where(m.unsqueeze(-1), pts, -big).max(dim=1).values * has_any
            return c * has_any, p_min, p_max, has_any

        c_obs, min_obs, max_obs, has_obs = _stats(m_obs)
        c_pick1, min_pick1, max_pick1, has_pick1 = _stats(m_pick1)
        c_place, min_place, max_place, has_place = _stats(m_place)
        c_pick2, min_pick2, max_pick2, has_pick2 = _stats(m_pick2)

        # Assign each active point its own role centroid -> single shared point_mlp pass!
        active = (m_obs | m_pick1 | m_place | (m_pick2 if self.num_roles >= 4 else m_obs)).float().unsqueeze(-1)
        c_per_pt = (
            m_obs.float().unsqueeze(-1) * c_obs.unsqueeze(1)
            + m_pick1.float().unsqueeze(-1) * c_pick1.unsqueeze(1)
            + m_place.float().unsqueeze(-1) * c_place.unsqueeze(1)
        )
        if self.num_roles >= 4:
            c_per_pt = c_per_pt + m_pick2.float().unsqueeze(-1) * c_pick2.unsqueeze(1)

        rel_pts = (pts - c_per_pt) * active
        h_all = self.pcd_encoder.point_mlp(torch.cat([pts * active, rel_pts], dim=-1))

        def _pool_role(m, c, p_min, p_max, has_any, role_idx: int) -> torch.Tensor:
            mf = m.float().unsqueeze(-1)
            cnt = mf.sum(dim=1).clamp(min=1.0)
            h_mean = (h_all * mf).sum(dim=1) / cnt
            h_max = h_all.masked_fill(~m.unsqueeze(-1), -1e4).max(dim=1).values * has_any
            geom = torch.cat([c, p_min, p_max, has_any], dim=-1)
            return self.pcd_encoder.fuse(torch.cat([h_max, h_mean, geom], dim=-1)) + self.role_embed.weight[role_idx]

        t_obs = _pool_role(m_obs, c_obs, min_obs, max_obs, has_obs, 0)
        t_pick1 = _pool_role(m_pick1, c_pick1, min_pick1, max_pick1, has_pick1, 1)
        t_place = _pool_role(m_place, c_place, min_place, max_place, has_place, 2)

        s_now = state_hist_norm[:, -1, :]
        t_state = self.state_proj(s_now)
        vel_1 = s_now - state_hist_norm[:, -2, :] if self.history_len >= 2 else torch.zeros_like(s_now)
        vel_h = s_now - state_hist_norm[:, 0, :]
        t_hist = self.hist_proj(torch.cat([state_hist_norm.reshape(B, -1), vel_1, vel_h], dim=-1))

        sz_pick1 = (max_pick1 - min_pick1) * has_pick1
        sz_place = (max_place - min_place) * has_place

        if self.num_roles >= 4:
            t_pick2 = _pool_role(m_pick2, c_pick2, min_pick2, max_pick2, has_pick2, 3)
            sz_pick2 = (max_pick2 - min_pick2) * has_pick2
            t_rel = self.rel_proj(
                torch.cat(
                    [
                        c_pick1,
                        sz_pick1,
                        c_pick2,
                        sz_pick2,
                        has_pick2,
                        c_place,
                        sz_place,
                        c_place - c_pick1,
                        (c_place - c_pick2) * has_pick2,
                    ],
                    dim=-1,
                )
            )
            return torch.stack([t_state, t_hist, t_pick1, t_pick2, t_place, t_obs, t_rel], dim=1)

        t_rel = self.rel_proj(
            torch.cat([c_pick1, sz_pick1, c_place, sz_place, c_place - c_pick1], dim=-1)
        )
        return torch.stack([t_state, t_hist, t_pick1, t_place, t_obs, t_rel], dim=1)

    def forward(self, scene_pcd: torch.Tensor, state_hist: torch.Tensor) -> torch.Tensor:
        """Predict normalized action chunk (B, chunk_size, action_dim)."""
        if state_hist.ndim == 2:
            state_hist = state_hist.unsqueeze(1).expand(-1, self.history_len, -1)
        state_hist_norm = (state_hist - self.state_mean) / self.state_std
        memory = self._encode_memory(scene_pcd, state_hist_norm)
        q = self.action_queries.expand(scene_pcd.shape[0], -1, -1)
        h = self.decoder(tgt=q, memory=memory)
        return self.out_head(h)

    def compute_loss(
        self,
        scene_pcd: torch.Tensor,
        state_hist: torch.Tensor,
        action_chunk: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Weighted Smooth-L1 loss on normalized action chunks (extra weight on lift & grippers)."""
        pred_norm = self.forward(scene_pcd, state_hist)
        tgt_norm = (action_chunk - self.action_mean) / self.action_std
        err = F.smooth_l1_loss(pred_norm, tgt_norm, beta=0.05, reduction="none")
        weights = torch.ones(self.action_dim, device=err.device, dtype=err.dtype)
        weights[0] = 1.5
        weights[11] = 1.8
        weights[12] = 1.8
        err = err * weights
        if pad_mask is not None:
            valid = (~pad_mask).float().unsqueeze(-1)
            return (err * valid).sum() / (valid.sum() * self.action_dim).clamp(min=1.0)
        return err.mean()

    def reset_queue(self):
        self._queue.clear()
        self._state_hist.clear()
        self._ensemble_chunks.clear()
        self._step_idx = 0
        self._closed_steps = 0
        self._stepback_rem = 0
        self._stepback_done = False

    def compute_base_clearance(
        self,
        scene_pcd: np.ndarray,
        action: np.ndarray,
        stepback_steps: int = 18,
        peak_reverse: float = -0.45,
    ) -> tuple[float, float]:
        """Purely proprioceptive base reverse to clear the kitchen counter before tray descent.

        Reads ONLY `scene_pcd` role=2 height (z < 0.65 => onboard carry tray) and the policy's
        own predicted gripper targets (no IK, no ground-truth object poses). Once a gripper
        has been closed for 14 steps (post-lift), smoothly reverses SYSMIC ~15 cm clear of the
        kitchen counter so held plates/bowls/objects descend into open air onto the carry tray.
        """
        roles = scene_pcd[:, 3]
        place_mask = (roles > 1.5) & (roles < 2.5)
        if not np.any(place_mask):
            return (0.0, 0.0)
        place_z = float(scene_pcd[place_mask, 2].mean())
        if place_z >= 0.65:
            # Counter-to-counter placement (plate/bowl on counter): stay docked!
            return (0.0, 0.0)

        jaw_closed = (float(action[11]) > 0.90) or (float(action[12]) > 0.90)
        if jaw_closed:
            self._closed_steps += 1
        elif not self._stepback_done:
            self._closed_steps = 0

        if (not self._stepback_done) and self._closed_steps >= 14:
            self._stepback_done = True
            self._stepback_rem = int(stepback_steps)

        if self._stepback_rem > 0:
            idx = stepback_steps - self._stepback_rem
            self._stepback_rem -= 1
            # Smooth raised-cosine velocity profile (zero jerk on grasped plate/objects!)
            phase = (idx + 0.5) / float(stepback_steps)
            vx = float(peak_reverse * 0.5 * (1.0 - np.cos(2.0 * np.pi * phase)))
            return (vx, 0.0)
        return (0.0, 0.0)

    def _update_hist(self, state: np.ndarray) -> np.ndarray:
        st = np.asarray(state, dtype=np.float32).reshape(self.state_dim)
        if not self._state_hist:
            for _ in range(self.history_len):
                self._state_hist.append(st.copy())
        else:
            self._state_hist.append(st.copy())
        return np.stack(list(self._state_hist), axis=0)  # (H, 13)

    @torch.inference_mode()
    def predict_chunk(self, scene_pcd: np.ndarray, state_hist: np.ndarray) -> np.ndarray:
        dev = self.state_mean.device
        pcd_t = torch.from_numpy(np.asarray(scene_pcd, dtype=np.float32)).unsqueeze(0).to(dev)
        st_t = torch.from_numpy(np.asarray(state_hist, dtype=np.float32)).unsqueeze(0).to(dev)
        pred_norm = self.forward(pcd_t, st_t).squeeze(0)
        return (pred_norm * self.action_std + self.action_mean).cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def select_action(
        self,
        scene_pcd: np.ndarray,
        state: np.ndarray,
        temporal_ensemble_coeff: float | None = 0.25,
    ) -> np.ndarray:
        """Closed-loop action selection with optional ACT temporal ensembling."""
        hist = self._update_hist(state)
        t = self._step_idx
        self._step_idx += 1

        if temporal_ensemble_coeff is not None and temporal_ensemble_coeff >= 0.0:
            chunk = self.predict_chunk(scene_pcd, hist)
            self._ensemble_chunks.append((t, chunk))
            # Collect all chunks that cover step t
            preds = []
            ages = []
            for start_t, ch in self._ensemble_chunks:
                offset = t - start_t
                if 0 <= offset < len(ch):
                    preds.append(ch[offset])
                    ages.append(offset)
            # Older chunks have larger offset; weight newest slightly higher or ACT exp(-k * i)
            # In ACT: weights = exp(-k * i) where i=0 is oldest, or exp(-k * offset) favors newer!
            # Using exp(-k * age) favors fresher closed-loop predictions while smoothing jitter.
            w = np.exp(-float(temporal_ensemble_coeff) * np.asarray(ages, dtype=np.float64))
            w = w / w.sum()
            action = np.sum(np.stack(preds, axis=0) * w[:, None], axis=0).astype(np.float32)
            return action

        if not self._queue:
            pred = self.predict_chunk(scene_pcd, hist)
            n_use = min(self.n_action_steps, len(pred))
            self._queue = [pred[i] for i in range(n_use)]
        return self._queue.pop(0)


class PCDTrajectoryDataset(torch.utils.data.Dataset):
    """Fast in-memory PyTorch dataset for multi-object PCD + 13-DOF trajectories with history."""

    def __init__(
        self,
        npz_paths: Path | Sequence[Path],
        chunk_size: int = 30,
        history_len: int = 8,
        episode_indices: Sequence[int] | None = None,
        augment: bool = True,
        shift_std_m: float = 0.005,
    ):
        if isinstance(npz_paths, (str, Path)):
            npz_paths = [Path(npz_paths)]
        else:
            npz_paths = [Path(p) for p in npz_paths]

        pcds_list, states_list, actions_list, starts_list, ends_list = [], [], [], [], []
        offset = 0
        for p in npz_paths:
            data = np.load(p)
            pcds_list.append(data["scene_pcds"].astype(np.float32))
            st = data["states"].astype(np.float32)
            ac = data["actions"].astype(np.float32)
            states_list.append(st)
            actions_list.append(ac)
            starts_list.append(data["ep_starts"].astype(np.int64) + offset)
            ends_list.append(data["ep_ends"].astype(np.int64) + offset)
            offset += len(st)

        max_pts = max(p.shape[1] for p in pcds_list)
        padded_pcds = []
        for p in pcds_list:
            if p.shape[1] < max_pts:
                pad = np.zeros((p.shape[0], max_pts - p.shape[1], 4), dtype=np.float32)
                pad[:, :, 3] = -1.0
                p = np.concatenate([p, pad], axis=1)
            padded_pcds.append(p)
        self.scene_pcds = np.concatenate(padded_pcds, axis=0)  # (E, N_pts, 4)
        self.states = np.concatenate(states_list, axis=0)    # (T, 13)
        self.actions = np.concatenate(actions_list, axis=0)  # (T, 13)
        self.ep_starts = np.concatenate(starts_list, axis=0) # (E,)
        self.ep_ends = np.concatenate(ends_list, axis=0)     # (E,)
        self.chunk_size = int(chunk_size)
        self.history_len = int(history_len)
        self.augment = bool(augment)
        self.shift_std_m = float(shift_std_m)

        if episode_indices is None:
            ep_ids = np.arange(len(self.ep_starts), dtype=np.int64)
        else:
            ep_ids = np.asarray(list(episode_indices), dtype=np.int64)

        self.episode_indices = ep_ids
        sample_frames = []
        sample_eps = []
        for ep_i in ep_ids:
            s, e = int(self.ep_starts[ep_i]), int(self.ep_ends[ep_i])
            sample_frames.append(np.arange(s, e, dtype=np.int64))
            sample_eps.append(np.full(e - s, ep_i, dtype=np.int64))
        self.sample_frames = np.concatenate(sample_frames, axis=0)
        self.sample_eps = np.concatenate(sample_eps, axis=0)

    @property
    def num_total_episodes(self) -> int:
        return len(self.ep_starts)

    @property
    def stats(self) -> dict[str, np.ndarray]:
        st = self.states[self.sample_frames]
        ac = self.actions[self.sample_frames]
        return {
            "state_mean": st.mean(axis=0),
            "state_std": st.std(axis=0),
            "action_mean": ac.mean(axis=0),
            "action_std": ac.std(axis=0),
        }

    def __len__(self) -> int:
        return len(self.sample_frames)

    def __getitem__(self, sample_idx: int):
        idx = int(self.sample_frames[sample_idx])
        ep_i = int(self.sample_eps[sample_idx])
        ep_start = int(self.ep_starts[ep_i])
        ep_end = int(self.ep_ends[ep_i])

        pcd = self.scene_pcds[ep_i]
        if self.augment:
            pcd = augment_pcd_noise(pcd, shift_std_m=self.shift_std_m)

        # Build left-padded proprioceptive state history (H, 13)
        hist_indices = np.clip(
            np.arange(idx - self.history_len + 1, idx + 1, dtype=np.int64),
            ep_start,
            ep_end - 1,
        )
        state_hist = self.states[hist_indices].copy()
        if self.augment:
            # Tiny joint-reading noise improves closed-loop robustness
            state_hist += np.random.normal(0.0, 0.002, size=state_hist.shape).astype(np.float32)

        # Build action chunk padded with final episode action
        avail = min(self.chunk_size, ep_end - idx)
        chunk = np.empty((self.chunk_size, self.actions.shape[1]), dtype=np.float32)
        chunk[:avail] = self.actions[idx: idx + avail]
        pad_mask = np.zeros(self.chunk_size, dtype=bool)
        if avail < self.chunk_size:
            chunk[avail:] = self.actions[ep_end - 1]
            pad_mask[avail:] = True

        return (
            torch.from_numpy(pcd),
            torch.from_numpy(state_hist),
            torch.from_numpy(chunk),
            torch.from_numpy(pad_mask),
        )


def save_pcd_checkpoint(policy: SysmicPCDPolicy, path: Path, extra_meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": policy.state_dict(),
        "config": {
            "state_dim": policy.state_dim,
            "action_dim": policy.action_dim,
            "history_len": policy.history_len,
            "chunk_size": policy.chunk_size,
            "n_action_steps": policy.n_action_steps,
            "d_model": policy.d_model,
            "n_heads": policy.n_heads,
            "n_layers": policy.n_layers,
            "num_roles": policy.num_roles,
        },
        "meta": extra_meta or {},
    }
    torch.save(payload, path)


def load_pcd_checkpoint(path: Path, device: str = "cuda") -> SysmicPCDPolicy:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ckpt["config"])
    cfg.setdefault("num_roles", 3)  # backward-compatible with v1 3-role checkpoints
    policy = SysmicPCDPolicy(**cfg)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.to(device)
    policy.eval()
    return policy


@torch.inference_mode()
def _eval_val_loss(
    policy: SysmicPCDPolicy,
    val_loader: torch.utils.data.DataLoader,
    device: str,
    amp_dtype,
    use_amp: bool,
) -> float:
    was_training = policy.training
    policy.eval()
    total = 0.0
    n = 0
    for pcd, st, act_chunk, pad_mask in val_loader:
        pcd = pcd.to(device, non_blocking=True)
        st = st.to(device, non_blocking=True)
        act_chunk = act_chunk.to(device, non_blocking=True)
        pad_mask = pad_mask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss = policy.compute_loss(pcd, st, act_chunk, pad_mask=pad_mask)
        total += float(loss.item()) * len(pcd)
        n += len(pcd)
    if was_training:
        policy.train()
    return total / max(n, 1)


def train_pcd_policy(
    dataset_npz: Path | Sequence[Path],
    output_dir: Path,
    steps: int = 16000,
    batch_size: int = 64,
    lr: float = 3e-4,
    history_len: int = 8,
    chunk_size: int = 30,
    n_action_steps: int = 8,
    d_model: int = 256,
    n_layers: int = 4,
    val_frac: float = 0.10,
    log_every: int = 1000,
    seed: int = 42,
    device: str = "cuda",
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    full_probe = PCDTrajectoryDataset(dataset_npz, chunk_size=chunk_size, history_len=history_len, augment=False)
    n_eps = full_probe.num_total_episodes
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_eps)
    n_val = max(1, int(round(n_eps * val_frac))) if (val_frac > 0 and n_eps >= 10) else 0
    val_eps = perm[:n_val].tolist()
    train_eps = perm[n_val:].tolist()

    train_ds = PCDTrajectoryDataset(
        dataset_npz,
        chunk_size=chunk_size,
        history_len=history_len,
        episode_indices=train_eps,
        augment=True,
    )
    val_ds = (
        PCDTrajectoryDataset(
            dataset_npz,
            chunk_size=chunk_size,
            history_len=history_len,
            episode_indices=val_eps,
            augment=False,
        )
        if n_val > 0
        else None
    )

    policy = SysmicPCDPolicy(
        state_dim=train_ds.states.shape[1],
        action_dim=train_ds.actions.shape[1],
        history_len=history_len,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        d_model=d_model,
        n_layers=n_layers,
    )
    policy.set_stats(**train_ds.stats)
    policy.to(device)
    policy.train()

    n_params = sum(p.numel() for p in policy.parameters())
    print(
        f"Training SysmicPCDPolicy ({n_params/1e6:.2f}M params, H={history_len}, chunk={chunk_size}) "
        f"train={len(train_eps)} eps ({len(train_ds)} frames), val={len(val_eps)} eps "
        f"for {steps} steps on {device}...",
        flush=True,
    )

    loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=min(batch_size, max(len(train_ds), 1)),
        shuffle=True,
        num_workers=2,
        pin_memory=(device == "cuda"),
        drop_last=(len(train_ds) >= batch_size),
    )
    val_loader = (
        torch.utils.data.DataLoader(
            val_ds,
            batch_size=min(128, max(len(val_ds), 1)),
            shuffle=False,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )
        if val_ds is not None
        else None
    )

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.03)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16

    data_iter = iter(loader)
    t0 = perf_counter()
    running = 0.0
    cnt = 0
    history = []
    best_val = float("inf")
    ckpt_best = output_dir / "pcd_policy.pt"
    ckpt_last = output_dir / "pcd_policy_last.pt"

    for step in range(1, steps + 1):
        try:
            pcd, st_hist, act_chunk, pad_mask = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            pcd, st_hist, act_chunk, pad_mask = next(data_iter)

        pcd = pcd.to(device, non_blocking=True)
        st_hist = st_hist.to(device, non_blocking=True)
        act_chunk = act_chunk.to(device, non_blocking=True)
        pad_mask = pad_mask.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss = policy.compute_loss(pcd, st_hist, act_chunk, pad_mask=pad_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()
        sched.step()

        running += float(loss.item())
        cnt += 1

        if step % log_every == 0 or step == 1 or step == steps:
            avg = running / max(cnt, 1)
            el = perf_counter() - t0
            val_loss = (
                _eval_val_loss(policy, val_loader, device, amp_dtype, use_amp)
                if val_loader is not None
                else avg
            )
            rec = {
                "step": step,
                "train_loss": round(avg, 5),
                "val_loss": round(val_loss, 5),
                "lr": round(float(sched.get_last_lr()[0]), 7),
                "elapsed_s": round(el, 1),
            }
            history.append(rec)
            star = ""
            if val_loss < best_val:
                best_val = val_loss
                save_pcd_checkpoint(
                    policy,
                    ckpt_best,
                    extra_meta={
                        "dataset_npz": str(dataset_npz),
                        "best_step": step,
                        "best_val_loss": round(val_loss, 5),
                        "train_eps": len(train_eps),
                        "val_eps": len(val_eps),
                    },
                )
                star = " *BEST*"
            print(
                f"[step {step:5d}/{steps}] train={avg:.5f} val={val_loss:.5f} "
                f"lr={rec['lr']:.2e} {step/max(el,1e-6):.1f} step/s ({el:.1f}s){star}",
                flush=True,
            )
            running = 0.0
            cnt = 0

    save_pcd_checkpoint(
        policy,
        ckpt_last,
        extra_meta={
            "dataset_npz": str(dataset_npz),
            "steps": steps,
            "final_train_loss": history[-1]["train_loss"],
            "final_val_loss": history[-1]["val_loss"],
        },
    )
    (output_dir / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"Saved best SYSMIC PCD policy (val={best_val:.5f}) -> {ckpt_best}", flush=True)
    return ckpt_best


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Train SYSMIC 2.0 3D Multi-Object PCD Policy")
    ap.add_argument("--dataset", type=Path, nargs="+", required=True, help="Path(s) to collected .npz PCD dataset(s)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--history-len", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=30)
    ap.add_argument("--n-action-steps", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    train_pcd_policy(
        dataset_npz=args.dataset,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        history_len=args.history_len,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        d_model=args.d_model,
        n_layers=args.n_layers,
        val_frac=args.val_frac,
        log_every=args.log_every,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
