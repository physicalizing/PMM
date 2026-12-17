"""Generator G: a motion-space diffusion model, autoregressive with a pinned clean history prefix.

  model = Generator(njoints=25, K=10, F=45)
  sched = ddpm_schedule(4)
  out = ddpm_forward(model, data, cond, K=10, sched=sched)              # training: x0 prediction + target
  losses = generator_losses(out, cond, skel, K=10)
  x = ddpm_sample(model, cond, K=10, T=55, sched=sched)                 # (B,25,6,55), prefix = history

Recipe: a transformer over [time, path, heading, history, window] tokens, the history prefix pinned in x_t with an
is_clean token; losses mse + vel + geo3d + foot contact (weight g_contact_w, 0 in the paper model) + seam (window 5,
0.5 / 0.5 / 0.25, also on FK positions).

Head: DDPM with 4 training steps, squaredcos_cap_v2 betas, prediction_type 'sample' (the
network outputs the clean window x0, which feeds the loss stack directly), fixed_small posterior variance; sampling is the
4-step ancestral chain with the prefix re-pinned after every step. fm_forward / fm_sample (rectified flow, v
prediction) are an unused alternative head: in pose space it makes the root jitter.

Layout: motion (B, J+1, 6, T), time last. Rows 0..J-1 = 6D local rotations (first two matrix rows, root =
world rotation), row J = normalised root position padded to 6. An older layout also carried a row J+1 = foot contact
padded to 6 (zeroed in the past); nothing read it, so it was dropped.
`motion_rows` reads which layout a checkpoint has from its weights.
Loss normalisation: a masked l2 with a (B,1,1,T) mask: summed over joints and features, mean over B, T.
"""

import numpy as np
import torch
import torch.nn as nn

from pmm.generator import transforms

FEAT = 6  # per-row feature width


def motion_rows(state):
    """G state dict -> rows of its motion layout (Generator njoints): J + 1, or J + 2 with the contact row"""
    return state['past_in.weight'].shape[1] // FEAT


# ---- network
class PositionalEncoding(nn.Module):
    def __init__(self, d, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pos = torch.arange(max_len, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe[:, None])  # (L,1,d)

    def forward(self, x):
        return self.dropout(x + self.pe[: x.shape[0]])


class Generator(nn.Module):
    """Sequence [time, traj_trans (F), traj_pose (F),
    past (K), future (T)] through a post-norm TransformerEncoder; outputs the last T tokens through an MLP head"""

    def __init__(self, njoints, K, F, latent=256, ff=1024, layers=4, heads=4, dropout=0.2):
        super().__init__()
        self.njoints, self.K, self.F = njoints, K, F
        n_in = njoints * FEAT
        self.pos = PositionalEncoding(latent, dropout)
        self.time_embed = nn.Sequential(nn.Linear(latent, latent), nn.SiLU(), nn.Linear(latent, latent))
        self.future_in = nn.Linear(n_in, latent)
        self.past_in = nn.Linear(n_in, latent)
        self.traj_trans_in = nn.Linear(2, latent)
        self.traj_pose_in = nn.Linear(6, latent)
        layer = nn.TransformerEncoderLayer(latent, heads, ff, dropout, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(
            nn.Linear(latent, 2 * latent), nn.SiLU(), nn.Linear(2 * latent, latent), nn.SiLU(), nn.Linear(latent, n_in)
        )
        # zero-initialised, so is_clean = 0 is exactly the model without it
        self.clean_token = nn.Parameter(torch.zeros(latent))

    def forward(self, x, t_idx, past, traj_pose, traj_trans, is_clean):
        """x (B,J,6,T), t_idx (B,) long, past (B,J,6,K), traj_pose (B,6,F), traj_trans (B,2,F), is_clean (B,T)
        -> (B,J,6,T)"""
        B, J, Fe, T = x.shape
        seq = lambda m: m.permute(3, 0, 1, 2).reshape(m.shape[-1], B, J * Fe)  # noqa: E731
        time = self.time_embed(self.pos.pe[t_idx]).permute(1, 0, 2)  # (1,B,L)
        fut = self.future_in(seq(x)) + is_clean.t()[..., None] * self.clean_token
        tokens = torch.cat(
            [
                time,
                self.traj_trans_in(traj_trans.permute(2, 0, 1)),
                self.traj_pose_in(traj_pose.permute(2, 0, 1)),
                self.past_in(seq(past)),
                fut,
            ],
            0,
        )
        h = self.encoder(self.pos(tokens))[-T:]
        return self.out(h).reshape(T, B, J, Fe).permute(1, 2, 3, 0)


# ---- DDPM-4, x0 prediction (default head)
def ddpm_schedule(n=4, device='cpu'):
    """diffusers DDPMScheduler squaredcos_cap_v2 -> dict(n, alphas_cumprod, coef1, coef2, sigma)"""
    abar = lambda t: np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2  # noqa: E731
    betas = np.array([min(1 - abar((i + 1) / n) / abar(i / n), 0.999) for i in range(n)])
    ac = np.cumprod(1 - betas)
    ac_prev = np.concatenate([[1.0], ac[:-1]])
    var = np.maximum(betas * (1 - ac_prev) / (1 - ac), 1e-20)  # fixed_small, clamped like posterior_coefficients
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    return dict(
        n=n,
        alphas_cumprod=t(ac),
        coef1=t(np.sqrt(ac_prev) * betas / (1 - ac)),
        coef2=t(np.sqrt(1 - betas) * (1 - ac_prev) / (1 - ac)),
        sigma=t(np.sqrt(var)),
    )


def ddpm_forward(model, x0, cond, K, sched, noise=None, t_idx=None):
    """x0 (B,J,6,T) clean window, cond model-layout dict -> dict(pred = x0_hat, gt = x0, x_t, t_idx)"""
    B = x0.shape[0]
    if noise is None:
        noise = torch.randn_like(x0)
    if t_idx is None:
        t_idx = torch.randint(0, sched['n'], (B,), device=x0.device)
    a = sched['alphas_cumprod'][t_idx].view(B, 1, 1, 1)
    x_t = a.sqrt() * x0 + (1 - a).sqrt() * noise
    x_t = torch.cat([cond['past_motion'], x_t[..., K:]], -1)  # continuity: clean prefix pinned
    is_clean = torch.zeros(B, x0.shape[-1], device=x0.device)
    is_clean[:, :K] = 1
    pred = model(x_t, t_idx, cond['past_motion'], cond['traj_pose'], cond['traj_trans'], is_clean)
    return dict(pred=pred, gt=x0, x_t=x_t, t_idx=t_idx)


@torch.no_grad()
def ddpm_sample(model, cond, K, T, sched, generator=None, x_init=None, noises=None):
    """ancestral chain t = n-1 .. 0 (DDPMScheduler.step, prediction_type sample, fixed_small), prefix re-pinned after
    every step -> (B,J,6,T). noises: optional list of n tensors (B,J,6,T) = the initial noise, then the ancestral noise
    of steps n-1 .. 1 (closed-loop replanning reuses them, time-aligned, so consecutive plans keep one gait)"""
    past = cond['past_motion']
    B, J, Fe, _ = past.shape
    draws = iter(noises) if noises is not None else None
    randn = lambda: (  # noqa: E731
        next(draws) if draws is not None else torch.randn((B, J, Fe, T), generator=generator, device=past.device)
    )
    x = randn() if x_init is None else x_init.clone()
    is_clean = torch.zeros(B, T, device=past.device)
    is_clean[:, :K] = 1
    x[..., :K] = past
    for t in reversed(range(sched['n'])):
        idx = torch.full((B,), t, dtype=torch.long, device=past.device)
        x0 = model(x, idx, past, cond['traj_pose'], cond['traj_trans'], is_clean)
        x = sched['coef1'][t] * x0 + sched['coef2'][t] * x
        if t > 0:
            x = x + sched['sigma'][t] * randn()
        x[..., :K] = past
    return x


def ddpm_sample_last_grad(model, cond, K, T, sched):
    """ddpm_sample with the gradient through the last denoising step only (train_loco g_obj2_input 'sample'): steps
    n-1 .. 1 without gradient in eval mode, step 0 with gradient in the model's current mode -> (B,J,6,T)"""
    past = cond['past_motion']
    B, J, Fe, _ = past.shape
    is_clean = torch.zeros(B, T, device=past.device)
    is_clean[:, :K] = 1
    run = lambda x, t: model(x, torch.full((B,), t, dtype=torch.long, device=past.device), past, cond['traj_pose'],  # noqa: E731
                             cond['traj_trans'], is_clean)  # fmt: skip
    was_training = model.training
    model.eval()
    with torch.no_grad():
        x = torch.randn((B, J, Fe, T), device=past.device)
        x[..., :K] = past
        for t in reversed(range(1, sched['n'])):
            x = sched['coef1'][t] * run(x, t) + sched['coef2'][t] * x + sched['sigma'][t] * torch.randn_like(x)
            x[..., :K] = past
    model.train(was_training)
    x = sched['coef1'][0] * run(x, 0) + sched['coef2'][0] * x
    return torch.cat([past, x[..., K:]], -1)


# ---- rectified flow (unused, see the module docstring)
def fm_forward(model, x1, cond, K, time_bins, noise=None, t_idx=None):
    """Unused head. x1 (B,J,6,T) clean window, cond model-layout dict -> dict(pred = x1_hat, gt = x1, x_t, ...)"""
    B = x1.shape[0]
    if noise is None:
        noise = torch.randn_like(x1)
    if t_idx is None:
        t_idx = torch.randint(0, time_bins, (B,), device=x1.device)
    t = ((t_idx.float() + 0.5) / time_bins).view(B, 1, 1, 1)
    x_t = (1 - t) * noise + t * x1
    x_t = torch.cat([cond['past_motion'], x_t[..., K:]], -1)  # continuity: clean prefix pinned
    is_clean = torch.zeros(B, x1.shape[-1], device=x1.device)
    is_clean[:, :K] = 1
    v = model(x_t, t_idx, cond['past_motion'], cond['traj_pose'], cond['traj_trans'], is_clean)
    return dict(pred=x_t + (1 - t) * v, gt=x1, x_t=x_t, t_idx=t_idx, v_pred=v, v_target=x1 - noise, t=t)


@torch.no_grad()
def fm_sample(model, cond, K, T, steps, time_bins, generator=None, x_init=None):
    """Euler ODE from noise (t=0) to data (t=1), prefix re-pinned after every update -> (B,J,6,T)"""
    past = cond['past_motion']
    B, J, Fe, _ = past.shape
    x = torch.randn((B, J, Fe, T), generator=generator, device=past.device) if x_init is None else x_init.clone()
    is_clean = torch.zeros(B, T, device=past.device)
    is_clean[:, :K] = 1
    x[..., :K] = past
    for k in range(steps):
        idx = torch.full((B,), min(int(k / steps * time_bins), time_bins - 1), dtype=torch.long, device=past.device)
        x = x + model(x, idx, past, cond['traj_pose'], cond['traj_trans'], is_clean) / steps
        x[..., :K] = past
    return x


# ---- losses
def _masked(a, b):
    """masked l2 with a full (B,1,1,T) mask: sum over every dim but B and T, mean over B and T"""
    return ((a - b) ** 2).sum() / (a.shape[0] * a.shape[-1])


def fk_window(x, skel, root_mean, root_std):
    """(B,J+1[+1],6,T) -> (B,T,J,3) m: FK of the rotation rows with the de-normalised root row"""
    r, J = x.permute(0, 3, 1, 2), len(skel['parents'])
    root = r[:, :, J, :3] * root_std + root_mean
    return transforms.neural_FK(r[:, :, :J], skel['offsets'], root, skel['parents'])


def generator_losses(out, cond, skel, K, contact_w=100.0, seam=(5, 0.5, 0.5, 0.25)):
    """ddpm_forward / fm_forward dict -> dict of loss terms and their sum 'loss' (pose, velocity, FK, contact and seam terms)"""
    pred, gt = out['pred'], out['gt']
    pf, gf = pred[..., K:], gt[..., K:]
    L = {}
    L['loss_data'] = _masked(gf, pf)
    vel = lambda x: x[..., 1:] - x[..., :-1]  # noqa: E731
    mo = len(skel['parents']) + 1  # rotation and root rows: a contact row (older checkpoints) has no velocity term
    L['loss_data_vel'] = 5 * _masked(vel(gf)[:, :mo], vel(pf)[:, :mo])
    rm, rs = skel['root_mean'], skel['root_std']
    gx, px = fk_window(gf, skel, rm, rs), fk_window(pf, skel, rm, rs)  # (B,F,J,3)
    xyz = lambda p: p.permute(0, 2, 3, 1)  # noqa: E731  (B,J,3,F)
    L['loss_geo_xyz'] = 0.5 * _masked(xyz(gx), xyz(px))
    L['loss_geo_xyz_vel'] = 5 * _masked(vel(xyz(gx)), vel(xyz(px)))
    toes = skel['toes']
    g_toe, p_toe = xyz(gx)[:, toes], xyz(px)[:, toes]  # (B,2,3,F)
    still = (vel(g_toe).norm(dim=2, keepdim=True) <= 0.01).expand(-1, -1, 3, -1)  # m per 30 fps frame
    L['loss_foot_contact'] = contact_w * _masked(torch.where(still, vel(p_toe), 0.0), torch.zeros_like(vel(p_toe)))

    W, w_pos, w_vel, w_acc = seam
    seq_pred = torch.cat([gt[..., :K], pf], -1)
    L.update(_seam(seq_pred, gt, K, W, w_pos, w_vel, w_acc, drop_last=gt.shape[1] > mo, prefix='loss_seam'))
    lo = K - 2
    sx_pred = fk_window(torch.cat([gt[..., lo:K], pf[..., :W]], -1), skel, rm, rs).permute(0, 2, 3, 1)
    sx_gt = fk_window(gt[..., lo : K + W], skel, rm, rs).permute(0, 2, 3, 1)
    L.update(_seam(sx_pred, sx_gt, 2, W, w_pos, w_vel, w_acc, drop_last=False, prefix='loss_seam_xyz'))
    L['loss'] = sum(L.values())
    return L


def _seam(seq_pred, seq_gt, k, W, w_pos, w_vel, w_acc, drop_last, prefix):
    """seam terms on (B,R,C,T) with the seam frame at index k: pos over [k,k+W), vel and acc across it"""
    mse = lambda a, b: ((a - b) ** 2).sum(dim=(1, 2)).mean()  # noqa: E731
    d = lambda x: x[..., 1:] - x[..., :-1]  # noqa: E731
    p, g = (seq_pred[:, :-1], seq_gt[:, :-1]) if drop_last else (seq_pred, seq_gt)
    out = {f'{prefix}_pos': w_pos * mse(seq_pred[..., k : k + W], seq_gt[..., k : k + W])}
    out[f'{prefix}_vel'] = w_vel * mse(d(p)[..., k - 1 : k - 1 + W], d(g)[..., k - 1 : k - 1 + W])
    out[f'{prefix}_acc'] = w_acc * mse(d(d(p))[..., k - 1 : k + W - 2], d(d(g))[..., k - 1 : k + W - 2])
    return out
