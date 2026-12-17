"""Per-environment ring buffer of simulator transitions (Geno state size 151).

Each slot holds (s_t, a_t, s_{t+1}, xi, frame_t, episode id). s_{t+1} is the
pre-reset successor, so the terminal transition of an episode is kept. A k-step
window is valid when all its slots share one episode id.

a_t is the absolute setpoint action the simulator applied (Task.setpoint_action), which is what the world model
learns from. With residual policy actions (TaskCfg.action == "res") the policy output differs and is kept as
well (policy_actions=True, +N*L*69 floats): the observation history and the action-rate reward use it.
"""

from __future__ import annotations

import torch

from pmm.physics.task import NA, NJ, SDIM, flat_to_state


class ReplayBuffer:
    def __init__(self, num_envs, capacity, xi_dim, device, policy_actions=False):
        self.n, self.L, self.device = num_envs, capacity, device
        self.s = torch.zeros(capacity, num_envs, SDIM, device=device)
        self.s1 = torch.zeros(capacity, num_envs, SDIM, device=device)
        self.a = torch.zeros(capacity, num_envs, NJ, device=device)
        self.a_pi = torch.zeros(capacity, num_envs, NA, device=device) if policy_actions else None  # policy outputs
        self.xi = torch.zeros(capacity, num_envs, xi_dim, device=device)
        self.frame = torch.zeros(capacity, num_envs, dtype=torch.long, device=device)
        self.ep = torch.full((capacity, num_envs), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, s, a, s1, xi, frame, ep, a_pi=None):
        p = self.ptr
        self.s[p], self.a[p], self.s1[p] = s, a, s1
        if self.a_pi is not None:
            self.a_pi[p] = a_pi
        self.xi[p], self.frame[p], self.ep[p] = xi, frame, ep
        self.ptr = (p + 1) % self.L
        self.size = min(self.size + 1, self.L)

    def _age_index(self, age):
        """Ring index of the slot `age` steps before the newest one (age 0 = newest)."""
        return (self.ptr - 1 - age) % self.L

    def sample_windows(self, batch, k):
        """Returns s0 (B,151), actions (B,k,69), targets (B,k,151), xi (B,dim), mask (B,)."""
        assert self.size >= k
        env = torch.randint(0, self.n, (batch,), device=self.device)
        # Start age so the window [age, age-k+1] (oldest to newest) is in the buffer.
        age0 = torch.randint(k - 1, self.size, (batch,), device=self.device)
        ages = age0[:, None] - torch.arange(k, device=self.device)  # oldest first
        idx = self._age_index(ages)
        e = env[:, None].expand(-1, k)
        ep = self.ep[idx, e]
        mask = (ep == ep[:, :1]).all(-1) & (ep[:, 0] >= 0)
        return self.s[idx[:, 0], env], self.a[idx, e], self.s1[idx, e], self.xi[idx[:, 0], env], mask

    def sample_starts(self, batch, history, task, with_ok=False, env_hi=None):
        """Start states for imagination with their noise-free observation history (envs below env_hi only).

        with_ok=True also returns (B,) bool: the start slot holds a real transition (episode id >= 0; diverged
        worlds are stored with id -1)."""
        env = torch.randint(0, env_hi or self.n, (batch,), device=self.device)
        age = torch.randint(0, self.size, (batch,), device=self.device)
        out = self.starts_at(env, age, history, task)
        return out if with_ok else out[:-1]

    def starts_at(self, env, age, history, task):
        """(B,) env, (B,) age -> s0 (B,151), xi, frame, obs history (B,history,213), previous action, (B,) start ok"""
        t = self._age_index(age)
        s0, xi, frame, ep0 = self.s[t, env], self.xi[t, env], self.frame[t, env], self.ep[t, env]
        # History slots j = 0..history-1 are ages age+history-1-j .. age.
        back = torch.arange(history - 1, -1, -1, device=self.device)
        ages = (age[:, None] + back).clamp(max=self.size - 1)
        idx = self._age_index(ages)
        e = env[:, None].expand(-1, history)
        same = (self.ep[idx, e] == ep0[:, None]) & ((age[:, None] + back) < self.size)
        # Slots before the episode start repeat its first observation.
        first = same.float().argmax(-1)
        idx = torch.where(same, idx, idx.gather(1, first[:, None]).expand(-1, history))
        s_h = self.s[idx, e]
        prev_idx = (idx - 1) % self.L
        prev_ok = (self.ep[prev_idx, e] == ep0[:, None]) & (idx != self._age_index(torch.full_like(idx, self.size - 1)))
        acts = self.a if self.a_pi is None else self.a_pi  # the policy's own previous outputs
        a_prev = torch.where(prev_ok[..., None], acts[prev_idx, e], torch.zeros_like(acts[prev_idx, e]))
        obs_hist = task.obs_clean(flat_to_state(s_h), a_prev)
        return s0, xi, frame, obs_hist, a_prev[:, -1], ep0 >= 0

    def states_at(self, env, ages):
        """(B,) env, (B,n) ages -> states (B,n,151), episode ids (B,n), frames (B,n); ages beyond the buffer -> ep -2"""
        ok = ages < self.size
        idx = self._age_index(ages.clamp(max=self.size - 1))
        e = env[:, None].expand_as(ages)
        ep = torch.where(ok, self.ep[idx, e], torch.full_like(ages, -2))
        return self.s[idx, e], ep, self.frame[idx, e]
