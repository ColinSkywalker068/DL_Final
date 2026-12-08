"""Synthetic numerical checks for the V2.1 relational criterion (docs/v2.1_proposal.md, section 11).

Usage: python scripts/verify_v2_1_geometry.py   (NumPy and PyTorch, CPU)
"""
import math
import numpy as np
import torch
from torch.nn.utils import parametrizations

torch.manual_seed(0)
rng = np.random.default_rng(0)
torch.set_default_dtype(torch.float64)

# ---------------------------------------------------------------- synthetic world
# latent (d=8, mixed by random orthogonal Q):
#   2 persistent dims p_R, 2 rotating dims q_t, 2 unpredictable temporal dims eps_{R,t}, 2 empty
#   + augmentation noise in all 8 dims (independent per encoding)
d, L, h = 8, 40, 4
sp, sq, se, sa = 1.5, 1.0, 0.6, 0.3
omega = 2 * math.pi * 3 / L          # full periods over the cyclic time axis
Q = np.linalg.qr(rng.standard_normal((d, d)))[0]

def clip_means(G):
    p = rng.standard_normal((G, 2)) * sp
    phi = rng.uniform(0, 2 * math.pi, G)
    eps = rng.standard_normal((G, L, 2)) * se
    return p, phi, eps

def encode(p, phi, eps, t):
    G = len(p)
    ang = omega * t + phi
    q = sq * np.stack([np.cos(ang), np.sin(ang)], 1)
    e = eps[np.arange(G), t % L]
    m = np.concatenate([p, q, e, np.zeros((G, 2))], 1) @ Q.T
    return m + rng.standard_normal((G, d)) * sa      # fresh augmentation each encoding

# population ground truth
trCP = 2 * sp**2 + 2 * se**2 / L
trCD = sq**2 + 2 * se**2 * (L - 1) / L
trCA = d * sa**2
b = omega * h
Mh_local = np.zeros((d, d))
Mh_local[2:4, 2:4] = sq**2 / 2 * np.array([[math.cos(b), math.sin(b)], [-math.sin(b), math.cos(b)]])
Mh_local[4:6, 4:6] = -se**2 / L * np.eye(2)
Mh = Q @ Mh_local @ Q.T
U_, s_, Vt_ = np.linalg.svd(Mh)
B_polar = U_ @ Vt_
nuc = s_.sum()

# ---------------------------------------------------------------- 1. training estimators are unbiased
def batch_stats(G, B):
    p, phi, eps = clip_means(G)
    t = rng.integers(0, L, G); s = rng.integers(0, L, G)
    a, bb, c = encode(p, phi, eps, t), encode(p, phi, eps, t), encode(p, phi, eps, s)
    y, yp = encode(p, phi, eps, t + h), encode(p, phi, eps, s + h)
    ac, bc, cc = a - a.mean(0), bb - bb.mean(0), c - c.mean(0)
    s_view = (ac * bc).sum() / (G - 1)
    s_traj = (ac * cc).sum() / (G - 1)
    s_fut = 0.5 * ((a - c) * ((y - yp) @ B.T)).sum(1).mean()     # B maps target -> source frame
    return s_view, s_traj, s_fut

for name, B, truth_fut in [("identity", np.eye(d), np.trace(Mh)), ("polar", B_polar, nuc)]:
    S = np.array([batch_stats(128, B) for _ in range(4000)])
    m, se_ = S.mean(0), S.std(0) / math.sqrt(len(S))
    print(f"[1] reader={name:8s} view {m[0]:.4f}+-{se_[0]:.4f} (truth {trCP + trCD:.4f})  "
          f"traj {m[1]:.4f}+-{se_[1]:.4f} (truth {trCP:.4f})  fut {m[2]:.4f}+-{se_[2]:.4f} (truth {truth_fut:.4f})")

# ---------------------------------------------------------------- 2. evaluation P/D/A trace estimators
R = []
for _ in range(4000):
    G = 64
    p, phi, eps = clip_means(G)
    t = rng.integers(0, L, G); s = rng.integers(0, L, G)
    a, bb = encode(p, phi, eps, t), encode(p, phi, eps, t)
    c, e = encode(p, phi, eps, s), encode(p, phi, eps, s)
    A = 0.25 * (((a - bb) ** 2).sum(1) + ((c - e) ** 2).sum(1)).mean()
    D = 0.5 * ((a - c) * (bb - e)).sum(1).mean()
    U, V = (a + bb) / 2, (c + e) / 2
    P = ((U - U.mean(0)) * (V - V.mean(0))).sum() / (G - 1)
    R.append((P, D, A))
R = np.array(R)
print(f"[2] eval P {R[:,0].mean():.4f} (truth {trCP:.4f})  D {R[:,1].mean():.4f} (truth {trCD:.4f})  "
      f"A {R[:,2].mean():.4f} (truth {trCA:.4f})")

# ---------------------------------------------------------------- 3. view term = invariance + whitening (VICReg-like special case)
a = rng.standard_normal((500, d)); bview = a + 0.3 * rng.standard_normal((500, d))
ac, bc = a - a.mean(0), bview - bview.mean(0)
N = len(a)
Ca, Cb = ac.T @ ac / (N - 1), bc.T @ bc / (N - 1)
C = (Ca + Cb) / 2
lhs = (C**2).sum() - 2 * (ac * bc).sum() / (N - 1)
rhs = ((C - np.eye(d))**2).sum() - d + ((ac - bc)**2).sum() / (N - 1)
print(f"[3] ||C||^2 - 2 tr Cov(a,b) = {lhs:.10f};  ||C-I||^2 - d + E||D||^2 = {rhs:.10f}")

# ---------------------------------------------------------------- 4. symmetric families: optimum covariance = top-d eigenvalues of K
n, k = 10, 4
X = torch.randn(n, n); K = (X + X.T) / 4
lam = torch.linalg.eigvalsh(K).flip(0)
F = (0.1 * torch.randn(n, k)).requires_grad_()
opt = torch.optim.LBFGS([F], max_iter=5000, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
def closure():
    opt.zero_grad()
    Cf = F.T @ F
    loss = (Cf**2).sum() - 2 * torch.trace(F.T @ K @ F)
    loss.backward(); return loss
for _ in range(5):
    opt.step(closure)
eigC = torch.linalg.eigvalsh(F.T @ F).flip(0)
pos = lam.clamp_min(0)[:k]
print(f"[4] eig(C) {np.round(eigC.detach().numpy(), 5)}  top-{k} positive eig(K) {np.round(pos.numpy(), 5)}  "
      f"min {closure().item():.6f} vs -sum lam^2 {-(pos**2).sum().item():.6f}")

# scalar intuition: v^2 - 2 rho v  ->  v = rho
rho = 0.37; v = np.linspace(0, 1, 100001); print(f"[4b] argmin_v v^2-2*rho*v = {v[np.argmin(v**2 - 2*rho*v)]:.4f} (rho={rho})")

# ---------------------------------------------------------------- 5. orthogonal reader by gradient ascent reaches the nuclear norm
def ascend(M, init):
    lin = torch.nn.Linear(M.shape[0], M.shape[0], bias=False)
    with torch.no_grad():
        lin.weight.copy_(init)
    parametrizations.orthogonal(lin)
    opt = torch.optim.Adam(lin.parameters(), lr=0.02)
    for _ in range(3000):
        opt.zero_grad(); (-(M * lin.weight).sum()).backward(); opt.step()
    W = lin.weight.detach()
    return (M * W).sum().item(), torch.linalg.det(W).item(), (W.T @ W - torch.eye(M.shape[0])).abs().max().item()

for trial in range(3):
    M = torch.randn(8, 8)
    sv = torch.linalg.svdvals(M)
    detsign = torch.sign(torch.linalg.det(M)).item()
    so_max = sv.sum().item() - (0 if detsign > 0 else 2 * sv[-1].item())
    val, det, orth = ascend(M, torch.eye(8))
    print(f"[5] trial {trial}: ascent {val:.5f}  nuclear {sv.sum():.5f}  SO(d) max {so_max:.5f}  det(M) sign {detsign:+.0f}  "
          f"orth err {orth:.1e}")
# synthetic rotation: identity reader vs learned rotation
val, _, _ = ascend(torch.tensor(Mh), torch.eye(d))
print(f"[5b] synthetic lag-{h}: identity reward {np.trace(Mh):.4f}, learned-rotation reward {val:.4f}, nuclear {nuc:.4f}")

# ---------------------------------------------------------------- 6. why a persistent reader, not a per-batch optimum: noise bias
G, dd = 128, 64
noise = []
for _ in range(200):
    u, v, y, yp = (torch.randn(G, dd) for _ in range(4))
    Mhat = (u - v).T @ (y - yp) / (2 * G)          # no true relation at all
    noise.append(torch.linalg.svdvals(Mhat).sum().item())
print(f"[6] pure noise, G={G}, d={dd}: per-batch nuclear norm {np.mean(noise):.2f} vs tr C = {dd} "
      f"({100*np.mean(noise)/dd:.0f}% of a perfect relation)")

# ---------------------------------------------------------------- 7. the reference loss runs, gradients finite, readers stay orthogonal
H = (4, 8, 16)
readers = torch.nn.ModuleList(torch.nn.Linear(64, 64, bias=False) for _ in H)
for r in readers:
    with torch.no_grad():
        r.weight.copy_(torch.eye(64))
    parametrizations.orthogonal(r)

def relational_geometry(a, b, c, y, yp, h_idx, readers, w=(1/3, 1/3, 1/3)):
    a, b, c, y, yp = (z.double() for z in (a, b, c, y, yp))
    G, d = a.shape
    Z = torch.cat([a, b, c, y, yp])
    Zc = Z - Z.mean(0)
    C = Zc.T @ Zc / (len(Z) - 1)
    ac, bc, cc = a - a.mean(0), b - b.mean(0), c - c.mean(0)
    s_view = (ac * bc).sum() / (G - 1)
    s_traj = (ac * cc).sum() / (G - 1)
    W = torch.stack([r.weight for r in readers])[h_idx]
    aligned = (W @ (y - yp).unsqueeze(-1)).squeeze(-1)
    s_fut = 0.5 * ((a - c) * aligned).sum(1).mean()
    reward = w[0] * s_view + w[1] * s_traj + w[2] * s_fut
    return (C.square().sum() - 2 * reward) / d

G = 128
lat = [torch.randn(G, 64, requires_grad=True) for _ in range(5)]
h_idx = torch.arange(G) % 3
loss = relational_geometry(*lat, h_idx, readers)
loss.backward()
ok = all(torch.isfinite(z.grad).all() for z in lat) and all(
    torch.isfinite(p.grad).all() for p in readers.parameters())
print(f"[7] loss {loss.item():.4f}, all gradients finite: {ok}")

# ---------------------------------------------------------------- 8. reader-free lag curve (mean squared canonical correlation)
def lag_curve(du, dy, rtol=1e-6):
    def whiten(X):
        C = X.T @ X / len(X)
        lam, Qm = torch.linalg.eigh(C)
        keep = lam > rtol * lam.max()
        return X @ Qm[:, keep] / lam[keep].sqrt()
    K = whiten(du).T @ whiten(dy) / len(du)
    return (torch.linalg.svdvals(K) ** 2).sum().item() / du.shape[1]

n, dd = 1536, 16
du = torch.randn(n, dd)
Rot = torch.linalg.qr(torch.randn(dd, dd))[0]
print(f"[8] tau: rotated copy {lag_curve(du, du @ Rot.T):.3f} (expect 1), "
      f"rotated+equal noise {lag_curve(du, du @ Rot.T + torch.randn(n, dd)):.3f} (expect 0.5), "
      f"independent {lag_curve(du, torch.randn(n, dd)):.4f} (finite-sample null ~ {dd / n:.4f})")
