"""Running example of the SAVE paper (Table I and Fig. 2): a 3x3 target patch with classes Road, Grass, Tree.

Stand-alone script released with the Supplementary Material. It implements the equations of Section III
(Stages I-III, steps 1-10) directly on the synthetic inputs listed below, prints the intermediate quantities
of each step (--json writes all of them, including graph weights and the sampled iteration trace, to a file),
and asserts that the values printed in the paper (Table I and the numbers quoted in the text) are reproduced.
No real data are used. Requirements: Python >= 3.9, numpy, scipy, scikit-learn
(tested with Python 3.10.20, numpy 1.26.4, scipy 1.15.2, scikit-learn 1.2.1).

    python toy_example.py                    # compute, print, and check against the paper
    python toy_example.py --json out.json    # also write all intermediate quantities to a JSON file

During the preparation of the paper, steps 2-7 and the normalized Stage-II log-posterior of this transcription
were additionally cross-checked against the implementation used for all experiments (agreement < 1e-5).
Stage III uses two-dimensional features in place of DINOv2 tokens.
"""
import argparse
import json

import numpy as np
from scipy.special import logsumexp, softmax

# ----------------------------------------------------------------------------- inputs
CLASSES = ['Road', 'Grass', 'Tree']
K = 3
SHAPE = (3, 3)                       # target grid, pixels j=1..9 row-major
Y_TRUE = np.array([0, 0, 1, 0, 2, 1, 2, 2, 1])  # used only to label corrections/harms in the text
# host (specialist) probabilities; Z^B = log P^B
P_HOST = np.array([
    [0.95, 0.03, 0.02],
    [0.80, 0.12, 0.08],
    [0.08, 0.82, 0.10],
    [0.40, 0.48, 0.12],
    [0.05, 0.55, 0.40],
    [0.06, 0.86, 0.08],
    [0.03, 0.07, 0.90],
    [0.04, 0.16, 0.80],
    [0.05, 0.70, 0.25],
])
# native target spectra (4 bands: blue, green, red, NIR) for the graph
SPEC = np.array([
    [0.20, 0.22, 0.24, 0.28],
    [0.21, 0.23, 0.25, 0.29],
    [0.05, 0.12, 0.06, 0.45],
    [0.19, 0.21, 0.24, 0.30],
    [0.04, 0.09, 0.05, 0.40],
    [0.05, 0.13, 0.06, 0.46],
    [0.04, 0.08, 0.05, 0.38],
    [0.04, 0.08, 0.05, 0.37],
    [0.05, 0.12, 0.07, 0.44],
])
# spectral foundation-model features (D=2): 3 labeled source pixels per class, 6 target pixels
ZS = np.array([
    [0.0, 2.0], [0.2, 2.2], [-0.2, 1.8],      # Road
    [2.0, 0.0], [2.2, 0.2], [1.8, -0.2],      # Grass
    [2.6, 1.0], [2.8, 1.2], [2.4, 0.8],       # Tree
])
YS = np.repeat(np.arange(K), 3)
ZT = np.array([
    [0.9, 2.5],
    [0.7, 2.6],
    [2.9, 0.5],
    [0.9, 2.3],
    [2.9, 0.8],
    [3.0, 0.6],
    [3.2, 1.9],
    [3.0, 1.7],
    [3.2, 1.5],
])
# visible-context features (stand-in for DINOv2 tokens, 2-D)
FS = np.array([
    [1.0, 0.0], [0.9, 0.1], [1.1, -0.1],
    [0.0, 1.0], [0.1, 0.9], [-0.1, 1.1],
    [0.8, 0.8], [0.9, 0.7], [0.7, 0.9],
])
FT = np.array([
    [1.0, 0.1],
    [1.1, 0.0],
    [0.6, 0.8],
    [0.9, 0.0],
    [0.9, 0.8],
    [0.0, 0.9],
    [0.8, 0.9],
    [0.7, 0.8],
    [0.1, 1.1],
])
LAMBDA = 1.0
MU = 1.0
# constants (Table S1)
EPS0 = 1e-8
KAPPA0, ALPHA_SELF, EPSILON, M_MAX = 1.0, 0.35, 1.0, 1.25
G_GAP, G_NBR, V_MIN, V_MAX = 1.6, 2.2, 0.1, 2.0
E0, G_O = 0.04, 2.0


# ----------------------------------------------------------------------------- shared pieces
def graph(spec, shape, p=3):
    n = len(spec)
    rc = np.array([(j // shape[1], j % shape[1]) for j in range(n)])
    u = spec / np.linalg.norm(spec, axis=1, keepdims=True)
    theta = np.arccos(np.clip(u @ u.T, -1, 1))
    nb = (np.abs(rc[:, None, :] - rc[None, :, :]).max(2) <= p // 2) & ~np.eye(n, dtype=bool)
    iu = np.triu(nb, 1)
    sigma = float(np.median(theta[iu]))
    wbar = np.where(nb, np.exp(-(theta / sigma) ** 2), 0.0)
    wsym = 0.5 * (wbar + wbar.T)
    w = wsym / wsym.sum(1).max()
    return w, theta, sigma, nb


def gap(u):
    t = np.sort(u, 1)
    return t[:, -1] - t[:, -2]


def L(u):
    return u - logsumexp(u, 1, keepdims=True)


def bilat(w, p):
    d = w.sum(1)
    return np.where(d[:, None] > 0, (w @ p) / np.where(d > 0, d, 1)[:, None], p)


def Nrm(x):   # centring, median-gap scaling, clipping (Stage III)
    x = x - x.mean(1, keepdims=True)
    return np.clip(x / max(1e-4, float(np.median(gap(x)))), -15, 15)


# ----------------------------------------------------------------------------- (a) paper equations
def paper():
    out = {}
    w, theta, sigma, nb = graph(SPEC, SHAPE)
    d = w.sum(1)
    Lap = np.diag(d) - w
    ZB = np.log(P_HOST)
    b = ZB.argmax(1)
    sB = max(float(np.median(gap(ZB))), 1.0)
    ellB = L(ZB / sB)
    gnB = gap(ZB) / sB
    gbar = max(float(np.median(gnB)), 1e-12)
    gtB = gnB / gbar
    pihat = P_HOST.mean(0)
    out.update(sigma=sigma, W=w, d=d, sB=sB, ellB=ellB, gnormB=gnB, gbarB=gbar, gtildeB=gtB, pihat=pihat, b=b)
    # ---- Stage I (1) margin core
    cons = b == bilat(w, np.exp(ellB)).argmax(1)
    core = cons & (gnB >= gbar)
    out.update(core=core, consistent=cons)
    # (2) relational prior and contraction
    from sklearn.covariance import OAS
    mu = np.array([ZS[YS == k].mean(0) for k in range(K)])
    oas = OAS(assume_centered=True).fit(ZS - mu[YS])
    Sig = oas.covariance_
    ev, vec = np.linalg.eigh(Sig + EPS0 * np.eye(2))
    Om = vec / np.sqrt(ev)
    m = mu @ Om
    dist = ((m[:, None] - m[None]) ** 2).sum(2)
    tc = float(np.median(dist[~np.eye(K, dtype=bool)]))
    A0 = np.exp(-dist / tc); np.fill_diagonal(A0, 0)
    Ac = 0.5 * (A0 / A0.sum(1, keepdims=True) + A0 / A0.sum(0, keepdims=True))
    Lc = np.diag(Ac.sum(1)) - Ac
    dg = ZT.mean(0) - pihat @ mu
    cost = (((ZT @ Om)[:, None] - ((mu + dg) @ Om)[None]) ** 2).sum(2) / ZS.shape[1]
    PM = softmax(-cost / float(np.median(cost)), 1)
    bc = np.sqrt(P_HOST * PM).sum(1)
    bbar = float(bc.mean())
    tau = (1 - bbar) / bbar
    wjk = P_HOST * core[:, None]
    mass = wjk.sum(0)
    rho = mass / mass.mean()
    dobs = wjk.T @ ZT / mass[:, None] - mu
    G = np.diag(rho)
    R = tau * (np.eye(K) + Lc)
    Del = np.linalg.solve(G + R, G @ dobs + R @ np.tile(dg, (K, 1)))
    eta = (((dobs - dg) @ Om) ** 2).sum(1) / ZS.shape[1]
    omega = np.maximum(0, 1 - 1 / eta)
    dstar = dg + omega[:, None] * (Del - dg)
    out.update(mu=mu, delta_g=dg, PM=PM, bbar=bbar, tau=tau, mass=mass, rho=rho, dobs=dobs, Lc=Lc,
               delta_el=Del, eta=eta, omega=omega, dstar=dstar, oas_shrink=float(oas.shrinkage_))
    # (3) shifted-source logistic classifier -> ell^H
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=1., max_iter=5000, solver='lbfgs').fit(ZS + dstar[YS], YS)
    uH = clf.decision_function(ZT)
    lHraw = L(uH + np.log(pihat + EPS0))
    sH = max(float(np.median(gap(lHraw))), 1.0)
    ellH = L(lHraw / sH)
    a = ellH.argmax(1)
    gnH = gap(ellH)
    gtH = gnH / float(np.median(gnH))
    out.update(ellH_raw=lHraw, sH=sH, ellH=ellH, a=a, gtildeH=gtH)
    # ---- Stage II (4) cross-view neighbourhood evidence
    vB = np.clip(gtB, V_MIN, V_MAX); vH = np.clip(gtH, V_MIN, V_MAX)
    Pmix = (vB[:, None] * np.exp(ellB) + vH[:, None] * np.exp(ellH)) / (vB + vH)[:, None]
    Pb = bilat(w, Pmix)
    ii = np.arange(len(b))
    n = np.maximum(Pb[ii, b] - Pb[ii, a], 0)
    naux = np.maximum(Pb[ii, a] - Pb[ii, b], 0)
    h = np.clip(ellH - ellH[ii, b][:, None], -M_MAX * gbar, M_MAX * gbar)
    out.update(Pmix=Pmix, Pbilat=Pb, n=n, naux=naux, h=h)
    # (5) gates, anchor, admission, scores
    dis = b != a
    v = float(np.mean(Pb[dis, b[dis]] >= Pb[dis, a[dis]])) if dis.any() else None
    rho_sel = 4 * v * (1 - v) if dis.any() else 0.0
    PH = np.exp(lHraw)
    e = np.maximum(np.linalg.norm(P_HOST - 1 / K, axis=1), np.linalg.norm(PH - 1 / K, axis=1))
    phi_e = np.clip((e - E0) / (2 * E0), 0, 1)
    phi_d = np.exp(-np.maximum(gtH - G_O, 0) * np.clip(gtB, 0, 1))
    phi = phi_e * phi_d
    kappa = KAPPA0 * gtB * (ALPHA_SELF + (1 - ALPHA_SELF) * n)
    beta = EPSILON + kappa
    gamma = phi * (G_GAP * np.maximum(1 - gtB, 0) * np.maximum(gtH - gtB, 0) + G_NBR * rho_sel * naux)
    s = beta[:, None] * ellB + gamma[:, None] * h
    r = softmax(s / beta[:, None], 1)
    out.update(rho_sel=rho_sel, phi=phi, kappa=kappa, beta=beta, gamma=gamma, s=s, r=r)
    # (6) KL-Laplacian problem, mirror descent; homophily gate for mu_eff
    t_E = float((w * (np.exp(ellB) @ np.exp(ellB).T)).sum() / w.sum())
    t_0 = float((np.exp(ellB).mean(0) ** 2).sum())
    mu_eff = MU * float(np.clip((t_E - t_0 - 0.04) / max(0.35 * (1 - t_0), 0.08), 0, 1)) ** 2
    zeta = 1 / (1 + 4 * mu_eff * d.max() / beta.min())
    u = np.log(r); trace = []
    for t in range(20001):
        Q = np.exp(u)
        Gm = beta[:, None] * (u - np.log(r) + 1) + 2 * mu_eff * (Lap @ Q)
        res = np.ptp(Gm, 1)
        F = float((beta[:, None] * Q * (u - np.log(r))).sum() + mu_eff * np.trace(Q.T @ Lap @ Q))
        trace.append((t, F, float(res.max())))
        if res.max() <= 1e-10:
            break
        u = L((1 - zeta) * u + zeta * np.log(r) - 2 * zeta * mu_eff * (Lap @ Q) / beta[:, None])
    Qs = np.exp(u)
    ybar = Qs.argmax(1)
    out.update(t_E=t_E, t_0=t_0, mu_eff=mu_eff, zeta=zeta, Q=Qs, ybar=ybar, iters=t, F_trace=trace[:3] + trace[-1:], xi=res)
    # (7) certificates
    other = s.copy(); other[ii, b] = -np.inf
    marg = s[ii, b] - other.max(1) - 2 * mu_eff * d
    cert = marg > res
    robust = (gtB >= 1) & ((EPSILON + KAPPA0 * ALPHA_SELF * gtB) * gtB > G_NBR * M_MAX + 2 * mu_eff * d / gbar)
    out.update(margin=marg, cert=cert, robust=robust)
    # ---- Stage III (8)-(9) ridge readout on source visible features
    xf, yf = FS.mean(0), np.eye(K)[YS].mean(0)
    X = FS - xf
    Th = np.linalg.solve(X.T @ X + np.eye(2), X.T @ (np.eye(K)[YS] - yf))
    nu = yf - xf @ Th
    ellV = Nrm(FT @ Th + nu)
    ellQ = Nrm(Nrm(u))
    final = ellQ + LAMBDA * ellV
    yhat = final.argmax(1)
    yhatC = np.where(cert, b, yhat)
    yhatR = np.where(robust, b, yhat)
    out.update(Theta=Th, nu=nu, ellV=ellV, ellQ=ellQ, final=final, yhat=yhat, yhatC=yhatC, yhatR=yhatR)
    return out


def tex_vec(v, f='{:.2f}'):
    return '(' + ', '.join(f.format(x + 0.0) if abs(x) >= 5e-3 else f.format(0.0) for x in v) + ')'


def macros(pa):
    """Numbers quoted in the paper, formatted as printed (same rounding as the LaTeX macros)."""
    lab = 'RGT'
    y = Y_TRUE
    vis = np.asarray(pa['ellV']).argmax(1)
    mac = {}
    f2 = lambda x: f'{x:.2f}'
    mac['ToySB'] = f2(pa['sB']); mac['ToyGbar'] = f2(pa['gbarB'])
    mac['ToyDg'] = tex_vec(pa['delta_g'])
    for k, c in enumerate(['R', 'G', 'T']):
        mac[f'ToyDobs{c}'] = tex_vec(pa['dobs'][k]); mac[f'ToyDel{c}'] = tex_vec(pa['delta_el'][k])
        mac[f'ToyEta{c}'] = f2(pa['eta'][k]); mac[f'ToyOm{c}'] = f2(pa['omega'][k])
        mac[f'ToyDstar{c}'] = tex_vec(pa['dstar'][k]); mac[f'ToyMass{c}'] = f2(pa['mass'][k])
    mac['ToyTau'] = f2(pa['tau']); mac['ToyBbar'] = f2(pa['bbar'])
    mac['ToySigma'] = f'{pa["sigma"]:.3f}'
    mac['ToyNauxFour'] = f2(pa['naux'][3]); mac['ToyNNine'] = f2(pa['n'][8]); mac['ToyRhoSel'] = f2(pa['rho_sel'])
    mac['ToyNauxThree'] = f2(pa['naux'][2])
    for j, nm in [(3, 'Four'), (4, 'Five'), (8, 'Nine'), (0, 'One')]:
        mac[f'ToyGamma{nm}'] = f2(pa['gamma'][j]); mac[f'ToyBeta{nm}'] = f2(pa['beta'][j])
        mac[f'ToyMarg{nm}'] = f2(pa['margin'][j]); mac[f'ToyGt{nm}'] = f2(pa['gtildeB'][j])
        mac[f'ToyQ{nm}'] = tex_vec(pa['Q'][j]); mac[f'ToyR{nm}'] = tex_vec(pa['r'][j])
        mac[f'ToyEllQ{nm}'] = tex_vec(pa['ellQ'][j]); mac[f'ToyEllV{nm}'] = tex_vec(pa['ellV'][j])
        mac[f'ToyFinal{nm}'] = tex_vec(pa['final'][j]); mac[f'ToyS{nm}'] = tex_vec(pa['s'][j])
    mac['ToyEllVThree'] = tex_vec(pa['ellV'][2]); mac['ToyEllQThree'] = tex_vec(pa['ellQ'][2])
    mac['ToyFinalThree'] = tex_vec(pa['final'][2])
    mac['ToyMuEff'] = f'{pa["mu_eff"]:.3f}'; mac['ToyZeta'] = f2(pa['zeta']); mac['ToyIters'] = str(pa['iters'])
    mac['ToyResid'] = f'{pa["F_trace"][-1][2]:.0e}'.replace('e-', '\\times10^{-').replace('e+', '\\times10^{') + '}'
    gb = pa['gtildeB'][0]
    mac['ToyRobLHS'] = f2((EPSILON + KAPPA0 * ALPHA_SELF * gb) * gb)
    mac['ToyRobRHS'] = f2(G_NBR * M_MAX + 2 * pa['mu_eff'] * pa['d'][0] / pa['gbarB'])
    mac['ToyLambda'] = f'{LAMBDA:g}'
    # an upper bound is quoted in the text, so round up (not to nearest)
    mac['ToyMaxDQ'] = f'{np.ceil(1000 * float(np.max(np.abs(np.asarray(pa["Q"]) - np.asarray(pa["r"]))))) / 1000:.3f}'
    acc = lambda v: int((np.asarray(v) == y).sum())
    for nm, v in [('Host', pa['b']), ('Aux', pa['a']), ('StageII', pa['ybar']), ('Vis', vis), ('Save', pa['yhat']),
                  ('SaveC', pa['yhatC']), ('SaveR', pa['yhatR'])]:
        mac[f'ToyAcc{nm}'] = str(acc(v))
    return mac


EXPECTED_MACROS = {
    'ToySB': '1.90',
    'ToyGbar': '1.00',
    'ToyDg': '(0.66, 0.75)',
    'ToyDobsR': '(1.00, 0.39)',
    'ToyDelR': '(0.95, 0.44)',
    'ToyEtaR': '11.37',
    'ToyOmR': '0.91',
    'ToyDstarR': '(0.93, 0.46)',
    'ToyMassR': '1.92',
    'ToyDobsG': '(0.79, 0.76)',
    'ToyDelG': '(0.76, 0.75)',
    'ToyEtaG': '0.39',
    'ToyOmG': '0.00',
    'ToyDstarG': '(0.66, 0.75)',
    'ToyMassG': '1.90',
    'ToyDobsT': '(0.35, 0.75)',
    'ToyDelT': '(0.45, 0.74)',
    'ToyEtaT': '2.86',
    'ToyOmT': '0.65',
    'ToyDstarT': '(0.52, 0.74)',
    'ToyMassT': '1.18',
    'ToyTau': '0.10',
    'ToyBbar': '0.91',
    'ToySigma': '0.055',
    'ToyNauxFour': '0.60',
    'ToyNNine': '0.24',
    'ToyRhoSel': '1.00',
    'ToyNauxThree': '0.00',
    'ToyGammaFour': '3.26',
    'ToyBetaFour': '1.03',
    'ToyMargFour': '-4.00',
    'ToyGtFour': '0.10',
    'ToyQFour': '(0.97, 0.02, 0.00)',
    'ToyRFour': '(0.97, 0.02, 0.00)',
    'ToyEllQFour': '(2.78, -0.69, -2.09)',
    'ToyEllVFour': '(1.08, -0.72, -0.36)',
    'ToyFinalFour': '(3.86, -1.40, -2.46)',
    'ToySFour': '(3.08, -0.90, -2.51)',
    'ToyGammaFive': '0.87',
    'ToyBetaFive': '1.06',
    'ToyMargFive': '0.82',
    'ToyGtFive': '0.17',
    'ToyQFive': '(0.07, 0.65, 0.29)',
    'ToyRFive': '(0.07, 0.65, 0.28)',
    'ToyEllQFive': '(-1.12, 0.92, 0.20)',
    'ToyEllVFive': '(-0.20, -0.40, 0.61)',
    'ToyFinalFive': '(-1.32, 0.52, 0.80)',
    'ToySFive': '(-3.22, -0.80, -1.69)',
    'ToyGammaNine': '0.00',
    'ToyBetaNine': '1.27',
    'ToyMargNine': '0.66',
    'ToyGtNine': '0.54',
    'ToyQNine': '(0.14, 0.55, 0.32)',
    'ToyRNine': '(0.14, 0.55, 0.32)',
    'ToyEllQNine': '(-0.67, 0.58, 0.09)',
    'ToyEllVNine': '(-1.00, 1.00, 0.00)',
    'ToyFinalNine': '(-1.67, 1.58, 0.09)',
    'ToySNine': '(-2.54, -0.77, -1.46)',
    'ToyGammaOne': '0.00',
    'ToyBetaOne': '1.64',
    'ToyMargOne': '2.95',
    'ToyGtOne': '1.82',
    'ToyQOne': '(0.77, 0.13, 0.10)',
    'ToyROne': '(0.77, 0.13, 0.10)',
    'ToyEllQOne': '(1.16, -0.48, -0.68)',
    'ToyEllVOne': '(0.96, -0.84, -0.12)',
    'ToyFinalOne': '(2.12, -1.32, -0.80)',
    'ToySOne': '(-0.42, -3.40, -3.75)',
    'ToyEllVThree': '(-0.32, 0.08, 0.24)',
    'ToyEllQThree': '(-0.41, 0.70, -0.30)',
    'ToyFinalThree': '(-0.73, 0.78, -0.06)',
    'ToyMuEff': '0.036',
    'ToyZeta': '0.88',
    'ToyIters': '9',
    'ToyResid': '6\\times10^{-11}',
    'ToyRobLHS': '2.98',
    'ToyRobRHS': '2.78',
    'ToyLambda': '1',
    'ToyMaxDQ': '0.007',
    'ToyAccHost': '7',
    'ToyAccAux': '7',
    'ToyAccStageII': '8',
    'ToyAccVis': '8',
    'ToyAccSave': '9',
    'ToyAccSaveC': '8',
    'ToyAccSaveR': '9',
}
# Table I rows: j, truth, host b_j, normalized host margin, core c_j, spectral view a_j, admission gamma_j,
# preservation margin (x: not certified), Stage-II ybar_j, visible view v_j, SAVE yhat_j  (*: wrong label)
EXPECTED_ROWS = [
    '1 R R 1.82 1 R 0.00 2.95 R R R',
    '2 R R 1.00 1 R 0.00 1.32 R R R',
    '3 G G 1.11 1 G 0.00 1.51 G T* G',
    '4 R G* 0.10 0 R 3.26 -4.00x R R R',
    '5 T G* 0.17 0 G* 0.87 0.82 G* T T',
    '6 G G 1.25 1 G 0.00 1.75 G G G',
    '7 T T 1.35 1 T 0.00 1.94 T T T',
    '8 T T 0.85 0 T 0.00 1.04 T T T',
    '9 G G 0.54 0 T* 0.00 0.66 G G G',
]


def table_rows(pa):
    lab, y = 'RGT', Y_TRUE
    vis = np.asarray(pa['ellV']).argmax(1)
    cell = lambda v, j: lab[v] + ('' if v == y[j] else '*')
    f2 = lambda x: f'{x:.2f}'
    return [' '.join([str(j + 1), lab[y[j]], cell(pa['b'][j], j), f2(pa['gtildeB'][j]), str(int(pa['core'][j])),
                      cell(pa['a'][j], j), f2(pa['gamma'][j]), f2(pa['margin'][j]) + ('' if pa['cert'][j] else 'x'),
                      cell(pa['ybar'][j], j), cell(vis[j], j), cell(pa['yhat'][j], j)]) for j in range(len(y))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument('--json', help='write all intermediate quantities to this file')
    args = ap.parse_args()
    pa = paper()
    np.set_printoptions(precision=3, suppress=True)
    for k in ['sigma', 'sB', 'gbarB', 'gtildeB', 'consistent', 'core', 'mass', 'rho', 'delta_g', 'dobs', 'bbar', 'tau',
              'delta_el', 'eta', 'omega', 'dstar', 'sH', 'ellH', 'a', 'gtildeH', 'Pbilat', 'n', 'naux', 'rho_sel', 'phi',
              'kappa', 'beta', 'gamma', 's', 'r', 't_E', 't_0', 'mu_eff', 'zeta', 'iters', 'Q', 'ybar', 'margin', 'xi',
              'cert', 'robust', 'Theta', 'nu', 'ellV', 'ellQ', 'final', 'yhat', 'yhatC', 'yhatR']:
        print(k, '=', np.asarray(pa[k]) if not isinstance(pa[k], float) else round(pa[k], 4))
    rows = table_rows(pa)
    print('Table I (j truth b gB c a gamma margin ybar v yhat; *: wrong, x: not certified)')
    print(*rows, sep='\n')
    mac = macros(pa)
    bad = [f'{k}: computed {mac.get(k)!r}, paper {v!r}' for k, v in EXPECTED_MACROS.items() if mac.get(k) != v]
    bad += [f'Table I row {j + 1}: computed {r!r}, paper {e!r}' for j, (r, e) in enumerate(zip(rows, EXPECTED_ROWS)) if r != e]
    if args.json:
        conv = lambda v: v.tolist() if isinstance(v, np.ndarray) else (v.item() if isinstance(v, np.generic) else v)
        rec = {k: conv(v) for k, v in pa.items()}
        rec['macros'] = mac
        rec['table_rows'] = rows
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(rec, f, indent=1)
    if bad:
        raise SystemExit('MISMATCH with the paper:\n  ' + '\n  '.join(bad))
    print(f'OK: all {len(EXPECTED_MACROS)} quoted numbers and the 9 rows of Table I are reproduced.')


if __name__ == '__main__':
    main()
