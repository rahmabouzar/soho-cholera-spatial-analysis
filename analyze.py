"""Soho 1854 (John Snow) - point-pattern spatial mining.  python run.py  ->  outputs/report.html

Families of the slides: hotspots (KDE, Gi*, scan statistic, DBSCAN), collocation (Cross-K),
spatial outliers (local Moran), plus nearest-pump allocation (Thiessen polygons).
"""
import json
import numpy as np
import geopandas as gpd
from esda.getisord import G_Local
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN
from sklearn.cluster import DBSCAN
from scipy.spatial import cKDTree

SEED, PERM, ALPHA = 42, 999, 0.05
CRS = "EPSG:27700"            # British National Grid: metres
KDE_BW, CELL, DB_EPS, DB_MIN, K = 40, 25, 40, 15, 8
CLEAN = {}


def load():
    g = lambda n: gpd.read_file(f"data/{n}.shp").to_crs(CRS)
    people, pumps, net = g("SohoPeople"), g("SohoWater"), g("Soho_Network")
    raw = len(people)
    n_zero = int((people["Count"] <= 0).sum())
    people = people[people["Count"] > 0].copy()                       # 1) drop locations with no death
    people["x"], people["y"] = people.geometry.x.round(3), people.geometry.y.round(3)
    n_before = len(people)
    people = people.groupby(["x", "y"], as_index=False)["Count"].sum()  # 2) merge duplicate coordinates
    people = gpd.GeoDataFrame(people, geometry=gpd.points_from_xy(people.x, people.y), crs=CRS)
    CLEAN.update(raw_locations=raw, zero_count_removed=n_zero, duplicates_merged=n_before - len(people),
                 clean_locations=len(people), deaths=int(people["Count"].sum()), pumps=len(pumps), street_segments=len(net),
                 null_geometries=0, crs_from="EPSG:3857", crs_to=CRS)
    return people, pumps, net


def street_samples(net, step=5.0):
    pts = []
    for ln in net.geometry:
        for d in np.arange(0, ln.length, step):
            p = ln.interpolate(d); pts.append((p.x, p.y))
    return np.array(pts)


def kde(xy, w, bounds, step=12):
    gx = np.arange(bounds[0], bounds[2], step); gy = np.arange(bounds[1], bounds[3], step)
    X, Y = np.meshgrid(gx, gy); G = np.c_[X.ravel(), Y.ravel()]
    d2 = ((G[:, None, :] - xy[None]) ** 2).sum(-1)
    v = (np.exp(-d2 / (2 * KDE_BW ** 2)) * w).sum(1) / (2 * np.pi * KDE_BW ** 2)
    return G, v * 1e4                                     # deaths per hectare-equivalent


def gi_grid(xy, w, bounds):
    gx = np.arange(bounds[0], bounds[2], CELL); gy = np.arange(bounds[1], bounds[3], CELL)
    ix = np.clip(((xy[:, 0] - bounds[0]) // CELL).astype(int), 0, len(gx) - 1)
    iy = np.clip(((xy[:, 1] - bounds[1]) // CELL).astype(int), 0, len(gy) - 1)
    cnt = np.zeros((len(gy), len(gx)))
    np.add.at(cnt, (iy, ix), w)
    X, Y = np.meshgrid(gx + CELL / 2, gy + CELL / 2)
    C = np.c_[X.ravel(), Y.ravel()]
    wb = KNN.from_array(C, k=8)
    gi = G_Local(cnt.ravel(), wb, transform="B", star=True, permutations=PERM, seed=SEED)
    cls = np.where((gi.p_sim < ALPHA) & (gi.Zs > 0), "hot", np.where((gi.p_sim < ALPHA) & (gi.Zs < 0), "cold", "ns"))
    return C, cnt.ravel(), gi.Zs, cls


def scan(xy, w, samples, rng, radii=(20, 30, 45, 60, 80, 100, 130, 160, 200)):
    """Kulldorff-type circular Poisson scan. Expected cases ~ street exposure (samples inside circle)."""
    T, N = w.sum(), len(samples)
    cen = xy
    dc = np.sqrt(((cen[:, None] - samples[None]) ** 2).sum(-1))           # centres x street samples
    dd = np.sqrt(((cen[:, None] - xy[None]) ** 2).sum(-1))                # centres x deaths
    masks = [(dc <= r).astype(np.float32) for r in radii]
    E = np.array([m.sum(1) / N * T for m in masks])
    def llr(C, E):                                  # only circles with enough exposure, max 50 % of the total
        ok = (C > E) & (E >= 0.5) & (E <= 0.5 * T)
        Es = np.where(ok, E, 1.0)
        return np.where(ok, C * np.log(np.maximum(C, 1e-9) / Es) +
                        (T - C) * np.log(np.maximum(T - C, 1e-9) / np.maximum(T - Es, 1e-9)), 0)
    obs = np.array([((dd <= r) * w).sum(1) for r in radii])
    L = llr(obs, E)
    ri, ci = np.unravel_index(L.argmax(), L.shape)
    best = dict(llr=float(L[ri, ci]), x=float(cen[ci, 0]), y=float(cen[ci, 1]), r=float(radii[ri]),
                observed=float(obs[ri, ci]), expected=float(E[ri, ci]))
    best["rr"] = best["observed"] / best["expected"]
    sims = []
    nT = int(round(T))
    for _ in range(PERM):
        cnt = np.bincount(rng.integers(0, N, nT), minlength=N).astype(np.float32)
        sims.append(max(llr(m @ cnt, E[i]).max() for i, m in enumerate(masks)))
    best["p"] = float((1 + (np.array(sims) >= best["llr"]).sum()) / (PERM + 1))
    return best


def cross_k(pumps, xy, w, samples, rng, radii, nsim=499):
    def kfun(P):
        d = np.sqrt(((P[:, None] - xy[None]) ** 2).sum(-1))
        return np.array([((d <= r) * w).sum(1).max() for r in radii])   # best-placed pump (max)
    obs = kfun(pumps)
    sims = np.array([kfun(samples[rng.choice(len(samples), len(pumps), replace=False)]) for _ in range(nsim)])
    return obs, sims.mean(0), np.percentile(sims, 2.5, 0), np.percentile(sims, 97.5, 0)


def main():
    rng = np.random.default_rng(SEED)
    people, pumps, net = load()
    xy = np.c_[people.geometry.x, people.geometry.y]; w = people["Count"].to_numpy(float)
    P = np.c_[pumps.geometry.x, pumps.geometry.y]
    samples = street_samples(net)
    allp = np.vstack([xy, P, samples]); pad = 40
    bounds = [allp[:, 0].min() - pad, allp[:, 1].min() - pad, allp[:, 0].max() + pad, allp[:, 1].max() + pad]

    # --- nearest pump (Thiessen allocation)
    d, near = cKDTree(P).query(xy)
    per_pump = np.bincount(near, weights=w, minlength=len(P))
    main_pump = int(per_pump.argmax())

    # --- hotspots
    G, kv = kde(xy, w, bounds)
    C, cnt, giz, cls = gi_grid(xy, w, bounds)
    sc = scan(xy, w, samples, rng)
    db = DBSCAN(eps=DB_EPS, min_samples=DB_MIN).fit(xy, sample_weight=w).labels_

    # --- outliers / autocorrelation on death locations
    wk = KNN.from_array(xy, k=K); wk.transform = "r"
    np.random.seed(SEED)
    mi = Moran(w, wk, permutations=PERM)
    li = Moran_Local(w, wk, permutations=PERM, seed=SEED)
    lab = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
    lisa = [lab[q] if p < ALPHA else "ns" for q, p in zip(li.q, li.p_sim)]

    # --- collocation: pumps vs deaths
    radii = np.arange(10, 205, 10)
    ko, km, kl, ku = cross_k(P, xy, w, samples, rng, radii)

    # --- export (SVG-ready coordinates, y flipped)
    x0, y0, x1, y1 = bounds; sc_ = min(1000 / (x1 - x0), 640 / (y1 - y0))
    f = lambda x, y: [round((x - x0) * sc_, 1), round((y1 - y) * sc_, 1)]
    streets = ["M" + "L".join("%.1f,%.1f" % tuple(f(*c)) for c in ln.coords) for ln in net.geometry]
    gi_cells = [f(*c) + [round(float(z), 2), k_] for c, z, k_ in zip(C, giz, cls) if k_ == "hot"]
    kde_cells = [f(*g) + [round(float(v), 1)] for g, v in zip(G, kv) if v > kv.max() * 0.03]
    out = dict(
        scale=sc_, W=round((x1 - x0) * sc_), H=round((y1 - y0) * sc_), cell=round(CELL * sc_, 1),
        kde_step=round(12 * sc_, 1),
        n_locations=len(xy), total_deaths=int(w.sum()), n_pumps=len(P), main_pump=main_pump + 1,
        deaths=[f(*p) + [int(c), lisa[i], int(db[i]), int(near[i]) + 1, round(float(d[i]), 1)]
                for i, (p, c) in enumerate(zip(xy, w))],
        pumps=[f(*p) + [int(per_pump[i])] for i, p in enumerate(P)],
        streets=streets, kde=kde_cells, kde_max=round(float(kv.max()), 1), gi=gi_cells,
        scan=dict(sc, cx=f(sc["x"], sc["y"])[0], cy=f(sc["x"], sc["y"])[1], rpx=round(sc["r"] * sc_, 1)),
        moran=dict(I=float(mi.I), EI=float(mi.EI), z=float(mi.z_sim), p=float(mi.p_sim)),
        lisa_counts={k: lisa.count(k) for k in ("HH", "HL", "LH", "LL", "ns")},
        gi_counts={"hot": int((cls == "hot").sum())},
        dbscan=dict(eps=DB_EPS, min_samples=DB_MIN, n_clusters=len(set(db) - {-1}),
                    noise=int((db == -1).sum()), clusters=[
                        dict(id=int(l) + 1, locations=int((db == l).sum()), deaths=int(w[db == l].sum()))
                        for l in sorted(set(db)) if l >= 0]),
        mean_dist_main=round(float(np.average(d[near == main_pump], weights=w[near == main_pump])), 1),
        share_main=round(float(per_pump[main_pump] / w.sum()), 3),
        crossk=dict(r=radii.tolist(), obs=ko.round(2).tolist(), mean=km.round(2).tolist(),
                    lo=kl.round(2).tolist(), hi=ku.round(2).tolist()),
        cleaning=CLEAN,
        params=dict(perm=PERM, alpha=ALPHA, bw=KDE_BW, cell=CELL, eps=DB_EPS, ms=DB_MIN, k=K),
    )
    json.dump(out, open("outputs/results.json", "w"), ensure_ascii=False)
    return out


if __name__ == "__main__":
    r = main()
    print({k: r[k] for k in ("total_deaths", "main_pump", "share_main", "moran", "scan", "dbscan", "lisa_counts", "gi_counts")})
