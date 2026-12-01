import json
import re
import time

import numpy as np
import pytest
from PIL import Image

from harpor.stage_a import lidar_scale as L
from harpor.stage_a import mvsam3d as M


def rigid(rng):
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    q *= np.sign(np.linalg.det(q))
    return np.hstack([q, rng.normal(size=(3, 1))])


def make_run(root, n=2, size=(400, 300), grid=(100, 75)):
    """A run folder as select writes it: input/images, masks, prep.json and da3_output.npz."""
    run = root / "run"
    for d in ("input/images", "masks"):
        (run / d).mkdir(parents=True)
    names = [str(k) for k in range(n)]
    for k in names:
        Image.new("RGB", size, (100, 120, 140)).save(run / "input" / "images" / f"{k}.png")
        Image.new("L", size, 255).save(run / "masks" / f"{k}.png")
    (run / "prep.json").write_text(json.dumps({"views": [{"name": k} for k in names]}))
    rng = np.random.default_rng(0)
    w, h = grid
    depth = rng.uniform(1, 3, (n, h, w)).astype(np.float32)
    P = np.stack([depth * 0.1, depth * 0.2, depth], -1)
    np.savez(run / "da3_output.npz", depth=depth, conf=np.ones_like(depth), pointmaps=P,
             pointmaps_sam3d=np.moveaxis(P, -1, 1), extrinsics=np.stack([rigid(rng) for _ in names]).astype(np.float32),
             intrinsics=np.array([[[100.0, 0, 49.5], [0, 100.0, 37.0], [0, 0, 1]]] * n, np.float32),
             image_files=np.array([str(run / "input" / "images" / f"{k}.png") for k in names]), process_res=504)
    return run


def test_apply_scale_scales_depth_points_and_translations_only(tmp_path):
    run = make_run(tmp_path)
    with np.load(run / "da3_output.npz") as da:
        raw = {k: da[k] for k in da.files}
    out = L.apply_scale(raw, 1.25)
    for k in ("depth", "pointmaps", "pointmaps_sam3d"):
        assert np.allclose(out[k], 1.25 * raw[k]) and out[k].dtype == raw[k].dtype
    assert np.allclose(out["extrinsics"][..., :3], raw["extrinsics"][..., :3])  # rotations stay
    assert np.allclose(out["extrinsics"][..., 3], 1.25 * raw["extrinsics"][..., 3])
    for k in ("conf", "intrinsics", "image_files", "process_res"):
        assert np.array_equal(out[k], raw[k])
    assert float(out["metric_scale"]) == 1.25 and "metric_scale" not in raw  # the input is not changed
    assert float(L.apply_scale(out, 2.0)["metric_scale"]) == 2.5  # scales applied in turn multiply
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive"):
            L.apply_scale(raw, bad)


# The estimate. The sphere scene of test_webapp_views: DA3 grid 64x48 with K. The source frames are
# 220x150; prep center-cropped them to CROP (160x120) and resized that to 128x96 (the pool images and
# masks), and DA3 worked at 64x48, so the source camera K_SRC is K through the crop.
from test_webapp_views import H, W, circle, look_at, make_pool, sphere  # noqa: E402

SRC = (220, 150)
CROP = (30, 15, 190, 135)
K_SRC = np.array([[150.0, 0, 109.5], [0, 150.0, 74.5], [0, 0, 1]])


def true_depth(E, Kc, wh, r=0.4):
    """Depth of the sphere scene (radius r at the origin, background at 10) at every pixel centre."""
    w, h = wh
    v, u = np.mgrid[0:h, 0:w]
    d = np.stack([(u - Kc[0, 2]) / Kc[0, 0], (v - Kc[1, 2]) / Kc[1, 1], np.ones((h, w))], -1)
    R, t = E[:, :3], E[:, 3]
    o, dw = -R.T @ t, d @ R
    a, b, c = (dw ** 2).sum(-1), 2 * dw @ o, o @ o - r * r
    disc = b * b - 4 * a * c
    return np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), 10.0)


def lidar_pool(root, n=8, factors=None, step=(), empty_mask=(), no_samples=(), few=()):
    """A pool of n views around the sphere whose DA3 depth is 0.8 x the true depth (and divided by
    factors[i] more), and LiDAR samples of the true depth at every other source pixel. step: views whose
    DA3 depth is 0.7 x on the left half and 1.3 x on the right; empty_mask: views with an empty mask;
    no_samples: views without samples; few: views with only 10 samples on the sphere."""
    names = [f"f{10 * i:05d}" for i in range(n)]
    E = [look_at(C) for C in circle(n)]
    P, masks = map(list, zip(*(sphere(e) for e in E)))
    f = np.ones(n) if factors is None else np.asarray(factors, float)
    P = [0.8 * p / k for p, k in zip(P, f)]
    for i in step:
        P[i][:, :W // 2] *= 0.7
        P[i][:, W // 2:] *= 1.3
    masks = [np.zeros_like(m) if i in empty_mask else m for i, m in enumerate(masks)]
    pool = root / "pool"
    make_pool(pool, names, E, masks, P)
    for i, (nm, m) in enumerate(zip(names, masks)):  # the prep images are twice DA3's grid
        Image.new("RGB", (2 * W, 2 * H), (100 + i, 120, 140)).save(pool / "input" / "images" / f"{nm}.png")
        Image.fromarray(np.kron(m, np.ones((2, 2), np.uint8)).astype(np.uint8) * 255).save(pool / "masks" / f"{nm}.png")
    (pool / "prep.json").write_text(json.dumps({"views": [{"name": nm, "size": [2 * W, 2 * H], "source_size": list(SRC),
                                                            "crop": list(CROP)} for nm in names]}))
    samples = {}
    for i, (nm, e) in enumerate(zip(names, E)):
        if i in no_samples:
            continue
        z = true_depth(e, K_SRC, SRC)
        v, u = np.mgrid[0:SRC[1]:2, 0:SRC[0]:2]
        s = np.stack([u.ravel(), v.ravel(), z[v, u].ravel()], 1)
        samples[nm] = s[s[:, 2] < 10][:10] if i in few else s
    return pool, samples


def test_source_to_grid_matches_cameras_scaled_K(tmp_path):
    K_grid = np.array([[60.0, 0, 31.5], [0, 60.0, 23.5], [0, 0, 1]])  # K_SRC through CROP at 64x48
    run = tmp_path / "run"
    (run / "input" / "images").mkdir(parents=True)
    Image.new("RGB", (128, 96)).save(run / "input" / "images" / "0.png")  # the prep image: CROP resized to 128x96
    np.savez(run / "da3_output.npz", depth=np.ones((1, 48, 64), np.float32), extrinsics=np.eye(4)[None, :3],
             intrinsics=K_grid[None].astype(np.float32), image_files=np.array([str(run / "input" / "images" / "0.png")]))
    K_img = np.array(M.cameras(run)[0]["K"])
    X = np.random.default_rng(0).uniform([-0.3, -0.2, 1.0], [0.3, 0.2, 2.0], (50, 3))
    u, v, z, ok = L.project(X, K_SRC, None, None, SRC)
    assert ok.all() and np.allclose(z, X[:, 2])

    def pinhole(Kc):
        return Kc[0, 0] * X[:, 0] / X[:, 2] + Kc[0, 2], Kc[1, 1] * X[:, 1] / X[:, 2] + Kc[1, 2]

    assert np.allclose(L.source_to_grid(u, v, CROP, (64, 48)), pinhole(K_grid), atol=1e-9)
    assert np.allclose(L.source_to_grid(u, v, CROP, (128, 96)), pinhole(K_img), atol=1e-4)


def test_pixel_rounds_half_up():
    assert L.pixel([-0.51, -0.5, 0.0, 0.4999, 0.5, 1.49, 1.5]).tolist() == [-1, 0, 0, 0, 1, 1, 2]


def test_view_ratio_registers_samples_on_the_da3_grid():
    # Every DA3 pixel has its own depth, so a sample that lands on the wrong pixel gets a wrong ratio.
    rng = np.random.default_rng(3)
    depth = rng.uniform(1, 3, (H, W))
    crop = (37, 21, 247, 171)  # off centre; 210x150 to 64x48, so sx = 0.305 and sy = 0.32
    v, u = np.mgrid[0:200, 0:300]
    u, v = u.ravel(), v.ravel()
    gu, gv = (u + 0.5 - 37) * W / 210 - 0.5, (v + 0.5 - 21) * H / 150 - 0.5  # pixel centres at integers
    iu, iv = np.floor(gu + 0.5).astype(int), np.floor(gv + 0.5).astype(int)
    sel = (np.abs(gu - iu) <= 0.45) & (np.abs(gv - iv) <= 0.45) & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
    assert (gu[sel] - np.floor(gu[sel]) >= 0.5).any() and ((gu[sel] >= -0.5) & (gu[sel] < 0)).any()  # both roundings
    uvz = np.stack([u[sel], v[sel], 1.25 * depth[iv[sel], iu[sel]]], 1)
    rec, _ = L.view_ratio(uvz, crop, depth, None, np.ones((H, W), bool), zbuffer_tol=10.0)
    assert rec["points_grid"] == sel.sum() and rec["points_used"] > 0.95 * sel.sum()
    assert rec["s"] == 1.25 and rec["iqr_rel"] == 0 and rec["status"] == "candidate"


def test_view_ratio_takes_the_median_and_the_relative_iqr():
    """s is the median r of the used points, and iqr_rel is their IQR over s. The trim gives two more signs of
    scatter. Hidden points that the z-buffer missed always lie on the far side (r high), so the trim may drop up to
    40% of the valid points there and the view stays a candidate, with the right s. The view is scattered when the
    trim drops more than 10% of them on the near side (hidden points are never nearer), or more than 40% in all
    (two groups of about the same size, and the median could lie in either). The old rule took the IQR of all
    valid points before the trim. A view with more than about 25% hidden points was then scattered, although its
    trimmed s was right (the second mode of 12 in 40 below, and test_near_views_with_many_hidden_points_agree)."""
    r = 1.25 * (1 + 0.4 * np.linspace(0, 1, 100) ** 3)  # skewed: the mean is above the median
    i = np.arange(100)
    uvz = np.stack([10 + i % 40, 10 + i // 40, 2.0 * r], 1)
    rec, _ = L.view_ratio(uvz, (0, 0, W, H), np.full((H, W), 2.0), None, np.ones((H, W), bool), zbuffer_tol=10.0,
                          trim_mads=np.inf)  # no trim: it would drop the long tail
    p25, p50, p75 = np.percentile(r, [25, 50, 75])
    assert rec["points_used"] == rec["points_valid"] == 100 and np.isclose(rec["s"], p50) and np.mean(r) > p50 + 0.01
    assert np.isclose(rec["iqr_rel"], (p75 - p25) / p50, atol=1e-4)
    # The trim drops the tail beyond 3 x 1.4826 MAD of ln r; the IQR is the used points'.
    rec, pts = L.view_ratio(uvz, (0, 0, W, H), np.full((H, W), 2.0), None, np.ones((H, W), bool), zbuffer_tol=10.0)
    keep = L.trim(r)
    assert (rec["points_valid"], rec["points_used"]) == (100, keep.sum()) and 85 < keep.sum() < 100 and keep[:85].all()
    assert pts["used"].tolist() == keep.tolist() and np.isclose(rec["s"], np.median(r[keep]))
    assert np.isclose(rec["iqr_rel"], np.subtract(*np.percentile(r[keep], [75, 25])) / rec["s"], atol=1e-4)
    assert rec["iqr_rel"] < (p75 - p25) / rec["s"] - 0.01 and rec["status"] == "candidate"
    # Without scatter (MAD 0) the cut is ln 1.02; mads inf keeps every point, also then.
    assert L.trim([1.0] * 6 + [1.019, 1.021, 0.981, 0.979]).tolist() == [True] * 7 + [False, True, False]
    assert L.trim([1.25] * 10 + [1.5], mads=np.inf).all() and L.trim([]).tolist() == []

    def second_mode(n, k):  # 40 valid points, n of them at k x the others' r
        r2 = 1.25 * np.r_[np.ones(40 - n), np.full(n, k)] * np.exp(np.random.default_rng(1).normal(0, 0.01, 40))
        uvz2 = np.stack([10 + i[:40] % 40, 10 + i[:40] // 40, 2.0 * r2], 1)
        return L.view_ratio(uvz2, (0, 0, W, H), np.full((H, W), 2.0), None, np.ones((H, W), bool), zbuffer_tol=10.0)[0]

    # 12 points farther, as hidden points are: the trim drops them (30%), and the 28 give the right s.
    rec = second_mode(12, 1.32)
    assert (rec["points_valid"], rec["points_used"], rec["status"]) == (40, 28, "candidate") and rec["iqr_rel"] < 0.05
    assert abs(rec["s"] / 1.25 - 1) < 0.005
    # The same 12 nearer: no hidden point lies there. 18 farther: the trim drops 45%. Both are scattered, not
    # few_points, so combine still counts them among the views with points.
    for n, k in ((12, 1 / 1.32), (18, 1.32)):
        rec = second_mode(n, k)
        assert (rec["points_valid"], rec["points_used"], rec["status"]) == (40, 40 - n, "scattered"), (n, k)
    # A wide spread that the trim keeps whole: scattered by the IQR of the used points.
    r3 = 1.25 * np.exp(np.linspace(-0.4, 0.4, 40))
    rec, _ = L.view_ratio(np.stack([10 + i[:40], np.full(40, 10), 2.0 * r3], 1), (0, 0, W, H), np.full((H, W), 2.0), None,
                          np.ones((H, W), bool), zbuffer_tol=10.0)
    assert rec["points_used"] == 40 and rec["iqr_rel"] > 0.25 and rec["status"] == "scattered"


def test_view_ratio_resists_range_noise_and_hidden_points():
    """Two biases of the z-buffer and the median, on a plane at 0.5 m whose DA3 depth is exact (s = 1.25).
    Range noise of 3 cm with about one point per DA3 pixel (a dense spinning LiDAR): with only the relative
    3%, the z-buffer kept the nearer points of each 3x3 window, so s came out about 7% low; its 9 cm term
    lets the noise pass. Points of a wall far behind, seen past the object's edge by a LiDAR beside the
    camera, with no point of the plane next to them (a sparse LiDAR), so the z-buffer cannot drop them: a
    fifth of the points moved the median about 2% up; the trim of ln r drops them."""
    h, w = 120, 160
    depth, mask = np.full((h, w), 0.4), np.ones((h, w), bool)
    old = {"zbuffer_abs": 0.0, "trim_mads": np.inf}  # the rules before

    def bias(uvz, **kw):
        return L.view_ratio(uvz, (0, 0, w, h), depth, None, mask, **kw)[0]["s"] / 1.25 - 1

    rng = np.random.default_rng(0)
    n = h * w
    noisy = np.stack([rng.uniform(-0.5, w - 0.5, n), rng.uniform(-0.5, h - 0.5, n), 0.5 + rng.normal(0, 0.03, n)], 1)
    assert bias(noisy, **old) < -0.05 and abs(bias(noisy)) < 0.006
    v, u = np.mgrid[0:h:2, 0:w:2]  # 2 px apart: no point is in another's 3x3 window
    z = 0.5 + rng.normal(0, 0.03, u.size)
    hidden = rng.random(u.size) < 0.2
    z[hidden] = rng.uniform(0.7, 2.5, hidden.sum())
    sparse = np.stack([u.ravel(), v.ravel(), z], 1)
    assert bias(sparse, **old) > 0.012 and abs(bias(sparse)) < 0.006
    rec, pts = L.view_ratio(sparse, (0, 0, w, h), depth, None, mask)
    assert rec["points_visible"] == u.size and not pts["used"][hidden[pts["index"]]].any()
    assert rec["points_valid"] - rec["points_used"] < 1.02 * hidden.sum()  # the trim drops few points of the plane


def near_field_scene(yaw, seed, z=0.4, size=(0.3, 0.2, 0.2), wall=2.0, baseline=0.15, noise=0.03, density=3500,
                     depth_noise=0.0, x=0.0, scale=1.25, crop=(0, 0, 640, 480), grid=(504, 378), keep=1.0):
    """One view of note 9's near case: a box of size (m) at z (and x to the right), turned by yaw about the
    vertical, before a wall at z = wall. A 640x480 camera (f 500) at the origin; DA3's depth on a grid (w x h) over
    prep's crop is the true depth / scale, times e^N(0, depth_noise) at each pixel. A sparse random LiDAR (density
    beams per sr, as a Mid-360) baseline m to the camera's right, with range noise (m); a dark box returns only the
    share keep of its beams. Returns view_ratio's (uvz, crop, depth, conf, mask) and the view's rays."""
    (Wc, Hc), (w, h), f = (640, 480), grid, 500.0
    Kc = np.array([[f, 0, Wc / 2 - 0.5], [0, f, Hc / 2 - 0.5], [0, 0, 1]])
    c, half = np.array([x, 0.0, z]), np.asarray(size) / 2
    R = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])

    def cast(o, d):  # the distance to the first hit along the rays, and whether it is the box
        ol, dl = (o - c) @ R, d @ R
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-half - ol) / dl, (half - ol) / dl
            tw = (wall - o[2]) / d[:, 2]
        tmin, tmax = np.nanmax(np.minimum(t1, t2), -1), np.nanmin(np.maximum(t1, t2), -1)
        tb = np.where((tmax >= tmin) & (tmin > 0), tmin, np.inf)
        tw = np.where(tw > 0, tw, np.inf)
        return np.minimum(tb, tw), tb <= tw

    v, u = np.mgrid[0:h, 0:w].astype(float)
    us, vs = crop[0] + (u + 0.5) * (crop[2] - crop[0]) / w - 0.5, crop[1] + (v + 0.5) * (crop[3] - crop[1]) / h - 0.5
    d = np.stack([(us - Kc[0, 2]) / f, (vs - Kc[1, 2]) / f, np.ones_like(us)], -1).reshape(-1, 3)
    t, on = cast(np.zeros(3), d)
    rng = np.random.default_rng(seed)
    n = int(density * np.radians(140) * 2 * np.sin(np.radians(40)))  # az +-70 deg, el +-40 deg
    az = rng.uniform(-np.radians(70), np.radians(70), n)
    el = np.arcsin(rng.uniform(-np.sin(np.radians(40)), np.sin(np.radians(40)), n))
    dl = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], -1)
    o = np.array([baseline, 0.0, 0.0])
    tl, box = cast(o, dl)
    hit = np.isfinite(tl)
    if keep < 1:
        hit &= ~box | (np.random.default_rng([seed, 1]).random(n) < keep)
    X = o + dl[hit] * (tl[hit] + rng.normal(0, noise, hit.sum()))[:, None]
    uu, vv, zz, ok = L.project(X, Kc, None, None, (Wc, Hc))
    depth = (t * d[:, 2]).reshape(h, w) / scale
    if depth_noise:
        depth = depth * np.exp(rng.normal(0, depth_noise, (h, w)))
    return ((np.stack([uu[ok], vv[ok], zz[ok]], 1), crop, depth, None, on.reshape(h, w)),
            {"points": X[ok], "origin": o, "K": Kc, "D": None, "model": None, "size": (Wc, Hc)})


def near_field_view(yaw, seed, rays=False, **kw):
    """view_ratio's record of one view of near_field_scene; with rays, follow_rays' record from it."""
    args, ray = near_field_scene(yaw, seed, **kw)
    rec = L.view_ratio(*args)[0]
    return L.follow_rays(*args, ray, rec["s"], L.thresholds())[0] if rays else rec


def test_near_views_with_many_hidden_points_agree():
    """Note 9's near case: a 30 x 20 x 20 cm box at 0.4 m before a wall at 2 m, seen by a sparse LiDAR 15 cm beside
    the camera with 3 cm of range noise. About 30% of each view's valid points are wall points that the camera
    cannot see and the z-buffer misses. The trim drops them, all on the far side, so each view is a candidate with
    the right s. With the IQR of all valid points every view was scattered, and combine failed with a reason that
    blamed the calibration."""
    views = [{"name": f"f{i:05d}", **near_field_view(a, i)} for i, a in enumerate(np.radians([-50, -20, 0, 20, 50]))]
    for v in views:
        assert v["status"] == "candidate" and 0.2 < 1 - v["points_used"] / v["points_valid"] < 0.4, v
        assert abs(v["s"] / 1.25 - 1) < 0.03 and v["iqr_rel"] < 0.25, v
    c = L.combine(views)
    assert c["ok"] and c["views_used"] == 5 and abs(c["s"] / 1.25 - 1) < 0.01, c


@pytest.mark.parametrize("depth_noise, bound, view_bound", [(0.0, 0.002, 0.012), (0.01, 0.002, 0.012),
                                                              (0.02, 0.006, 0.018)])
def test_the_rays_remove_the_near_field_bias(depth_noise, bound, view_bound):
    """Note 9's near case on an orbit of 9 views. Without rays, s came out 0.55% high and the views at yaw +10
    and +20 deg 1.7% and 2.2% high. Range noise moves each point along the epipolar line, so the depth and the mask
    were read at the wrong pixel, and the LiDAR sees a face of the box that the camera cannot. Along the rays, for
    these seeds, each view is within 1.2% and s is 0.12% high (0.09% with 1% DA3 noise). Over 30 seed sets s is 0.06%
    low on average (sd 0.11%, -0.28% to +0.17%) and 0.11% low with 1% DA3 noise (sd 0.11%, -0.28% to +0.19%),
    against 0.7% high without rays. With noise in DA3's depth at each pixel, the first sample past the surface comes
    early, so the crossing is a line fit over 3 DA3 px. With 2% noise every view stays (a fit over 2 px left 8 here,
    and 6 to 9 over 30 seed sets), but s is less sure: +0.51% here, the highest of the 30 seed sets, and single
    views reach 1.4% over those sets. front_rel counts the rays of the points that the z-buffer keeps, the eroded
    mask's points of the pass without rays."""
    yaws = np.radians([-50, -35, -20, -10, 0, 10, 20, 35, 50])
    old, new = [], []
    for i, a in enumerate(yaws):
        args, ray = near_field_scene(a, i, depth_noise=depth_noise)
        rec = L.view_ratio(*args)[0]
        old.append({"name": f"f{i:05d}", **rec})
        new.append({"name": f"f{i:05d}", **L.follow_rays(*args, ray, rec["s"], L.thresholds())[0]})
    bias = lambda v: v["s"] / 1.25 - 1  # noqa: E731
    c_old, c_new = L.combine(old), L.combine(new)
    assert bias(c_old) > 0.004 and max(map(bias, old)) > 0.015
    assert c_new["ok"] and c_new["views_used"] == 9 and abs(bias(c_new)) < bound, c_new
    assert all(abs(bias(v)) < view_bound for v in new), [round(bias(v), 4) for v in new]
    assert all(1 <= v["passes"] <= 3 and v["front_rel"] < 0.02 for v in new)
    assert [v["rays_mask"] for v in new] == [v["points_mask"] for v in old]
    # The face that only the LiDAR sees: its points are hidden, and more of them at yaw +10 and +20 deg.
    assert min(new[5]["points_hidden"], new[6]["points_hidden"]) > max(v["points_hidden"] for v in new[:5])


@pytest.mark.parametrize("x, crop, grid", [(0.192, (0, 0, 640, 480), (504, 378)), (0.08, (80, 0, 560, 480), (378, 378))])
def test_the_rays_keep_their_twins_at_the_image_edge(x, crop, grid):
    """The near case with the box right of the axis, so the image's right edge (or prep's 1:1 crop's) cuts it on the
    LiDAR's side. The samples hold only the points whose noisy pixel is in the image, so there the points measured
    short are gone, and s came out 0.52% high along the rays. A point now stays only when its twin, mirrored about
    its crossing, also lands in the image and on DA3's grid (the crop: +0.52% when it only had to land in the image).
    Along the rays every point on the grid is visible, hidden or a twin's drop."""
    views = []
    for i, a in enumerate(np.radians([-50, -35, -20, -10, 0, 10, 20, 35, 50])):
        args, ray = near_field_scene(a, i, x=x, crop=crop, grid=grid)
        rec = L.view_ratio(*args)[0]
        views.append({"name": f"f{i:05d}", **L.follow_rays(*args, ray, rec["s"], L.thresholds())[0]})
    c = L.combine(views)
    assert c["ok"] and c["views_used"] == 9 and abs(c["s"] / 1.25 - 1) < 0.003, c
    assert all(v["points_grid"] == v["points_visible"] + v["points_hidden"] + v["points_twin"] for v in views)
    assert all(v["points_twin"] >= 10 for v in views), [v["points_twin"] for v in views]


def test_a_scale_that_puts_the_masks_points_in_free_space_is_scattered():
    """A 6 cm box at 0.2 m before a wall 16 cm behind it, a LiDAR 15 cm beside the camera, and DA3's scale 0.9. Each
    view without rays is scattered, with about the wall's s. Traced at that s, the wall's rays meet the surface and
    the box's rays stay in front of it, so each view looked like a clean candidate, and combine took a scale 98% high.
    No occlusion explains a point in front of the surface. So a view with over 10% of its mask's rays there (30% to
    50% here) is scattered, and combine fails, as without rays. (A view whose s without rays is a mix of the box's and
    the wall's can find the box's along the rays, a right candidate.) With a sparser LiDAR, few rays meet the
    surface, and such views were few_points: combine left them out and blamed the coverage. The rule now comes first
    when the view's mask holds at least 30 rays (rays_mask)."""
    def orbit(density, ray_max_front=L.RAY_MAX_FRONT):
        plain, views = [], []
        for i, a in enumerate(np.radians([-50, -35, -20, -10, 0, 10, 20, 35, 50])):
            args, ray = near_field_scene(a, i, z=0.2, size=(0.06, 0.036, 0.036), wall=0.36, noise=0.02, scale=0.9,
                                         density=density)
            plain.append(L.view_ratio(*args)[0])
            s = plain[-1]["s"]
            rec = L.follow_rays(*args, ray, s, L.thresholds(ray_max_front=ray_max_front))[0] if s else plain[-1]
            views.append({"name": f"f{i:05d}", **rec})
        return plain, views

    plain, on = orbit(3500)
    off = orbit(3500, ray_max_front=1.0)[1]
    assert sum(v["status"] == "scattered" and v["s"] / 0.9 > 1.5 for v in plain) >= 7
    locked = [v for v in on if v["front_rel"] > 0.3]
    assert len(locked) >= 7 and all(v["status"] == "scattered" for v in locked)
    c_off, c_on = L.combine(off), L.combine(on)
    assert c_off["ok"] and c_off["s"] / 0.9 - 1 > 0.9
    assert not c_on["ok"] and c_on["views_used"] <= 2 and c_on["reason"].startswith("the per-view scales disagree")
    sparse = orbit(500)[1]
    gated = [v for v in sparse if v.get("rays_mask", 0) >= 30 and v["front_rel"] > 0.1]
    assert all(v["status"] == "scattered" for v in gated) and any(v["points_valid"] < 30 for v in gated), sparse
    assert all(v["status"] == "few_points" for v in sparse if v.get("rays_mask", 0) < 30 and v["points_valid"] < 30)
    assert not L.combine(sparse)["ok"]


def test_a_dark_box_on_a_dense_scan_shows_its_lock():
    """The lock above on a dense scan (40,000 beams per sr) of a dark box that returns 15% of its beams. Along the
    rays the z-buffer does not run, so the wall's points that the LiDAR sees past the box's edge counted in front_rel
    too: they meet the surface at the wall's scale, and the locks looked clean (front_rel down to 0.07). combine took a
    scale 98% high from 5 views, and did so in 11 of 13 seed sets. front_rel now counts only the points that the
    z-buffer keeps, and combine fails in all 13."""
    views = []
    for i, a in enumerate(np.radians([-50, -35, -20, -10, 0, 10, 20, 35, 50])):
        args, ray = near_field_scene(a, 100 + i, z=0.2, size=(0.06, 0.036, 0.036), wall=0.36, noise=0.02, scale=0.9,
                                     density=40000, keep=0.15)
        rec = L.view_ratio(*args)[0]
        views.append({"name": f"f{i:05d}", **L.follow_rays(*args, ray, rec["s"], L.thresholds())[0]})
        assert views[-1]["rays_mask"] == rec["points_mask"]
    c = L.combine(views)
    assert not c["ok"] and c["views_used"] <= 3, c


def test_each_pass_starts_from_the_last():
    """follow_rays from 5% above the converged s of a near view (yaw +50 deg): the crossings move with s, so one pass
    stays 0.44% off (0.24% to 0.81% over 30 seeds). Three passes, each from the s of the pass before, land within
    0.05%."""
    args, ray = near_field_scene(np.radians(50), 4)
    s0 = L.view_ratio(*args)[0]["s"]
    ref = L.follow_rays(*args, ray, s0, L.thresholds(ray_passes=10))[0]["s"]
    three = L.follow_rays(*args, ray, 1.05 * ref, L.thresholds())[0]
    one = L.follow_rays(*args, ray, 1.05 * ref, L.thresholds(ray_passes=1))[0]
    assert three["passes"] >= 2 and abs(three["s"] / ref - 1) < 5e-4, three
    assert one["passes"] == 1 and abs(one["s"] / ref - 1) > 2e-3, one


def plane_rays(origin, noise=0.0, n=400, seed=0):
    """A 160x120 camera (f 100) before a 40 x 30 cm card at 0.5 m in a plane z = 0.5 + 0.2 x (a wall at 2 m around
    it); DA3's depth (the same grid) is the true depth / 1.25. LiDAR points on the card, seen from origin, with range
    noise along the rays. Returns (uvz, crop, depth, mask, ray, the true points)."""
    w, h, f = 160, 120, 100.0
    K = np.array([[f, 0, w / 2 - 0.5], [0, f, h / 2 - 0.5], [0, 0, 1]])
    v, u = np.mgrid[0:h, 0:w].astype(float)
    x, y = (u - K[0, 2]) / f, (v - K[1, 2]) / f
    z = 0.5 / (1 - 0.2 * x)  # the plane along the camera's rays
    card = (np.abs(x * z) < 0.2) & (np.abs(y * z) < 0.15)
    depth = np.where(card, z, 2.0) / 1.25
    rng = np.random.default_rng(seed)
    X0 = np.zeros((0, 3))
    while len(X0) < n:  # points on the card, as the LiDAR's rays meet the plane z = 0.5 + 0.2 x
        p = np.c_[rng.uniform(-0.18, 0.18, n), rng.uniform(-0.13, 0.13, n)]
        X0 = np.r_[X0, np.c_[p, 0.5 + 0.2 * p[:, 0]]][:n]
    O = np.asarray(origin, float)
    d = X0 - O
    X = O + d * (1 + rng.normal(0, noise, n)[:, None] / np.linalg.norm(d, axis=1)[:, None])
    uu, vv, zz, ok = L.project(X, K, None, None, (w, h))
    assert ok.all()
    return (np.stack([uu, vv, zz], 1), (0, 0, w, h), depth, card,
            {"points": X, "origin": O, "K": K, "D": None, "model": None, "size": (w, h)}, X0)


def test_ray_hits_meet_the_surface_where_the_ray_does():
    """ray_hits on a slanted card: each ray from the LiDAR (12 cm right of the camera) meets s x DA3's depth
    where it meets the card, whatever its range noise. A range far outside the span, or a point that only the
    LiDAR sees, is not a hit."""
    uvz, crop, depth, mask, ray, X0 = plane_rays((0.12, 0.0, 0.0), noise=0.03)
    hit, rho, gu, gv, slope, front = L.ray_hits(ray["points"], ray["origin"], ray, crop, depth, 1.25)
    true = np.linalg.norm(X0 - ray["origin"], axis=1)
    assert hit.mean() > 0.97 and np.abs(rho - true)[hit].max() < 2e-3 and (slope[hit] > 0).all()
    pix = L.project(X0, ray["K"], None, None, ray["size"])
    assert np.hypot(gu - pix[0], gv - pix[1])[hit].max() < 0.5  # the grid is the image here
    # At another s the crossing moves along the ray, by about the depth's change over the slope.
    s2 = L.ray_hits(ray["points"], ray["origin"], ray, crop, depth, 1.25 * 1.01)
    both = hit & s2[0]
    moved = s2[1][both] - rho[both]
    assert (moved > 0).all() and np.allclose(moved, 0.01 * 1.25 * L.bilinear(depth, gu, gv)[both] / slope[both], rtol=0.05)
    # 40% beyond the card's range: outside the +-25% span.
    far = ray["origin"] + (X0 - ray["origin"]) * 1.4
    assert not L.ray_hits(far, ray["origin"], ray, crop, depth, 1.25)[0].any()
    # Points 11 cm behind the card's right edge and 2.5 cm past it, which the LiDAR sees past the edge: the camera
    # sees the card there, and the rays reach them across the edge, behind the card as the camera sees it.
    O = ray["origin"]
    back = np.c_[np.full(20, 0.225), np.linspace(-0.1, 0.1, 20), np.full(20, 0.65)]
    pix = L.project(back, ray["K"], None, None, ray["size"])
    assert pix[3].all() and mask[L.pixel(pix[1]), L.pixel(pix[0])].all()  # the camera sees the card there
    assert not L.ray_hits(back, O, ray, crop, depth, 1.25)[0].any()


def test_view_ratio_along_the_rays():
    """view_ratio with rays on the slanted card: r is the scale that puts each crossing at the measured range, so
    without noise every point gives s exactly, and with a LiDAR at the camera (no baseline) r is z over the depth at
    the point. The rays go row for row with the samples."""
    uvz, crop, depth, mask, ray, _ = plane_rays((0.12, 0.0, 0.0))
    rec, pts = L.view_ratio(uvz, crop, depth, None, mask, ray=ray, s_ref=1.3)
    used = pts["used"]
    assert rec["status"] == "candidate" and rec["points_hidden"] == 0 and rec["points_visible"] == len(uvz)
    assert used.sum() == rec["points_used"] > 300 and np.allclose(pts["r"][used], 1.25, rtol=2e-3)
    uvz0, crop, depth, mask, ray0, _ = plane_rays((0.0, 0.0, 0.0), noise=0.02)
    rec0, pts0 = L.view_ratio(uvz0, crop, depth, None, mask, ray=ray0, s_ref=1.25)
    g = L.source_to_grid(uvz0[pts0["index"], 0], uvz0[pts0["index"], 1], crop, (160, 120))
    ok = np.isfinite(pts0["r"])
    assert np.allclose(pts0["r"][ok], uvz0[pts0["index"], 2][ok] / L.bilinear(depth, *g)[ok], rtol=1e-6)
    with pytest.raises(ValueError, match="the rays have 399 points and the samples 400"):
        L.view_ratio(uvz, crop, depth, None, mask, ray={**ray, "points": ray["points"][1:]}, s_ref=1.25)


def test_the_rays_replace_the_zbuffer_on_a_dense_scan():
    """A dense scan of the slanted card (10000 points, about 2 per DA3 pixel) from a LiDAR 12 cm beside the camera,
    with 3 cm of range noise. Range noise moves the points measured short onto pixels where the card is farther, so
    the z-buffer at the noisy pixel dropped the points measured long near them, and s came out 0.6% low along the
    rays. ray_hits now takes the z-buffer's place, and s is within 0.3% in each view and 0.1% on average."""
    bias = []
    for seed in range(4):
        uvz, crop, depth, mask, ray, _ = plane_rays((0.12, 0.0, 0.0), noise=0.03, n=10000, seed=seed)
        s0 = L.view_ratio(uvz, crop, depth, None, mask)[0]["s"]
        rec = L.follow_rays(uvz, crop, depth, None, mask, ray, s0, L.thresholds())[0]
        assert rec["status"] == "candidate" and rec["points_grid"] == len(uvz), rec
        bias.append(rec["s"] / 1.25 - 1)
    assert max(map(abs, bias)) < 0.003 and abs(np.mean(bias)) < 0.001, bias


def test_ray_hits_do_not_depend_on_the_chunks(monkeypatch):
    """ray_hits traces its rays in chunks. Each ray has its own steps, so a ray's result does not depend on the
    other rays of its chunk. Each chunk's rays all took the steps of its longest ray, so with 2% noise in DA3's depth,
    207 of 3515 rays of a near view changed between hit and no hit when the chunks changed."""
    args, ray = near_field_scene(np.radians(20), 6, depth_noise=0.02)
    out = []
    for chunk in (L.RAY_CHUNK, 10**9, 7 * (L.RAY_STEPS[1] + 1)):
        monkeypatch.setattr(L, "RAY_CHUNK", chunk)
        out.append(L.ray_hits(ray["points"], ray["origin"], ray, args[1], args[2], 1.25))
    for o in out[1:]:
        assert (o[0] == out[0][0]).all() and (o[5] == out[0][5]).all()
        assert np.allclose(o[1], out[0][1], rtol=0, atol=1e-12, equal_nan=True)
    assert out[0][0].sum() > 1500


def test_grid_to_source_inverts_source_to_grid():
    """Each DA3 pixel goes back to the source pixel at its middle: the grid covers the crop box, edge to edge."""
    crop, grid = (40, 10, 600, 430), (140, 105)
    gv, gu = np.mgrid[0:105, 0:140].astype(float)
    u, v = L.grid_to_source(gu, gv, crop, grid)
    a, b = L.source_to_grid(u, v, crop, grid)
    assert np.allclose(a, gu) and np.allclose(b, gv)
    assert L.grid_to_source(-0.5, -0.5, crop, grid) == pytest.approx((39.5, 9.5))
    assert L.grid_to_source(139.5, 104.5, crop, grid) == pytest.approx((599.5, 429.5))


@pytest.mark.parametrize("D, model", [(None, None), ([-0.2, 0.05, 1e-3, -5e-4, 0.01], "plumb_bob"),
                                      ([0.2, -0.05, 1e-3, 1e-3, 0.0, 0.1, 0.0, 0.0], "rational_polynomial"),
                                      ([-0.01, 0.003, -0.002, 0.0005], "equidistant")])
def test_unproject_inverts_project(D, model):
    """Every pixel's ray lands back on the pixel, at any depth, also with skew in K and at the principal point."""
    K, size = np.array([[600.0, 1.5, 320.0], [0.0, 610.0, 230.0], [0.0, 0.0, 1.0]]), (640, 480)
    v, u = np.mgrid[0:480:13, 0:640:13].astype(float)
    u, v = np.r_[u.ravel(), 320.0], np.r_[v.ravel(), 230.0]
    x, y, ok = L.unproject(u, v, K, D, model, size)
    assert ok.all() and abs(x[-1]) < 1e-9 and abs(y[-1]) < 1e-9
    pu, pv, _, seen = L.project(2.5 * np.c_[x, y, np.ones_like(x)], K, D, model, size)
    assert seen.all() and np.hypot(pu - u, pv - v).max() < 0.02


def test_unproject_keeps_a_wide_fisheyes_outer_ring():
    """A wide fisheye converges slowly near 90 degrees from the axis, and a ray at 80 degrees still comes back."""
    K, size = np.array([[300.0, 0.0, 500.0], [0.0, 300.0, 500.0], [0.0, 0.0, 1.0]]), (1000, 1000)
    D = [0.01, -0.002, 0.001, -0.0002]
    th = np.radians([1.0, 30.0, 60.0, 80.0])
    X = np.c_[np.tan(th), np.zeros(4), np.ones(4)]
    u, v, _, seen = L.project(X, K, D, "equidistant", size)
    x, y, ok = L.unproject(u, v, K, D, "equidistant", size)
    assert seen.all() and ok.all() and np.allclose(x, X[:, 0], rtol=1e-3) and np.allclose(y, 0, atol=1e-6)


def test_unproject_drops_pixels_that_do_not_converge(monkeypatch):
    """A barrel lens with k1 -0.3 folds at r 1.05, where the distorted radius is 0.70: a pixel further out has no ray.
    A pixel inside converges, unless the iteration stops too early."""
    K, size, D = np.array([[300.0, 0.0, 320.0], [0.0, 300.0, 240.0], [0.0, 0.0, 1.0]]), (640, 480), [-0.3, 0.0, 0.0, 0.0]
    v, u = np.mgrid[0:480:7, 0:640:7].astype(float)
    u, v = u.ravel(), v.ravel()
    rd = np.hypot(u - 320, v - 240) / 300
    x, y, ok = L.unproject(u, v, K, D, "plumb_bob", size)
    assert ok[rd < 0.5].all() and not ok[rd > 0.72].any()
    pu, pv, _, seen = L.project(np.c_[x, y, np.ones_like(x)][ok], K, D, "plumb_bob", size)
    assert seen.all() and np.hypot(pu - u[ok], pv - v[ok]).max() < 0.02
    monkeypatch.setattr(L, "UNPROJECT_STEPS", 1)
    assert not L.unproject(u, v, K, D, "plumb_bob", size)[2][rd > 0.3].any()


def test_rot90_points_matches_np_rot90():
    a = np.arange(35).reshape(5, 7)
    v, u = np.mgrid[0:5, 0:7]
    for k in range(-1, 5):
        b = np.rot90(a, k)
        u2, v2 = L.rot90_points(u, v, (7, 5), k)
        assert np.array_equal(b[v2.astype(int), u2.astype(int)], a)


KP = np.array([[100.0, 0, 63.5], [0, 100.0, 47.5], [0, 0, 1]])


def test_project_without_distortion_is_pinhole():
    X = np.random.default_rng(1).uniform([-1, -1, 0.5], [1, 1, 3], (200, 3))
    u0, v0 = KP[0, 0] * X[:, 0] / X[:, 2] + 63.5, KP[1, 1] * X[:, 1] / X[:, 2] + 47.5
    inside = (u0 >= -0.5) & (u0 < 127.5) & (v0 >= -0.5) & (v0 < 95.5)
    assert 0 < inside.sum() < len(X)
    for D, model in ((None, None), ([0.0] * 5, "plumb_bob"), ([0.0] * 8, "rational_polynomial"), ([0.0] * 4, "radtan")):
        u, v, z, ok = L.project(X, KP, D, model, (128, 96))
        assert np.allclose(u[ok], u0[ok]) and np.allclose(v[ok], v0[ok]) and np.array_equal(ok, inside)
    u, v, z, ok = L.project([[0, 0, 0.05], [0, 0, -1], [0, 0, 0.11], [-0.641, 0, 1], [-0.639, 0, 1]], KP, None, None,
                            (128, 96))
    assert ok.tolist() == [False, False, True, False, True]  # too near, behind; u = -0.6 is outside, -0.4 inside
    with pytest.raises(ValueError, match="no distortion_model"):
        L.project(X, KP, [0.1, 0, 0, 0, 0], None, (128, 96))
    with pytest.raises(ValueError, match="unknown distortion model"):
        L.project(X, KP, [0.1], "division", (128, 96))


def test_project_distortion_by_hand():
    # plumb_bob at x = 0.2, y = -0.1: r2 = 0.05, radial = 1 - 0.3 r2 + 0.1 r2^2 + 0.01 r2^3 = 0.98525125,
    # x' = x radial + 2 p1 x y + p2 (r2 + 2 x^2) = 0.19675025, y' = y radial + p1 (r2 + 2 y^2) + 2 p2 x y = -0.098375125.
    D = [-0.3, 0.1, 0.001, -0.002, 0.01]
    for X in ([0.2, -0.1, 1.0], [0.4, -0.2, 2.0]):
        u, v, z, ok = L.project([X], KP, D, "plumb_bob", (128, 96))
        assert ok[0] and np.allclose([u[0], v[0]], [83.175025, 37.6624875]) and z[0] == X[2]
    # rational_polynomial with k4 = 0.05: radial divided by 1 + 0.05 r2 = 1.0025.
    u, v, _, _ = L.project([[0.2, -0.1, 1.0]], KP, D + [0.05, 0.0, 0.0], "rational_polynomial", (128, 96))
    assert np.allclose([u[0], v[0]], [83.12588528678305, 37.68705735660848])
    # equidistant at r = 0.5: theta = atan(0.5) = 0.4636476, theta_d = theta (1 + k1 theta^2 + k2 theta^4).
    for D, at in (([0.0] * 4, (109.86476090008061, 91.31885654004836, 84.59180872006449)),
                  ([0.1, 0.01, 0.0, 0.0], (110.88288596878951, 91.9297315812737, 85.4063087750316))):
        u, v, _, ok = L.project([[0.5, 0.0, 1.0], [0.3, 0.4, 1.0]], KP, D, "equidistant", (128, 96))
        assert ok.all() and np.allclose([u[0], v[0], u[1], v[1]], [at[0], 47.5, at[1], at[2]])


def test_project_fold_guard():
    # k1 = -0.5 folds x = 1.5 (pinhole u = 213.5, far right) back to x' = 1.5 (1 - 0.5 x 2.25) = -0.1875.
    xd, _ = L.distort(np.array([1.5]), np.array([0.0]), [-0.5, 0, 0, 0, 0], "plumb_bob")
    assert np.isclose(100 * xd[0] + 63.5, 44.75)  # inside the image
    u, v, z, ok = L.project([[1.5, 0.0, 1.0], [0.5, 0.0, 1.0]], KP, [-0.5, 0, 0, 0, 0], "plumb_bob", (128, 96))
    assert ok.tolist() == [False, True] and np.isclose(u[1], 0.4375 * 100 + 63.5)
    # x (1 - 0.5 x^2) stops increasing at r = sqrt(2/3) = 0.816. x = 0.85 is inside the grown image (pinhole
    # u = 148.5 < 153.1) but folds to u = 117.8, the pixel of x = 0.77; the corner point (r = 1.06) folds too.
    assert abs(L.fold_limit([-0.5, 0, 0, 0, 0], "plumb_bob", 2.0) - np.sqrt(2 / 3)) < 1e-3
    u, v, z, ok = L.project([[0.85, 0.0, 1.0], [0.85, 0.63, 1.0], [0.8, 0.0, 1.0]], KP, [-0.5, 0, 0, 0, 0], "plumb_bob",
                            (128, 96))
    assert ok.tolist() == [False, False, True]
    assert L.fold_limit([0.1, 0.01, 0, 0, 0], "plumb_bob", 5.0) == np.inf and L.fold_limit(None, None, 5.0) == np.inf


def test_project_wide_fisheye_keeps_its_outer_ring():
    # A 848x800 fisheye, f = 286: 75 deg off the axis lands 361 px from the centre, inside the image, while
    # its pinhole pixel (tan 75 deg = 3.73, 1067 px) is far outside any grown image.
    Kf = np.array([[286.0, 0, 423.5], [0, 286.0, 399.5], [0, 0, 1]])
    D = [-0.01, 0.05, -0.05, 0.01]
    th = np.radians([30.0, 60.0, 75.0, 85.0])
    X = np.stack([np.sin(th), np.zeros(4), np.cos(th)], 1)
    u, v, z, ok = L.project(X, Kf, D, "equidistant", (848, 800))
    t2 = th * th
    thd = th * (1 + t2 * (D[0] + t2 * (D[1] + t2 * (D[2] + t2 * D[3]))))
    assert ok.tolist() == [True, True, True, False]  # 85 deg lands 424.9 px out: off the right edge
    assert np.allclose(u[:3], 423.5 + 286 * thd[:3]) and np.allclose(v[:3], 399.5)
    # theta (1 - 0.5 theta^2) stops increasing at 46.8 deg: 60 deg would fold to the pixel of about 28 deg.
    u, v, z, ok = L.project([[np.tan(np.radians(30)), 0, 1], [np.tan(np.radians(60)), 0, 1]], KP, [-0.5, 0, 0, 0],
                            "equidistant", (128, 96))
    assert ok.tolist() == [True, False]


@pytest.mark.parametrize("at", [1.0, 3.0])  # the tolerance is 3% plus 9 cm: 12 cm behind at 1 m, 18 cm at 3 m
def test_zbuffer_drops_points_behind_a_foreground_plane(at):
    v, u = np.mgrid[0:10, 0:6]  # a plane at z = at (to 1.01 at) over columns 0..5
    iu, iv, z = u.ravel(), v.ravel(), at * (1.0 + 0.01 * (u.ravel() % 2))
    iu = np.r_[iu, 3, 6, 9, 2, 2]
    iv = np.r_[iv, 4, 4, 4, 7, 7]
    tol = 0.03 * at + 0.09
    z = np.r_[z, 3 * at, 3 * at, 3 * at, at + tol - 0.01, at + tol + 0.01]
    keep = L.zbuffer(iu, iv, z, (10, 12))
    assert keep[:60].all()  # the plane
    assert keep[60:].tolist() == [False, False, True, True, False]  # behind it, next to its edge, clear; 1 cm within
    # and beyond the tolerance
    assert L.zbuffer(iu, iv, z, (10, 12), abs_tol=0.0)[60:].tolist() == [False, False, True, False, False]


def test_view_ratio_erodes_the_mask_and_drops_low_conf():
    from scipy.ndimage import distance_transform_edt

    mask = np.zeros((H, W), bool)
    mask[10:30, 20:40] = True
    conf = np.ones((H, W))
    conf[10:14, 20:40] = 0.1  # 20% of the mask: under the 30th percentile
    depth = np.full((H, W), 2.0)
    depth[(mask & (distance_transform_edt(mask) <= 1)) | (conf < 1)] = 1.0  # wrong DA3 depth on the rim and at low conf
    v, u = np.mgrid[0:H, 0:W]
    uvz = np.stack([u.ravel(), v.ravel(), np.full(u.size, 2.5)], 1)  # the source frame is the grid here
    rec, pts = L.view_ratio(uvz, (0, 0, W, H), depth, conf, mask)
    assert rec["erode_px"] == 1 and rec["conf_min"] == 1.0 and rec["points_mask"] == 18 * 18
    assert rec["points_used"] == 15 * 18 and rec["s"] == 1.25 and rec["iqr_rel"] == 0 and rec["status"] == "candidate"
    assert pts["used"].sum() == 270 and len(pts["u"]) == H * W

    small = np.zeros((H, W), bool)
    small[20:23, 30:33] = True  # eroding 1 px keeps 1 of 9 px: no erosion
    rec, _ = L.view_ratio(uvz, (0, 0, W, H), np.full((H, W), 2.0), None, small)
    assert rec["erode_px"] == 0 and rec["points_used"] == 9 and rec["status"] == "few_points" and rec["s"] == 1.25
    assert L.view_ratio(uvz, (0, 0, W, H), depth, conf, np.zeros((H, W), bool))[0]["status"] == "no_mask"
    rec, _ = L.view_ratio(np.zeros((0, 3)), (0, 0, W, H), depth, conf, mask)
    assert rec["status"] == "no_samples" and rec["s"] is None


def test_view_ratio_takes_the_conf_percentile_over_the_whole_mask():
    from scipy.ndimage import distance_transform_edt

    mask = np.zeros((H, W), bool)
    mask[10:30, 20:40] = True
    inner = distance_transform_edt(mask) > 1  # the mask eroded by 1 px
    conf = np.zeros((H, W))
    conf[mask] = 0.1  # the rim: 19% of the mask
    conf[inner] = np.random.default_rng(0).permutation(np.linspace(0.5, 1.0, inner.sum()))
    v, u = np.mgrid[0:H, 0:W]
    uvz = np.stack([u.ravel(), v.ravel(), np.full(u.size, 2.5)], 1)
    rec, _ = L.view_ratio(uvz, (0, 0, W, H), np.full((H, W), 2.0), conf, mask)
    p = np.percentile(conf[mask], 30)  # over the eroded mask it would be higher and drop more points
    assert rec["erode_px"] == 1 and rec["conf_min"] == round(p, 4) and p < np.percentile(conf[inner], 30)
    assert rec["points_used"] == (inner & (conf >= p)).sum() == 280


def test_view_ratio_keeps_each_points_row():
    """points["index"] is each returned point's row in uvz, past rows that are not finite, not in front, off the
    grid or hidden behind a nearer point; index[used] are the rows that the scale used."""
    depth = np.full((H, W), 2.0)
    depth[25, 40] = np.nan  # no DA3 depth there: visible, not used
    uvz = np.array([[10, 10, 2.5], [np.nan, 10, 2.5], [11, 10, -1.0], [12, 10, 0.0], [W + 5, 10, 2.5],
                    [20, 20, 2.5], [20, 20, 5.0], [30, 25, 2.5], [40, 25, 2.5]])
    rec, pts = L.view_ratio(uvz, (0, 0, W, H), depth, None, np.ones((H, W), bool))
    assert pts["index"].tolist() == [0, 5, 7, 8] and pts["index"][pts["used"]].tolist() == [0, 5, 7]
    assert np.array_equal(np.stack([pts["u"], pts["v"]], 1), uvz[pts["index"], :2])
    assert (rec["points"], rec["points_grid"], rec["points_visible"], rec["points_used"]) == (6, 5, 4, 3)
    _, none = L.view_ratio(np.zeros((0, 3)), (0, 0, W, H), depth, None, np.ones((H, W), bool))
    assert none["index"].tolist() == []


def test_weighted_median_ties():
    assert L.weighted_median([0, 1, 2], [0.3, 0.1, 0.2]) == 0.5  # half the weight is reached exactly at 0
    assert L.weighted_median([0, 1, 2], [0.1, 0.2, 0.3]) == 1.5
    assert L.weighted_median([2, 0, 1], [1, 1, 1]) == 1.0 and L.weighted_median([5.0], [3.0]) == 5.0


def test_combine_weights_are_capped_square_roots():
    def views(*pairs):
        return [{"s": s, "points_used": n, "status": "candidate"} for s, n in pairs]

    # Weights sqrt(min(n, 2000)): 10, 20, 20 and 30, then at most the median weight (20): 10, 20, 20, 20. 1.03 is
    # their median; with equal weights it would lie between 1.02 and 1.03.
    c = L.combine(views((1.0, 100), (1.02, 400), (1.03, 400), (1.04, 900)))
    assert c["ok"] and np.isclose(c["s"], 1.03) and c["views_used"] == 4
    assert np.isclose(L.combine(views((1.0, 400), (1.02, 400), (1.03, 400), (1.04, 400)))["s"], np.sqrt(1.02 * 1.03))
    # Weights sqrt(2000), sqrt(1000), sqrt(1000), then at most sqrt(1000) each: 1.03 is the median.
    c = L.combine(views((1.0, 8000), (1.03, 1000), (1.04, 1000)))
    assert c["ok"] and np.isclose(c["s"], 1.03) and c["views_used"] == 3


def test_combine_one_dense_view_cannot_outvote_the_others():
    """A view with many points (a near view of a rosbag) weighs no more than the median view. Before, a view with
    more than half the weight was the median alone and its MAD was 0, so every other view became an outlier: one
    view of 2000 points at 1.0 against five of 79 points at 1.06 failed, with 80 points s was 1.03 and with 81 it
    was 1.06. Within the 5% cut the dense view's s won over the five that agree."""
    def views(*pairs):
        return [{"s": s, "points_used": n, "status": "candidate"} for s, n in pairs]

    for n in (79, 80, 81):
        vs = views((1.0, 2000), *[(1.06, n)] * 5)
        c = L.combine(vs)
        assert c["ok"] and np.isclose(c["s"], 1.06) and [v["status"] for v in vs] == ["outlier"] + ["used"] * 5, n
        vs = views((1.0, 2000), *[(1.04, n)] * 5)
        c = L.combine(vs)
        assert c["ok"] and np.isclose(c["s"], 1.04) and c["views_used"] == 6, n


def test_combine_needs_half_of_the_views_with_points():
    def views(*pairs, status="candidate"):
        return [{"s": s, "points_used": n, "status": status} for s, n in pairs]

    vs = views((1.0, 500), (1.01, 500), (0.99, 500)) + views(*[(1.0, 500)] * 4, status="scattered")
    c = L.combine(vs)
    assert not c["ok"] and c["reason"].startswith("the per-view scales disagree: 3 of the 7 views with LiDAR points "
                                                  "agree (4 scattered, 0 outliers) and at least 4 must")
    # Four dense views agree; the other five disagree, four of them with few points (the median weight is a dense
    # view's, so the four dense views outweigh the rest).
    vs = views(*[(1.0, 2000)] * 4, (1.5, 2000), (0.6, 30), (1.4, 30), (0.7, 30), (2.0, 30))
    c = L.combine(vs)
    assert not c["ok"] and c["reason"].startswith("the per-view scales disagree: 4 of the 9 views with LiDAR points "
                                                  "agree (0 scattered, 5 outliers) and at least 5 must")


def test_combine_outlier_cut_uses_the_normal_mad():
    # ln s_i: median 0, MAD 0.06, cut 3 x 1.4826 x 0.06 = 0.267. 0.22 is inside it (but beyond 3 MAD = 0.18).
    x = [0.0, 0.04, -0.04, 0.06, -0.06, 0.22, -0.07]
    vs = [{"s": float(np.exp(a)), "points_used": 100, "status": "candidate"} for a in x]
    c = L.combine(vs)
    assert [v["status"] for v in vs] == ["used"] * 7 and np.isclose(c["cut_rel"], np.expm1(3 * 1.4826 * 0.06), atol=1e-5)
    assert np.isclose(c["mad_rel"], np.expm1(0.06), atol=1e-5)


def test_combine_weights_and_checks():
    def views(*pairs):
        return [{"s": s, "points_used": n, "status": "candidate"} for s, n in pairs]

    vs = views((1.0, 10000), (1.02, 100), (1.03, 100))  # weights sqrt(2000), 10, 10, then at most 10 each
    c = L.combine(vs)
    assert c["ok"] and np.isclose(c["s"], 1.02) and c["views_used"] == 3 and [v["status"] for v in vs] == ["used"] * 3
    vs = views((1.0, 100), (1.01, 100), (0.99, 100), (1.3, 100))
    c = L.combine(vs)
    assert c["ok"] and np.isclose(c["s"], 1.0) and vs[3]["status"] == "outlier" and c["cut_rel"] == 0.05
    c = L.combine(views((1.0, 100), (1.0, 100)))
    assert not c["ok"] and c["reason"].startswith("LiDAR points cover the object in only 2 of 2 views")
    assert L.combine(views((1.0, 100), (1.0, 100)), min_views=2)["ok"]


def test_estimate_recovers_the_scale(tmp_path):
    """Without rays (as the CLI runs it), the record has the version of the estimator without them, a Stray
    capture's, whatever the source. A bag's version would mark a scale found without rays as current."""
    pool, samples = lidar_pool(tmp_path)
    rec = L.estimate(pool, samples, check_dir=tmp_path / "check")
    assert rec["ok"] and rec["reason"] is None and abs(rec["s"] / 1.25 - 1) < 0.005
    assert rec["version"] == L.VERSIONS["stray"] == 2
    assert rec["da3"] == {"process_res": 504, "grid": [W, H]} and rec["warnings"] == []
    assert [v["status"] for v in rec["views"]] == ["used"] * 8 and [v["frame"] for v in rec["views"]] == list(range(0, 80, 10))
    assert min(v["points_used"] for v in rec["views"]) > 300 and rec["combine"]["views_used"] == 8
    assert rec["combine"]["spread_rel"] < 0.005 and rec["combine"]["thresholds"]["min_points"] == 30
    json.dumps(rec)  # plain JSON types
    for v in rec["views"]:
        assert Image.open(tmp_path / "check" / f"{v['name']}.jpg").size == (640, 480)
    few = L.estimate(pool, samples, min_points=601)  # each view has 600 valid points
    assert few["reason"].startswith("LiDAR points cover the object in only 0 of 8")
    with pytest.raises(TypeError, match="min_point"):
        L.estimate(pool, samples, min_point=10)
    # points_out gets every view's points, with their rows in the samples; the record stays the same.
    pts = {}
    again = L.estimate(pool, samples, points_out=pts)
    assert {**again, "seconds": None} == {**rec, "seconds": None}
    assert sorted(pts) == sorted(v["name"] for v in rec["views"])
    for v in rec["views"]:
        p = pts[v["name"]]
        assert p["used"].sum() == v["points_used"] and len(p["index"]) == v["points_visible"]
        assert np.array_equal(np.stack([p["u"], p["v"]], 1), samples[v["name"]][p["index"], :2])
        assert p["depth"].shape == (H, W) and len(p["crop"]) == 4  # the lidar stage need not read them again


def test_estimate_follows_the_rays(tmp_path):
    """estimate with rays (here a LiDAR at the camera, so r is z over the depth at the point): each view with a scale
    goes on along its rays, and a view without one (no samples) has passes 0. Views without rays have neither
    passes nor points_hidden. The rays go row for row with the samples."""
    pool, samples = lidar_pool(tmp_path, no_samples=(7,))
    Ki = np.linalg.inv(K_SRC)
    cam = {"origin": [0.0, 0.0, 0.0], "K": K_SRC, "D": None, "model": None, "size": SRC}
    rays = {n: {**cam, "points": a[:, 2:] * (np.c_[a[:, :2], np.ones(len(a))] @ Ki.T)} for n, a in samples.items()}
    rays["f00070"] = {**cam, "points": np.zeros((0, 3))}
    rec = L.estimate(pool, samples, rays=rays)
    assert rec["ok"] and abs(rec["s"] / 1.25 - 1) < 0.005 and rec["combine"]["views_used"] == 7
    assert rec["version"] == L.VERSIONS["rosbag"] == 3
    views = rec["views"]
    assert all(1 <= v["passes"] <= 3 and v["points_hidden"] >= 0 for v in views[:7])
    assert views[7]["status"] == "no_samples" and views[7]["passes"] == 0 and "points_hidden" not in views[7]
    assert rec["combine"]["thresholds"]["ray_span"] == L.RAY_SPAN
    plain = L.estimate(pool, samples, rays={n: r for n, r in rays.items() if n != "f00000"})
    assert "passes" not in plain["views"][0] and "points_hidden" not in plain["views"][0] and plain["views"][1]["passes"]
    bad = {**rays, "f00000": {**rays["f00000"], "points": rays["f00000"]["points"][1:]}}
    with pytest.raises(ValueError, match="they go row for row"):
        L.estimate(pool, samples, rays=bad)


def test_estimate_leaves_out_outliers_and_odd_views(tmp_path):
    pool, samples = lidar_pool(tmp_path, n=10, factors=[1, 1, 1, 1, 1, 1, 1.5, 1.5, 1, 1], step=(8,), empty_mask=(5,),
                               no_samples=(9,))
    rec = L.estimate(pool, samples)
    st = [v["status"] for v in rec["views"]]
    assert st == ["used"] * 5 + ["no_mask", "outlier", "outlier", "scattered", "no_samples"]
    step = rec["views"][8]  # two halves of about the same size: the trim drops one, about half the valid points
    assert rec["ok"] and abs(rec["s"] / 1.25 - 1) < 0.005 and 0.4 < 1 - step["points_used"] / step["points_valid"] <= 0.5
    c = rec["combine"]
    assert (c["views_with_points"], c["views_used"], c["outliers"], c["scattered"]) == (8, 5, 2, 1)
    assert any("f00060: its scale 1.87" in w and "+50%" in w for w in rec["warnings"])
    assert any("no LiDAR samples in 1 of 10 views: f00090" in w for w in rec["warnings"])


def test_estimate_names_samples_that_match_no_view(tmp_path):
    pool, samples = lidar_pool(tmp_path)
    rec = L.estimate(pool, {**samples, "f99999": samples["f00000"]})
    assert rec["ok"] and rec["warnings"] == [
        "LiDAR samples for frames that are not pool views: f99999 (pool views are named like f00012)"]
    rec = L.estimate(pool, {str(int(k[1:])): a for k, a in samples.items()})  # "0", "10", ...
    assert not rec["ok"] and rec["reason"].startswith(
        "none of the LiDAR samples' frame names (0, 10, 20, 30, 40 and 3 more) is a pool view")


def test_check_image_shows_points_off_the_mask_in_colour(tmp_path):
    Image.new("RGB", (64, 48), (120, 120, 120)).save(tmp_path / "img.png")
    mask = np.zeros((48, 64), bool)
    mask[16:32, 24:40] = True
    pts = {"u": np.array([5.0, 32.0, 58.0]), "v": np.array([5.0, 24.0, 40.0]), "r": np.array([1.5, 1.0, 0.6]),
           "used": np.array([False, True, False])}
    L.check_image(tmp_path / "img.png", mask, (0, 0, 64, 48), pts, 1.0, tmp_path / "c.jpg")
    a = np.asarray(Image.open(tmp_path / "c.jpg"), int)
    assert a.shape == (480, 640, 3)
    red, blue, white = a[55:57, 55:57], a[405:407, 585:587], a[244:247, 324:327]  # pixel 10 u + 4.5 at 10x
    assert (red[..., 0] - red[..., 1] > 80).all() and (blue[..., 2] - blue[..., 0] > 80).all()
    assert (white > 200).all() and a[100, 100].max() < 90  # the background is dimmed


def test_estimate_fails_with_too_few_views_and_the_summary_says_why(tmp_path):
    pool, samples = lidar_pool(tmp_path, few=(2,), no_samples=(3, 4, 5, 6, 7))
    rec = L.estimate(pool, samples, tmp_path / "check")
    assert not rec["ok"] and [v["status"] for v in rec["views"]] == ["used", "used", "few_points"] + ["no_samples"] * 5
    assert "LiDAR points cover the object in only 2 of 8 views" in rec["reason"]
    assert len(list((tmp_path / "check").glob("*.jpg"))) == 8
    assert re.search(r"f00020: few_points, \d of 10 points$", "\n".join(L.summary(rec)), re.M)


def test_estimate_fails_when_views_disagree(tmp_path):
    pool, samples = lidar_pool(tmp_path, n=6, step=(2, 3, 4), no_samples=(5,))
    rec = L.estimate(pool, samples)
    assert not rec["ok"] and rec["reason"].startswith(
        "the per-view scales disagree: 2 of the 5 views with LiDAR points agree (3 scattered, 0 outliers) and at least 3 must")


def test_estimate_fails_on_spread(tmp_path):
    pool, samples = lidar_pool(tmp_path, factors=[0.85, 1.0, 1.15, 0.9, 1.1, 1.2, 0.95, 1.05])
    rec = L.estimate(pool, samples)
    assert not rec["ok"] and rec["combine"]["views_used"] == 8 and rec["combine"]["spread_rel"] > 0.08
    assert rec["reason"].startswith("the per-view scales spread by 12.")


def test_estimate_fails_far_from_da3(tmp_path):
    pool, samples = lidar_pool(tmp_path, factors=[2.4] * 8)
    rec = L.estimate(pool, samples)
    assert not rec["ok"] and abs(rec["s"] / 3 - 1) < 0.005
    assert rec["reason"] == ("the LiDAR scale 3.00 is far from Depth Anything 3's metric estimate; "
                             "check T_cam_lidar (is it T_lidar_cam?) and the units")


def test_the_reasons_fit_the_source(tmp_path):
    """Each failed check's reason names the likely causes of the source. A bag's name the time window, a time offset
    and T_cam_lidar. A Stray capture has neither: its depth is aligned with the color camera and paired with its
    frame by name, so its reasons name the phone's depth, the object and the masks."""
    def views(*pairs, status="candidate"):
        return [{"s": s, "points_used": n, "status": status} for s, n in pairs]

    cases = {  # the views that fail each check
        "coverage": lambda: views((1.0, 100), (1.0, 100)),
        "agreement": lambda: views((1.0, 500), (1.01, 500), (0.99, 500)) + views(*[(1.0, 500)] * 4, status="scattered"),
        "spread": lambda: views(*[(float(np.exp(x)), 100) for x in (0.0, 0.1, -0.1, 0.12, -0.12, 0.1, -0.1)]),
        "range": lambda: views(*[(3.0, 100)] * 4)}
    facts = {"coverage": "LiDAR points cover the object in only 2 of 2 views (at least 3 are needed); ",
             "agreement": "the per-view scales disagree: 3 of the 7 views with LiDAR points agree (4 scattered, "
                          "0 outliers) and at least 4 must; ",
             "spread": "the per-view scales spread by 10.4%, more than 8%; ",
             "range": "the LiDAR scale 3.00 is far from Depth Anything 3's metric estimate; "}
    bag = {"coverage": "the object may be outside the LiDAR's view, or the time window or T_cam_lidar is wrong (see "
                       "the check images)",
           "agreement": "look for wrong masks, a time offset or a wrong T_cam_lidar in the check images",
           "spread": "look for a time offset or wrong masks in the check images",
           "range": "check T_cam_lidar (is it T_lidar_cam?) and the units"}
    stray = {"coverage": "the phone's depth may have low confidence on the object, the object may be small or far "
                         "away, or the masks may miss it (see the check images)",
             "agreement": "look for wrong masks, or a shiny or dark object whose depth the phone gets wrong, in the "
                          "check images",
             "spread": "look for wrong masks, or a shiny or dark object whose depth the phone gets wrong, in the check "
                       "images",
             "range": "check that the depth images hold millimeters, as Stray Scanner writes them"}
    for check, make in cases.items():
        assert L.combine(make())["reason"] == L.combine(make(), source="rosbag")["reason"] == facts[check] + bag[check]
        assert L.combine(make(), source="stray")["reason"] == facts[check] + stray[check]
    # The stage passes its source to estimate.
    pool, samples = lidar_pool(tmp_path)
    few = L.estimate(pool, samples, min_points=601, source="stray")
    assert few["reason"] == ("LiDAR points cover the object in only 0 of 8 views (at least 3 are needed); "
                             + stray["coverage"])


# Calibration files.
R_TEST = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]) @ np.array(
    [[np.cos(0.1), -np.sin(0.1), 0.0], [np.sin(0.1), np.cos(0.1), 0.0], [0.0, 0.0, 1.0]])
T_TEST = np.vstack([np.hstack([R_TEST, [[0.05], [-0.1], [0.02]]]), [0, 0, 0, 1]])
K_TEST = [[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]


def calib(T=T_TEST, key="T_cam_lidar", **extra):
    return "\n".join([f"{key}: {json.dumps(np.asarray(T).tolist())}"] + [f"{k}: {json.dumps(v)}" for k, v in extra.items()])


def test_read_calibration_canonical_yaml_and_json():
    extra = {"camera_axes": "optical", "time_offset_s": 0.02, "K": K_TEST, "D": [-0.1, 0.01, 0.0, 0.0, 0.0],
             "distortion_model": "plumb_bob", "image_size": [640, 480]}
    c = L.read_calibration(calib(**extra), "rig.yaml")
    assert np.allclose(c["T_cam_lidar"], T_TEST, atol=1e-12) and c["given_as"] == "T_cam_lidar"
    assert (c["camera_axes"], c["time_offset_s"], c["K"], c["D"], c["distortion_model"], c["image_size"]) == (
        "optical", 0.02, K_TEST, [-0.1, 0.01, 0.0, 0.0, 0.0], "plumb_bob", [640, 480])
    assert L.read_calibration(json.dumps({"T_cam_lidar": T_TEST.tolist(), **extra}), "rig.json") == c
    assert L.read_calibration(calib(**extra).encode(), "rig.yml") == c
    bare = L.read_calibration(calib(), "rig.yaml")
    assert (bare["camera_axes"], bare["time_offset_s"], bare["K"], bare["D"], bare["distortion_model"]) == (
        "optical", None, None, None, None)
    # An offset of 0 is given (the header clocks are one); a null one is not.
    assert L.read_calibration(calib(time_offset_s=0), "rig.yaml")["time_offset_s"] == 0.0
    assert L.read_calibration(calib(time_offset_s=None), "rig.yaml")["time_offset_s"] is None


def test_read_calibration_aliases():
    def T_of(text, name="c.yaml"):
        return np.array(L.read_calibration(text, name)["T_cam_lidar"])

    assert np.allclose(T_of(calib(np.linalg.inv(T_TEST), "T_lidar_cam")), T_TEST)
    assert np.allclose(T_of(calib(T_TEST.ravel())), T_TEST)
    data = ", ".join(f"{x:.17g}" for x in T_TEST.ravel())
    opencv = (f"%YAML:1.0\n---\nT_cam_lidar: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: d\n   data: [ {data} ]\n"
              "K: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 600., 0., 320., 0., 610., 240., 0., 0., 1. ]\n")
    c = L.read_calibration(opencv, "calib.yaml")
    assert np.allclose(c["T_cam_lidar"], T_TEST) and c["K"] == K_TEST
    livo = f"Rcl: {json.dumps(R_TEST.ravel().tolist())}\nPcl: [0.05, -0.1, 0.02]\n"
    c = L.read_calibration(livo)
    assert np.allclose(c["T_cam_lidar"], T_TEST) and c["given_as"] == "Rcl"
    nested = "extrin_calib:\n  extrinsic_T: [0, 0, 0]\n" + "".join("  " + line + "\n" for line in livo.splitlines())
    assert np.allclose(T_of(nested), T_TEST)
    body = T_of(calib(camera_axes="body"))
    assert np.allclose(body[:3], L.R_OPT_LINK @ T_TEST[:3]) and np.allclose(body[3], [0, 0, 0, 1])
    ros = calib(camera_matrix={"rows": 3, "cols": 3, "data": sum(K_TEST, [])}, distortion_model="radtan",
                distortion_coefficients={"rows": 1, "cols": 4, "data": [0.1, 0, 0, 0]}, image_width=640, image_height=480)
    c = L.read_calibration(ros)
    assert (c["K"], c["D"], c["distortion_model"], c["image_size"]) == (K_TEST, [0.1, 0, 0, 0], "plumb_bob", [640, 480])
    assert L.read_calibration(calib(K=[600, 610, 320, 240]))["K"] == K_TEST  # fx, fy, cx, cy
    assert L.read_calibration(calib(D=[0.1, 0, 0, 0], distortion_model="fisheye"))["distortion_model"] == "equidistant"
    assert L.read_calibration(calib(D=[0.1, 0, 0, 0, 0], distortion_model=" Plumb_Bob"))["distortion_model"] == "plumb_bob"
    ros2 = "/**:\n  ros__parameters:\n    extrin_calib:\n" + "".join("      " + line + "\n" for line in livo.splitlines())
    assert np.allclose(T_of(ros2), T_TEST)
    js = json.dumps({"T_cam_lidar": T_TEST.tolist()})
    assert np.allclose(T_of(b"\xef\xbb\xbf" + js.encode(), "c.json"), T_TEST)  # a byte order mark
    assert np.allclose(T_of("\ufeff" + js, "c.json"), T_TEST)


def test_read_calibration_opencv_distortion_without_a_model():
    def cv(n):
        data = ", ".join(f"{x:.17g}" for x in T_TEST.ravel())
        d = ", ".join(["-0.1", "0.01"] + ["0.001"] * (n - 2))
        return (f"%YAML:1.0\n---\nT_cam_lidar: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: d\n   data: [ {data} ]\n"
                f"distortion_coefficients: !!opencv-matrix\n   rows: 1\n   cols: {n}\n   dt: d\n   data: [ {d} ]\n")

    assert L.read_calibration(cv(5))["distortion_model"] == "plumb_bob" and len(L.read_calibration(cv(5))["D"]) == 5
    assert L.read_calibration(cv(8))["distortion_model"] == "rational_polynomial"
    with pytest.raises(ValueError, match="no distortion_model"):  # only OpenCV's own files get a model
        L.read_calibration(cv(5).replace("%YAML:1.0\n", ""))


def test_read_calibration_reorthonormalises_the_rotation():
    T = T_TEST.copy()
    T[:3, :3] += 2e-4 * np.random.default_rng(0).normal(size=(3, 3))
    R = np.array(L.read_calibration(calib(T))["T_cam_lidar"])[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.allclose(R, R_TEST, atol=1e-3)


def with_row(T, row):
    T = np.array(T, float)
    T[3] = row
    return T


@pytest.mark.parametrize("text, name, match", [
    (calib(with_row(T_TEST, [0, 0, 1, 1])), "c.yaml", "last row of T_cam_lidar"),
    (calib(np.diag([1.1, 1.0, 1.0, 1.0])), "c.yaml", "not orthonormal"),
    (calib(np.diag([1.0, 1.0, -1.0, 1.0])), "c.yaml", "reflection"),
    (calib(np.hstack([np.eye(4)[:, :3], [[35.0], [0], [0], [1]]])), "c.yaml", "the translation is 35 m: is it in millimeters"),
    (calib(np.linalg.inv(np.hstack([np.eye(4)[:, :3], [[0], [3.0], [0], [1]]])), "T_lidar_cam"), "c.yaml", "translation is 3 m"),
    (calib(K=[[-600.0, 0, 320], [0, 610, 240], [0, 0, 1]]), "c.yaml", "K must have positive"),
    (calib(K=[600.0, 610, 320]), "c.yaml", "K has 3 numbers"),
    ("K: [600, 610, 320, 240]\n", "c.yaml", "no T_cam_lidar, T_lidar_cam or Rcl and Pcl"),
    (calib() + "\n" + calib(key="T_lidar_cam"), "c.yaml", "give one of them"),
    ("T_cam_lidar: [1, 2\n", "c.yaml", re.escape("not valid YAML: expected ',' or ']', but got '<stream end>' (line 2)")),
    ("{'T_cam_lidar': 1}", "c.json", "not valid JSON"),
    ("- 1\n- 2\n", "c.yaml", "has no keys"),
    (calib(T_TEST.ravel()[:12]), "c.yaml", "T_cam_lidar has 12 numbers; give a 4x4 matrix or 16 numbers"),
    (calib(camera_axes="camera"), "c.yaml", "camera_axes is 'camera'"),
    (calib(D=[0.1, 0, 0, 0, 0]), "c.yaml", "no distortion_model"),
    (calib(D=[0.1], distortion_model="division"), "c.yaml", "unknown distortion model"),
    (calib(D=[0.1, 0, 0, 0, 0.2], distortion_model="equidistant"), "c.yaml", "equidistant takes 4 coefficients"),
    ("Rcl: [1, 0, 0, 0, 1, 0, 0, 0, 1]\n", "c.yaml", "both Rcl and Pcl"),
    ("T_cam_lidar: {rows: 4, cols: 4, data: [1, 0, 0, 0]}\n", "c.yaml", "4 numbers in data for 4x4"),
    ("T_cam_lidar: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, one]]\n", "c.yaml", "not a list of numbers"),
    (calib(image_size=[640.5, 480]), "c.yaml", "image_size is"),
    (calib(time_offset_s="soon"), "c.yaml", "time_offset_s is not a number"),
    (calib(distortion_model="plumb_bob"), "c.yaml", "distortion_model is plumb_bob but D is missing"),
    (calib(intrinsics=[600, 610, 320, 240], distortion_coeffs=[0.1, 0, 0, 0]), "c.yaml",
     "intrinsics and distortion_coeffs \\(Kalibr's names\\); give K"),
])
def test_read_calibration_errors(text, name, match):
    with pytest.raises(ValueError, match=match):
        L.read_calibration(text, name)


def billion_laughs(levels=30):
    """A YAML calibration of a few hundred bytes whose T_cam_lidar is 2^levels numbers once aliases expand."""
    return ("a0: &a0 [0.0, 0.0]\n" + "".join(f"a{i}: &a{i} [*a{i - 1}, *a{i - 1}]\n" for i in range(1, levels + 1))
            + f"T_cam_lidar: *a{levels}\n")


def test_read_calibration_refuses_anchors_aliases_and_deep_nesting():
    """Nested aliases would ask np.asarray for about 2^31 numbers, and deep brackets keep the pure-Python
    parser busy for minutes: both are refused at once, before anything is built. & and * in a value stay
    text."""
    laughs = billion_laughs()
    assert len(laughs) < 1000
    t0 = time.time()
    with pytest.raises(ValueError, match="^rig.yaml uses YAML anchors or aliases \\(& and \\*\\); write the values out$"):
        L.read_calibration(laughs, "rig.yaml")
    for text in (calib().replace("T_cam_lidar: ", "T_cam_lidar: &t "),  # an anchor alone
                 "base: &b {time_offset_s: 0.0}\n<<: *b\n" + calib()):  # a merge key
        with pytest.raises(ValueError, match="anchors or aliases"):
            L.read_calibration(text, "c.yaml")
    deep = "[" * 30000 + "]" * 30000  # under the server's 64 KB
    for text, name in ((deep, "c.yaml"), ("- " * 20000 + "1\n", "c.yaml"), ("a: {" * 5000 + "b: 1" + "}" * 5000, "c.yaml"),
                       (deep, "c.json"), ('{"a": ' * 20000 + "1" + "}" * 20000, "c.json")):
        with pytest.raises(ValueError, match="^c.(yaml|json) nests lists and maps"):
            L.read_calibration(text, name)
    assert time.time() - t0 < 5
    c = L.read_calibration(calib() + '\nnote: "lab & rig *2"\nplain: a&b*c\n', "c.yaml")
    assert np.allclose(c["T_cam_lidar"], T_TEST)
    nested = "/**:\n  ros__parameters:\n    T_cam_lidar: " + json.dumps(T_TEST.tolist()) + "\n"
    assert np.allclose(L.read_calibration(nested)["T_cam_lidar"], T_TEST)  # 4 levels, as real files nest


def test_read_calibration_without_ruamel(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "ruamel", None)
    monkeypatch.setitem(sys.modules, "ruamel.yaml", None)
    try:
        import yaml  # noqa: F401
    except ImportError:
        with pytest.raises(ValueError, match="needs ruamel.yaml or PyYAML"):
            L.read_calibration(calib())
        assert np.allclose(L.read_calibration(json.dumps({"T_cam_lidar": T_TEST.tolist()}), "c.json")["T_cam_lidar"], T_TEST)
    else:  # PyYAML's events: the same refusals
        assert np.allclose(L.read_calibration(calib())["T_cam_lidar"], T_TEST)
        with pytest.raises(ValueError, match="anchors or aliases"):
            L.read_calibration(billion_laughs())
        with pytest.raises(ValueError, match="nests lists and maps"):
            L.read_calibration("[" * 30000 + "]" * 30000)


def test_undistort_map_sends_each_pinhole_pixel_to_its_fisheye_pixel():
    """A point's pinhole pixel (K_out), looked up in the map, lands on the pixel where the fisheye camera sees it."""
    W, H = 320, 260
    K = np.array([[150.0, 0.2, 161.0], [0.0, 149.0, 128.5], [0.0, 0.0, 1.0]])
    D = [0.02, -0.01, 0.003, -0.0005]
    K_out = L.pinhole_like(K, (W, H))
    assert np.allclose(K_out, [[149.5, 0, 159.5], [0, 149.5, 129.5], [0, 0, 1]])
    us, vs = L.undistort_map(K, D, "equidistant", (W, H), K_out, (W, H))
    assert us.shape == vs.shape == (H, W) and us.dtype == np.float32
    rng = np.random.default_rng(3)
    X = np.c_[rng.uniform(-0.8, 0.8, 200), rng.uniform(-0.7, 0.7, 200), np.ones(200)] * rng.uniform(0.5, 3, (200, 1))
    pu, pv = K_out[0, 0] * X[:, 0] / X[:, 2] + K_out[0, 2], K_out[1, 1] * X[:, 1] / X[:, 2] + K_out[1, 2]
    fu, fv, _, ok = L.project(X, K, D, "equidistant", (W, H))
    inside = ok & (pu > 1) & (pu < W - 2) & (pv > 1) & (pv < H - 2)
    assert inside.sum() > 150
    mu = L.bilinear(us.astype(float), pu[inside], pv[inside])
    mv = L.bilinear(vs.astype(float), pu[inside], pv[inside])
    assert np.abs(mu - fu[inside]).max() < 0.05 and np.abs(mv - fv[inside]).max() < 0.05
    # The pinhole's centre is the fisheye's principal point, and its corners reach past the fisheye's field: NaN.
    assert abs(us[H // 2, W // 2] - L.project([[0.0, (H // 2 - 129.5) / 149.5, 1.0]], K, D,
                                                        "equidistant", (W, H))[0][0]) < 0.6
    wide = L.pinhole_like(np.diag([40.0, 40.0, 1.0]) + [[0, 0, 160], [0, 0, 130], [0, 0, 0]], (W, H))
    us2, _ = L.undistort_map(K, D, "equidistant", (W, H), wide, (W, H))
    assert np.isnan(us2[0, 0]) and np.isfinite(us2[H // 2, W // 2])


def test_remap_samples_bilinearly_and_blacks_out_the_rest():
    img = (np.arange(6 * 8 * 3) % 251).astype(np.uint8).reshape(6, 8, 3)
    v, u = np.mgrid[0:6, 0:8].astype(np.float32)
    assert np.array_equal(L.remap(img, u, v), img)  # the identity
    out = L.remap(img, u + 0.5, v)
    assert np.array_equal(out[:, :7], np.rint((img[:, :7].astype(float) + img[:, 1:].astype(float)) / 2).astype(np.uint8))
    assert (out[:, 7] == 0).all()  # past the last pixel centre
    gray = L.remap(img[..., 0], np.full((2, 2), np.nan, np.float32), np.zeros((2, 2), np.float32))
    assert gray.shape == (2, 2) and (gray == 0).all()
