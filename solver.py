"""Local CT ink inference using a dip field and the frozen Reader v4.
All dimensions use a ZYX convention with zero-based voxel centres.
See README for origin, assumptions, tests and limitations. No training here.
"""

import numpy as np
from pathlib import Path
from functools import lru_cache
import hashlib
import urllib.request
import torch
import torch.nn.functional as F
from tiling import choose_frame

torch.set_num_threads(3)
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
URL = "https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth"
SHA = "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"


def check_weights(p):
    p = Path(p)
    if not p.exists():
        import tempfile

        p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as t:
            tmp = Path(t.name)
        try:
            urllib.request.urlretrieve(URL, tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA:
                raise RuntimeError("Unexpected weight digest")
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)
    if hashlib.sha256(p.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Incorrect weight file")
    return p


def norm(x):
    """Histogram-based per-window median and MAD after percentile clipping."""
    # This is exact for integral uint8 and fewer than 2^24 elements per sample.
    r = x.flatten(1)
    batch, count = r.shape
    hist = torch.zeros((batch, 256), dtype=torch.int32, device=x.device)
    hist.scatter_add_(1, r.long(), torch.ones_like(r, dtype=torch.int32))

    def quant(h, q):
        return (h < q * count).sum(1, keepdim=True)

    cum = hist.cumsum(1, dtype=torch.int32)
    lo, mid, hi = (quant(cum, q) for q in (0.01, 0.5, 0.99))
    bins = torch.arange(256, device=x.device)[None]
    delta = (bins.clamp(lo, hi) - mid).abs()
    dev = torch.zeros_like(hist).scatter_add_(1, delta, hist)
    mad = quant(dev.cumsum(1, dtype=torch.int32), 0.5)
    vals = (r.float().clamp(lo.float(), hi.float()) - mid.float()) / (
        1.4826 * mad.float().clamp(min=1)
    )
    return vals.view_as(x)


class Reference:
    """Inference-only Reader v4. See SOURCES.md for checkpoint and network credits."""

    def __init__(self, checkpoint):
        state = torch.load(check_weights(checkpoint), map_location="cpu", weights_only=True)[
            "model"
        ]
        self.w = {k: v.cuda() for k, v in state.items() if "all_modules" not in k}

    @torch.no_grad()
    def __call__(self, x):
        w = self.w

        def wb(p):
            return (w[p + ".weight"], w.get(p + ".bias"))

        def act(x):
            return F.leaky_relu(x, negative_slope=0.01)

        def bn(x, p):
            return F.instance_norm(x, weight=wb(p)[0], bias=wb(p)[1], eps=1e-5)

        def cv(x, p, s=1, pad=1):
            return bn(F.conv2d(x, *wb(p + ".conv"), stride=s, padding=pad), p + ".norm")

        x = norm(x).unsqueeze(1).contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast("cuda", dtype=torch.float16):
            for j in [0, 3]:
                x = act(
                    bn(
                        F.conv3d(x, *wb("depth_fusion.features." + str(j)), padding=1),
                        "depth_fusion.features." + str(j + 1),
                    )
                )
            att = F.conv3d(x, *wb("depth_fusion.attention_logits")).float().softmax(2)
            x = torch.cat([(x * att.to(x.dtype)).sum(2), x.amax(2)], 1)
            enc = "network.shared_encoder."
            x = act(cv(x, enc + "stem.convs.0"))
            skips = []
            for i, n in enumerate([1, 3, 4, 6, 6, 6]):
                for j in range(n):
                    p = f"{enc}stages.{i}.blocks.{j}"
                    s = 2 if i and not j else 1
                    res = F.avg_pool2d(x, 2) if s == 2 else x
                    if p + ".skip.1.conv.weight" in w:
                        res = cv(res, p + ".skip.1", pad=0)
                    x = act(res + cv(act(cv(x, p + ".conv1", s)), p + ".conv2"))
                skips.append(x)
            for i in range(5):
                x = F.conv_transpose2d(
                    x, *wb("network.shared_decoder.transpconvs." + str(i)), stride=2
                )
                x = act(
                    cv(
                        torch.cat([x, skips[-2 - i]], 1),
                        f"network.shared_decoder.stages.{i}.convs.0",
                    )
                )
            x = F.conv2d(x, *wb("network.task_heads.ink"))[:, 0]
        return x.float()


def toward(c, line):
    """Interpolate XYZ axis data in ZYX order. Use endpoint values beyond its support."""
    c = np.asarray(c)
    return np.stack(
        [
            np.zeros_like(c[..., 0]),
            *(np.interp(c[..., 0], line[:, 0], line[:, q]) - c[..., q] for q in [1, 2]),
        ],
        -1,
    )


@lru_cache(maxsize=3)
def dct(n):
    a = torch.arange(n, device="cuda").float()
    t = torch.cos(torch.pi / n * a[:, None] * (a[None, :] + 0.5)) * (2 / n) ** 0.5
    t[0] *= 0.5**0.5
    eig = 4 * torch.sin(torch.pi / (2 * n) * a).square()
    return t, eig[:, None] + eig[None, :]


@lru_cache(maxsize=3)
def support(width):
    y = torch.arange(-width // 2, width // 2, device="cuda").float()
    z = torch.arange(-92, 93, device="cuda").float()
    return torch.stack(torch.meshgrid(z, y, y, indexing="ij"), -1)


def rotated(ct, r, width):
    coords = support(width) @ torch.as_tensor(r, device="cuda")
    x = torch.from_numpy(ct).cuda().float()[None, None]
    g = (coords + 128) * (2 / 255) - 1
    v = F.grid_sample(x, g.flip(-1)[None], align_corners=True, padding_mode="reflection")
    return v[0, 0]


def rays(net, v, step):
    strips = v.round().clamp(0, 255).byte().unfold(0, 17, step).permute(0, 3, 1, 2)
    bs = max(2, 15 * 128 * 128 // v.shape[-1] ** 2)
    return torch.cat([net(piece.contiguous()) for piece in strips.split(bs)])


def probe(vol, pos):
    coords = pos.clone()
    coords[..., 0] /= 84
    coords[..., 1:] = (coords[..., 1:] + 0.5) * (2 / (vol.shape[-1] - 1))
    return F.grid_sample(
        vol[None, None],
        coords.flip(-1)[None, None],
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, 0, 0]


def solve_height(gy, gx, reg=0.002, vertical=1.5):
    """Integrate tangent slopes with a regularized Neumann Poisson solver."""
    # Discrete divergence using the adjoint of first forward differences.
    gy = 0.5 * (gy[:, 1:] + gy[:, :-1])
    gx = 0.5 * (gx[:, :, 1:] + gx[:, :, :-1])
    rhs = F.pad(gy, (0, 0, 1, 0)) - F.pad(gy, (0, 0, 0, 1)) + F.pad(gx, (1, 0)) - F.pad(gx, (0, 1))
    d, h, w = rhs.shape
    assert w == h
    B, e = dct(h)
    Z, ez = dct(d)
    denom = reg + e[None] + vertical * ez[:, 0, None, None]
    freq = (Z @ (B @ rhs @ B.T).reshape(d, -1)).reshape(d, h, w)
    return B.T @ (Z.T @ (freq / denom).reshape(d, -1)).reshape(d, h, w) @ B


def slopes(v, reg=0.002, vertical=1.5, amp=0.85):
    # v depth -92 to 92, index 92 is zero. Average pairs split symmetrically.
    a = F.avg_pool3d(v[None, None, :184], 4, 4)
    a = F.avg_pool3d(a, 3, 1, 1, count_include_pad=False)[0, 0]
    z, y, x = torch.gradient(a)
    # Local structure tensor smoothed over a 20x28x28 neighbourhood.
    q = F.avg_pool3d(
        torch.stack([z * z, z * y, z * x, y * y, x * x])[None],
        (5, 7, 7),
        1,
        (2, 3, 3),
        count_include_pad=False,
    )[0]
    den = (q[0] - 0.20 * (q[3] + q[4])).clamp(min=2.5) + 1
    gy = (-q[1] / den).clamp(-0.65, 0.65)
    gx = (-q[2] / den).clamp(-0.65, 0.65)
    shift = solve_height(gy, gx, reg, vertical) * 4 * amp
    return shift.clamp(-20, 20)


def trilinear(x, g, pad="border"):
    return F.grid_sample(x[None, None], g.flip(-1)[None], align_corners=True, padding_mode=pad)[
        0, 0
    ]


def rotate_warp(ct, r, shift):
    # q = z - h(z). Solve z = q + h(z) on the coarse lattice, then resample the original CT once.
    d, h, w = shift.shape
    co = torch.stack(
        torch.meshgrid(
            *(torch.linspace(-1, 1, n, device="cuda") for n in (d, h, w)), indexing="ij"
        ),
        -1,
    )
    step = shift
    for _ in range(4):
        tmp = co.clone()
        tmp[..., 0] += step * (0.5 / (d - 1))
        step = trilinear(shift, tmp)
    widths = h * 4
    delta = F.interpolate(
        step[None, None], size=(d * 4, h * 4, w * 4), mode="trilinear", align_corners=False
    )[0, 0]
    pos = support(widths).clone()
    pos[:-1, :, :, 0] += delta
    pos[-1, :, :, 0] += delta[-1]
    g = (pos @ torch.as_tensor(r, device="cuda") + 128) * (2 / 255) - 1
    return trilinear(torch.from_numpy(ct).cuda().float(), g, "reflection")


def warped_probe(vol, pos, shift):
    d, h, w = shift.shape
    u = pos.clone()
    u[..., 0] = (u[..., 0] + 0.5) * (0.5 / (d - 1))
    u[..., 1:] = (u[..., 1:] + 0.5) * (0.5 / (w - 1))
    disp = trilinear(shift, u[None])[0]
    q = pos.clone()
    q[..., 0] -= disp
    return probe(vol, q)


@torch.no_grad()
def scan_warp(net, ct, direction):
    r = choose_frame(ct, direction)
    v = rotated(ct, r, 256)
    sh = slopes(v)
    image = rotate_warp(ct, r, sh)
    return r, rays(net, image, 6), sh


@lru_cache(maxsize=1)
def ball(radius):
    if radius not in (64, 80):
        raise ValueError("Support must be 64 or 80")
    t = torch.arange(1 - radius, radius, device="cuda", dtype=torch.int32)
    q = t * t
    inside = (q[:, None, None] + q[None, :, None] + q[None, None, :]) < radius**2
    indices = torch.nonzero(inside)
    flat = (indices[:, 0] * len(t) + indices[:, 1]) * len(t) + indices[:, 2]
    return flat, indices.double() + 1 - radius


@torch.no_grad()
def infer_ball(network, ct, direction, radius):
    """Score the open ball of native positions; return zeros outside."""
    if ct.shape != (256,) * 3 or ct.dtype != np.uint8:
        raise ValueError("Expected 256^3 uint8")
    shape = (radius * 2 - 1,) * 3
    if not ct.any():
        return np.zeros(shape, "f")
    r, vol, sh = scan_warp(network, ct, direction)
    out = torch.zeros(shape, device="cuda").view(-1)
    rot = torch.as_tensor(r.T.copy(), device="cuda", dtype=torch.float64)
    index, delta = ball(radius)
    chunk = 512 * 1024
    for start in range(0, len(index), chunk):
        select = slice(start, start + chunk)
        coords = (delta[select] @ rot).float()[None]
        out[index[select]] = warped_probe(vol, coords, sh)[0].sigmoid()
    return out.view(shape).cpu().numpy()


@torch.inference_mode()
def predict_crop(model, crop, toward_axis):
    """Fixed single-crop entry point for the contest.

    Returns the 256-cubed score field and its BCC mixing weights in the
    same ZYX voxel frame as the input. Only positive weights contribute.
    The whole-volume driver uses compact arrays for the same valid support.
    """
    from bcc import RADIUS, weights

    vector = np.asarray(toward_axis, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all() or vector[0] != 0:
        raise ValueError("Provide [0, axis_y - centre_y, axis_x - centre_x]")
    field = np.zeros((256,) * 3, np.float32)
    blend = np.zeros_like(field)
    valid = (slice(129 - RADIUS, 128 + RADIUS),) * 3
    field[valid] = infer_ball(model, crop, vector, RADIUS)
    blend[valid] = weights(RADIUS)
    return field, blend
