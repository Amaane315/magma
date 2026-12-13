import os, gc, math, time, struct, random, queue, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True

def find_vimeo_sequences(root="/kaggle/input"):
    for dirpath, dirnames, _ in os.walk(root):
        if "sequences" in dirnames:
            return os.path.join(dirpath, "sequences")
        if dirpath.count(os.sep) - root.count(os.sep) >= 4:
            dirnames[:] = []
    raise RuntimeError("vimeo_triplet 'sequences' not found in /kaggle/input")

class DSBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, stride=1, padding=1, groups=ch, bias=True)
        self.pw = nn.Conv2d(ch, ch, 1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(F.leaky_relu(self.dw(x), 0.1, inplace=True))

def make_coord_map(h: int, w: int, device, dtype):
    ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=dtype)
    xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy, torch.sin(math.pi * gx), torch.cos(math.pi * gy)], dim=0)

def warp_uv(feat: torch.Tensor, flow_uv: torch.Tensor) -> torch.Tensor:
    b, _, h, w = feat.shape
    ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=feat.device, dtype=feat.dtype)
    xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=feat.device, dtype=feat.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
    grid = base + flow_uv.permute(0, 2, 3, 1) * 2.0
    return F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=False)

class CoordLinCrossAttn(nn.Module):
    def __init__(self, in_ch: int = 96, out_ch: int = 48, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.dim = in_ch // heads
        self.q = nn.Conv2d(in_ch + 4, in_ch, 1, bias=True)
        self.k = nn.Conv2d(in_ch + 4, in_ch, 1, bias=True)
        self.v = nn.Conv2d(in_ch + 4, in_ch, 1, bias=True)
        self.out = nn.Conv2d(in_ch, out_ch, 1, bias=True)

    def _attend(self, q_raw, k_raw, v_raw, b, h, w):
        n = h * w
        q = (F.elu(q_raw.float().clamp(-6.0, 6.0)) + 1.0).view(b, self.heads, self.dim, n)
        k = (F.elu(k_raw.float().clamp(-6.0, 6.0)) + 1.0).view(b, self.heads, self.dim, n)
        v = v_raw.float().view(b, self.heads, self.dim, n)
        kv = torch.einsum("bhkn,bhvn->bhkv", k, v) / float(n)
        ks = k.mean(dim=-1)
        num = torch.einsum("bhkn,bhkv->bhvn", q, kv)
        den = torch.einsum("bhkn,bhk->bhn", q, ks).unsqueeze(2) + 1e-4
        out = (num / den).view(b, self.heads * self.dim, h, w).to(q_raw.dtype)
        return F.leaky_relu(self.out(out), 0.1, inplace=True)

    def forward(self, f0: torch.Tensor, f1: torch.Tensor):
        b, _, h, w = f0.shape
        cm = make_coord_map(h, w, f0.device, f0.dtype).unsqueeze(0).expand(b, -1, -1, -1)
        x0 = torch.cat([f0, cm], dim=1)
        x1 = torch.cat([f1, cm], dim=1)
        q0, k0, v0 = self.q(x0), self.k(x0), self.v(x0)
        q1, k1, v1 = self.q(x1), self.k(x1), self.v(x1)
        return self._attend(q0, k1, v1, b, h, w), self._attend(q1, k0, v0, b, h, w)

class MagmaFlowNano(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_l0_in = nn.Conv2d(4, 24, 3, stride=1, padding=1)
        self.enc_l0_b0 = DSBlock(24)
        self.enc_l0_b1 = DSBlock(24)

        self.enc_l1_in = nn.Conv2d(24, 48, 3, stride=2, padding=1)
        self.enc_l1_b0 = DSBlock(48)
        self.enc_l1_b1 = DSBlock(48)

        self.enc_l2_in = nn.Conv2d(48, 96, 3, stride=2, padding=1)
        self.enc_l2_b0 = DSBlock(96)
        self.enc_l2_b1 = DSBlock(96)
        self.enc_l2_b2 = DSBlock(96)

        self.attn = CoordLinCrossAttn(96, 48, heads=4)

        self.dec_l2_in = nn.Conv2d(288, 96, 1)
        self.dec_l2_b0 = DSBlock(96)
        self.dec_l2_b1 = DSBlock(96)
        self.dec_l2_b2 = DSBlock(96)
        self.dec_l2_b3 = DSBlock(96)
        self.dec_l2_head = nn.Conv2d(96, 8, 1)

        self.dec_l1_in = nn.Conv2d(104, 64, 1)
        self.dec_l1_b0 = DSBlock(64)
        self.dec_l1_b1 = DSBlock(64)
        self.dec_l1_b2 = DSBlock(64)
        self.dec_l1_head = nn.Conv2d(64, 8, 1)

        self.dec_l0_in = nn.Conv2d(56, 32, 1)
        self.dec_l0_b0 = DSBlock(32)
        self.dec_l0_b1 = DSBlock(32)
        self.dec_l0_b2 = DSBlock(32)
        self.dec_l0_head = nn.Conv2d(32, 8, 1)

    def encode(self, rgb3: torch.Tensor):
        b, _, h, w = rgb3.shape
        x = torch.cat([rgb3, torch.zeros((b, 1, h, w), device=rgb3.device, dtype=rgb3.dtype)], dim=1)
        f0 = self.enc_l0_b1(self.enc_l0_b0(F.leaky_relu(self.enc_l0_in(x), 0.1, inplace=True)))
        f1 = self.enc_l1_b1(self.enc_l1_b0(F.leaky_relu(self.enc_l1_in(f0), 0.1, inplace=True)))
        f2 = self.enc_l2_b2(self.enc_l2_b1(self.enc_l2_b0(F.leaky_relu(self.enc_l2_in(f1), 0.1, inplace=True))))
        return f0, f1, f2

    def forward(self, img0: torch.Tensor, img1: torch.Tensor):
        i0_l0 = F.interpolate(img0, scale_factor=0.5, mode="bilinear", align_corners=False)
        i1_l0 = F.interpolate(img1, scale_factor=0.5, mode="bilinear", align_corners=False)

        f0_0, f1_0, f2_0 = self.encode(i0_l0)
        f0_1, f1_1, f2_1 = self.encode(i1_l0)
        a01, a10 = self.attn(f2_0, f2_1)

        d2 = F.leaky_relu(self.dec_l2_in(torch.cat([f2_0, f2_1, a01, a10], dim=1)), 0.1, inplace=True)
        d2 = self.dec_l2_b3(self.dec_l2_b2(self.dec_l2_b1(self.dec_l2_b0(d2))))
        h2 = self.dec_l2_head(d2)
        flow0_l2 = 0.25 * torch.tanh(h2[:, 0:2])
        flow1_l2 = 0.25 * torch.tanh(h2[:, 2:4])
        state_l2 = torch.cat([flow0_l2, flow1_l2, h2[:, 4:8]], dim=1)

        st1_up = F.interpolate(state_l2, size=f1_0.shape[-2:], mode="bilinear", align_corners=False)
        w1_0 = warp_uv(f1_0, st1_up[:, 0:2])
        w1_1 = warp_uv(f1_1, st1_up[:, 2:4])
        d1 = F.leaky_relu(self.dec_l1_in(torch.cat([w1_0, w1_1, st1_up], dim=1)), 0.1, inplace=True)
        d1 = self.dec_l1_b2(self.dec_l1_b1(self.dec_l1_b0(d1)))
        h1 = self.dec_l1_head(d1)
        flow0_l1 = (st1_up[:, 0:2] + 0.10 * torch.tanh(h1[:, 0:2])).clamp(-0.25, 0.25)
        flow1_l1 = (st1_up[:, 2:4] + 0.10 * torch.tanh(h1[:, 2:4])).clamp(-0.25, 0.25)
        state_l1 = torch.cat([flow0_l1, flow1_l1, st1_up[:, 4:8] + h1[:, 4:8]], dim=1)

        st0_up = F.interpolate(state_l1, size=f0_0.shape[-2:], mode="bilinear", align_corners=False)
        w0_0 = warp_uv(f0_0, st0_up[:, 0:2])
        w0_1 = warp_uv(f0_1, st0_up[:, 2:4])
        d0 = F.leaky_relu(self.dec_l0_in(torch.cat([w0_0, w0_1, st0_up], dim=1)), 0.1, inplace=True)
        d0 = self.dec_l0_b2(self.dec_l0_b1(self.dec_l0_b0(d0)))
        h0 = self.dec_l0_head(d0)
        flow0_l0 = (st0_up[:, 0:2] + 0.05 * torch.tanh(h0[:, 0:2])).clamp(-0.25, 0.25)
        flow1_l0 = (st0_up[:, 2:4] + 0.05 * torch.tanh(h0[:, 2:4])).clamp(-0.25, 0.25)
        mask_prob = torch.sigmoid(st0_up[:, 4:5] + h0[:, 4:5])
        res_rgb   = 0.25 * torch.tanh(h0[:, 5:8])

        full_hw = img0.shape[-2:]
        f0_full = F.interpolate(flow0_l0, size=full_hw, mode="bilinear", align_corners=False)
        f1_full = F.interpolate(flow1_l0, size=full_hw, mode="bilinear", align_corners=False)
        m_full  = F.interpolate(mask_prob, size=full_hw, mode="bilinear", align_corners=False)
        r_full  = F.interpolate(res_rgb,   size=full_hw, mode="bilinear", align_corners=False)

        wp0 = warp_uv(img0, f0_full)
        wp1 = warp_uv(img1, f1_full)
        pred = (m_full * wp0 + (1.0 - m_full) * wp1 + r_full).clamp(0.0, 1.0)
        return pred, wp0, wp1, flow0_l0, flow1_l0, flow0_l1, flow1_l1, flow0_l2, flow1_l2

class MagmaVfiLoss(nn.Module):
    def __init__(self):
        super().__init__()
        k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
        k2d = torch.outer(k1d, k1d).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
        self.register_buffer("gauss", k2d)

    def _lap_pyr(self, x: torch.Tensor, levels: int = 3):
        out, cur = [], x
        g = self.gauss.to(x.device, x.dtype)
        for _ in range(levels):
            blur = F.conv2d(F.pad(cur, (2, 2, 2, 2), mode="reflect"), g, groups=3)
            down = blur[:, :, ::2, ::2]
            up = F.interpolate(down, size=cur.shape[-2:], mode="bilinear", align_corners=False)
            out.append(cur - up)
            cur = down
        out.append(cur)
        return out

    def _census(self, x: torch.Tensor) -> torch.Tensor:
        gray = 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
        p = F.pad(gray, (1, 1, 1, 1), mode="reflect")
        c = gray
        d = torch.cat([
            p[:, :, 0:-2, 0:-2] - c, p[:, :, 0:-2, 1:-1] - c, p[:, :, 0:-2, 2:] - c,
            p[:, :, 1:-1, 0:-2] - c,                          p[:, :, 1:-1, 2:] - c,
            p[:, :, 2:,   0:-2] - c, p[:, :, 2:,   1:-1] - c, p[:, :, 2:,   2:] - c,
        ], dim=1)
        return d / torch.sqrt(d * d + 1e-4)

    def _edge_smooth(self, flow: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        img_s = F.interpolate(img, size=flow.shape[-2:], mode="bilinear", align_corners=False)
        dx_f = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs()
        dy_f = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs()
        wx = torch.exp(-10.0 * (img_s[:, :, :, 1:] - img_s[:, :, :, :-1]).abs().mean(1, keepdim=True))
        wy = torch.exp(-10.0 * (img_s[:, :, 1:, :] - img_s[:, :, :-1, :]).abs().mean(1, keepdim=True))
        return (dx_f * wx).mean() + (dy_f * wy).mean()

    def forward(self, outs, img0, img1, gt):
        pred, wp0, wp1, f0_0, f1_0, f0_1, f1_1, f0_2, f1_2 = [t.float() for t in outs]
        img0, img1, gt = img0.float(), img1.float(), gt.float()

        l_charb = torch.sqrt((pred - gt) ** 2 + 1e-6).mean()
        lp_p, lp_g = self._lap_pyr(pred, 3), self._lap_pyr(gt, 3)
        l_lap = sum((2 ** i) * (a - b).abs().mean() for i, (a, b) in enumerate(zip(lp_p, lp_g))) / 7.0
        l_cens = torch.sqrt((self._census(pred) - self._census(gt)) ** 2 + 1e-6).mean()

        l_warp = 0.25 * (torch.sqrt((wp0 - gt) ** 2 + 1e-6).mean() + torch.sqrt((wp1 - gt) ** 2 + 1e-6).mean())
        for f0_s, f1_s, w in [(f0_1, f1_1, 0.12), (f0_2, f1_2, 0.08)]:
            i0_s = F.interpolate(img0, size=f0_s.shape[-2:], mode="bilinear", align_corners=False)
            i1_s = F.interpolate(img1, size=f0_s.shape[-2:], mode="bilinear", align_corners=False)
            gt_s = F.interpolate(gt,   size=f0_s.shape[-2:], mode="bilinear", align_corners=False)
            l_warp = l_warp + w * ((warp_uv(i0_s, f0_s) - gt_s).abs().mean() + (warp_uv(i1_s, f1_s) - gt_s).abs().mean())

        l_sm = 0.04 * (self._edge_smooth(f0_0, gt) + self._edge_smooth(f1_0, gt))
        return l_charb + 1.0 * l_lap + 0.15 * l_cens + l_warp + l_sm

class ParallelTrainStep(nn.Module):
    def __init__(self, net: nn.Module, loss_fn: nn.Module):
        super().__init__()
        self.net = net
        self.loss_fn = loss_fn

    def forward(self, raw_u8: torch.Tensor):
        b = raw_u8.size(0)
        dev = raw_u8.device
        x = raw_u8.permute(0, 1, 4, 2, 3).to(torch.float16).mul_(1.0 / 255.0)
        mh = torch.rand(b, device=dev) < 0.5
        if mh.any(): x[mh] = x[mh].flip(-1)
        mv = torch.rand(b, device=dev) < 0.5
        if mv.any(): x[mv] = x[mv].flip(-2)
        mt = torch.rand(b, device=dev) < 0.5
        if mt.any():
            tmp = x[mt, 0].clone()
            x[mt, 0] = x[mt, 2]
            x[mt, 2] = tmp
        perm = torch.randperm(3, device=dev)
        x = x[:, :, perm]
        hud_n = max(1, b // 8)
        bh, bw = random.randint(12, 36), random.randint(24, 96)
        by, bx = random.randint(0, 256 - bh), random.randint(0, 256 - bw)
        col = torch.rand((hud_n, 1, 3, 1, 1), device=dev, dtype=torch.float16)
        x[:hud_n, :, :, by:by+bh, bx:bx+bw] = col

        i0, gt, i1 = x[:, 0].contiguous(), x[:, 1].contiguous(), x[:, 2].contiguous()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outs = self.net(i0, i1)
            loss = self.loss_fn(outs, i0, i1, gt)
        return loss.unsqueeze(0)

class FastAdamW:
    def __init__(self, params, lr=1.2e-3, betas=(0.9, 0.999), eps=1e-8, wd=1e-4):
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, wd
        self.t = 0
        self.m = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.v = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, inv_scale: float = 1.0, max_norm: float = 2.0) -> bool:
        sq = torch.zeros((), device=self.params[0].device, dtype=torch.float32)
        for p in self.params:
            if p.grad is not None:
                sq += (p.grad.float() * inv_scale).pow(2).sum()
        norm = sq.sqrt().item()
        if not math.isfinite(norm):
            return False
        clip = min(1.0, max_norm / (norm + 1e-6))
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        step_sz = self.lr / bc1
        s_bc2 = math.sqrt(bc2)
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad.float() * (inv_scale * clip)
            self.m[i].mul_(self.b1).add_(g, alpha=1.0 - self.b1)
            self.v[i].mul_(self.b2).addcmul_(g, g, value=1.0 - self.b2)
            denom = (self.v[i].sqrt() / s_bc2).add_(self.eps)
            p.mul_(1.0 - self.lr * self.wd)
            p.addcdiv_(self.m[i], denom, value=-step_sz)
        return True

    def state_dict(self):
        return {"t": self.t, "m": self.m, "v": self.v}

    def load_state_dict(self, st):
        self.t = st["t"]
        for i in range(len(self.m)):
            self.m[i].copy_(st["m"][i])
            self.v[i].copy_(st["v"][i])

def export_mvfi_bin(base_model: nn.Module, path: str):
    sd = base_model.state_dict()
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<4sIII", b"MVFI", 1, len(sd), 1))
        for name, tensor in sd.items():
            nb = name.encode("utf-8")
            arr = tensor.detach().cpu().contiguous().numpy().astype("<f2")
            dims = list(arr.shape)
            shape4 = (dims + [1, 1, 1, 1])[:4]
            raw_bytes = arr.tobytes()
            pad_bytes = (len(raw_bytes) + 15) & ~15
            f.write(struct.pack("<32sI4IIII", nb.ljust(32, b"\0"), len(dims), *shape4, len(raw_bytes), pad_bytes, 0))
            f.write(raw_bytes)
            if pad_bytes > len(raw_bytes):
                f.write(b"\0" * (pad_bytes - len(raw_bytes)))
    os.replace(tmp, path)
    print(f"[EXPORT] {path} ({os.path.getsize(path)/1024:.1f} KB, {len(sd)} FP16 tensors)", flush=True)

def read_rgb_256x448(path: str):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        im = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    else:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if im.shape[0] != 256 or im.shape[1] != 448:
        im = cv2.resize(im, (448, 256), interpolation=cv2.INTER_AREA)
    return im

def load_shard_into_ram(paths: list, ram_buf: np.ndarray, label: str, max_workers: int = 24):
    t0 = time.time()
    n = len(paths)
    done = [0]
    def _load_one(i: int):
        d = paths[i]
        ram_buf[i, 0] = read_rgb_256x448(os.path.join(d, "im1.png"))
        ram_buf[i, 1] = read_rgb_256x448(os.path.join(d, "im2.png"))
        ram_buf[i, 2] = read_rgb_256x448(os.path.join(d, "im3.png"))
        return 1
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for _ in ex.map(_load_one, range(n)):
            done[0] += 1
            if done[0] % 2000 == 0 or done[0] == n:
                dt = time.time() - t0
                print(f"[PRELOAD {label}] {done[0]:5d}/{n} ({done[0]*100//n:3d}%) | {done[0]/max(dt,0.1):.0f} trip/s | {dt:.1f}s", flush=True)

def stream_ram_batches(ram_buf: np.ndarray, n_valid: int, batch_size: int):
    q = queue.Queue(maxsize=2)
    def _producer():
        perm = np.random.permutation(n_valid)
        n_batches = n_valid // batch_size
        sub = 32
        for b in range(n_batches):
            idxs = perm[b * batch_size : (b + 1) * batch_size]
            out = torch.empty((batch_size, 3, 256, 256, 3), dtype=torch.uint8, pin_memory=True)
            out_np = out.numpy()
            for k in range(0, batch_size, sub):
                x0 = random.randint(0, 448 - 256)
                out_np[k:k+sub] = ram_buf[idxs[k:k+sub], :, :, x0:x0+256, :]
            q.put(out)
        q.put(None)
    t = threading.Thread(target=_producer, daemon=True)
    t.start()
    while True:
        item = q.get()
        if item is None:
            break
        yield item
    t.join()

def main():
    seq_root = find_vimeo_sequences()
    base_dir = os.path.dirname(seq_root)
    tr_list = os.path.join(base_dir, "tri_trainlist.txt")
    va_list = os.path.join(base_dir, "tri_testlist.txt")
    if os.path.isfile(tr_list) and os.path.isfile(va_list):
        with open(tr_list) as f:
            all_train = [os.path.join(seq_root, ln.strip()) for ln in f if ln.strip()]
        with open(va_list) as f:
            all_val = [os.path.join(seq_root, ln.strip()) for ln in f if ln.strip()][:512]
    else:
        dirs = []
        for a in sorted(os.listdir(seq_root)):
            ap = os.path.join(seq_root, a)
            if os.path.isdir(ap):
                for b in sorted(os.listdir(ap)):
                    dirs.append(os.path.join(ap, b))
        all_train, all_val = dirs[:-512], dirs[-512:]

    print(f"[OK] Vimeo-90K: {len(all_train)} train | {len(all_val)} val | GPUs: {torch.cuda.device_count()}", flush=True)

    val_ram = np.empty((len(all_val), 3, 256, 448, 3), dtype=np.uint8)
    load_shard_into_ram(all_val, val_ram, "VAL", max_workers=24)
    val_crop = torch.from_numpy(np.ascontiguousarray(val_ram[:, :, :, 96:352, :]))
    del val_ram; gc.collect()

    SHARD_SIZE = 12000
    train_ram = np.empty((SHARD_SIZE, 3, 256, 448, 3), dtype=np.uint8)
    shards = [all_train[s::4][:SHARD_SIZE] for s in range(3)]
    EPOCHS_PER_SHARD = [30, 30, 20]
    TOTAL_EPOCHS = sum(EPOCHS_PER_SHARD)
    BATCH_SIZE = 256
    STEPS_PER_EP = SHARD_SIZE // BATCH_SIZE
    TOTAL_STEPS = TOTAL_EPOCHS * STEPS_PER_EP

    device = torch.device("cuda")
    base_model = MagmaFlowNano().to(device)
    criterion = MagmaVfiLoss().to(device)
    n_params = sum(p.numel() for p in base_model.parameters())
    print(f"[OK] MagmaFlow-Nano v1 | {n_params:,} params ({n_params*2/1024:.1f} KB FP16) | Batch={BATCH_SIZE}", flush=True)

    train_step_mod = ParallelTrainStep(base_model, criterion)
    dp_train = nn.DataParallel(train_step_mod) if torch.cuda.device_count() > 1 else train_step_mod
    dp_eval  = nn.DataParallel(base_model) if torch.cuda.device_count() > 1 else base_model

    BASE_LR, MIN_LR = 1.2e-3, 1e-5
    opt = FastAdamW(base_model.parameters(), lr=BASE_LR, wd=1e-4)

    ckpt_path = "/kaggle/working/ckpt_latest.pt"
    bin_path  = "/kaggle/working/magma_vfi_v1.bin"
    global_ep, best_psnr, global_step = 0, 0.0, 0
    loss_scale, good_steps = 65536.0, 0

    if os.path.isfile(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        base_model.load_state_dict(ck["model"])
        if "fast_opt" in ck:
            opt.load_state_dict(ck["fast_opt"])
        global_ep   = ck["epoch"] + 1
        best_psnr   = ck["best_psnr"]
        global_step = ck.get("global_step", global_ep * STEPS_PER_EP)
        loss_scale  = ck.get("loss_scale", 65536.0)
        print(f"[RESUME] Epoch {global_ep}/{TOTAL_EPOCHS} (best PSNR={best_psnr:.2f} dB)", flush=True)

    ep_cursor = 0
    for s_idx, (shard_paths, n_eps) in enumerate(zip(shards, EPOCHS_PER_SHARD)):
        if global_ep >= ep_cursor + n_eps:
            ep_cursor += n_eps
            continue
        load_shard_into_ram(shard_paths, train_ram, f"SHARD-{s_idx+1}/3", max_workers=24)
        n_valid = len(shard_paths)

        for local_ep in range(n_eps):
            cur_ep = ep_cursor + local_ep
            if cur_ep < global_ep:
                continue
            dp_train.train()
            t0 = time.time()
            loss_sum = 0.0
            for step, batch_u8 in enumerate(stream_ram_batches(train_ram, n_valid, BATCH_SIZE)):
                batch_gpu = batch_u8.to(device, non_blocking=True)
                opt.lr = MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1.0 + math.cos(math.pi * min(global_step, TOTAL_STEPS) / TOTAL_STEPS))
                opt.zero_grad()
                loss = dp_train(batch_gpu).mean()
                (loss * loss_scale).backward()
                if opt.step(inv_scale=1.0 / loss_scale, max_norm=2.0):
                    good_steps += 1
                    if good_steps >= 400:
                        loss_scale = min(loss_scale * 2.0, 65536.0)
                        good_steps = 0
                else:
                    loss_scale = max(loss_scale * 0.5, 1.0)
                    good_steps = 0
                global_step += 1
                loss_sum += loss.item()
                if step == 0 or (step + 1) % 15 == 0 or (step + 1) == STEPS_PER_EP:
                    dt_s = time.time() - t0
                    tps = ((step + 1) * BATCH_SIZE) / max(dt_s, 0.01)
                    v0 = torch.cuda.memory_allocated(0) / (1024**3)
                    v1 = torch.cuda.memory_allocated(1) / (1024**3) if torch.cuda.device_count() > 1 else 0.0
                    print(f"  Ep {cur_ep+1:02d}/{TOTAL_EPOCHS} [{step+1:02d}/{STEPS_PER_EP}] loss={loss_sum/(step+1):.4f} | {tps:.0f} trip/s | VRAM={v0:.1f}+{v1:.1f}GB | lr={opt.lr:.1e}", flush=True)

            dp_eval.eval()
            psnr_nn, psnr_lin, cnt = 0.0, 0.0, 0
            with torch.no_grad():
                for k in range(0, len(val_crop), 64):
                    vb = val_crop[k:k+64].to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().mul_(1.0 / 255.0)
                    i0, gt, i1 = vb[:, 0], vb[:, 1], vb[:, 2]
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        pred = dp_eval(i0, i1)[0].float()
                    mse_nn  = ((pred - gt) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
                    mse_lin = (((0.5 * (i0 + i1)) - gt) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
                    psnr_nn  += (-10.0 * torch.log10(mse_nn)).sum().item()
                    psnr_lin += (-10.0 * torch.log10(mse_lin)).sum().item()
                    cnt += i0.size(0)
            psnr_nn /= max(cnt, 1)
            psnr_lin /= max(cnt, 1)
            dt = time.time() - t0
            print(f"==> EPOCH {cur_ep+1:02d}/{TOTAL_EPOCHS} ({dt:.1f}s) | Loss={loss_sum/STEPS_PER_EP:.4f} | Val PSNR={psnr_nn:.2f} dB (Lin={psnr_lin:.2f} dB, Gain=+{psnr_nn-psnr_lin:.2f} dB)", flush=True)

            torch.save({
                "epoch": cur_ep, "best_psnr": max(best_psnr, psnr_nn), "global_step": global_step,
                "loss_scale": loss_scale, "model": base_model.state_dict(), "fast_opt": opt.state_dict()
            }, ckpt_path)
            if psnr_nn > best_psnr:
                best_psnr = psnr_nn
                export_mvfi_bin(base_model, bin_path)
        ep_cursor += n_eps

    print(f"\nDONE! Best Val PSNR = {best_psnr:.2f} dB | Weights ready at {bin_path}", flush=True)

if __name__ == "__main__":
    main()
