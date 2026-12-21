"""
Train Lightweight Neural Clipped-Highlight Radiance & Chromaticity Predictor
============================================================================
Trains a 12 -> 24 -> 16 -> 4 SiLU MLP (780 params, resident in Apple GPU L1 constant cache)
that predicts true pre-clipping linear log2 radiance (+0..+8 EV) and unclipped core chromaticity
for 60fps iPhone 17 Pro Max SDR/EDR live viewfinder and imported 8-bit Photo Library images.

Dataset:
  - Real linear RAW (.dng) images decoded via rawpy + procedural physical HDR scenes
    containing calibrated point lamps (+4..+8 EV), neon signs, backlit windows (+1.5..+3.5 EV),
    and diffuse white surfaces (+0..+0.8 EV false-positive controls).
  - Forward ISP degradation simulates iOS video stream auto-exposure, soft knee, and 8-bit sRGB clipping.
Exports:
  - JSON weights + Swift source snippet (`NeuralHighlightWeights.swift`) for inline Metal compute.
"""
import os
import json
import math
import glob
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = r"C:\Users\Click\.gemini\antigravity\brain\9bba8608-408b-4ea0-b65a-0f81430836a9\scratch\calibrated"
os.makedirs(OUT_DIR, exist_ok=True)


def load_real_dng_linear_crops(target_size=256):
    """Decode real linear RAW DNG files on disk via rawpy for authentic natural image statistics."""
    crops = []
    dng_candidates = [
        r"C:\Users\Click\Downloads\IMG_1955.DNG",
        r"D:\知非资源\知非后期--TK9 亮度蒙版练习素材合集\0383747-20090722.dng",
        r"D:\知非资源\知非后期--TK9 亮度蒙版练习素材合集\1739156.dng",
        r"D:\知非资源\知非后期--短视频练习素材\「知非后期课堂 NO.41」--快速降噪的方法有哪些？\1.dng",
    ]
    try:
        import rawpy
        for p in dng_candidates:
            if not os.path.exists(p):
                continue
            try:
                with rawpy.imread(p) as raw:
                    # 16-bit linear sRGB without auto-brightening clipping
                    rgb16 = raw.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True)
                lin = rgb16.astype(np.float32) / 65535.0
                # Normalize median to realistic midtone (~0.10 linear)
                med = float(np.median(lin))
                if med > 1e-5:
                    lin = lin * (0.10 / med)
                h, w, _ = lin.shape
                resized = cv2.resize(lin, (target_size * 2, target_size * 2), interpolation=cv2.INTER_AREA)
                for y0 in [0, target_size]:
                    for x0 in [0, target_size]:
                        crops.append(np.clip(resized[y0:y0+target_size, x0:x0+target_size], 0.0, 32.0))
                print(f"  Loaded real RAW DNG: {os.path.basename(p)} -> max_lin={lin.max():.2f}")
            except Exception as e:
                print(f"  Skipped DNG {p}: {e}")
    except ImportError:
        pass
    return crops


def synthesize_hdr_training_scene(rng, base_crop=None, size=256):
    """
    Create a physically realistic linear HDR scene L_true in [0, 64.0] (up to +6..+8 EV above SDR white=1.0),
    covering:
      - Night street scenes (meanY ~ 0.015 - 0.05) with intense tungsten/LED/neon lamps (+4.5 to +7.8 EV)
      - Indoor backlit window scenes (meanY ~ 0.06 - 0.14) with medium area window (+1.5 to +3.2 EV) + bulbs
      - Daylight scenes (meanY ~ 0.15 - 0.30) with specular sun glints (+4.5 to +7.2 EV) AND diffuse white objects (+0.2 to +0.8 EV)
    """
    mode = rng.choice(["night", "indoor", "daylight"], p=[0.40, 0.30, 0.30])
    Y, X = np.mgrid[:size, :size].astype(np.float32)

    if base_crop is not None:
        img = base_crop.copy()
        if rng.random() < 0.5:
            img = img[:, ::-1].copy()
    else:
        # Smooth natural background gradient + textured rectangles
        gx = np.linspace(0, 1, size, dtype=np.float32)[None, :]
        gy = np.linspace(0, 1, size, dtype=np.float32)[:, None]
        img = np.stack([
            0.08 + 0.12 * gy + 0.05 * gx,
            0.09 + 0.10 * gy + 0.04 * (1 - gx),
            0.11 + 0.08 * (1 - gy) + 0.02 * gx,
        ], axis=-1)
        for _ in range(8):
            y0, x0 = rng.integers(0, size - 30, 2)
            hh, ww = rng.integers(15, 70, 2)
            col = rng.uniform(0.02, 0.45, 3).astype(np.float32)
            img[y0:y0+hh, x0:x0+ww] = col

    # Scale background to scene exposure regime
    cur_mean = max(float(np.mean(img)), 1e-3)
    if mode == "night":
        target_bg = rng.uniform(0.012, 0.048)
    elif mode == "indoor":
        target_bg = rng.uniform(0.055, 0.13)
    else:
        target_bg = rng.uniform(0.14, 0.28)
    img = np.clip(img * (target_bg / cur_mean), 0.001, 0.85)

    # 1. Add diffuse white / light surfaces (e.g. white shirt, overcast cloud, white wall: peak 0.9 - 1.7 linear = +0..+0.75 EV)
    n_diffuse = rng.integers(1, 3)
    for _ in range(n_diffuse):
        cy, cx = rng.uniform(30, size - 30, 2)
        ry, rx = rng.uniform(22, 58, 2)
        mask = np.exp(-0.5 * (((Y - cy) / ry) ** 2 + ((X - cx) / rx) ** 2) ** 2)
        peak = rng.uniform(0.92, 1.65)
        tint = rng.uniform(0.88, 1.0, 3).astype(np.float32)
        tint /= tint.max()
        img = img * (1.0 - 0.85 * mask[..., None]) + (peak * mask[..., None]) * tint

    # 2. If indoor, add backlit window (area highlight: +1.4 to +3.2 EV = 2.6x to 9.2x linear, with soft room spill)
    if mode == "indoor":
        wy, wx = rng.integers(25, size // 2, 2)
        wh, ww = rng.integers(36, 85, 2)
        win_mask = np.zeros((size, size), dtype=np.float32)
        win_mask[wy:wy+wh, wx:wx+ww] = 1.0
        win_core = cv2.GaussianBlur(win_mask, (0, 0), 1.5)
        win_spill = cv2.GaussianBlur(win_mask, (0, 0), 14.0)
        win_ev = rng.uniform(1.4, 3.2)
        win_col = np.array([1.0, rng.uniform(0.93, 1.0), rng.uniform(0.85, 1.0)], dtype=np.float32)
        win_col /= win_col.max()
        img += ( (2.0 ** win_ev) * win_core[..., None] + 0.35 * (2.0 ** (0.5 * win_ev)) * win_spill[..., None] ) * win_col

    # 3. Add physical point light sources / neon signs / specular glints (+3.5 to +7.8 EV = 11x to 220x linear!)
    # Crucial physics: real lens + atmosphere gives every intense light source a natural 1/(1 + (r/r0)^2.2) unclipped corona!
    n_lights = rng.integers(4, 11) if mode == "night" else rng.integers(2, 6)
    for _ in range(n_lights):
        ly, lx = rng.uniform(16, size - 16, 2)
        r0 = rng.uniform(1.2, 4.8)  # lamp core radius in pixels (on 256px grid -> 0.5% - 1.8% H)
        if mode == "night":
            ev = rng.uniform(4.2, 7.8)
        elif mode == "indoor":
            ev = rng.uniform(3.2, 6.2)
        else:
            ev = rng.uniform(3.8, 6.8)  # daylight sun specular glint

        # Realistic light source colors: warm tungsten, sodium vapor, neon cyan/magenta/red, or daylight white
        palette = [
            [1.00, 0.72, 0.38],  # warm tungsten 2700K
            [1.00, 0.86, 0.64],  # halogen 3400K
            [1.00, 0.96, 0.92],  # neutral LED / sun glint
            [0.45, 0.88, 1.00],  # cool cyan LED / neon
            [1.00, 0.32, 0.25],  # tail light / red neon
            [0.85, 0.95, 1.00],  # daylight sky specular
        ]
        col = np.array(palette[rng.integers(0, len(palette))], dtype=np.float32)
        col = np.clip(col * rng.uniform(0.92, 1.08, 3).astype(np.float32), 0.1, 1.0)
        col /= col.max()

        dist2 = (Y - ly) ** 2 + (X - lx) ** 2
        # Airy/lens natural irradiance profile: tight core + inverse-power corona so surrounding pixels encode true intensity & color!
        profile = np.exp(-0.5 * dist2 / (r0 * r0)) + 0.045 / (1.0 + (dist2 / (r0 * r0 * 2.2)) ** 1.35)
        peak_lin = float(2.0 ** ev)
        img += (peak_lin * profile[..., None]) * col

    return img.astype(np.float32)


def simulate_ios_sdr_capture(L_true):
    """
    Simulate iPhone SDR video stream / 8-bit JPEG capture from linear HDR radiance L_true:
    Soft highlight roll-off above knee=0.82 into clip=1.0 + 8-bit quantization -> linearize back as SDR input L_sdr.
    """
    # Camera ISP soft knee before sensor/8-bit clip at 1.0 (maps [0.80, ~2.2] -> [0.80, 1.0], anything >2.2 hard-clips to 1.0)
    knee = 0.80
    m = np.max(L_true, axis=-1, keepdims=True)
    over = np.maximum(m - knee, 0.0)
    # Soft saturation reaching 0.995 around m=2.4
    rolled = knee + (1.0 - knee) * np.tanh(over / 0.55)
    scale = np.where(m > knee, rolled / np.maximum(m, 1e-6), 1.0)
    L_isp = np.clip(L_true * scale, 0.0, 1.0)

    # 8-bit sRGB quantization
    srgb = np.where(L_isp <= 0.0031308, 12.92 * L_isp, 1.055 * np.power(np.maximum(L_isp, 1e-7), 1.0 / 2.4) - 0.055)
    u8 = np.round(np.clip(srgb, 0.0, 1.0) * 255.0) / 255.0
    L_sdr = np.where(u8 <= 0.04045, u8 / 12.92, np.power((u8 + 0.055) / 1.055, 2.4)).astype(np.float32)
    return L_sdr


def extract_metal_exact_features(L_sdr_bchw):
    """
    Bit-exact PyTorch mirror of the 12 features extracted in Metal `prepBKernel` / `neuralHighlightKernel`!
    Input: L_sdr_bchw (B, 3, H, W) in [0, 1] (clipLevel = 1.0).
    Uses exact 2x box mip pyramid + Gaussian blurs at sigma_near = 0.45% H and sigma_mid = 1.60% H.
    """
    B, _, H, W = L_sdr_bchw.shape
    short_side = float(min(H, W))
    mN = L_sdr_bchw.amax(dim=1, keepdim=True)
    minN = L_sdr_bchw.amin(dim=1, keepdim=True)
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722], device=L_sdr_bchw.device).view(1, 3, 1, 1)
    yN = (L_sdr_bchw * luma_w).sum(dim=1, keepdim=True)
    sat = (mN - minN) / torch.clamp(mN, min=1e-4)

    # smoothstep(0.75, 0.98, mN)
    t = torch.clamp((mN - 0.75) / (0.98 - 0.75), 0.0, 1.0)
    c_clip = t * t * (3.0 - 2.0 * t)
    M0 = (mN >= 0.975).float()

    # aux texture in Metal: rgb = L * (1 - c_clip), a = M0
    aux = torch.cat([L_sdr_bchw * (1.0 - c_clip), M0], dim=1)

    from diff_optics_calibration import multi_scale_gaussian_blur
    near_blur = multi_scale_gaussian_blur(aux, 0.0045 * short_side)
    mid_blur = multi_scale_gaussian_blur(aux, 0.0160 * short_side)

    M_near = near_blur[:, 3:4]
    M_mid = mid_blur[:, 3:4]
    P_iso = torch.clamp((c_clip - M_mid) / (c_clip + 0.02), 0.0, 1.0)

    Y_near = torch.clamp((near_blur[:, 0:3] * luma_w).sum(dim=1, keepdim=True) / torch.clamp(1.0 - M_near, min=0.08), 0.0, 1.5)
    Y_mid = torch.clamp((mid_blur[:, 0:3] * luma_w).sum(dim=1, keepdim=True) / torch.clamp(1.0 - M_mid, min=0.08), 0.0, 1.5)

    scene_mean_y = yN.mean(dim=(2, 3), keepdim=True)
    log_mean_y = torch.clamp((torch.log2(torch.clamp(scene_mean_y, min=1e-4)) + 8.0) / 8.0, 0.0, 1.0).expand_as(mN)

    # Recover unclipped corona hue from mid_blur.rgb (fallback to warm-neutral if completely surrounded by white)
    hue_src = mid_blur[:, 0:3] + 0.25 * near_blur[:, 0:3]
    hm = hue_src.amax(dim=1, keepdim=True)
    default_hue = torch.tensor([1.0, 0.94, 0.86], device=L_sdr_bchw.device).view(1, 3, 1, 1)
    hue_n = torch.where(hm > 1e-4, hue_src / torch.clamp(hm, min=1e-4), default_hue)
    blend_w = torch.clamp(hm / 0.04, 0.0, 1.0)
    corona_hue = default_hue * (1.0 - blend_w) + hue_n * blend_w

    feats = torch.cat([
        mN,                       # 0
        yN,                       # 1
        sat,                      # 2
        c_clip,                   # 3
        M_near,                   # 4
        M_mid,                    # 5
        P_iso,                    # 6
        Y_near,                   # 7
        Y_mid,                    # 8
        log_mean_y,               # 9
        corona_hue[:, 0:1],       # 10
        corona_hue[:, 2:3],       # 11
    ], dim=1)
    return feats, c_clip, corona_hue, scene_mean_y


class HighlightMLP(nn.Module):
    """12 -> 24 -> 16 -> 4 inline-Metal MLP (780 parameters total)."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(12, 24)
        self.fc2 = nn.Linear(24, 16)
        self.fc3 = nn.Linear(16, 4)

    def forward(self, feats_bchw, L_sdr, c_clip, corona_hue):
        # Permute (B, 12, H, W) -> (B, H, W, 12)
        x = feats_bchw.permute(0, 2, 3, 1)
        h1 = F.silu(self.fc1(x))
        h2 = F.silu(self.fc2(h1))
        out = self.fc3(h2).permute(0, 3, 1, 2)

        # out[:, 0:1]: predicted log2 radiance boost in [0, 8.0] EV, gated by c_clip
        pred_ev = 8.0 * torch.sigmoid(out[:, 0:1]) * c_clip
        # out[:, 1:4]: residual chromaticity refinement around corona_hue
        raw_hue = torch.clamp(corona_hue + 0.25 * torch.tanh(out[:, 1:4]), 0.05, 1.0)
        pred_hue = raw_hue / torch.clamp(raw_hue.amax(dim=1, keepdim=True), min=1e-4)

        m = L_sdr.amax(dim=1, keepdim=True)
        L_rec = L_sdr * (1.0 - c_clip) + (m * torch.exp2(pred_ev) * pred_hue) * c_clip
        return L_rec, pred_ev, pred_hue


def claude_heuristic_baseline(L_sdr_bchw):
    """Exact reproduction of Claude's v1.2 heuristic prepBKernel for quantitative benchmark."""
    B, _, H, W = L_sdr_bchw.shape
    short_side = float(min(H, W))
    m = L_sdr_bchw.amax(dim=1, keepdim=True)
    t = torch.clamp((m - 0.80) / (0.98 - 0.80), 0.0, 1.0)
    c = t * t * (3.0 - 2.0 * t)
    M0 = (m >= 0.98).float()
    aux = torch.cat([L_sdr_bchw * (1.0 - c), M0], dim=1)
    from diff_optics_calibration import multi_scale_gaussian_blur
    ab = multi_scale_gaussian_blur(aux, 0.015 * short_side)
    Mb = ab[:, 3:4]
    P = torch.clamp((M0 - Mb) / (M0 + 1e-3), 0.0, 1.0)
    luma_w = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
    meanY = (aux[:, 0:3] * luma_w).sum(dim=1, keepdim=True).mean(dim=(2, 3), keepdim=True)
    tn = torch.clamp((meanY - 0.03) / (0.12 - 0.03), 0.0, 1.0)
    N = 1.0 - tn * tn * (3.0 - 2.0 * tn)
    Ept = 3.0 * (1.0 - N) + 5.5 * N
    ev = c * (0.5 * (1.0 - P) + Ept * P)
    hue = ab[:, 0:3]
    hm = hue.amax(dim=1, keepdim=True)
    def_h = torch.tensor([1.0, 0.93, 0.82]).view(1, 3, 1, 1)
    hueN = torch.where(hm > 1e-4, hue / torch.clamp(hm, min=1e-4), def_h)
    bw = torch.clamp(hm / 0.05, 0.0, 1.0)
    hueN = def_h * (1.0 - bw) + hueN * bw
    Lh = L_sdr_bchw * (1.0 - c) + (m * torch.exp2(ev) * hueN) * c
    return Lh


def export_swift_weights(model: HighlightMLP, out_swift_path: str):
    """Export flattened float32 array in exact row-major order for Metal constant buffer."""
    # Layout:
    #   W1: [24, 12] (288), B1: [24] (24)  -> offset 0..311
    #   W2: [16, 24] (384), B2: [16] (16)  -> offset 312..711
    #   W3: [4,  16] (64),  B3: [4]  (4)   -> offset 712..779
    parts = [
        model.fc1.weight.detach().cpu().numpy().ravel(),
        model.fc1.bias.detach().cpu().numpy().ravel(),
        model.fc2.weight.detach().cpu().numpy().ravel(),
        model.fc2.bias.detach().cpu().numpy().ravel(),
        model.fc3.weight.detach().cpu().numpy().ravel(),
        model.fc3.bias.detach().cpu().numpy().ravel(),
    ]
    flat = np.concatenate(parts).astype(np.float32)
    assert len(flat) == 780, f"Expected 780 weights, got {len(flat)}"

    # Save raw JSON for Python verification suite
    with open(os.path.join(OUT_DIR, "neural_highlight_weights.json"), "w", encoding="utf-8") as f:
        json.dump({"count": 780, "layout": "W1(24x12),B1(24),W2(16x24),B2(16),W3(4x16),B3(4)", "weights": [round(float(x), 6) for x in flat]}, f)

    lines = [
        "import Foundation",
        "",
        "/// PyTorch 训练的实时取景与 SDR 相册导入「削顶高光辐射度 & 色度恢复」轻量神经网络权重",
        "/// 结构：12 -> 24 (SiLU) -> 16 (SiLU) -> 4，共 780 个 Float 参数（常驻 Apple GPU L1 常量缓存，推理开销 < 0.35ms）",
        "/// 内存布局：W1[24×12](0..<288), B1[24](288..<312), W2[16×24](312..<696), B2[16](696..<712), W3[4×16](712..<776), B3[4](776..<780)",
        "enum NeuralHighlightWeights {",
        "    static let count = 780",
        "    static let data: [Float] = [",
    ]
    for i in range(0, len(flat), 12):
        chunk = ", ".join(f"{float(v):.6f}" for v in flat[i:i+12])
        comma = "," if i + 12 < len(flat) else ""
        lines.append(f"        {chunk}{comma}")
    lines.append("    ]")
    lines.append("}")
    lines.append("")
    with open(out_swift_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Exported 780 trained neural weights to {out_swift_path}")


def main():
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)

    print("=== Generating Physical HDR + Real RAW DNG Training & Validation Dataset ===")
    dng_crops = load_real_dng_linear_crops(256)

    n_train, n_val = 140, 28
    X_feats, X_sdr, X_clip, X_hue, Y_true = [], [], [], [], []
    val_sdr_list, val_true_list = [], []

    for idx in range(n_train + n_val):
        base = dng_crops[idx % len(dng_crops)] if (dng_crops and idx % 2 == 0) else None
        L_true = synthesize_hdr_training_scene(rng, base_crop=base, size=256)
        L_sdr = simulate_ios_sdr_capture(L_true)

        t_true = torch.from_numpy(L_true).permute(2, 0, 1).unsqueeze(0)
        t_sdr = torch.from_numpy(L_sdr).permute(2, 0, 1).unsqueeze(0)
        feats, c_clip, c_hue, _ = extract_metal_exact_features(t_sdr)

        if idx < n_train:
            X_feats.append(feats)
            X_sdr.append(t_sdr)
            X_clip.append(c_clip)
            X_hue.append(c_hue)
            Y_true.append(t_true)
        else:
            val_sdr_list.append(t_sdr)
            val_true_list.append(t_true)

    X_feats = torch.cat(X_feats, dim=0)
    X_sdr = torch.cat(X_sdr, dim=0)
    X_clip = torch.cat(X_clip, dim=0)
    X_hue = torch.cat(X_hue, dim=0)
    Y_true = torch.cat(Y_true, dim=0)

    val_sdr = torch.cat(val_sdr_list, dim=0)
    val_true = torch.cat(val_true_list, dim=0)
    val_feats, val_clip, val_hue, _ = extract_metal_exact_features(val_sdr)

    print(f"Dataset ready: Train={X_sdr.shape}, Val={val_sdr.shape}")

    model = HighlightMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=2e-4)

    from diff_optics_calibration import multi_scale_gaussian_blur
    with torch.no_grad():
        Y_halo_near_all = multi_scale_gaussian_blur(Y_true, 1.5)
        Y_halo_wide_all = multi_scale_gaussian_blur(Y_true, 8.0)

    batch_size = 28
    for epoch in range(1, 181):
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        for i in range(0, n_train, batch_size):
            b = perm[i:i+batch_size]
            opt.zero_grad()
            L_rec, pred_ev, pred_hue = model(X_feats[b], X_sdr[b], X_clip[b], X_hue[b])
            Yt = Y_true[b]

            # 1. Log2 radiance perceptual loss across highlighted pixels & whole frame
            log_rec = torch.log2(L_rec + 0.015)
            log_gt = torch.log2(Yt + 0.015)
            w_hl = 1.0 + 8.0 * X_clip[b]
            loss_rad = (w_hl * F.huber_loss(log_rec, log_gt, reduction="none", delta=0.35)).mean()

            # 2. Post-Optical-Diffusion Halo Fidelity Loss!
            halo_rec_near = multi_scale_gaussian_blur(L_rec, 1.5)
            halo_rec_wide = multi_scale_gaussian_blur(L_rec, 8.0)
            loss_halo = (
                F.l1_loss(torch.log2(halo_rec_near + 0.02), torch.log2(Y_halo_near_all[b] + 0.02)) +
                1.5 * F.l1_loss(torch.log2(halo_rec_wide + 0.02), torch.log2(Y_halo_wide_all[b] + 0.02))
            )

            # 3. False-positive suppression on diffuse white surfaces (true max < 1.8)
            gt_max = Yt.amax(dim=1, keepdim=True)
            diffuse_white_mask = ((gt_max < 1.8) & (X_clip[b] > 0.2)).float()
            gt_ev = torch.clamp(torch.log2(torch.clamp(gt_max, min=1.0)), 0.0, 8.0)
            loss_fp = (diffuse_white_mask * torch.relu(pred_ev - gt_ev - 0.15) ** 2).mean() * 4.0

            loss = loss_rad + 1.2 * loss_halo + loss_fp
            loss.backward()
            opt.step()
            ep_loss += float(loss) * len(b)
        sched.step()
        if epoch in (1, 45, 90, 135, 180):
            print(f"  Epoch {epoch:3d}/180 | train_loss={ep_loss / n_train:.4f}")

    # Benchmark on held-out validation set against (a) Raw clipped SDR, (b) Claude v1.2 heuristic prepBKernel
    with torch.no_grad():
        L_neural, _, _ = model(val_feats, val_sdr, val_clip, val_hue)
        L_claude = claude_heuristic_baseline(val_sdr)

        hl_mask = (val_clip > 0.25).expand_as(val_true)

        def eval_candidate(name, L_pred):
            # Log2 radiance RMSE on clipped highlight zones
            rad_rmse = float(torch.sqrt(F.mse_loss(torch.log2(L_pred[hl_mask] + 0.02), torch.log2(val_true[hl_mask] + 0.02))))
            # Simulate applying calibrated HDF + Pearlescent PSF in linear space, then shoulder tone-map to sRGB!
            def apply_test_hdf(L_in):
                b1 = multi_scale_gaussian_blur(L_in, 1.1)
                b2 = multi_scale_gaussian_blur(L_in, 3.8)
                b3 = multi_scale_gaussian_blur(L_in, 14.0)
                O = 0.72 * L_in + 0.19 * b1 + 0.05 * b2 + 0.04 * b3
                knee = 0.78
                m = O.amax(dim=1, keepdim=True).clamp(min=1e-6)
                r = 1.0 - knee
                rolled = knee + r * (1.0 - torch.exp(-torch.clamp(m - knee, min=0.0) / r))
                O_sdr = torch.clamp(torch.where(m > knee, O * (rolled / m), O), 0.0, 1.0)
                low = 12.92 * O_sdr
                high = 1.055 * torch.pow(torch.clamp(O_sdr, min=1e-7), 1.0 / 2.4) - 0.055
                return torch.where(O_sdr <= 0.0031308, low, high)

            srgb_gt = apply_test_hdf(val_true)
            srgb_pr = apply_test_hdf(L_pred)
            mse = float(F.mse_loss(srgb_pr, srgb_gt))
            psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
            print(f"  [Benchmark] {name:28s} | Highlight Log2-RMSE: {rad_rmse:.3f} EV | Post-Diffusion Halo PSNR: {psnr:.2f} dB")
            return {"highlight_log2_rmse_ev": round(rad_rmse, 4), "post_diffusion_psnr_db": round(psnr, 2)}

        m_sdr = eval_candidate("No Reconstruction (8-bit SDR)", val_sdr)
        m_claude = eval_candidate("Claude v1.2 Heuristic prepB", L_claude)
        m_neural = eval_candidate("Trained Neural HighlightMLP", L_neural)

        metrics = {"sdr_clipped": m_sdr, "claude_v1_2_heuristic": m_claude, "trained_neural_mlp": m_neural}
        with open(os.path.join(OUT_DIR, "neural_highlight_benchmark.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    export_swift_weights(model, os.path.join(OUT_DIR, "NeuralHighlightWeights.swift"))


if __name__ == "__main__":
    main()
