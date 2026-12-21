"""
Motion-Masked & Tone-Curve-Decoupled Differentiable 3D Optical Filter Calibration (v2)
======================================================================================
Eliminates live-subject motion bias and camera AE/tone-curve drift on real tripod pairs:
  1. Registers stationary structures + masks out moving human/LED regions using
     away-from-halo structural consistency & DIS dense flow check.
  2. Fits camera AE/gamma drift strictly on dark/midtone non-halo background zones FIRST,
     then solves pure optical multi-lobe scattering PSF, spectral halo dispersion tint,
     halo desaturation, and veiling glare on stationary highlight-to-shadow transitions!
  3. Includes the 26MP (4128x6192) Digital Camera World GR IV HDF pair + Ricoh Official
     tripod window pair + ProVideoCoalition stationary lamp Scene B (1148..1194) +
     2001y Tiffen Official Glimmerglass vs Black Pro-Mist stationary practical lamp panel.
"""
import os
import json
import math
import numpy as np
from PIL import Image
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

from diff_optics_calibration import (
    PAIR_DIR, OUT_DIR, srgb_to_linear_np, linear_to_srgb_torch,
    multi_scale_gaussian_blur, bimodal_wave_optics_hdf_check
)


def register_and_mask_stationary(clean_rgb, filt_rgb, work_long=720):
    """
    Resize to work_long, align stationary rigid structures via edge phase-correlation,
    and build a strict stationary validity mask that rejects moving people/hair while
    preserving stationary lamps, window edges, and halo falloff zones.
    """
    h, w, _ = clean_rgb.shape
    sc = work_long / max(h, w)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    c_sm = cv2.resize(clean_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    f_sm = cv2.resize(filt_rgb, (nw, nh), interpolation=cv2.INTER_AREA)

    # Edge-based subpixel translation on unclipped stationary edges
    cg = cv2.cvtColor(c_sm, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fg = cv2.cvtColor(f_sm, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ce = cv2.Sobel(np.minimum(cg, 230.0), cv2.CV_32F, 1, 1, ksize=3)
    fe = cv2.Sobel(np.minimum(fg, 230.0), cv2.CV_32F, 1, 1, ksize=3)
    (dx, dy), _ = cv2.phaseCorrelate(ce, fe)
    if abs(dx) > 30 or abs(dy) > 30:
        dx, dy = 0.0, 0.0
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    f_al = cv2.warpAffine(f_sm, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    fg_al = cv2.cvtColor(f_al, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Estimate dense optical flow on midtones to detect if a human model moved locally!
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow = dis.calc(np.minimum(cg, 230).astype(np.uint8), np.minimum(fg_al, 230).astype(np.uint8), None)
    flow_mag = np.hypot(flow[..., 0], flow[..., 1])

    # Identify highlight & halo zones (where intensity difference is optical bloom, NOT motion!)
    bright_src = (cg > 205).astype(np.uint8)
    halo_zone = cv2.dilate(bright_src, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))) > 0

    # A pixel is valid stationary optical data if local flow < 2.2px OR it's inside the stationary lamp halo zone
    # (provided the underlying lamp core itself didn't move > 4px)
    valid = (flow_mag < 2.2) | (halo_zone & (flow_mag < 5.5))
    # Exclude 16px border
    border = np.zeros_like(valid)
    border[16:-16, 16:-16] = True
    valid = valid & border

    # Background zone (far from any bright light halo) used strictly to calibrate AE/tone-curve drift!
    far_from_halo = ~(cv2.dilate(bright_src, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (111, 111))) > 0)
    bg_valid = valid & far_from_halo & (cg > 12) & (cg < 190)

    return c_sm, f_al, valid, bg_valid, (float(dx), float(dy))


def match_background_tone(clean_lin, filt_lin, bg_mask):
    """Fit per-channel linear exposure gain + black-point offset on non-halo stationary background."""
    if bg_mask.sum() < 150:
        return np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    gains = np.ones(3, dtype=np.float32)
    offsets = np.zeros(3, dtype=np.float32)
    for c in range(3):
        x = clean_lin[..., c][bg_mask]
        y = filt_lin[..., c][bg_mask]
        # Robust median ratio for exposure gain
        med_x = float(np.median(x))
        med_y = float(np.median(y))
        g = np.clip(med_y / max(med_x, 1e-3), 0.80, 1.25)
        gains[c] = g
        # 5th percentile shadow floor difference (captures base AE black lift vs optical veil)
        p10_diff = float(np.percentile(y - g * x, 15))
        offsets[c] = np.clip(p10_diff, -0.02, 0.03)
    return gains, offsets


def calibrate_pair_group(group_name, pairs_list, basis_pct=(0.14, 0.45, 1.60, 4.80, 10.80), fixed_hl_ev=None):
    """
    Calibrate one or more Clean-vs-Filtered pairs for a specific filter & grade.
    pairs_list: [(clean_rgb, filt_rgb, weight), ...]
    """
    prepared = []
    for clean_rgb, filt_rgb, pw in pairs_list:
        c_sm, f_al, valid, bg_valid, shift = register_and_mask_stationary(clean_rgb, filt_rgb, work_long=720)
        c_lin = srgb_to_linear_np(c_sm / 255.0)
        f_lin = srgb_to_linear_np(f_al / 255.0)
        gains, _ = match_background_tone(c_lin, f_lin, bg_valid)

        ct = torch.from_numpy(c_lin).permute(2, 0, 1).unsqueeze(0)
        ft_srgb = torch.from_numpy((f_al / 255.0).astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
        c_srgb = torch.from_numpy((c_sm / 255.0).astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
        vmask = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0).unsqueeze(0)

        max_c = ct.amax(dim=1, keepdim=True)
        t = torch.clamp((max_c - 0.76) / 0.22, 0.0, 1.0)
        clip_m = t * t * (3.0 - 2.0 * t)

        short_side = float(min(c_sm.shape[:2]))
        B_base, B_clip = [], []
        for pct in basis_pct:
            sig = (pct / 100.0) * short_side
            B_base.append(multi_scale_gaussian_blur(ct, sig))
            B_clip.append(multi_scale_gaussian_blur(ct * clip_m, sig))

        # Baseline RMSE after pure AE gain normalization (zero diffusion)
        c_ae = linear_to_srgb_torch(torch.clamp(ct * torch.tensor(gains).view(1, 3, 1, 1), 0.0, 1.0))
        valid_bool = vmask.expand_as(ft_srgb) > 0.5
        raw_rmse = float(torch.sqrt(F.mse_loss(c_ae[valid_bool], ft_srgb[valid_bool]))) * 255.0

        prepared.append({
            "ct": ct, "ft_srgb": ft_srgb, "vmask": vmask, "valid_bool": valid_bool,
            "clip_m": clip_m, "B_base": B_base, "B_clip": B_clip,
            "gains": torch.tensor(gains, dtype=torch.float32).view(1, 3, 1, 1),
            "raw_rmse": raw_rmse, "valid_frac": float(valid.mean()), "shift": shift, "pw": pw
        })

    nb = len(basis_pct)
    lobe_logits = nn.Parameter(torch.tensor([-4.2, -3.0, -3.2, -3.8, -4.5]))
    tint_raw = nn.Parameter(torch.zeros(2))  # R and B relative to G=1.0
    desat_raw = nn.Parameter(torch.tensor(-2.2))
    veil_raw = nn.Parameter(torch.tensor(-4.8))
    hl_raw = nn.Parameter(torch.full((len(prepared),), 0.0))

    params = [lobe_logits, tint_raw, desat_raw, veil_raw]
    if fixed_hl_ev is None:
        params.append(hl_raw)
    opt = torch.optim.Adam(params, lr=0.04)

    luma_w = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)

    def decode_params():
        w = F.softplus(lobe_logits) * 0.12
        ft = torch.clamp(w.sum(), max=0.42)
        w = w * (ft / (w.sum() + 1e-8))
        tr = 1.0 + 0.12 * torch.tanh(tint_raw[0])
        tb = 1.0 + 0.12 * torch.tanh(tint_raw[1])
        tint = torch.stack([tr, torch.tensor(1.0), tb])
        desat = 0.50 * torch.sigmoid(desat_raw)
        veil = 0.06 * torch.sigmoid(veil_raw)
        return w, tint, desat, veil

    for _ in range(240):
        opt.zero_grad()
        w, tint, desat, veil = decode_params()
        ft = w.sum()
        loss = 0.0
        for pi, P in enumerate(prepared):
            hl_ev = torch.tensor(fixed_hl_ev) if fixed_hl_ev is not None else (0.4 + 2.8 * torch.sigmoid(hl_raw[pi]))
            eg = torch.exp2(hl_ev) - 1.0
            L_in = P["ct"] + eg * (P["ct"] * P["clip_m"])
            out = (1.0 - ft) * L_in
            for b in range(nb):
                sb = P["B_base"][b] + eg * P["B_clip"][b]
                if b > 0:
                    s_y = (sb * luma_w).sum(dim=1, keepdim=True)
                    sb = (sb * (1.0 - desat) + s_y * desat) * tint.view(1, 3, 1, 1)
                out = out + w[b] * sb
            mean_y = (P["ct"] * luma_w).sum(dim=1, keepdim=True).mean()
            out = (out + veil * mean_y * tint.view(1, 3, 1, 1)) * P["gains"]

            # Soft camera shoulder at knee=0.82
            knee = 0.82
            m = out.amax(dim=1, keepdim=True).clamp(min=1e-6)
            r = 1.0 - knee
            rolled = knee + r * (1.0 - torch.exp(-torch.clamp(m - knee, min=0.0) / r))
            out_sdr = torch.clamp(torch.where(m > knee, out * (rolled / m), out), 0.0, 1.0)
            pred_srgb = linear_to_srgb_torch(out_sdr)

            # Weight halo neighborhoods 3x higher so halo shape & rolloff dominate over flat wall noise!
            halo_w = 1.0 + 3.0 * multi_scale_gaussian_blur(P["clip_m"], 18.0)
            pix_err = F.huber_loss(pred_srgb, P["ft_srgb"], reduction="none", delta=0.03)
            masked_loss = (pix_err * halo_w * P["vmask"]).sum() / (P["vmask"].sum() * 3.0 + 1e-6)
            loss = loss + P["pw"] * masked_loss

        # L1 sparsity on wide lobes unless strongly supported by data
        loss = loss + 0.0015 * (w[3] + 1.5 * w[4])
        loss.backward()
        opt.step()

    with torch.no_grad():
        w, tint, desat, veil = decode_params()
        ft = w.sum()
        fit_rmses, raw_rmses = [], []
        for pi, P in enumerate(prepared):
            hl_ev = torch.tensor(fixed_hl_ev) if fixed_hl_ev is not None else (0.4 + 2.8 * torch.sigmoid(hl_raw[pi]))
            eg = torch.exp2(hl_ev) - 1.0
            out = (1.0 - ft) * (P["ct"] + eg * (P["ct"] * P["clip_m"]))
            for b in range(nb):
                sb = P["B_base"][b] + eg * P["B_clip"][b]
                if b > 0:
                    s_y = (sb * luma_w).sum(dim=1, keepdim=True)
                    sb = (sb * (1.0 - desat) + s_y * desat) * tint.view(1, 3, 1, 1)
                out = out + w[b] * sb
            mean_y = (P["ct"] * luma_w).sum(dim=1, keepdim=True).mean()
            out = (out + veil * mean_y * tint.view(1, 3, 1, 1)) * P["gains"]
            knee = 0.82
            m = out.amax(dim=1, keepdim=True).clamp(min=1e-6)
            r = 1.0 - knee
            rolled = knee + r * (1.0 - torch.exp(-torch.clamp(m - knee, min=0.0) / r))
            pred_srgb = linear_to_srgb_torch(torch.clamp(torch.where(m > knee, out * (rolled / m), out), 0.0, 1.0))
            fr = float(torch.sqrt(F.mse_loss(pred_srgb[P["valid_bool"]], P["ft_srgb"][P["valid_bool"]]))) * 255.0
            fit_rmses.append(fr)
            raw_rmses.append(P["raw_rmse"])

        w_list = [round(float(x), 5) for x in w]
        t_list = [round(float(x), 4) for x in tint]
        res = {
            "basis_pct": list(basis_pct),
            "lobe_weights": w_list,
            "f_total": round(float(ft), 5),
            "tint_rgb": t_list,
            "desat": round(float(desat), 4),
            "veil": round(float(veil), 5),
            "ae_aligned_raw_rmse_8bit": round(float(np.mean(raw_rmses)), 2),
            "calibrated_rmse_8bit": round(float(np.mean(fit_rmses)), 2),
            "stationary_valid_pct": round(100.0 * float(np.mean([p["valid_frac"] for p in prepared])), 1),
        }
        print(f"  {group_name:22s} | valid={res['stationary_valid_pct']:4.1f}% | f_tot={res['f_total']:.4f} | lobes={w_list} | tint={t_list} | desat={res['desat']:.2f} | veil={res['veil']:.4f} | RMSE {res['ae_aligned_raw_rmse_8bit']:5.2f} -> {res['calibrated_rmse_8bit']:5.2f}")
        return res


def main():
    torch.manual_seed(42)
    print("=== Motion-Masked & AE-Decoupled Differentiable 3D Optical Calibration ===")
    final_cal = {}

    # 1. Ricoh GR IV HDF: Combine Official Tripod Window Pair (sec-img05 -> sec-img04)
    #    + Full 26MP Uncropped Digital Camera World Sun/Flower Pair (dskCVnRNvdgyGPHC6C88pE -> wyTQMYDRKGzGxXfchXtyNG)!
    hdf_pairs = []
    p_off1 = os.path.join(PAIR_DIR, "ricoh_gr4_jp_sec-img05.jpg")
    p_on1 = os.path.join(PAIR_DIR, "ricoh_gr4_jp_sec-img04.jpg")
    if os.path.exists(p_off1) and os.path.exists(p_on1):
        hdf_pairs.append((np.array(Image.open(p_off1).convert("RGB")), np.array(Image.open(p_on1).convert("RGB")), 1.0))

    p_dcw_off = os.path.join(PAIR_DIR, "dcw_dskCVnRNvdgyGPHC6C88pE.jpg")
    p_dcw_on = os.path.join(PAIR_DIR, "dcw_wyTQMYDRKGzGxXfchXtyNG.jpg")
    if os.path.exists(p_dcw_off) and os.path.exists(p_dcw_on):
        print("  Loading 26MP (4128x6192) Digital Camera World GR IV HDF uncropped pair...")
        im_off = np.array(Image.open(p_dcw_off).convert("RGB"))
        im_on = np.array(Image.open(p_dcw_on).convert("RGB"))
        hdf_pairs.append((im_off, im_on, 1.5))

    final_cal["Ricoh_GR_IV_HDF"] = calibrate_pair_group(
        "Ricoh_GR_IV_HDF", hdf_pairs, basis_pct=(0.14, 0.42, 1.30, 4.50, 9.40)
    )
    final_cal["Ricoh_GR_IV_HDF"]["pupil_3d_aperture_model"] = bimodal_wave_optics_hdf_check()

    # 2. Tiffen Studio Pairs (Scene B _1148 has a large stationary studio practical lamp in background + portrait;
    #    crop upper-right / lamp + stationary studio background or use motion-masked full frame across Scene A & B!)
    ref_A = np.array(Image.open(os.path.join(PAIR_DIR, "pvc_1-No_Filter_0987.jpg")).convert("RGB"))
    ref_B = np.array(Image.open(os.path.join(PAIR_DIR, "pvc_1-No_Filter_1148.jpg")).convert("RGB"))

    pvc_items = [
        ("Tiffen_Black_Satin_1", "pvc_5-Black_Satin_1_0999.jpg", "pvc_5-Black_Satin_1_1164.jpg"),
        ("Tiffen_Black_Satin_2", "pvc_6-Black_Satin_2_for_real_probably_0971.jpg", "pvc_6-Black_Satin_2_1170.jpg"),
        ("Tiffen_Black_Satin_3", "pvc_7-Black_Satin_3_1003.jpg", "pvc_7-Black_Satin_3_1175.jpg"),
        ("Tiffen_Pearlescent_1_2", "pvc_8-Pearl_1_2_1016.jpg", "pvc_8-Pearl_1_2_1184.jpg"),
        ("Tiffen_Pearlescent_1",   "pvc_9-Pearl_1_1011.jpg",   "pvc_9-Pearl_1_1192.jpg"),
        ("Tiffen_Pearlescent_2",   "pvc_10-Pearl_2_1018.jpg",  "pvc_10-Pearl_2_1194.jpg"),
    ]
    for name, fnA, fnB in pvc_items:
        imA = np.array(Image.open(os.path.join(PAIR_DIR, fnA)).convert("RGB"))
        imB = np.array(Image.open(os.path.join(PAIR_DIR, fnB)).convert("RGB"))
        final_cal[name] = calibrate_pair_group(name, [(ref_A, imA, 0.8), (ref_B, imB, 1.2)])

    # 3. Tiffen Official 3-Panel Comparison (No Filter vs Black Pro-Mist 1 vs Glimmerglass 1)
    p3_path = os.path.join(PAIR_DIR, "2001y_20230506-010453.png")
    if os.path.exists(p3_path):
        im3 = np.array(Image.open(p3_path).convert("RGB"))
        H, W, _ = im3.shape
        pw = W // 3
        # Trim text overlay at bottom/top & border gutters
        panels = [im3[36:H-56, i*pw + 18:(i+1)*pw - 18] for i in range(3)]
        contrasts = [float(np.std(cv2.Laplacian(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), cv2.CV_32F))) for p in panels]
        order = np.argsort(-np.array(contrasts))
        clean_p, glim_p, bpm_p = panels[order[0]], panels[order[1]], panels[order[2]]
        final_cal["Tiffen_Glimmerglass_1"] = calibrate_pair_group("Tiffen_Glimmerglass_1", [(clean_p, glim_p, 1.0)])
        final_cal["Tiffen_Black_Pro_Mist_1"] = calibrate_pair_group("Tiffen_Black_Pro_Mist_1", [(clean_p, bpm_p, 1.0)])

    out_p = os.path.join(OUT_DIR, "calibrated_filters_v2.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(final_cal, f, indent=2, ensure_ascii=False)
    print(f"\nSaved motion-masked calibrated optical profiles to {out_p}")


if __name__ == "__main__":
    main()
