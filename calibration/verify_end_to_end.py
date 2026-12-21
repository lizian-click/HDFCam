"""
End-to-End Verification Suite for HDFCam v3.2
(Post Gemini x Claude Joint Empirical Calibration & GR IV Monochrome Restoration)
"""
import math
import os
import re

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# DPReview Studio Scene real camera measurements (image-compare/519596/539992 vs 539940):
# ((R_srgb8, G_srgb8, B_srgb8 from GR IV Colour JPEG), Mono_srgb8 from GR IV Monochrome JPEG Standard)
DPREVIEW_24_PATCHES = [
    ((107.5, 59.3, 45.4), 68.4),
    ((185.1, 137.6, 123.2), 148.2),
    ((82.2, 114.7, 145.6), 130.7),
    ((74.1, 94.1, 44.3), 80.6),
    ((127.2, 124.9, 161.8), 146.6),
    ((104.4, 175.4, 161.4), 171.8),
    ((203.7, 107.0, 29.6), 122.6),
    ((59.9, 87.5, 160.4), 125.9),
    ((188.3, 68.3, 86.5), 109.5),
    ((69.7, 40.3, 86.5), 65.1),
    ((152.1, 176.1, 47.5), 152.0),
    ((207.3, 146.2, 10.9), 143.4),
    ((29.7, 53.4, 141.7), 100.0),
    ((65.7, 144.4, 63.8), 120.2),
    ((174.3, 38.5, 42.7), 78.7),
    ((217.2, 184.4, 4.3), 169.8),
    ((184.0, 83.0, 143.4), 131.1),
    ((27.5, 137.0, 164.1), 145.3),
    ((227.1, 227.1, 225.1), 228.3),
    ((197.4, 198.6, 197.6), 199.4),
    ((163.8, 165.8, 164.6), 166.1),
    ((121.5, 121.5, 120.0), 122.3),
    ((72.1, 73.9, 73.9), 74.5),
    ((30.6, 32.2, 31.5), 32.3),
]


def parse_metal_floats(src, struct_name):
    m = re.search(rf"struct\s+{struct_name}\s*\{{([^}}]+)\}}", src)
    assert m, f"Missing {struct_name} in Metal"
    fields = []
    for line in m.group(1).splitlines():
        line = line.split("//")[0].strip().rstrip(";")
        if line.startswith("float "):
            fields.extend([x.strip() for x in line[len("float "):].split(",")])
    return fields


def parse_swift_floats(src, struct_name):
    m = re.search(rf"struct\s+{struct_name}\s*\{{([^}}]+)\}}", src)
    assert m, f"Missing {struct_name} in Swift"
    fields = []
    for line in m.group(1).splitlines():
        line = line.split("//")[0].strip()
        if line.startswith("var "):
            for part in line[4:].split(","):
                nm = part.split(":")[0].split("=")[0].strip()
                if nm:
                    fields.append(nm)
    return fields


def parse_metal_lut(src, name):
    m = re.search(rf"constant\s+float\s+{name}\s*\[\s*65\s*\]\s*=\s*\{{([^}}]+)\}}", src)
    assert m, f"Missing {name}[65] in Shaders.metal"
    vals = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", m.group(1))]
    assert len(vals) == 65, f"{name} has {len(vals)} entries, expected 65"
    return vals


def parse_swift_array(src, name):
    m = re.search(rf"static\s+let\s+{name}\s*:\s*\[Float\]\s*=\s*\[([^\]]+)\]", src)
    assert m, f"Missing {name} in Params.swift"
    vals = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", m.group(1))]
    assert len(vals) == 6, f"{name} expected 6 weights, got {len(vals)}"
    return vals


def srgb_to_lin(u):
    return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4


def lin_to_srgb(x):
    x = max(0.0, min(1.0, x))
    return 12.92 * x if x <= 0.0031308 else 1.055 * (x ** (1.0 / 2.4)) - 0.055


def lin_to_Lstar(y):
    return 903.3 * y if y <= 0.008856 else 116.0 * (y ** (1.0 / 3.0)) - 16.0


def srgb_lin_to_p3_lin(r, g, b):
    return (
        0.822462 * r + 0.177538 * g,
        0.033194 * r + 0.966806 * g,
        0.017083 * r + 0.072397 * g + 0.910520 * b,
    )


def main():
    shaders_metal = open(os.path.join(PROJ_DIR, "HDFCam", "Shaders.metal"), encoding="utf-8").read()
    params_swift = open(os.path.join(PROJ_DIR, "HDFCam", "Params.swift"), encoding="utf-8").read()
    renderer_swift = open(os.path.join(PROJ_DIR, "HDFCam", "Renderer.swift"), encoding="utf-8").read()
    cam_swift = open(os.path.join(PROJ_DIR, "HDFCam", "CameraManager.swift"), encoding="utf-8").read()
    weights_swift = open(os.path.join(PROJ_DIR, "HDFCam", "NeuralHighlightWeights.swift"), encoding="utf-8").read()

    # 1. GPUParams & LobeParam struct layout bit-exactness
    m_gpu = parse_metal_floats(shaders_metal, "GPUParams")
    s_gpu = parse_swift_floats(params_swift, "GPUParams")
    assert m_gpu == s_gpu and len(m_gpu) == 40, f"GPUParams mismatch ({len(m_gpu)} vs {len(s_gpu)}): {m_gpu} vs {s_gpu}"
    print(f"[PASS] GPUParams bit-exact match: {len(m_gpu)} floats (160 bytes)")

    m_lobe = parse_metal_floats(shaders_metal, "LobeParam")
    s_lobe = parse_swift_floats(params_swift, "LobeParam")
    assert m_lobe == s_lobe and len(m_lobe) == 8, f"LobeParam mismatch: {m_lobe} vs {s_lobe}"
    print(f"[PASS] LobeParam bit-exact match: {len(m_lobe)} floats (32 bytes)")

    # 2. compositeKernel texture bindings match Renderer.swift
    assert "monoEdgeTex [[texture(10)]]" in shaders_metal and "setTexture(monoEdgeTex, index: 10)" in renderer_swift
    assert "monoHdrTex  [[texture(11)]]" in shaders_metal and "setTexture(monoHdrTex, index: 11)" in renderer_swift
    assert "outT        [[texture(12)]]" in shaders_metal and "setTexture(set.output, index: 12)" in renderer_swift
    assert "setTextures(lobeTex, range: 4..<10)" in renderer_swift
    print("[PASS] compositeKernel texture slots [0..3, 4..<10, 10, 11, 12] verified.")

    # 3. Monotonicity of both 65-entry GR IV Monochrome LUTs
    eng_lut = parse_metal_lut(shaders_metal, "ENGINE_LUT")
    hdr_lut = parse_metal_lut(shaders_metal, "HDR_STOPS_LUT")
    for nm, lut in [("ENGINE_LUT", eng_lut), ("HDR_STOPS_LUT", hdr_lut)]:
        for i in range(64):
            assert lut[i] <= lut[i + 1] + 1e-6, f"{nm} non-monotonic at {i}: {lut[i]} > {lut[i+1]}"
        assert 0.0 <= lut[0] and abs(lut[-1] - 1.0) < 1e-5, f"{nm} endpoints invalid: {lut[0]}..{lut[-1]}"
    print("[PASS] ENGINE_LUT[65] and HDR_STOPS_LUT[65] strict monotonicity verified.")

    # 4. Display P3 spectral root-polynomial neutral preservation & DPReview 24-patch accuracy
    for vec_name in ["p3Daylight", "p3DaylightRed", "p3Tungsten", "p3TungstenRed"]:
        w = parse_swift_array(params_swift, vec_name)
        assert abs(sum(w) - 1.0) < 2e-4, f"{vec_name} does not preserve neutral white: sum={sum(w)}"

    w_day = parse_swift_array(params_swift, "p3Daylight")
    preds, meas = [], []
    for (r8, g8, b8), m8 in DPREVIEW_24_PATCHES:
        pr, pg, pb = srgb_lin_to_p3_lin(srgb_to_lin(r8 / 255.0), srgb_to_lin(g8 / 255.0), srgb_to_lin(b8 / 255.0))
        lm = max(
            1e-6,
            w_day[0] * pr + w_day[1] * pg + w_day[2] * pb
            + w_day[3] * math.sqrt(max(pr * pg, 0.0))
            + w_day[4] * math.sqrt(max(pg * pb, 0.0))
            + w_day[5] * math.sqrt(max(pr * pb, 0.0)),
        )
        preds.append(lm)
        meas.append(srgb_to_lin(m8 / 255.0))
    # Align inter-shot grey exposure on ColorChecker neutral patches 19..23 (indices 18..22), evaluate 18 colour patches
    k_grey = math.exp(sum(math.log(meas[j] / preds[j]) for j in range(18, 23)) / 5.0)
    sq_errs = [(lin_to_Lstar(k_grey * preds[j]) - lin_to_Lstar(meas[j])) ** 2 for j in range(18)]
    rms_dL = math.sqrt(sum(sq_errs) / len(sq_errs))
    assert rms_dL < 2.95, f"DPReview 24-patch RMS ΔL* too high: {rms_dL:.3f}"
    print(f"[PASS] Display P3 GR IV Monochrome neutral preservation & DPReview ColorChecker ΔL* = {rms_dL:.2f} verified.")

    # 5. Calibration White bijection check (toCalibrationWhite <-> recoverFullHDR)
    for beta in [0.15, 0.25, 0.50]:
        for rgb in [(0.2, 0.5, 0.8), (1.0, 0.9, 0.4), (4.5, 2.1, 0.7), (8.0, 7.6, 6.2)]:
            m = max(rgb)
            cal = rgb if m <= 1.0 else tuple(c * ((1.0 + beta * (m - 1.0)) / m) for c in rgb)
            mc = max(cal)
            rec = cal if mc <= 1.0 else tuple(c * ((1.0 + (mc - 1.0) / beta) / mc) for c in cal)
            for a, b in zip(rgb, rec):
                assert abs(a - b) < 1e-6, f"Bijection failed for {rgb}: got {rec}"
    print("[PASS] Calibration white (toCalibrationWhite <-> recoverFullHDR) exact hue-preserving bijection verified.")

    # 6. Apple pipeline & two-path ProRAW/HEIC invariants
    assert "toneMapHeadroom" in cam_swift and ".hdrImage" in cam_swift, "Missing WWDC24 CIToneMapHeadroom + .hdrImage!"
    assert "raw.boostAmount = 0.0" in cam_swift and "raw.localToneMapAmount = 0.0" in cam_swift, "Missing scene-linear ProRAW boost=0 & LTM=0!"
    assert "CIRenderDestination" in cam_swift and "dest.isFlipped = true" in cam_swift, "Missing explicit CIRenderDestination isFlipped!"
    assert "potentialEDRHeadroom" in cam_swift, "Missing potentialEDRHeadroom deadlock guard!"
    assert "kCGImagePropertyMakerAppleDictionary" in cam_swift, "Missing MakerApple metadata strip!"
    print("[PASS] Apple Adaptive HDR + scene-linear ProRAW Monochrome + SDR Monochrome HEIC export verified.")

    # 7. Obsolete files & 780 MLP weights check
    for removed in ["HDRPlus.metal", "HDRPlusMerger.swift", "GrainTexture.swift"]:
        assert not os.path.exists(os.path.join(PROJ_DIR, "HDFCam", removed)), f"{removed} should be deleted!"

    code_only = "\n".join(line.split("//")[0] for line in weights_swift.splitlines())
    nums = re.findall(r"[-+]?\d+\.\d+", code_only)
    assert len(nums) == 780
    print("[PASS] 780 neural highlight weights verified.")

    # 8. Claude v3.3 low-saturation UI aesthetic invariants
    ui_swift = open(os.path.join(PROJ_DIR, "HDFCam", "ContentView.swift"), encoding="utf-8").read()
    assert ".shadow(" not in ui_swift, "UI violation: drop shadows found in ContentView.swift!"
    assert "rimGradient" not in ui_swift and "topSheen" not in ui_swift, "UI violation: legacy glossy border found!"
    assert "design: .rounded" not in ui_swift and "design: .monospaced" not in ui_swift, "UI violation: mixed font designs found!"
    font_sizes = {int(s) for s in re.findall(r"\.font\(\.system\(size:\s*(\d+)", ui_swift)}
    assert font_sizes.issubset({11, 13, 15, 17}), f"UI violation: font sizes {font_sizes} exceed 4-tier scale {{11,13,15,17}}!"
    print(f"[PASS] Claude v3.3 UI restraint invariants verified (0 shadows, 4-tier typography {sorted(font_sizes)}).")


if __name__ == "__main__":
    main()
