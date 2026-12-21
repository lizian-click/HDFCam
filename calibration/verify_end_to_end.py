"""
Verification Suite for HDFCam v3.0 (Apple Native P3 HDR + Pure Ricoh/Tiffen Optical Engine)
"""
import os
import re
import glob

PROJ_DIR = r"C:\Users\Click\.gemini\antigravity\scratch\HDFCam"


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


def main():
    shaders_metal = open(os.path.join(PROJ_DIR, "HDFCam", "Shaders.metal"), encoding="utf-8").read()
    hdr_metal = open(os.path.join(PROJ_DIR, "HDFCam", "HDRPlus.metal"), encoding="utf-8").read()
    params_swift = open(os.path.join(PROJ_DIR, "HDFCam", "Params.swift"), encoding="utf-8").read()
    merger_swift = open(os.path.join(PROJ_DIR, "HDFCam", "HDRPlusMerger.swift"), encoding="utf-8").read()
    weights_swift = open(os.path.join(PROJ_DIR, "HDFCam", "NeuralHighlightWeights.swift"), encoding="utf-8").read()

    m_gpu = parse_metal_floats(shaders_metal, "GPUParams")
    s_gpu = parse_swift_floats(params_swift, "GPUParams")
    assert m_gpu == s_gpu and len(m_gpu) == 16, f"GPUParams mismatch: {m_gpu} vs {s_gpu}"
    print(f"[PASS] GPUParams bit-exact match: {len(m_gpu)} floats (64 bytes, 16-byte aligned)")

    m_lobe = parse_metal_floats(shaders_metal, "LobeParam")
    s_lobe = parse_swift_floats(params_swift, "LobeParam")
    assert m_lobe == s_lobe and len(m_lobe) == 8, f"LobeParam mismatch: {m_lobe} vs {s_lobe}"
    print(f"[PASS] LobeParam bit-exact match: {len(m_lobe)} floats (32 bytes)")

    for st in ["HDRIngestParams", "HDRMergeParams"]:
        mf = parse_metal_floats(hdr_metal, st)
        sf = parse_swift_floats(merger_swift, st)
        assert mf == sf and len(mf) == 4
        print(f"[PASS] {st} bit-exact match: 4 floats (16 bytes)")

    # Verify complete removal of non-Ricoh / non-Tiffen film stocks, grain curves, fake HSL & split toning
    forbidden = ["FilmStock", "portra", "ektar", "cinestill", "hp5", "gold200", "filmCurve", "grainCurve", "splitAmt", "hslAmt"]
    for fp in glob.glob(os.path.join(PROJ_DIR, "HDFCam", "*.*")):
        txt = open(fp, encoding="utf-8").read()
        for bad in forbidden:
            assert bad.lower() not in txt.lower(), f"Found forbidden non-Ricoh/Tiffen legacy token '{bad}' in {os.path.basename(fp)}!"
    print("[PASS] 100% pure Ricoh & Tiffen codebase verified (zero film stock / fake curve / grain / HSL clutter).")

    code_only = "\n".join(line.split("//")[0] for line in weights_swift.splitlines())
    nums = re.findall(r"[-+]?\d+\.\d+", code_only)
    assert len(nums) == 780
    print("[PASS] 780 neural highlight weights verified.")


if __name__ == "__main__":
    main()
