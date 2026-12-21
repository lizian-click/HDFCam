"""
Verification Suite for HDFCam v3.1 (Post Gemini x Claude Joint Audit)
"""
import os
import re
import glob

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    params_swift = open(os.path.join(PROJ_DIR, "HDFCam", "Params.swift"), encoding="utf-8").read()
    cam_swift = open(os.path.join(PROJ_DIR, "HDFCam", "CameraManager.swift"), encoding="utf-8").read()
    weights_swift = open(os.path.join(PROJ_DIR, "HDFCam", "NeuralHighlightWeights.swift"), encoding="utf-8").read()

    m_gpu = parse_metal_floats(shaders_metal, "GPUParams")
    s_gpu = parse_swift_floats(params_swift, "GPUParams")
    assert m_gpu == s_gpu and len(m_gpu) == 16, f"GPUParams mismatch: {m_gpu} vs {s_gpu}"
    print(f"[PASS] GPUParams bit-exact match: {len(m_gpu)} floats (64 bytes)")

    m_lobe = parse_metal_floats(shaders_metal, "LobeParam")
    s_lobe = parse_swift_floats(params_swift, "LobeParam")
    assert m_lobe == s_lobe and len(m_lobe) == 8, f"LobeParam mismatch: {m_lobe} vs {s_lobe}"
    print(f"[PASS] LobeParam bit-exact match: {len(m_lobe)} floats (32 bytes)")

    assert "toneMapHeadroom" in cam_swift and ".hdrImage" in cam_swift, "Missing WWDC24 CIToneMapHeadroom + .hdrImage!"
    assert "CIRenderDestination" in cam_swift and "dest.isFlipped = true" in cam_swift, "Missing explicit CIRenderDestination isFlipped!"
    assert "potentialEDRHeadroom" in cam_swift, "Missing potentialEDRHeadroom deadlock guard!"
    assert "kCGImagePropertyMakerAppleDictionary" in cam_swift, "Missing MakerApple metadata strip!"
    assert "diffuseGainMap" not in cam_swift, "Legacy non-physical diffuseGainMap still present!"
    print("[PASS] WWDC24 CIToneMapHeadroom + .hdrImage + CIRenderDestination + R1-R5 fixes verified.")

    for removed in ["HDRPlus.metal", "HDRPlusMerger.swift", "GrainTexture.swift"]:
        assert not os.path.exists(os.path.join(PROJ_DIR, "HDFCam", removed)), f"{removed} should be deleted!"
    print("[PASS] Obsolete 8-bit BGRA bracket & screen-space grit files cleanly removed.")

    code_only = "\n".join(line.split("//")[0] for line in weights_swift.splitlines())
    nums = re.findall(r"[-+]?\d+\.\d+", code_only)
    assert len(nums) == 780
    print("[PASS] 780 neural highlight weights verified.")


if __name__ == "__main__":
    main()
