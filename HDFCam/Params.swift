import Foundation
import simd

// MARK: - GPU 端结构（与 Shaders.metal 16 个 float = 64 字节位级严格对齐）

struct GPUParams {
    var exposure: Float = 0
    var clipLevel: Float = 1
    var linearInput: Float = 0
    var inputIsSRGB: Float = 0
    var neuralBoost: Float = 0
    var writeAux: Float = 0
    var edrHeadroom: Float = 4.0
    var linearOutput: Float = 0
    var fCore: Float = 1.0
    var veilR: Float = 0, veilG: Float = 0, veilB: Float = 0
    var soften: Float = 0
    var bypass: Float = 0
    var shortSide: Float = 1000
    var pad0: Float = 0
}

// 8 个 float = 32 字节
struct LobeParam {
    var r: Float = 0, g: Float = 0, b: Float = 0
    var desat: Float = 0
    var active: Float = 0
    var pad0: Float = 0, pad1: Float = 0, pad2: Float = 0
}

struct Lobe {
    var sigmaPx: Float
    var rgb: SIMD3<Float>
    var desat: Float
}

// MARK: - 理光 (Ricoh) & 天芬 (Tiffen) 光学滤镜定义

enum OpticalFilterKind: String, CaseIterable, Identifiable {
    case native      = "原生"
    case ricohHDF    = "GR HDF"
    case ricohNight  = "HDF 宽晕"
    case blackSatin  = "黑丝绒"
    case pearlescent = "珠光"
    case glimmer     = "微光"
    case blackMist   = "黑柔"
    case tiffenSatin = "柔缎"

    var id: String { rawValue }

    var brandSubtitle: String {
        switch self {
        case .native:      return "Apple Photonic P3 HDR"
        case .ricohHDF:    return "RICOH GR IV · Highlight Diffusion"
        case .ricohNight:  return "RICOH GR IV · Full Dome Halo"
        case .blackSatin:  return "TIFFEN · Black Satin"
        case .pearlescent: return "TIFFEN · Pearlescent"
        case .glimmer:     return "TIFFEN · Glimmerglass"
        case .blackMist:   return "TIFFEN · Black Pro-Mist"
        case .tiffenSatin: return "TIFFEN · Pure Satin"
        }
    }

    var isRicoh: Bool { self == .ricohHDF || self == .ricohNight }
}

struct Look: Equatable {
    var hdf: Float = 0               // 理光 GR IV HDF 强度 [0 .. 1.35]
    var hdfWide: Float = 0           // 理光 HDF 物理圆顶宽晕分量（默认 0，对应实拍样张校准；推高后叠加 6.8%H~11.5%H 远场盘状光晕）
    var grAperture: Float = 2.8      // 模拟理光 GR 镜头光圈 f/2.0 ~ f/11（默认 f/2.8 全开，不再错误套用手机 f/1.78 光圈）
    var blackSatin: Float = 0        // 天芬 黑丝绒 Black Satin 档位 [0 .. 4] -> 关 / 1/8 / 1/4 / 1/2 / 1
    var pearl: Float = 0             // 天芬 珠光 Pearlescent 档位 [0 .. 4]
    var glimmer: Float = 0           // 天芬 微光 Glimmerglass 档位 [0 .. 4]
    var bpm: Float = 0               // 天芬 黑柔 Black Pro-Mist 档位 [0 .. 4]
    var satin: Float = 0             // 天芬 柔缎 Pure Satin 档位 [0 .. 4]
    var exposure: Float = 0          // 线性曝光微调（档）

    /// Display P3 (D65) 亮度归一化：确保任何滤镜色调偏置绝不改变中性灰与肤色的明度基准（lumaP3 === 1.0000）
    private static func normP3Tint(_ r: Float, _ g: Float, _ b: Float) -> SIMD3<Float> {
        let v = SIMD3<Float>(r, g, b)
        let y = 0.22897 * v.x + 0.69174 * v.y + 0.07929 * v.z
        return v / max(y, 1e-5)
    }

    /// 模拟理光 GR 光阑外圈墨滴渐密风格响应：f/2.8 为 1.00，收小至 f/5.6 为 0.46，f/8 为 0.37
    static func grApertureFactor(fNumber: Float) -> Float {
        let N = min(max(fNumber, 2.0), 11.0)
        let rSq = min(Float(1.18), pow(2.8 / N, 2))
        return 0.28 + 0.72 * rSq
    }

    private static func grade(_ g: Float, _ v: [Float]) -> Float {
        let t = [0] + v
        let x = min(max(g, 0), 4)
        let i = min(Int(x), 3)
        let f = x - Float(i)
        return t[i] + (t[i + 1] - t[i]) * f
    }

    struct Built {
        var params: GPUParams
        var lobes: [Lobe]
        var softSigmaPx: Float
    }

    func build(shortSide H: Float, clipLevel: Float, linearInput: Bool,
               inputIsSRGB: Bool, neuralBoost: Float,
               edrHeadroom: Float, linearOutput: Bool, bypass: Bool) -> Built {
        var p = GPUParams()
        let pct: (Float) -> Float = { $0 / 100.0 * H }

        var raw: [Lobe] = []
        var fScatter: Float = 0
        var veil = SIMD3<Float>(0, 0, 0)
        var soften: Float = 0
        var softSigmaPct: Float = 0.075

        func add(f: Float, _ shape: [(Float, Float)], tint: SIMD3<Float>, desat: Float = 0, sigmaScale: Float = 1) {
            guard f > 0.0004 else { return }
            fScatter += f
            for (w, s) in shape {
                raw.append(Lobe(sigmaPx: pct(s * sigmaScale), rgb: tint * (w * f), desat: desat))
            }
        }

        // 1. 理光 GR IV HDF：
        //    近段双高斯（0.45%H + 1.45%H）按理光官方与 note.com 实拍开/关样张校准，保留深邃黑位；
        //    宽晕滑杆（6.8%H + 11.5%H）对齐 hdfsim 波动光学求解器（θ=15°, r90≈14.6%H）的球冠折射盘包络，默认关闭，强逆光按需开启。
        let apGain = Look.grApertureFactor(fNumber: grAperture)
        let hdfTint = Look.normP3Tint(0.994, 1.000, 0.968)
        add(f: 0.258 * hdf * apGain, [(0.820, 0.45), (0.180, 1.45)], tint: hdfTint)
        add(f: 0.124 * hdfWide * min(max(hdf, 0.35), 1.0) * apGain, [(0.55, 6.80), (0.45, 11.50)], tint: hdfTint)

        // 2. 天芬 黑丝绒 Tiffen Black Satin：收敛暖调光晕 + 极低暗部抬升 + 细微光学柔化
        let fBS = Look.grade(blackSatin, [0.038, 0.064, 0.098, 0.145])
        let bsTint = Look.normP3Tint(1.012, 1.000, 0.935)
        add(f: fBS, [(0.62, 0.55), (0.32, 1.85), (0.06, 5.20)], tint: bsTint)
        veil += bsTint * (0.016 * fBS)
        if blackSatin > 0.01 {
            soften = max(soften, Look.grade(blackSatin, [0.16, 0.25, 0.36, 0.46]))
            softSigmaPct = max(softSigmaPct, 0.070)
        }

        // 3. 天芬 珠光 Tiffen Pearlescent：宽包络奶油光晕 + 散射去饱和 + 柔和高频过渡
        let fPearl = Look.grade(pearl, [0.050, 0.090, 0.150, 0.235])
        let pearlTint = Look.normP3Tint(1.004, 0.996, 0.990)
        add(f: fPearl, [(0.36, 0.65), (0.34, 2.20), (0.22, 5.80), (0.08, 11.20)], tint: pearlTint, desat: 0.26)
        veil += pearlTint * (0.080 * fPearl)
        if pearl > 0.01 {
            soften = max(soften, Look.grade(pearl, [0.20, 0.32, 0.44, 0.55]))
            softSigmaPct = max(softSigmaPct, 0.085)
        }

        // 4. 天芬 微光 Tiffen Glimmerglass：高表观锐度保持 + 干净微冷晶透光晕
        let fGlim = Look.grade(glimmer, [0.035, 0.058, 0.090, 0.135])
        let glimTint = Look.normP3Tint(0.980, 1.000, 1.020)
        add(f: fGlim, [(0.66, 0.48), (0.28, 1.80), (0.06, 5.00)], tint: glimTint, desat: 0.12)
        veil += glimTint * (0.038 * fGlim)
        if glimmer > 0.01 {
            soften = max(soften, Look.grade(glimmer, [0.05, 0.08, 0.12, 0.16]))
            softSigmaPct = max(softSigmaPct, 0.055)
        }

        // 5. 天芬 黑柔 Tiffen Black Pro-Mist：长幂律拖尾四瓣近似（延伸至 15%H）+ 复古柔和暗部包裹
        let fBPM = Look.grade(bpm, [0.056, 0.096, 0.155, 0.232])
        let bpmTint = Look.normP3Tint(1.008, 0.992, 0.946)
        add(f: fBPM, [(0.36, 0.75), (0.30, 2.80), (0.22, 8.20), (0.12, 15.00)],
            tint: bpmTint, desat: 0.06, sigmaScale: pow(1.10, max(bpm - 1, 0)))
        veil += bpmTint * (0.075 * fBPM)

        // 6. 天芬 柔缎 Tiffen Pure Satin：通透白柔缎光晕与柔和肤质细节过渡
        let fSat = Look.grade(satin, [0.044, 0.075, 0.120, 0.180])
        let satTint = Look.normP3Tint(1.002, 1.000, 0.986)
        add(f: fSat, [(0.42, 0.52), (0.44, 1.90), (0.14, 5.40)], tint: satTint, desat: 0.10)
        veil += satTint * (0.058 * fSat)
        if satin > 0.01 {
            soften = max(soften, Look.grade(satin, [0.18, 0.28, 0.40, 0.50]))
            softSigmaPct = max(softSigmaPct, 0.072)
        }

        // 严格总能量守恒：把遮幕眩光亮度一并计入总散射预算，确保 fCore + fScatter + veilLuma === 1.0000
        let veilLuma = 0.22897 * veil.x + 0.69174 * veil.y + 0.07929 * veil.z
        let totalNonCore = fScatter + veilLuma
        let scale: Float = totalNonCore > 0.44 ? (0.44 / totalNonCore) : 1.0
        for i in raw.indices { raw[i].rgb *= scale }
        veil *= scale

        p.fCore = max(1.0 - totalNonCore * scale, 0.56)
        p.veilR = veil.x; p.veilG = veil.y; p.veilB = veil.z
        p.soften = soften

        p.exposure = exposure
        p.clipLevel = clipLevel
        p.linearInput = linearInput ? 1 : 0
        p.inputIsSRGB = inputIsSRGB ? 1 : 0
        p.neuralBoost = neuralBoost
        p.writeAux = neuralBoost > 0.01 ? 1 : 0
        p.edrHeadroom = edrHeadroom
        p.linearOutput = linearOutput ? 1 : 0
        p.bypass = bypass ? 1 : 0
        p.shortSide = H

        return Built(params: p, lobes: Look.merge(raw, maxCount: 6), softSigmaPx: max(pct(softSigmaPct), 0.65))
    }

    static func merge(_ input: [Lobe], maxCount: Int) -> [Lobe] {
        var l = input.sorted { $0.sigmaPx < $1.sigmaPx }
        func weight(_ x: Lobe) -> Float { max(x.rgb.x + x.rgb.y + x.rgb.z, 1e-6) }
        func combine(_ a: Lobe, _ b: Lobe) -> Lobe {
            let wa = weight(a), wb = weight(b), w = wa + wb
            let s = exp((log(a.sigmaPx) * wa + log(b.sigmaPx) * wb) / w)
            return Lobe(sigmaPx: s, rgb: a.rgb + b.rgb,
                        desat: (a.desat * wa + b.desat * wb) / w)
        }
        var i = 0
        while i + 1 < l.count {
            if l[i + 1].sigmaPx / l[i].sigmaPx < 1.30 {
                l[i] = combine(l[i], l[i + 1]); l.remove(at: i + 1)
            } else { i += 1 }
        }
        while l.count > maxCount {
            var best = 0
            var bestRatio = Float.greatestFiniteMagnitude
            for j in 0..<(l.count - 1) {
                let r = l[j + 1].sigmaPx / l[j].sigmaPx
                if r < bestRatio { bestRatio = r; best = j }
            }
            l[best] = combine(l[best], l[best + 1]); l.remove(at: best + 1)
        }
        return l
    }

    static func preset(for kind: OpticalFilterKind) -> Look {
        switch kind {
        case .native:      return Look()
        case .ricohHDF:    return Look(hdf: 1.0, grAperture: 2.8)
        case .ricohNight:  return Look(hdf: 1.0, hdfWide: 0.35, grAperture: 2.8)
        case .blackSatin:  return Look(blackSatin: 2.0)
        case .pearlescent: return Look(pearl: 2.0)
        case .glimmer:     return Look(glimmer: 2.0)
        case .blackMist:   return Look(bpm: 2.0)
        case .tiffenSatin: return Look(satin: 2.0)
        }
    }
}
