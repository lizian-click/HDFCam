import Foundation
import simd

// MARK: - GPU 端结构（与 Shaders.metal 16 个 float = 64 字节位级严格对齐）

struct GPUParams {
    var exposure: Float = 0
    var clipLevel: Float = 1
    var linearInput: Float = 0
    var neuralBoost: Float = 0
    var edrHeadroom: Float = 4.0
    var linearOutput: Float = 0
    var fTotal: Float = 0
    var veilR: Float = 0, veilG: Float = 0, veilB: Float = 0
    var soften: Float = 0
    var softT: Float = 0
    var gritScale: Float = 1
    var shortSide: Float = 1000
    var bypass: Float = 0
    var pad0: Float = 0
}

// 8 个 float = 32 字节
struct LobeParam {
    var r: Float = 0, g: Float = 0, b: Float = 0
    var desat: Float = 0
    var grit: Float = 0
    var active: Float = 0
    var pad0: Float = 0, pad1: Float = 0
}

struct Lobe {
    var sigmaPx: Float
    var rgb: SIMD3<Float>
    var desat: Float
    var grit: Float
}

// MARK: - 纯粹理光 (Ricoh) & 天芬 (Tiffen) 物理标定光学滤镜矩阵（零胶片曲线、零偏色、100% 承接 iPhone 17 Pro Max 原生色彩）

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
    var isTiffen: Bool { !isRicoh && self != .native }
}

struct Look: Equatable {
    var hdf: Float = 0              // 理光 GR IV HDF 强度 [0 .. 1.35]
    var hdfWide: Float = 0          // 理光 HDF 远场大气宽晕 [0 .. 1.0]
    var virtualAperture: Float = 0  // 0 = 自动耦合 iPhone 17 Pro Max 物理镜头真实光圈；>0 = 手动模拟 f/1.4 ~ f/11
    var blackSatin: Float = 0       // 天芬 黑丝绒 Black Satin 档位 [0 .. 4] -> 关 / 1/8 / 1/4 / 1/2 / 1
    var pearl: Float = 0            // 天芬 珠光 Pearlescent 档位 [0 .. 4]
    var glimmer: Float = 0          // 天芬 微光 Glimmerglass 档位 [0 .. 4]
    var bpm: Float = 0              // 天芬 黑柔 Black Pro-Mist 档位 [0 .. 4]
    var satin: Float = 0            // 天芬 柔缎 Pure Satin 档位 [0 .. 4]（ProVideoCoalition 影棚标定白柔缎）
    var exposure: Float = 0         // 线性曝光微调（默认 0 = 100% Apple 原生曝光）

    /// Display P3 亮度归一化：确保任何滤镜的光谱色散矢量绝不改变中性白与原生肤色的明度基准（lumaP3 === 1.0000）
    private static func normP3Tint(_ r: Float, _ g: Float, _ b: Float) -> SIMD3<Float> {
        let v = SIMD3<Float>(r, g, b)
        let y = 0.22897 * v.x + 0.69174 * v.y + 0.07929 * v.z
        return v / max(y, 1e-5)
    }

    /// 理光 HDF 3D 光瞳径向墨滴密度积分定律：S(N) = 0.28 + 0.72 * min(1.30, (2.8 / N)^2)
    static func pupilApertureFactor(fNumber: Float) -> Float {
        let N = max(fNumber, 1.2)
        let rSq = min(Float(1.30), pow(2.8 / N, 2))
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
    }

    func build(shortSide H: Float, clipLevel: Float, linearInput: Bool,
               lensFNumber: Float, useNeuralHighlight: Bool,
               edrHeadroom: Float, linearOutput: Bool, bypass: Bool) -> Built {
        var p = GPUParams()
        let pct: (Float) -> Float = { $0 / 100.0 * H }

        var raw: [Lobe] = []
        var fSum: Float = 0
        var veil = SIMD3<Float>(0, 0, 0)
        var soften: Float = 0
        var softSigmaPct: Float = 0

        func add(f: Float, _ shape: [(Float, Float)], tint: SIMD3<Float>, desat: Float = 0, grit: Float = 0, sigmaScale: Float = 1) {
            guard f > 0.0004 else { return }
            fSum += f
            for (w, s) in shape {
                raw.append(Lobe(sigmaPx: pct(s * sigmaScale), rgb: tint * (w * f), desat: desat, grit: grit))
            }
        }

        // 1. 理光 GR IV HDF（官网同机位对 + DCW 26MP 全尺寸原图可微标定 + 3D 光瞳光圈积分耦合）
        let effFNumber = virtualAperture > 0.5 ? virtualAperture : lensFNumber
        let pupilGain = Look.pupilApertureFactor(fNumber: effFNumber)
        let hdfTint = Look.normP3Tint(0.992, 1.000, 0.962)
        let fHdf = 0.255 * hdf * pupilGain
        add(f: fHdf, [(0.843, 0.42), (0.128, 1.30), (0.029, 4.80)], tint: hdfTint)
        add(f: 0.112 * hdfWide * min(max(hdf, 0.35), 1.0) * pupilGain, [(1.0, 9.40)], tint: hdfTint)

        // 2. 天芬 黑丝绒 Tiffen Black Satin（ProVideoCoalition 影棚三脚架组标定：深黑锁死、金暖收敛光晕、毛孔柔化 + 散景微焦散）
        let fBS = Look.grade(blackSatin, [0.040, 0.066, 0.102, 0.152])
        let bsTint = Look.normP3Tint(1.012, 1.000, 0.932)
        add(f: fBS, [(0.755, 0.48), (0.195, 1.65), (0.050, 4.80)], tint: bsTint, grit: 0.95)
        veil += bsTint * (0.018 * fBS)
        if blackSatin > 0.01 {
            soften = max(soften, Look.grade(blackSatin, [0.18, 0.28, 0.40, 0.52]))
            softSigmaPct = max(softSigmaPct, 0.060)
        }

        // 3. 天芬 珠光 Tiffen Pearlescent（ProVideoCoalition 影棚三脚架组标定：四级奶油宽包络 + 粉彩去饱和 + 数码锐边柔化）
        let fPearl = Look.grade(pearl, [0.052, 0.094, 0.156, 0.245])
        let pearlTint = Look.normP3Tint(1.004, 0.996, 0.990)
        add(f: fPearl, [(0.380, 0.55), (0.315, 1.95), (0.225, 5.20), (0.080, 10.80)], tint: pearlTint, desat: 0.26)
        veil += pearlTint * (0.095 * fPearl)
        if pearl > 0.01 {
            soften = max(soften, Look.grade(pearl, [0.22, 0.34, 0.46, 0.58]))
            softSigmaPct = max(softSigmaPct, 0.075)
        }

        // 4. 天芬 微光 Tiffen Glimmerglass（Tiffen 官方三联实拍标定：99.1% 眉眼锐度保持 + 清透冷晶星点柔晕）
        let fGlim = Look.grade(glimmer, [0.036, 0.060, 0.094, 0.142])
        let glimTint = Look.normP3Tint(0.978, 1.000, 1.022)
        add(f: fGlim, [(0.685, 0.46), (0.265, 1.75), (0.050, 5.00)], tint: glimTint, desat: 0.12, grit: 0.30)
        veil += glimTint * (0.045 * fGlim)
        if glimmer > 0.01 {
            soften = max(soften, Look.grade(glimmer, [0.06, 0.10, 0.15, 0.20]))
            softSigmaPct = max(softSigmaPct, 0.045)
        }

        // 5. 天芬 黑柔 Tiffen Black Pro-Mist（Tiffen 官方三联实拍标定：经典电影宽拖尾弥散 + 柔和氛围阴影包裹）
        let fBPM = Look.grade(bpm, [0.058, 0.098, 0.158, 0.238])
        let bpmTint = Look.normP3Tint(1.008, 0.992, 0.945)
        add(f: fBPM, [(0.415, 0.75), (0.340, 2.85), (0.245, 11.20)],
            tint: bpmTint, desat: 0.06, grit: 0.42, sigmaScale: pow(1.12, max(bpm - 1, 0)))
        veil += bpmTint * (0.085 * fBPM)

        // 6. 天芬 柔缎 Tiffen Pure Satin（ProVideoCoalition 影棚 Satin 1/2/3 实拍标定：无碳黑吸光、更通透丝滑的白柔缎高光与肤质抛光）
        let fSat = Look.grade(satin, [0.046, 0.078, 0.125, 0.188])
        let satTint = Look.normP3Tint(1.002, 1.000, 0.985)
        add(f: fSat, [(0.420, 0.50), (0.460, 1.85), (0.120, 5.20)], tint: satTint, desat: 0.10)
        veil += satTint * (0.065 * fSat)
        if satin > 0.01 {
            soften = max(soften, Look.grade(satin, [0.20, 0.32, 0.44, 0.56]))
            softSigmaPct = max(softSigmaPct, 0.065)
        }

        // 严格能量守恒上限保护（fTotal <= 0.42）
        let scale: Float = fSum > 0.42 ? (0.42 / fSum) : 1.0
        for i in raw.indices { raw[i].rgb *= scale }
        p.fTotal = fSum * scale
        veil *= scale
        p.veilR = veil.x; p.veilG = veil.y; p.veilB = veil.z

        p.soften = soften
        let softPx = pct(softSigmaPct)
        p.softT = min(max((softPx - 0.9) / 0.9, 0), 1)
        p.gritScale = max(pct(0.055), 0.6)

        p.exposure = exposure
        p.clipLevel = clipLevel
        p.linearInput = linearInput ? 1 : 0
        p.neuralBoost = useNeuralHighlight ? 1.0 : 0.0
        p.edrHeadroom = edrHeadroom
        p.linearOutput = linearOutput ? 1 : 0
        p.shortSide = H
        p.bypass = bypass ? 1 : 0

        return Built(params: p, lobes: Look.merge(raw, maxCount: 6))
    }

    static func merge(_ input: [Lobe], maxCount: Int) -> [Lobe] {
        var l = input.sorted { $0.sigmaPx < $1.sigmaPx }
        func weight(_ x: Lobe) -> Float { max(x.rgb.x + x.rgb.y + x.rgb.z, 1e-6) }
        func combine(_ a: Lobe, _ b: Lobe) -> Lobe {
            let wa = weight(a), wb = weight(b), w = wa + wb
            let s = exp((log(a.sigmaPx) * wa + log(b.sigmaPx) * wb) / w)
            return Lobe(sigmaPx: s, rgb: a.rgb + b.rgb,
                        desat: (a.desat * wa + b.desat * wb) / w,
                        grit: (a.grit * wa + b.grit * wb) / w)
        }
        var i = 0
        while i + 1 < l.count {
            if l[i + 1].sigmaPx / l[i].sigmaPx < 1.32 {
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

    /// 构造某个纯光学滤镜档位的快捷方法
    static func preset(for kind: OpticalFilterKind) -> Look {
        switch kind {
        case .native:      return Look()
        case .ricohHDF:    return Look(hdf: 1.0, virtualAperture: 2.8)
        case .ricohNight:  return Look(hdf: 1.0, hdfWide: 0.42, virtualAperture: 2.0)
        case .blackSatin:  return Look(blackSatin: 2.0)   // 默认 1/4 黄金人像档
        case .pearlescent: return Look(pearl: 2.0)        // 默认 1/4 珠光档
        case .glimmer:     return Look(glimmer: 2.0)      // 默认 1/4 微光档
        case .blackMist:   return Look(bpm: 2.0)          // 默认 1/4 黑柔档
        case .tiffenSatin: return Look(satin: 2.0)        // 默认 1/4 柔缎档
        }
    }
}
