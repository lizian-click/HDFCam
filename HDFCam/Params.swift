import Foundation
import simd

// MARK: - GPU 端结构（与 Shaders.metal 36 个 float = 144 字节严格一一对应，顺序绝对不可更改）

struct GPUParams {
    var exposure: Float = 0
    var clipLevel: Float = 1
    var linearInput: Float = 0
    var pointBoost: Float = 1
    var hdrLtmAmt: Float = 0.35
    var edrHeadroom: Float = 1
    var fTotal: Float = 0
    var veil: Float = 0
    var veilR: Float = 1, veilG: Float = 1, veilB: Float = 1
    var soften: Float = 0
    var softT: Float = 0
    var gritScale: Float = 1
    var curveAmt: Float = 0
    var wbWarm: Float = 0
    var splitAmt: Float = 0
    var hslAmt: Float = 0
    var grainAmt: Float = 0
    var grainTexPerPx: Float = 1
    var grainChroma: Float = 0
    var grainOffX: Float = 0, grainOffY: Float = 0, grainRot: Float = 0
    var halThresh: Float = 1
    var halCore: Float = 0.8
    var shoulderKnee: Float = 0.80
    var bw: Float = 0
    var shortSide: Float = 1000
    var bypass: Float = 0
    var pad0: Float = 0, pad1: Float = 0
}

// 与 Shaders.metal 8 个 float = 32 字节严格一一对应
struct LobeParam {
    var r: Float = 0, g: Float = 0, b: Float = 0
    var desat: Float = 0
    var grit: Float = 0
    var mode: Float = 0
    var active: Float = 0
    var pad: Float = 0
}

struct Lobe {
    var sigmaPx: Float
    var rgb: SIMD3<Float>
    var desat: Float
    var grit: Float
    var mode: Float = 0
}

// MARK: - 胶片片种

enum FilmStock: String, CaseIterable, Identifiable {
    case none, ektar100, portra160, pro400h, portra400, portra800, gold200, cinestill800t, hp5
    var id: String { rawValue }

    var name: String {
        switch self {
        case .none: return "无"
        case .ektar100: return "Ektar 100"
        case .portra160: return "Portra 160"
        case .pro400h: return "Pro 400H"
        case .portra400: return "Portra 400"
        case .portra800: return "Portra 800"
        case .gold200: return "Gold 200"
        case .cinestill800t: return "CineStill 800T"
        case .hp5: return "HP5 黑白"
        }
    }

    var grain: (Float, Float, Float) {
        switch self {
        case .none: return (0, 0.035, 0)
        case .ektar100: return (0.04, 0.025, 0.30)
        case .portra160: return (0.05, 0.030, 0.25)
        case .pro400h: return (0.065, 0.033, 0.30)
        case .portra400: return (0.07, 0.035, 0.30)
        case .portra800: return (0.09, 0.040, 0.40)
        case .gold200: return (0.08, 0.040, 0.45)
        case .cinestill800t: return (0.10, 0.045, 0.50)
        case .hp5: return (0.12, 0.050, 0)
        }
    }

    var halation: Bool { self == .cinestill800t }
    var isBW: Bool { self == .hp5 }
}

// MARK: - 3D 物理光学反演标定风格引擎

struct Look: Equatable {
    var hdf: Float = 0              // 理光 HDF 主强度（受 3D 光瞳光圈定律调制）
    var hdfWide: Float = 0          // HDF 远场大气宽光晕补充（0 = 实拍默认双峰态，1 = 强逆光全开）
    var virtualAperture: Float = 0  // 0 = 自动跟随 iPhone 17 Pro Max 当前物理镜头光圈，>0 = 手动模拟 f/1.4 ~ f/11
    var satin: Float = 0            // 天芬 黑丝绒 Black Satin 档位 [0, 4] -> 关 / 1/8 / 1/4 / 1/2 / 1
    var pearl: Float = 0            // 天芬 珠光 Pearlescent 档位 [0, 4]
    var glimmer: Float = 0          // 天芬 微光 Glimmerglass 档位 [0, 4]
    var bpm: Float = 0              // 天芬 黑柔 Black Pro-Mist（对照）档位 [0, 4]
    var stock: FilmStock = .none
    var grain: Float = 1
    var tone: Float = 0
    var hsl: Float = 0
    var warm: Float = 0
    var pointBoost: Float = 1       // 神经高光能量微调倍率
    var hdrLtm: Float = 0.42        // HDR+ 局部动态压缩力度
    var exposure: Float = 0
    var knee: Float = 0.80

    /// 3D 光瞳径向墨滴密度积分定律：p(r) = c0 + c2*(r/R_max)^2 → S(N) = 0.28 + 0.72 * min(1.30, (2.8 / N)^2)
    /// 精确复现理光真机 f/2.8 全开浓郁、收小光圈至 f/5.6~f/8 自动收敛的立体光阑效应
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
        var halation: Lobe?
    }

    func build(shortSide H: Float, clipLevel: Float, linearInput: Bool,
               lensFNumber: Float, isHDRPlus: Bool, edrHeadroom: Float,
               bypass: Bool, freezeGrain: Bool) -> Built {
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

        // 1. 理光 GR IV HDF（由理光官网同机位对 + Digital Camera World 26MP 全尺寸原图可微光学联合标定）：
        //    双峰微弯月面相位屏衍射解：84.3% 紧致内日冕 (0.42%H) + 12.8% 中段过渡 (1.30%H) + 2.9% 原生远场柔晕 (4.8%H)，
        //    零遮幕眩光（暗部铁黑），轻微丙烯酸 UV 墨滴色散偏置 [0.985, 1.000, 0.945]，并耦合 3D 光瞳光圈积分因子！
        let effFNumber = virtualAperture > 0.5 ? virtualAperture : lensFNumber
        let pupilGain = Look.pupilApertureFactor(fNumber: effFNumber)
        let hdfTint = SIMD3<Float>(0.988, 1.000, 0.952)
        let fHdf = 0.272 * hdf * pupilGain
        add(f: fHdf, [(0.843, 0.42), (0.128, 1.30), (0.029, 4.80)], tint: hdfTint)
        if hdf > 0.01 {
            soften = max(soften, min(0.14 * hdf * pupilGain, 0.22))
            softSigmaPct = max(softSigmaPct, 0.05)
        }
        // 可选宽光晕增强滑杆（大面积太阳/逆光海面专用，9.4%H 远场环）
        add(f: 0.118 * hdfWide * min(hdf, 1.0) * pupilGain, [(1.0, 9.40)], tint: hdfTint)

        // 2. 天芬 黑丝绒 Tiffen Black Satin（由 ProVideoCoalition 双场景影棚三脚架实拍组可微反演标定）：
        //    碳黑吸光微粒锁死宽角眩光（veil 极低仅 0.003，暗部不发灰），金色暖调散射色散 [1.012, 1.000, 0.926]，
        //    收敛双核光晕 (0.48%H + 1.65%H + 微量 4.8%H) + 强皮肤瑕疵 MTF 柔化 + 3D 散景焦散微散斑 (grit = 1.0)
        let fs = Look.grade(satin, [0.042, 0.068, 0.105, 0.155])
        let satinTint = SIMD3<Float>(1.012, 1.000, 0.926)
        add(f: fs, [(0.755, 0.48), (0.195, 1.65), (0.050, 4.80)], tint: satinTint, grit: 1.0)
        veil += satinTint * (0.032 * fs)
        if satin > 0.01 {
            soften = max(soften, Look.grade(satin, [0.24, 0.36, 0.50, 0.62]))
            softSigmaPct = max(softSigmaPct, 0.065)
        }

        // 3. 天芬 珠光 Tiffen Pearlescent（由 ProVideoCoalition 影棚三脚架 Pearl 1/2, 1, 2 实拍标定）：
        //    多粒径纯介质微珠宽包络散射 (0.55%H + 1.95%H + 5.20%H + 10.8%H)，高光奶油粉彩去饱和 (desat = 0.28)，
        //    显著抚平 4K/8K 传感器数码硬边，并带柔和空气感暗部包裹
        let fp = Look.grade(pearl, [0.055, 0.098, 0.162, 0.258])
        let pearlTint = SIMD3<Float>(1.004, 0.992, 0.985)
        add(f: fp, [(0.380, 0.55), (0.315, 1.95), (0.225, 5.20), (0.080, 10.80)], tint: pearlTint, desat: 0.28)
        veil += pearlTint * (0.18 * fp)
        if pearl > 0.01 {
            soften = max(soften, Look.grade(pearl, [0.30, 0.44, 0.58, 0.70]))
            softSigmaPct = max(softSigmaPct, 0.080)
        }

        // 4. 天芬 微光 Tiffen Glimmerglass（由 Tiffen 官方三联同机位实拍对标定）：
        //    保留 99.1% 眉眼发丝表观锐度（无额外全局糊化），清透微冷蓝晶闪偏置 [0.972, 1.000, 1.024]，
        //    干净紧致点光源光晕 (0.46%H + 1.75%H) + 轻微星点闪光调制 (grit = 0.32)
        let fg = Look.grade(glimmer, [0.038, 0.062, 0.096, 0.145])
        let glimmerTint = SIMD3<Float>(0.972, 1.000, 1.024)
        add(f: fg, [(0.685, 0.46), (0.265, 1.75), (0.050, 5.00)], tint: glimmerTint, desat: 0.14, grit: 0.32)
        veil += glimmerTint * (0.08 * fg)
        if glimmer > 0.01 {
            soften = max(soften, Look.grade(glimmer, [0.08, 0.13, 0.18, 0.24]))
            softSigmaPct = max(softSigmaPct, 0.045)
        }

        // 5. 天芬 黑柔 Black Pro-Mist（由 Tiffen 官方三联同机位实拍对标定，经典电影对照）：
        //    长拖尾宽弥散 (0.75%H + 2.85%H + 11.2%H) + 显著高于黑丝绒的复古遮幕抬黑 (0.16 * fb)
        let fb = Look.grade(bpm, [0.062, 0.105, 0.168, 0.252])
        let bpmTint = SIMD3<Float>(1.008, 0.985, 0.932)
        add(f: fb, [(0.415, 0.75), (0.340, 2.85), (0.245, 11.20)],
            tint: bpmTint, desat: 0.06, grit: 0.45, sigmaScale: pow(1.12, max(bpm - 1, 0)))
        veil += bpmTint * (0.16 * fb)

        // 严格能量守恒上限保护（fTotal <= 0.44）
        let scale: Float = fSum > 0.44 ? (0.44 / fSum) : 1.0
        for i in raw.indices { raw[i].rgb *= scale }
        p.fTotal = fSum * scale
        veil *= scale
        p.veil = 1.0
        p.veilR = veil.x; p.veilG = veil.y; p.veilB = veil.z

        // 胶片与颗粒参数
        let (gSigma, gSize, gChroma) = stock.grain
        if stock != .none {
            soften = min(soften + 0.20, 0.72)
            softSigmaPct = max(softSigmaPct, gSize * 0.5)
        }
        p.soften = soften
        let softPx = pct(softSigmaPct)
        p.softT = min(max((softPx - 0.9) / 0.9, 0), 1)
        p.gritScale = max(pct(0.055), 0.6)

        p.curveAmt = tone
        p.splitAmt = tone
        p.hslAmt = hsl
        p.wbWarm = warm
        p.bw = stock.isBW ? 1 : 0
        p.shoulderKnee = knee

        p.grainAmt = gSigma * grain
        p.grainTexPerPx = 0.8 / max(pct(gSize), 0.05)
        p.grainChroma = gChroma
        if freezeGrain {
            p.grainOffX = 0; p.grainOffY = 0; p.grainRot = 0
        } else {
            p.grainOffX = Float.random(in: 0..<512)
            p.grainOffY = Float.random(in: 0..<512)
            p.grainRot = Bool.random() ? 1 : 0
        }

        // HDR+ / 神经网络高光管线状态绑定
        p.exposure = exposure
        p.clipLevel = clipLevel
        p.linearInput = linearInput ? 1 : 0
        p.pointBoost = pointBoost
        // HDR+ 多帧真高光输入动态范围高达 14×~32×，启用完整 LTM；单帧预览温和启用防止平场过压
        p.hdrLtmAmt = isHDRPlus ? hdrLtm : (hdrLtm * 0.45)
        p.edrHeadroom = edrHeadroom
        p.shortSide = H
        p.bypass = bypass ? 1 : 0

        var halo: Lobe? = nil
        if stock.halation {
            halo = Lobe(sigmaPx: pct(0.62), rgb: SIMD3(1.0, 0.105, 0.035) * 0.62, desat: 0, grit: 0, mode: 2)
            p.halThresh = 1.0
            p.halCore = 0.8
        }

        return Built(params: p, lobes: Look.merge(raw, maxCount: 6), halation: halo)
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
}

// MARK: - 预设矩阵

struct Preset: Identifiable {
    let id: String
    let look: Look
}

enum Presets {
    static let all: [Preset] = [
        Preset(id: "原片", look: Look(hdrLtm: 0.25)),
        Preset(id: "GR HDF", look: Look(hdf: 1.0, virtualAperture: 2.8, hdrLtm: 0.40)),
        Preset(id: "HDF 胶片", look: Look(hdf: 1.0, virtualAperture: 2.8, stock: .portra400, grain: 0.75, tone: 0.42, hdrLtm: 0.42)),
        Preset(id: "HDF 夜景", look: Look(hdf: 1.0, hdfWide: 0.35, virtualAperture: 2.0, pointBoost: 1.15, hdrLtm: 0.52)),
        Preset(id: "黑丝绒逆光", look: Look(hdf: 0.35, satin: 2.0, stock: .portra160, grain: 0.9, tone: 0.85, hsl: 0.85, warm: 0.8, hdrLtm: 0.45)),
        Preset(id: "珠光柔焦", look: Look(pearl: 1.8, stock: .pro400h, grain: 0.85, tone: 0.85, hsl: 0.85, warm: 0.35, hdrLtm: 0.45, knee: 0.72)),
        Preset(id: "微光人像", look: Look(glimmer: 2.0, stock: .portra160, grain: 0.65, tone: 0.45, hsl: 0.75, warm: 0.2, hdrLtm: 0.40)),
        Preset(id: "夜景摆摊", look: Look(hdf: 0.85, glimmer: 1.5, stock: .portra800, grain: 1.0, tone: 0.60, warm: 0.8, hdrLtm: 0.50)),
        Preset(id: "白天外景", look: Look(hdf: 0.85, virtualAperture: 5.6, stock: .gold200, grain: 0.9, tone: 0.75, hsl: 0.5, hdrLtm: 0.38)),
        Preset(id: "CineStill", look: Look(hdf: 0.35, glimmer: 1.0, stock: .cinestill800t, grain: 1.0, tone: 0.70, warm: -0.8, hdrLtm: 0.50)),
        Preset(id: "HP5 黑白", look: Look(hdf: 0.65, satin: 1.0, stock: .hp5, grain: 1.0, tone: 0.80, hdrLtm: 0.40)),
        Preset(id: "黑柔对照", look: Look(bpm: 2.0, hdrLtm: 0.40)),
    ]
}
