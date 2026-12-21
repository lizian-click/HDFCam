import Foundation
import simd

// MARK: - GPU 端结构（与 Shaders.metal 40 个 float = 160 字节位级严格对齐）

struct GPUParams {
    // 光学散射与色彩链路 (16 floats)
    var exposure: Float = 0
    var clipLevel: Float = 1
    var linearInput: Float = 0
    var inputIsSRGB: Float = 0
    var neuralBoost: Float = 0
    var writeAux: Float = 0
    var hdrLobeBeta: Float = 0.25    // 标定白折算系数 Wc=1.0, beta=0.25（Claude P1：防止 HDR 光源散射过爆，保证取景与成片光晕一致）
    var edrHeadroom: Float = 4.0
    var linearOutput: Float = 0
    var fCore: Float = 1.0
    var veilR: Float = 0, veilG: Float = 0, veilB: Float = 0
    var soften: Float = 0
    var bypass: Float = 0
    var shortSide: Float = 1000

    // 理光 GR IV Monochrome 实测物理参数 (24 floats)
    var mono: Float = 0
    var monoSceneLinear: Float = 0
    var mw0: Float = 0, mw1: Float = 0, mw2: Float = 0, mw3: Float = 0, mw4: Float = 0, mw5: Float = 0
    var monoC: Float = 1, monoP: Float = 0.5, monoB: Float = 0, monoW: Float = 1
    var monoDetailA: Float = 0
    var monoEdgeA: Float = 0
    var monoHdrOn: Float = 0
    var monoHb: Float = 1, monoHd: Float = 1
    var monoToning: Float = 0
    var monoGrainV: Float = 0, monoGrainW: Float = 0
    var monoGrainCell: Float = 2.0
    var monoGrainSeed: Float = 1
    var pad0: Float = 0, pad1: Float = 0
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

// MARK: - 理光 GR IV Monochrome 实测物理表（DPReview 24 色卡 + 8 组真机 DNG+JPEG + asobinet 6 档同机位实拍 + dc.watch/官方 Grainy 实测）

enum GRMonoPreset: String, CaseIterable, Identifiable {
    case off      = "关"
    case standard = "标准"
    case soft     = "柔和"
    case solid    = "硬朗"
    case hicon    = "高对比"
    case grainy   = "颗粒"
    case hdrTone  = "HDR调"

    var id: String { rawValue }

    /// asobinet 同三脚架场景 6 档逐点标定（误差 0.6 ~ 4.7 / 255 级，Map Camera 与 rentio 独立核验）
    var params: (c: Float, p: Float, b: Float, w: Float, edge: Float, defaultGrain: Float, hb: Float, hd: Float) {
        switch self {
        case .off, .standard:
            return (1.000, 0.500, 0.000, 1.00, 0.0, 0.0, 1.00, 1.00)
        case .soft:
            return (0.860, 0.644, 0.041, 1.00, 0.0, 0.0, 1.00, 1.00)
        case .solid:
            return (1.254, 0.473, 0.011, 1.00, 0.6, 0.0, 1.00, 1.00)
        case .hicon:
            return (3.850, 0.503, 0.027, 1.00, 0.0, 0.0, 1.00, 1.00)
        case .grainy:
            return (3.065, 0.515, 0.059, 1.00, 0.0, 1.0, 1.00, 1.00)
        case .hdrTone:
            return (1.050, 0.500, 0.000, 0.97, 0.3, 0.0, 0.50, 1.30)
        }
    }
}

enum GRMonoIlluminant: String, CaseIterable, Identifiable {
    case daylight = "日光"
    case tungsten = "钨丝灯"
    var id: String { rawValue }
}

enum GRMonoPhysics {
    static let sensorLongPx: Float = 6192.0

    // 直接在 Apple Linear Display P3 (D65) 原色上由 Green(2008) 4µm BSI 硅吸收 × 630nm IR截止 × 590nm 红滤镜拟合的 6 项根多项式权重
    // 消除 P3->sRGB 负值截断：实测反射率 ΔL* = 0.37~1.75，DPReview 真机色卡端到端 ΔL* = 2.87（普通去色 6.84）
    static let p3Daylight:    [Float] = [0.16610, 0.41886, 0.41714, -0.03739, 0.02550,  0.00979]
    static let p3DaylightRed: [Float] = [0.92603, 0.02705, -0.02520, -0.07190, 0.17668, -0.03266]
    static let p3Tungsten:    [Float] = [0.26232, 0.50705, 0.18280,  0.00604, 0.05112, -0.00932]
    static let p3TungstenRed: [Float] = [0.71676, 0.15288, 0.01493,  0.03409, 0.05797,  0.02337]

    static func spectralWeights(illuminant: GRMonoIlluminant, redFilter: Bool) -> [Float] {
        switch (illuminant, redFilter) {
        case (.daylight, false): return p3Daylight
        case (.daylight, true):  return p3DaylightRed
        case (.tungsten, false): return p3Tungsten
        case (.tungsten, true):  return p3TungstenRed
        }
    }

    // DPReview GR IV vs GR IV Monochrome 实测无马赛克 MTF 细节比拟合表 (scale = 6192 / 输出长边)
    private static let usmScales: [Float] = [1.00, 1.25, 1.50, 1.75, 2.00, 3.00]
    private static let usmAmps:   [Float] = [0.74558, 0.68186, 0.28836, 0.10187, 0.03897, 0.00277]

    static func detailAmplitude(scale: Float) -> Float {
        let s = min(max(scale, usmScales.first!), usmScales.last!)
        var i = 0
        while i < usmScales.count - 2 && s > usmScales[i + 1] { i += 1 }
        let t = (s - usmScales[i]) / max(usmScales[i + 1] - usmScales[i], 1e-5)
        return usmAmps[i] + t * (usmAmps[i + 1] - usmAmps[i])
    }

    static func solidEdgeFade(scale: Float) -> Float {
        let s = max(scale, 1.0)
        let num = 1.0 - exp(-1.974 / (s * s))
        let den: Float = 1.0 - exp(-1.974)
        return num / den
    }

    // dc.watch (1920px) 与理光官网 (1200px) Grainy 实测双频段颗粒表（传感器 σ=1.1px, std=11.7/255，输出全亮度平坦）
    private static let grainK: [Float] = [1.0, 1.25, 1.5, 1.83, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 11.0, 16.0, 24.0]
    private static let grainValueAmp: [Float] = [0.04537, 0.04126, 0.03840, 0.03605, 0.03494, 0.03319, 0.02925, 0.02016, 0.01472, 0.01144, 0.00745, 0.00463, 0.00286, 0.00205]
    private static let grainWhiteAmp: [Float] = [0.00000, 0.00782, 0.01148, 0.01437, 0.01564, 0.01442, 0.01753, 0.02249, 0.02203, 0.02031, 0.01722, 0.01355, 0.00984, 0.00665]

    static func grainParameters(longSide: Float, level: Float, grainSize: Float) -> (vAmp: Float, wAmp: Float, cell: Float) {
        guard level > 0.01 else { return (0, 0, 2.0) }
        let kpx = sensorLongPx / max(longSide, 64.0)
        let sizeFactor = max(grainSize, 1.0) / 2.0 // size 1/2/3 -> 0.5 / 1.0 / 1.5
        let kg = kpx / sizeFactor
        let cell = max(3.75 * 1.1 / max(kg, 0.1), 1.5)

        let x = min(max(kg, grainK.first!), grainK.last!)
        var i = 0
        while i < grainK.count - 2 && grainK[i + 1] < x { i += 1 }
        let t = (log(x) - log(grainK[i])) / max(log(grainK[i + 1]) - log(grainK[i]), 1e-5)
        let gv = grainValueAmp[i] * (1.0 - t) + grainValueAmp[i + 1] * t
        let gw = grainWhiteAmp[i] * (1.0 - t) + grainWhiteAmp[i + 1] * t
        // level 1 = 标准 Grainy 实测幅度 (1.0x)，level 2 = 1.35x，level 3 = 1.70x
        let mult: Float = level <= 1.0 ? level : (1.0 + 0.35 * (level - 1.0))
        return (gv * mult, gw * mult, cell)
    }
}

// MARK: - 主滤镜枚举（理光 HDF + 理光 GR IV 黑白 + 天芬 5 款光学柔光镜）

enum OpticalFilterKind: String, CaseIterable, Identifiable {
    case native       = "原生"
    case ricohHDF     = "GR HDF"
    case ricohMono    = "GR 黑白"
    case ricohHDFMono = "HDF 黑白"
    case ricohNight   = "HDF 宽晕"
    case blackSatin   = "黑丝绒"
    case pearlescent  = "珠光"
    case glimmer      = "微光"
    case blackMist    = "黑柔"
    case tiffenSatin  = "柔缎"

    var id: String { rawValue }

    var brandSubtitle: String {
        switch self {
        case .native:       return "Apple Photonic P3 HDR"
        case .ricohHDF:     return "RICOH GR IV · Highlight Diffusion"
        case .ricohMono:    return "RICOH GR IV · Monochrome BSI"
        case .ricohHDFMono: return "RICOH GR IV · HDF × Monochrome"
        case .ricohNight:   return "RICOH GR IV · Full Dome Halo"
        case .blackSatin:   return "TIFFEN · Black Satin"
        case .pearlescent:  return "TIFFEN · Pearlescent"
        case .glimmer:      return "TIFFEN · Glimmerglass"
        case .blackMist:    return "TIFFEN · Black Pro-Mist"
        case .tiffenSatin:  return "TIFFEN · Pure Satin"
        }
    }

    var isRicohHDF: Bool { self == .ricohHDF || self == .ricohHDFMono || self == .ricohNight }
    var isMonochrome: Bool { self == .ricohMono || self == .ricohHDFMono }
}

// MARK: - 完整光学与黑白感光参数组

struct Look: Equatable {
    // 理光 HDF
    var hdf: Float = 0
    var hdfWide: Float = 0
    var grAperture: Float = 2.8

    // 理光 GR IV Monochrome
    var mono: GRMonoPreset = .off
    var redFilter: Bool = false
    var monoLight: GRMonoIlluminant = .daylight
    var monoContrast: Float = 0      // [-4 .. +4]，斜率乘 1.12^contrast
    var monoToning: Float = 0        // [-4 .. +4]，负冷蓝、正暖棕，仅染中间调
    var monoGrain: Float = 0         // [0 .. 3]，0=关, 1=原机 Grainy 实测标准值
    var monoGrainSize: Float = 2     // [1 .. 3]，2=原机默认颗粒尺寸
    var monoDetail: Float = 1.0      // [0 .. 2]，1.0=DPReview 实测无马赛克锐度补偿

    // 天芬 5 款光学柔光镜（0 = 关, 1 = 1/8, 2 = 1/4, 3 = 1/2, 4 = 1）
    var blackSatin: Float = 0
    var pearl: Float = 0
    var glimmer: Float = 0
    var bpm: Float = 0
    var satin: Float = 0

    // 线性曝光微调与标定白系数
    var exposure: Float = 0
    var hdrLobeBeta: Float = 0.25

    private static func normP3Tint(_ r: Float, _ g: Float, _ b: Float) -> SIMD3<Float> {
        let v = SIMD3<Float>(r, g, b)
        let y = 0.22897 * v.x + 0.69174 * v.y + 0.07929 * v.z
        return v / max(y, 1e-5)
    }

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

    func build(shortSide H: Float, longSide L: Float, clipLevel: Float,
               linearInput: Bool, sceneLinearRaw: Bool, inputIsSRGB: Bool,
               neuralBoost: Float, edrHeadroom: Float, linearOutput: Bool,
               bypass: Bool, grainSeed: Float) -> Built {
        var p = GPUParams()
        let pct: (Float) -> Float = { $0 / 100.0 * H }

        var raw: [Lobe] = []
        var fScatter: Float = 0
        var veil = SIMD3<Float>(0, 0, 0)
        var soften: Float = 0
        var softSigmaPct: Float = 0.075

        func add(f: Float, _ shape: [(Float, Float)], tint: SIMD3<Float>, desat: Float = 0) {
            guard f > 0.0004 else { return }
            fScatter += f
            for (w, s) in shape {
                raw.append(Lobe(sigmaPx: pct(s), rgb: tint * (w * f), desat: desat))
            }
        }

        // 1. 理光 GR IV HDF（由 ricoh-hdf-shader/demo/kernel.json 波动光学解蒸馏 + 10-25 近段×3 样张校准，累积径向能量误差 1.97%）
        let apGain = Look.grApertureFactor(fNumber: grAperture)
        let hdfTint = Look.normP3Tint(0.996, 1.000, 0.985)
        add(f: 0.2659 * hdf * apGain, [(0.7286, 0.386), (0.2714, 0.815)], tint: hdfTint)
        add(f: 0.1238 * hdfWide * min(max(hdf, 0.35), 1.0) * apGain, [(0.55, 6.80), (0.45, 11.50)], tint: hdfTint)

        // 2. 天芬 黑丝绒 Black Satin（Toyo 1~3 档实测 [0.060, 0.067, 0.105]，1/8~1/2 按幂指数 0.51 外推 [0.035, 0.045, 0.052, 0.060]）
        let fBS = Look.grade(blackSatin, [0.035, 0.045, 0.052, 0.060])
        let bsTint = Look.normP3Tint(1.018, 0.998, 0.968)
        add(f: fBS, [(0.25, 0.50), (0.47, 1.85), (0.23, 5.60), (0.05, 14.00)], tint: bsTint, desat: 0.04)
        veil += bsTint * (0.012 * fBS)
        if blackSatin > 0.01 {
            soften = max(soften, Look.grade(blackSatin, [0.16, 0.25, 0.36, 0.46]))
            softSigmaPct = max(softSigmaPct, 0.072)
        }

        // 3. 天芬 珠光 Pearlescent（Toyo 1/2, 1, 2 档实测 [0.150, 0.228, 0.361]，1/8 与 1/4 按幂指数 0.634 外推 [0.062, 0.097]）
        let fPearl = Look.grade(pearl, [0.062, 0.097, 0.150, 0.228])
        let pearlTint = Look.normP3Tint(1.004, 0.999, 0.992)
        add(f: fPearl, [(0.07, 0.50), (0.78, 1.85), (0.12, 5.60), (0.03, 14.00)], tint: pearlTint, desat: 0.22)
        veil += pearlTint * (0.012 * fPearl)
        if pearl > 0.01 {
            soften = max(soften, Look.grade(pearl, [0.16, 0.26, 0.36, 0.45]))
            softSigmaPct = max(softSigmaPct, 0.082)
        }

        // 4. 天芬 微光 Glimmerglass（Toyo 1/8, 1/4, 1/2, 1 全四档直接实测 [0.018, 0.029, 0.049, 0.098]；soften = 0 严格保留眉眼锐度）
        let fGlim = Look.grade(glimmer, [0.018, 0.029, 0.049, 0.098])
        let glimTint = Look.normP3Tint(0.992, 1.001, 1.012)
        add(f: fGlim, [(0.19, 0.50), (0.68, 1.85), (0.10, 5.60), (0.03, 14.00)], tint: glimTint, desat: 0.10)
        veil += glimTint * (0.025 * fGlim)

        // 5. 天芬 黑柔 Black Pro-Mist（Toyo 1/8, 1/4, 1/2, 1 全四档直接实测 [0.041, 0.116, 0.197, 0.358] + 消黑位本征暖调）
        let fBPM = Look.grade(bpm, [0.041, 0.116, 0.197, 0.358])
        let bpmTint = Look.normP3Tint(1.050, 1.000, 0.940)
        add(f: fBPM, [(0.03, 0.50), (0.61, 1.85), (0.30, 5.60), (0.06, 14.00)], tint: bpmTint, desat: 0.05)
        veil += bpmTint * (0.010 * fBPM)
        if bpm > 0.01 {
            soften = max(soften, Look.grade(bpm, [0.05, 0.10, 0.18, 0.25]))
            softSigmaPct = max(softSigmaPct, 0.070)
        }

        // 6. 天芬 柔缎 Pure Satin（按 Toyo 实测光晕强度排序 [0.129, 0.209, 0.270]，1/8~1/2 按幂指数 0.672 外推 [0.032, 0.051, 0.081]）
        let fSat = Look.grade(satin, [0.032, 0.051, 0.081, 0.129])
        let satTint = Look.normP3Tint(1.004, 0.999, 0.994)
        add(f: fSat, [(0.15, 0.50), (0.73, 1.85), (0.09, 5.60), (0.03, 14.00)], tint: satTint, desat: 0.08)
        veil += satTint * (0.012 * fSat)
        if satin > 0.01 {
            soften = max(soften, Look.grade(satin, [0.16, 0.25, 0.36, 0.46]))
            softSigmaPct = max(softSigmaPct, 0.072)
        }

        // 严格总能量守恒：fCore + fScatter + veilLuma === 1.0000
        let veilLuma = 0.22897 * veil.x + 0.69174 * veil.y + 0.07929 * veil.z
        let totalNonCore = fScatter + veilLuma
        let scale: Float = totalNonCore > 0.46 ? (0.46 / totalNonCore) : 1.0
        for i in raw.indices { raw[i].rgb *= scale }
        veil *= scale

        p.fCore = max(1.0 - totalNonCore * scale, 0.54)
        p.veilR = veil.x; p.veilG = veil.y; p.veilB = veil.z
        p.soften = soften

        p.exposure = exposure
        p.clipLevel = clipLevel
        p.linearInput = linearInput ? 1 : 0
        p.inputIsSRGB = inputIsSRGB ? 1 : 0
        p.neuralBoost = neuralBoost
        p.writeAux = neuralBoost > 0.01 ? 1 : 0
        p.hdrLobeBeta = hdrLobeBeta
        p.edrHeadroom = edrHeadroom
        p.linearOutput = linearOutput ? 1 : 0
        p.bypass = bypass ? 1 : 0
        p.shortSide = H

        // 7. 理光 GR IV Monochrome 实测感光与影调预设
        if mono != .off {
            p.mono = 1
            p.monoSceneLinear = sceneLinearRaw ? 1 : 0
            let w = GRMonoPhysics.spectralWeights(illuminant: monoLight, redFilter: redFilter)
            p.mw0 = w[0]; p.mw1 = w[1]; p.mw2 = w[2]; p.mw3 = w[3]; p.mw4 = w[4]; p.mw5 = w[5]

            let pr = mono.params
            p.monoC = pr.c * pow(1.12, monoContrast)
            p.monoP = pr.p
            p.monoB = pr.b
            p.monoW = pr.w

            let sensorScale = max(1.0, GRMonoPhysics.sensorLongPx / max(L, 64.0))
            p.monoDetailA = GRMonoPhysics.detailAmplitude(scale: sensorScale) * monoDetail * p.fCore * (1.0 - 0.8 * soften)
            p.monoEdgeA = pr.edge * GRMonoPhysics.solidEdgeFade(scale: sensorScale)
            p.monoHdrOn = (mono == .hdrTone) ? 1 : 0
            p.monoHb = pr.hb
            p.monoHd = pr.hd
            p.monoToning = monoToning

            let gr = GRMonoPhysics.grainParameters(longSide: L, level: monoGrain, grainSize: monoGrainSize)
            p.monoGrainV = gr.vAmp
            p.monoGrainW = gr.wAmp
            p.monoGrainCell = gr.cell
            p.monoGrainSeed = grainSeed
        }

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
        case .native:       return Look()
        case .ricohHDF:     return Look(hdf: 1.0, grAperture: 2.8)
        case .ricohMono:    return Look(mono: .standard)
        case .ricohHDFMono: return Look(hdf: 1.0, grAperture: 2.8, mono: .standard)
        case .ricohNight:   return Look(hdf: 1.0, hdfWide: 0.25, grAperture: 2.8)
        case .blackSatin:   return Look(blackSatin: 2.0)
        case .pearlescent:  return Look(pearl: 2.0)
        case .glimmer:      return Look(glimmer: 2.0)
        case .blackMist:    return Look(bpm: 2.0)
        case .tiffenSatin:  return Look(satin: 2.0)
        }
    }
}
