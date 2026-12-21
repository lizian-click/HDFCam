import Foundation
import Metal

/// 预烘焙双物理场纹理（512×512，rgba16Float，无缝平铺）：
/// - R 通道：非均匀布尔模型卤化银亮度颗粒（Newson et al. 2017）
/// - G/B 通道：两路正交色度颗粒（模拟彩色负片三层感光乳剂微团）
/// - A 通道：3D 镜前光学滤镜（黑丝绒 / 黑柔 / 微光）微米级碳粒与介质微珠焦散散斑场（带通空间频率，专供高光光斑与散景圆盘调制）
enum GrainTexture {
    static let size = 512

    static func make(device: MTLDevice) -> MTLTexture? {
        let n = size
        let r = field(seed: 0x9E3779B9, meanR: 1.6, coverage: 0.45, hpRadius: 4)
        let g = field(seed: 0x85EBCA6B, meanR: 1.6, coverage: 0.45, hpRadius: 4)
        let b = field(seed: 0xC2B2AE35, meanR: 1.6, coverage: 0.45, hpRadius: 4)
        // 光学微珠焦散场：稍大粒径对数正态分布 + 带通滤波，消除低频脏斑与单像素噪点
        let caustic = field(seed: 0xD1B54A32, meanR: 2.35, coverage: 0.34, hpRadius: 6)

        var pixels = [Float16](repeating: 0, count: n * n * 4)
        for i in 0..<(n * n) {
            pixels[i * 4 + 0] = Float16(r[i])
            pixels[i * 4 + 1] = Float16(g[i])
            pixels[i * 4 + 2] = Float16(b[i])
            pixels[i * 4 + 3] = Float16(caustic[i])
        }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: n, height: n, mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: d) else { return nil }
        pixels.withUnsafeBytes { buf in
            if let base = buf.baseAddress {
                tex.replace(region: MTLRegionMake2D(0, 0, n, n), mipmapLevel: 0,
                            withBytes: base, bytesPerRow: n * 4 * MemoryLayout<Float16>.size)
            }
        }
        return tex
    }

    private struct RNG {
        var s: UInt64
        mutating func next() -> UInt64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
        mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) }
        mutating func gauss() -> Float {
            let u1 = max(unit(), 1e-7), u2 = unit()
            return sqrt(-2 * log(u1)) * cos(2 * Float.pi * u2)
        }
    }

    private static func field(seed: UInt64, meanR: Float, coverage: Float, hpRadius: Int) -> [Float] {
        let n = size
        let S = n * 2
        var cover = [UInt8](repeating: 0, count: S * S)
        var rng = RNG(s: seed | 1)

        let sigmaLn: Float = 0.28
        let meanArea = Float.pi * meanR * meanR * exp(2 * sigmaLn * sigmaLn)
        let count = Int(-log(1 - coverage) / meanArea * Float(S * S))

        for _ in 0..<count {
            let cx = rng.unit() * Float(S)
            let cy = rng.unit() * Float(S)
            let rad = meanR * exp(sigmaLn * rng.gauss() - 0.5 * sigmaLn * sigmaLn)
            let r2 = rad * rad
            let x0 = Int(floor(cx - rad)), x1 = Int(ceil(cx + rad))
            let y0 = Int(floor(cy - rad)), y1 = Int(ceil(cy + rad))
            for y in y0...y1 {
                let dy = Float(y) + 0.5 - cy
                let yy = ((y % S) + S) % S
                for x in x0...x1 {
                    let dx = Float(x) + 0.5 - cx
                    if dx * dx + dy * dy <= r2 {
                        cover[yy * S + ((x % S) + S) % S] = 1
                    }
                }
            }
        }

        var v = [Float](repeating: 0, count: n * n)
        for y in 0..<n {
            for x in 0..<n {
                let a = Int(cover[(2 * y) * S + 2 * x]) + Int(cover[(2 * y) * S + 2 * x + 1])
                    + Int(cover[(2 * y + 1) * S + 2 * x]) + Int(cover[(2 * y + 1) * S + 2 * x + 1])
                v[y * n + x] = Float(a) * 0.25
            }
        }

        let R = hpRadius
        var tmp = [Float](repeating: 0, count: n * n)
        for y in 0..<n {
            for x in 0..<n {
                var s: Float = 0
                for k in -R...R { s += v[y * n + ((x + k + n) % n)] }
                tmp[y * n + x] = s / Float(2 * R + 1)
            }
        }
        var blur = [Float](repeating: 0, count: n * n)
        for y in 0..<n {
            for x in 0..<n {
                var s: Float = 0
                for k in -R...R { s += tmp[((y + k + n) % n) * n + x] }
                blur[y * n + x] = s / Float(2 * R + 1)
            }
        }
        var mean: Float = 0
        for i in 0..<(n * n) { v[i] -= blur[i]; mean += v[i] }
        mean /= Float(n * n)
        var varSum: Float = 0
        for i in 0..<(n * n) { v[i] -= mean; varSum += v[i] * v[i] }
        let std = sqrt(varSum / Float(n * n))
        if std > 1e-6 { for i in 0..<(n * n) { v[i] /= std } }
        return v
    }
}
