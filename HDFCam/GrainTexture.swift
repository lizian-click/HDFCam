import Foundation
import Metal

/// 3D 镜前光学滤镜（天芬黑丝绒 / 黑柔 / 微光）微米级碳粒与介质微珠焦散散斑场（512×512，r16Float，无缝平铺）
/// 移除了所有胶片卤化银颗粒，仅保留真实光学玻璃夹层微粒在强高光日冕与虚化光斑（Bokeh Disc）内的相位蚀刻纹理。
enum GrainTexture {
    static let size = 512

    static func make(device: MTLDevice) -> MTLTexture? {
        let n = size
        let causticA = field(seed: 0xD1B54A32, meanR: 2.25, coverage: 0.34, hpRadius: 6)
        let causticB = field(seed: 0x9E3779B9, meanR: 1.45, coverage: 0.28, hpRadius: 4)

        var pixels = [Float16](repeating: 0, count: n * n * 2)
        for i in 0..<(n * n) {
            pixels[i * 2 + 0] = Float16(causticA[i])
            pixels[i * 2 + 1] = Float16(causticB[i])
        }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: n, height: n, mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: d) else { return nil }
        pixels.withUnsafeBytes { buf in
            if let base = buf.baseAddress {
                tex.replace(region: MTLRegionMake2D(0, 0, n, n), mipmapLevel: 0,
                            withBytes: base, bytesPerRow: n * 2 * MemoryLayout<Float16>.size)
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
