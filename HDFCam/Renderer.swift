import Metal
import QuartzCore
import CoreVideo
import CoreGraphics
import CoreImage
import UIKit
import Foundation

final class BlurSlot {
    let level: Int
    let out: MTLTexture
    let tmp: MTLTexture
    init(level: Int, out: MTLTexture, tmp: MTLTexture) {
        self.level = level
        self.out = out
        self.tmp = tmp
    }
}

/// 全程 Extended Linear Display P3 16-bit Float 中间纹理池
final class TextureSet {
    let width: Int
    let height: Int
    let device: MTLDevice
    let linRaw: MTLTexture
    let aux: MTLTexture
    let linHat: MTLTexture
    let auxMips: [MTLTexture]
    let mips: [MTLTexture]
    let output: MTLTexture
    var auxNearSlot: BlurSlot?
    var auxMidSlot: BlurSlot?
    var slots: [BlurSlot?] = Array(repeating: nil, count: 6)

    var shortSide: Float { Float(min(width, height)) }

    static func makeTex(_ device: MTLDevice, _ w: Int, _ h: Int, _ fmt: MTLPixelFormat = .rgba16Float, shared: Bool = false) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: max(1, w), height: max(1, h), mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = shared ? .shared : .private
        return device.makeTexture(descriptor: d)
    }

    init?(device: MTLDevice, width: Int, height: Int, sharedOutput: Bool) {
        self.device = device
        self.width = width
        self.height = height
        guard let a = TextureSet.makeTex(device, width, height),
              let b = TextureSet.makeTex(device, width, height),
              let c = TextureSet.makeTex(device, width, height),
              let o = TextureSet.makeTex(device, width, height, .rgba16Float, shared: sharedOutput) else { return nil }
        linRaw = a; aux = b; linHat = c; output = o

        var am: [MTLTexture] = []
        var lm: [MTLTexture] = []
        var w = width, h = height
        while max(w, h) > 4 && lm.count < 12 {
            w = max(1, w / 2); h = max(1, h / 2)
            guard let t1 = TextureSet.makeTex(device, w, h),
                  let t2 = TextureSet.makeTex(device, w, h) else { return nil }
            am.append(t1); lm.append(t2)
        }
        auxMips = am
        mips = lm
    }

    var levels: Int { mips.count }

    func slot(_ existing: BlurSlot?, level: Int, from list: [MTLTexture]) -> BlurSlot? {
        if let s = existing, s.level == level { return s }
        let src = list[level - 1]
        guard let o = TextureSet.makeTex(device, src.width, src.height),
              let t = TextureSet.makeTex(device, src.width, src.height) else { return nil }
        return BlurSlot(level: level, out: o, tmp: t)
    }
}

struct BlurParam {
    var sigma: Float
    var radius: Float
    var dx: Float
    var dy: Float
}

final class Renderer {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let hdrMerger: HDRPlusMerger
    private let prepA: MTLComputePipelineState
    private let neuralHL: MTLComputePipelineState
    private let down: MTLComputePipelineState
    private let blur: MTLComputePipelineState
    private let composite: MTLComputePipelineState
    private let preview: MTLRenderPipelineState
    private let causticTex: MTLTexture
    private let dummy: MTLTexture
    private let neuralWeightsBuf: MTLBuffer
    private var textureCache: CVMetalTextureCache?
    private var previewSet: TextureSet?
    private let inFlight = DispatchSemaphore(value: 1)

    init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let lib = device.makeDefaultLibrary(),
              let merger = HDRPlusMerger(device: device, library: lib) else { return nil }
        self.device = device
        self.queue = queue
        self.hdrMerger = merger

        func cp(_ name: String) -> MTLComputePipelineState? {
            guard let f = lib.makeFunction(name: name) else { return nil }
            return try? device.makeComputePipelineState(function: f)
        }
        guard let a = cp("prepAKernel"),
              let b = cp("neuralHighlightKernel"),
              let c = cp("downBoxKernel"),
              let d = cp("blurKernel"),
              let e = cp("compositeKernel") else { return nil }
        prepA = a; neuralHL = b; down = c; blur = d; composite = e

        let rp = MTLRenderPipelineDescriptor()
        rp.vertexFunction = lib.makeFunction(name: "previewVertex")
        rp.fragmentFunction = lib.makeFunction(name: "previewFragment")
        rp.colorAttachments[0].pixelFormat = .rgba16Float
        guard let pr = try? device.makeRenderPipelineState(descriptor: rp) else { return nil }
        preview = pr

        guard let g = GrainTexture.make(device: device) else { return nil }
        causticTex = g

        let wData = NeuralHighlightWeights.data
        guard let wBuf = device.makeBuffer(bytes: wData,
                                           length: wData.count * MemoryLayout<Float>.stride,
                                           options: .storageModeShared) else { return nil }
        neuralWeightsBuf = wBuf

        let dd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 1, height: 1, mipmapped: false)
        dd.usage = [.shaderRead]
        dd.storageMode = .shared
        guard let dt = device.makeTexture(descriptor: dd) else { return nil }
        let zero = [Float16](repeating: 0, count: 4)
        zero.withUnsafeBytes { buf in
            if let base = buf.baseAddress {
                dt.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: base, bytesPerRow: 8)
            }
        }
        dummy = dt

        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &textureCache)
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ pso: MTLComputePipelineState, _ tex: MTLTexture) {
        enc.setComputePipelineState(pso)
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let groups = MTLSize(width: (tex.width + 15) / 16, height: (tex.height + 15) / 16, depth: 1)
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
    }

    private func buildMips(_ enc: MTLComputeCommandEncoder, base: MTLTexture, mips: [MTLTexture]) {
        var src = base
        for m in mips {
            enc.setTexture(src, index: 0)
            enc.setTexture(m, index: 1)
            dispatch(enc, down, m)
            src = m
        }
    }

    private func levelFor(sigmaPx: Float, maxLevel: Int) -> Int {
        let n = Int(ceil(log2(max(sigmaPx, 1) / 3.0)))
        return min(max(n, 1), maxLevel)
    }

    private func gaussian(_ enc: MTLComputeCommandEncoder, src: MTLTexture, slot: BlurSlot, sigmaPx: Float) {
        let scale = Float(1 << slot.level)
        let sl = sigmaPx / scale
        let s = sqrt(max(sl * sl - 0.30, 0.16))
        let r = min(ceil(3.2 * s), 28)
        var bh = BlurParam(sigma: s, radius: r, dx: 1, dy: 0)
        enc.setTexture(src, index: 0)
        enc.setTexture(slot.tmp, index: 1)
        enc.setBytes(&bh, length: MemoryLayout<BlurParam>.stride, index: 0)
        dispatch(enc, blur, slot.tmp)
        var bv = BlurParam(sigma: s, radius: r, dx: 0, dy: 1)
        enc.setTexture(slot.tmp, index: 0)
        enc.setTexture(slot.out, index: 1)
        enc.setBytes(&bv, length: MemoryLayout<BlurParam>.stride, index: 0)
        dispatch(enc, blur, slot.out)
    }

    private func encodeEffect(_ cmd: MTLCommandBuffer, input: MTLTexture, set: TextureSet, built: Look.Built) {
        guard let enc = cmd.makeComputeCommandEncoder(), set.levels >= 2 else { return }
        var p = built.params
        let plen = MemoryLayout<GPUParams>.stride
        let H = set.shortSide

        // 1. Display P3 线性化与日冕提取
        enc.setTexture(input, index: 0)
        enc.setTexture(set.linRaw, index: 1)
        enc.setTexture(set.aux, index: 2)
        enc.setBytes(&p, length: plen, index: 0)
        dispatch(enc, prepA, set.linRaw)

        // 2. 仅当需要神经网络补高光（实时取景流或无 Gain Map 老照片）时才算辅助日冕模糊，原生 Photonic HDR 零额外开销！
        var nearTex: MTLTexture = dummy
        var midTex: MTLTexture = dummy
        var deepAuxTex: MTLTexture = dummy
        if p.neuralBoost > 0.01 {
            buildMips(enc, base: set.aux, mips: set.auxMips)
            let nearSigma = max(0.0045 * H, 1.0)
            let nearLv = levelFor(sigmaPx: nearSigma, maxLevel: set.levels)
            if let ns = set.slot(set.auxNearSlot, level: nearLv, from: set.auxMips) {
                set.auxNearSlot = ns
                gaussian(enc, src: set.auxMips[nearLv - 1], slot: ns, sigmaPx: nearSigma)
                nearTex = ns.out
            }
            let midSigma = max(0.0160 * H, 1.5)
            let midLv = levelFor(sigmaPx: midSigma, maxLevel: set.levels)
            if let ms = set.slot(set.auxMidSlot, level: midLv, from: set.auxMips) {
                set.auxMidSlot = ms
                gaussian(enc, src: set.auxMips[midLv - 1], slot: ms, sigmaPx: midSigma)
                midTex = ms.out
            }
            deepAuxTex = set.auxMips[set.levels - 1]
        }

        // 3. 线性辐射场整合（原生 HDR 直接无损透传，SDR 视频流执行神经高光恢复）
        enc.setTexture(set.linRaw, index: 0)
        enc.setTexture(nearTex, index: 1)
        enc.setTexture(midTex, index: 2)
        enc.setTexture(deepAuxTex, index: 3)
        enc.setTexture(set.linHat, index: 4)
        enc.setBytes(&p, length: plen, index: 0)
        enc.setBuffer(neuralWeightsBuf, offset: 0, index: 1)
        dispatch(enc, neuralHL, set.linHat)

        // 4. 构建线性 HDR Mip 金字塔与各光学滤镜光瓣
        buildMips(enc, base: set.linHat, mips: set.mips)

        var lobeParams = [LobeParam](repeating: LobeParam(), count: 6)
        var lobeTex = [MTLTexture](repeating: dummy, count: 6)
        for (i, lobe) in built.lobes.prefix(6).enumerated() {
            let lv = levelFor(sigmaPx: lobe.sigmaPx, maxLevel: set.levels)
            guard let s = set.slot(set.slots[i], level: lv, from: set.mips) else { continue }
            set.slots[i] = s
            gaussian(enc, src: set.mips[lv - 1], slot: s, sigmaPx: lobe.sigmaPx)
            lobeTex[i] = s.out
            lobeParams[i] = LobeParam(r: lobe.rgb.x, g: lobe.rgb.y, b: lobe.rgb.z,
                                      desat: lobe.desat, grit: lobe.grit, active: 1, pad0: 0, pad1: 0)
        }

        // 5. 严格能量守恒与零偏色合成
        let envIdx = min(4, set.levels - 1)
        enc.setTexture(set.linHat, index: 0)
        enc.setTexture(set.mips[0], index: 1)
        enc.setTexture(set.mips[1], index: 2)
        enc.setTexture(set.mips[envIdx], index: 3)
        enc.setTexture(set.mips[set.levels - 1], index: 4)
        enc.setTexture(causticTex, index: 5)
        enc.setTextures(lobeTex, range: 6..<12)
        enc.setTexture(set.output, index: 12)
        enc.setBytes(&p, length: plen, index: 0)
        enc.setBytes(&lobeParams, length: MemoryLayout<LobeParam>.stride * 6, index: 1)
        dispatch(enc, composite, set.output)
        enc.endEncoding()
    }

    // MARK: - 60fps 广色域 P3 + XDR 实时取景

    func renderPreview(pixelBuffer: CVPixelBuffer, look: Look, lensFNumber: Float, bypass: Bool, edrHeadroom: Float, layer: CAMetalLayer) {
        guard let cache = textureCache else { return }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        var cvTex: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pixelBuffer, nil, .bgra8Unorm, w, h, 0, &cvTex)
        guard let cvTexture = cvTex, let input = CVMetalTextureGetTexture(cvTexture) else { return }
        renderTextureToLayer(input: input, linearInput: false, clipLevel: 1.0,
                             useNeuralHighlight: true, look: look, lensFNumber: lensFNumber,
                             bypass: bypass, edrHeadroom: edrHeadroom, layer: layer, holdRef: cvTexture)
    }

    func renderTextureToLayer(input: MTLTexture, linearInput: Bool, clipLevel: Float,
                              useNeuralHighlight: Bool, look: Look, lensFNumber: Float,
                              bypass: Bool, edrHeadroom: Float, layer: CAMetalLayer, holdRef: AnyObject? = nil) {
        let w = input.width, h = input.height
        inFlight.wait()
        if previewSet == nil || previewSet!.width != w || previewSet!.height != h {
            previewSet = TextureSet(device: device, width: w, height: h, sharedOutput: false)
        }
        guard let set = previewSet,
              let cmd = queue.makeCommandBuffer(),
              let drawable = layer.nextDrawable() else { inFlight.signal(); return }

        let built = look.build(shortSide: set.shortSide, clipLevel: clipLevel, linearInput: linearInput,
                               lensFNumber: lensFNumber, useNeuralHighlight: useNeuralHighlight,
                               edrHeadroom: edrHeadroom, linearOutput: false, bypass: bypass)
        encodeEffect(cmd, input: input, set: set, built: built)

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = drawable.texture
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.colorAttachments[0].storeAction = .store
        if let r = cmd.makeRenderCommandEncoder(descriptor: pass) {
            let ds = layer.drawableSize
            let imageAspect = Float(w) / Float(h)
            let viewAspect = Float(ds.width) / Float(max(ds.height, 1))
            var s = SIMD2<Float>(1, 1)
            if imageAspect > viewAspect { s.y = viewAspect / imageAspect } else { s.x = imageAspect / viewAspect }
            r.setRenderPipelineState(preview)
            r.setVertexBytes(&s, length: MemoryLayout<SIMD2<Float>>.size, index: 0)
            r.setFragmentTexture(set.output, index: 0)
            r.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
            r.endEncoding()
        }
        cmd.present(drawable)
        let sem = inFlight
        cmd.addCompletedHandler { _ in
            _ = holdRef
            sem.signal()
        }
        cmd.commit()
    }

    // MARK: - 纹理上传与 Extended Linear Display P3 16-bit HDR 输出

    func makeInputBGRA(bytes: UnsafeRawPointer, width: Int, height: Int, bytesPerRow: Int) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let t = device.makeTexture(descriptor: d) else { return nil }
        t.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: bytes, bytesPerRow: bytesPerRow)
        return t
    }

    func makeInputHalf(bytes: UnsafeRawPointer, width: Int, height: Int, bytesPerRow: Int) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
        d.usage = [.shaderRead]
        d.storageMode = .shared
        guard let t = device.makeTexture(descriptor: d) else { return nil }
        t.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: bytes, bytesPerRow: bytesPerRow)
        return t
    }

    /// 输出 16-bit Float Extended Linear Display P3 CIImage（无坐标翻转、保留全部 >1.0 原生 HDR 能量）
    func processPhotoExtendedP3(input: MTLTexture, look: Look, linearInput: Bool,
                                clipLevel: Float, lensFNumber: Float,
                                useNeuralHighlight: Bool, edrHeadroom: Float) -> CIImage? {
        let width = input.width, height = input.height
        guard let set = TextureSet(device: device, width: width, height: height, sharedOutput: true),
              let cmd = queue.makeCommandBuffer() else { return nil }
        let built = look.build(shortSide: set.shortSide, clipLevel: clipLevel, linearInput: linearInput,
                               lensFNumber: lensFNumber, useNeuralHighlight: useNeuralHighlight,
                               edrHeadroom: edrHeadroom, linearOutput: true, bypass: false)
        encodeEffect(cmd, input: input, set: set, built: built)
        cmd.commit()
        cmd.waitUntilCompleted()

        let rowBytes = width * 8
        var data = Data(count: rowBytes * height)
        data.withUnsafeMutableBytes { buf in
            if let base = buf.baseAddress {
                set.output.getBytes(base, bytesPerRow: rowBytes,
                                    from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
            }
        }
        guard let provider = CGDataProvider(data: data as CFData),
              let cs = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) else { return nil }
        let bmpInfo = CGBitmapInfo.floatComponents.rawValue
                    | CGBitmapInfo.byteOrder16Little.rawValue
                    | CGImageAlphaInfo.noneSkipLast.rawValue
        guard let cg = CGImage(width: width, height: height,
                               bitsPerComponent: 16, bitsPerPixel: 64, bytesPerRow: rowBytes,
                               space: cs, bitmapInfo: CGBitmapInfo(rawValue: bmpInfo),
                               provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
            return nil
        }
        return CIImage(cgImage: cg)
    }
}
