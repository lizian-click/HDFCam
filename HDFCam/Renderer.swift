import Metal
import QuartzCore
import CoreVideo
import CoreGraphics
import CoreImage
import Foundation

final class BlurSlot {
    let level: Int // 0 = 原尺寸模糊，>=1 = mip[level-1] 模糊
    let out: MTLTexture
    let tmp: MTLTexture
    init(level: Int, out: MTLTexture, tmp: MTLTexture) {
        self.level = level
        self.out = out
        self.tmp = tmp
    }
}

/// 全程 GPU 私有显存（.private）16-bit Float 纹理池；拍照无需 MLP 时跳过分配全尺寸 aux
final class TextureSet {
    let width: Int
    let height: Int
    let hasAux: Bool
    let device: MTLDevice
    let linRaw: MTLTexture
    let aux: MTLTexture
    let linHat: MTLTexture
    let auxMips: [MTLTexture]
    let mips: [MTLTexture]
    let output: MTLTexture
    var auxNearSlot: BlurSlot?
    var auxMidSlot: BlurSlot?
    var softSlot: BlurSlot?
    var monoEdgeSlot: BlurSlot?
    var monoHdrSlot: BlurSlot?
    var slots: [BlurSlot?] = Array(repeating: nil, count: 6)

    var shortSide: Float { Float(min(width, height)) }
    var longSide: Float { Float(max(width, height)) }

    static func makeTex(_ device: MTLDevice, _ w: Int, _ h: Int, _ fmt: MTLPixelFormat = .rgba16Float) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: max(1, w), height: max(1, h), mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        return device.makeTexture(descriptor: d)
    }

    init?(device: MTLDevice, width: Int, height: Int, allocateAux: Bool, dummy: MTLTexture) {
        self.device = device
        self.width = width
        self.height = height
        self.hasAux = allocateAux
        guard let a = TextureSet.makeTex(device, width, height),
              let c = TextureSet.makeTex(device, width, height),
              let o = TextureSet.makeTex(device, width, height) else { return nil }
        linRaw = a
        linHat = c
        output = o

        if allocateAux {
            guard let b = TextureSet.makeTex(device, width, height) else { return nil }
            aux = b
        } else {
            aux = dummy
        }

        var am: [MTLTexture] = []
        var lm: [MTLTexture] = []
        var w = width, h = height
        while max(w, h) > 4 && lm.count < 12 {
            w = max(1, w / 2); h = max(1, h / 2)
            guard let t2 = TextureSet.makeTex(device, w, h) else { return nil }
            lm.append(t2)
            if allocateAux {
                guard let t1 = TextureSet.makeTex(device, w, h) else { return nil }
                am.append(t1)
            }
        }
        auxMips = am
        mips = lm
    }

    var levels: Int { mips.count }

    func slot(_ existing: BlurSlot?, level: Int, base: MTLTexture, from list: [MTLTexture]) -> BlurSlot? {
        if let s = existing, s.level == level { return s }
        let src = level == 0 ? base : list[level - 1]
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
    private let prepA: MTLComputePipelineState
    private let neuralHL: MTLComputePipelineState
    private let down: MTLComputePipelineState
    private let blur: MTLComputePipelineState
    private let composite: MTLComputePipelineState
    private let preview: MTLRenderPipelineState
    let dummy: MTLTexture
    private let neuralWeightsBuf: MTLBuffer
    private var textureCache: CVMetalTextureCache?
    private let inFlight = DispatchSemaphore(value: 2)
    private var previewSets: [TextureSet?] = [nil, nil]
    private var frameSlotIndex: Int = 0
    private var liveGrainFrameCounter: UInt32 = 1

    init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let lib = device.makeDefaultLibrary() else { return nil }
        self.device = device
        self.queue = queue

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

        let wData = NeuralHighlightWeights.data
        guard let wBuf = device.makeBuffer(bytes: wData,
                                           length: wData.count * MemoryLayout<Float>.stride,
                                           options: .storageModeShared) else { return nil }
        neuralWeightsBuf = wBuf

        let dd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 1, height: 1, mipmapped: false)
        dd.usage = [.shaderRead, .shaderWrite]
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

    private func levelFor(sigmaPx: Float, maxLevel: Int, allowLevelZero: Bool = false) -> Int {
        if allowLevelZero && sigmaPx <= 3.0 { return 0 }
        let n = Int(ceil(log2(max(sigmaPx, 1) / 3.0)))
        return min(max(n, 1), maxLevel)
    }

    private func gaussian(_ enc: MTLComputeCommandEncoder, src: MTLTexture, slot: BlurSlot, sigmaPx: Float) {
        let scale = Float(1 << slot.level)
        let sl = sigmaPx / scale
        let boxComp: Float = slot.level > 0 ? 0.30 : 0.0
        let s = sqrt(max(sl * sl - boxComp, 0.16))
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

        // 1. 线性化至 Extended Linear Display P3
        enc.setTexture(input, index: 0)
        enc.setTexture(set.linRaw, index: 1)
        enc.setTexture(set.aux, index: 2)
        enc.setBytes(&p, length: plen, index: 0)
        dispatch(enc, prepA, set.linRaw)

        // 2. 日冕辅助模糊（仅在 8-bit 削顶恢复时计算）
        var nearTex: MTLTexture = dummy
        var midTex: MTLTexture = dummy
        var deepAuxTex: MTLTexture = dummy
        if p.writeAux > 0.5 && set.hasAux && !set.auxMips.isEmpty {
            buildMips(enc, base: set.aux, mips: set.auxMips)
            let nearSigma = max(0.0045 * H, 1.0)
            let nearLv = levelFor(sigmaPx: nearSigma, maxLevel: set.auxMips.count)
            if let ns = set.slot(set.auxNearSlot, level: nearLv, base: set.aux, from: set.auxMips) {
                set.auxNearSlot = ns
                gaussian(enc, src: set.auxMips[nearLv - 1], slot: ns, sigmaPx: nearSigma)
                nearTex = ns.out
            }
            let midSigma = max(0.0160 * H, 1.5)
            let midLv = levelFor(sigmaPx: midSigma, maxLevel: set.auxMips.count)
            if let ms = set.slot(set.auxMidSlot, level: midLv, base: set.aux, from: set.auxMips) {
                set.auxMidSlot = ms
                gaussian(enc, src: set.auxMips[midLv - 1], slot: ms, sigmaPx: midSigma)
                midTex = ms.out
            }
            deepAuxTex = set.auxMips[set.auxMips.count - 1]
        }

        // 3. 辐射场整合 + 标定白折算写入 linHat
        enc.setTexture(set.linRaw, index: 0)
        enc.setTexture(nearTex, index: 1)
        enc.setTexture(midTex, index: 2)
        enc.setTexture(deepAuxTex, index: 3)
        enc.setTexture(set.linHat, index: 4)
        enc.setBytes(&p, length: plen, index: 0)
        enc.setBuffer(neuralWeightsBuf, offset: 0, index: 1)
        dispatch(enc, neuralHL, set.linHat)

        // 4. Mip 金字塔、%H 尺度一致柔化层、各光学散射光瓣及 GR IV Monochrome 辅助卷积层
        buildMips(enc, base: set.linHat, mips: set.mips)

        var softTex: MTLTexture = dummy
        if p.soften > 0.001 {
            let sLv = levelFor(sigmaPx: built.softSigmaPx, maxLevel: set.levels, allowLevelZero: true)
            if let ss = set.slot(set.softSlot, level: sLv, base: set.linHat, from: set.mips) {
                set.softSlot = ss
                let src = sLv == 0 ? set.linHat : set.mips[sLv - 1]
                gaussian(enc, src: src, slot: ss, sigmaPx: built.softSigmaPx)
                softTex = ss.out
            }
        }

        var monoEdgeTex: MTLTexture = dummy
        if p.mono > 0.5 && p.monoEdgeA > 0.001 {
            if let es = set.slot(set.monoEdgeSlot, level: 0, base: set.linHat, from: set.mips) {
                set.monoEdgeSlot = es
                gaussian(enc, src: set.linHat, slot: es, sigmaPx: 1.6)
                monoEdgeTex = es.out
            }
        }

        var monoHdrTex: MTLTexture = dummy
        if p.mono > 0.5 && p.monoHdrOn > 0.5 {
            let hdrSigma = max(0.052 * H, 4.0)
            let hLv = levelFor(sigmaPx: hdrSigma, maxLevel: set.levels)
            if let hs = set.slot(set.monoHdrSlot, level: hLv, base: set.linHat, from: set.mips) {
                set.monoHdrSlot = hs
                gaussian(enc, src: set.mips[hLv - 1], slot: hs, sigmaPx: hdrSigma)
                monoHdrTex = hs.out
            }
        }

        var lobeParams = [LobeParam](repeating: LobeParam(), count: 6)
        var lobeTex = [MTLTexture](repeating: dummy, count: 6)
        for (i, lobe) in built.lobes.prefix(6).enumerated() {
            let lv = levelFor(sigmaPx: lobe.sigmaPx, maxLevel: set.levels, allowLevelZero: true)
            guard let s = set.slot(set.slots[i], level: lv, base: set.linHat, from: set.mips) else { continue }
            set.slots[i] = s
            let src = lv == 0 ? set.linHat : set.mips[lv - 1]
            gaussian(enc, src: src, slot: s, sigmaPx: lobe.sigmaPx)
            lobeTex[i] = s.out
            lobeParams[i] = LobeParam(r: lobe.rgb.x, g: lobe.rgb.y, b: lobe.rgb.z,
                                      desat: lobe.desat, active: 1, pad0: 0, pad1: 0, pad2: 0)
        }

        // 5. 能量守恒散射 + GR IV Monochrome 合成
        enc.setTexture(set.linRaw, index: 0)
        enc.setTexture(set.linHat, index: 1)
        enc.setTexture(softTex, index: 2)
        enc.setTexture(set.mips[set.levels - 1], index: 3)
        enc.setTextures(lobeTex, range: 4..<10)
        enc.setTexture(monoEdgeTex, index: 10)
        enc.setTexture(monoHdrTex, index: 11)
        enc.setTexture(set.output, index: 12)
        enc.setBytes(&p, length: plen, index: 0)
        enc.setBytes(&lobeParams, length: MemoryLayout<LobeParam>.stride * 6, index: 1)
        dispatch(enc, composite, set.output)
        enc.endEncoding()
    }

    // MARK: - 实时取景（每帧动态更新颗粒种子，彻底消除固定脏屏伪影）

    func renderPreview(pixelBuffer: CVPixelBuffer, inputIsSRGB: Bool, neuralBoost: Float,
                       look: Look, bypass: Bool, edrHeadroom: Float, layer: CAMetalLayer) {
        guard let cache = textureCache else { return }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        var cvTex: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, cache, pixelBuffer, nil, .bgra8Unorm, w, h, 0, &cvTex)
        guard let cvTexture = cvTex, let input = CVMetalTextureGetTexture(cvTexture) else { return }
        liveGrainFrameCounter = (liveGrainFrameCounter &+ 1) % 32768
        let dynamicSeed = Float(liveGrainFrameCounter + 1)
        renderTextureToLayer(input: input, linearInput: false, sceneLinearRaw: false,
                             inputIsSRGB: inputIsSRGB, clipLevel: 1.0,
                             neuralBoost: neuralBoost, look: look, bypass: bypass,
                             edrHeadroom: edrHeadroom, grainSeed: dynamicSeed,
                             layer: layer, holdRef: cvTexture)
    }

    func renderTextureToLayer(input: MTLTexture, linearInput: Bool, sceneLinearRaw: Bool,
                              inputIsSRGB: Bool, clipLevel: Float,
                              neuralBoost: Float, look: Look, bypass: Bool,
                              edrHeadroom: Float, grainSeed: Float,
                              layer: CAMetalLayer, holdRef: AnyObject? = nil) {
        let w = input.width, h = input.height
        inFlight.wait()
        let slotIdx = frameSlotIndex
        frameSlotIndex = (frameSlotIndex + 1) % 2

        let needAux = neuralBoost > 0.01
        if previewSets[slotIdx] == nil || previewSets[slotIdx]!.width != w || previewSets[slotIdx]!.height != h || previewSets[slotIdx]!.hasAux != needAux {
            previewSets[slotIdx] = TextureSet(device: device, width: w, height: h, allocateAux: needAux, dummy: dummy)
        }
        guard let set = previewSets[slotIdx],
              let cmd = queue.makeCommandBuffer(),
              let drawable = layer.nextDrawable() else { inFlight.signal(); return }

        let built = look.build(shortSide: set.shortSide, longSide: set.longSide, clipLevel: clipLevel,
                               linearInput: linearInput, sceneLinearRaw: sceneLinearRaw,
                               inputIsSRGB: inputIsSRGB, neuralBoost: neuralBoost,
                               edrHeadroom: edrHeadroom, linearOutput: false,
                               bypass: bypass, grainSeed: grainSeed)
        encodeEffect(cmd, input: input, set: set, built: built)

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = drawable.texture
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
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
            _ = set
            sem.signal()
        }
        cmd.commit()
    }

    // MARK: - 零 CPU 拷贝的全分辨率 GPU 拍照/导出管线

    func makeGPUPrivateTexture(width: Int, height: Int) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: max(1, width), height: max(1, height), mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite, .renderTarget]
        d.storageMode = .private
        return device.makeTexture(descriptor: d)
    }

    func processPhotoZeroCopy(input: MTLTexture, sceneLinearRaw: Bool, look: Look, clipLevel: Float,
                              neuralBoost: Float, edrHeadroom: Float, grainSeed: Float) -> CIImage? {
        let width = input.width, height = input.height
        let needAux = neuralBoost > 0.01
        guard let set = TextureSet(device: device, width: width, height: height, allocateAux: needAux, dummy: dummy),
              let cmd = queue.makeCommandBuffer() else { return nil }
        let built = look.build(shortSide: set.shortSide, longSide: set.longSide, clipLevel: clipLevel,
                               linearInput: true, sceneLinearRaw: sceneLinearRaw,
                               inputIsSRGB: false, neuralBoost: neuralBoost,
                               edrHeadroom: edrHeadroom, linearOutput: true,
                               bypass: false, grainSeed: grainSeed)
        encodeEffect(cmd, input: input, set: set, built: built)
        cmd.commit()
        cmd.waitUntilCompleted()

        guard let cs = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3),
              let rawCI = CIImage(mtlTexture: set.output, options: [.colorSpace: cs]) else { return nil }
        return rawCI.oriented(.downMirrored)
    }
}
