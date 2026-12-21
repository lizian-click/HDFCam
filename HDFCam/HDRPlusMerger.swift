import Foundation
import Metal
import CoreGraphics

/// 单帧曝光包围输入载体
struct HDRBracketFrame {
    let texture: MTLTexture
    let isLinear: Bool
    /// 实际物理曝光量 E_k = ExposureTime × ISO（由 EXIF 精确提取；缺失时退回 2^evBias）
    let exposureValue: Float
    let evBias: Float
}

/// iPhone 17 Pro Max 硬件加速多帧 HDR+ 对齐与辐射度合成器（纯 Metal TBDR 友好管线）
final class HDRPlusMerger {
    private let device: MTLDevice
    private let ingestPSO: MTLComputePipelineState
    private let downGrayPSO: MTLComputePipelineState
    private let alignCoarsePSO: MTLComputePipelineState
    private let alignFinePSO: MTLComputePipelineState
    private let accumInitPSO: MTLComputePipelineState
    private let mergeFramePSO: MTLComputePipelineState

    struct HDRIngestParams {
        var exposureRatio: Float
        var isLinear: Float
        var clipThreshold: Float
        var pad0: Float = 0
    }

    struct HDRMergeParams {
        var exposureRatio: Float
        var readNoiseSq: Float
        var shotNoiseGain: Float
        var pad0: Float = 0
    }

    init?(device: MTLDevice, library: MTLLibrary) {
        self.device = device
        func makePSO(_ name: String) -> MTLComputePipelineState? {
            guard let fn = library.makeFunction(name: name) else { return nil }
            return try? device.makeComputePipelineState(function: fn)
        }
        guard let p1 = makePSO("hdrIngestLinearKernel"),
              let p2 = makePSO("hdrDown2xGrayKernel"),
              let p3 = makePSO("hdrAlignCoarseKernel"),
              let p4 = makePSO("hdrAlignFineKernel"),
              let p5 = makePSO("hdrAccumInitKernel"),
              let p6 = makePSO("hdrMergeFrameKernel") else { return nil }
        ingestPSO = p1
        downGrayPSO = p2
        alignCoarsePSO = p3
        alignFinePSO = p4
        accumInitPSO = p5
        mergeFramePSO = p6
    }

    private func makeTex(_ w: Int, _ h: Int, _ fmt: MTLPixelFormat) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: max(1, w), height: max(1, h), mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        return device.makeTexture(descriptor: d)
    }

    private func dispatch(_ enc: MTLComputeCommandEncoder, _ pso: MTLComputePipelineState, _ w: Int, _ h: Int) {
        enc.setComputePipelineState(pso)
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let groups = MTLSize(width: (w + 15) / 16, height: (h + 15) / 16, depth: 1)
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
    }

    /// 将多帧包围曝光序列对齐并合成为统一线性高动态辐射场纹理（rgba16Float，1.0 = 参考帧 SDR 白位，真实高光可达 16.0~32.0+）
    /// 返回：(线性 HDR 辐射场纹理, 实测最高高光动态倍率 maxClipHeadroom)
    func mergeBurst(queue: MTLCommandQueue, frames: [HDRBracketFrame]) -> (MTLTexture, Float)? {
        guard !frames.isEmpty else { return nil }

        // 选取最接近 0 EV 的帧作为几何对齐与影调锚点参考帧
        let refIdx = frames.enumerated().min(by: { abs($0.element.evBias) < abs($1.element.evBias) })?.offset ?? 0
        let refFrame = frames[refIdx]
        let W = refFrame.texture.width
        let H = refFrame.texture.height
        let Eref = max(refFrame.exposureValue, 1e-6)

        let w2 = max(1, W / 2), h2 = max(1, H / 2)
        let w4 = max(1, w2 / 2), h4 = max(1, h2 / 2)
        let w8 = max(1, w4 / 2), h8 = max(1, h4 / 2)
        let cw = max(1, (w8 + 7) / 8), ch = max(1, (h8 + 7) / 8)
        let fw = max(1, (w2 + 15) / 16), fh = max(1, (h2 + 15) / 16)

        guard let refLin = makeTex(W, H, .rgba16Float),
              let refG2 = makeTex(w2, h2, .r16Float),
              let refG4 = makeTex(w4, h4, .r16Float),
              let refG8 = makeTex(w8, h8, .r16Float),
              let altLin = makeTex(W, H, .rgba16Float),
              let altG2 = makeTex(w2, h2, .r16Float),
              let altG4 = makeTex(w4, h4, .r16Float),
              let altG8 = makeTex(w8, h8, .r16Float),
              let coarseFlow = makeTex(cw, ch, .rg16Float),
              let fineFlow = makeTex(fw, fh, .rg16Float),
              var accumCur = makeTex(W, H, .rgba16Float),
              var accumNext = makeTex(W, H, .rgba16Float),
              let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return nil }

        // 1. 摄取参考帧 + 构建参考帧亮度金字塔 + 初始化累加器
        var refIngest = HDRIngestParams(exposureRatio: 1.0, isLinear: refFrame.isLinear ? 1 : 0, clipThreshold: 0.97)
        enc.setTexture(refFrame.texture, index: 0)
        enc.setTexture(refLin, index: 1)
        enc.setTexture(refG2, index: 2)
        enc.setBytes(&refIngest, length: MemoryLayout<HDRIngestParams>.stride, index: 0)
        dispatch(enc, ingestPSO, W, H)

        enc.setTexture(refG2, index: 0); enc.setTexture(refG4, index: 1)
        dispatch(enc, downGrayPSO, w4, h4)
        enc.setTexture(refG4, index: 0); enc.setTexture(refG8, index: 1)
        dispatch(enc, downGrayPSO, w8, h8)

        enc.setTexture(refLin, index: 0)
        enc.setTexture(accumCur, index: 1)
        dispatch(enc, accumInitPSO, W, H)

        // 2. 依次对齐并融合其余包围帧（先融合浅欠曝/过曝，再融合最深欠曝高光锚点帧）
        var maxRatio: Float = 1.0
        let otherIndices = frames.indices.filter { $0 != refIdx }.sorted {
            abs(frames[$0].evBias) < abs(frames[$1].evBias)
        }

        for idx in otherIndices {
            let f = frames[idx]
            let Ek = max(f.exposureValue, 1e-6)
            let ratio = min(max(Eref / Ek, 0.125), 32.0)
            maxRatio = max(maxRatio, ratio)

            var ing = HDRIngestParams(exposureRatio: ratio, isLinear: f.isLinear ? 1 : 0, clipThreshold: 0.975)
            enc.setTexture(f.texture, index: 0)
            enc.setTexture(altLin, index: 1)
            enc.setTexture(altG2, index: 2)
            enc.setBytes(&ing, length: MemoryLayout<HDRIngestParams>.stride, index: 0)
            dispatch(enc, ingestPSO, W, H)

            enc.setTexture(altG2, index: 0); enc.setTexture(altG4, index: 1)
            dispatch(enc, downGrayPSO, w4, h4)
            enc.setTexture(altG4, index: 0); enc.setTexture(altG8, index: 1)
            dispatch(enc, downGrayPSO, w8, h8)

            // 1/8 粗对齐
            enc.setTexture(refG8, index: 0)
            enc.setTexture(altG8, index: 1)
            enc.setTexture(coarseFlow, index: 2)
            dispatch(enc, alignCoarsePSO, cw, ch)

            // 1/2 亚像素精对齐
            enc.setTexture(refG2, index: 0)
            enc.setTexture(altG2, index: 1)
            enc.setTexture(coarseFlow, index: 2)
            enc.setTexture(fineFlow, index: 3)
            dispatch(enc, alignFinePSO, fw, fh)

            // 空域 Wiener 降噪 + 真实未削顶高光辐射度接管
            var mp = HDRMergeParams(exposureRatio: ratio, readNoiseSq: 0.00035, shotNoiseGain: 0.0018)
            enc.setTexture(refLin, index: 0)
            enc.setTexture(altLin, index: 1)
            enc.setTexture(fineFlow, index: 2)
            enc.setTexture(accumCur, index: 3)
            enc.setTexture(accumNext, index: 4)
            enc.setBytes(&mp, length: MemoryLayout<HDRMergeParams>.stride, index: 0)
            dispatch(enc, mergeFramePSO, W, H)

            swap(&accumCur, &accumNext)
        }

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return (accumCur, maxRatio)
    }
}
