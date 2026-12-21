import AVFoundation
import CoreImage
import Photos
import UIKit
import Metal

enum CaptureEngineMode: String, CaseIterable, Identifiable {
    case hdrPlus = "HDR+ 多帧"
    case proRAW  = "ProRAW"
    case instant = "单帧极速"
    var id: String { rawValue }
}

struct LensOption: Identifiable, Hashable {
    let id: String                     // "0.5", "1", "2", "4" / "5"
    let deviceType: AVCaptureDevice.DeviceType
    let zoomFactor: CGFloat
    let nominalFNumber: Float          // iPhone 17 Pro Max: 0.5x=2.2, 1x/2x=1.78, 4x/5x=2.8
}

/// 收集单次 HDR+ 硬件包围曝光序列的所有帧回调
private final class BracketCollector {
    let expectedCount: Int
    let look: Look
    let lensFNumber: Float
    let keepOriginal: Bool
    var frames: [(Data, Int, Int, Int, Float, Float, CGImagePropertyOrientation)] = []
    var failed = false

    init(expectedCount: Int, look: Look, lensFNumber: Float, keepOriginal: Bool) {
        self.expectedCount = expectedCount
        self.look = look
        self.lensFNumber = lensFNumber
        self.keepOriginal = keepOriginal
    }
}

final class CameraManager: NSObject, ObservableObject {
    // 界面状态
    @Published var look: Look = CameraManager.savedPreset.look { didSet { storeLook() } }
    @Published var presetName: String = CameraManager.savedPreset.id {
        didSet { UserDefaults.standard.set(presetName, forKey: "presetName") }
    }

    static var savedPreset: Preset {
        let id = UserDefaults.standard.string(forKey: "presetName")
        return Presets.all.first { $0.id == id } ?? Presets.all[1]
    }

    @Published var engineMode: CaptureEngineMode = .hdrPlus { didSet { configureCaptureFormat() } }
    @Published var highRes24MP: Bool = true { didSet { configureCaptureFormat() } }
    @Published var xdrPreview: Bool = true
    @Published var ev: Float = 0 { didSet { applyEV() } }
    @Published var lensOptions: [LensOption] = []
    @Published var zoomLabel: String = "1"
    @Published var activeLensFNumber: Float = 1.78
    @Published var saveOriginal = false
    @Published var rawSupported = false
    @Published var bracketMaxCount: Int = 0
    @Published var toast: String?
    @Published var busy = false
    @Published var authorized = true

    // 相册导入修图模式（支持导入 RAW DNG 或 8-bit 照片实时调参 + 长按对比 + 保存）
    @Published var isEditingImport = false
    private var importedTexture: MTLTexture?
    private var importedIsLinear = false
    private var importedClipLevel: Float = 1.0

    let renderer = Renderer()
    weak var metalLayer: CAMetalLayer?

    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "cam.session")
    private let videoQueue = DispatchQueue(label: "cam.video", qos: .userInteractive)
    private let photoQueue = DispatchQueue(label: "cam.photo", qos: .userInitiated)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let photoOutput = AVCapturePhotoOutput()
    private var currentInput: AVCaptureDeviceInput?
    private var device: AVCaptureDevice?
    private var photoDims = CMVideoDimensions(width: 0, height: 0)

    private let stateLock = NSLock()
    private var lookShared: Look = CameraManager.savedPreset.look
    private var bypassShared: Bool = false
    private var activeBrackets: [Int64: BracketCollector] = [:]

    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private lazy var linearContext: CIContext = {
        let cs = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!
        return CIContext(options: [.workingColorSpace: cs, .workingFormat: CIFormat.RGBAh])
    }()

    private func storeLook() {
        stateLock.lock(); lookShared = look; stateLock.unlock()
        if isEditingImport { redrawImportedPreview() }
    }

    private func currentState() -> (Look, Bool) {
        stateLock.lock()
        let l = lookShared
        let b = bypassShared
        stateLock.unlock()
        return (l, b)
    }

    func setBypass(_ hold: Bool) {
        stateLock.lock(); bypassShared = hold; stateLock.unlock()
        if isEditingImport { redrawImportedPreview() }
    }

    func apply(_ preset: Preset) {
        presetName = preset.id
        look = preset.look
    }

    // MARK: - 启动与 iPhone 17 Pro Max 独立物理镜头发现（解锁硬件包围曝光 AVCapturePhotoBracketSettings！）

    func start() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            sessionQueue.async { self.configureSession() }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { ok in
                DispatchQueue.main.async { self.authorized = ok }
                if ok { self.sessionQueue.async { self.configureSession() } }
            }
        default:
            DispatchQueue.main.async { self.authorized = false }
        }
    }

    private func discoverPhysicalLenses() -> [LensOption] {
        var opts: [LensOption] = []
        if let uw = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back) {
            opts.append(LensOption(id: "0.5", deviceType: .builtInUltraWideCamera, zoomFactor: 1.0, nominalFNumber: uw.lensAperture))
        }
        if let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) {
            opts.append(LensOption(id: "1", deviceType: .builtInWideAngleCamera, zoomFactor: 1.0, nominalFNumber: wide.lensAperture))
            if wide.maxAvailableVideoZoomFactor >= 2.0 {
                opts.append(LensOption(id: "2", deviceType: .builtInWideAngleCamera, zoomFactor: 2.0, nominalFNumber: wide.lensAperture))
            }
        }
        if let tele = AVCaptureDevice.default(.builtInTelephotoCamera, for: .video, position: .back) {
            // 根据虚拟三摄切换倍率自动识别 iPhone 17 Pro Max 长焦倍率（4× 或 5×）
            var teleLabel = "4"
            if let triple = AVCaptureDevice.default(.builtInTripleCamera, for: .video, position: .back) {
                let sw = triple.virtualDeviceSwitchOverVideoZoomFactors.map { CGFloat($0.doubleValue) }
                if let first = sw.first, let last = sw.last, first > 0 {
                    let ratio = last / first
                    teleLabel = abs(ratio - ratio.rounded()) < 0.15 ? String(Int(ratio.rounded())) : String(format: "%.1f", ratio)
                }
            }
            opts.append(LensOption(id: teleLabel, deviceType: .builtInTelephotoCamera, zoomFactor: 1.0, nominalFNumber: tele.lensAperture))
        }
        return opts
    }

    private func configureSession() {
        if session.isRunning { return }
        let discovered = discoverPhysicalLenses()
        let defaultOpt = discovered.first(where: { $0.id == "1" }) ?? discovered.first

        session.beginConfiguration()
        session.sessionPreset = .photo
        session.automaticallyConfiguresCaptureDeviceForWideColor = true

        guard let opt = defaultOpt,
              let dev = AVCaptureDevice.default(opt.deviceType, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: dev),
              session.canAddInput(input) else {
            session.commitConfiguration(); return
        }
        session.addInput(input)
        currentInput = input
        device = dev

        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: videoQueue)
        if session.canAddOutput(videoOutput) { session.addOutput(videoOutput) }
        if session.canAddOutput(photoOutput) { session.addOutput(photoOutput) }

        applyRotation()
        updateDeviceFormatAndOutputs(dev: dev, zoom: opt.zoomFactor)

        session.commitConfiguration()

        DispatchQueue.main.async {
            self.lensOptions = discovered
            self.zoomLabel = opt.id
            self.activeLensFNumber = dev.lensAperture
        }
        session.startRunning()
    }

    private func applyRotation() {
        for conn in [videoOutput.connection(with: .video), photoOutput.connection(with: .video)] {
            if let c = conn, c.isVideoRotationAngleSupported(90) { c.videoRotationAngle = 90 }
        }
    }

    private func updateDeviceFormatAndOutputs(dev: AVCaptureDevice, zoom: CGFloat) {
        // iPhone 17 Pro Max 12GB RAM 轻松驱动 24MP (5712×4284) 多帧 HDR+；用户亦可切回 12MP 极速档
        let maxPixels = highRes24MP ? 25_500_000 : 12_800_000
        let dims = dev.activeFormat.supportedMaxPhotoDimensions
        let best = dims.filter { Int($0.width) * Int($0.height) <= maxPixels }
            .max { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) } ?? dims.first
        if let best {
            photoOutput.maxPhotoDimensions = best
            photoDims = best
        }
        photoOutput.maxPhotoQualityPrioritization = .quality

        let rawOK = photoOutput.isAppleProRAWSupported
        let wantProRAW = (engineMode == .proRAW) && rawOK
        if rawOK && photoOutput.isAppleProRAWEnabled != wantProRAW {
            photoOutput.isAppleProRAWEnabled = wantProRAW
        }

        let maxBr = photoOutput.maxBracketedCapturePhotoCount
        do {
            try dev.lockForConfiguration()
            dev.videoZoomFactor = min(max(zoom, dev.minAvailableVideoZoomFactor), dev.maxAvailableVideoZoomFactor)
            if dev.isFocusModeSupported(.continuousAutoFocus) { dev.focusMode = .continuousAutoFocus }
            if dev.isExposureModeSupported(.continuousAutoExposure) { dev.exposureMode = .continuousAutoExposure }
            dev.setExposureTargetBias(min(max(ev, dev.minExposureTargetBias), dev.maxExposureTargetBias), completionHandler: nil)
            dev.unlockForConfiguration()
        } catch {}

        let fnum = dev.lensAperture
        DispatchQueue.main.async {
            self.rawSupported = rawOK
            self.bracketMaxCount = maxBr
            self.activeLensFNumber = fnum
        }
    }

    private func configureCaptureFormat() {
        sessionQueue.async {
            guard let dev = self.device else { return }
            self.session.beginConfiguration()
            self.updateDeviceFormatAndOutputs(dev: dev, zoom: dev.videoZoomFactor)
            self.session.commitConfiguration()
        }
    }

    // MARK: - 物理镜头切换（0.5× / 1× / 2× / 4×-5×）

    func selectLens(_ opt: LensOption) {
        if isEditingImport { exitImportMode() }
        DispatchQueue.main.async { self.zoomLabel = opt.id }
        sessionQueue.async {
            if let curDev = self.device, curDev.deviceType == opt.deviceType {
                // 同一颗 48MP 主摄内切换 1× ↔ 2× 传感器光学裁切：零卡顿瞬切
                do {
                    try curDev.lockForConfiguration()
                    curDev.videoZoomFactor = min(max(opt.zoomFactor, curDev.minAvailableVideoZoomFactor), curDev.maxAvailableVideoZoomFactor)
                    curDev.unlockForConfiguration()
                } catch {}
                return
            }

            guard let newDev = AVCaptureDevice.default(opt.deviceType, for: .video, position: .back),
                  let newInput = try? AVCaptureDeviceInput(device: newDev) else { return }
            self.session.beginConfiguration()
            if let old = self.currentInput { self.session.removeInput(old) }
            if self.session.canAddInput(newInput) {
                self.session.addInput(newInput)
                self.currentInput = newInput
                self.device = newDev
            } else if let old = self.currentInput, self.session.canAddInput(old) {
                self.session.addInput(old)
            }
            self.applyRotation()
            self.updateDeviceFormatAndOutputs(dev: newDev, zoom: opt.zoomFactor)
            self.session.commitConfiguration()
        }
    }

    // MARK: - 曝光补偿与点按对焦

    private func applyEV() {
        let v = ev
        sessionQueue.async {
            guard let dev = self.device, (try? dev.lockForConfiguration()) != nil else { return }
            dev.setExposureTargetBias(min(max(v, dev.minExposureTargetBias), dev.maxExposureTargetBias), completionHandler: nil)
            dev.unlockForConfiguration()
        }
    }

    func focus(u: CGFloat, v: CGFloat) {
        guard !isEditingImport else { return }
        let point = CGPoint(x: v, y: 1 - u)
        sessionQueue.async {
            guard let dev = self.device, (try? dev.lockForConfiguration()) != nil else { return }
            if dev.isFocusPointOfInterestSupported {
                dev.focusPointOfInterest = point
                dev.focusMode = dev.isFocusModeSupported(.continuousAutoFocus) ? .continuousAutoFocus : .autoFocus
            }
            if dev.isExposurePointOfInterestSupported {
                dev.exposurePointOfInterest = point
                dev.exposureMode = .continuousAutoExposure
            }
            dev.unlockForConfiguration()
        }
    }

    // MARK: - 拍照（HDR+ 硬件包围多帧合成 / ProRAW 线性 / 极速单帧）

    func capture() {
        if isEditingImport {
            saveImportedEdit()
            return
        }
        guard !busy else { return }
        busy = true
        let mode = engineMode
        let (lk, _) = currentState()
        let fnum = activeLensFNumber
        let keepOrig = saveOriginal
        let baseEV = ev

        sessionQueue.async {
            // 1. HDR+ 多帧曝光包围模式（0 EV 基准 + -1.8 EV 中高光 + -3.8 EV 极值灯芯锚点 + +0.8 EV 暗部提信噪比）
            if mode == .hdrPlus, self.photoOutput.maxBracketedCapturePhotoCount >= 3 {
                let maxCnt = min(4, self.photoOutput.maxBracketedCapturePhotoCount)
                let offsets: [Float] = maxCnt >= 4 ? [0.0, -1.8, -3.8, 0.8] : [0.0, -1.8, -3.6]
                let minBias = self.device?.minExposureTargetBias ?? -4.0
                let maxBias = self.device?.maxExposureTargetBias ?? 4.0
                let bracketedSettings: [AVCaptureBracketedStillImageSettings] = offsets.prefix(maxCnt).map { delta in
                    let targetBias = min(max(baseEV + delta, minBias), maxBias)
                    return AVCaptureAutoExposureBracketedStillImageSettings.autoExposureSettings(exposureTargetBias: targetBias)
                }

                let fmt: [String: Any]? = self.photoOutput.availablePhotoPixelFormatTypes.contains(kCVPixelFormatType_32BGRA)
                    ? [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
                    : nil

                let settings = AVCapturePhotoBracketSettings(rawPixelFormatType: 0, processedFormat: fmt, bracketedSettings: bracketedSettings)
                if self.photoOutput.isLensStabilizationDuringBracketedCaptureSupported {
                    settings.isLensStabilizationEnabled = true
                }
                if self.photoDims.width > 0 { settings.maxPhotoDimensions = self.photoDims }
                settings.photoQualityPrioritization = .balanced

                let collector = BracketCollector(expectedCount: bracketedSettings.count, look: lk, lensFNumber: fnum, keepOriginal: keepOrig)
                self.stateLock.lock()
                self.activeBrackets[settings.uniqueID] = collector
                self.stateLock.unlock()

                self.photoOutput.capturePhoto(with: settings, delegate: self)
                return
            }

            // 2. Apple ProRAW 模式
            let settings: AVCapturePhotoSettings
            if mode == .proRAW, self.photoOutput.isAppleProRAWEnabled,
               let rawFmt = self.photoOutput.availableRawPhotoPixelFormatTypes.first(where: { AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) }) {
                settings = AVCapturePhotoSettings(rawPixelFormatType: rawFmt)
            } else if self.photoOutput.availablePhotoPixelFormatTypes.contains(kCVPixelFormatType_32BGRA) {
                settings = AVCapturePhotoSettings(format: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
            } else {
                settings = AVCapturePhotoSettings()
            }
            if self.photoDims.width > 0 { settings.maxPhotoDimensions = self.photoDims }
            settings.photoQualityPrioritization = .quality
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }

    // MARK: - 相册老照片 / RAW 导入处理

    func loadImportedPhotoData(_ data: Data, isRawDNG: Bool) {
        guard let r = renderer else { return }
        busy = true
        photoQueue.async {
            if isRawDNG, let raw = CIRAWFilter(imageData: data, identifierHint: nil) {
                raw.boostAmount = 0
                raw.extendedDynamicRangeAmount = 2
                if raw.isLocalToneMapSupported { raw.localToneMapAmount = 0 }
                if let img = raw.outputImage, let (tex, clip) = self.makeLinearTextureFromCI(img, renderer: r) {
                    self.importedTexture = tex
                    self.importedIsLinear = true
                    self.importedClipLevel = clip
                    DispatchQueue.main.async {
                        self.isEditingImport = true
                        self.busy = false
                        self.redrawImportedPreview()
                    }
                    return
                }
            }

            // 普通 JPEG / HEIC / PNG（自动应用 EXIF 方向校正后交给神经网络恢复削顶高光）
            guard let ui = UIImage(data: data),
                  let cg = Self.normalizedCGImage(from: ui),
                  let (bgra, w, h, bpr) = Self.bgraData(from: cg) else {
                self.finish("图片解码失败")
                return
            }
            let tex: MTLTexture? = bgra.withUnsafeBytes { buf in
                guard let base = buf.baseAddress else { return nil }
                return r.makeInputBGRA(bytes: base, width: w, height: h, bytesPerRow: bpr)
            }
            guard let validTex = tex else { self.finish("纹理创建失败"); return }
            self.importedTexture = validTex
            self.importedIsLinear = false
            self.importedClipLevel = 1.0
            DispatchQueue.main.async {
                self.isEditingImport = true
                self.busy = false
                self.redrawImportedPreview()
            }
        }
    }

    func redrawImportedPreview() {
        guard isEditingImport, let tex = importedTexture, let layer = metalLayer, let r = renderer else { return }
        let (lk, bp) = currentState()
        let edr: Float = xdrPreview ? 1.8 : 1.0
        let fnum = activeLensFNumber
        let isLin = importedIsLinear
        let clip = importedClipLevel
        videoQueue.async {
            r.renderTextureToLayer(input: tex, linearInput: isLin, clipLevel: clip,
                                   look: lk, lensFNumber: fnum, bypass: bp,
                                   edrHeadroom: edr, freezeGrain: true, layer: layer)
        }
    }

    func exitImportMode() {
        isEditingImport = false
        importedTexture = nil
    }

    private func saveImportedEdit() {
        guard let tex = importedTexture, let r = renderer else { return }
        busy = true
        let (lk, _) = currentState()
        let fnum = activeLensFNumber
        let isLin = importedIsLinear
        let clip = importedClipLevel
        photoQueue.async {
            if let out = r.processPhoto(input: tex, look: lk, linearInput: isLin, clipLevel: clip, lensFNumber: fnum, isHDRPlus: isLin && clip > 1.5),
               let d = self.heif10Bit(out, orientation: .up) {
                self.save([d])
            } else {
                self.finish("导出失败")
            }
        }
    }

    // MARK: - 10-bit HEIC 编码与相册写入

    private func finish(_ message: String) {
        DispatchQueue.main.async {
            self.busy = false
            self.toast = message
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.8) { self.toast = nil }
        }
    }

    /// 优先输出 10-bit HEIC（平滑承载柔光渐变过渡，杜绝夜景高光晕圈 8-bit 断层），设备不支持时无缝回退 8-bit HEIC
    private func heif10Bit(_ image: CGImage, orientation: CGImagePropertyOrientation) -> Data? {
        let ci = CIImage(cgImage: image).oriented(orientation)
        let cs = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let opts: [CIImageRepresentationOption: Any] = [
            CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.94
        ]
        if let d10 = try? ciContext.heif10Representation(of: ci, colorSpace: cs, options: opts) {
            return d10
        }
        return ciContext.heifRepresentation(of: ci, format: .RGBA8, colorSpace: cs, options: opts)
    }

    private func save(_ datas: [Data]) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                self.finish("无相册保存权限"); return
            }
            PHPhotoLibrary.shared().performChanges({
                for d in datas {
                    PHAssetCreationRequest.forAsset().addResource(with: .photo, data: d, options: nil)
                }
            }) { ok, _ in
                self.finish(ok ? "已保存 10-bit 成片" : "保存失败")
            }
        }
    }

    /// 从照片 EXIF 提取真实物理曝光量 E = ExposureTime × ISO
    private static func extractPhysicalExposure(metadata: [String: Any], fallbackBias: Float) -> Float {
        if let exif = metadata[kCGImagePropertyExifDictionary as String] as? [String: Any],
           let expTime = (exif[kCGImagePropertyExifExposureTime as String] as? NSNumber)?.floatValue,
           expTime > 0 {
            var iso: Float = 100.0
            if let isoArr = exif[kCGImagePropertyExifISOSpeedRatings as String] as? [NSNumber], let first = isoArr.first {
                iso = max(first.floatValue, 1.0)
            } else if let isoNum = exif[kCGImagePropertyExifISOSpeedRatings as String] as? NSNumber {
                iso = max(isoNum.floatValue, 1.0)
            }
            return expTime * iso
        }
        return pow(2.0, fallbackBias)
    }
}

// MARK: - 60fps 实时取景回调

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard !isEditingImport else { return }
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer),
              let layer = metalLayer,
              let r = renderer else { return }
        let (lk, bp) = currentState()
        let edr: Float = xdrPreview ? 1.8 : 1.0
        r.renderPreview(pixelBuffer: pb, look: lk, lensFNumber: activeLensFNumber, bypass: bp, edrHeadroom: edr, layer: layer)
    }
}

// MARK: - 拍照完成与多帧 HDR+ 融合回调

extension CameraManager: AVCapturePhotoCaptureDelegate {
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        let uid = photo.resolvedSettings.uniqueID

        // 检查是否属于 HDR+ 多帧包围曝光序列
        stateLock.lock()
        let collector = activeBrackets[uid]
        stateLock.unlock()

        if let collector {
            if error != nil {
                collector.failed = true
            } else {
                let rawOrient = (photo.metadata[kCGImagePropertyOrientation as String] as? NSNumber)?.uint32Value ?? 6
                let orientation = CGImagePropertyOrientation(rawValue: rawOrient) ?? .right
                let seqIdx = max(0, photo.sequenceCount - 1)
                let defaultOffsets: [Float] = [0.0, -1.8, -3.8, 0.8]
                let nominalBias = seqIdx < defaultOffsets.count ? defaultOffsets[seqIdx] : 0.0
                let physExp = Self.extractPhysicalExposure(metadata: photo.metadata, fallbackBias: nominalBias)

                if let bg = Self.extractBGRA(from: photo) {
                    collector.frames.append((bg.0, bg.1, bg.2, bg.3, physExp, nominalBias, orientation))
                } else {
                    collector.failed = true
                }
            }

            // 当包围曝光最后一帧到达时，立即启动 Metal HDR+ 多帧对齐与线性辐射度融合！
            if photo.sequenceCount == collector.expectedCount {
                stateLock.lock()
                activeBrackets.removeValue(forKey: uid)
                stateLock.unlock()

                guard let r = renderer, !collector.frames.isEmpty else {
                    finish("HDR+ 采集失败"); return
                }
                let captured = collector.frames
                let lk = collector.look
                let fnum = collector.lensFNumber
                let keepOrig = collector.keepOriginal

                photoQueue.async {
                    self.processHDRPlusBurst(frames: captured, look: lk, lensFNumber: fnum, keepOriginal: keepOrig, renderer: r)
                }
            }
            return
        }

        // ---- 单帧模式（ProRAW 或 单帧极速神经高光模式） ----
        if error != nil { finish("拍摄失败"); return }
        guard let r = renderer else { finish("拍摄失败"); return }
        let (look, _) = currentState()
        let keepOriginal = saveOriginal
        let fnum = activeLensFNumber

        if photo.isRawPhoto {
            guard let dng = photo.fileDataRepresentation() else { finish("RAW 读取失败"); return }
            photoQueue.async { self.processRAW(dng: dng, look: look, lensFNumber: fnum, keepOriginal: keepOriginal, renderer: r) }
            return
        }

        let rawOrient = (photo.metadata[kCGImagePropertyOrientation as String] as? NSNumber)?.uint32Value ?? 6
        let orientation = CGImagePropertyOrientation(rawValue: rawOrient) ?? .right
        guard let (data, w, h, bpr) = Self.extractBGRA(from: photo) else { finish("解码失败"); return }

        photoQueue.async {
            var outputs: [Data] = []
            let tex: MTLTexture? = data.withUnsafeBytes { buf in
                guard let base = buf.baseAddress else { return nil }
                return r.makeInputBGRA(bytes: base, width: w, height: h, bytesPerRow: bpr)
            }
            if let tex,
               let img = r.processPhoto(input: tex, look: look, linearInput: false, clipLevel: 1.0, lensFNumber: fnum, isHDRPlus: false),
               let d = self.heif10Bit(img, orientation: orientation) {
                outputs.append(d)
            }
            if keepOriginal, let orig = Self.cgImage(fromBGRA: data, w, h, bpr),
               let d = self.heif10Bit(orig, orientation: orientation) {
                outputs.append(d)
            }
            if outputs.isEmpty { self.finish("处理失败") } else { self.save(outputs) }
        }
    }

    private func processHDRPlusBurst(frames: [(Data, Int, Int, Int, Float, Float, CGImagePropertyOrientation)],
                                     look: Look, lensFNumber: Float, keepOriginal: Bool, renderer r: Renderer) {
        var bracketInputs: [HDRBracketFrame] = []
        var refData: (Data, Int, Int, Int, CGImagePropertyOrientation)?

        for (idx, item) in frames.enumerated() {
            let (data, w, h, bpr, expVal, bias, orient) = item
            if idx == 0 || abs(bias) < 0.05 {
                refData = (data, w, h, bpr, orient)
            }
            let tex: MTLTexture? = data.withUnsafeBytes { buf in
                guard let base = buf.baseAddress else { return nil }
                return r.makeInputBGRA(bytes: base, width: w, height: h, bytesPerRow: bpr)
            }
            if let tex {
                bracketInputs.append(HDRBracketFrame(texture: tex, isLinear: false, exposureValue: expVal, evBias: bias))
            }
        }

        let orient = refData?.4 ?? frames[0].6
        guard let (mergedHDRTex, maxHeadroom) = r.hdrMerger.mergeBurst(queue: r.queue, frames: bracketInputs) else {
            finish("HDR+ 融合失败"); return
        }

        var outputs: [Data] = []
        if let outImg = r.processPhoto(input: mergedHDRTex, look: look, linearInput: true,
                                       clipLevel: maxHeadroom, lensFNumber: lensFNumber, isHDRPlus: true),
           let d = heif10Bit(outImg, orientation: orient) {
            outputs.append(d)
        }
        if keepOriginal, let ref = refData,
           let orig = Self.cgImage(fromBGRA: ref.0, ref.1, ref.2, ref.3),
           let d = heif10Bit(orig, orientation: ref.4) {
            outputs.append(d)
        }
        if outputs.isEmpty { finish("HDR+ 渲染失败") } else { save(outputs) }
    }

    private func makeLinearTextureFromCI(_ img: CIImage, renderer r: Renderer) -> (MTLTexture, Float)? {
        let ext = img.extent.integral
        let w = Int(ext.width), h = Int(ext.height)
        guard w > 0, h > 0, let cs = CGColorSpace(name: CGColorSpace.extendedLinearSRGB) else { return nil }
        let rowBytes = w * 8
        var buf = [Float16](repeating: 0, count: w * h * 4)
        buf.withUnsafeMutableBytes { p in
            if let base = p.baseAddress {
                linearContext.render(img, toBitmap: base, rowBytes: rowBytes, bounds: ext, format: .RGBAh, colorSpace: cs)
            }
        }

        var logSum: Double = 0
        var cnt = 0
        var maxV: Float = 0
        let step = 7
        var i = 0
        while i < w * h {
            let R = Float(buf[i * 4]), G = Float(buf[i * 4 + 1]), B = Float(buf[i * 4 + 2])
            let y = 0.2126 * R + 0.7152 * G + 0.0722 * B
            logSum += Double(log(max(y, 1e-4)))
            maxV = max(maxV, max(R, max(G, B)))
            cnt += 1
            i += step
        }
        let logAvg = Float(exp(logSum / Double(max(cnt, 1))))
        let gain = min(max(0.16 / max(logAvg, 1e-4), 0.25), 16.0)
        // 归一化使得中灰定在 ~0.16，保留 >1.0 的全部真实线性高光辐射度（不除以 clip！）
        for pIdx in 0..<(w * h) {
            buf[pIdx * 4 + 0] = Float16(min(Float(buf[pIdx * 4 + 0]) * gain, 60000))
            buf[pIdx * 4 + 1] = Float16(min(Float(buf[pIdx * 4 + 1]) * gain, 60000))
            buf[pIdx * 4 + 2] = Float16(min(Float(buf[pIdx * 4 + 2]) * gain, 60000))
        }
        let effectiveClip = max(maxV * gain, 1.0)
        let tex: MTLTexture? = buf.withUnsafeBytes { p in
            guard let base = p.baseAddress else { return nil }
            return r.makeInputHalf(bytes: base, width: w, height: h, bytesPerRow: rowBytes)
        }
        guard let valid = tex else { return nil }
        return (valid, effectiveClip)
    }

    private func processRAW(dng: Data, look: Look, lensFNumber: Float, keepOriginal: Bool, renderer r: Renderer) {
        guard let raw = CIRAWFilter(imageData: dng, identifierHint: nil) else { finish("RAW 解码失败"); return }
        raw.boostAmount = 0
        raw.extendedDynamicRangeAmount = 2
        if raw.isLocalToneMapSupported { raw.localToneMapAmount = 0 }
        guard let img = raw.outputImage,
              let (tex, clip) = makeLinearTextureFromCI(img, renderer: r) else { finish("RAW 解码失败"); return }

        var outputs: [Data] = []
        if let out = r.processPhoto(input: tex, look: look, linearInput: true, clipLevel: clip, lensFNumber: lensFNumber, isHDRPlus: true),
           let d = heif10Bit(out, orientation: .up) {
            outputs.append(d)
        }
        if keepOriginal { outputs.append(dng) }
        if outputs.isEmpty { finish("处理失败") } else { save(outputs) }
    }

    // MARK: - 位图工具

    static func extractBGRA(from photo: AVCapturePhoto) -> (Data, Int, Int, Int)? {
        if let pb = photo.pixelBuffer, CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_32BGRA {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
                return (Data(bytes: base, count: bpr * h), w, h, bpr)
            }
        }
        if let cg = photo.cgImageRepresentation() {
            return bgraData(from: cg)
        }
        return nil
    }

    static func normalizedCGImage(from ui: UIImage) -> CGImage? {
        if ui.imageOrientation == .up, let cg = ui.cgImage { return cg }
        let fmt = UIGraphicsImageRendererFormat()
        fmt.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: ui.size, format: fmt)
        return renderer.image { _ in ui.draw(in: CGRect(origin: .zero, size: ui.size)) }.cgImage
    }

    static func bgraData(from cg: CGImage) -> (Data, Int, Int, Int)? {
        let w = cg.width, h = cg.height, bpr = w * 4
        var data = Data(count: bpr * h)
        let ok: Bool = data.withUnsafeMutableBytes { buf in
            guard let base = buf.baseAddress,
                  let cs = CGColorSpace(name: CGColorSpace.sRGB),
                  let ctx = CGContext(data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: bpr, space: cs,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
            else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? (data, w, h, bpr) : nil
    }

    static func cgImage(fromBGRA data: Data, _ w: Int, _ h: Int, _ bpr: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: data as CFData),
              let cs = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: bpr, space: cs,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
