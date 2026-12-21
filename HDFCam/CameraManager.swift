import AVFoundation
import CoreImage
import CoreImage.CIFilterBuiltins
import Photos
import UIKit
import Metal
import UniformTypeIdentifiers

enum CaptureEngineMode: String, CaseIterable, Identifiable {
    case photonicHDR = "原生 HDR"
    case proRAW      = "ProRAW"
    var id: String { rawValue }
}

struct LensOption: Identifiable, Hashable {
    let id: String
    let deviceType: AVCaptureDevice.DeviceType
    let zoomFactor: CGFloat
    let nominalFNumber: Float
}

/// 保证 PhotosPicker 导入原始未转码图像字节流（完整保留内嵌 ISO/Apple HDR Gain Map 与 RAW 数据）
struct ImportedPhotoPayload: Transferable {
    let data: Data
    static var transferRepresentation: some TransferRepresentation {
        DataRepresentation(importedContentType: .image) { data in
            ImportedPhotoPayload(data: data)
        }
    }
}

private struct PreviewThreadSnapshot {
    var look: Look
    var bypass: Bool
    var isEditingImport: Bool
    var xdrPreview: Bool
    var screenEDR: Float
    var deviceIsP3: Bool
}

final class CameraManager: NSObject, ObservableObject {
    @Published var selectedKind: OpticalFilterKind = CameraManager.savedKind {
        didSet { UserDefaults.standard.set(selectedKind.rawValue, forKey: "opticalFilterKind") }
    }
    @Published var look: Look = Look.preset(for: CameraManager.savedKind) {
        didSet { syncSnapshot(); if isEditingImport { redrawImportedPreview() } }
    }

    static var savedKind: OpticalFilterKind {
        let raw = UserDefaults.standard.string(forKey: "opticalFilterKind") ?? ""
        return OpticalFilterKind(rawValue: raw) ?? .ricohHDF
    }

    @Published var engineMode: CaptureEngineMode = .photonicHDR { didSet { configureCaptureFormat() } }
    @Published var highRes24MP: Bool = true { didSet { configureCaptureFormat() } }
    @Published var xdrPreview: Bool = true { didSet { syncSnapshot(); if isEditingImport { redrawImportedPreview() } } }
    @Published var ev: Float = 0 { didSet { applyEV() } }
    @Published var lensOptions: [LensOption] = []
    @Published var zoomLabel: String = "1"
    @Published var activeLensFNumber: Float = 1.78
    @Published var saveOriginal = false
    @Published var rawSupported = false
    @Published var isBypassing = false
    @Published var toast: String?
    @Published var busy = false
    @Published var authorized = true

    @Published var isEditingImport = false { didSet { syncSnapshot() } }
    private var importedTexture: MTLTexture?
    private var importedHasNativeHDR = false
    private var importedHeadroom: Float = 1.0
    private var importedProperties: [String: Any] = [:]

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
    private var edrTimer: Timer?

    // 严格线程安全快照（彻底消除 videoQueue 跨线程读 @Published 主线程属性的数据竞争）
    private let stateLock = NSLock()
    private var snapshot = PreviewThreadSnapshot(
        look: Look.preset(for: CameraManager.savedKind),
        bypass: false,
        isEditingImport: false,
        xdrPreview: true,
        screenEDR: 2.0,
        deviceIsP3: true
    )

    private lazy var p3LinearContext: CIContext = {
        let cs = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)!
        if let dev = renderer?.device {
            return CIContext(mtlDevice: dev, options: [.workingColorSpace: cs, .workingFormat: CIFormat.RGBAh, .cacheIntermediates: false])
        }
        return CIContext(options: [.workingColorSpace: cs, .workingFormat: CIFormat.RGBAh, .cacheIntermediates: false])
    }()

    private func syncSnapshot() {
        let edr = Float(UIScreen.main.currentEDRHeadroom)
        stateLock.lock()
        snapshot.look = look
        snapshot.isEditingImport = isEditingImport
        snapshot.xdrPreview = xdrPreview
        snapshot.screenEDR = max(edr, 1.0)
        stateLock.unlock()
    }

    private func readSnapshot() -> PreviewThreadSnapshot {
        stateLock.lock()
        let s = snapshot
        stateLock.unlock()
        return s
    }

    func setBypass(_ hold: Bool) {
        stateLock.lock(); snapshot.bypass = hold; stateLock.unlock()
        DispatchQueue.main.async { self.isBypassing = hold }
        if isEditingImport { redrawImportedPreview() }
    }

    func selectFilter(_ kind: OpticalFilterKind) {
        selectedKind = kind
        var next = Look.preset(for: kind)
        next.exposure = look.exposure
        look = next
    }

    var primaryIntensity: Float {
        get {
            switch selectedKind {
            case .native:      return 0
            case .ricohHDF:    return look.hdf
            case .ricohNight:  return look.hdf
            case .blackSatin:  return look.blackSatin
            case .pearlescent: return look.pearl
            case .glimmer:     return look.glimmer
            case .blackMist:   return look.bpm
            case .tiffenSatin: return look.satin
            }
        }
        set {
            switch selectedKind {
            case .native:      break
            case .ricohHDF:    look.hdf = newValue
            case .ricohNight:  look.hdf = newValue
            case .blackSatin:  look.blackSatin = newValue
            case .pearlescent: look.pearl = newValue
            case .glimmer:     look.glimmer = newValue
            case .blackMist:   look.bpm = newValue
            case .tiffenSatin: look.satin = newValue
            }
        }
    }

    var primaryRange: ClosedRange<Float> {
        selectedKind.isRicoh ? (0...1.35) : (0...4.0)
    }

    var primaryDisplayValue: String {
        switch selectedKind {
        case .native:
            return "OFF"
        case .ricohHDF, .ricohNight:
            let v = look.hdf
            if v < 0.02 { return "关" }
            return String(format: "%.2f · f/%.1f", v, look.grAperture)
        default:
            let g = primaryIntensity
            if g < 0.05 { return "关" }
            let names = ["1/8", "1/4", "1/2", "1"]
            let idx = min(max(Int(g.rounded()) - 1, 0), 3)
            return "\(names[idx]) (\(String(format: "%.1f", g)))"
        }
    }

    // MARK: - 启动与屏幕真实 EDR 余量监听

    func start() {
        syncSnapshot()
        if edrTimer == nil {
            edrTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
                guard let self else { return }
                let cur = max(Float(UIScreen.main.currentEDRHeadroom), 1.0)
                self.stateLock.lock()
                self.snapshot.screenEDR = cur
                self.stateLock.unlock()
            }
        }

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
        videoOutput.automaticallyConfiguresOutputBufferDimensions = true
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
        let maxPixels = highRes24MP ? 25_500_000 : 12_800_000
        let dims = dev.activeFormat.supportedMaxPhotoDimensions
        let best = dims.filter { Int($0.width) * Int($0.height) <= maxPixels }
            .max { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) } ?? dims.first
        if let best {
            photoOutput.maxPhotoDimensions = best
            photoDims = best
        }
        photoOutput.maxPhotoQualityPrioritization = .quality
        if photoOutput.isResponsiveCaptureSupported {
            photoOutput.isResponsiveCaptureEnabled = true
        }
        if photoOutput.isFastCapturePrioritizationSupported {
            photoOutput.isFastCapturePrioritizationEnabled = true
        }

        let rawOK = photoOutput.isAppleProRAWSupported
        let wantProRAW = (engineMode == .proRAW) && rawOK
        if rawOK && photoOutput.isAppleProRAWEnabled != wantProRAW {
            photoOutput.isAppleProRAWEnabled = wantProRAW
        }

        do {
            try dev.lockForConfiguration()
            dev.videoZoomFactor = min(max(zoom, dev.minAvailableVideoZoomFactor), dev.maxAvailableVideoZoomFactor)
            if dev.isFocusModeSupported(.continuousAutoFocus) { dev.focusMode = .continuousAutoFocus }
            if dev.isExposureModeSupported(.continuousAutoExposure) { dev.exposureMode = .continuousAutoExposure }
            dev.setExposureTargetBias(min(max(ev, dev.minExposureTargetBias), dev.maxExposureTargetBias), completionHandler: nil)
            dev.unlockForConfiguration()
        } catch {}

        let isP3 = (dev.activeColorSpace == .P3_D65)
        stateLock.lock()
        snapshot.deviceIsP3 = isP3
        stateLock.unlock()

        let fnum = dev.lensAperture
        DispatchQueue.main.async {
            self.rawSupported = rawOK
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

    func selectLens(_ opt: LensOption) {
        if isEditingImport { exitImportMode() }
        DispatchQueue.main.async { self.zoomLabel = opt.id }
        sessionQueue.async {
            if let curDev = self.device, curDev.deviceType == opt.deviceType {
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

    // MARK: - 拍照采集（Apple 原生 Photonic Engine HEIC / Apple ProRAW 16-bit 线性原片）

    func capture() {
        if isEditingImport {
            saveImportedEdit()
            return
        }
        guard !busy else { return }
        busy = true
        let mode = engineMode

        sessionQueue.async {
            if mode == .proRAW, self.photoOutput.isAppleProRAWEnabled,
               let rawFmt = self.photoOutput.availableRawPhotoPixelFormatTypes.first(where: { AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) }) {
                let settings = AVCapturePhotoSettings(rawPixelFormatType: rawFmt)
                if self.photoDims.width > 0 { settings.maxPhotoDimensions = self.photoDims }
                settings.photoQualityPrioritization = .quality
                self.photoOutput.capturePhoto(with: settings, delegate: self)
                return
            }

            let settings: AVCapturePhotoSettings
            if self.photoOutput.availablePhotoCodecTypes.contains(.hevc) {
                settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
            } else {
                settings = AVCapturePhotoSettings()
            }
            if self.photoDims.width > 0 { settings.maxPhotoDimensions = self.photoDims }
            settings.photoQualityPrioritization = .quality
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }

    // MARK: - 零 CPU 拷贝解码 Apple 原生 HDR / ProRAW 到 GPU 私有纹理

    private func decodeToGPUTexture(_ data: Data, isRawDNG: Bool, renderer r: Renderer) -> (MTLTexture, Float, Bool, [String: Any])? {
        if isRawDNG, let raw = CIRAWFilter(imageData: data, identifierHint: nil) {
            raw.boostAmount = 1.0
            raw.extendedDynamicRangeAmount = 2.0
            if let ci = raw.outputImage, let (tex, headroom) = renderCIToGPUPrivateTexture(ci, renderer: r) {
                return (tex, max(headroom, 4.0), true, Self.sanitizedProperties(ci.properties))
            }
        }

        let baseCI = CIImage(data: data, options: [.applyOrientationProperty: true])
        let props = Self.sanitizedProperties(baseCI?.properties ?? [:])
        let hasAuxGainMap = CIImage(data: data, options: [.applyOrientationProperty: false, .auxiliaryHDRGainMap: true]) != nil

        if let hdrCI = CIImage(data: data, options: [.applyOrientationProperty: true, .expandToHDR: true]),
           let (tex, headroom) = renderCIToGPUPrivateTexture(hdrCI, renderer: r) {
            let nativeHDR = hasAuxGainMap || headroom > 1.08
            return (tex, max(headroom, 1.0), nativeHDR, props)
        }

        if let sdrCI = baseCI,
           let (tex, headroom) = renderCIToGPUPrivateTexture(sdrCI, renderer: r) {
            return (tex, max(headroom, 1.0), false, props)
        }
        return nil
    }

    /// 直接在 GPU 上将 CIImage 渲染入 .private MTLTexture（0 MB CPU Float16 数组拷贝！），并用 32×32 缩略采样测出真实线性峰值
    private func renderCIToGPUPrivateTexture(_ img: CIImage, renderer r: Renderer) -> (MTLTexture, Float)? {
        let shifted = img.transformed(by: CGAffineTransform(translationX: -img.extent.origin.x, y: -img.extent.origin.y))
        let w = Int(floor(shifted.extent.width)), h = Int(floor(shifted.extent.height))
        guard w > 0, h > 0,
              let cs = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3),
              let gpuTex = r.makeGPUPrivateTexture(width: w, height: h),
              let cmd = r.queue.makeCommandBuffer() else { return nil }

        let bounds = CGRect(x: 0, y: 0, width: w, height: h)
        // 先做一次 .oriented(.downMirrored) 抵消 CoreImage(左下原点) → MTLTexture(左上原点) 的垂直镜像，保证纹理在取景器和导出侧全部正立！
        let topDownCI = shifted.oriented(.downMirrored)
        p3LinearContext.render(topDownCI, to: gpuTex, commandBuffer: cmd, bounds: bounds, colorSpace: cs)
        cmd.commit()
        cmd.waitUntilCompleted()

        // 优先读取 iOS 18 CoreImage 原生 contentHeadroom；若未知则仅对 64×64 极小网格测峰值（仅占 32KB 内存！）
        var peak: Float = Float(img.contentHeadroom)
        if peak <= 1.01 {
            let sw = 64, sh = 64
            let sx = CGFloat(sw) / CGFloat(w), sy = CGFloat(sh) / CGFloat(h)
            let tiny = shifted.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            var tinyBuf = [Float16](repeating: 0, count: sw * sh * 4)
            tinyBuf.withUnsafeMutableBytes { p in
                if let base = p.baseAddress {
                    p3LinearContext.render(tiny, toBitmap: base, rowBytes: sw * 8,
                                           bounds: CGRect(x: 0, y: 0, width: sw, height: sh),
                                           format: .RGBAh, colorSpace: cs)
                }
            }
            var m: Float = 1.0
            for i in 0..<(sw * sh) {
                m = max(m, max(Float(tinyBuf[i * 4]), max(Float(tinyBuf[i * 4 + 1]), Float(tinyBuf[i * 4 + 2]))))
            }
            peak = m
        }
        return (gpuTex, min(max(peak, 1.0), 12.0))
    }

    private static func sanitizedProperties(_ props: [String: Any]) -> [String: Any] {
        var out = props
        out[kCGImagePropertyOrientation as String] = 1
        if var tiff = out[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
            tiff[kCGImagePropertyTIFFOrientation as String] = 1
            out[kCGImagePropertyTIFFDictionary as String] = tiff
        }
        return out
    }

    // MARK: - Apple WWDC24 10177 官方标准 Adaptive HDR 导出（CIToneMapHeadroom + .hdrImage，彻底根除双重增益与 ProRAW HDR 丢失！）

    private func encodeAdaptiveHDRHEIC(hdrCI: CIImage, sourceHeadroom: Float, properties: [String: Any]) -> Data? {
        let p3Space = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let qualityKey = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        let peak = min(max(sourceHeadroom, 1.0), 8.0)

        // 使用 iOS 18 内置 CIToneMapHeadroom 从散射后的线性 HDR 成片生成严格匹配的 SDR Display P3 底图
        let tm = CIFilter.toneMapHeadroom()
        tm.inputImage = hdrCI
        tm.sourceHeadroom = peak
        tm.targetHeadroom = 1.0
        let sdrBase = (tm.outputImage ?? hdrCI).cropped(to: hdrCI.extent)
        let sdrWithProps = properties.isEmpty ? sdrBase : sdrBase.settingProperties(properties)

        // 传入 .hdrImage: hdrCI，由 CoreImage 按 O / sdrBase 重新生成数学严格自洽的 ISO 21496-1 自适应 HDR 增益图（原生 HDR 与 ProRAW 共用！）
        var opts: [CIImageRepresentationOption: Any] = [qualityKey: 0.95]
        if peak > 1.04 {
            opts[.hdrImage] = hdrCI
        }
        return p3LinearContext.heifRepresentation(of: sdrWithProps, format: .RGBA8, colorSpace: p3Space, options: opts)
    }

    // MARK: - 相册导入与编辑

    func loadImportedPhotoData(_ data: Data, isRawDNG: Bool) {
        guard let r = renderer else { return }
        busy = true
        photoQueue.async {
            guard let (tex, headroom, hasHDR, props) = self.decodeToGPUTexture(data, isRawDNG: isRawDNG, renderer: r) else {
                self.finish("图像解码失败")
                return
            }
            self.importedTexture = tex
            self.importedHasNativeHDR = hasHDR
            self.importedHeadroom = headroom
            self.importedProperties = props
            DispatchQueue.main.async {
                self.isEditingImport = true
                self.busy = false
                self.redrawImportedPreview()
            }
        }
    }

    func redrawImportedPreview() {
        guard isEditingImport, let tex = importedTexture, let layer = metalLayer, let r = renderer else { return }
        let snap = readSnapshot()
        let edr: Float = snap.xdrPreview ? min(snap.screenEDR, 4.0) : 1.0
        let clip = importedHeadroom
        let boost: Float = importedHasNativeHDR ? 0.0 : 1.0
        videoQueue.async {
            r.renderTextureToLayer(input: tex, linearInput: true, inputIsSRGB: false, clipLevel: clip,
                                   neuralBoost: boost, look: snap.look, bypass: snap.bypass,
                                   edrHeadroom: edr, layer: layer)
        }
    }

    func exitImportMode() {
        isEditingImport = false
        importedTexture = nil
        importedProperties = [:]
    }

    private func saveImportedEdit() {
        guard let tex = importedTexture, let r = renderer else { return }
        busy = true
        let snap = readSnapshot()
        let clip = importedHeadroom
        let boost: Float = importedHasNativeHDR ? 0.0 : 1.0
        let targetHeadroom: Float = importedHasNativeHDR ? max(clip, 2.0) : 4.0
        let props = importedProperties
        photoQueue.async {
            if let hdrCI = r.processPhotoZeroCopy(input: tex, look: snap.look, clipLevel: clip,
                                                  neuralBoost: boost, edrHeadroom: max(targetHeadroom, 4.0)),
               let d = self.encodeAdaptiveHDRHEIC(hdrCI: hdrCI, sourceHeadroom: targetHeadroom, properties: props) {
                self.save([d])
            } else {
                self.finish("导出失败")
            }
        }
    }

    private func finish(_ message: String) {
        DispatchQueue.main.async {
            self.busy = false
            self.toast = message
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.6) { self.toast = nil }
        }
    }

    private func save(_ datas: [Data]) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                self.finish("请在设置中开启相册权限"); return
            }
            PHPhotoLibrary.shared().performChanges({
                for d in datas {
                    PHAssetCreationRequest.forAsset().addResource(with: .photo, data: d, options: nil)
                }
            }) { ok, _ in
                self.finish(ok ? "已保存 P3 HDR" : "保存失败")
            }
        }
    }
}

// MARK: - 实时取景回调（完全无锁竞争 + 动态屏幕 EDR + 自动检测缓冲区原色）

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let snap = readSnapshot()
        guard !snap.isEditingImport else { return }
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer),
              let layer = metalLayer,
              let r = renderer else { return }

        let prim = CVBufferCopyAttachment(pb, kCVImageBufferColorPrimariesKey, nil)?.takeRetainedValue() as? CFString
        let isP3: Bool
        if let prim {
            isP3 = (prim == kCVImageBufferColorPrimaries_P3_D65)
        } else {
            isP3 = snap.deviceIsP3
        }

        // 严格限制在当前屏幕真实可用 EDR 余量以内，避免户外/低电量模式下超出部分被系统合成器硬削顶
        let edr: Float = snap.xdrPreview ? min(max(snap.screenEDR, 1.0), 4.0) : 1.0
        r.renderPreview(pixelBuffer: pb, inputIsSRGB: !isP3, look: snap.look, bypass: snap.bypass, edrHeadroom: edr, layer: layer)
    }
}

// MARK: - 拍照回调

extension CameraManager: AVCapturePhotoCaptureDelegate {
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        if error != nil { finish("拍摄失败"); return }
        guard let r = renderer, let fileData = photo.fileDataRepresentation() else {
            finish("读取原片失败"); return
        }
        let snap = readSnapshot()
        let look = snap.look
        let kind = selectedKind
        let keepOriginal = saveOriginal
        let isRaw = photo.isRawPhoto

        // 原生无滤镜且未改曝光的非 RAW 照片：直接字节级原样写入系统相册
        if kind == .native && abs(look.exposure) < 0.005 && !isRaw {
            save([fileData])
            return
        }

        photoQueue.async {
            guard let (tex, headroom, hasHDR, props) = self.decodeToGPUTexture(fileData, isRawDNG: isRaw, renderer: r) else {
                self.finish("解码失败"); return
            }
            let boost: Float = hasHDR ? 0.0 : 1.0
            let targetHeadroom: Float = hasHDR ? max(headroom, 2.0) : 4.0
            guard let hdrCI = r.processPhotoZeroCopy(input: tex, look: look, clipLevel: headroom,
                                                     neuralBoost: boost, edrHeadroom: max(targetHeadroom, 6.0)),
                  let encoded = self.encodeAdaptiveHDRHEIC(hdrCI: hdrCI, sourceHeadroom: targetHeadroom, properties: props) else {
                self.finish("光学渲染失败"); return
            }

            var outputs: [Data] = [encoded]
            if keepOriginal {
                outputs.append(fileData)
            }
            self.save(outputs)
        }
    }
}
