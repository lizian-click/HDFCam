import AVFoundation
import CoreImage
import CoreImage.CIFilterBuiltins
import Photos
import UIKit
import Metal

enum CaptureEngineMode: String, CaseIterable, Identifiable {
    case photonicHDR = "原生 HDR"
    case multiHDR    = "多帧 HDR+"
    case proRAW      = "ProRAW"
    var id: String { rawValue }
}

struct LensOption: Identifiable, Hashable {
    let id: String
    let deviceType: AVCaptureDevice.DeviceType
    let zoomFactor: CGFloat
    let nominalFNumber: Float
}

private final class BracketCollector {
    let expectedCount: Int
    let look: Look
    let lensFNumber: Float
    let keepOriginal: Bool
    var frames: [(Data, Int, Int, Int, Float, Float, CGImagePropertyOrientation)] = []

    init(expectedCount: Int, look: Look, lensFNumber: Float, keepOriginal: Bool) {
        self.expectedCount = expectedCount
        self.look = look
        self.lensFNumber = lensFNumber
        self.keepOriginal = keepOriginal
    }
}

final class CameraManager: NSObject, ObservableObject {
    // 光学滤镜状态（默认 GR HDF）
    @Published var selectedKind: OpticalFilterKind = CameraManager.savedKind {
        didSet { UserDefaults.standard.set(selectedKind.rawValue, forKey: "opticalFilterKind") }
    }
    @Published var look: Look = Look.preset(for: CameraManager.savedKind) {
        didSet { storeLook() }
    }

    static var savedKind: OpticalFilterKind {
        let raw = UserDefaults.standard.string(forKey: "opticalFilterKind") ?? ""
        return OpticalFilterKind(rawValue: raw) ?? .ricohHDF
    }

    // 默认使用 Apple iPhone 17 Pro Max 原生 Photonic Engine + Display P3 + Adaptive HDR Gain Map 链路！
    @Published var engineMode: CaptureEngineMode = .photonicHDR { didSet { configureCaptureFormat() } }
    @Published var highRes24MP: Bool = true { didSet { configureCaptureFormat() } }
    @Published var xdrPreview: Bool = true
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

    // 相册导入模式（完整保留原图 Apple HDR Gain Map 或 RAW 线性动态范围）
    @Published var isEditingImport = false
    private var importedTexture: MTLTexture?
    private var importedIsLinear = false
    private var importedHasNativeHDR = false
    private var importedClipLevel: Float = 1.0
    private var importedGainMap: CIImage?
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

    private let stateLock = NSLock()
    private var lookShared: Look = Look.preset(for: CameraManager.savedKind)
    private var bypassShared: Bool = false
    private var activeBrackets: [Int64: BracketCollector] = [:]

    // 全程使用 Extended Linear Display P3 工作色域，100% 对齐 iPhone 17 Pro Max 原生色彩空间
    private lazy var p3LinearContext: CIContext = {
        let cs = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)!
        if let dev = renderer?.device {
            return CIContext(mtlDevice: dev, options: [.workingColorSpace: cs, .workingFormat: CIFormat.RGBAh, .cacheIntermediates: false])
        }
        return CIContext(options: [.workingColorSpace: cs, .workingFormat: CIFormat.RGBAh, .cacheIntermediates: false])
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
        DispatchQueue.main.async { self.isBypassing = hold }
        if isEditingImport { redrawImportedPreview() }
    }

    func selectFilter(_ kind: OpticalFilterKind) {
        selectedKind = kind
        var next = Look.preset(for: kind)
        next.exposure = look.exposure
        next.virtualAperture = kind.isRicoh ? next.virtualAperture : look.virtualAperture
        look = next
    }

    /// 当前激活滤镜的主滑杆绑定（供取景器下方悬浮液态玻璃条直接丝滑调节）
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
            let effF = look.virtualAperture > 0.5 ? look.virtualAperture : activeLensFNumber
            return String(format: "%.2f · f/%.1f", v, effF)
        default:
            let g = primaryIntensity
            if g < 0.05 { return "关" }
            let names = ["1/8", "1/4", "1/2", "1"]
            let idx = min(max(Int(g.rounded()) - 1, 0), 3)
            return "\(names[idx]) (\(String(format: "%.1f", g)))"
        }
    }

    // MARK: - 启动与 iPhone 17 Pro Max 广色域 P3 独立物理镜头配置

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
        // 关键：启用 Apple 原生 P3_D65 广色域色彩链路（严禁像旧版那样强制锁死 .sRGB！）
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
        let maxPixels = highRes24MP ? 25_500_000 : 12_800_000
        let dims = dev.activeFormat.supportedMaxPhotoDimensions
        let best = dims.filter { Int($0.width) * Int($0.height) <= maxPixels }
            .max { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) } ?? dims.first
        if let best {
            photoOutput.maxPhotoDimensions = best
            photoDims = best
        }
        // 开启最高画质等级，完整激活 iPhone 17 Pro Max 的 Photonic Engine + Deep Fusion + Smart HDR 5！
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

    // MARK: - 拍照调度（默认走 Apple 原生 Photonic Engine HEVC + 硬件 HDR Gain Map！）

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
            // 模式 B：硬件 4 帧曝光包围极值夜景模式
            if mode == .multiHDR, self.photoOutput.maxBracketedCapturePhotoCount >= 3 {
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

            // 模式 C：Apple ProRAW 16-bit 线性原片模式
            if mode == .proRAW, self.photoOutput.isAppleProRAWEnabled,
               let rawFmt = self.photoOutput.availableRawPhotoPixelFormatTypes.first(where: { AVCapturePhotoOutput.isAppleProRAWPixelFormat($0) }) {
                let settings = AVCapturePhotoSettings(rawPixelFormatType: rawFmt)
                if self.photoDims.width > 0 { settings.maxPhotoDimensions = self.photoDims }
                settings.photoQualityPrioritization = .quality
                self.photoOutput.capturePhoto(with: settings, delegate: self)
                return
            }

            // 模式 A（旗舰默认）：100% 原生 iPhone 17 Pro Max Photonic Engine HEIC 采集（保留 Smart HDR 5 + Deep Fusion 24MP + 原生肤色 + ISO/Apple HDR Gain Map！）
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

    // MARK: - 解码 Apple 原生 HDR Gain Map 为 Extended Linear Display P3 16-bit 纹理

    /// 完整读取 iPhone 原生 HEIC / ProRAW 的线性 Display P3 辐射场（1.0 = Apple 语义测光 SDR 白位，1.0~8.0+ = 硬件 Gain Map 真高光）
    private func decodeAppleNativeHDRData(_ data: Data, isRawDNG: Bool, renderer r: Renderer) -> (MTLTexture, Float, Bool, CIImage?, [String: Any])? {
        if isRawDNG, let raw = CIRAWFilter(imageData: data, identifierHint: nil) {
            raw.boostAmount = 1.0 // 保持 Apple 原生 ProRAW 基准影调响应，不人为压灰
            raw.extendedDynamicRangeAmount = 2.0
            if let ci = raw.outputImage, let (tex, peak) = renderLinearP3Texture(from: ci, normalizeExposure: false, renderer: r) {
                return (tex, max(peak, 2.0), true, nil, ci.properties)
            }
        }

        // 尝试用 iOS 17+ expandToHDR 直接展开 iPhone 17 Pro Max 原生 HDR Gain Map！
        let baseCI = CIImage(data: data, options: [.applyOrientationProperty: true])
        let props = Self.sanitizedProperties(baseCI?.properties ?? [:])
        let auxGain = CIImage(data: data, options: [.applyOrientationProperty: true, .auxiliaryHDRGainMap: true])

        if let hdrCI = CIImage(data: data, options: [.applyOrientationProperty: true, .expandToHDR: true]),
           let (tex, peak) = renderLinearP3Texture(from: hdrCI, normalizeExposure: false, renderer: r) {
            let hasRealHDR = (auxGain != nil) || (peak > 1.08)
            return (tex, max(peak, 1.0), hasRealHDR, auxGain, props)
        }

        if let sdrCI = baseCI,
           let (tex, peak) = renderLinearP3Texture(from: sdrCI, normalizeExposure: false, renderer: r) {
            return (tex, max(peak, 1.0), false, nil, props)
        }
        return nil
    }

    private func renderLinearP3Texture(from img: CIImage, normalizeExposure: Bool, renderer r: Renderer) -> (MTLTexture, Float)? {
        // 确保坐标原点对齐 (0, 0)
        let shifted = img.transformed(by: CGAffineTransform(translationX: -img.extent.origin.x, y: -img.extent.origin.y))
        let ext = CGRect(x: 0, y: 0, width: floor(shifted.extent.width), height: floor(shifted.extent.height))
        let w = Int(ext.width), h = Int(ext.height)
        guard w > 0, h > 0, let cs = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) else { return nil }

        let rowBytes = w * 8
        var buf = [Float16](repeating: 0, count: w * h * 4)
        buf.withUnsafeMutableBytes { p in
            if let base = p.baseAddress {
                p3LinearContext.render(shifted, toBitmap: base, rowBytes: rowBytes, bounds: ext, format: .RGBAh, colorSpace: cs)
            }
        }

        var maxV: Float = 1.0
        let step = 11
        var i = 0
        while i < w * h {
            let R = Float(buf[i * 4]), G = Float(buf[i * 4 + 1]), B = Float(buf[i * 4 + 2])
            maxV = max(maxV, max(R, max(G, B)))
            i += step
        }

        guard let tex = (buf.withUnsafeBytes { p -> MTLTexture? in
            guard let base = p.baseAddress else { return nil }
            return r.makeInputHalf(bytes: base, width: w, height: h, bytesPerRow: rowBytes)
        }) else { return nil }

        return (tex, maxV)
    }

    /// 去除已旋转图像中残留的方向标签，完整保留 {MakerApple} (HDRHeadroom)、{Exif} 镜头与曝光元数据！
    private static func sanitizedProperties(_ props: [String: Any]) -> [String: Any] {
        var out = props
        out[kCGImagePropertyOrientation as String] = 1
        if var tiff = out[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
            tiff[kCGImagePropertyTIFFOrientation as String] = 1
            out[kCGImagePropertyTIFFDictionary as String] = tiff
        }
        return out
    }

    /// 对 Apple 原生 HDR Gain Map 同步施加光学滤镜散射模糊，确保系统相册点亮 XDR 时高光核心与柔光晕圈空间完全吻合！
    private static func diffuseGainMap(_ gainMap: CIImage, look: Look, lensFNumber: Float) -> CIImage {
        let shortSide = Float(min(gainMap.extent.width, gainMap.extent.height))
        let built = look.build(shortSide: shortSide, clipLevel: 1.0, linearInput: true,
                               lensFNumber: lensFNumber, useNeuralHighlight: false,
                               edrHeadroom: 1.0, linearOutput: true, bypass: false)
        let fTot = CGFloat(built.params.fTotal)
        guard fTot > 0.005, !built.lobes.isEmpty else { return gainMap }

        let origProps = gainMap.properties
        let ext = gainMap.extent
        let clamped = gainMap.clampedToExtent()

        var acc = gainMap.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: 1 - fTot, y: 0, z: 0, w: 0),
            "inputGVector": CIVector(x: 0, y: 1 - fTot, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: 1 - fTot, w: 0),
        ])

        for lobe in built.lobes.prefix(3) {
            let w = CGFloat(0.22897 * lobe.rgb.x + 0.69174 * lobe.rgb.y + 0.07929 * lobe.rgb.z)
            guard w > 0.002 else { continue }
            let blurred = clamped.applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: CGFloat(lobe.sigmaPx)])
                .cropped(to: ext)
                .applyingFilter("CIColorMatrix", parameters: [
                    "inputRVector": CIVector(x: w, y: 0, z: 0, w: 0),
                    "inputGVector": CIVector(x: 0, y: w, z: 0, w: 0),
                    "inputBVector": CIVector(x: 0, y: 0, z: w, w: 0),
                ])
            acc = blurred.applyingFilter("CIAdditionCompositing", parameters: [kCIInputBackgroundImageKey: acc])
        }
        return acc.cropped(to: ext).settingProperties(origProps)
    }

    /// 导出 Display P3 原生 Adaptive HDR HEIC（内嵌光学散射后的 HDR Gain Map + 原始 Apple 元数据，系统相册完美点亮 XDR！）
    private func encodeAppleNativeHDRHEIC(hdrCI: CIImage, gainMap: CIImage?, properties: [String: Any],
                                          look: Look, lensFNumber: Float, orientation: CGImagePropertyOrientation = .up) -> Data? {
        let oriented = orientation == .up ? hdrCI : hdrCI.oriented(orientation)
        let withProps = properties.isEmpty ? oriented : oriented.settingProperties(properties)
        let p3Space = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let qualityKey = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)

        // 路径 A：持有 Apple 原生 Gain Map 与 {MakerApple} 元数据 → 输出原汁原味 Display P3 + 同步散射 HDR Gain Map！
        if let gm = gainMap {
            let diffusedGM = Self.diffuseGainMap(gm, look: look, lensFNumber: lensFNumber)
            let opts: [CIImageRepresentationOption: Any] = [
                qualityKey: 0.95,
                .hdrGainMapImage: diffusedGM
            ]
            if let d10 = try? p3LinearContext.heif10Representation(of: withProps, colorSpace: p3Space, options: opts) {
                return d10
            }
            if let d8 = p3LinearContext.heifRepresentation(of: withProps, format: .RGBA8, colorSpace: p3Space, options: opts) {
                return d8
            }
        }

        // 路径 B：多帧包围 HDR+ / ProRAW → 优先 10-bit HLG / Display P3 HEIF10 承载广色域与 10-bit 无断层柔光渐变
        let basicOpts: [CIImageRepresentationOption: Any] = [qualityKey: 0.95]
        if let d10 = try? p3LinearContext.heif10Representation(of: withProps, colorSpace: p3Space, options: basicOpts) {
            return d10
        }
        return p3LinearContext.heifRepresentation(of: withProps, format: .RGBA8, colorSpace: p3Space, options: basicOpts)
    }

    // MARK: - 相册照片 / ProRAW 导入

    func loadImportedPhotoData(_ data: Data, isRawDNG: Bool) {
        guard let r = renderer else { return }
        busy = true
        photoQueue.async {
            guard let (tex, peak, hasHDR, gm, props) = self.decodeAppleNativeHDRData(data, isRawDNG: isRawDNG, renderer: r) else {
                self.finish("图像解码失败")
                return
            }
            self.importedTexture = tex
            self.importedIsLinear = true
            self.importedHasNativeHDR = hasHDR
            self.importedClipLevel = peak
            self.importedGainMap = gm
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
        let (lk, bp) = currentState()
        let screenHeadroom = Float(UIScreen.main.currentEDRHeadroom)
        let edr: Float = xdrPreview ? min(max(screenHeadroom, 2.2), 6.0) : 1.0
        let fnum = activeLensFNumber
        let clip = importedClipLevel
        let needNeural = !importedHasNativeHDR
        videoQueue.async {
            r.renderTextureToLayer(input: tex, linearInput: true, clipLevel: clip,
                                   useNeuralHighlight: needNeural, look: lk, lensFNumber: fnum,
                                   bypass: bp, edrHeadroom: edr, layer: layer)
        }
    }

    func exitImportMode() {
        isEditingImport = false
        importedTexture = nil
        importedGainMap = nil
        importedProperties = [:]
    }

    private func saveImportedEdit() {
        guard let tex = importedTexture, let r = renderer else { return }
        busy = true
        let (lk, _) = currentState()
        let fnum = activeLensFNumber
        let clip = importedClipLevel
        let needNeural = !importedHasNativeHDR
        let gm = importedGainMap
        let props = importedProperties
        photoQueue.async {
            if let hdrCI = r.processPhotoExtendedP3(input: tex, look: lk, linearInput: true,
                                                    clipLevel: clip, lensFNumber: fnum,
                                                    useNeuralHighlight: needNeural, edrHeadroom: max(clip, 6.0)),
               let d = self.encodeAppleNativeHDRHEIC(hdrCI: hdrCI, gainMap: gm, properties: props, look: lk, lensFNumber: fnum) {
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

// MARK: - 60fps 广色域 P3 + XDR 实时取景回调

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard !isEditingImport else { return }
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer),
              let layer = metalLayer,
              let r = renderer else { return }
        let (lk, bp) = currentState()
        let edr: Float = xdrPreview ? 2.4 : 1.0
        r.renderPreview(pixelBuffer: pb, look: lk, lensFNumber: activeLensFNumber, bypass: bp, edrHeadroom: edr, layer: layer)
    }
}

// MARK: - 照片采集完成回调

extension CameraManager: AVCapturePhotoCaptureDelegate {
    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        let uid = photo.resolvedSettings.uniqueID

        // 检查是否属于包围曝光多帧 HDR+ 模式
        stateLock.lock()
        let collector = activeBrackets[uid]
        stateLock.unlock()

        if let collector {
            if error == nil {
                let rawOrient = (photo.metadata[kCGImagePropertyOrientation as String] as? NSNumber)?.uint32Value ?? 6
                let orientation = CGImagePropertyOrientation(rawValue: rawOrient) ?? .right
                let seqIdx = max(0, photo.sequenceCount - 1)
                let defaultOffsets: [Float] = [0.0, -1.8, -3.8, 0.8]
                let nominalBias = seqIdx < defaultOffsets.count ? defaultOffsets[seqIdx] : 0.0
                let physExp = Self.extractPhysicalExposure(metadata: photo.metadata, fallbackBias: nominalBias)
                if let bg = Self.extractBGRA(from: photo) {
                    collector.frames.append((bg.0, bg.1, bg.2, bg.3, physExp, nominalBias, orientation))
                }
            }
            if photo.sequenceCount == collector.expectedCount {
                stateLock.lock()
                activeBrackets.removeValue(forKey: uid)
                stateLock.unlock()
                guard let r = renderer, !collector.frames.isEmpty else {
                    finish("多帧采集失败"); return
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

        // ---- 旗舰默认：Apple iPhone 17 Pro Max 原生 Photonic Engine HEIC / ProRAW 链路 ----
        if error != nil { finish("拍摄失败"); return }
        guard let r = renderer, let fileData = photo.fileDataRepresentation() else {
            finish("读取原片失败"); return
        }
        let (look, _) = currentState()
        let keepOriginal = saveOriginal
        let fnum = activeLensFNumber
        let isRaw = photo.isRawPhoto

        // 若选的是「原生」无滤镜且无需额外调曝光，直接落盘 100% Apple 原生 HEIC/DNG 二进制字节流，零重编码损耗！
        if selectedKind == .native && abs(look.exposure) < 0.005 && !isRaw {
            save([fileData])
            return
        }

        photoQueue.async {
            guard let (tex, peak, hasHDR, gm, props) = self.decodeAppleNativeHDRData(fileData, isRawDNG: isRaw, renderer: r),
                  let hdrCI = r.processPhotoExtendedP3(input: tex, look: look, linearInput: true,
                                                       clipLevel: peak, lensFNumber: fnum,
                                                       useNeuralHighlight: !hasHDR, edrHeadroom: max(peak, 6.0)),
                  let encoded = self.encodeAppleNativeHDRHEIC(hdrCI: hdrCI, gainMap: gm, properties: props,
                                                              look: look, lensFNumber: fnum) else {
                self.finish("光学渲染失败")
                return
            }
            var outputs: [Data] = [encoded]
            if keepOriginal {
                outputs.append(fileData) // 原图直接无损保存 Apple 原生 Photonic HEIC 或 DNG！
            }
            self.save(outputs)
        }
    }

    private func processHDRPlusBurst(frames: [(Data, Int, Int, Int, Float, Float, CGImagePropertyOrientation)],
                                     look: Look, lensFNumber: Float, keepOriginal: Bool, renderer r: Renderer) {
        var bracketInputs: [HDRBracketFrame] = []
        var refData: (Data, Int, Int, Int, CGImagePropertyOrientation)?

        for (idx, item) in frames.enumerated() {
            let (data, w, h, bpr, expVal, bias, orient) = item
            if idx == 0 || abs(bias) < 0.05 { refData = (data, w, h, bpr, orient) }
            let tex: MTLTexture? = data.withUnsafeBytes { buf in
                guard let base = buf.baseAddress else { return nil }
                return r.makeInputBGRA(bytes: base, width: w, height: h, bytesPerRow: bpr)
            }
            if let tex {
                bracketInputs.append(HDRBracketFrame(texture: tex, isLinear: false, exposureValue: expVal, evBias: bias))
            }
        }

        let orient = refData?.4 ?? frames[0].6
        guard let (mergedHDRTex, maxHeadroom) = r.hdrMerger.mergeBurst(queue: r.queue, frames: bracketInputs),
              let hdrCI = r.processPhotoExtendedP3(input: mergedHDRTex, look: look, linearInput: true,
                                                   clipLevel: maxHeadroom, lensFNumber: lensFNumber,
                                                   useNeuralHighlight: false, edrHeadroom: max(maxHeadroom, 8.0)),
              let encoded = encodeAppleNativeHDRHEIC(hdrCI: hdrCI, gainMap: nil, properties: [:],
                                                     look: look, lensFNumber: lensFNumber, orientation: orient) else {
            finish("HDR+ 合成失败"); return
        }

        var outputs: [Data] = [encoded]
        if keepOriginal, let ref = refData,
           let origCG = Self.cgImage(fromBGRA: ref.0, ref.1, ref.2, ref.3),
           let origD = encodeAppleNativeHDRHEIC(hdrCI: CIImage(cgImage: origCG), gainMap: nil, properties: [:],
                                                look: Look(), lensFNumber: lensFNumber, orientation: ref.4) {
            outputs.append(origD)
        }
        save(outputs)
    }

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

    static func bgraData(from cg: CGImage) -> (Data, Int, Int, Int)? {
        let w = cg.width, h = cg.height, bpr = w * 4
        var data = Data(count: bpr * h)
        let p3 = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let ok: Bool = data.withUnsafeMutableBytes { buf in
            guard let base = buf.baseAddress,
                  let ctx = CGContext(data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: bpr, space: p3,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
            else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? (data, w, h, bpr) : nil
    }

    static func cgImage(fromBGRA data: Data, _ w: Int, _ h: Int, _ bpr: Int) -> CGImage? {
        let p3 = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpace(name: CGColorSpace.sRGB)!
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: bpr, space: p3,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
