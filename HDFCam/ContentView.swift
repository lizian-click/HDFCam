import SwiftUI
import PhotosUI

// MARK: - 液态暗色毛玻璃光影材质系统（复刻高阶高斯模糊 + 顶部掠射镜面高光描边 + 深邃曜石影调）

private enum GlassTheme {
    static let canvas       = Color(red: 0.031, green: 0.033, blue: 0.041) // #08080A 深曜石黑底
    static let glassFill    = Color(red: 0.092, green: 0.096, blue: 0.114).opacity(0.64)
    static let sheetFill    = Color(red: 0.068, green: 0.072, blue: 0.086).opacity(0.84)
    static let innerPill    = Color.white.opacity(0.13)
    static let textPrimary  = Color(red: 0.955, green: 0.960, blue: 0.972)
    static let textMuted    = Color(red: 0.545, green: 0.558, blue: 0.598)
    static let amberDot     = Color(red: 0.950, green: 0.665, blue: 0.220) // 克制的微琥珀指示点

    static let rimGradient = LinearGradient(
        stops: [
            .init(color: .white.opacity(0.30), location: 0.00),
            .init(color: .white.opacity(0.11), location: 0.36),
            .init(color: .white.opacity(0.03), location: 0.72),
            .init(color: .white.opacity(0.13), location: 1.00)
        ],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )

    static let topSheen = LinearGradient(
        colors: [.white.opacity(0.10), .white.opacity(0.02), .clear],
        startPoint: .top,
        endPoint: .bottom
    )
}

private struct LiquidGlassCapsuleModifier: ViewModifier {
    var cornerRadius: CGFloat? = nil

    func body(content: Content) -> some View {
        if let r = cornerRadius {
            let shape = RoundedRectangle(cornerRadius: r, style: .continuous)
            content
                .background {
                    ZStack {
                        shape.fill(.ultraThinMaterial)
                        shape.fill(GlassTheme.glassFill)
                        shape.fill(GlassTheme.topSheen)
                    }
                }
                .overlay(shape.strokeBorder(GlassTheme.rimGradient, lineWidth: 0.9))
                .shadow(color: .black.opacity(0.55), radius: 18, x: 0, y: 8)
        } else {
            let shape = Capsule(style: .continuous)
            content
                .background {
                    ZStack {
                        shape.fill(.ultraThinMaterial)
                        shape.fill(GlassTheme.glassFill)
                        shape.fill(GlassTheme.topSheen)
                    }
                }
                .overlay(shape.strokeBorder(GlassTheme.rimGradient, lineWidth: 0.9))
                .shadow(color: .black.opacity(0.55), radius: 18, x: 0, y: 8)
        }
    }
}

private struct LiquidGlassCircleModifier: ViewModifier {
    func body(content: Content) -> some View {
        content
            .background {
                ZStack {
                    Circle().fill(.ultraThinMaterial)
                    Circle().fill(GlassTheme.glassFill)
                    Circle().fill(GlassTheme.topSheen)
                }
            }
            .overlay(Circle().strokeBorder(GlassTheme.rimGradient, lineWidth: 0.9))
            .shadow(color: .black.opacity(0.55), radius: 16, x: 0, y: 7)
    }
}

// MARK: - 主相机视图

struct ContentView: View {
    @StateObject private var camera = CameraManager()
    @State private var showOpticalBench = false
    @State private var flash = false
    @State private var shutterPressed = false
    @State private var focusPoint: CGPoint? = nil
    @State private var pickerItem: PhotosPickerItem? = nil

    var body: some View {
        ZStack {
            GlassTheme.canvas.ignoresSafeArea()

            // 背景环境柔光晕染层：让顶栏与底栏的高斯毛玻璃透出深邃细腻的环境光影层次
            GeometryReader { geo in
                ZStack {
                    Circle()
                        .fill(Color.white.opacity(0.035))
                        .frame(width: geo.size.width * 0.9)
                        .blur(radius: 75)
                        .offset(x: -geo.size.width * 0.2, y: -geo.size.height * 0.32)
                    Circle()
                        .fill(Color(red: 0.65, green: 0.72, blue: 0.88).opacity(0.03))
                        .frame(width: geo.size.width * 0.85)
                        .blur(radius: 85)
                        .offset(x: geo.size.width * 0.22, y: geo.size.height * 0.36)
                }
            }
            .ignoresSafeArea()
            .allowsHitTesting(false)

            VStack(spacing: 10) {
                topFloatingBar
                    .padding(.horizontal, 16)
                    .padding(.top, 6)

                viewfinderStage
                    .padding(.horizontal, 10)

                filterPillDock

                floatingSculptedSliderBar
                    .padding(.horizontal, 16)

                bottomShutterDock
                    .padding(.horizontal, 26)
                    .padding(.bottom, 18)
                    .padding(.top, 2)
            }

            if showOpticalBench {
                Color.black.opacity(0.38)
                    .ignoresSafeArea()
                    .transition(.opacity)
                    .onTapGesture {
                        withAnimation(.spring(response: 0.32, dampingFraction: 0.86)) {
                            showOpticalBench = false
                        }
                    }

                VStack {
                    Spacer()
                    OpticalBenchSheet(camera: camera) {
                        withAnimation(.spring(response: 0.32, dampingFraction: 0.86)) {
                            showOpticalBench = false
                        }
                    }
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
                .ignoresSafeArea(edges: .bottom)
            }
        }
        .preferredColorScheme(.dark)
        .statusBarHidden(true)
        .onAppear { camera.start() }
        .onChange(of: pickerItem) { _, newItem in
            guard let item = newItem else { return }
            let isRaw = item.supportedContentTypes.contains {
                $0.identifier.lowercased().contains("raw") || $0.identifier.lowercased().contains("dng")
            }
            item.loadTransferable(type: Data.self) { result in
                DispatchQueue.main.async {
                    self.pickerItem = nil
                    if case .success(let data?) = result {
                        camera.loadImportedPhotoData(data, isRawDNG: isRaw)
                    }
                }
            }
        }
    }

    // MARK: - 1. 顶栏悬浮毛玻璃胶囊（左圆钮 + 光学铭牌 + 右组合状态胶囊）

    private var effectiveApertureText: String {
        let f = camera.look.virtualAperture > 0.5 ? camera.look.virtualAperture : camera.activeLensFNumber
        return String(format: "f/%.1f", f)
    }

    private var topFloatingBar: some View {
        HStack(spacing: 10) {
            if camera.isEditingImport {
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    camera.exitImportMode()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(GlassTheme.textPrimary)
                        .frame(width: 40, height: 40)
                        .modifier(LiquidGlassCircleModifier())
                }
            } else {
                PhotosPicker(selection: $pickerItem, matching: .images) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(GlassTheme.textPrimary)
                        .frame(width: 40, height: 40)
                        .modifier(LiquidGlassCircleModifier())
                }
            }

            Spacer(minLength: 4)

            VStack(spacing: 1) {
                Text(camera.selectedKind.rawValue)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(GlassTheme.textPrimary)
                Text(camera.selectedKind.brandSubtitle)
                    .font(.system(size: 9.5, weight: .medium))
                    .tracking(0.4)
                    .foregroundStyle(GlassTheme.textMuted)
            }

            Spacer(minLength: 4)

            // 右侧三联液态毛玻璃胶囊（复刻参考图右上角胶囊结构与微琥珀圆点）
            HStack(spacing: 0) {
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    let all = CaptureEngineMode.allCases
                    if let idx = all.firstIndex(of: camera.engineMode) {
                        var next = all[(idx + 1) % all.count]
                        if next == .proRAW && !camera.rawSupported {
                            next = .photonicHDR
                        }
                        camera.engineMode = next
                    }
                } label: {
                    HStack(spacing: 4) {
                        Circle()
                            .fill(GlassTheme.amberDot)
                            .frame(width: 5, height: 5)
                        Text(camera.engineMode == .photonicHDR ? "HDR" :
                             (camera.engineMode == .multiHDR ? "HDR+" : "RAW"))
                            .font(.system(size: 11, weight: .semibold, design: .rounded))
                            .foregroundStyle(GlassTheme.textPrimary)
                    }
                    .padding(.leading, 12)
                    .padding(.trailing, 9)
                    .frame(height: 38)
                }

                Rectangle()
                    .fill(Color.white.opacity(0.08))
                    .frame(width: 0.8, height: 14)

                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    camera.highRes24MP.toggle()
                } label: {
                    Text(camera.highRes24MP ? "24M" : "12M")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(camera.highRes24MP ? GlassTheme.textPrimary : GlassTheme.textMuted)
                        .padding(.horizontal, 8)
                        .frame(height: 38)
                }

                Rectangle()
                    .fill(Color.white.opacity(0.08))
                    .frame(width: 0.8, height: 14)

                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    withAnimation(.spring(response: 0.32, dampingFraction: 0.86)) {
                        showOpticalBench = true
                    }
                } label: {
                    Text(effectiveApertureText)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(camera.look.virtualAperture > 0.5 ? GlassTheme.textPrimary : GlassTheme.textMuted)
                        .padding(.leading, 8)
                        .padding(.trailing, 12)
                        .frame(height: 38)
                }
            }
            .modifier(LiquidGlassCapsuleModifier())
        }
    }

    // MARK: - 2. 广色域 XDR 光学取景窗（内嵌高光微描边 + 渐进高斯边缘羽化 + 悬浮物理焦段胶囊）

    private var viewfinderStage: some View {
        let frameShape = RoundedRectangle(cornerRadius: 26, style: .continuous)
        return ZStack {
            GeometryReader { geo in
                ZStack {
                    CameraPreview(camera: camera) { normPt in
                        UIImpactFeedbackGenerator(style: .light).impactOccurred()
                        let px = normPt.x * geo.size.width
                        let py = normPt.y * geo.size.height
                        withAnimation(.spring(response: 0.24, dampingFraction: 0.75)) {
                            focusPoint = CGPoint(x: px, y: py)
                        }
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) {
                            withAnimation(.easeOut(duration: 0.25)) { focusPoint = nil }
                        }
                    }

                    // 顶部与底部极轻微渐进暗角过渡，衬托悬浮玻璃质感，绝不遮挡画面主体
                    VStack {
                        LinearGradient(colors: [.black.opacity(0.24), .clear], startPoint: .top, endPoint: .bottom)
                            .frame(height: 36)
                        Spacer()
                        LinearGradient(colors: [.clear, .black.opacity(0.32)], startPoint: .top, endPoint: .bottom)
                            .frame(height: 58)
                    }
                    .allowsHitTesting(false)

                    if let fp = focusPoint {
                        FocusReticleView()
                            .position(fp)
                            .allowsHitTesting(false)
                    }
                }
            }
            .clipShape(frameShape)
            .overlay(
                frameShape.strokeBorder(
                    LinearGradient(
                        colors: [.white.opacity(0.18), .white.opacity(0.05), .white.opacity(0.08)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 0.8
                )
            )
            .shadow(color: .black.opacity(0.65), radius: 22, x: 0, y: 10)

            if flash {
                frameShape.fill(Color.black.opacity(0.55)).allowsHitTesting(false)
            }

            // 长按原图直通提示胶囊
            if camera.isBypassing {
                VStack {
                    Text("原生无滤镜直通")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(GlassTheme.textPrimary)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .modifier(LiquidGlassCapsuleModifier())
                        .padding(.top, 14)
                    Spacer()
                }
                .allowsHitTesting(false)
            }

            if let t = camera.toast {
                Text(t)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(GlassTheme.textPrimary)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 9)
                    .modifier(LiquidGlassCapsuleModifier())
                    .transition(.opacity)
            }

            if !camera.authorized && !camera.isEditingImport {
                Text("请在 设置 → 柔光机 中开启相机权限")
                    .font(.footnote)
                    .foregroundStyle(GlassTheme.textMuted)
                    .padding(16)
                    .modifier(LiquidGlassCapsuleModifier(cornerRadius: 16))
            }

            // 取景框内底部悬浮物理镜头切换胶囊（胶囊套胶囊结构）
            VStack {
                Spacer()
                if camera.isEditingImport {
                    Text("长按画面对比原图 · 点快门保存 P3 HDR")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(GlassTheme.textMuted)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .modifier(LiquidGlassCapsuleModifier())
                        .padding(.bottom, 12)
                } else if !camera.lensOptions.isEmpty {
                    HStack(spacing: 4) {
                        ForEach(camera.lensOptions) { opt in
                            let active = camera.zoomLabel == opt.id
                            Button {
                                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                                withAnimation(.spring(response: 0.26, dampingFraction: 0.82)) {
                                    camera.selectLens(opt)
                                }
                            } label: {
                                Text(active ? "\(opt.id)×" : opt.id)
                                    .font(.system(size: 11.5, weight: active ? .semibold : .medium, design: .rounded))
                                    .foregroundStyle(active ? GlassTheme.textPrimary : GlassTheme.textMuted)
                                    .frame(minWidth: 34, minHeight: 28)
                                    .padding(.horizontal, active ? 4 : 0)
                                    .background {
                                        if active {
                                            Capsule(style: .continuous)
                                                .fill(GlassTheme.innerPill)
                                                .overlay(
                                                    Capsule(style: .continuous)
                                                        .strokeBorder(Color.white.opacity(0.20), lineWidth: 0.6)
                                                )
                                        }
                                    }
                            }
                        }
                    }
                    .padding(4)
                    .modifier(LiquidGlassCapsuleModifier())
                    .padding(.bottom, 12)
                }
            }
        }
    }

    // MARK: - 3. 纯理光 & 天芬光学滤镜胶囊舱（胶囊套胶囊流体高亮，复刻参考图底部导航舱）

    private var filterPillDock: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 4) {
                ForEach(OpticalFilterKind.allCases) { kind in
                    let active = camera.selectedKind == kind
                    Button {
                        UIImpactFeedbackGenerator(style: .light).impactOccurred()
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.84)) {
                            camera.selectFilter(kind)
                        }
                    } label: {
                        HStack(spacing: 5) {
                            if active && kind != .native {
                                Circle()
                                    .fill(GlassTheme.amberDot)
                                    .frame(width: 4.5, height: 4.5)
                            }
                            Text(kind.rawValue)
                                .font(.system(size: 12.5, weight: active ? .semibold : .regular))
                                .foregroundStyle(active ? GlassTheme.textPrimary : GlassTheme.textMuted)
                        }
                        .padding(.horizontal, 13)
                        .padding(.vertical, 8)
                        .background {
                            if active {
                                Capsule(style: .continuous)
                                    .fill(GlassTheme.innerPill)
                                    .overlay(
                                        Capsule(style: .continuous)
                                            .strokeBorder(Color.white.opacity(0.20), lineWidth: 0.6)
                                    )
                            }
                        }
                    }
                }
            }
            .padding(4)
            .modifier(LiquidGlassCapsuleModifier())
            .padding(.horizontal, 16)
        }
    }

    // MARK: - 4. 悬浮液态毛玻璃精密调参胶囊（复刻参考图底部带右侧纯白圆钮的悬浮输入舱）

    private var floatingSculptedSliderBar: some View {
        HStack(spacing: 12) {
            if camera.selectedKind == .native {
                // 原片模式下直接控制硬件 EV 曝光补偿
                Image(systemName: "plusminus.circle")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(GlassTheme.textMuted)
                    .frame(width: 24)

                GlassTrackSlider(value: $camera.ev, range: -2.0...2.0)

                Text(String(format: "%+.1f EV", camera.ev))
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(GlassTheme.textMuted)
                    .frame(width: 58, alignment: .trailing)
            } else {
                // 滤镜模式下直接丝滑调节当前理光 / 天芬滤镜档位
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    camera.selectFilter(camera.selectedKind)
                } label: {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(GlassTheme.textMuted)
                        .frame(width: 26, height: 26)
                        .background(Circle().fill(Color.white.opacity(0.07)))
                }

                GlassTrackSlider(
                    value: Binding(
                        get: { camera.primaryIntensity },
                        set: { camera.primaryIntensity = $0 }
                    ),
                    range: camera.primaryRange
                )

                Text(camera.primaryDisplayValue)
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(GlassTheme.textPrimary.opacity(0.88))
                    .frame(minWidth: 74, alignment: .trailing)
            }

            // 右侧高对比纯白圆钮（复刻参考图输入舱最右侧纯白高光圆钮，点按打开完整光学叠装台）
            Button {
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                withAnimation(.spring(response: 0.32, dampingFraction: 0.86)) {
                    showOpticalBench = true
                }
            } label: {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: 14, weight: .bold))
                    .foregroundStyle(Color.black)
                    .frame(width: 34, height: 34)
                    .background(
                        Circle()
                            .fill(GlassTheme.textPrimary)
                            .shadow(color: .white.opacity(0.18), radius: 6, x: 0, y: 0)
                    )
            }
        }
        .padding(.leading, 12)
        .padding(.trailing, 7)
        .frame(height: 48)
        .modifier(LiquidGlassCapsuleModifier())
    }

    // MARK: - 5. 底部快门控制舱

    private var bottomShutterDock: some View {
        HStack {
            // 左：存原图开关（带克制的微琥珀指示点）
            Button {
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                camera.saveOriginal.toggle()
            } label: {
                ZStack(alignment: .topTrailing) {
                    Image(systemName: camera.saveOriginal ? "square.on.square.fill" : "square.on.square")
                        .font(.system(size: 17, weight: .medium))
                        .foregroundStyle(camera.saveOriginal ? GlassTheme.textPrimary : GlassTheme.textMuted)
                        .frame(width: 46, height: 46)
                        .modifier(LiquidGlassCircleModifier())

                    if camera.saveOriginal {
                        Circle()
                            .fill(GlassTheme.amberDot)
                            .frame(width: 6, height: 6)
                            .offset(x: -4, y: 4)
                    }
                }
            }

            Spacer()

            // 中：双层液态毛玻璃包裹珍珠白雕塑感快门
            Button {
                UIImpactFeedbackGenerator(style: .medium).impactOccurred()
                withAnimation(.spring(response: 0.16, dampingFraction: 0.65)) { shutterPressed = true }
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.14) {
                    withAnimation(.spring(response: 0.24, dampingFraction: 0.75)) { shutterPressed = false }
                }
                if !camera.isEditingImport {
                    flash = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.10) { flash = false }
                }
                camera.capture()
            } label: {
                ZStack {
                    Circle()
                        .frame(width: 76, height: 76)
                        .modifier(LiquidGlassCircleModifier())

                    Circle()
                        .fill(
                            LinearGradient(
                                colors: camera.busy
                                    ? [Color.white.opacity(0.45), Color.white.opacity(0.30)]
                                    : [Color.white, Color(red: 0.88, green: 0.89, blue: 0.92)],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                        )
                        .frame(width: 58, height: 58)
                        .scaleEffect(shutterPressed ? 0.90 : 1.0)
                        .shadow(color: .white.opacity(0.16), radius: 8, x: 0, y: 2)

                    if camera.isEditingImport {
                        Image(systemName: "arrow.down.to.line")
                            .font(.system(size: 18, weight: .bold))
                            .foregroundStyle(Color.black)
                    }
                }
            }
            .disabled(camera.busy)

            Spacer()

            // 右：XDR 广色域高动态实时取景开关
            Button {
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                camera.xdrPreview.toggle()
            } label: {
                ZStack(alignment: .topTrailing) {
                    Image(systemName: camera.xdrPreview ? "sun.max.fill" : "sun.min")
                        .font(.system(size: 17, weight: .medium))
                        .foregroundStyle(camera.xdrPreview ? GlassTheme.textPrimary : GlassTheme.textMuted)
                        .frame(width: 46, height: 46)
                        .modifier(LiquidGlassCircleModifier())

                    if camera.xdrPreview {
                        Circle()
                            .fill(GlassTheme.amberDot)
                            .frame(width: 6, height: 6)
                            .offset(x: -4, y: 4)
                    }
                }
            }
        }
    }
}

// MARK: - 定制极简毛玻璃轨道滑杆

private struct GlassTrackSlider: View {
    @Binding var value: Float
    let range: ClosedRange<Float>

    var body: some View {
        GeometryReader { geo in
            let w = max(geo.size.width, 1)
            let span = max(range.upperBound - range.lowerBound, 1e-5)
            let norm = CGFloat(min(max((value - range.lowerBound) / span, 0), 1))
            let thumbX = norm * w

            ZStack(alignment: .leading) {
                Capsule()
                    .fill(Color.white.opacity(0.10))
                    .frame(height: 4)

                Capsule()
                    .fill(
                        LinearGradient(
                            colors: [Color.white.opacity(0.45), GlassTheme.textPrimary],
                            startPoint: .leading,
                            endPoint: .trailing
                        )
                    )
                    .frame(width: max(thumbX, 4), height: 4)

                Circle()
                    .fill(GlassTheme.textPrimary)
                    .frame(width: 16, height: 16)
                    .shadow(color: .black.opacity(0.45), radius: 4, x: 0, y: 2)
                    .offset(x: min(max(thumbX - 8, 0), max(w - 16, 0)))
            }
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { g in
                        let t = Float(min(max(g.location.x / w, 0), 1))
                        value = range.lowerBound + t * span
                    }
            )
        }
        .frame(height: 28)
    }
}

// MARK: - 极简半透玻璃对焦框

private struct FocusReticleView: View {
    var body: some View {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
            .strokeBorder(Color.white.opacity(0.82), lineWidth: 1.2)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(Color.white.opacity(0.05))
            )
            .frame(width: 62, height: 62)
    }
}

// MARK: - 纯理光 & 天芬光学滤镜叠装台抽屉（剔除一切胶片与偏色杂项）

private struct OpticalBenchSheet: View {
    @ObservedObject var camera: CameraManager
    var close: () -> Void

    var body: some View {
        let sheetShape = UnevenRoundedRectangle(
            topLeadingRadius: 28,
            bottomLeadingRadius: 0,
            bottomTrailingRadius: 0,
            topTrailingRadius: 28,
            style: .continuous
        )

        VStack(spacing: 0) {
            Capsule()
                .fill(Color.white.opacity(0.22))
                .frame(width: 38, height: 4)
                .padding(.top, 10)

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("光学滤镜叠装台")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(GlassTheme.textPrimary)
                    Text("Apple Photonic P3 HDR · 理光 & 天芬标定阵列")
                        .font(.system(size: 11, weight: .regular))
                        .foregroundStyle(GlassTheme.textMuted)
                }
                Spacer()
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    camera.selectFilter(camera.selectedKind)
                    camera.ev = 0
                } label: {
                    Text("重置")
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(GlassTheme.textMuted)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(Capsule().fill(Color.white.opacity(0.08)))
                }

                Button(action: close) {
                    Image(systemName: "checkmark")
                        .font(.system(size: 13, weight: .bold))
                        .foregroundStyle(Color.black)
                        .frame(width: 30, height: 30)
                        .background(Circle().fill(GlassTheme.textPrimary))
                }
                .padding(.leading, 8)
            }
            .padding(.horizontal, 20)
            .padding(.top, 12)
            .padding(.bottom, 10)

            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 14) {
                    // 1. Apple 原生采集链路与曝光
                    benchGroup(title: "APPLE 17 PRO MAX 原生链路") {
                        HStack(spacing: 6) {
                            ForEach(CaptureEngineMode.allCases) { mode in
                                if mode != .proRAW || camera.rawSupported {
                                    let active = camera.engineMode == mode
                                    Button {
                                        UIImpactFeedbackGenerator(style: .light).impactOccurred()
                                        camera.engineMode = mode
                                    } label: {
                                        Text(mode.rawValue)
                                            .font(.system(size: 12, weight: active ? .semibold : .regular))
                                            .foregroundStyle(active ? GlassTheme.textPrimary : GlassTheme.textMuted)
                                            .frame(maxWidth: .infinity)
                                            .padding(.vertical, 8)
                                            .background {
                                                if active {
                                                    Capsule()
                                                        .fill(GlassTheme.innerPill)
                                                        .overlay(Capsule().strokeBorder(Color.white.opacity(0.20), lineWidth: 0.6))
                                                }
                                            }
                                    }
                                }
                            }
                        }
                        .padding(4)
                        .background(Capsule().fill(Color.black.opacity(0.32)))

                        benchSlider("硬件曝光补偿", $camera.ev, -2.0...2.0) {
                            String(format: "%+.1f EV", $0)
                        }
                        benchSlider("线性亮度微调", $camera.look.exposure, -1.2...1.2) {
                            String(format: "%+.2f 档", $0)
                        }
                    }

                    // 2. 理光 RICOH GR IV HDF 三维光阑组
                    benchGroup(title: "RICOH 理光内置光学组") {
                        benchSlider("GR IV HDF 强度", $camera.look.hdf, 0...1.35) {
                            $0 < 0.02 ? "关" : String(format: "%.2f", $0)
                        }
                        benchSlider("3D 光瞳等效光圈", $camera.look.virtualAperture, 0...11.0) {
                            $0 < 1.2 ? String(format: "跟随镜头 f/%.2f", camera.activeLensFNumber) : String(format: "f/%.1f", $0)
                        }
                        benchSlider("HDF 远场大气宽晕", $camera.look.hdfWide, 0...1.0) {
                            $0 < 0.02 ? "标准窄日冕" : String(format: "+%.2f", $0)
                        }
                    }

                    // 3. 天芬 TIFFEN 镜前电影柔光镜组（支持自由叠片组合）
                    benchGroup(title: "TIFFEN 天芬电影滤镜组（支持混叠）") {
                        benchSlider("黑丝绒 Black Satin", $camera.look.blackSatin, 0...4.0) { tiffenGrade($0) }
                        benchSlider("珠光 Pearlescent", $camera.look.pearl, 0...4.0) { tiffenGrade($0) }
                        benchSlider("微光 Glimmerglass", $camera.look.glimmer, 0...4.0) { tiffenGrade($0) }
                        benchSlider("黑柔 Black Pro-Mist", $camera.look.bpm, 0...4.0) { tiffenGrade($0) }
                        benchSlider("柔缎 Pure Satin", $camera.look.satin, 0...4.0) { tiffenGrade($0) }
                    }
                }
                .padding(.horizontal, 18)
                .padding(.bottom, 38)
            }
        }
        .frame(maxHeight: UIScreen.main.bounds.height * 0.62)
        .background {
            ZStack {
                sheetShape.fill(.ultraThinMaterial)
                sheetShape.fill(GlassTheme.sheetFill)
                sheetShape.fill(GlassTheme.topSheen)
            }
        }
        .overlay(sheetShape.strokeBorder(GlassTheme.rimGradient, lineWidth: 0.9))
        .shadow(color: .black.opacity(0.70), radius: 28, x: 0, y: -6)
    }

    private func benchGroup<Content: View>(title: String, @ViewBuilder content: () -> Content) -> some View {
        let box = RoundedRectangle(cornerRadius: 18, style: .continuous)
        return VStack(alignment: .leading, spacing: 10) {
            Text(title)
                .font(.system(size: 10.5, weight: .semibold))
                .tracking(0.8)
                .foregroundStyle(GlassTheme.textMuted)
            content()
        }
        .padding(14)
        .background(box.fill(Color.white.opacity(0.04)))
        .overlay(box.strokeBorder(Color.white.opacity(0.07), lineWidth: 0.7))
    }

    private func benchSlider(_ title: String, _ value: Binding<Float>, _ range: ClosedRange<Float>, _ fmt: @escaping (Float) -> String) -> some View {
        VStack(spacing: 4) {
            HStack {
                Text(title)
                    .font(.system(size: 13, weight: .regular))
                    .foregroundStyle(GlassTheme.textPrimary.opacity(0.92))
                Spacer()
                Text(fmt(value.wrappedValue))
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundStyle(GlassTheme.textMuted)
            }
            GlassTrackSlider(value: value, range: range)
        }
    }

    private func tiffenGrade(_ g: Float) -> String {
        if g < 0.05 { return "关" }
        let names = ["1/8", "1/4", "1/2", "1"]
        let i = min(max(Int(g.rounded()) - 1, 0), 3)
        return "\(names[i]) · \(String(format: "%.1f", g))"
    }
}
