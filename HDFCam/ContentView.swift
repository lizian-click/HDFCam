import SwiftUI
import PhotosUI

// MARK: - Claude 低饱和中性炭灰与切向菲涅尔光影系统 (v3.3)

private enum Theme {
    static let canvas    = Color(white: 0.071)                        // #121212 纯中性暗底
    static let surface   = Color(white: 0.149)                        // #262626 实色控件底
    static let glassTint = Color(white: 0.176).opacity(0.55)          // #2D2D2D @ 0.55 玻璃漫射着色
    static let sheetTint = Color(white: 0.110).opacity(0.88)          // #1C1C1C @ 0.88 抽屉底色
    static let selected  = Color(white: 0.227)                        // #3A3A3A 选中底（无描边）
    static let hairline  = Color.white.opacity(0.08)                  // 0.5pt 极细分隔线
    static let text1     = Color(white: 0.925)                        // #ECECEC 主文字
    static let text2     = Color(white: 0.651)                        // #A6A6A6 次级文字
    static let text3     = Color(white: 0.431)                        // #6E6E6E 说明与分组小标
    static let primary   = Color(white: 0.937)                        // #EFEFEF 唯一高亮实心主色（快门/滑块）
    static let onPrimary = Color(white: 0.086)                        // #161616 实心主钮内图标
    static let accent    = Color(red: 0.878, green: 0.635, blue: 0.271) // #E0A245 全屏至多一处微弱状态点
    static let redDot    = Color(red: 0.722, green: 0.361, blue: 0.306) // #B85C4E 仅红滤镜 5pt 指示点

    /// 切向菲涅尔高光：仅亮上沿 0.5pt，峰值 14%，至中段消隐，零四周白框、零投影
    static let fresnel = LinearGradient(
        stops: [
            .init(color: .white.opacity(0.14), location: 0.00),
            .init(color: .white.opacity(0.04), location: 0.45),
            .init(color: .clear,               location: 1.00)
        ],
        startPoint: .top,
        endPoint: .bottom
    )
}

private struct GlassSurfaceModifier<S: InsettableShape>: ViewModifier {
    let shape: S

    func body(content: Content) -> some View {
        if #available(iOS 26.0, *) {
            content.glassEffect(.regular.tint(Theme.glassTint), in: shape)
        } else {
            content.background {
                shape.fill(.ultraThinMaterial)
                    .overlay(shape.fill(Theme.glassTint))
                    .overlay(shape.strokeBorder(Theme.fresnel, lineWidth: 0.5))
            }
        }
    }
}

private extension View {
    func glassSurface<S: InsettableShape>(_ shape: S) -> some View {
        modifier(GlassSurfaceModifier(shape: shape))
    }
}

// MARK: - 主相机界面（2 组浮层 · 画面边缘自然漫射 · 唯一高亮快门）

struct ContentView: View {
    @StateObject private var camera = CameraManager()
    @State private var showBench = false
    @State private var flash = false
    @State private var shutterPressed = false
    @State private var focusPoint: CGPoint? = nil
    @State private var pickerItem: PhotosPickerItem? = nil

    private let quietSpring = Animation.spring(response: 0.30, dampingFraction: 0.90)

    var body: some View {
        ZStack {
            Theme.canvas.ignoresSafeArea()

            VStack(spacing: 0) {
                // 1. 铺满宽度的 3:4 纯净取景舞台（顶栏直接悬浮于画面上方，由真实取景光线穿透毛玻璃）
                viewfinderStage

                Spacer(minLength: 8)

                // 2. 底部纯净炭灰控制区（零外层玻璃胶囊、零重复边框）
                VStack(spacing: 12) {
                    filterRow

                    if camera.look.mono != .off {
                        monochromePresetRow
                            .transition(.opacity)
                    }

                    sliderRow
                        .padding(.horizontal, 22)

                    shutterRow
                        .padding(.horizontal, 30)
                        .padding(.top, 2)
                }
                .padding(.bottom, 18)
            }

            if showBench {
                Color.black.opacity(0.42)
                    .ignoresSafeArea()
                    .transition(.opacity)
                    .onTapGesture {
                        withAnimation(quietSpring) { showBench = false }
                    }

                VStack {
                    Spacer()
                    OpticalBenchSheet(camera: camera) {
                        withAnimation(quietSpring) { showBench = false }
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
            item.loadTransferable(type: ImportedPhotoPayload.self) { result in
                DispatchQueue.main.async {
                    self.pickerItem = nil
                    if case .success(let payload?) = result {
                        camera.loadImportedPhotoData(payload.data, isRawDNG: isRaw)
                    }
                }
            }
        }
    }

    // MARK: - 取景舞台（无描边、无投影、无人工暗角；顶栏与焦段静置其上）

    private var viewfinderStage: some View {
        ZStack {
            GeometryReader { geo in
                ZStack {
                    CameraPreview(camera: camera) { normPt in
                        UIImpactFeedbackGenerator(style: .light).impactOccurred()
                        let px = normPt.x * geo.size.width
                        let py = normPt.y * geo.size.height
                        withAnimation(quietSpring) {
                            focusPoint = CGPoint(x: px, y: py)
                        }
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.95) {
                            withAnimation(.easeOut(duration: 0.20)) { focusPoint = nil }
                        }
                    }

                    if let fp = focusPoint {
                        FocusReticleView()
                            .position(fp)
                            .allowsHitTesting(false)
                    }
                }
            }

            if flash {
                Color.black.opacity(0.48).allowsHitTesting(false)
            }

            // 顶部悬浮层（最多左右两组，让画面高光自然漫射穿透材质）
            VStack {
                topOverlayBar
                    .padding(.horizontal, 16)
                    .padding(.top, 10)

                if camera.isBypassing {
                    Text("原片对比")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(Theme.text1)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .glassSurface(Capsule(style: .continuous))
                        .padding(.top, 6)
                        .allowsHitTesting(false)
                }

                Spacer()

                // 画面底部内嵌焦段或导入提示（去外层玻璃胶囊，仅选中项带静谧炭灰底）
                if camera.isEditingImport {
                    Text("长按画面对比原片")
                        .font(.system(size: 11, weight: .regular))
                        .foregroundStyle(Theme.text2)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 5)
                        .glassSurface(Capsule(style: .continuous))
                        .padding(.bottom, 12)
                        .allowsHitTesting(false)
                } else if !camera.lensOptions.isEmpty {
                    focalLengthBar
                        .padding(.bottom, 12)
                }
            }

            if let t = camera.toast {
                Text(t)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(Theme.text1)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 9)
                    .glassSurface(Capsule(style: .continuous))
                    .transition(.opacity)
                    .allowsHitTesting(false)
            }

            if !camera.authorized && !camera.isEditingImport {
                Text("请在 设置 → 柔光机 中开启相机权限")
                    .font(.system(size: 13, weight: .regular))
                    .foregroundStyle(Theme.text2)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                    .glassSurface(RoundedRectangle(cornerRadius: 14, style: .continuous))
            }
        }
        .aspectRatio(3.0 / 4.0, contentMode: .fit)
        .frame(maxWidth: .infinity)
        .clipped()
    }

    private var topOverlayBar: some View {
        HStack {
            if camera.saveOriginal && !camera.isEditingImport {
                HStack(spacing: 5) {
                    Circle()
                        .fill(Theme.accent)
                        .frame(width: 5, height: 5)
                    Text("保留原片")
                        .font(.system(size: 11, weight: .regular))
                        .foregroundStyle(Theme.text2)
                }
                .padding(.horizontal, 10)
                .frame(height: 34)
                .glassSurface(Capsule(style: .continuous))
            }

            Spacer()

            HStack(spacing: 0) {
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    if camera.engineMode == .photonicHDR && camera.rawSupported {
                        camera.engineMode = .proRAW
                    } else {
                        camera.engineMode = .photonicHDR
                    }
                } label: {
                    Text(camera.engineMode == .photonicHDR ? "HDR" : "RAW")
                        .font(.system(size: 13, weight: .medium))
                        .tracking(0.2)
                        .foregroundStyle(Theme.text1)
                        .padding(.leading, 14)
                        .padding(.trailing, 11)
                        .frame(height: 36)
                }

                Rectangle()
                    .fill(Theme.hairline)
                    .frame(width: 0.5, height: 14)

                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    withAnimation(quietSpring) { showBench = true }
                } label: {
                    Image(systemName: "ellipsis")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(Theme.text1)
                        .padding(.leading, 11)
                        .padding(.trailing, 14)
                        .frame(height: 36)
                }
            }
            .glassSurface(Capsule(style: .continuous))
        }
    }

    private var focalLengthBar: some View {
        HStack(spacing: 6) {
            ForEach(camera.lensOptions) { opt in
                let active = camera.zoomLabel == opt.id
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    withAnimation(.easeOut(duration: 0.15)) {
                        camera.selectLens(opt)
                    }
                } label: {
                    Text(active ? "\(opt.id)×" : opt.id)
                        .font(.system(size: 13, weight: active ? .medium : .regular))
                        .monospacedDigit()
                        .tracking(0.2)
                        .foregroundStyle(active ? Theme.text1 : Theme.text2)
                        .frame(minWidth: 34, minHeight: 28)
                        .padding(.horizontal, active ? 6 : 2)
                        .background {
                            if active {
                                Capsule(style: .continuous)
                                    .fill(Theme.selected.opacity(0.86))
                            }
                        }
                }
            }
        }
    }

    // MARK: - 滤镜横排与黑白预设行（纯文字 + 静谧选中底，零外框、零色点）

    private var filterRow: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 4) {
                ForEach(OpticalFilterKind.allCases) { kind in
                    let active = camera.selectedKind == kind
                    Button {
                        UIImpactFeedbackGenerator(style: .light).impactOccurred()
                        withAnimation(.easeOut(duration: 0.15)) {
                            camera.selectFilter(kind)
                        }
                    } label: {
                        Text(kind.rawValue)
                            .font(.system(size: 13, weight: active ? .medium : .regular))
                            .foregroundStyle(active ? Theme.text1 : Theme.text2)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 7)
                            .background {
                                if active {
                                    Capsule(style: .continuous).fill(Theme.selected)
                                }
                            }
                    }
                }
            }
            .padding(.horizontal, 18)
        }
    }

    private var monochromePresetRow: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 4) {
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    withAnimation(.easeOut(duration: 0.15)) {
                        camera.look.redFilter.toggle()
                    }
                } label: {
                    HStack(spacing: 5) {
                        if camera.look.redFilter {
                            Circle()
                                .fill(Theme.redDot)
                                .frame(width: 5, height: 5)
                        }
                        Text("红滤镜")
                            .font(.system(size: 13, weight: camera.look.redFilter ? .medium : .regular))
                            .foregroundStyle(camera.look.redFilter ? Theme.text1 : Theme.text2)
                    }
                    .padding(.horizontal, 11)
                    .padding(.vertical, 6)
                    .background {
                        if camera.look.redFilter {
                            Capsule(style: .continuous).fill(Theme.selected)
                        }
                    }
                }

                Rectangle()
                    .fill(Theme.hairline)
                    .frame(width: 0.5, height: 12)
                    .padding(.horizontal, 2)

                ForEach(GRMonoPreset.allCases.filter { $0 != .off }) { preset in
                    let active = camera.look.mono == preset
                    Button {
                        UIImpactFeedbackGenerator(style: .light).impactOccurred()
                        withAnimation(.easeOut(duration: 0.15)) {
                            camera.setMonoPreset(preset)
                        }
                    } label: {
                        Text(preset.rawValue)
                            .font(.system(size: 13, weight: active ? .medium : .regular))
                            .foregroundStyle(active ? Theme.text1 : Theme.text2)
                            .padding(.horizontal, 11)
                            .padding(.vertical, 6)
                            .background {
                                if active {
                                    Capsule(style: .continuous).fill(Theme.selected)
                                }
                            }
                    }
                }
            }
            .padding(.horizontal, 18)
        }
    }

    // MARK: - 极简纯色细滑杆（双击复位默认值）

    private var sliderRow: some View {
        HStack(spacing: 14) {
            if camera.selectedKind == .native && camera.look.mono == .off {
                MinimalTrackSlider(
                    value: $camera.ev,
                    range: -2.0...2.0,
                    detentStep: 1.0
                )
                Text(String(format: "%+.1f EV", camera.ev))
                    .font(.system(size: 13, weight: .regular))
                    .monospacedDigit()
                    .tracking(0.2)
                    .foregroundStyle(Theme.text2)
                    .frame(minWidth: 64, alignment: .trailing)
            } else {
                MinimalTrackSlider(
                    value: Binding(
                        get: { camera.primaryIntensity },
                        set: { camera.primaryIntensity = $0 }
                    ),
                    range: camera.primaryRange,
                    detentStep: 1.0
                )
                Text(camera.primaryDisplayValue)
                    .font(.system(size: 13, weight: .regular))
                    .monospacedDigit()
                    .tracking(0.2)
                    .foregroundStyle(Theme.text2)
                    .frame(minWidth: 84, alignment: .trailing)
            }
        }
        .frame(height: 30)
        .contentShape(Rectangle())
        .onTapGesture(count: 2) {
            UIImpactFeedbackGenerator(style: .light).impactOccurred()
            if camera.selectedKind == .native && camera.look.mono == .off {
                camera.ev = 0
            } else {
                camera.selectFilter(camera.selectedKind)
            }
        }
    }

    // MARK: - 底部快门区（全屏唯一实心高亮 #EFEFEF，无渐变、无发光）

    private var shutterRow: some View {
        HStack {
            if camera.isEditingImport {
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    camera.exitImportMode()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(Theme.text1)
                        .frame(width: 44, height: 44)
                        .glassSurface(Circle())
                }
            } else {
                PhotosPicker(selection: $pickerItem, matching: .images) {
                    Image(systemName: "photo.on.rectangle")
                        .font(.system(size: 15, weight: .regular))
                        .foregroundStyle(Theme.text2)
                        .frame(width: 44, height: 44)
                        .glassSurface(Circle())
                }
            }

            Spacer()

            Button {
                UIImpactFeedbackGenerator(style: .medium).impactOccurred()
                withAnimation(.easeOut(duration: 0.12)) { shutterPressed = true }
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) {
                    withAnimation(quietSpring) { shutterPressed = false }
                }
                if !camera.isEditingImport {
                    flash = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.09) { flash = false }
                }
                camera.capture()
            } label: {
                ZStack {
                    Circle()
                        .strokeBorder(Theme.primary.opacity(0.90), lineWidth: 2.0)
                        .frame(width: 74, height: 74)

                    Circle()
                        .fill(Theme.primary)
                        .frame(width: 62, height: 62)
                        .opacity(camera.busy ? 0.40 : 1.0)
                        .scaleEffect(shutterPressed ? 0.92 : 1.0)

                    if camera.isEditingImport {
                        Image(systemName: "arrow.down")
                            .font(.system(size: 17, weight: .medium))
                            .foregroundStyle(Theme.onPrimary)
                    }
                }
            }
            .disabled(camera.busy)

            Spacer()

            Button {
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                camera.xdrPreview.toggle()
            } label: {
                Image(systemName: camera.xdrPreview ? "sun.max.fill" : "sun.min")
                    .font(.system(size: 15, weight: .regular))
                    .foregroundStyle(camera.xdrPreview ? Theme.text1 : Theme.text2)
                    .frame(width: 44, height: 44)
                    .glassSurface(Circle())
            }
        }
    }
}

// MARK: - 2pt 纯色轨道滑杆（仅跨越整档时轻触反馈）

private struct MinimalTrackSlider: View {
    @Binding var value: Float
    let range: ClosedRange<Float>
    var detentStep: Float? = nil
    @State private var lastDetent: Int? = nil

    var body: some View {
        GeometryReader { geo in
            let w = max(geo.size.width, 1)
            let span = max(range.upperBound - range.lowerBound, 1e-5)
            let norm = CGFloat(min(max((value - range.lowerBound) / span, 0), 1))
            let thumbX = norm * w

            ZStack(alignment: .leading) {
                Capsule()
                    .fill(Color.white.opacity(0.16))
                    .frame(height: 2)

                Capsule()
                    .fill(Color.white.opacity(0.70))
                    .frame(width: max(thumbX, 2), height: 2)

                Circle()
                    .fill(Theme.primary)
                    .frame(width: 18, height: 18)
                    .offset(x: min(max(thumbX - 9, 0), max(w - 18, 0)))
            }
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 2)
                    .onChanged { g in
                        let t = Float(min(max(g.location.x / w, 0), 1))
                        let next = range.lowerBound + t * span
                        if let step = detentStep, step > 0 {
                            let d = Int((next / step).rounded())
                            if let prev = lastDetent, prev != d, abs(next - Float(d) * step) < step * 0.08 {
                                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                                lastDetent = d
                            } else if lastDetent == nil {
                                lastDetent = d
                            }
                        }
                        value = next
                    }
                    .onEnded { _ in lastDetent = nil }
            )
        }
        .frame(height: 28)
    }
}

private struct FocusReticleView: View {
    var body: some View {
        RoundedRectangle(cornerRadius: 4, style: .continuous)
            .strokeBorder(Theme.primary.opacity(0.82), lineWidth: 0.8)
            .frame(width: 56, height: 56)
    }
}

// MARK: - 镜头与显影抽屉（无卡片框、无开发者术语、纯细线分隔）

private struct OpticalBenchSheet: View {
    @ObservedObject var camera: CameraManager
    var close: () -> Void
    @State private var showAdvanced = false

    var body: some View {
        let sheetShape = UnevenRoundedRectangle(
            topLeadingRadius: 24,
            bottomLeadingRadius: 0,
            bottomTrailingRadius: 0,
            topTrailingRadius: 24,
            style: .continuous
        )

        VStack(spacing: 0) {
            Capsule()
                .fill(Color.white.opacity(0.18))
                .frame(width: 34, height: 3.5)
                .padding(.top, 10)

            HStack {
                Text("镜头与显影")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(Theme.text1)

                Spacer()

                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    camera.selectFilter(camera.selectedKind)
                    camera.ev = 0
                } label: {
                    Text("重置")
                        .font(.system(size: 13, weight: .regular))
                        .foregroundStyle(Theme.text2)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                }

                Button(action: close) {
                    Text("完成")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(Theme.text1)
                        .padding(.leading, 8)
                        .padding(.vertical, 6)
                }
            }
            .padding(.horizontal, 20)
            .padding(.top, 10)
            .padding(.bottom, 12)

            Rectangle().fill(Theme.hairline).frame(height: 0.5)

            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 20) {
                    // 1. 拍摄
                    sectionBlock("拍摄") {
                        HStack(spacing: 6) {
                            ForEach(CaptureEngineMode.allCases) { mode in
                                if mode != .proRAW || camera.rawSupported {
                                    let active = camera.engineMode == mode
                                    Button {
                                        UIImpactFeedbackGenerator(style: .light).impactOccurred()
                                        camera.engineMode = mode
                                    } label: {
                                        Text(mode.rawValue)
                                            .font(.system(size: 13, weight: active ? .medium : .regular))
                                            .foregroundStyle(active ? Theme.text1 : Theme.text2)
                                            .frame(maxWidth: .infinity)
                                            .frame(height: 34)
                                            .background {
                                                if active {
                                                    Capsule(style: .continuous).fill(Theme.selected)
                                                }
                                            }
                                    }
                                }
                            }
                        }
                        .padding(3)
                        .background(Capsule(style: .continuous).fill(Theme.surface))

                        HStack(spacing: 8) {
                            togglePill(title: camera.highRes24MP ? "2400 万像素" : "1200 万像素", isOn: camera.highRes24MP) {
                                camera.highRes24MP.toggle()
                            }
                            togglePill(title: "同时保存原片", isOn: camera.saveOriginal) {
                                camera.saveOriginal.toggle()
                            }
                        }

                        sheetSlider("曝光补偿", $camera.ev, -2.0...2.0) {
                            String(format: "%+.1f EV", $0)
                        }
                        sheetSlider("画面亮度", $camera.look.exposure, -1.2...1.2) {
                            String(format: "%+.2f", $0)
                        }
                    }

                    sectionDivider

                    // 2. 理光黑白
                    sectionBlock("理光黑白") {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 4) {
                                ForEach(GRMonoPreset.allCases) { preset in
                                    let active = camera.look.mono == preset
                                    Button {
                                        UIImpactFeedbackGenerator(style: .light).impactOccurred()
                                        camera.setMonoPreset(preset)
                                    } label: {
                                        Text(preset.rawValue)
                                            .font(.system(size: 13, weight: active ? .medium : .regular))
                                            .foregroundStyle(active ? Theme.text1 : Theme.text2)
                                            .padding(.horizontal, 12)
                                            .frame(height: 32)
                                            .background {
                                                if active {
                                                    Capsule(style: .continuous).fill(Theme.selected)
                                                }
                                            }
                                    }
                                }
                            }
                        }

                        if camera.look.mono != .off {
                            HStack(spacing: 8) {
                                Button {
                                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                                    camera.look.redFilter.toggle()
                                } label: {
                                    HStack(spacing: 6) {
                                        if camera.look.redFilter {
                                            Circle().fill(Theme.redDot).frame(width: 5, height: 5)
                                        }
                                        Text("红滤镜")
                                            .font(.system(size: 13, weight: camera.look.redFilter ? .medium : .regular))
                                            .foregroundStyle(camera.look.redFilter ? Theme.text1 : Theme.text2)
                                    }
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 36)
                                    .background(Capsule(style: .continuous).fill(camera.look.redFilter ? Theme.selected : Theme.surface))
                                }

                                Button {
                                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                                    camera.look.monoLight = (camera.look.monoLight == .daylight) ? .tungsten : .daylight
                                } label: {
                                    Text("光源 · \(camera.look.monoLight.rawValue)")
                                        .font(.system(size: 13, weight: .regular))
                                        .foregroundStyle(Theme.text1)
                                        .frame(maxWidth: .infinity)
                                        .frame(height: 36)
                                        .background(Capsule(style: .continuous).fill(Theme.surface))
                                }
                            }

                            sheetSlider("对比度", $camera.look.monoContrast, -4.0...4.0) {
                                String(format: "%+.1f", $0)
                            }
                            sheetSlider("冷暖调色", $camera.look.monoToning, -4.0...4.0) {
                                abs($0) < 0.15 ? "中性" : ($0 > 0 ? String(format: "暖 +%.1f", $0) : String(format: "冷 %.1f", $0))
                            }
                            sheetSlider("颗粒度", $camera.look.monoGrain, 0...3.0) {
                                $0 < 0.05 ? "关" : String(format: "%.1f", $0)
                            }
                            if camera.look.monoGrain >= 0.05 {
                                sheetSlider("颗粒尺寸", $camera.look.monoGrainSize, 1.0...3.0) {
                                    String(format: "%.1f", $0)
                                }
                            }
                            sheetSlider("细节锐度", $camera.look.monoDetail, 0...2.0) {
                                String(format: "%.2f×", $0)
                            }
                        }
                    }

                    sectionDivider

                    // 3. 理光 HDF
                    sectionBlock("理光 HDF") {
                        sheetSlider("柔光强度", $camera.look.hdf, 0...1.35) {
                            $0 < 0.02 ? "关" : String(format: "%.2f", $0)
                        }
                        sheetSlider("光圈响应", $camera.look.grAperture, 2.0...11.0) {
                            String(format: "f/%.1f", $0)
                        }
                        sheetSlider("远场宽晕", $camera.look.hdfWide, 0...1.0) {
                            $0 < 0.02 ? "关" : String(format: "%.2f", $0)
                        }
                    }

                    sectionDivider

                    // 4. 天芬滤镜（支持多片叠装）
                    sectionBlock("天芬滤镜") {
                        sheetSlider("黑柔 Black Pro-Mist", $camera.look.bpm, 0...4.0, step: 1.0) { tiffenGrade($0) }
                        sheetSlider("微光 Glimmerglass", $camera.look.glimmer, 0...4.0, step: 1.0) { tiffenGrade($0) }
                        sheetSlider("珠光 Pearlescent", $camera.look.pearl, 0...4.0, step: 1.0) { tiffenGrade($0) }
                        sheetSlider("黑丝绒 Black Satin", $camera.look.blackSatin, 0...4.0, step: 1.0) { tiffenGrade($0) }
                        sheetSlider("柔缎 Pure Satin", $camera.look.satin, 0...4.0, step: 1.0) { tiffenGrade($0) }
                    }

                    sectionDivider

                    // 5. 折叠收纳的高级校准说明（默认收起，不干扰日常拍摄）
                    VStack(alignment: .leading, spacing: 12) {
                        Button {
                            withAnimation(.easeOut(duration: 0.18)) { showAdvanced.toggle() }
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: "info.circle")
                                    .font(.system(size: 13, weight: .regular))
                                Text("高级校准与数据说明")
                                    .font(.system(size: 13, weight: .regular))
                                Spacer()
                                Image(systemName: showAdvanced ? "chevron.up" : "chevron.down")
                                    .font(.system(size: 11, weight: .regular))
                            }
                            .foregroundStyle(Theme.text3)
                        }

                        if showAdvanced {
                            sheetSlider("高光散射折算 β", $camera.look.hdrLobeBeta, 0.10...0.60) {
                                String(format: "%.2f", $0)
                            }
                            Text("理光 HDF 源自波动光学蒸馏核，GR 黑白源自真机 DNG 与 24 色卡标定；天芬黑柔与微光全四档、珠光 1/2–1 档、黑丝绒与柔缎 1 档为暗房同机位实测，其余低档按光学密度幂律外推。")
                                .font(.system(size: 11, weight: .regular))
                                .foregroundStyle(Theme.text3)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .padding(.horizontal, 20)
                .padding(.top, 16)
                .padding(.bottom, 36)
            }
        }
        .frame(maxHeight: UIScreen.main.bounds.height * 0.68)
        .background {
            sheetShape.fill(.ultraThinMaterial)
                .overlay(sheetShape.fill(Theme.sheetTint))
                .overlay(sheetShape.strokeBorder(Theme.fresnel, lineWidth: 0.5))
        }
    }

    private var sectionDivider: some View {
        Rectangle().fill(Theme.hairline).frame(height: 0.5)
    }

    private func sectionBlock<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title)
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(Theme.text3)
            content()
        }
    }

    private func togglePill(title: String, isOn: Bool, action: @escaping () -> Void) -> some View {
        Button {
            UIImpactFeedbackGenerator(style: .light).impactOccurred()
            action()
        } label: {
            Text(title)
                .font(.system(size: 13, weight: isOn ? .medium : .regular))
                .foregroundStyle(isOn ? Theme.text1 : Theme.text2)
                .frame(maxWidth: .infinity)
                .frame(height: 36)
                .background(Capsule(style: .continuous).fill(isOn ? Theme.selected : Theme.surface))
        }
    }

    private func sheetSlider(_ title: String, _ value: Binding<Float>, _ range: ClosedRange<Float>, step: Float? = nil, _ fmt: @escaping (Float) -> String) -> some View {
        VStack(spacing: 4) {
            HStack {
                Text(title)
                    .font(.system(size: 13, weight: .regular))
                    .foregroundStyle(Theme.text1)
                Spacer()
                Text(fmt(value.wrappedValue))
                    .font(.system(size: 13, weight: .regular))
                    .monospacedDigit()
                    .tracking(0.2)
                    .foregroundStyle(Theme.text2)
            }
            MinimalTrackSlider(value: value, range: range, detentStep: step)
        }
    }

    private func tiffenGrade(_ g: Float) -> String {
        if g < 0.05 { return "关" }
        let names = ["1/8", "1/4", "1/2", "1"]
        let i = min(max(Int(g.rounded()) - 1, 0), 3)
        return "\(names[i]) · \(String(format: "%.1f", g))"
    }
}
