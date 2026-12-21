import SwiftUI
import PhotosUI

struct ContentView: View {
    @StateObject private var camera = CameraManager()
    @State private var showPanel = false
    @State private var flash = false
    @State private var focusPoint: CGPoint? = nil
    @State private var pickerItem: PhotosPickerItem? = nil

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            VStack(spacing: 0) {
                topStatusBar
                presetBar
                ZStack {
                    GeometryReader { geo in
                        ZStack {
                            CameraPreview(camera: camera) { normPt in
                                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                                let px = normPt.x * geo.size.width
                                let py = normPt.y * geo.size.height
                                withAnimation(.easeOut(duration: 0.15)) {
                                    focusPoint = CGPoint(x: px, y: py)
                                }
                                DispatchQueue.main.asyncAfter(deadline: .now() + 1.1) {
                                    withAnimation(.easeOut(duration: 0.25)) { focusPoint = nil }
                                }
                            }
                            if let fp = focusPoint {
                                RoundedRectangle(cornerRadius: 4)
                                    .stroke(Color.yellow, lineWidth: 1.5)
                                    .frame(width: 64, height: 64)
                                    .position(fp)
                                    .allowsHitTesting(false)
                            }
                        }
                    }

                    if flash { Color.black.opacity(0.6).allowsHitTesting(false) }

                    if let t = camera.toast {
                        Text(t)
                            .font(.subheadline.weight(.medium))
                            .padding(.horizontal, 16).padding(.vertical, 9)
                            .background(.ultraThinMaterial, in: Capsule())
                            .transition(.opacity)
                    }

                    if !camera.authorized && !camera.isEditingImport {
                        Text("请在 设置 → 柔光机 中允许相机权限")
                            .foregroundStyle(.white).padding()
                    }
                }
                zoomBar
                controlBar
            }

            if showPanel {
                VStack {
                    Spacer()
                    ParamPanel(camera: camera, close: {
                        withAnimation(.easeOut(duration: 0.2)) { showPanel = false }
                    })
                    .transition(.move(edge: .bottom))
                }
                .ignoresSafeArea(edges: .bottom)
            }
        }
        .preferredColorScheme(.dark)
        .statusBarHidden(true)
        .onAppear { camera.start() }
        .onChange(of: pickerItem) { _, newItem in
            guard let item = newItem else { return }
            let isRaw = item.supportedContentTypes.contains { $0.identifier.lowercased().contains("raw") || $0.identifier.lowercased().contains("dng") }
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

    private var effectiveApertureText: String {
        let f = camera.look.virtualAperture > 0.5 ? camera.look.virtualAperture : camera.activeLensFNumber
        return String(format: "f/%.1f", f)
    }

    private var topStatusBar: some View {
        HStack(spacing: 8) {
            // 一键切换采集引擎：HDR+ 多帧 / ProRAW / 单帧极速
            Button {
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                let all = CaptureEngineMode.allCases
                if let idx = all.firstIndex(of: camera.engineMode) {
                    var next = all[(idx + 1) % all.count]
                    if next == .proRAW && !camera.rawSupported {
                        next = .instant
                    }
                    camera.engineMode = next
                }
            } label: {
                Text(camera.engineMode.rawValue)
                    .font(.caption2.weight(.bold))
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(camera.engineMode == .hdrPlus ? Color(red: 1.0, green: 0.78, blue: 0.25) :
                                (camera.engineMode == .proRAW ? Color.orange : Color.white.opacity(0.18)),
                                in: RoundedRectangle(cornerRadius: 6))
                    .foregroundStyle(camera.engineMode == .instant ? .white : .black)
            }

            Button {
                camera.highRes24MP.toggle()
            } label: {
                Text(camera.highRes24MP ? "24MP" : "12MP")
                    .font(.caption2.weight(.semibold).monospacedDigit())
                    .padding(.horizontal, 7).padding(.vertical, 4)
                    .background(Color.white.opacity(0.14), in: RoundedRectangle(cornerRadius: 6))
                    .foregroundStyle(camera.highRes24MP ? Color.yellow : Color.white.opacity(0.8))
            }

            Text(effectiveApertureText)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.white.opacity(0.75))
                .padding(.horizontal, 6).padding(.vertical, 4)
                .background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))

            Spacer()

            if camera.isEditingImport {
                Button {
                    camera.exitImportMode()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "camera.fill")
                        Text("返回拍摄")
                    }
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 10).padding(.vertical, 5)
                    .background(Color.red.opacity(0.85), in: Capsule())
                    .foregroundStyle(.white)
                }
            } else {
                Button {
                    camera.xdrPreview.toggle()
                } label: {
                    Text(camera.xdrPreview ? "XDR" : "SDR")
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 7).padding(.vertical, 4)
                        .background(camera.xdrPreview ? Color.cyan.opacity(0.85) : Color.white.opacity(0.14),
                                    in: RoundedRectangle(cornerRadius: 6))
                        .foregroundStyle(camera.xdrPreview ? .black : .white.opacity(0.7))
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
        .padding(.bottom, 2)
    }

    private var presetBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(Presets.all) { p in
                    Button { camera.apply(p) } label: {
                        Text(p.id)
                            .font(.footnote.weight(camera.presetName == p.id ? .semibold : .regular))
                            .padding(.horizontal, 12).padding(.vertical, 7)
                            .foregroundStyle(camera.presetName == p.id ? Color.black : Color.white)
                            .background(camera.presetName == p.id ? Color(red: 1, green: 0.85, blue: 0.6) : Color.white.opacity(0.12),
                                        in: Capsule())
                    }
                }
            }
            .padding(.horizontal, 16).padding(.vertical, 8)
        }
    }

    private var zoomBar: some View {
        HStack(spacing: 12) {
            if camera.isEditingImport {
                Text("长按画面对比无滤镜原图 · 点击快门导出 10-bit 成片")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(camera.lensOptions) { opt in
                    Button { camera.selectLens(opt) } label: {
                        Text(camera.zoomLabel == opt.id ? "\(opt.id)×" : opt.id)
                            .font(.caption.weight(.semibold))
                            .frame(width: 40, height: 40)
                            .foregroundStyle(camera.zoomLabel == opt.id ? Color.yellow : Color.white)
                            .background(Color.white.opacity(camera.zoomLabel == opt.id ? 0.22 : 0.12), in: Circle())
                    }
                }
            }
        }
        .padding(.vertical, 10)
    }

    private var controlBar: some View {
        HStack {
            PhotosPicker(selection: $pickerItem, matching: .images) {
                VStack(spacing: 4) {
                    Image(systemName: "photo.badge.plus").font(.title3)
                    Text("导图").font(.caption2)
                }
                .foregroundStyle(.white)
                .frame(width: 56)
            }

            Button { camera.saveOriginal.toggle() } label: {
                VStack(spacing: 4) {
                    Image(systemName: camera.saveOriginal ? "square.on.square.fill" : "square.on.square")
                        .font(.title3)
                    Text(camera.saveOriginal ? "存原图" : "仅成片").font(.caption2)
                }
                .foregroundStyle(camera.saveOriginal ? .yellow : .white)
                .frame(width: 56)
            }

            Spacer()

            Button {
                UIImpactFeedbackGenerator(style: .medium).impactOccurred()
                if !camera.isEditingImport {
                    flash = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) { flash = false }
                }
                camera.capture()
            } label: {
                ZStack {
                    Circle()
                        .stroke(camera.engineMode == .hdrPlus && !camera.isEditingImport
                                ? Color(red: 1.0, green: 0.82, blue: 0.32) : Color.white,
                                lineWidth: 4)
                        .frame(width: 76, height: 76)
                    Circle()
                        .fill(camera.busy ? Color.gray : Color.white)
                        .frame(width: 62, height: 62)
                    if camera.isEditingImport {
                        Image(systemName: "arrow.down.to.line")
                            .font(.title3.weight(.bold))
                            .foregroundStyle(.black)
                    }
                }
            }
            .disabled(camera.busy)

            Spacer()

            Button {
                withAnimation(.easeOut(duration: 0.2)) { showPanel = true }
            } label: {
                VStack(spacing: 4) {
                    Image(systemName: "slider.horizontal.3").font(.title2)
                    Text("调参").font(.caption2)
                }
                .foregroundStyle(.white)
                .frame(width: 80)
            }
        }
        .padding(.horizontal, 18)
        .padding(.bottom, 24)
        .padding(.top, 4)
    }
}

struct ParamPanel: View {
    @ObservedObject var camera: CameraManager
    var close: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("HDR+ 光学与胶片引擎").font(.headline)
                Spacer()
                Button("重置预设") {
                    if let p = Presets.all.first(where: { $0.id == camera.presetName }) { camera.apply(p) }
                }
                .font(.subheadline)
                Button("完成", action: close).font(.subheadline.weight(.semibold)).padding(.leading, 16)
            }
            .padding(16)

            ScrollView {
                VStack(alignment: .leading, spacing: 6) {
                    section("HDR+ 计算摄影与曝光")
                    Picker("采集引擎", selection: $camera.engineMode) {
                        ForEach(CaptureEngineMode.allCases) { m in
                            if m != .proRAW || camera.rawSupported {
                                Text(m.rawValue).tag(m)
                            }
                        }
                    }
                    .pickerStyle(.segmented)
                    .padding(.vertical, 4)

                    row("相机曝光补偿 EV", $camera.ev, -2...2) { String(format: "%+.1f EV", $0) }
                    row("线性数字增益", $camera.look.exposure, -1.5...1.5) { String(format: "%+.1f 档", $0) }
                    row("HDR+ 局部动态压缩", $camera.look.hdrLtm, 0...0.85) { String(format: "%.2f", $0) }
                    row("神经高光能量倍率", $camera.look.pointBoost, 0...1.6) { String(format: "×%.2f", $0) }
                    row("高光色彩肩部膝点", $camera.look.knee, 0.55...0.92) { String(format: "%.2f", $0) }

                    section("3D 物理标定光学柔光镜")
                    row("理光 GR IV HDF", $camera.look.hdf, 0...1.35) {
                        $0 < 0.02 ? "关" : String(format: "%.2f", $0)
                    }
                    row("3D 光瞳等效光圈耦合", $camera.look.virtualAperture, 0...11) {
                        $0 < 1.2 ? String(format: "跟随镜头 f/%.2f", camera.activeLensFNumber) : String(format: "模拟 f/%.1f", $0)
                    }
                    row("HDF 强逆光宽光晕", $camera.look.hdfWide, 0...1) {
                        $0 < 0.02 ? "默认双峰" : String(format: "+%.2f", $0)
                    }
                    row("天芬 黑丝绒 Black Satin", $camera.look.satin, 0...4) { gradeLabel($0) }
                    row("天芬 珠光 Pearlescent", $camera.look.pearl, 0...4) { gradeLabel($0) }
                    row("天芬 微光 Glimmerglass", $camera.look.glimmer, 0...4) { gradeLabel($0) }
                    row("天芬 黑柔 BPM（对照）", $camera.look.bpm, 0...4) { gradeLabel($0) }

                    section("胶片乳剂与三维布尔颗粒")
                    HStack {
                        Text("胶片片种").font(.footnote)
                        Spacer()
                        Picker("片种", selection: $camera.look.stock) {
                            ForEach(FilmStock.allCases) { s in Text(s.name).tag(s) }
                        }
                        .pickerStyle(.menu)
                    }
                    row("卤化银颗粒强度", $camera.look.grain, 0...2) { String(format: "×%.2f", $0) }
                    row("胶片曲线与色调分离", $camera.look.tone, 0...1) { String(format: "%.2f", $0) }
                    row("人像肤色 HSL 校准", $camera.look.hsl, 0...1) { String(format: "%.2f", $0) }
                    row("白平衡冷暖偏移", $camera.look.warm, -1...1) { String(format: "%+.2f", $0) }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 40)
            }
        }
        .frame(maxHeight: UIScreen.main.bounds.height * 0.60)
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
    }

    private func gradeLabel(_ g: Float) -> String {
        if g < 0.05 { return "关" }
        let names = ["1/8", "1/4", "1/2", "1"]
        let i = min(max(Int(g.rounded()) - 1, 0), 3)
        return String(format: "%.1f · %@", g, names[i])
    }

    private func section(_ t: String) -> some View {
        Text(t).font(.caption.weight(.semibold)).foregroundStyle(.secondary).padding(.top, 12)
    }

    private func row(_ title: String, _ value: Binding<Float>, _ range: ClosedRange<Float>, _ fmt: @escaping (Float) -> String) -> some View {
        VStack(spacing: 2) {
            HStack {
                Text(title).font(.footnote)
                Spacer()
                Text(fmt(value.wrappedValue)).font(.footnote.monospacedDigit()).foregroundStyle(.secondary)
            }
            Slider(value: value, in: range)
        }
    }
}
