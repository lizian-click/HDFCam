import SwiftUI
import UIKit
import QuartzCore

/// iPhone 17 Pro Max XDR OLED 扩展动态范围（EDR 16-bit Float）直通取景层
/// 支持点击对焦测光 + 长按对比无滤镜原片
final class MetalPreviewUIView: UIView {
    override class var layerClass: AnyClass { CAMetalLayer.self }
    var metalLayer: CAMetalLayer { layer as! CAMetalLayer }
    var onTap: ((CGFloat, CGFloat) -> Void)?
    var onHoldBypass: ((Bool) -> Void)?
    var imageAspect: CGFloat = 3.0 / 4.0

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .black
        metalLayer.pixelFormat = .rgba16Float
        metalLayer.wantsExtendedDynamicRangeContent = true
        if let cs = CGColorSpace(name: CGColorSpace.extendedSRGB) {
            metalLayer.colorspace = cs
        }
        metalLayer.framebufferOnly = true

        let tap = UITapGestureRecognizer(target: self, action: #selector(tapped(_:)))
        addGestureRecognizer(tap)

        let press = UILongPressGestureRecognizer(target: self, action: #selector(longPressed(_:)))
        press.minimumPressDuration = 0.22
        addGestureRecognizer(press)
    }

    required init?(coder: NSCoder) { fatalError() }

    override func layoutSubviews() {
        super.layoutSubviews()
        let scale = window?.screen.scale ?? UIScreen.main.scale
        metalLayer.contentsScale = scale
        metalLayer.drawableSize = CGSize(width: bounds.width * scale, height: bounds.height * scale)
    }

    @objc private func tapped(_ g: UITapGestureRecognizer) {
        let p = g.location(in: self)
        let viewAspect = bounds.width / max(bounds.height, 1)
        var rect = bounds
        if imageAspect > viewAspect {
            let h = bounds.width / imageAspect
            rect = CGRect(x: 0, y: (bounds.height - h) / 2, width: bounds.width, height: h)
        } else {
            let w = bounds.height * imageAspect
            rect = CGRect(x: (bounds.width - w) / 2, y: 0, width: w, height: bounds.height)
        }
        guard rect.contains(p) else { return }
        onTap?((p.x - rect.minX) / rect.width, (p.y - rect.minY) / rect.height)
    }

    @objc private func longPressed(_ g: UILongPressGestureRecognizer) {
        switch g.state {
        case .began:
            onHoldBypass?(true)
        case .ended, .cancelled, .failed:
            onHoldBypass?(false)
        default:
            break
        }
    }
}

struct CameraPreview: UIViewRepresentable {
    let camera: CameraManager
    var onTap: (CGPoint) -> Void

    func makeUIView(context: Context) -> MetalPreviewUIView {
        let v = MetalPreviewUIView()
        v.metalLayer.device = camera.renderer?.device
        camera.metalLayer = v.metalLayer
        v.onTap = { u, w in
            camera.focus(u: u, v: w)
            onTap(CGPoint(x: u, y: w))
        }
        v.onHoldBypass = { hold in
            camera.setBypass(hold)
        }
        return v
    }

    func updateUIView(_ uiView: MetalPreviewUIView, context: Context) {}
}
