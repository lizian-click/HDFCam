# 柔光机 v3.1 (Gemini × Claude 联合审计修复版)

面向 **iPhone 17 Pro Max (iOS 18+)** 的广色域 Display P3 自适应 HDR 柔光相机，仅包含**理光（Ricoh）**与**天芬（Tiffen）**光学柔光滤镜模拟（SwiftUI 暗色高斯毛玻璃界面 + 纯 Metal 计算管线）。

## 核心管线（v3.1 联合审计修复后）

1. **Apple 标准 Adaptive HDR 链路（WWDC24 10177 `CIToneMapHeadroom` + `.hdrImage`）**
   - 采集支持 **原生 HDR**（Photonic Engine `.hevc` + `CIImageOption.expandToHDR` 展开线性 Display P3 高光余量）与 **Apple ProRAW**（16-bit 线性原片）。
   - Metal 在 `Extended Linear Display P3` 线性域完成散射后，由 CoreImage `CIToneMapHeadroom` 生成数学匹配的 SDR Display P3 底图，并传入 `CIImageRepresentationOption.hdrImage` 由系统按 `HDR / SDR` 重新计算并内嵌 ISO 21496-1 自适应 HDR 增益图（原生 HDR 与 ProRAW 共用同一导出链路，无双重增益，无高光硬削顶）。
   - **GPU 零拷贝管线**：通过 `CIContext.render(_:to: MTLTexture)` 与 `CIImage(mtlTexture:)` 全程在 GPU 私有显存上流转，拍照时跳过无用的 `aux` 缓冲分配与 CPU 往返拷贝，24MP 峰值内存降低约 70%。

2. **所见即所得（WYSIWYG）实时取景**
   - 逐帧读取 `kCVImageBufferColorPrimariesKey`，对非 P3 缓冲自动执行 CIE `Linear sRGB → Linear Display P3` 3×3 原色变换。
   - 780 参数轻量 MLP 仅用于补偿 8-bit 取景流与无增益图老照片的削顶高光，上限约束在 `+3.0 EV`（`8×` 线性余量），与 Apple 原生照片典型 Gain Map 动态上限对齐；取景器动态读取 `UIScreen.currentEDRHeadroom` 做平滑肩部滚落。

3. **理光 & 天芬滤镜组（严格总能量守恒 $f_{\text{core}} + f_{\text{scatter}} + Y_{\text{veil}} \equiv 1.0$）**
   - **理光 GR IV HDF**：近段双高斯（按理光官方与实拍开/关样张校准）+ 可选远场宽晕（对应 `hdfsim` 球冠折射盘包络）+ 虚拟 GR 光圈风格响应（默认 `f/2.8`）。
   - **天芬光学风格预设**：`黑丝绒 Black Satin`、`珠光 Pearlescent`、`微光 Glimmerglass`、`黑柔 Black Pro-Mist`、`柔缎 Pure Satin`（参考评测对照图设定的多瓣散射、P3 亮度归一化色度偏置、遮幕眩光与 `%H` 分辨率无关柔化）。
