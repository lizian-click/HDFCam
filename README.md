# 柔光机 v3.0 (Apple iPhone 17 Pro Max Native P3 HDR × 理光/天芬纯物理光学引擎)

基于 **iPhone 17 Pro Max 原生相机色彩与 HDR 底层链路** 构建的纯粹光学柔光镜相机（SwiftUI 液态暗色高斯毛玻璃界面 + 纯 Metal 3 计算管线）。

## 核心特性

1. **100% 原生 iPhone 17 Pro Max 色彩与 HDR Gain Map 链路**
   - 默认走 **Apple Photonic Engine（Smart HDR 5 + Deep Fusion 24MP + P3_D65 广色域语义渲染）** 硬件采集，通过 `CIImageOption.expandToHDR` 无损展开为 **16-bit Float `Extended Linear Display P3`** 真实高动态线性辐射场（保留 `1.0× ~ 8.0×+` 原生硬件真高光能量，拒绝旧版篡改自动曝光与 sRGB 缩色域）。
   - **零偏色、零灰雾物理铁律**：彻底剔除一切胶片模拟曲线、抬黑灰雾、HSL 偏色、分离色调与胶片颗粒；所有滤镜色散矢量严格按 Display P3 (D65) 亮度归一化（$\text{luma}_{\text{P3}} \equiv 1.0$），保证原生肤色、白平衡、暗部纯度与对比度 100% 原汁原味。
   - **HDR Gain Map 同步光学散射导出**：导出 HEIC 时对内嵌 `hdrGainMapImage` 同步执行多瓣光学散射并完整保留 `{MakerApple}` 与 `{Exif}` 元数据，在 iPhone 17 Pro Max 系统相册中完美点亮 XDR 柔光晕圈。

2. **纯粹理光 (Ricoh) & 天芬 (Tiffen) 实拍可微标定光学阵列**
   - **理光全系**：`GR IV HDF 标准`、`HDF 远场宽晕`，搭载 **3D 光瞳径向墨滴积分定律** $S(N) = 0.28 + 0.72 \min(1.30, (2.8/N)^2)$，自动耦合 `0.5× (f/2.2)`、`1×/2× (f/1.78)`、`4×/5× (f/2.8)` 物理镜头光圈或手动模拟 `f/1.4 ~ f/11`。
   - **天芬全系（支持 `1/8 · 1/4 · 1/2 · 1` 无级与多镜片混叠）**：`黑丝绒 Black Satin`、`珠光 Pearlescent`、`微光 Glimmerglass`、`黑柔 Black Pro-Mist`、`柔缎 Pure Satin`，内置镜前微粒散景焦散散斑场。

3. **液态暗色高斯毛玻璃光影界面**
   - 深曜石底色 `#08080A` + 多层 `.ultraThinMaterial` 高斯背景模糊 + 顶部掠射镜面高光描边 + 胶囊套胶囊流体高亮与克制的微琥珀指示点。
