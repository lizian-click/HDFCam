# HDFCam（柔光机）

iPhone 实时柔光相机：理光 HDF、天芬黑丝绒/珠光/微光、黑柔，加胶片颗粒和理光 GR IV 黑白。

## 模式来源

- **理光 HDF**：光瞳面墨滴相位屏的波动光学解（接触角 15°），近段光晕按理光官方 HDF 开/关样张标定为物理值 3 倍（约 26% 的光落在传感器 0.3 mm 内），蒸馏成两个高斯（σ 0.42% / 1.25% 短边）。宽光晕（1.6–3.2 mm 环）样张里看不到，默认关，可在“HDF 宽光晕”打开。模型与标定见 [ricoh-hdf-shader](https://github.com/lizian-click/ricoh-hdf-shader)。
- **GR IV 黑白**：传感器光谱模型（630 nm 红外截止、590 nm 红滤镜）的根多项式权重 + 真机 DNG/JPEG 实测引擎曲线 + Image Control 影调（标准、柔和、高对比、Grainy），见 ricoh-hdf-shader/mono。
- 天芬滤镜、黑柔、胶片：经验参数，没有实拍标定。

## 安装

每次推送 GitHub Actions 会编译未签名 IPA，挂在 Releases 的 `ipa-<分支名>` 预发布里，用 AltStore / Sideloadly 等自签安装。
