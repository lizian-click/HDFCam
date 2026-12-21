# HDFCam（柔光机）

iPhone 实时柔光相机：理光 HDF、天芬黑丝绒/珠光/微光、黑柔，加胶片颗粒。

## 模式来源

- **理光 HDF**：光瞳面墨滴相位屏的波动光学解（接触角 15°），近段光晕按理光官方 HDF 开/关样张标定为物理值 3 倍（约 26% 的光落在传感器 0.3 mm 内），蒸馏成两个高斯（σ 0.42% / 1.25% 短边）。宽光晕（1.6–3.2 mm 环）样张里看不到，默认关，可在“HDF 宽光晕”打开。模型与标定见 [ricoh-hdf-shader](https://github.com/lizian-click/ricoh-hdf-shader)。
- 天芬滤镜、黑柔、胶片：经验参数，没有实拍标定。

## 安装

每次推送 GitHub Actions 会编译未签名 IPA，挂在 Releases 的 `ipa-<分支名>` 预发布里，用 AltStore / Sideloadly 等自签安装。
