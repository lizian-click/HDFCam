//  HDRPlus.metal — iPhone 17 Pro Max 多帧曝光包围 HDR+ 对齐与辐射度融合引擎
//  架构：
//    1. hdrIngestLinearKernel   : 输入帧线性化 + 曝光归一化箝位平方根亮度图（消除 -3.8EV..+1EV 跨帧亮度差）
//    2. hdrDown2xGrayKernel     : 构建 1/2 → 1/4 → 1/8 亮度金字塔
//    3. hdrAlignCoarseKernel    : 1/8 分辨率块匹配（±6px = 全尺寸 ±48px 大范围防抖搜索）
//    4. hdrAlignFineKernel      : 1/2 分辨率精细块匹配 + 一维抛物线亚像素拟合（精度 ~0.15px）
//    5. hdrAccumInitKernel      : 初始化参考帧辐射度累加器（削顶区自动降权至 0.04 等待欠曝帧接管）
//    6. hdrMergeFrameKernel     : 空域 Wiener 抗鬼影时域降噪（暗部/中调）+ 单调性门控真高光辐射度恢复（高光区）
//    7. hdrFinalizeKernel       : 输出统一线性 HDR 辐射场（供光学 PSF 散射引擎直接卷积）+ 残余极值灯芯神经延展
#include <metal_stdlib>
using namespace metal;

struct HDRIngestParams {
    float exposureRatio;   // E_ref / E_k（欠曝 -3.8EV 帧约 13.93，参考帧为 1.0，过曝 +0.9EV 帧约 0.54）
    float isLinear;        // 1 = 输入已在线性域，0 = sRGB 编码
    float clipThreshold;   // 传感器满井归一化阈值（默认 0.97）
    float pad0;
};

struct HDRMergeParams {
    float exposureRatio;   // E_ref / E_k
    float readNoiseSq;     // 基础读出噪声方差
    float shotNoiseGain;   // 光子散粒噪声系数
    float pad0;
};

constexpr sampler hdrLinSampler(coord::normalized, address::clamp_to_edge, filter::linear);

static inline float3 hdrSrgbToLinear(float3 c) {
    c = clamp(c, 0.0, 1.0);
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

static inline float hdrLuma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

static inline float hdrMax3(float3 c) {
    return max(c.r, max(c.g, c.b));
}

// ---------------- 1. 帧摄取：转线性光 + 生成 1/2 曝光均衡对齐灰度图 ----------------
kernel void hdrIngestLinearKernel(texture2d<float, access::sample> srcTex   [[texture(0)]],
                                  texture2d<float, access::write>  linOut   [[texture(1)]],
                                  texture2d<float, access::write>  grayHalf [[texture(2)]],
                                  constant HDRIngestParams& p [[buffer(0)]],
                                  uint2 gid [[thread_position_in_grid]])
{
    uint W = linOut.get_width(), H = linOut.get_height();
    if (gid.x >= W || gid.y >= H) return;

    float2 uv = (float2(gid) + 0.5) / float2(W, H);
    float3 raw = srcTex.sample(hdrLinSampler, uv).rgb;
    float3 L = p.isLinear > 0.5 ? max(raw, 0.0) : hdrSrgbToLinear(raw);
    float c = smoothstep(0.84, p.clipThreshold, hdrMax3(L));
    linOut.write(float4(L, c), gid);

    // 偶数线程顺带写出 1/2 分辨率的曝光无关对齐特征图：sqrt(min(Y * ratio, 0.90))
    uint hw = grayHalf.get_width(), hh = grayHalf.get_height();
    if ((gid.x & 1) == 0 && (gid.y & 1) == 0) {
        uint2 hgid = gid >> 1;
        if (hgid.x < hw && hgid.y < hh) {
            float2 huv = (float2(hgid) + 0.5) / float2(hw, hh);
            float3 s = srcTex.sample(hdrLinSampler, huv).rgb;
            float3 Ls = p.isLinear > 0.5 ? max(s, 0.0) : hdrSrgbToLinear(s);
            float eqY = min(hdrLuma(Ls) * p.exposureRatio, 0.90);
            grayHalf.write(float4(sqrt(max(eqY, 0.0)), 0.0, 0.0, 1.0), hgid);
        }
    }
}

// ---------------- 2. 灰度金字塔 2× 降采样 ----------------
kernel void hdrDown2xGrayKernel(texture2d<float, access::sample> src [[texture(0)]],
                                texture2d<float, access::write>  dst [[texture(1)]],
                                uint2 gid [[thread_position_in_grid]])
{
    uint w = dst.get_width(), h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float g = src.sample(hdrLinSampler, uv).r;
    dst.write(float4(g, 0.0, 0.0, 1.0), gid);
}

// ---------------- 3. 1/8 分辨率粗对齐（每块 8×8，搜索 ±6 像素 = 全尺寸 ±48px） ----------------
kernel void hdrAlignCoarseKernel(texture2d<float, access::read>  refG8      [[texture(0)]],
                                 texture2d<float, access::read>  altG8      [[texture(1)]],
                                 texture2d<float, access::write> coarseFlow [[texture(2)]],
                                 uint2 tid [[thread_position_in_grid]])
{
    uint fw = coarseFlow.get_width(), fh = coarseFlow.get_height();
    if (tid.x >= fw || tid.y >= fh) return;

    int W = int(refG8.get_width()), H = int(refG8.get_height());
    int baseX = int(tid.x) * 8;
    int baseY = int(tid.y) * 8;

    float bestCost = 1e9;
    int bestDx = 0, bestDy = 0;

    for (int dy = -6; dy <= 6; dy++) {
        for (int dx = -6; dx <= 6; dx++) {
            float cost = 0.0002 * float(dx * dx + dy * dy); // 微弱零位移先验，抑制纯平天空随机漂移
            for (int j = 0; j < 8; j += 2) {
                int ry = clamp(baseY + j, 0, H - 1);
                int ay = clamp(ry + dy, 0, H - 1);
                for (int i = 0; i < 8; i += 2) {
                    int rx = clamp(baseX + i, 0, W - 1);
                    int ax = clamp(rx + dx, 0, W - 1);
                    cost += abs(refG8.read(uint2(rx, ry)).r - altG8.read(uint2(ax, ay)).r);
                }
            }
            if (cost < bestCost) {
                bestCost = cost;
                bestDx = dx;
                bestDy = dy;
            }
        }
    }
    coarseFlow.write(float4(float(bestDx), float(bestDy), 0.0, 1.0), tid);
}

// ---------------- 4. 1/2 分辨率精对齐 + 抛物线亚像素插值（每块 16×16 = 全图 32×32） ----------------
kernel void hdrAlignFineKernel(texture2d<float, access::read>   refG2      [[texture(0)]],
                               texture2d<float, access::read>   altG2      [[texture(1)]],
                               texture2d<float, access::sample> coarseFlow [[texture(2)]],
                               texture2d<float, access::write>  fineFlow   [[texture(3)]],
                               uint2 tid [[thread_position_in_grid]])
{
    uint fw = fineFlow.get_width(), fh = fineFlow.get_height();
    if (tid.x >= fw || tid.y >= fh) return;

    int W = int(refG2.get_width()), H = int(refG2.get_height());
    float2 uv = (float2(tid) + 0.5) / float2(fw, fh);
    float2 cShift = coarseFlow.sample(hdrLinSampler, uv).xy * 4.0; // 1/8 → 1/2 放大 4 倍
    int cx = int(round(cShift.x));
    int cy = int(round(cShift.y));

    int baseX = int(tid.x) * 16;
    int baseY = int(tid.y) * 16;

    float costs[7][7];
    float bestCost = 1e9;
    int bx = 0, by = 0;

    for (int oy = -3; oy <= 3; oy++) {
        for (int ox = -3; ox <= 3; ox++) {
            int dx = cx + ox;
            int dy = cy + oy;
            float cost = 0.0001 * float(ox * ox + oy * oy);
            for (int j = 1; j < 16; j += 3) {
                int ry = clamp(baseY + j, 0, H - 1);
                int ay = clamp(ry + dy, 0, H - 1);
                for (int i = 1; i < 16; i += 3) {
                    int rx = clamp(baseX + i, 0, W - 1);
                    int ax = clamp(rx + dx, 0, W - 1);
                    cost += abs(refG2.read(uint2(rx, ry)).r - altG2.read(uint2(ax, ay)).r);
                }
            }
            costs[oy + 3][ox + 3] = cost;
            if (cost < bestCost) {
                bestCost = cost;
                bx = ox;
                by = oy;
            }
        }
    }

    // 1D 抛物线亚像素极值细化
    float subX = 0.0, subY = 0.0;
    if (bx > -3 && bx < 3) {
        float cm = costs[by + 3][bx + 2];
        float c0 = costs[by + 3][bx + 3];
        float cp = costs[by + 3][bx + 4];
        float denom = cm - 2.0 * c0 + cp;
        if (denom > 1e-4) subX = clamp(0.5 * (cm - cp) / denom, -0.5, 0.5);
    }
    if (by > -3 && by < 3) {
        float cm = costs[by + 2][bx + 3];
        float c0 = costs[by + 3][bx + 3];
        float cp = costs[by + 4][bx + 3];
        float denom = cm - 2.0 * c0 + cp;
        if (denom > 1e-4) subY = clamp(0.5 * (cm - cp) / denom, -0.5, 0.5);
    }

    // 换算为全分辨率位移像素 (×2.0)
    float fullDx = (float(cx + bx) + subX) * 2.0;
    float fullDy = (float(cy + by) + subY) * 2.0;
    fineFlow.write(float4(fullDx, fullDy, 0.0, 1.0), tid);
}

// ---------------- 5. 初始化 HDR 累加缓冲（参考帧 0 EV） ----------------
// accum.rgb = 当前融合线性辐射度均值，accum.a = 累计置信权重 W
kernel void hdrAccumInitKernel(texture2d<float, access::read>  refLin [[texture(0)]],
                               texture2d<float, access::write> accum  [[texture(1)]],
                               uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= accum.get_width() || gid.y >= accum.get_height()) return;
    float4 r = refLin.read(gid);
    // 参考帧未削顶区域权重为 1.0；削顶死白区域权重降至 0.04，让有效欠曝帧无损接管真实辐射度与色彩
    float w0 = 1.0 - 0.96 * r.a;
    accum.write(float4(r.rgb, w0), gid);
}

// ---------------- 6. 逐帧空域 Wiener 抗鬼影与高动态辐射度融合 ----------------
kernel void hdrMergeFrameKernel(texture2d<float, access::read>   refLin    [[texture(0)]],
                                texture2d<float, access::sample> altLin    [[texture(1)]],
                                texture2d<float, access::sample> fineFlow  [[texture(2)]],
                                texture2d<float, access::read>   accumIn   [[texture(3)]],
                                texture2d<float, access::write>  accumOut  [[texture(4)]],
                                constant HDRMergeParams& p [[buffer(0)]],
                                uint2 gid [[thread_position_in_grid]])
{
    uint W = accumOut.get_width(), H = accumOut.get_height();
    if (gid.x >= W || gid.y >= H) return;

    float2 invWH = 1.0 / float2(W, H);
    float2 uv = (float2(gid) + 0.5) * invWH;
    float2 flow = fineFlow.sample(hdrLinSampler, uv).xy;
    float2 uvAlt = (float2(gid) + 0.5 + flow) * invWH;

    // 越界保护
    if (uvAlt.x < 0.0 || uvAlt.x > 1.0 || uvAlt.y < 0.0 || uvAlt.y > 1.0) {
        accumOut.write(accumIn.read(gid), gid);
        return;
    }

    float4 refPx = refLin.read(gid);
    float3 L0 = refPx.rgb;
    float c0 = refPx.a; // 参考帧削顶度 [0, 1]

    float4 altPx = altLin.sample(hdrLinSampler, uvAlt);
    float3 Lk = altPx.rgb;
    float ck = altPx.a; // 当前帧自身削顶度 [0, 1]
    float3 LkScaled = Lk * p.exposureRatio;

    // 5 点十字邻域曝光均衡块差异 d^2（抗运动鬼影）
    const int2 offs[5] = { int2(0, 0), int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    float diffSq = 0.0;
    for (int i = 0; i < 5; i++) {
        uint2 rq = uint2(clamp(int2(gid) + offs[i], int2(0), int2(int(W) - 1, int(H) - 1)));
        float2 aq = (float2(int2(gid) + offs[i]) + 0.5 + flow) * invWH;
        float3 rCl = min(refLin.read(rq).rgb, 0.85);
        float3 aCl = min(altLin.sample(hdrLinSampler, aq).rgb * p.exposureRatio, 0.85);
        float3 d = rCl - aCl;
        diffSq += dot(d, d);
    }
    diffSq *= 0.2;

    // A. 未削顶暗部与中调：Google HDR+ 空域 Wiener 滤波权重
    float y0 = max(hdrLuma(L0), 1e-4);
    float sigmaSq = p.readNoiseSq * (1.0 + p.exposureRatio * p.exposureRatio)
                  + p.shotNoiseGain * y0 * (1.0 + p.exposureRatio);
    float wWiener = sigmaSq / (sigmaSq + max(0.0, diffSq - 0.5 * sigmaSq) + 1e-7);
    // 欠曝帧不在暗部注入读出噪声；过曝帧（ratio < 1）在未削顶暗部获得更高信噪比权重
    float snrFactor = 1.0 / (1.0 + 0.35 * p.exposureRatio * p.exposureRatio);
    float wMid = wWiener * snrFactor * (1.0 - ck) * 2.0;

    // B. 参考帧削顶高光区：欠曝帧真实线性辐射度接管 + 遮挡单调性抗鬼影门控
    float wHigh = 0.0;
    if (c0 > 0.01 && p.exposureRatio > 1.05) {
        // 物理单调性校验：静态真实高光在欠曝帧还原后的亮度不应莫名跌破参考帧的 62%（防止运动暗物体遮挡灯源留下黑洞）
        float m0 = hdrMax3(L0);
        float mkScaled = hdrMax3(LkScaled);
        float occGate = smoothstep(0.48 * m0, 0.72 * m0, mkScaled);
        // 若当前欠曝帧未饱和（ck ≈ 0），赋予高置信度；若连该帧也饱和（ck → 1），降权交给更深一档的 -3.8EV 帧
        float unclippedConf = 1.0 - 0.88 * ck;
        // 适度偏好信噪比更高的浅欠曝帧（只要它没削顶），若浅欠曝削顶则深欠曝完全主导
        float tierWeight = 1.0 / (1.0 + 0.03 * p.exposureRatio);
        wHigh = 8.0 * c0 * occGate * unclippedConf * tierWeight;
    }

    float wk = mix(wMid, wHigh, c0);
    float4 prev = accumIn.read(gid);
    float Wprev = prev.a;
    float Wnew = min(Wprev + wk, 64.0);
    float3 Lmerged = (prev.rgb * Wprev + LkScaled * wk) / max(Wnew, 1e-5);
    accumOut.write(float4(min(Lmerged, 60000.0), Wnew), gid);
}
