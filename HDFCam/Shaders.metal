//  Shaders.metal — 柔光机 v3.0 (HDR+ 物理三维光路散射 + 轻量神经高光恢复引擎)
//  管线：
//    1. prepAKernel           : 输入线性化（或接收 HDR+ 已合成线性辐射场）+ 削顶掩膜与未饱和日冕色度图
//    2. downBox / blurKernel  : 多尺度 Mip 金字塔（0.45%H 近场日冕 + 1.60%H 中场日冕 + 全局测光）
//    3. neuralHighlightKernel : 12 → 24 → 16 → 4 (SiLU) 轻量神经网络，实时取景 60fps 恢复削顶灯芯真实 log2 辐射度与色度；
//                               在 HDR+ 多帧合成模式下，仅对连 -3.8EV 最暗包围帧都饱和的极值灯丝做无缝残余延展
//    4. 3D 光学 PSF 卷积      : 基于实拍影棚配对样张可微反演标定的多瓣散射核（HDF 光瞳光圈耦合 / 黑丝绒 / 珠光 / 微光 / 黑柔）
//                               + 镜前颗粒滤镜的高光散景焦散微散斑调制（Bokeh Micro-Caustic Grit）
//    5. compositeKernel       : 能量守恒散射合成 → HDR+ 双尺度保边局部动态范围压缩（LTM）→ 色彩比保持高光肩部（支持 XDR EDR）
//                               → 胶片曲线 / 分离色调 / 人像 HSL → 对数域三维卤化银颗粒
#include <metal_stdlib>
using namespace metal;

// 必须与 Swift 端 GPUParams 字段顺序与内存对齐 100% 一致（全部 32-bit float，共 36 个 = 144 字节）
struct GPUParams {
    float exposure;       // 线性曝光增益（档）
    float clipLevel;      // 输入传感器满井白位（SDR = 1.0，HDR+ 多帧合成 = maxBracketRatio 如 13.93）
    float linearInput;    // 1 = 输入已是 HDR+ / RAW 真实线性辐射场，0 = SDR 视频取景或 8-bit 导入图
    float pointBoost;     // 神经高光能量用户微调倍率（默认 1.0）
    float hdrLtmAmt;      // HDR+ 保边局部动态压缩强度（HDR+ 拍照默认 0.45，单帧预览默认 0.18）
    float edrHeadroom;    // 输出峰值白位（SDR 成片 = 1.0，iPhone 17 Pro Max XDR 取景 = 2.0）
    float fTotal;         // 总散射能量（严格能量守恒）
    float veil;           // 遮幕眩光主开关
    float veilR, veilG, veilB;
    float soften;         // 皮肤/精细纹理 MTF 微柔化混合量
    float softT;          // 微柔化 Mip 尺度插值
    float gritScale;      // 3D 镜前滤镜微珠焦散散斑纹素比例
    float curveAmt;       // 胶片影调曲线混合度
    float wbWarm;         // 白平衡冷暖（1 ≈ +200K）
    float splitAmt;       // 分离色调强度
    float hslAmt;         // 人像肤色与环境色 HSL 调整强度
    float grainAmt;       // 卤化银颗粒峰值强度（EV）
    float grainTexPerPx;  // 颗粒纹理每像素采样步长
    float grainChroma;    // 彩色乳剂颗粒比例
    float grainOffX, grainOffY, grainRot;
    float halThresh;      // CineStill 胶片红晕触发阈值
    float halCore;        // 红晕中心抑制系数
    float shoulderKnee;   // 色彩保持高光肩部膝点
    float bw;             // 1 = 黑白胶片
    float shortSide;      // 当前渲染短边像素数
    float bypass;         // 1 = 长按原片直通对比
    float pad0, pad1;
};

// 全部 32-bit float（8 个 = 32 字节）
struct LobeParam {
    float r, g, b;   // 物理标定散射能量 × 光谱色散偏置
    float desat;     // Mie 散射去偏振/去饱和系数
    float grit;      // 3D 镜前微粒焦散散斑强度（黑丝绒/黑柔/微光星点）
    float mode;      // 0 = 光学滤镜散射瓣，2 = 胶片防光晕层反射红晕
    float active;
    float pad;
};

struct BlurParam {
    float sigma;
    float radius;
    float dx;
    float dy;
};

constexpr sampler linSampler(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler repSampler(coord::normalized, address::repeat, filter::linear);

static inline float3 srgbToLinear(float3 c) {
    c = clamp(c, 0.0, 1.0);
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

static inline float3 linearToExtendedSrgb(float3 c, float maxHeadroom) {
    c = clamp(c, 0.0, maxHeadroom);
    float3 base = select(1.055 * pow(max(c, 0.0), 1.0 / 2.4) - 0.055, c * 12.92, c <= 0.0031308);
    return clamp(base, 0.0, pow(maxHeadroom, 1.0 / 2.2));
}

static inline float luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
static inline float max3(float3 c) { return max(c.r, max(c.g, c.b)); }
static inline float min3(float3 c) { return min(c.r, min(c.g, c.b)); }
static inline float silu(float x) { return x / (1.0 + exp(-clamp(x, -18.0, 18.0))); }

// ---------------- 1. 线性化与日冕特征辅助图 ----------------
kernel void prepAKernel(texture2d<float, access::read>  src    [[texture(0)]],
                        texture2d<float, access::write> linRaw [[texture(1)]],
                        texture2d<float, access::write> aux    [[texture(2)]],
                        constant GPUParams& p [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= linRaw.get_width() || gid.y >= linRaw.get_height()) return;
    float3 v = src.read(gid).rgb;
    float3 L = p.linearInput > 0.5 ? max(v, 0.0) : srgbToLinear(v);
    float mN = max3(L) / max(p.clipLevel, 1e-3);
    float c = smoothstep(0.75, 0.98, mN);
    float M0 = step(0.975, mN);
    linRaw.write(float4(L, c), gid);
    // aux.rgb 保存未削顶邻域真实色度能量（按 clipLevel 归一化到 [0,1]），aux.a 保存硬削顶掩膜
    aux.write(float4((L / max(p.clipLevel, 1e-3)) * (1.0 - c), M0), gid);
}

// ---------------- 2. 2× 盒式硬件双线性降采样 ----------------
kernel void downBoxKernel(texture2d<float, access::sample> src [[texture(0)]],
                          texture2d<float, access::write>  dst [[texture(1)]],
                          uint2 gid [[thread_position_in_grid]])
{
    uint w = dst.get_width(), h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    dst.write(src.sample(linSampler, uv, level(0)), gid);
}

// ---------------- 3. 可分离高斯卷积 ----------------
kernel void blurKernel(texture2d<float, access::read>  src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       constant BlurParam& b [[buffer(0)]],
                       uint2 gid [[thread_position_in_grid]])
{
    int w = int(dst.get_width()), h = int(dst.get_height());
    if (int(gid.x) >= w || int(gid.y) >= h) return;
    int R = int(b.radius);
    float inv = 1.0 / (2.0 * b.sigma * b.sigma);
    float4 sum = 0.0;
    float wsum = 0.0;
    int2 dir = int2(int(b.dx), int(b.dy));
    for (int i = -R; i <= R; i++) {
        int2 q = clamp(int2(gid) + dir * i, int2(0), int2(w - 1, h - 1));
        float wt = exp(-float(i * i) * inv);
        sum += src.read(uint2(q)) * wt;
        wsum += wt;
    }
    dst.write(sum / wsum, gid);
}

// ---------------- 4. 轻量神经网络削顶高光辐射度 & 色度恢复（12 → 24 → 16 → 4 SiLU MLP） ----------------
// 权重布局（共 780 floats，常驻 L1 常量缓存）：
//   W1[24×12]: 0..<288,  B1[24]: 288..<312
//   W2[16×24]: 312..<696, B2[16]: 696..<712
//   W3[4×16]:  712..<776, B3[4]:  776..<780
kernel void neuralHighlightKernel(texture2d<float, access::read>   linRaw   [[texture(0)]],
                                  texture2d<float, access::sample> nearBlur [[texture(1)]],
                                  texture2d<float, access::sample> midBlur  [[texture(2)]],
                                  texture2d<float, access::sample> auxDeep  [[texture(3)]],
                                  texture2d<float, access::write>  linHat   [[texture(4)]],
                                  constant GPUParams& p [[buffer(0)]],
                                  constant float* wts   [[buffer(1)]],
                                  uint2 gid [[thread_position_in_grid]])
{
    uint W = linHat.get_width(), H = linHat.get_height();
    if (gid.x >= W || gid.y >= H) return;

    float4 raw = linRaw.read(gid);
    float3 L = raw.rgb;
    float cClip = raw.a;
    float expGain = exp2(p.exposure);

    // 未接近传感器满井削顶的像素（含 HDR+ 已用欠曝帧完整还原的 < 0.75*clipLevel 真实高光！）100% 物理线性无损直通，跳过 MLP 计算！
    if (cClip < 0.002 || p.pointBoost < 0.01) {
        linHat.write(float4(L * expGain, 1.0), gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5) / float2(W, H);
    float clipLv = max(p.clipLevel, 1e-3);
    float3 Lnorm = L / clipLv;
    float mN = clamp(max3(Lnorm), 0.0, 1.5);
    float minN = clamp(min3(Lnorm), 0.0, 1.5);
    float yN = clamp(luma(Lnorm), 0.0, 1.5);
    float sat = (mN - minN) / max(mN, 1e-4);

    float4 nb = nearBlur.sample(linSampler, uv, level(0));
    float4 mb = midBlur.sample(linSampler, uv, level(0));
    float Mnear = nb.a;
    float Mmid = mb.a;
    float Piso = clamp((cClip - Mmid) / (cClip + 0.02), 0.0, 1.0);
    float Ynear = clamp(luma(nb.rgb) / max(1.0 - Mnear, 0.08), 0.0, 1.5);
    float Ymid = clamp(luma(mb.rgb) / max(1.0 - Mmid, 0.08), 0.0, 1.5);

    float sceneMeanY = max(luma(auxDeep.sample(linSampler, float2(0.5), level(0)).rgb), 1e-4);
    float logMeanY = clamp((log2(sceneMeanY) + 8.0) / 8.0, 0.0, 1.0);

    float3 hueSrc = mb.rgb + 0.25 * nb.rgb;
    float hm = max3(hueSrc);
    float3 defHue = float3(1.0, 0.94, 0.86);
    float3 hueN = hm > 1e-4 ? (hueSrc / hm) : defHue;
    float3 coronaHue = mix(defHue, hueN, saturate(hm / 0.04));

    // 组装与 PyTorch 训练位级一致的 12 维多尺度光学上下文特征向量
    float feat[12] = {
        mN, yN, sat, cClip,
        Mnear, Mmid, Piso, Ynear,
        Ymid, logMeanY, coronaHue.r, coronaHue.b
    };

    // Layer 1: 12 -> 24 + SiLU
    float h1[24];
    for (int i = 0; i < 24; i++) {
        float acc = wts[288 + i];
        int row = i * 12;
        for (int j = 0; j < 12; j++) {
            acc += wts[row + j] * feat[j];
        }
        h1[i] = silu(acc);
    }

    // Layer 2: 24 -> 16 + SiLU
    float h2[16];
    for (int i = 0; i < 16; i++) {
        float acc = wts[696 + i];
        int row = 312 + i * 24;
        for (int j = 0; j < 24; j++) {
            acc += wts[row + j] * h1[j];
        }
        h2[i] = silu(acc);
    }

    // Layer 3: 16 -> 4
    float out4[4];
    for (int i = 0; i < 4; i++) {
        float acc = wts[776 + i];
        int row = 712 + i * 16;
        for (int j = 0; j < 16; j++) {
            acc += wts[row + j] * h2[j];
        }
        out4[i] = acc;
    }

    // 若输入已是 HDR+ 多帧合成真高光（clipLevel > 2.0），残余延展幅度自动收敛为平滑封顶保护
    float hdrDamp = p.linearInput > 0.5 ? (1.0 / (1.0 + 0.25 * log2(max(clipLv, 1.0)))) : 1.0;
    float predEV = 8.0 * (1.0 / (1.0 + exp(-clamp(out4[0], -15.0, 15.0)))) * cClip * p.pointBoost * hdrDamp;

    float3 rawHue = clamp(coronaHue + 0.25 * tanh(float3(out4[1], out4[2], out4[3])), 0.05, 1.0);
    float3 predHue = rawHue / max(max3(rawHue), 1e-4);

    float mRaw = max3(L);
    float3 Lrec = mix(L, mRaw * exp2(predEV) * predHue, cClip);
    linHat.write(float4(Lrec * expGain, 1.0), gid);
}

// ---------------- 工具：色彩与胶片响应函数 ----------------
static inline float3 rgb2hsv(float3 c) {
    float4 K = float4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    float4 p = mix(float4(c.bg, K.wz), float4(c.gb, K.xy), step(c.b, c.g));
    float4 q = mix(float4(p.xyw, c.r), float4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    float e = 1.0e-10;
    return float3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

static inline float3 hsv2rgb(float3 c) {
    float3 p = abs(fract(c.xxx + float3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(float3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}

static inline float hueDist(float a, float b) {
    float d = fmod(abs(a - b), 360.0);
    return min(d, 360.0 - d);
}

static inline float filmCurve(float x) {
    const float xs[7] = { 0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0 };
    const float ys[7] = { 0.032, 0.112, 0.254, 0.520, 0.762, 0.878, 0.960 };
    x = clamp(x, 0.0, 1.0);
    for (int i = 0; i < 6; i++) {
        if (x <= xs[i + 1]) {
            float t = (x - xs[i]) / (xs[i + 1] - xs[i]);
            return mix(ys[i], ys[i + 1], t);
        }
    }
    return ys[6];
}

static inline float grainCurve(float y) {
    const float xs[8] = { 0.0, 0.02, 0.08, 0.18, 0.35, 0.60, 0.85, 1.0 };
    const float ys[8] = { 0.48, 0.68, 1.00, 0.95, 0.75, 0.50, 0.28, 0.12 };
    y = clamp(y, 0.0, 1.0);
    for (int i = 0; i < 7; i++) {
        if (y <= xs[i + 1]) {
            float t = (y - xs[i]) / (xs[i + 1] - xs[i]);
            return mix(ys[i], ys[i + 1], t);
        }
    }
    return ys[7];
}

// ---------------- 5. 物理光学散射合成 + HDR+ 保边局部色调映射 + 胶片精修 ----------------
kernel void compositeKernel(texture2d<float, access::read>   linHat [[texture(0)]],
                            texture2d<float, access::sample> mip1   [[texture(1)]],
                            texture2d<float, access::sample> mip2   [[texture(2)]],
                            texture2d<float, access::sample> mipEnv [[texture(3)]],
                            texture2d<float, access::sample> deep   [[texture(4)]],
                            texture2d<float, access::sample> grainT [[texture(5)]],
                            array<texture2d<float, access::sample>, 7> lobes [[texture(6)]],
                            texture2d<float, access::write>  outT   [[texture(13)]],
                            constant GPUParams& p  [[buffer(0)]],
                            constant LobeParam* lp [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]])
{
    uint W = outT.get_width(), H = outT.get_height();
    if (gid.x >= W || gid.y >= H) return;
    float2 uv = (float2(gid) + 0.5) / float2(W, H);

    float3 L = linHat.read(gid).rgb;

    // 长按原片直通对比（仅保留基础线性色调映射，跳过一切滤镜与胶片）
    if (p.bypass > 0.5) {
        float m0 = max3(L);
        float knee0 = 0.82;
        if (m0 > knee0) {
            float r0 = p.edrHeadroom - knee0;
            L *= (knee0 + r0 * (1.0 - exp(-(m0 - knee0) / max(r0, 0.1)))) / m0;
        }
        outT.write(float4(linearToExtendedSrgb(L, p.edrHeadroom), 1.0), gid);
        return;
    }

    // 1. 皮肤 / 高频数码锐度 MTF 微柔化（仅调制亮度通道，保护色彩边缘）
    if (p.soften > 0.001) {
        float3 Ls = mix(mip1.sample(linSampler, uv, level(0)).rgb,
                        mip2.sample(linSampler, uv, level(0)).rgb, p.softT);
        float Y = luma(L);
        float Yn = mix(Y, luma(Ls), p.soften);
        L *= Yn / max(Y, 1e-5);
    }

    // 2. 3D 镜前光学滤镜高光散景焦散微散斑采样（从预烘焙布尔微珠场 A 通道双尺度采样，仅在点光源日冕/虚化光斑区激活）
    float2 gUv = float2(gid) / max(p.gritScale * 64.0, 16.0);
    float caustic = 0.70 * grainT.sample(repSampler, gUv, level(0)).a
                  + 0.30 * grainT.sample(repSampler, gUv * 2.13 + 0.37, level(0)).a;
    float yEnvLocal = max(luma(mipEnv.sample(linSampler, uv, level(0)).rgb), 0.02);

    // 3. 严格能量守恒多瓣物理光学散射卷积合成：O = (1 - f_total)·L + Σ Lobe_i
    float3 O = (1.0 - p.fTotal) * L;
    for (int i = 0; i < 7; i++) {
        if (lp[i].active < 0.5) continue;
        float3 s = lobes[i].sample(linSampler, uv, level(0)).rgb;
        if (lp[i].mode < 1.0) {
            float sY = luma(s);
            s = mix(s, float3(sY), lp[i].desat);
            // 仅在局部光瓣能量显著高于环境底光（即散景光斑 Bokeh Disc 与强点光源光晕区）施加 3D 微粒焦散调制，平场墙面零噪点
            float specGate = smoothstep(0.8 * yEnvLocal, 2.8 * yEnvLocal, sY);
            float gritMod = 1.0 + lp[i].grit * 0.28 * specGate * caustic;
            O += s * float3(lp[i].r, lp[i].g, lp[i].b) * max(gritMod, 0.25);
        } else {
            // CineStill 800T 防光晕层去除后的胶片片基反射红晕
            float hY = max(luma(s) - p.halThresh, 0.0);
            float core = smoothstep(p.halThresh, p.halThresh * 4.0, luma(L));
            O += float3(lp[i].r, lp[i].g, lp[i].b) * hY * (1.0 - p.halCore * core);
        }
    }

    // 4. 光学遮幕眩光（Veiling Glare：珠光与微光的柔和暗部空气感来源）
    float meanY = max(luma(deep.sample(linSampler, float2(0.5), level(0)).rgb), 1e-4);
    O += p.veil * min(meanY, 0.35) * float3(p.veilR, p.veilG, p.veilB);

    // 5. HDR+ 保边双尺度局部动态范围映射（在物理散射发生之后压缩动态范围，保留光晕层次与暗部细节！）
    if (p.hdrLtmAmt > 0.005) {
        float yPix = max(luma(O), 1e-5);
        float yFineEnv = max(luma(mip2.sample(linSampler, uv, level(0)).rgb), 1e-4);
        float yCoarseEnv = max(yEnvLocal, 1e-4);
        float yBase = sqrt(yFineEnv * yCoarseEnv); // 几何平均双尺度包络，抑制光晕反相黑边
        // 将大光比包络向场景中灰温和聚拢：亮窗/路灯核心收回层次，逆光暗部轻柔托起
        float targetPivot = clamp(meanY * 1.45, 0.06, 0.24);
        float logRatio = log2(yBase / targetPivot);
        // 高光包络压缩力度强于暗部提亮力度，保证理光 HDF / 黑丝绒的暗部深邃感不被冲灰
        float compressSlope = logRatio > 0.0 ? (-0.42 * p.hdrLtmAmt) : (-0.20 * p.hdrLtmAmt);
        float ltmGain = exp2(clamp(logRatio * compressSlope, -3.2, 1.1));
        O *= ltmGain;
    }

    // 6. 白平衡色温偏置
    O *= float3(1.0 + 0.03 * p.wbWarm, 1.0, 1.0 - 0.04 * p.wbWarm);
    O = max(O, 0.0);

    // 7. 色彩比严格保持的高光肩部滚落（支持 SDR=1.0 成片与 XDR=2.0 实时取景）
    float peakWhite = max(p.edrHeadroom, 1.0);
    float knee = min(p.shoulderKnee, peakWhite - 0.08);
    float m = max3(O);
    if (m > knee) {
        float r = peakWhite - knee;
        O *= (knee + r * (1.0 - exp(-(m - knee) / r))) / m;
    }

    // 在 [0, 1] SDR 区间应用胶片曲线/分离色调/HSL，超出 1.0 的 EDR 峰值高光线性叠加保留荧光呼吸感
    float3 O_sdr = min(O, 1.0);
    float3 O_edrExtra = max(O - 1.0, 0.0);
    float3 c = linearToExtendedSrgb(O_sdr, 1.0);

    if (p.curveAmt > 0.001) {
        float3 cf = float3(filmCurve(c.r), filmCurve(c.g), filmCurve(c.b));
        c = mix(c, cf, p.curveAmt);
    }

    if (p.splitAmt > 0.001) {
        float Y = luma(c);
        float ws = 1.0 - smoothstep(0.0, 0.45, Y);
        float wh = smoothstep(0.55, 1.0, Y);
        c += p.splitAmt * (ws * float3(-0.0437, 0.0113, 0.0163) + wh * float3(0.0155, -0.0012, -0.0345));
        c = clamp(c, 0.0, 1.0);
    }

    if (p.hslAmt > 0.001) {
        float3 hsv = rgb2hsv(c);
        float hd = hsv.x * 360.0;
        const float4 bands[5] = {
            float4(0.0,   25.0,  1.0, -0.03),
            float4(30.0,  25.0,  0.0, -0.05),
            float4(60.0,  25.0, -2.4, -0.10),
            float4(120.0, 45.0, -4.5, -0.20),
            float4(220.0, 40.0, -2.4, -0.10)
        };
        const float lum[5] = { 0.0, 0.04, 0.0, -0.02, 0.0 };
        float dh = 0.0, ds = 0.0, dv = 0.0;
        for (int i = 0; i < 5; i++) {
            float w = max(0.0, 1.0 - hueDist(hd, bands[i].x) / bands[i].y);
            dh += w * bands[i].z; ds += w * bands[i].w; dv += w * lum[i];
        }
        hsv.x = fract((hd + dh * p.hslAmt) / 360.0 + 1.0);
        hsv.y = saturate(hsv.y * (1.0 + ds * p.hslAmt));
        hsv.z = saturate(hsv.z * (1.0 + dv * p.hslAmt * hsv.y));
        c = hsv2rgb(hsv);
    }

    if (p.bw > 0.5) {
        c = float3(luma(c));
        O_edrExtra = float3(luma(O_edrExtra));
    }

    // 8. 对数域三维布尔卤化银颗粒
    if (p.grainAmt > 0.0001) {
        float2 q = float2(gid) * p.grainTexPerPx + float2(p.grainOffX, p.grainOffY);
        if (p.grainRot > 0.5) q = float2(q.y, -q.x);
        float3 n = 0.60 * grainT.sample(repSampler, q / 512.0, level(0)).rgb
                 + 0.30 * grainT.sample(repSampler, (q * 0.5 + 137.0) / 512.0, level(0)).rgb
                 + 0.10 * grainT.sample(repSampler, (q * 0.25 + 291.0) / 512.0, level(0)).rgb;
        n /= 0.678;
        float3 chroma = float3(n.y, -0.5 * n.y + 0.866 * n.z, -0.5 * n.y - 0.866 * n.z);
        float3 nrgb = n.x + p.grainChroma * (1.0 - p.bw) * chroma;
        float sigma = grainCurve(luma(c)) * p.grainAmt;
        float3 lin = (srgbToLinear(c) + O_edrExtra) * exp2(sigma * nrgb);
        outT.write(float4(linearToExtendedSrgb(lin, peakWhite), 1.0), gid);
    } else {
        float3 finalOut = peakWhite > 1.01 ? linearToExtendedSrgb(srgbToLinear(c) + O_edrExtra, peakWhite) : c;
        outT.write(float4(finalOut, 1.0), gid);
    }
}

// ---------------- 6. XDR / SDR 自适应等比取景绘制 ----------------
struct VOut { float4 pos [[position]]; float2 uv; };

vertex VOut previewVertex(uint vid [[vertex_id]], constant float2& scale [[buffer(0)]]) {
    const float2 pos[4] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1) };
    const float2 uvs[4] = { float2(0, 1),   float2(1, 1),  float2(0, 0),  float2(1, 0) };
    VOut o;
    o.pos = float4(pos[vid] * scale, 0.0, 1.0);
    o.uv = uvs[vid];
    return o;
}

fragment float4 previewFragment(VOut in [[stage_in]], texture2d<float> tex [[texture(0)]]) {
    return float4(tex.sample(linSampler, in.uv).rgb, 1.0);
}
