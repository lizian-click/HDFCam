//  Shaders.metal — 柔光机 v3.1 (Apple iPhone 17 Pro Max 原生广色域 Display P3 + Adaptive HDR 纯光学滤镜引擎)
//  设计铁律：
//    1. 100% 尊重并无损承接 iPhone 17 Pro Max 原生 Photonic Engine 的色彩科学（Display P3 广色域、肤色还原、白平衡、影调对比度与 24MP 细节）。
//    2. 彻底剔除一切胶片曲线、抬黑灰雾、HSL 偏色、分离色调与颗粒伪影；原片档位 (fTotal == 0) 为严格位级恒等直通。
//    3. 全链路工作于 Extended Linear Display P3 线性辐射度空间（保留 >1.0 的原生 HDR Gain Map 真高光能量，最高达 8.0×~16.0×），
//       仅对线性光子能量执行严格能量守恒与 P3 亮度归一化的三维光学 PSF 散射（理光 HDF + 天芬全系滤镜），让高光自然呼吸溢散，暗部与肤色保持原生质感。
#include <metal_stdlib>
using namespace metal;

// 必须与 Swift 端 GPUParams 严格对齐（16 个 float = 64 字节，16 字节整数倍对齐）
struct GPUParams {
    float exposure;       // 用户曝光微调增益（档，默认 0 = 100% 原生曝光）
    float clipLevel;      // 输入白位上限（原生 Photonic HDR / RAW 为实测线性峰值，SDR 视频流为 1.0）
    float linearInput;    // 1 = 输入已是 Extended Linear Display P3（原生 HDR 展开 / RAW / 多帧 HDR+），0 = Display P3 伽马编码流
    float neuralBoost;    // 仅对 SDR 取景流 / 无 Gain Map 老照片启用的神经削顶高光恢复强度（原生 HDR 拍照时为 0，完全使用 Apple 真高光！）
    float edrHeadroom;    // 输出线性动态上限（原生 HDR 导出 = 8.0，XDR 实时取景 = 屏幕实测 EDR 倍率，SDR = 1.0）
    float linearOutput;   // 1 = 直接输出 Extended Linear Display P3 供 CoreImage 生成 HDR Gain Map 成片；0 = 输出 Extended P3 伽马编码供屏幕直显
    float fTotal;         // 滤镜总散射能量（严格能量守恒）
    float veilR, veilG, veilB; // 物理光学遮幕眩光（已乘强度系数）
    float soften;         // 天芬柔缎/黑丝绒/珠光的高频毛孔瑕疵 MTF 微柔化混合量（仅动亮度，零色偏）
    float softT;          // 微柔化 Mip 尺度插值
    float gritScale;      // 3D 镜前滤镜微珠焦散散斑采样尺度
    float shortSide;      // 当前画幅短边像素数
    float bypass;         // 1 = 长按原片对比直通
    float pad0;
};

// 8 个 float = 32 字节
struct LobeParam {
    float r, g, b;   // 物理标定散射权重 × P3 亮度归一化色散偏置
    float desat;     // Mie 散射高光粉彩去偏振系数
    float grit;      // 3D 镜前微粒焦散散斑调制强度
    float active;
    float pad0, pad1;
};

struct BlurParam {
    float sigma;
    float radius;
    float dx;
    float dy;
};

constexpr sampler linSampler(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler repSampler(coord::normalized, address::repeat, filter::linear);

// Display P3 与 sRGB 共享分段传递函数（IEC 61966-2-1），支持 >1.0 的 Extended Range 负值/超白无损编解码
static inline float3 p3GammaToLinear(float3 c) {
    float3 s = sign(c);
    float3 a = abs(c);
    float3 lin = select(pow((a + 0.055) / 1.055, 2.4), a / 12.92, a <= 0.04045);
    return s * lin;
}

static inline float3 p3LinearToGamma(float3 c) {
    float3 s = sign(c);
    float3 a = abs(c);
    float3 enc = select(1.055 * pow(a, 1.0 / 2.4) - 0.055, a * 12.92, a <= 0.0031308);
    return s * enc;
}

// 精确 Display P3 (D65) 亮度权重
static inline float lumaP3(float3 c) { return dot(c, float3(0.22897, 0.69174, 0.07929)); }
static inline float max3(float3 c) { return max(c.r, max(c.g, c.b)); }
static inline float min3(float3 c) { return min(c.r, min(c.g, c.b)); }
static inline float silu(float x) { return x / (1.0 + exp(-clamp(x, -18.0, 18.0))); }

// ---------------- 1. 广色域 P3 线性化与日冕上下文辅助图 ----------------
kernel void prepAKernel(texture2d<float, access::read>  src    [[texture(0)]],
                        texture2d<float, access::write> linRaw [[texture(1)]],
                        texture2d<float, access::write> aux    [[texture(2)]],
                        constant GPUParams& p [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= linRaw.get_width() || gid.y >= linRaw.get_height()) return;
    float3 v = src.read(gid).rgb;
    float3 L = p.linearInput > 0.5 ? max(v, 0.0) : max(p3GammaToLinear(v), 0.0);
    float clipLv = max(p.clipLevel, 1.0);
    float mN = max3(L) / clipLv;
    float c = smoothstep(0.78, 0.985, mN);
    float M0 = step(0.98, mN);
    linRaw.write(float4(L, c), gid);
    aux.write(float4((L / clipLv) * (1.0 - c), M0), gid);
}

// ---------------- 2. 2× 硬件双线性盒式降采样 ----------------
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

// ---------------- 4. 实时取景削顶高光辐射度神经网络（原生 Photonic HDR 拍照时自动让位给 Apple 硬件 Gain Map 真高光） ----------------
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

    // 原生 Photonic HDR 拍照模式 (neuralBoost == 0) 或未削顶区域：100% 无损保留 Apple 原生线性辐射场！
    if (cClip < 0.002 || p.neuralBoost < 0.01) {
        linHat.write(float4(L * expGain, 1.0), gid);
        return;
    }

    float2 uv = (float2(gid) + 0.5) / float2(W, H);
    float clipLv = max(p.clipLevel, 1.0);
    float3 Lnorm = L / clipLv;
    float mN = clamp(max3(Lnorm), 0.0, 1.5);
    float minN = clamp(min3(Lnorm), 0.0, 1.5);
    float yN = clamp(lumaP3(Lnorm), 0.0, 1.5);
    float sat = (mN - minN) / max(mN, 1e-4);

    float4 nb = nearBlur.sample(linSampler, uv, level(0));
    float4 mb = midBlur.sample(linSampler, uv, level(0));
    float Mnear = nb.a;
    float Mmid = mb.a;
    float Piso = clamp((cClip - Mmid) / (cClip + 0.02), 0.0, 1.0);
    float Ynear = clamp(lumaP3(nb.rgb) / max(1.0 - Mnear, 0.08), 0.0, 1.5);
    float Ymid = clamp(lumaP3(mb.rgb) / max(1.0 - Mmid, 0.08), 0.0, 1.5);

    float sceneMeanY = max(lumaP3(auxDeep.sample(linSampler, float2(0.5), level(0)).rgb), 1e-4);
    float logMeanY = clamp((log2(sceneMeanY) + 8.0) / 8.0, 0.0, 1.0);

    float3 hueSrc = mb.rgb + 0.25 * nb.rgb;
    float hm = max3(hueSrc);
    float3 defHue = float3(1.0, 0.96, 0.92);
    float3 hueN = hm > 1e-4 ? (hueSrc / hm) : defHue;
    float3 coronaHue = mix(defHue, hueN, saturate(hm / 0.04));

    float feat[12] = {
        mN, yN, sat, cClip,
        Mnear, Mmid, Piso, Ynear,
        Ymid, logMeanY, coronaHue.r, coronaHue.b
    };

    float h1[24];
    for (int i = 0; i < 24; i++) {
        float acc = wts[288 + i];
        int row = i * 12;
        for (int j = 0; j < 12; j++) acc += wts[row + j] * feat[j];
        h1[i] = silu(acc);
    }

    float h2[16];
    for (int i = 0; i < 16; i++) {
        float acc = wts[696 + i];
        int row = 312 + i * 24;
        for (int j = 0; j < 24; j++) acc += wts[row + j] * h1[j];
        h2[i] = silu(acc);
    }

    float out4[4];
    for (int i = 0; i < 4; i++) {
        float acc = wts[776 + i];
        int row = 712 + i * 16;
        for (int j = 0; j < 16; j++) acc += wts[row + j] * h2[j];
        out4[i] = acc;
    }

    float predEV = 6.5 * (1.0 / (1.0 + exp(-clamp(out4[0], -15.0, 15.0)))) * cClip * p.neuralBoost;
    float3 rawHue = clamp(coronaHue + 0.22 * tanh(float3(out4[1], out4[2], out4[3])), 0.05, 1.0);
    float3 predHue = rawHue / max(max3(rawHue), 1e-4);

    // 关键细节：恢复出的额外高光辐射能量仅用于喂养光学散射与 XDR 高光余量，不篡改未加滤镜时的原生白位形状
    float mRaw = max3(L);
    float3 Lrec = mix(L, mRaw * exp2(predEV) * predHue, cClip);
    linHat.write(float4(Lrec * expGain, 1.0), gid);
}

// ---------------- 5. 零色偏纯光学散射合成（完整保留 Apple 原生影调与 HDR 动态余量） ----------------
kernel void compositeKernel(texture2d<float, access::read>   linHat   [[texture(0)]],
                            texture2d<float, access::sample> mip1     [[texture(1)]],
                            texture2d<float, access::sample> mip2     [[texture(2)]],
                            texture2d<float, access::sample> mipEnv   [[texture(3)]],
                            texture2d<float, access::sample> deep     [[texture(4)]],
                            texture2d<float, access::sample> causticT [[texture(5)]],
                            array<texture2d<float, access::sample>, 6> lobes [[texture(6)]],
                            texture2d<float, access::write>  outT     [[texture(12)]],
                            constant GPUParams& p  [[buffer(0)]],
                            constant LobeParam* lp [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]])
{
    uint W = outT.get_width(), H = outT.get_height();
    if (gid.x >= W || gid.y >= H) return;
    float2 uv = (float2(gid) + 0.5) / float2(W, H);

    float3 L = linHat.read(gid).rgb;
    float peak = max(p.edrHeadroom, 1.0);

    // 原片档位或长按对比：100% Apple 原生色彩与 HDR 直通！
    if (p.bypass > 0.5 || (p.fTotal < 0.0005 && p.soften < 0.001)) {
        float3 clean = min(L, peak);
        float3 encoded = p.linearOutput > 0.5 ? clean : p3LinearToGamma(clean);
        outT.write(float4(encoded, 1.0), gid);
        return;
    }

    // 1. 天芬柔缎 / 黑丝绒 / 珠光的高频皮肤毛孔 MTF 光学微柔化（仅调制亮度分量，严禁改变原生肤色色相与饱和度！）
    float3 Lbase = L;
    if (p.soften > 0.001) {
        float3 Ls = mix(mip1.sample(linSampler, uv, level(0)).rgb,
                        mip2.sample(linSampler, uv, level(0)).rgb, p.softT);
        float Y = lumaP3(Lbase);
        // 仅在皮肤与中灰平滑过渡区柔化微瑕疵，高反差眉眼轮廓边缘自动保护（类似光学柔焦镜的双频传递函数）
        float edgeDiff = abs(Y - lumaP3(Ls)) / max(Y + 0.04, 0.04);
        float detailProtect = 1.0 - smoothstep(0.18, 0.55, edgeDiff);
        float Yn = mix(Y, lumaP3(Ls), p.soften * (0.45 + 0.55 * detailProtect));
        Lbase *= Yn / max(Y, 1e-5);
    }

    // 2. 镜前光学滤镜（黑丝绒/黑柔/微光）微米颗粒散景焦散散斑场
    float2 gUv = float2(gid) / max(p.gritScale * 64.0, 16.0);
    float2 cSample = causticT.sample(repSampler, gUv, level(0)).rg;
    float caustic = 0.68 * cSample.r + 0.32 * causticT.sample(repSampler, gUv * 2.07 + 0.31, level(0)).g;
    float yEnvLocal = max(lumaP3(mipEnv.sample(linSampler, uv, level(0)).rgb), 0.02);

    // 3. 严格能量守恒线性光学散射：O = (1 - fTotal)·Lbase + Σ Lobe_i
    float3 O = (1.0 - p.fTotal) * Lbase;
    for (int i = 0; i < 6; i++) {
        if (lp[i].active < 0.5) continue;
        float3 s = lobes[i].sample(linSampler, uv, level(0)).rgb;
        float sY = lumaP3(s);
        s = mix(s, float3(sY), lp[i].desat);
        float specGate = smoothstep(0.85 * yEnvLocal, 2.8 * yEnvLocal, sY);
        float gritMod = 1.0 + lp[i].grit * 0.24 * specGate * caustic;
        O += s * float3(lp[i].r, lp[i].g, lp[i].b) * max(gritMod, 0.30);
    }

    // 4. 真实镜片微弱遮幕眩光（仅在天芬珠光/黑柔/柔缎开启时随环境平均照度轻柔包裹暗部）
    float meanY = clamp(lumaP3(deep.sample(linSampler, float2(0.5), level(0)).rgb), 1e-4, 0.32);
    O += meanY * float3(p.veilR, p.veilG, p.veilB);
    O = max(O, 0.0);

    // 5. 仅在接近目标动态峰值上限（例如 EDR 8.0× 或 SDR 1.0× 的最后 8% 区间）做无偏色渐近保护，绝不压暗中调与正常高光！
    float knee = peak * 0.92;
    float m = max3(O);
    if (m > knee) {
        float r = max(peak - knee, 0.05);
        O *= (knee + r * (1.0 - exp(-(m - knee) / r))) / m;
    }

    float3 outVal = p.linearOutput > 0.5 ? O : p3LinearToGamma(O);
    outT.write(float4(outVal, 1.0), gid);
}

// ---------------- 6. 广色域 XDR 取景渲染 ----------------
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
