//  Shaders.metal — 柔光机 v3.1 (经 Gemini × Claude 联合审计修复版)
//  修复要点：
//    1. H1/H2/H3: 拍照路径直接输出 Extended Linear Display P3 线性 HDR 纹理，交由 iOS 18 CoreImage CIToneMapHeadroom + .hdrImage
//                 统一重算数学自洽的 SDR 底图与 ISO 21496-1 自适应增益图，彻底根除双重增益与 ProRAW HDR 截断。
//    2. H4: 实时取景 MLP 高光恢复上限收敛至 +3.0 EV（8× 线性余量，对齐 Apple 照片典型 HDR Headroom），消除取景与成片光晕落差；
//           新增 inputIsSRGB 标志与精确 CIE sRGB→Display P3 3×3 矩阵，兼容非 P3 视频缓冲；取景 EDR 动态读取屏幕真实余量。
//    3. M1/M3/S2: 移除粘贴在屏幕坐标上的固定焦散噪声纹理（根除 50px 混叠网格与摇镜头脏屏感）；
//                 遮幕眩光能量严格从核心直通权重中扣除（fCore + fScatter + fVeil === 1.0）；
//                 柔化改为基于 %H 短边比例的独立高斯槽位（预览与 24MP 成片尺度一致）；
//                 bypass 分支直接读取未乘曝光增益的原始输入；拍照路径跳过无用的全尺寸 aux 写入。
#include <metal_stdlib>
using namespace metal;

// 与 Swift 端 GPUParams 严格对齐（16 个 float = 64 字节）
struct GPUParams {
    float exposure;       // 线性曝光微调（档）
    float clipLevel;      // 输入白位上限（SDR 流 = 1.0，原生 HDR / ProRAW = 实测峰值）
    float linearInput;    // 1 = 输入已是线性域，0 = 伽马编码域
    float inputIsSRGB;    // 1 = 输入为 BT.709/sRGB 原色（需做 3×3 矩阵转 Display P3），0 = 已是 Display P3 原色
    float neuralBoost;    // >0 = 启用 MLP 恢复 8-bit 削顶高光（取景为 0.65，无增益图 SDR 导入为 0.75，原生 HDR / ProRAW 拍照为 0）
    float writeAux;       // 1 = 写出 aux 日冕辅助图，0 = 拍照无需 MLP 时跳过写入省带宽
    float edrHeadroom;    // 输出线性上限
    float linearOutput;   // 1 = 输出线性 P3（供 CoreImage 生成 HDR 增益图），0 = 输出扩展 P3 伽马（供屏幕直显）
    float fCore;          // 直通核心能量权重 = 1 - fScatter - fVeil（严格总能量守恒）
    float veilR, veilG, veilB; // 遮幕眩光系数
    float soften;         // 亮度柔化混合权重（使用 %H 尺度一致的独立高斯纹理 softTex）
    float bypass;         // 1 = 长按严格原片直通（不叠加数字曝光）
    float shortSide;      // 当前短边像素数
    float pad0;
};

// 与 Swift 端 LobeParam 严格对齐（8 个 float = 32 字节）
struct LobeParam {
    float r, g, b;   // 散射权重 × P3 亮度归一化色度
    float desat;     // 散射光去饱和度
    float active;
    float pad0, pad1, pad2;
};

struct BlurParam {
    float sigma;
    float radius;
    float dx;
    float dy;
};

constexpr sampler linSampler(coord::normalized, address::clamp_to_edge, filter::linear);

static inline float3 gammaToLinear(float3 c) {
    float3 s = sign(c);
    float3 a = abs(c);
    float3 lin = select(pow((a + 0.055) / 1.055, 2.4), a / 12.92, a <= 0.04045);
    return s * lin;
}

static inline float3 linearToGamma(float3 c) {
    float3 s = sign(c);
    float3 a = abs(c);
    float3 enc = select(1.055 * pow(a, 1.0 / 2.4) - 0.055, a * 12.92, a <= 0.0031308);
    return s * enc;
}

// CIE 精确 Linear sRGB (BT.709 D65) → Linear Display P3 (D65) 3×3 原色转换矩阵
static inline float3 srgbLinearToP3Linear(float3 c) {
    return float3(
        0.822462 * c.r + 0.177538 * c.g,
        0.033194 * c.r + 0.966806 * c.g,
        0.017083 * c.r + 0.072397 * c.g + 0.910520 * c.b
    );
}

static inline float lumaP3(float3 c) { return dot(c, float3(0.22897, 0.69174, 0.07929)); }
static inline float max3(float3 c) { return max(c.r, max(c.g, c.b)); }
static inline float min3(float3 c) { return min(c.r, min(c.g, c.b)); }
static inline float silu(float x) { return x / (1.0 + exp(-clamp(x, -18.0, 18.0))); }

// ---------------- 1. 广色域 P3 线性化 ----------------
kernel void prepAKernel(texture2d<float, access::read>  src    [[texture(0)]],
                        texture2d<float, access::write> linRaw [[texture(1)]],
                        texture2d<float, access::write> aux    [[texture(2)]],
                        constant GPUParams& p [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= linRaw.get_width() || gid.y >= linRaw.get_height()) return;
    float3 v = src.read(gid).rgb;
    float3 L = p.linearInput > 0.5 ? max(v, 0.0) : max(gammaToLinear(v), 0.0);
    if (p.inputIsSRGB > 0.5) {
        L = max(srgbLinearToP3Linear(L), 0.0);
    }

    float clipLv = max(p.clipLevel, 1.0);
    float mN = max3(L) / clipLv;
    float c = smoothstep(0.78, 0.985, mN);
    linRaw.write(float4(L, c), gid);

    if (p.writeAux > 0.5) {
        float M0 = step(0.98, mN);
        aux.write(float4((L / clipLv) * (1.0 - c), M0), gid);
    }
}

// ---------------- 2. 2× 盒式双线性降采样 ----------------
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

// ---------------- 4. 削顶高光辐射度恢复（取景器上限对齐 Apple 典型 Gain Map 余量 +3.0 EV = 8×，保证取景与成片一致） ----------------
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

    if (cClip < 0.002 || p.neuralBoost < 0.01 || p.writeAux < 0.5) {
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

    // 上限约束在 +3.0 EV（8.0× 线性辐射余量），与 Apple 原生照片 Gain Map 动态上限对齐，实现所见即所得
    float predEV = 3.0 * (1.0 / (1.0 + exp(-clamp(out4[0], -15.0, 15.0)))) * cClip * p.neuralBoost;
    float3 rawHue = clamp(coronaHue + 0.20 * tanh(float3(out4[1], out4[2], out4[3])), 0.05, 1.0);
    float3 predHue = rawHue / max(max3(rawHue), 1e-4);

    float mRaw = max3(L);
    float3 Lrec = mix(L, mRaw * exp2(predEV) * predHue, cClip);
    linHat.write(float4(Lrec * expGain, 1.0), gid);
}

static inline float3 applySoftKnee(float3 v, float peak) {
    float3 c = max(v, 0.0);
    float knee = max(peak * 0.85, 0.78);
    float m = max3(c);
    if (m > knee) {
        float r = max(peak - knee, 0.04);
        c *= (knee + r * (1.0 - exp(-(m - knee) / r))) / m;
    }
    return min(c, peak);
}

// ---------------- 5. 严格总能量守恒的纯光学散射合成 ----------------
kernel void compositeKernel(texture2d<float, access::read>   linRaw  [[texture(0)]],
                            texture2d<float, access::read>   linHat  [[texture(1)]],
                            texture2d<float, access::sample> softTex [[texture(2)]],
                            texture2d<float, access::sample> deep    [[texture(3)]],
                            array<texture2d<float, access::sample>, 6> lobes [[texture(4)]],
                            texture2d<float, access::write>  outT    [[texture(10)]],
                            constant GPUParams& p  [[buffer(0)]],
                            constant LobeParam* lp [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]])
{
    uint W = outT.get_width(), H = outT.get_height();
    if (gid.x >= W || gid.y >= H) return;
    float2 uv = (float2(gid) + 0.5) / float2(W, H);
    float peak = max(p.edrHeadroom, 1.0);

    // 长按对比：直接读取未乘数字曝光增益的 linRaw；仅当输入峰值超过当前屏幕余量时做色相保持软膝滚落
    if (p.bypass > 0.5) {
        float3 orig = max(linRaw.read(gid).rgb, 0.0);
        if (p.clipLevel > peak + 0.02) orig = applySoftKnee(orig, peak);
        float3 enc = p.linearOutput > 0.5 ? orig : linearToGamma(orig);
        outT.write(float4(enc, 1.0), gid);
        return;
    }

    float3 L = linHat.read(gid).rgb;

    // 原生无滤镜档位
    if (p.fCore > 0.9995 && p.soften < 0.001) {
        float3 clean = max(L, 0.0);
        float maxIn = p.clipLevel * exp2(max(p.exposure, 0.0));
        if (maxIn > peak + 0.02) clean = applySoftKnee(clean, peak);
        float3 enc = p.linearOutput > 0.5 ? clean : linearToGamma(clean);
        outT.write(float4(enc, 1.0), gid);
        return;
    }

    // 1. 分辨率无关（按 %H 统一高斯核）的柔化层（预览与 24MP 成片尺度严格一致）
    float3 Lbase = L;
    if (p.soften > 0.001) {
        float3 Ls = softTex.sample(linSampler, uv, level(0)).rgb;
        Lbase = mix(Lbase, Ls, p.soften);
    }

    // 2. 严格总能量守恒散射：O = fCore·Lbase + Σ Lobe_i + Veil，其中 fCore + Σ w_i + luma(Veil) === 1.0
    float3 O = p.fCore * Lbase;
    for (int i = 0; i < 6; i++) {
        if (lp[i].active < 0.5) continue;
        float3 s = lobes[i].sample(linSampler, uv, level(0)).rgb;
        float sY = lumaP3(s);
        s = mix(s, float3(sY), lp[i].desat);
        O += s * float3(lp[i].r, lp[i].g, lp[i].b);
    }

    float meanY = clamp(lumaP3(deep.sample(linSampler, float2(0.5), level(0)).rgb), 1e-4, 1.0);
    O += meanY * float3(p.veilR, p.veilG, p.veilB);
    O = applySoftKnee(O, peak);

    // 3. 实时取景（linearOutput == 0）输出扩展 P3 伽马；
    //    拍照导出（linearOutput == 1）输出峰值与 CIToneMapHeadroom.sourceHeadroom 严格一致的线性 P3 辐射场！
    if (p.linearOutput < 0.5) {
        outT.write(float4(linearToGamma(O), 1.0), gid);
    } else {
        outT.write(float4(O, 1.0), gid);
    }
}

// ---------------- 6. 取景器等比绘制 ----------------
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
