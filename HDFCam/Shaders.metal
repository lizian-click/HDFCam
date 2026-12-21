//  Shaders.metal — 柔光机 v3.2 (Gemini × Claude 实测标定与 GR IV Monochrome 全量恢复版)
//  核心定稿物理模型：
//    1. 标定白光晕尺度约束 (Claude P1): 光瓣输入采用色相保持的 L_cal = Wc + beta*(L - Wc) (Wc=1.0, beta=0.25)，
//       合成侧精确逆恢复完整线性 HDR 核心，确保 SDR 与 Toyo 20MP 实验室及理光样张 1:1 对齐，HDR 光源光晕自然不失控。
//    2. 天芬 5 款光学柔光镜 & 理光 GR IV HDF: 全部更新为 Toyo 20MP 锁死机位实测四瓣核 [0.50, 1.85, 5.60, 14.0%H]
//       及 ricoh-hdf-shader 波动光学蒸馏核 [0.386, 0.815%H]（累积能量误差 1.97%）。
//    3. 理光 GR IV Monochrome 全套实测引擎:
//       - 原生 Display P3 6 项光谱根多项式（4µm BSI 硅吸收 × 630nm IR × 590nm 红滤镜，DPReview 真机色卡 ΔL*=2.87）；
//       - 双路径影调衔接（Claude §4.2）：ProRAW boostAmount=0 走 8 组真机 DNG 实测 [-4.5..+4.0 EV] HDR_STOPS_LUT；
//         Apple Photonic HEIC / 实时取景走显示参考 ENGINE_LUT + 平滑对数高光长肩部；
//       - asobinet 6 档逐点标定预设（标准/柔和/硬朗 Solid/高对比/颗粒 Grainy/HDR调）、DPReview MTF 无马赛克 USM、
//         传感器尺度 PCG 动态种子双频段颗粒（dc.watch/官方样张标定，零固定网格混叠）及中间调冷暖调色。
#include <metal_stdlib>
using namespace metal;

// 与 Swift 端 GPUParams 严格对齐（40 个 float = 160 字节）
struct GPUParams {
    float exposure;
    float clipLevel;
    float linearInput;
    float inputIsSRGB;
    float neuralBoost;
    float writeAux;
    float hdrLobeBeta;
    float edrHeadroom;
    float linearOutput;
    float fCore;
    float veilR, veilG, veilB;
    float soften;
    float bypass;
    float shortSide;

    float mono;
    float monoSceneLinear;
    float mw0, mw1, mw2, mw3, mw4, mw5;
    float monoC, monoP, monoB, monoW;
    float monoDetailA;
    float monoEdgeA;
    float monoHdrOn;
    float monoHb, monoHd;
    float monoToning;
    float monoGrainV, monoGrainW;
    float monoGrainCell;
    float monoGrainSeed;
    float pad0, pad1;
};

// 与 Swift 端 LobeParam 严格对齐（8 个 float = 32 字节）
struct LobeParam {
    float r, g, b;
    float desat;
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

static inline float srgbEnc1(float x0) {
    float x = clamp(x0, 0.0, 1.0);
    return x <= 0.0031308 ? (x * 12.92) : (1.055 * pow(x, 1.0 / 2.4) - 0.055);
}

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

// 标定白折算（Claude P1）：色相严格保持的双射分段线性映射
static inline float3 toCalibrationWhite(float3 L, float beta) {
    float3 c = max(L, 0.0);
    float m = max3(c);
    if (m <= 1.0) return c;
    float b = max(beta, 0.05);
    float mCal = 1.0 + b * (m - 1.0);
    return c * (mCal / m);
}

static inline float3 recoverFullHDR(float3 Lcal, float beta) {
    float3 c = max(Lcal, 0.0);
    float mCal = max3(c);
    if (mCal <= 1.0) return c;
    float b = max(beta, 0.05);
    float m = 1.0 + (mCal - 1.0) / b;
    return c * (m / mCal);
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

// ---------------- 理光 GR IV Monochrome 实测曲线与传感器颗粒 ----------------

// 显示参考输入（Apple Photonic HEIC / 实时取景 / SDR 导入）用 65 点实测引擎表
constant float ENGINE_LUT[65] = {
    0.00000, 0.00425, 0.00850, 0.01287, 0.01813, 0.02446, 0.03193, 0.04088,
    0.05352, 0.06719, 0.08177, 0.09723, 0.11357, 0.13074, 0.14869, 0.16735,
    0.18663, 0.20643, 0.22666, 0.24722, 0.26802, 0.28897, 0.30998, 0.33099,
    0.35192, 0.37272, 0.39332, 0.41369, 0.43378, 0.45355, 0.47297, 0.49202,
    0.51067, 0.52890, 0.54670, 0.56406, 0.58096, 0.59741, 0.61339, 0.62890,
    0.64395, 0.65852, 0.67264, 0.68630, 0.69950, 0.71225, 0.72455, 0.73643,
    0.74787, 0.75890, 0.76951, 0.77973, 0.78955, 0.79899, 0.80807, 0.81678,
    0.82514, 0.83316, 0.84086, 0.84823, 0.85530, 0.90445, 0.94221, 0.97173,
    1.00000
};

// 真场景线性输入（ProRAW boostAmount=0）用 8 组真机 DNG+JPEG 实测 [-4.5 .. +4.0 EV] 65 点曲线（RMS 2.96/255）
constant float HDR_STOPS_LUT[65] = {
    0.02797, 0.03067, 0.03362, 0.03687, 0.04068, 0.04573, 0.05118, 0.05705,
    0.06335, 0.07010, 0.07733, 0.08508, 0.09338, 0.10227, 0.11180, 0.12200,
    0.13291, 0.14457, 0.15701, 0.17026, 0.18435, 0.19928, 0.21509, 0.23176,
    0.24931, 0.26771, 0.28696, 0.30702, 0.32787, 0.34947, 0.37177, 0.39471,
    0.41823, 0.44226, 0.46672, 0.49153, 0.51661, 0.54185, 0.56715, 0.59243,
    0.61757, 0.64248, 0.66703, 0.69114, 0.71470, 0.73761, 0.75977, 0.78110,
    0.80152, 0.82097, 0.83937, 0.85669, 0.87290, 0.88798, 0.90194, 0.91481,
    0.92664, 0.93751, 0.94753, 0.95683, 0.96558, 0.97399, 0.98231, 0.99082,
    1.00000
};

static inline float monoRootPoly(float3 p3Lin, constant GPUParams& p) {
    float3 q = max(p3Lin, 0.0);
    float Lm = p.mw0 * q.r + p.mw1 * q.g + p.mw2 * q.b
             + p.mw3 * sqrt(q.r * q.g) + p.mw4 * sqrt(q.g * q.b) + p.mw5 * sqrt(q.r * q.b);
    return max(Lm, 0.0);
}

static inline float gr4MonoDisplayReferredCurve(float Lm, float maxHeadroom) {
    const float L_KNEE = 0.863157; // dec(60/64 = 239/255)
    float idx64;
    if (Lm <= L_KNEE || maxHeadroom <= 1.05) {
        idx64 = clamp(srgbEnc1(Lm), 0.0, 1.0) * 64.0;
    } else {
        // 将 [0.863 .. maxHeadroom] 的 Apple HDR / MLP 真实高光能量平滑展开到理光 ENGINE_LUT[60..64] 长肩部
        float top = max(maxHeadroom, 1.05);
        float t = clamp(log2(max(Lm, L_KNEE) / L_KNEE) / max(log2(top / L_KNEE), 0.15), 0.0, 1.0);
        idx64 = 60.0 + 4.0 * t;
    }
    int i = min(int(idx64), 63);
    return mix(ENGINE_LUT[i], ENGINE_LUT[i + 1], idx64 - float(i));
}

static inline float gr4MonoSceneLinearCurve(float Lm) {
    float st = log2(max(Lm, 1e-7) / 0.18);
    if (st < -4.0) {
        // -4 EV 以下真机实测与光线严格成正比（不抬黑不压黑，直抵 -6.5 EV 误差 < 1 级）
        return srgbEnc1(0.003116 * exp2(st + 4.0));
    }
    float idx64 = clamp((st + 4.5) / 8.5, 0.0, 1.0) * 64.0;
    int i = min(int(idx64), 63);
    return mix(HDR_STOPS_LUT[i], HDR_STOPS_LUT[i + 1], idx64 - float(i));
}

static inline float monoPresetTone(float v, constant GPUParams& p) {
    float piv = clamp(p.monoP, 0.02, 0.98);
    float y;
    if (v < piv) {
        y = piv * pow(max(v, 0.0) / piv, p.monoC);
    } else {
        y = 1.0 - (1.0 - piv) * pow(max(1.0 - v, 0.0) / (1.0 - piv), p.monoC);
    }
    return p.monoB + (p.monoW - p.monoB) * y;
}

// PCG 传感器尺度无混叠双频颗粒（monosim/grain.py）
static inline uint pcgHash(uint v0) {
    uint s = v0 * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

static inline float hashUniform(int2 q, uint salt) {
    uint h = pcgHash((uint(q.x) * 1973u) ^ pcgHash((uint(q.y) * 9277u) ^ salt));
    return float(h) / 4294967296.0;
}

static inline float hashGauss(int2 q, uint salt) {
    float u1 = max(hashUniform(q, salt), 1e-7);
    float u2 = hashUniform(q, salt ^ 0x9e3779b9u);
    return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

static inline float valueNoise2D(float2 x, uint salt) {
    float2 fl = floor(x);
    int2 i = int2(fl);
    float2 f = x - fl;
    float2 s = f * f * (3.0 - 2.0 * f);
    float a = hashGauss(i, salt);
    float b = hashGauss(i + int2(1, 0), salt);
    float c = hashGauss(i + int2(0, 1), salt);
    float d = hashGauss(i + int2(1, 1), salt);
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y) * 1.6;
}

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

// ---------------- 4. 削顶高光辐射度恢复 + 标定白折算写入 linHat ----------------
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
        float3 Lcal = toCalibrationWhite(L * expGain, p.hdrLobeBeta);
        linHat.write(float4(Lcal, 1.0), gid);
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

    float predEV = 3.0 * (1.0 / (1.0 + exp(-clamp(out4[0], -15.0, 15.0)))) * cClip * p.neuralBoost;
    float3 rawHue = clamp(coronaHue + 0.20 * tanh(float3(out4[1], out4[2], out4[3])), 0.05, 1.0);
    float3 predHue = rawHue / max(max3(rawHue), 1e-4);

    float mRaw = max3(L);
    float3 Lrec = mix(L, mRaw * exp2(predEV) * predHue, cClip) * expGain;
    linHat.write(float4(toCalibrationWhite(Lrec, p.hdrLobeBeta), 1.0), gid);
}

// ---------------- 5. 严格能量守恒散射 + 理光 GR IV Monochrome 全链路合成 ----------------
kernel void compositeKernel(texture2d<float, access::read>   linRaw      [[texture(0)]],
                            texture2d<float, access::read>   linHat      [[texture(1)]],
                            texture2d<float, access::sample> softTex     [[texture(2)]],
                            texture2d<float, access::sample> deep        [[texture(3)]],
                            array<texture2d<float, access::sample>, 6> lobes [[texture(4)]],
                            texture2d<float, access::sample> monoEdgeTex [[texture(10)]],
                            texture2d<float, access::sample> monoHdrTex  [[texture(11)]],
                            texture2d<float, access::write>  outT        [[texture(12)]],
                            constant GPUParams& p  [[buffer(0)]],
                            constant LobeParam* lp [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]])
{
    uint W = outT.get_width(), H = outT.get_height();
    if (gid.x >= W || gid.y >= H) return;
    float2 uv = (float2(gid) + 0.5) / float2(W, H);
    float peak = max(p.edrHeadroom, 1.0);

    // 长按对比：严格彩色原片直通
    if (p.bypass > 0.5) {
        float3 orig = max(linRaw.read(gid).rgb, 0.0);
        if (p.clipLevel > peak + 0.02) orig = applySoftKnee(orig, peak);
        float3 enc = p.linearOutput > 0.5 ? orig : linearToGamma(orig);
        outT.write(float4(enc, 1.0), gid);
        return;
    }

    // 从 linHat 无损逆恢复完整 HDR 核心亮度 Lfull（Lcal 仅用于各散射光瓣防过爆）
    float3 Lcal = linHat.read(gid).rgb;
    float3 Lfull = recoverFullHDR(Lcal, p.hdrLobeBeta);

    // 原生无滤镜且非黑白档位
    if (p.fCore > 0.9995 && p.soften < 0.001 && p.mono < 0.5) {
        float3 clean = max(Lfull, 0.0);
        float maxIn = p.clipLevel * exp2(max(p.exposure, 0.0));
        if (maxIn > peak + 0.02) clean = applySoftKnee(clean, peak);
        float3 enc = p.linearOutput > 0.5 ? clean : linearToGamma(clean);
        outT.write(float4(enc, 1.0), gid);
        return;
    }

    // 1. 光学散射（镜片位于传感器前方，彩色与 GR IV 黑白共用同一物理入射光场 O）
    float3 O = Lfull;
    if (p.fCore <= 0.9995 || p.soften >= 0.001) {
        float3 Lbase = Lfull;
        if (p.soften > 0.001) {
            // softTex 为 Lcal 的 %H 柔化，补回 (Lfull - Lcal) 确保 >1.0 高光灯芯不被美颜核抹平
            float3 Ls = softTex.sample(linSampler, uv, level(0)).rgb + max(Lfull - Lcal, 0.0);
            Lbase = mix(Lbase, Ls, p.soften);
        }

        O = p.fCore * Lbase;
        for (int i = 0; i < 6; i++) {
            if (lp[i].active < 0.5) continue;
            float3 s = lobes[i].sample(linSampler, uv, level(0)).rgb;
            float sY = lumaP3(s);
            s = mix(s, float3(sY), lp[i].desat);
            O += s * float3(lp[i].r, lp[i].g, lp[i].b);
        }
        float meanY = clamp(lumaP3(deep.sample(linSampler, float2(0.5), level(0)).rgb), 1e-4, 1.0);
        O += meanY * float3(p.veilR, p.veilG, p.veilB);
        O = max(O, 0.0);
    }

    // 2. 理光 GR IV Monochrome 单色传感器成像链
    if (p.mono > 0.5) {
        float Lm = monoRootPoly(O, p);

        // (a) DPReview 实测无马赛克锐度补偿（σ≈0.38px 对应 3×3 邻域可分离高斯 [0.030, 0.940, 0.030]）
        if (p.monoDetailA > 0.001) {
            int x = int(gid.x), y = int(gid.y);
            int xm = max(x - 1, 0), xp = min(x + 1, int(W) - 1);
            int ym = max(y - 1, 0), yp = min(y + 1, int(H) - 1);
            float expG = exp2(p.exposure);
            float c00 = monoRootPoly(linRaw.read(gid).rgb * expG, p);
            float cAx = monoRootPoly(linRaw.read(uint2(xm, y)).rgb * expG, p)
                      + monoRootPoly(linRaw.read(uint2(xp, y)).rgb * expG, p)
                      + monoRootPoly(linRaw.read(uint2(x, ym)).rgb * expG, p)
                      + monoRootPoly(linRaw.read(uint2(x, yp)).rgb * expG, p);
            float blur038 = 0.884 * c00 + 0.029 * cAx;
            Lm = max(Lm + p.monoDetailA * (c00 - blur038), 0.0);
        }

        // (b) Solid / HDR调 1.6px 边缘强调（仅作用于锐利核心分量，防止叠装 HDF 时放大低频柔光晕）
        if (p.monoEdgeA > 0.001) {
            float Lsharp = monoRootPoly(Lfull, p);
            float3 edgeRgb = recoverFullHDR(monoEdgeTex.sample(linSampler, uv, level(0)).rgb, p.hdrLobeBeta);
            float Ledge = monoRootPoly(edgeRgb, p);
            Lm = max(Lm + p.monoEdgeA * p.fCore * (Lsharp - Ledge), 0.0);
        }

        // (c) HDR 调大尺度对数基础层映射（hb=0.50, hd=1.30）
        if (p.monoHdrOn > 0.5) {
            float3 baseRgb = recoverFullHDR(monoHdrTex.sample(linSampler, uv, level(0)).rgb, p.hdrLobeBeta);
            float B = log2(max(monoRootPoly(baseRgb, p), 1e-4));
            float lg = log2(max(Lm, 1e-4));
            const float g0 = -2.4739312; // log2(0.18)
            Lm = exp2(g0 + (B - g0) * p.monoHb + (lg - B) * p.monoHd);
        }

        // (d) 双路径引擎曲线（ProRAW boost=0 真场景线性 vs Apple HEIC/取景显示参考 + HDR 高光肩部）
        float maxH = max(p.clipLevel * exp2(max(p.exposure, 0.0)), 1.0 + 1.8 * p.neuralBoost);
        float eng = (p.monoSceneLinear > 0.5)
            ? gr4MonoSceneLinearCurve(Lm)
            : gr4MonoDisplayReferredCurve(Lm, maxH);

        // (e) Image Control 预设影调幂曲线
        float y = clamp(monoPresetTone(eng, p), 0.0, 1.0);

        // (f) 传感器尺度双频 PCG 动态种子颗粒（全亮度平坦，无网格周期混叠）
        if (p.monoGrainV > 1e-5 || p.monoGrainW > 1e-5) {
            uint seedBits = uint(max(p.monoGrainSeed, 1.0) * 131.0);
            float2 gx = (float2(gid) + 0.5) / max(p.monoGrainCell, 1.5);
            float n = 0.80 * valueNoise2D(gx, 0x1234567u ^ seedBits)
                    + 0.45 * valueNoise2D(gx * 2.13 + 17.0, 0x7654321u ^ (seedBits * 3u));
            y = clamp(y + p.monoGrainV * n + p.monoGrainW * hashGauss(int2(gid), 0x2468aceu ^ (seedBits * 7u)), 0.0, 1.0);
        }

        // (g) 中间调冷暖调色
        float3 toneVec = (p.monoToning > 0.0) ? float3(1.0, 0.25, -0.85) : float3(-0.7, -0.05, 0.9);
        float3 outGamma = clamp(float3(y) + abs(p.monoToning) * 0.018 * 4.0 * y * (1.0 - y) * toneVec, 0.0, 1.0);

        // 屏幕预览直接输出伽马值；拍照导出转为线性值以在 CoreImage 写入 SDR Display P3 HEIC 时保持 0.0 色阶偏差
        float3 finalMono = (p.linearOutput > 0.5) ? gammaToLinear(outGamma) : outGamma;
        outT.write(float4(finalMono, 1.0), gid);
        return;
    }

    // 3. 彩色光学模式输出
    O = applySoftKnee(O, peak);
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
