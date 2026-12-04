"""
===============================================================================
地月空间转移轨道计算器（diyuekongjian.py）· 单脚本一条龙
===============================================================================
目标轨道初值一律取自 NASA/JPL Three-Body Periodic Orbits 目录（内嵌于 JPL_IC），
支持 25 种地月系周期轨道；脚本内不做任何 shooting/root 求初值。
主线：JPL 初值 → CRTBP 密集轨迹 → GMAT 呼吸 L1 起点映射 → Lambert 粗筛 →
文昌几何筛选 → 真实力场(DE421+J2/J3+月球+太阳)打靶修正 → 控制台 GMAT 状态 + GIF。

依赖分级（画图功能可选，缺失不报错）：
  · 计算必需 : numpy, scipy, jplephem, de421.bsp   —— 缺则清晰提示后退出
  · 动图可选 : matplotlib + Pillow                 —— 缺则跳过动图，照常输出数值

时间制（GMAT 口径）：
  标准 MJD = JD_UTC − 2400000.5
  GMAT UTCModJulian = JD_UTC − 2430000 = 标准MJD − 29999.5

用法示例：
  python3 diyuekongjian.py --orbit nrho              # 9:2 NRHO（默认）
  python3 diyuekongjian.py --orbit longpl4           # L4 长周期豆型
  python3 diyuekongjian.py --orbit dro --no-anim     # 只算数，不出动图
  python3 diyuekongjian.py --rescan --refine         # 强制重算粗筛与修正
===============================================================================
"""
import os
import sys
import csv
import argparse
import datetime as dt
import subprocess
import hashlib

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

# --------------------------------------------------------------------------- #
# 计算必需依赖检查
# --------------------------------------------------------------------------- #
try:
    from jplephem.spk import SPK
except Exception as _e:
    sys.stderr.write(
        "[错误] 缺少计算必需依赖 jplephem。请先安装：\n"
        "       pip install jplephem\n"
        "（numpy / scipy 同样必需，本脚本的轨道计算依赖它们）\n")
    raise SystemExit(2)

HERE = os.path.dirname(os.path.abspath(__file__))
BSP = os.path.join(HERE, "de421.bsp")
if not os.path.exists(BSP):
    sys.stderr.write("[错误] 找不到星历文件 de421.bsp（应与本脚本同目录）。\n")
    raise SystemExit(2)

# 绘图可选依赖（缺失仅置标记，不抛异常）
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    MPL = True
except Exception:
    MPL = False

try:
    from matplotlib import font_manager as _fm
    _CJK = next((p for p in [
        # Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        # Windows（缺则动图中文变方框）
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        # macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc"]
        if os.path.exists(p)), None)
    if _CJK:
        _fm.fontManager.addfont(_CJK)
        plt.rcParams["font.family"] = _fm.FontProperties(fname=_CJK).get_name()
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

XHAT = np.array([1.0, 0.0, 0.0])

# =========================================================================== #
# 1. 常数与时间函数
# =========================================================================== #
J2000 = dt.datetime(2000, 1, 1, 12)
GM_E = 398600.4418
GM_M = 4902.8001
GM_S = 1.32712440018e11
R_EARTH = 6378.137
R_LEO = 6571.0
INC_WENCHANG = 19.6145
LON_WENCHANG = 110.9518
AZ_MIN, AZ_MAX = 90.0, 135.0     # 射向缩窄到东南 90°–135°
T_LEO_MIN = 88.3                 # 200km 圆轨道周期(分钟)
ASCENT_MIN = 13.0                # 上升段时间(分钟)：长五二级一次关机 T+13min(4:30→4:43≈780s)
COAST_MAX_DEG = 132.0            # LEO 滑行角上限
ASCENT_LAT_MIN = -5.0            # 上升段地面投影至少到南纬 5°
# 粗筛转移角扫描(deg)
DEP_DELTAS = (120.0, 135.0, 150.0, 165.0)
J2_DEF = 1.08262668e-3
J3_DEF = -2.532475e-6
VC_LEO = np.sqrt(GM_E / R_LEO)

MU = 0.0122                                   # CRTBP 质心系参数(L1xyz 球体半径口径)
LU = 384400.0
TU = 27.5545 * 86400.0 / (2.0 * np.pi)        # 恒星月 TU（秒）
GAMMA_MU = GM_M / (GM_E + GM_M)

# JPL 归一化系统（初值表所用单位）
MU_JPL = 1.215058560962404e-02
LU_JPL = 389703.264829278
TU_JPL = 382981.289129055

# --------------------------------------------------------------------------- #
# 周期轨道初值表 —— 全部来自 NASA/JPL Three-Body Periodic Orbits API
#   sys=earth-moon, 下载于 2026-12, 单位 JPL 归一化 (LU_JPL, TU_JPL, MU_JPL)
#   API: https://ssd-api.jpl.nasa.gov/periodic_orbits.api
#   字段: s0=(x,y,z,vx,vy,vz,jacobi,period_TU), stability
#   管线约定：初值一律取自 JPL 目录，脚本内不做任何 shooting/root 求初值。
#   · NRHO  : 9:2 近月点轨道, halo/L2/N 分支 T=1.47998 TU
#   · L1HALO: 适中振幅(环心 L1), halo/L1/N 分支, z=0.0959, 不贴月
#   · L2HALO: 适中振幅(环心 L2), halo/L2/N 分支, z=0.0500, 不穿月
#   · DRO   : 远距离逆行轨道, dro 族, 7 万公里级
# --------------------------------------------------------------------------- #
JPL_IC = {
    "nrho": dict(label="9:2 NRHO", plane="xz", laps=9, lap=4,
        row=[1.0196625817475922e+00, 3.4173862952063685e-27, 1.8041918731575562e-01,
             -1.8760072461303471e-13, -9.8059824670690757e-02, 3.0285607115934284e-12,
             3.0489085893159800e+00, 1.4799795545729917e+00]),
    "l1halo": dict(label="L1HALO", plane="yz", laps=1, lap=0,
        row=[8.2746620046810015e-01, -3.4092399772937390e-30, 9.5889699397849734e-02,
             2.7432169882905694e-15, 2.1113564277110611e-01, 1.0597469318136895e-14,
             3.1080689910311401e+00, 2.7843664280447871e+00]),
    "l2halo": dict(label="L2HALO", plane="yz", laps=1, lap=0,
        row=[1.1782368583041956e+00, 4.4103645819052687e-27, 5.0047828631180492e-02,
             -4.3589931602329645e-15, -1.6885146321447977e-01, 1.1841357210804566e-14,
             3.1414237032151999e+00, 3.3948101805151358e+00]),
    "dro": dict(label="DRO", plane="xy", laps=1, lap=0,
        row=[8.0805565181837269e-01, -1.8351275917526694e-23, 4.8422591030060527e-25,
             -8.3326074939403159e-13, 5.1665460808393238e-01, -6.4211759041080963e-26,
             2.9299663069629598e+00, 3.1590154324312945e+00]),
    "lyapL1": dict(label="Lyapunov-L1", plane="xy", laps=1, lap=0,
        row=[6.7005836848579636e-01, 4.8386748686114208e-23, 2.2499235404938934e-26, 2.6670871469799150e-13,
             7.0549667277717898e-01, 7.7453088355098812e-25, 2.9237534912969800e+00, 6.2686240519411296e+00]),
    "lyapL2": dict(label="Lyapunov-L2", plane="xy", laps=1, lap=0,
        row=[1.0104715020886110e+00, -1.4846874036155440e-27, 2.2514114731604651e-35, 4.5435581697162944e-15,
             1.0270549967436133e+00, -1.2941863664135155e-32, 2.9724269917198098e+00, 5.1894545888864556e+00]),
    "lyapL3": dict(label="Lyapunov-L3", plane="xy", laps=1, lap=0,
        row=[-1.9174018750134585e+00, -2.3177648082790715e-23, -3.3605296154125816e-22, 5.9597709411655281e-11,
             1.7191932552590978e+00, 1.2709253402254671e-22, 1.7661445273009300e+00, 6.2658708490376425e+00]),
    "axialL1": dict(label="Axial-L1", plane="xy", laps=1, lap=0,
        row=[7.8283037033535419e-01, -1.7960482562588920e-27, -1.6286756137831673e-15, -3.8683050782640225e-15,
             4.3825108061483514e-01, 6.3029784404538297e-02, 3.0205332049420202e+00, 3.9531424117805973e+00]),
    "axialL4": dict(label="Axial-L4", plane="xz", laps=1, lap=0,
        row=[6.0351090301833688e-01, 7.8218135866562599e-01, 1.0000000000000001e-01, 3.5387010276448422e-01,
             -3.8431987310649590e-01, 8.7494178378229770e-01, 1.9401493728724399e+00, 6.2965983012210058e+00]),
    "axialL5": dict(label="Axial-L5", plane="xz", laps=1, lap=0,
        row=[6.0351090301833688e-01, -7.8218135866562599e-01, 1.0000000000000001e-01, -3.5387010276448422e-01,
             -3.8431987310649590e-01, -8.7494178378229770e-01, 1.9401493728724399e+00, 6.2965983012210058e+00]),
    "vertL1": dict(label="Vertical-L1", plane="xz", laps=1, lap=0,
        row=[8.7062160301709202e-01, 3.7137169609837943e-27, -1.0678637110937202e-11, 8.7300456251774058e-12,
             2.6719582039363428e-02, -6.6608036161334261e-01, 2.7589656077241100e+00, 5.6730279687456537e+00]),
    "vertL4": dict(label="Vertical-L4", plane="xz", laps=1, lap=0,
        row=[6.3927184332683162e-01, 4.2544999999999999e-01, 6.3302870179310577e-01, -3.1022952144225568e-01,
             -4.8757336601775120e-01, 6.4881818603619812e-01, 1.8334353141512501e+00, 6.2976884100890347e+00]),
    "vertL5": dict(label="Vertical-L5", plane="xz", laps=1, lap=0,
        row=[6.4039568806381286e-01, -4.2544999999999999e-01, 6.3188070109885863e-01, 3.0861944940441466e-01,
             -4.9095674814647638e-01, -6.5120826014825584e-01, 1.8294850379898899e+00, 6.2977276094264605e+00]),
    "longpL4": dict(label="L4豆型(长周期)", plane="xy", laps=1, lap=0,
        row=[4.8784941344943100e-01, 8.6894734896637915e-01, 4.5380209206043959e-33, 3.4204573918475856e-03,
             -1.8431534016173168e-03, 3.5426314061112837e-34, 2.9880011481391100e+00, 2.1070123918348507e+01]),
    "longpL5": dict(label="L5豆型(长周期)", plane="xy", laps=1, lap=0,
        row=[4.8784941344943100e-01, -8.6894734896637915e-01, 4.5380209206043959e-33, -3.4204573918475856e-03,
             -1.8431534016173168e-03, -3.5426314061112837e-34, 2.9880011481391100e+00, 2.1070123918348507e+01]),
    "shortL4": dict(label="L4豆型(短周期)", plane="xy", laps=1, lap=0,
        row=[4.8784941344943100e-01, 8.7650955620413096e-01, 6.5638162735204478e-24, 1.6531036110098769e-02,
             -6.6659825973198359e-03, -3.1703015082702799e-24, 2.9879259070062800e+00, 6.5826327034949390e+00]),
    "shortL5": dict(label="L5豆型(短周期)", plane="xy", laps=1, lap=0,
        row=[4.8784941344943100e-01, -8.7650956255391832e-01, 3.9162224659931984e-25, -1.6531046098347452e-02,
             -6.6659866482706494e-03, 9.9859549877760929e-26, 2.9879259069202599e+00, 6.5826327034420595e+00]),
    "butterN": dict(label="Butterfly-N", plane="xz", laps=1, lap=0,
        row=[9.0448725264561380e-01, 7.5102475634694633e-26, 1.4372644191693923e-01, 1.0235667315262385e-14,
             -5.1689282248631965e-02, -4.3820381302211462e-15, 3.0910428755102499e+00, 3.7506826178655555e+00]),
    "butterS": dict(label="Butterfly-S", plane="xz", laps=1, lap=0,
        row=[9.0448725264561380e-01, 7.5102475634694633e-26, -1.4372644191693923e-01, 1.0235667315262385e-14,
             -5.1689282248631965e-02, 4.3820381302211462e-15, 3.0910428755102499e+00, 3.7506826178655555e+00]),
    "dragonN": dict(label="Dragonfly-N", plane="xz", laps=1, lap=0,
        row=[1.1318259144906775e+00, -2.5570363035300773e-20, 1.3574172064371540e-01, 5.1633310727172298e-04,
             -2.9782986874490702e-01, 2.0284076736976622e-01, 2.9890062418084500e+00, 6.1491428026684982e+00]),
    "res11": dict(label="1:1共振", plane="xy", laps=1, lap=0,
        row=[8.3530680615596431e-02, -8.5762892871442528e-22, 2.1138879100331737e-21, 3.2531151217096655e-12,
             4.3395707800002103e+00, 1.9898296243250012e-19, 1.8507281276249199e+00, 6.2970086941158074e+00]),
    "dpo": dict(label="DPO远距离顺行", plane="xy", laps=1, lap=0,
        row=[1.0460427183271639e+00, -1.1773950146205685e-27, -1.1605602461080673e-33, 1.3639901020212047e-15,
             4.2482332711465198e-01, -2.2687024807822825e-32, 3.1983735263470501e+00, 1.1065843187598525e+00]),
    "lpoE": dict(label="LPO-E", plane="xy", laps=1, lap=0,
        row=[1.0686115828858180e+00, -3.4544861896329673e-26, -2.6665207727640475e-33, 5.4165585851143320e-15,
             2.9718723933040014e-01, 4.6965234327622811e-31, 3.1825690971560201e+00, 1.3499234957513075e+00]),
    "lpoW": dict(label="LPO-W", plane="xy", laps=1, lap=0,
        row=[1.0458517623050556e+00, -1.5815319325418891e-26, -1.7725398702194279e-34, 2.1911778440948230e-16,
             4.2010841275261052e-01, 5.1943955133316587e-32, 3.2036696337635702e+00, 1.0439223262488371e+00]),
    "haloL3": dict(label="L3HALO", plane="xz", laps=1, lap=0,
        row=[-7.5364511895540109e-02, 5.3050015120406781e-27, 1.8454934315175264e+00, -8.1963771334154519e-10,
             5.3720199777438048e-02, 7.8366002158434199e-10, 1.0841294293201700e+00, 5.5944759399119457e+00]),
}
T_LAP_D = JPL_IC["nrho"]["row"][7] * TU_JPL / 86400.0    # NRHO 单圈天数 ≈ 6.56

# 当前目标轨道配置：由 main 按 --orbit 设置，state_at / lap_phase_idx / 动图共用
TARGET = dict(kind="nrho", label="9:2 NRHO", laps=9, lap=4,
              period_days=T_LAP_D, jpl=False)


def jd(t):
    return 2451545.0 + ((t - J2000).total_seconds() + 69.184) / 86400.0


def utc_jd(t):
    return 2451545.0 + (t - J2000).total_seconds() / 86400.0


def utc_str(t, millis=True):
    s = t.strftime("%Y-%m-%d %H:%M:%S")
    return f"{s}.{t.microsecond // 1000:03d}" if millis else s


def std_mjd(t):
    return utc_jd(t) - 2400000.5


def gmat_mjd(t):
    return utc_jd(t) - 2430000.0


def parse_time(s):
    s = s.strip()
    if "." in s and ":" in s:
        s = s.split(".")[0]
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            pass
    raise SystemExit("无法解析时间: " + s)


# =========================================================================== #
# 2. DE421 星历封装（地心 ICRF ↔ 随月旋转系）
# =========================================================================== #
class Ephemeris:
    def __init__(self, bsp):
        self.K = SPK.open(bsp)
        self.has_sun = (0, 10) in self.K.pairs
        self._mc, self._fc, self._sc = {}, {}, {}

    def body(self, t):
        j = jd(t)
        emb = self.K[0, 3].compute(j)
        return emb + self.K[3, 301].compute(j), emb + self.K[3, 399].compute(j)

    def sun(self, t):
        key = round(jd(t), 10)
        if key not in self._sc:
            self._sc[key] = self.K[0, 10].compute(jd(t)) - self.body(t)[1]
        return self._sc[key]

    def moon(self, t):
        key = round(jd(t), 10)
        if key not in self._mc:
            self._mc[key] = self.body(t)[0] - self.body(t)[1]
        return self._mc[key]

    def moon_v(self, t, h=120.0):
        return (self.moon(t + dt.timedelta(seconds=h)) -
                self.moon(t - dt.timedelta(seconds=h))) / (2.0 * h)

    def frame(self, t, h=0.02):
        key = round(jd(t), 8)
        if key in self._fc:
            return self._fc[key]
        r = self.moon(t)
        v = (self.moon(t + dt.timedelta(days=h)) - r) / (h * 86400.0)
        x = r / np.linalg.norm(r)
        z = np.cross(r, v); z /= np.linalg.norm(z)
        y = np.cross(z, x)
        R = np.array([x, y, z])
        self._fc[key] = R
        return R

    def d(self, t):
        return float(np.linalg.norm(self.moon(t)))

    def frame_rate(self, t):
        rm, vm = self.moon(t), self.moon_v(t)
        r2 = float(np.dot(rm, rm))
        return np.cross(rm, vm) / r2, float(np.dot(rm, vm)) / r2

    def to_icrf_state(self, t, u, du):
        R, d = self.frame(t), self.d(t)
        w, rdot = self.frame_rate(t)
        r = R.T @ (np.asarray(u, float) * d)
        v = np.cross(w, r) + rdot * r + R.T @ (np.asarray(du, float) * (d / TU))
        return r, v

    # L1xyz: p = R·r_icrf − d(1−γ)·x̂
    def to_l1xyz(self, t, r_icrf):
        return self.frame(t) @ np.asarray(r_icrf, float) - self.d(t) * (1 - GAMMA) * XHAT


# =========================================================================== #
# 3. CRTBP NRHO 密集轨迹（内联生成，无需 nrho_geom.npy）
# =========================================================================== #
def rhs_crtbp(f, s, mu=MU):
    x, y, z, vx, vy, vz = s
    r1 = np.sqrt((x + mu) ** 2 + y * y + z * z)
    r2 = np.sqrt((x - 1 + mu) ** 2 + y * y + z * z)
    ax = x - (1 - mu) * (x + mu) / r1 ** 3 - mu * (x - 1 + mu) / r2 ** 3
    ay = y - (1 - mu) * y / r1 ** 3 - mu * y / r2 ** 3
    az = -z * ((1 - mu) / r1 ** 3 + mu / r2 ** 3)
    return np.array([vx, vy, vz, ax + 2 * vy, ay - 2 * vx, az])


def make_orbit(key):
    """从内嵌 JPL_IC 取初值，用 JPL 参数在 CRTBP 中积分密集轨迹。
    全程只用 JPL 目录下载好的初值，脚本内不做任何 shooting/root 求初值。
    返回 (Y, period_days, label)；Y=(N,6) JPL 质心系归一化状态。
    NRHO laps=9 积分 9 圈供 lap_phase_idx 取相位；其余轨道积分 1 圈。"""
    cfg = JPL_IC[key]
    row = cfg["row"]
    s0 = np.array(row[:6])
    T_jpl = row[7]
    period_days = T_jpl * TU_JPL / 86400.0
    laps = cfg["laps"]
    P = laps * T_jpl
    npts = 4000 * laps + 1
    sol = solve_ivp(lambda t, s: rhs_crtbp(t, s, mu=MU_JPL), (0, P), s0,
                    rtol=1e-12, atol=1e-14, dense_output=True,
                    max_step=P / (20000 * laps))
    Y = sol.sol(np.linspace(0, P, npts)).T
    per = (npts - 1) // laps          # 每圈采样点数
    err = np.linalg.norm(Y[per] - s0) if laps > 1 else np.linalg.norm(Y[-1] - s0)
    dmon = np.linalg.norm(Y[:, :3] - np.array([1 - MU_JPL, 0, 0]), axis=1).min() * LU_JPL
    print("  %s[JPL]: 周期 %.4f TU = %.3f 天, 闭环 %.1e, 最近月距 %.0fkm"
          % (cfg["label"], T_jpl, period_days, err, dmon))
    return Y, period_days, cfg["label"]


def solve_gamma(mu=GAMMA_MU, tol=1e-8):
    F = lambda g: g**5-(3-mu)*g**4+(3-2*mu)*g**3-mu*g**2+2*mu*g-mu
    dF = lambda g: 5*g**4-4*(3-mu)*g**3+3*(3-2*mu)*g**2-2*mu*g+2*mu
    g = (mu/(3*(1-mu)))**(1/3.0)
    for _ in range(60):
        step = F(g)/dF(g); g -= step
        if abs(step) < tol:
            break
    return float(g)


GAMMA = solve_gamma()

# L2 点在 L1xyz 呼吸系中的 +x 偏移系数：L2 地心距=(1+γ2)d, L1 地心距=(1-γ)d
# ⇒ L2_x = (γ2+γ)·d。γ2 由质心系共线点平衡方程在月球外侧(x>1-μ)数值求根。
def _gamma_l2(mu=MU_JPL, tol=1e-12):
    from scipy.optimize import brentq as _brentq
    # 共线点 x 满足 x-(1-μ)(x+μ)/|x+μ|^3-μ(x-1+μ)/|x-1+μ|^3 = 0
    f = lambda x: x - (1-mu)*(x+mu)/abs(x+mu)**3 - mu*(x-1+mu)/abs(x-1+mu)**3
    x_l2 = _brentq(f, 1-mu+1e-6, 2.0, xtol=tol)     # 月球外侧根 ≈ 1.15568
    return float(x_l2 - (1-mu))                      # γ2 = x_L2 - (1-μ) ≈ 0.16783


GAMMA2 = _gamma_l2()
L2_X_FACTOR = GAMMA2 + GAMMA       # ≈0.30；L2 在 L1xyz 的 x = 该系数 × d(t)


def l2_point(eph, t, frame="l1xyz"):
    """L2 点位置：l1xyz 系沿 +x；icrf 系沿地月连线月球外侧。"""
    if frame == "icrf":
        return (1.0 + GAMMA2) * eph.moon(t)
    return np.array([L2_X_FACTOR * eph.d(t), 0.0, 0.0])


# L4/L5 三角平动点：地心旋转系(归一化)坐标 (0.5−μ, ±√3/2, 0)。JPL 质心系
# 原点在质心、地球位于 −μ，故地心系须把 x 加 μ，得 (0.5, ±√3/2, 0)。
# 乘 d(t) 得地心旋转系 km，再按 frame 转：icrf=R.T@，l1xyz=再减 d(1−γ)x̂。
# L4/L5 与地球/月球/L1/L2 一样随 d(t) 呼吸。
SQRT3_2 = np.sqrt(3.0) / 2.0


def l45_points(eph, t, frame="l1xyz"):
    """返回 (L4, L5) 位置；L4 在月球轨道前方(+y)，L5 在后方(−y)。"""
    d = eph.d(t)
    p4 = np.array([0.5, SQRT3_2, 0.0]) * d
    p5 = np.array([0.5, -SQRT3_2, 0.0]) * d
    if frame == "icrf":
        R = eph.frame(t)
        return R.T @ p4, R.T @ p5
    shift = (1.0 - GAMMA) * d * XHAT
    return p4 - shift, p5 - shift


def lap_phase_idx(Y, tau, lap=None, laps=None):
    lap = TARGET["lap"] if lap is None else lap
    laps = TARGET["laps"] if laps is None else laps
    N = len(Y); per = (N - 1) / laps
    x = lap * per + (tau % 1.0) * per
    i0 = int(np.floor(x)) % (N - 1); w = x - np.floor(x)
    return (1 - w) * Y[i0] + w * Y[i0 + 1]


def to_icrf_pkg(eph, epoch, s, jpl=False):
    """归一化质心系状态 s → 地心 ICRF (km, km/s)。
    jpl=True 时先把 JPL 单位(LU_JPL/TU_JPL/mu_JPL)换算到工具包口径。"""
    if jpl:
        lu_ratio = LU_JPL / LU
        tu_ratio = TU / TU_JPL
        s = s.copy()
        s[:3] = s[:3] * lu_ratio + np.array([MU_JPL * lu_ratio, 0, 0])
        s[3:] = s[3:] * lu_ratio * tu_ratio
    else:
        s = s.copy()
        s[:3] = s[:3] + np.array([MU, 0, 0])
    return eph.to_icrf_state(epoch, s[:3], s[3:])


def state_at(Y, epoch, tau, eph):
    """GMAT 呼吸映射：(历元, 圈内相位) → 地心 ICRF (r km, v km/s)。"""
    s = lap_phase_idx(Y, tau)
    return to_icrf_pkg(eph, epoch, s, jpl=TARGET["jpl"])


# =========================================================================== #
# 4. 真实力场（DE421 + 地球 J2/J3 + 月球 + 太阳）
# =========================================================================== #
def earth_j23_acc(r, j2, j3):
    a = np.zeros(3)
    if j2 == 0.0 and j3 == 0.0:
        return a
    x, y, z = r
    r2 = x*x + y*y + z*z; rn = np.sqrt(r2)
    rm5, rm7, rm9 = rn**-5, rn**-7, rn**-9
    if j2:
        K2 = 1.5 * GM_E * j2 * R_EARTH**2; q = 5*z*z/r2
        a += K2 * np.array([x*(q-1), y*(q-1), z*(q-3)]) * rm5
    if j3:
        K3 = GM_E * j3 * R_EARTH**3
        a[:2] += 2.5*K3*(7*z**3*np.array([x, y])*rm9 - 3*z*np.array([x, y])*rm7)
        a[2] += K3*(1.5*rm5 - 15*z*z*rm7 + 17.5*z**4*rm9)
    return a


class RealForce:
    def __init__(self, eph, t0, j2=J2_DEF, j3=J3_DEF, sun=True):
        self.eph, self.t0 = eph, t0
        self.j2, self.j3 = j2, j3
        self.sun = bool(sun and eph.has_sun)

    def acc(self, r, s):
        t = self.t0 + dt.timedelta(seconds=s)
        rm = self.eph.moon(t); d = r - rm
        rn, dn, rmn = np.linalg.norm(r), np.linalg.norm(d), np.linalg.norm(rm)
        a = -GM_E*r/rn**3 - GM_M*(d/dn**3 + rm/rmn**3) + earth_j23_acc(r, self.j2, self.j3)
        if self.sun:
            rs = self.eph.sun(t); ds = r - rs
            a += -GM_S*(ds/np.linalg.norm(ds)**3 + rs/np.linalg.norm(rs)**3)
        return a

    def rhs(self, s, y):
        return np.concatenate([y[3:], self.acc(y[:3], s)])


def wenchang_check(nT):
    if np.linalg.norm(nT) < 1e-12:
        return (np.nan, np.nan, False, "角动量退化")
    nT = nT/np.linalg.norm(nT)
    i_deg = np.rad2deg(np.arccos(min(1.0, abs(np.dot(nT, np.array([0, 0, 1.0]))))))
    if i_deg < INC_WENCHANG - 1e-6:
        return (i_deg, np.nan, False, f"倾角 {i_deg:.1f}° < {INC_WENCHANG}°")
    sA = np.cos(np.deg2rad(i_deg))/np.cos(np.deg2rad(INC_WENCHANG))
    if not (-1 <= sA <= 1):
        return (i_deg, np.nan, False, "射向无解")
    az = 180.0 - np.rad2deg(np.arcsin(sA))
    if not (AZ_MIN - 1e-6 <= az <= AZ_MAX + 1e-6):
        return (i_deg, az, False, f"射向 {az:.1f}° 超走廊")
    return (i_deg, az, True, "")


def ascent_geometry(i_deg):
    """文昌发射几何：给定轨道倾角，返回
    (u_site, u_inj, ascent_deg, lat_inj_deg)
      u_site     : 发射场纬度幅角(从升交点, deg)
      u_inj      : 上升段结束(入轨)点纬度幅角, 已跨过南纬 ASCENT_LAT_MIN
      ascent_deg : 上升段地面投影角度 = u_inj - u_site
      lat_inj_deg: 入轨点地面纬度(应 <= ASCENT_LAT_MIN)
    文昌在北纬 INC_WENCHANG, 沿东南射向(az 由倾角定)飞, 注入点落在南半球。"""
    i = np.deg2rad(i_deg)
    phi = np.deg2rad(INC_WENCHANG)
    if np.sin(i) <= 0:
        return (np.nan,) * 4
    ratio = np.sin(phi) / np.sin(i)
    if abs(ratio) > 1:
        return (np.nan,) * 4
    u_site = 180.0 - np.rad2deg(np.arcsin(ratio))       # 发射场在下降段
    s = np.sin(np.deg2rad(ASCENT_LAT_MIN)) / np.sin(i) # sin(注入点纬度)
    if abs(s) > 1:
        return (np.nan,) * 4
    u_inj = 180.0 - np.rad2deg(np.arcsin(s))            # 注入点在南半球下降段
    ascent_deg = u_inj - u_site
    lat_inj = np.rad2deg(np.arcsin(np.sin(i) * np.sin(np.deg2rad(u_inj))))
    return (u_site, u_inj, ascent_deg, lat_inj)


def burn_phase(r_dep, nT):
    """点火点在轨道面内的纬度幅角 u_burn(deg, 从升交点量, 0-360)。"""
    nT = nT / np.linalg.norm(nT)
    n_asc = np.cross(np.array([0, 0, 1.0]), nT)
    if np.linalg.norm(n_asc) < 1e-12:
        return np.nan
    n_asc /= np.linalg.norm(n_asc)
    rhat = r_dep / np.linalg.norm(r_dep)
    cu = np.dot(rhat, n_asc)
    su = np.dot(rhat, np.cross(nT, n_asc))
    return np.rad2deg(np.arctan2(su, cu)) % 360.0


def coast_minutes(coast_deg):
    """LEO 滑行时间(分钟)：按圆轨道周期 T_LEO_MIN，角度占比换算。"""
    return (coast_deg / 360.0) * T_LEO_MIN if np.isfinite(coast_deg) else float("nan")


def liftoff_utc(t_dep_burn, coast_deg):
    """起飞时刻 = ΔV1 点火时刻 - 滑行时间 - 上升段时间。"""
    return t_dep_burn - dt.timedelta(minutes=coast_minutes(coast_deg) + ASCENT_MIN)


def phase_times(row):
    """从修正结果行取 (上升段分钟, 滑行分钟)，兼容缺新字段的旧 CSV。"""
    cm = row.get("coast_min", "")
    cm = float(cm) if cm not in ("", None) else coast_minutes(float(row["coast_deg"]))
    am = row.get("ascent_min", "")
    am = float(am) if am not in ("", None) else float(ASCENT_MIN)
    return am, cm


# =========================================================================== #
# 5. Lambert（两体粗筛）
# =========================================================================== #
def _c2c3(z):
    if z > 1e-6:
        s = np.sqrt(z); return (1-np.cos(s))/z, (s-np.sin(s))/z**1.5
    if z < -1e-6:
        s = np.sqrt(-z); return (np.cosh(s)-1)/(-z), (np.sinh(s)-s)/(-z)**1.5
    return 0.5 - z/24, 1/6 - z/120


def lambert_both(r1, r2, tof_s, mu=GM_E):
    n1, n2 = np.linalg.norm(r1), np.linalg.norm(r2)
    dth = np.arccos(np.clip(np.dot(r1, r2)/(n1*n2), -1, 1))
    if np.cross(r1, r2)[2] < 0:
        dth = 2*np.pi - dth
    A = np.sin(dth)*np.sqrt(n1*n2/(1-np.cos(dth)))

    def y_of(z):
        C, S = _c2c3(z); return n1 + n2 + A*(z*S-1)/np.sqrt(C)

    def F(z):
        C, S = _c2c3(z); y = y_of(z)
        return np.nan if y < 0 else (y/C)**1.5*S + A*np.sqrt(y) - np.sqrt(mu)*tof_s

    lo, hi = -4*np.pi**2+1e-6, 4*np.pi**2-1e-6
    flo, fhi = F(lo), F(hi)
    flo = -1e300 if not np.isfinite(flo) else flo
    fhi = 1e300 if not np.isfinite(fhi) else fhi
    if (flo > 0 and fhi > 0) or (flo < 0 and fhi < 0):
        return None, None
    for _ in range(60):
        mid = 0.5*(lo+hi); fm = F(mid)
        if not np.isfinite(fm):
            lo = mid; continue
        if fm == 0 or np.signbit(flo) != np.signbit(fm):
            hi = mid
        else:
            lo, flo = mid, fm
    z = 0.5*(lo+hi); C, S = _c2c3(z); y = y_of(z)
    if y < 0:
        return None, None
    f = 1-y/n1; g = A*np.sqrt(y/mu); gdot = 1-y/n2
    return (r2-f*r1)/g, (gdot*r2-r1)/g


def two_body_tof(R_end):
    """对径 180° 转移的自然半周期(天)：π√(a³/μ)，a=(R_LEO+|R_end|)/2。
    粗筛基准 tof；实际转移角 <180° 时按 Kepler 弧占比经验缩放（见 coarse_scan），
    最终以 3.5–6 天为窗口夹取。该 tof 口径是设计假设（粗筛起点），非最优声明。"""
    a = 0.5*(R_LEO+np.linalg.norm(R_end))
    return float(np.clip(np.pi*np.sqrt(a**3/GM_E)/86400.0, 3.5, 6.0))


# =========================================================================== #
# 6. 粗筛：扫描 (到达历元 × 相位 × 转移角) → 文昌可行窗口
# =========================================================================== #
def coarse_scan(eph, Y, start, days, step, phases):
    t0 = dt.datetime.strptime(start, "%Y-%m-%d")
    wins = []; n_grid = 0
    for day in range(0, days, step):
        t_arr = t0 + dt.timedelta(days=day)
        for k in range(phases):
            tau = k/phases
            R_end, V_end = state_at(Y, t_arr, tau, eph)
            rn = np.linalg.norm(R_end); rhat = R_end/rn
            w = np.cross(rhat, np.array([0, 0, 1.0]))
            if np.linalg.norm(w) < 1e-6:
                w = np.cross(rhat, np.array([0, 1.0, 0]))
            w /= np.linalg.norm(w)
            tof_base = two_body_tof(R_end)
            for dth_deg in DEP_DELTAS:          # 转移角 120–165°，避开 180° 退化
                n_grid += 1
                dth = np.deg2rad(dth_deg)
                # 出发点 = 对径方向向 w 侧偏转 (180°−dth)
                r_dep = R_LEO*(np.cos(dth)*rhat + np.sin(dth)*w)
                # tof 经验缩放：转移弧占比 Δθ/180°（Kepler 近似，粗筛排序用）
                tof_d = float(np.clip(tof_base * dth_deg/180.0, 3.5, 6.0))
                v_dep, v_arr = lambert_both(r_dep, R_end, tof_d*86400.0)
                if v_dep is None:
                    continue
                nT = np.cross(r_dep, v_dep)
                if np.linalg.norm(nT) < 1e-9:
                    continue
                inc, az, ok, _ = wenchang_check(nT)
                if not ok:
                    continue
                nT_u = nT/np.linalg.norm(nT)
                that = np.cross(nT_u, r_dep/np.linalg.norm(r_dep)); that /= np.linalg.norm(that)
                dv1 = float(np.linalg.norm(v_dep - VC_LEO*that))
                dv2 = float(np.linalg.norm(V_end - v_arr))
                wins.append(dict(t_dep=t_arr-dt.timedelta(days=tof_d), t_arr=t_arr,
                                 tau=tau, tof_d=tof_d, dep_delta=dth_deg,
                                 dv1=dv1, dv2=dv2,
                                 total=dv1+dv2, inc=inc, az=az,
                                 r_end=R_end, v_end=V_end, r_dep=r_dep, v_dep=v_dep))
    print("粗筛 %d 组合(历元%d×相位%d×转移角%d) → 文昌可行 %d (%.1f%%)" %
          (n_grid, len(range(0, days, step)), phases, len(DEP_DELTAS),
           len(wins), 100.0*len(wins)/max(n_grid, 1)))
    wins.sort(key=lambda d: d["total"])
    return wins


COARSE_COLS = ["idx", "dep_utc", "dep_std_mjd", "dep_gmat_mjd", "arr_utc",
               "arr_std_mjd", "arr_gmat_mjd", "tau", "tof_days", "dep_delta_deg",
               "dv1_2body_kms", "dv2_2body_kms", "dv_total_2body_kms",
               "inc_deg", "az_deg", "arr_x_km", "arr_y_km", "arr_z_km",
               "arr_vx_kms", "arr_vy_kms", "arr_vz_kms",
               "dep_x_km", "dep_y_km", "dep_z_km"]


# ---- CSV 参数指纹：换参数自动失效重算，同参数正常复用 ----
def coarse_params_key(orbit, start, days, step, phases):
    """粗筛参数指纹：写进 CSV 头，复用前校验，防换 --start/--days/--phases 静默错配。"""
    return dict(tool="diyuekongjian", kind="coarse", orbit=orbit, start=start,
                days=str(days), step=str(step), phases=str(phases),
                deltas=".".join("%.0f" % d for d in DEP_DELTAS))


def refined_params_key(orbit, top, tol_km, coarse_md5):
    return dict(tool="diyuekongjian", kind="refined", orbit=orbit,
                top=str(top), tol_km=str(tol_km), coarse_md5=coarse_md5)


def _params_from_head(path):
    """读 CSV 头部 '# params: k=v ...' 行；无则返回 {}。"""
    try:
        with open(path) as f:
            for ln in f:
                if ln.startswith("# params:"):
                    out = {}
                    for kv in ln[len("# params:"):].split():
                        k, v = kv.split("=", 1)
                        out[k] = v
                    return out
                if ln.startswith("#"):
                    continue
                break
    except OSError:
        pass
    return {}


def _fmt_params(p):
    return " ".join("%s=%s" % kv for kv in sorted(p.items()))


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def write_coarse(path, wins, params):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["# params: " + _fmt_params(params)])
        w.writerow(COARSE_COLS)
        for i, d in enumerate(wins):
            w.writerow([i, utc_str(d["t_dep"]), "%.6f"%std_mjd(d["t_dep"]),
                        "%.6f"%gmat_mjd(d["t_dep"]), utc_str(d["t_arr"]),
                        "%.6f"%std_mjd(d["t_arr"]), "%.6f"%gmat_mjd(d["t_arr"]),
                        "%.9f"%d["tau"], "%.4f"%d["tof_d"], "%.1f"%d["dep_delta"],
                        "%.5f"%d["dv1"], "%.5f"%d["dv2"], "%.5f"%d["total"],
                        "%.3f"%d["inc"], "%.3f"%d["az"],
                        "%.3f"%d["r_end"][0], "%.3f"%d["r_end"][1], "%.3f"%d["r_end"][2],
                        "%.6f"%d["v_end"][0], "%.6f"%d["v_end"][1], "%.6f"%d["v_end"][2],
                        "%.3f"%d["r_dep"][0], "%.3f"%d["r_dep"][1], "%.3f"%d["r_dep"][2]])


def read_coarse(path, expect=None):
    """返回 (rows, params)。expect 给定时校验参数指纹，不符返回 (None, params)。"""
    params = _params_from_head(path)
    if expect is not None and params != expect:
        return None, params
    with open(path) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    rows = list(csv.DictReader(lines))
    rows.sort(key=lambda r: float(r["dv_total_2body_kms"]))
    return rows, params


# =========================================================================== #
# 7. 真实力场修正：变量 [v_dep(3), θ]，打靶到 R_end
# =========================================================================== #
def refine(eph, Y, t_arr, tau, tof_d, dep_delta=180.0, tol_km=50.0, max_nfev=30):
    """真实力场打靶：变量 [v_dep(3), θ]，θ 为出发点绕对径方向的角度（0=对径）。
    dep_delta 仅记录继承自粗筛的转移角(°)，便于追溯；打靶本身不受其约束。"""
    R_end, V_end = state_at(Y, t_arr, tau, eph)
    rn = np.linalg.norm(R_end); rh = R_end/rn
    t_dep = t_arr - dt.timedelta(days=tof_d)
    rf = RealForce(eph, t_dep)
    T = tof_d*86400.0
    u = -rh
    w = np.cross(rh, np.array([0, 0, 1.0]))
    if np.linalg.norm(w) < 1e-6:
        w = np.cross(rh, np.array([0, 1.0, 0]))
    w /= np.linalg.norm(w)
    v0 = -V_end/np.linalg.norm(V_end)*np.sqrt(2*GM_E*(1/R_LEO-1/(R_LEO+rn)))

    def end_pos(x):
        v, th = x[:3], x[3]
        r_dep = R_LEO*(np.cos(th)*u + np.sin(th)*w)
        sol = solve_ivp(rf.rhs, (0, T), np.concatenate([r_dep, v]),
                        method="DOP853", rtol=1e-9, atol=1e-8)
        return sol.y[:3, -1], r_dep

    def res(x):
        return end_pos(x)[0] - R_end

    ls = least_squares(res, np.concatenate([v0, [0.0]]), jac="2-point",
                       method="trf", xtol=1e-10, ftol=1e-10, gtol=1e-10,
                       max_nfev=max_nfev, x_scale="jac")
    x = ls.x
    err = float(np.linalg.norm(res(x)))
    r_arr, r_dep = end_pos(x)
    v_dep = x[:3]
    sol = solve_ivp(rf.rhs, (0, T), np.concatenate([r_dep, v_dep]),
                    method="DOP853", rtol=1e-10, atol=1e-11)
    v_arr = sol.y[3:6, -1]
    nT = np.cross(r_dep, v_dep)
    inc, az, ok_wc, reason = wenchang_check(nT)
    that0 = np.cross(nT/np.linalg.norm(nT), r_dep/np.linalg.norm(r_dep))
    that0 /= np.linalg.norm(that0)
    dv1 = float(np.linalg.norm(v_dep - VC_LEO*that0))
    dv2 = float(np.linalg.norm(V_end - v_arr))
    # ---- LEO 滑行几何：发射场→上升段(跨南纬5°)→滑行→ΔV1 点火 ----
    u_site, u_inj, ascent_deg, lat_inj = ascent_geometry(inc)
    u_burn = burn_phase(r_dep, nT)
    coast = (u_burn - u_inj) % 360.0 if np.isfinite(u_inj) else np.nan
    ok_coast = np.isfinite(coast) and coast <= COAST_MAX_DEG + 1e-6
    if ok_wc and not ok_coast:
        reason = ("滑行 %.0f° > %.0f°" % (coast, COAST_MAX_DEG)) if np.isfinite(coast) else "滑行几何无解"
    liftoff = liftoff_utc(t_dep, coast) if ok_coast else None
    ok = err <= tol_km and ok_wc and ok_coast
    return dict(ok=ok, reason=("" if ok else (f"err={err:.0f}km" if err > tol_km else reason)),
                t_dep=t_dep, t_arr=t_arr, tau=tau, tof_d=tof_d, dep_delta=dep_delta, err=err,
                theta=float(x[3]), dv1=dv1, dv2=dv2, total=dv1+dv2,
                inc=inc, az=az, r_end=R_end, v_end=V_end,
                r_dep=r_dep, v_dep=v_dep, v_arr=v_arr, nfev=ls.nfev,
                u_site=u_site, u_inj=u_inj, u_burn=u_burn, ascent_deg=ascent_deg,
                lat_inj=lat_inj, coast=coast, liftoff=liftoff,
                coast_min=coast_minutes(coast), ascent_min=ASCENT_MIN)


REFINED_COLS = ["idx", "dep_utc", "dep_std_mjd", "dep_gmat_mjd", "arr_utc",
                "arr_std_mjd", "arr_gmat_mjd", "tau", "tof_days", "dep_delta_deg",
                "ok", "reason",
                "dv1_kms", "dv2_kms", "dv_total_kms", "err_km", "inc_deg", "az_deg",
                "dep_theta_rad", "nfev",
                "u_site_deg", "u_inj_deg", "u_burn_deg", "ascent_ground_deg", "lat_inj_deg",
                "coast_deg", "coast_min", "ascent_min", "liftoff_utc", "burn_utc",
                "arr_x_km", "arr_y_km", "arr_z_km", "arr_vx_kms", "arr_vy_kms", "arr_vz_kms",
                "dep_x_km", "dep_y_km", "dep_z_km", "vdep_x_kms", "vdep_y_kms", "vdep_z_kms",
                "varr_x_kms", "varr_y_kms", "varr_z_kms"]


def write_refined(path, results, params):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["# params: " + _fmt_params(params)])
        w.writerow(REFINED_COLS)
        for i, d in enumerate(results):
            w.writerow([i, utc_str(d["t_dep"]), "%.6f"%std_mjd(d["t_dep"]),
                        "%.6f"%gmat_mjd(d["t_dep"]), utc_str(d["t_arr"]),
                        "%.6f"%std_mjd(d["t_arr"]), "%.6f"%gmat_mjd(d["t_arr"]),
                        "%.9f"%d["tau"], "%.4f"%d["tof_d"], "%.1f"%d["dep_delta"],
                        d["ok"], d["reason"],
                        "%.5f"%d["dv1"], "%.5f"%d["dv2"], "%.5f"%d["total"], "%.3f"%d["err"],
                        "%.3f"%d["inc"] if np.isfinite(d["inc"]) else "",
                        "%.3f"%d["az"] if np.isfinite(d["az"]) else "",
                        "%.5f"%d["theta"], d["nfev"],
                        "%.3f"%d.get("u_site", float("nan")), "%.3f"%d.get("u_inj", float("nan")),
                        "%.3f"%d.get("u_burn", float("nan")), "%.3f"%d.get("ascent_deg", float("nan")),
                        "%.3f"%d.get("lat_inj", float("nan")), "%.3f"%d.get("coast", float("nan")),
                        "%.2f"%d.get("coast_min", float("nan")), "%.2f"%d.get("ascent_min", float("nan")),
                        utc_str(d["liftoff"]) if d.get("liftoff") else "", utc_str(d["t_dep"]),
                        "%.3f"%d["r_end"][0], "%.3f"%d["r_end"][1], "%.3f"%d["r_end"][2],
                        "%.6f"%d["v_end"][0], "%.6f"%d["v_end"][1], "%.6f"%d["v_end"][2],
                        "%.3f"%d["r_dep"][0], "%.3f"%d["r_dep"][1], "%.3f"%d["r_dep"][2],
                        "%.6f"%d["v_dep"][0], "%.6f"%d["v_dep"][1], "%.6f"%d["v_dep"][2],
                        "%.6f"%d["v_arr"][0], "%.6f"%d["v_arr"][1], "%.6f"%d["v_arr"][2]])


def read_refined(path, expect=None):
    """返回 (rows, params)。expect 给定时校验参数指纹，不符返回 (None, params)。"""
    params = _params_from_head(path)
    if expect is not None and params != expect:
        return None, params
    with open(path) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(lines)), params


def _is_ok(r):
    v = r["ok"]
    return v.lower() == "true" if isinstance(v, str) else bool(v)


def best_row(rows):
    """返回 (row, fallback)。fallback=True = 无 OK 行、从 BAD 里挑的 ΔV 最小候选
    （仅供参考，调用方必须警告且不得打印可导入 GMAT 状态）。"""
    ok = [r for r in rows if _is_ok(r)]
    if ok:
        return min(ok, key=lambda r: float(r["dv_total_kms"])), False
    return min(rows, key=lambda r: float(r["dv_total_kms"])), True


# =========================================================================== #
# 8. 绘图（可选）
# =========================================================================== #
def _vec(row, prefix, suf):
    return np.array([float(row["%s_%s%s" % (prefix, a, suf)]) for a in "xyz"])


def plot_scene(eph, Y, row, frame="l1xyz", out=None):
    if not MPL:
        print("[跳过绘图] 未安装 matplotlib；数值结果与 CSV 已正常输出。")
        return
    t_dep = parse_time(row["dep_utc"]); t_arr = parse_time(row["arr_utc"])
    tof_d = float(row["tof_days"]); tau = float(row["tau"])
    r_dep = _vec(row, "dep", "_km"); v_dep = _vec(row, "vdep", "_kms")
    r_end = _vec(row, "arr", "_km")
    rf = RealForce(eph, t_dep)
    sol = solve_ivp(rf.rhs, (0, tof_d*86400), np.concatenate([r_dep, v_dep]),
                    method="DOP853", rtol=1e-10, atol=1e-9, dense_output=True)
    ts = np.linspace(0, tof_d*86400, 400)
    traj_i = sol.sol(ts)[:3].T
    times_tr = [t_dep+dt.timedelta(seconds=float(s)) for s in ts]

    def conv(pts, times):
        if frame == "icrf":
            return np.asarray(pts, float)
        return np.array([eph.to_l1xyz(t, p) for t, p in zip(times, pts)])

    traj = conv(traj_i, times_tr)
    taus = np.linspace(0, 1, 241)
    nrho_i = np.array([state_at(Y, t_arr, tt, eph)[0] for tt in taus])
    nrho = conv(nrho_i, [t_arr]*len(taus))
    mont = np.array([eph.moon(t_dep+dt.timedelta(days=tof_d*x)) for x in np.linspace(0, 1, 80)])
    mont_t = [t_dep+dt.timedelta(days=tof_d*x) for x in np.linspace(0, 1, 80)]
    moon = conv(mont, mont_t)
    dep = conv([r_dep], [t_dep])[0]; arr = conv([r_end], [t_arr])[0]
    moon_arr = conv([eph.moon(t_arr)], [t_arr])[0]
    earth_arr = conv([np.zeros(3)], [t_arr])[0]
    l1 = np.zeros(3) if frame == "l1xyz" else eph.to_l1xyz(t_arr, np.zeros(3))
    l2 = l2_point(eph, t_arr, frame)
    l4, l5 = l45_points(eph, t_arr, frame)
    # 智能：仅 L4/L5/L3 族展开全局视区并画三角平动点；其余保持地月近场、不画
    kind_key = TARGET.get("kind", "").lower()
    is_l45l3 = ("l4" in kind_key or "l5" in kind_key or "l3" in kind_key)
    wide = 1.15 * np.linalg.norm(eph.moon(t_arr)) if is_l45l3 else None

    fig = plt.figure(figsize=(16, 10.6))
    ax = fig.add_subplot(221, projection="3d"); ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223); ax4 = fig.add_subplot(224)
    fig.subplots_adjust(wspace=0.22, hspace=0.30, top=0.93)
    ctr = 0.5*(nrho.min(axis=0)+nrho.max(axis=0))
    ax.plot(traj[:,0], traj[:,1], traj[:,2], color="#d62728", lw=1.8, label="转移(真实力场)")
    ax.plot(nrho[:,0], nrho[:,1], nrho[:,2], color="#1f77b4", lw=2.6, alpha=1.0,
            zorder=6, label="目标 "+TARGET["label"])
    ax.scatter([ctr[0]],[ctr[1]],[ctr[2]], color="#1f77b4", s=48, marker="D",
               edgecolor="white", linewidth=0.8, zorder=7, label="目标轨道中心")
    ax.plot(moon[:,0], moon[:,1], moon[:,2], color="#888", lw=1, ls="--", label="月球轨迹")
    ax.scatter(*earth_arr, color="#1f77b4", s=90, label="地球")
    ax.scatter(*moon_arr, color="#555", s=45, label="月球@到达")
    ax.scatter(*l1, color="#9467bd", s=35, marker="x", label="L1")
    ax.scatter(*l2, color="#8c564b", s=35, marker="x", label="L2")
    if is_l45l3:
        ax.scatter(*l4, color="#2ca02c", s=40, marker="x", label="L4")
        ax.scatter(*l5, color="#17becf", s=40, marker="x", label="L5")
    ax.scatter(*dep, color="#2ca02c", s=45, marker="^", label="出发(LEO)")
    ax.scatter(*arr, color="#ff7f0e", s=75, marker="*", label="注入点")
    ax.set_xlabel("X[km]"); ax.set_ylabel("Y[km]"); ax.set_zlabel("Z[km]")
    ax.set_title("3D — %s 系%s" % ("L1xyz(呼吸)" if frame == "l1xyz" else "ICRF",
                                  "（全局含三角点）" if wide is not None else ""))
    if wide is not None:
        ax.set_xlim(-wide, wide); ax.set_ylim(-wide, wide); ax.set_zlim(-wide, wide)
    ax.legend(loc="upper left", fontsize=7)
    try: ax.set_box_aspect((1,1,1))
    except Exception: pass
    ax.view_init(22, -58)

    for data, c, lab, z in [(traj,"#d62728","转移",2),(nrho,"#1f77b4",TARGET["label"],6),(moon,"#888","月球轨迹",2)]:
        ax2.plot(data[:,0], data[:,2], color=c, lw=(2.6 if z==6 else 1.6),
                 alpha=(1.0 if z==6 else 0.9), zorder=z, label=lab)
    ax2.scatter(ctr[0], ctr[2], color="#1f77b4", s=48, marker="D",
                edgecolor="white", linewidth=0.8, zorder=7)
    ax2.scatter(earth_arr[0], earth_arr[2], color="#1f77b4", s=90, label="地球")
    ax2.scatter(moon_arr[0], moon_arr[2], color="#555", s=45, label="月球")
    ax2.scatter(l1[0], l1[2], color="#9467bd", s=35, marker="x", label="L1")
    ax2.scatter(l2[0], l2[2], color="#8c564b", s=35, marker="x", label="L2")
    ax2.scatter(arr[0], arr[2], color="#ff7f0e", s=75, marker="*", label="注入点")
    ax2.set_xlabel("X[km]"); ax2.set_ylabel("Z[km]")
    ax2.set_title("XZ 侧视" + ("（全局）" if wide is not None else ""))
    if wide is not None:
        ax2.set_xlim(-wide, wide); ax2.set_ylim(-wide, wide)
    ax2.axis("equal"); ax2.grid(alpha=0.3); ax2.legend(loc="upper right", fontsize=7)

    # 放大平面按每条轨道的 plane 字段选：xy(俯视)/xz(侧视)/yz(绕地月连线)
    kind = TARGET.get("kind", "")
    plane = TARGET.get("plane", "xz")
    is_halo = "halo" in kind
    ia, ib = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[plane]
    xlab = "X[km]" if ia == 0 else "Y[km]"
    ylab = "Z[km]" if ib == 2 else "Y[km]"
    cx, cz = 0.5*(nrho[:,ia].min()+nrho[:,ia].max()), 0.5*(nrho[:,ib].min()+nrho[:,ib].max())
    half = 1.25*max(np.max(np.abs(nrho[:,ia]-cx)), np.max(np.abs(nrho[:,ib]-cz)),
                    np.abs(arr[ia]-cx), np.abs(arr[ib]-cz), 1)
    ax3.plot(nrho[:,ia], nrho[:,ib], color="#1f77b4", lw=2.6, alpha=1.0, zorder=6, label=TARGET["label"])
    ax3.scatter(moon_arr[ia], moon_arr[ib], color="#555", s=90, label="月球")
    ax3.scatter(arr[ia], arr[ib], color="#ff7f0e", s=110, marker="*", label="注入点")
    # L4/L5 三角点：仅 L4/L5 族且 xy 放大面(能看到 ±y)时画
    if is_l45l3 and plane == "xy":
        l4, l5 = l45_points(eph, t_arr, frame)
        ax3.scatter(l4[ia], l4[ib], color="#2ca02c", s=70, marker="x", label="L4")
        ax3.scatter(l5[ia], l5[ib], color="#17becf", s=70, marker="x", label="L5")
    ax3.set_xlim(cx-half, cx+half); ax3.set_ylim(cz-half, cz+half)
    ax3.set_xlabel(xlab); ax3.set_ylabel(ylab)
    pane = {"xy": "XY", "xz": "XZ", "yz": "YZ"}[plane]
    center_tag = "绕L2" if "l2" in kind else "绕L1"
    ax3.set_title(("%s 环(%s,%s)" % (TARGET["label"], pane, center_tag)) if is_halo
                  else ("%s 放大(%s)" % (TARGET["label"], pane)))
    ax3.axis("equal"); ax3.grid(alpha=0.3); ax3.legend(loc="upper right", fontsize=7)

    # 全局 XY 俯视：固定覆盖整个地月系统，L4/L5 呼吸点始终可见
    if frame == "icrf":
        g4 = eph.frame(t_arr); d4ref = eph.d(t_arr)
        def _g4(p): return g4.T @ (np.asarray(p, float)*d4ref)
        eg4, mg4 = _g4([0,0,0]), _g4([1,0,0])
        l1g4, l2g4 = _g4([1-GAMMA,0,0]), _g4([1+GAMMA2,0,0])
        l4g4, l5g4 = eph.frame(t_arr).T @ (np.array([0.5, SQRT3_2, 0])*d4ref), \
                     eph.frame(t_arr).T @ (np.array([0.5,-SQRT3_2, 0])*d4ref)
        traj4 = traj; nrho4 = nrho; arr4 = arr
        ext = 1.18*d4ref
    else:
        eg4 = np.array([-(1-GAMMA)*eph.d(t_arr),0,0])
        mg4 = np.array([GAMMA*eph.d(t_arr),0,0])
        l1g4 = np.zeros(3); l2g4 = l2.copy()
        l4g4, l5g4 = l4.copy(), l5.copy()
        traj4 = traj; nrho4 = nrho; arr4 = arr
        ext = 1.18*eph.d(t_arr)
    ax4.plot([eg4[0], mg4[0]],[eg4[1], mg4[1]], color="#888", lw=1, alpha=0.5)
    ax4.plot(nrho4[:,0], nrho4[:,1], color="#1f77b4", lw=2.6, alpha=1.0,
             zorder=6)  # 蓝色目标轨道线始终画、置顶、全不透明
    ax4.scatter(ctr[0], ctr[1], color="#1f77b4", s=48, marker="D",
                edgecolor="white", linewidth=0.8, zorder=7)
    ax4.plot(traj4[:,0], traj4[:,1], color="#d62728", lw=1.2, alpha=0.8)
    ax4.scatter(*l1g4, color="#9467bd", s=26, marker="x")
    ax4.scatter(*l2g4, color="#8c564b", s=26, marker="x")
    if is_l45l3:
        ax4.scatter(*l4g4, color="#2ca02c", s=55, marker="x", mew=2)
        ax4.scatter(*l5g4, color="#17becf", s=55, marker="x", mew=2)
    ax4.scatter(eg4[0], eg4[1], color="#2b7bbf", s=90)
    ax4.scatter(mg4[0], mg4[1], color="#555", s=45)
    ax4.scatter(arr4[0], arr4[1], color="#ff7f0e", s=90, marker="*")
    ax4.set_xlim(-ext, ext); ax4.set_ylim(-ext, ext)
    ax4.set_aspect("equal"); ax4.grid(alpha=0.2)
    # 俯视图不放图例
    ax4.set_title("全局 XY 俯视" + ("：L4/L5 呼吸点" if is_l45l3 else "：地月同框"))
    ax4.set_xlabel("X[km]"); ax4.set_ylabel("Y[km]")

    info = ("窗口 τ=%.4f 出发%s UTC\n到达%s UTC\nΔV1=%s ΔV2=%s 合计=%s km/s\n"
            "残差=%s km 倾角=%s° 射向=%s°"
            % (tau, row["dep_utc"], row["arr_utc"], row["dv1_kms"], row["dv2_kms"],
               row["dv_total_kms"], row["err_km"], row["inc_deg"], row["az_deg"]))
    if row.get("liftoff_utc"):
        liftoff_short = row["liftoff_utc"][5:16]   # MM-DD HH:MM
        burn_short = row["burn_utc"][5:16]
        am, cm = phase_times(row)
        info += ("\n起飞%s 上升%.0f°/%.0fmin(南纬%.0f°) 滑行%.0f°/%.1fmin 点火%s"
                 % (liftoff_short, float(row["ascent_ground_deg"]), am,
                    abs(float(row["lat_inj_deg"])), float(row["coast_deg"]), cm,
                    burn_short))
    ax2.text(0.02, 0.02, info, transform=ax2.transAxes, fontsize=8.5, va="bottom",
             bbox=dict(fc="white", alpha=0.85, ec="#ccc"))
    fig.suptitle("文昌→%s 转移（DE421 真实力场，1:1，γ=%.6f）" % (TARGET["label"], GAMMA), fontsize=12)
    fig.tight_layout(rect=[0,0,1,0.95])
    out = out or os.path.join(HERE, "%s_scene_%s.png" % (TARGET.get("kind", "baseline"), frame))
    # 静图 PNG 输出（默认关闭；需要时连同 main 中的调用一起启用）：
    # fig.savefig(out, dpi=150, bbox_inches="tight")
    # print("已写图片:", out)
    return out


def animate_scene(eph, Y, row, out=None, frames=160, laps=1.0, interval=130):
    if not MPL:
        print("[跳过动图] 未安装 matplotlib；数值结果与 CSV 已正常输出。")
        return
    t_dep = parse_time(row["dep_utc"]); t_arr = parse_time(row["arr_utc"])
    tof_d = float(row["tof_days"])
    r_dep = _vec(row, "dep", "_km"); v_dep = _vec(row, "vdep", "_kms")
    r_end = _vec(row, "arr", "_km")
    v_end = np.array([float(row["arr_v%s_kms"%c]) for c in "xyz"])

    rf1 = RealForce(eph, t_dep)
    sol1 = solve_ivp(rf1.rhs, (0, tof_d*86400), np.concatenate([r_dep, v_dep]),
                     method="DOP853", rtol=1e-10, atol=1e-9, dense_output=True)
    rf2 = RealForce(eph, t_arr)
    sol2 = solve_ivp(rf2.rhs, (0, laps*TARGET["period_days"]*86400), np.concatenate([r_end, v_end]),
                     method="DOP853", rtol=1e-10, atol=1e-9, dense_output=True)

    n1 = max(2, int(frames*0.5)); n2 = frames-n1
    t1 = [t_dep+dt.timedelta(days=tof_d*k/(n1-1)) for k in range(n1)]
    t2 = [t_arr+dt.timedelta(days=laps*TARGET["period_days"]*k/(n2-1)) for k in range(n2)]
    times = t1+t2
    r_icrf = np.zeros((frames, 3))
    for k, t in enumerate(times):
        r_icrf[k] = (sol1.sol((t-t_dep).total_seconds())[:3] if k < n1
                     else sol2.sol((t-t_arr).total_seconds())[:3])
    dev = np.array([eph.to_l1xyz(t, r) for t, r in zip(times, r_icrf)])
    ds = np.array([eph.d(t) for t in times])
    earth_x = -(1-GAMMA)*ds; moon_x = GAMMA*ds; l2_x = L2_X_FACTOR*ds
    taus = np.linspace(0, 1, 241)
    nrho_i = np.array([state_at(Y, t_arr, tt, eph)[0] for tt in taus])
    R_arr, d_arr = eph.frame(t_arr), eph.d(t_arr)
    nrho = nrho_i@R_arr.T - d_arr*(1-GAMMA)*XHAT
    arr_l1 = eph.to_l1xyz(t_arr, r_end)
    drift = np.linalg.norm(sol2.y[:3, -1]-r_end)

    # 智能视区：仅 L4/L5/L3 族展开到整个地月系统以显示三角平动点；其余保持地月近场
    kind = TARGET.get("kind", "").lower()
    is_l45l3 = ("l4" in kind or "l5" in kind or "l3" in kind)
    dmax = ds.max()
    wide = 1.15 * dmax if is_l45l3 else None   # 容纳三角点 (±√3/2·d≈±0.866d)

    fig = plt.figure(figsize=(16, 10.6))
    ax1 = fig.add_subplot(221, projection="3d"); ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223); ax4 = fig.add_subplot(224)
    fig.subplots_adjust(wspace=0.22, hspace=0.30, top=0.93)
    fig.suptitle("L1xyz 呼吸系·文昌→%s 转移→注入后真实力场轨迹（1:1，注入后%d圈漂移%.0fkm）"
                 % (TARGET["label"], laps, drift), fontsize=11.5, y=0.97)
    xlo, xhi = earth_x.min()-15000, moon_x.max()+75000
    # 蓝色理想轨道线：全不透明、加粗、置顶；质心标记便于全局视区定位
    ctr = 0.5*(nrho.min(axis=0)+nrho.max(axis=0))

    ax1.plot(nrho[:,0], nrho[:,1], nrho[:,2], color="#1f77b4", lw=2.6, alpha=1.0,
             zorder=6, label="理想"+TARGET["label"])
    ax1.scatter([ctr[0]],[ctr[1]],[ctr[2]], color="#1f77b4", s=48, marker="D",
                edgecolor="white", linewidth=0.8, zorder=7, label="目标轨道中心")
    ax1.plot(moon_x, np.zeros(len(moon_x)), np.zeros(len(moon_x)), color="#888", lw=2, alpha=0.6)
    ax1.plot(earth_x, np.zeros(len(earth_x)), np.zeros(len(earth_x)), color="#2b7bbf", lw=1.6, alpha=0.5)
    ax1.scatter([0],[0],[0], color="#9467bd", s=28, marker="x", label="L1")
    ax1.scatter([arr_l1[0]],[arr_l1[1]],[arr_l1[2]], color="#ff7f0e", s=60, marker="*", label="注入点")
    e1, = ax1.plot([earth_x[0]],[0],[0], "o", color="#2b7bbf", ms=9)
    m1, = ax1.plot([moon_x[0]],[0],[0], "o", color="#333", ms=10)
    l2p1, = ax1.plot([l2_x[0]],[0],[0], "x", color="#8c564b", ms=9, mew=2, label="L2")
    t1l, = ax1.plot([],[],[], color="#d62728", lw=1.8, label="探测器(真实)")
    d1, = ax1.plot([],[],[], "o", color="#d62728", ms=6)
    # 全局视区标出三角平动点；其余保持地月近场视区
    l4p1 = l5p1 = None
    if wide is not None:
        ax1.set_xlim(-wide, wide); ax1.set_ylim(-wide, wide); ax1.set_zlim(-wide, wide)
        _l4a, _l5a = l45_points(eph, times[0], "l1xyz")
        l4p1, = ax1.plot([_l4a[0]],[_l4a[1]],[_l4a[2]], "x", color="#2ca02c", ms=10, mew=2, label="L4")
        l5p1, = ax1.plot([_l5a[0]],[_l5a[1]],[_l5a[2]], "x", color="#17becf", ms=10, mew=2, label="L5")
    else:
        ax1.set_xlim(xlo,xhi); ax1.set_ylim(-90000,90000); ax1.set_zlim(-95000,95000)
    ax1.set_box_aspect((1,1,1) if wide is not None else (1.4,1,1))
    ax1.view_init(20,-62); ax1.legend(loc="upper left", fontsize=7)
    ax1.set_title("3D" + ("（全局，含三角点）" if wide is not None else ""))

    ax2.plot(nrho[:,0],nrho[:,2], color="#1f77b4", lw=2.6, alpha=1.0, zorder=6,
             label="理想"+TARGET["label"])
    ax2.scatter([ctr[0]],[ctr[2]], color="#1f77b4", s=48, marker="D",
                edgecolor="white", linewidth=0.8, zorder=7)
    ax2.plot(moon_x, np.zeros(len(moon_x)), color="#888", lw=2, alpha=0.6)
    ax2.plot(earth_x, np.zeros(len(earth_x)), color="#2b7bbf", lw=1.6, alpha=0.5)
    ax2.scatter([0],[0], color="#9467bd", s=28, marker="x", label="L1")
    ax2.scatter(arr_l1[0],arr_l1[2], color="#ff7f0e", s=80, marker="*", label="注入点")
    e2, = ax2.plot([earth_x[0]],[0],"o",color="#2b7bbf",ms=9)
    m2, = ax2.plot([moon_x[0]],[0],"o",color="#333",ms=10)
    l2p2, = ax2.plot([l2_x[0]],[0],"x",color="#8c564b",ms=9,mew=2,label="L2")
    t2l, = ax2.plot([],[],color="#d62728",lw=1.8,label="探测器(真实)")
    d2, = ax2.plot([],[],"o",color="#d62728",ms=6)
    if wide is not None:
        ax2.set_xlim(-wide, wide); ax2.set_ylim(-wide, wide)
    else:
        ax2.set_xlim(xlo,xhi); ax2.set_ylim(-95000,95000)
    ax2.set_aspect("equal")
    ax2.grid(alpha=0.2); ax2.legend(loc="lower left", fontsize=7)
    ax2.set_title("XZ 侧视：地月同框" + ("（全局）" if wide is not None else ""))
    txt = ax2.text(0.02,0.97,"",transform=ax2.transAxes,va="top",fontsize=8.5,
                   bbox=dict(boxstyle="round,pad=0.3",fc="wheat",alpha=0.85))

    kind3 = TARGET.get("kind", "")
    plane3 = TARGET.get("plane", "xz")
    ia, ib = {"xy": (0,1), "xz": (0,2), "yz": (1,2)}[plane3]
    cx, cz = 0.5*(nrho[:,ia].min()+nrho[:,ia].max()), 0.5*(nrho[:,ib].min()+nrho[:,ib].max())
    half = 1.2*max(np.max(np.abs(nrho[:,ia]-cx)), np.max(np.abs(nrho[:,ib]-cz)), 1)
    ax3.plot(nrho[:,ia],nrho[:,ib],color="#1f77b4",lw=2.6,alpha=1.0,zorder=6,label=TARGET["label"])
    ax3.scatter(moon_x.mean(),0,color="#333",s=100,label="月球")
    ax3.scatter(arr_l1[ia],arr_l1[ib],color="#ff7f0e",s=110,marker="*",label="注入点")
    m3, = ax3.plot([moon_x[0]],[0],"o",color="#555",ms=8)
    # L4/L5 呼吸点：仅 L4/L5 族且 xy 放大面（看得到 ±y）才画；其余轨道不画
    l4p3 = l5p3 = None
    if is_l45l3 and plane3 == "xy":
        # 放大面板为到达历元 t_arr 的静态快照，L4/L5 标记与轨道圈取同一历元。
        l4_0, l5_0 = l45_points(eph, t_arr, "l1xyz")
        l4p3, = ax3.plot([l4_0[ia]],[l4_0[ib]],"x",color="#2ca02c",ms=9,mew=2,label="L4")
        l5p3, = ax3.plot([l5_0[ia]],[l5_0[ib]],"x",color="#17becf",ms=9,mew=2,label="L5")
    t3l, = ax3.plot([],[],color="#d62728",lw=1.8,label="探测器")
    d3, = ax3.plot([],[],"o",color="#d62728",ms=6)
    ax3.set_xlim(cx-half,cx+half); ax3.set_ylim(cz-half,cz+half)
    ax3.set_aspect("equal"); ax3.grid(alpha=0.2); ax3.legend(loc="upper right", fontsize=7)
    pane3 = {"xy":"XY","xz":"XZ","yz":"YZ"}[plane3]
    ax3.set_title("%s 轨道放大(%s)" % (TARGET["label"], pane3))

    # ---- ax4：全局 XY 俯视。L4/L5/L3 族画三角点并加深视区；其余只画地月+目标轨道 ----
    x4lo, x4hi = -(1-GAMMA)*dmax - 0.12*dmax, L2_X_FACTOR*dmax + 0.12*dmax
    y4lim = SQRT3_2*dmax*1.18 if is_l45l3 else 1.15*dmax
    ax4.plot([-(1-GAMMA)*dmax, L2_X_FACTOR*dmax], [0, 0], color="#888", lw=1, alpha=0.5)
    ax4.plot(nrho[:,0], nrho[:,1], color="#1f77b4", lw=2.6, alpha=1.0,
             zorder=6)  # 蓝色目标轨道线（始终画、置顶、全不透明）
    ax4.scatter([ctr[0]],[ctr[1]], color="#1f77b4", s=48, marker="D",
                edgecolor="white", linewidth=0.8, zorder=7)
    ax4.scatter([0],[0], color="#9467bd", s=26, marker="x")
    ax4.scatter(arr_l1[0], arr_l1[1], color="#ff7f0e", s=70, marker="*")
    e4, = ax4.plot([-(1-GAMMA)*ds[0]],[0], "o", color="#2b7bbf", ms=9)
    m4, = ax4.plot([GAMMA*ds[0]],[0], "o", color="#333", ms=10)
    l2p4, = ax4.plot([L2_X_FACTOR*ds[0]],[0], "x", color="#8c564b", ms=9, mew=2)
    l4p4 = l5p4 = None
    if is_l45l3:
        _l4_0, _l5_0 = l45_points(eph, times[0], "l1xyz")
        l4p4, = ax4.plot([_l4_0[0]],[_l4_0[1]], "x", color="#2ca02c", ms=11, mew=2.2)
        l5p4, = ax4.plot([_l5_0[0]],[_l5_0[1]], "x", color="#17becf", ms=11, mew=2.2)
    t4l, = ax4.plot([],[], color="#d62728", lw=1.5)
    d4, = ax4.plot([],[], "o", color="#d62728", ms=5)
    ax4.set_xlim(x4lo,x4hi); ax4.set_ylim(-y4lim,y4lim)
    ax4.set_aspect("equal"); ax4.grid(alpha=0.2)
    # 俯视图不放图例（标记含义已由其它面板与标题说明）
    ax4.set_title("全局 XY 俯视" + ("：L4/L5 呼吸点" if is_l45l3 else "：地月同框"))
    ax4.set_xlabel("X[km]"); ax4.set_ylabel("Y[km]")

    def update(k):
        # 3D 数据一律用 ndarray 传入：新版 matplotlib 的 set_3d_properties 内部
        # 会读取 x 的 .shape，传 list 会抛 AttributeError。
        def s3(artist, x, y, z):
            artist.set_data(np.array([x]), np.array([y]))
            artist.set_3d_properties(np.array([z]))
        p = dev[:k+1]
        t1l.set_data(p[:,0],p[:,1]); t1l.set_3d_properties(p[:,2])
        s3(d1, dev[k,0], dev[k,1], dev[k,2])
        s3(e1, earth_x[k], 0, 0)
        s3(m1, moon_x[k], 0, 0)
        s3(l2p1, l2_x[k], 0, 0)
        t2l.set_data(p[:,0],p[:,2]); d2.set_data([dev[k,0]],[dev[k,2]])
        e2.set_data([earth_x[k]],[0]); m2.set_data([moon_x[k]],[0])
        l2p2.set_data([l2_x[k]],[0])
        t3l.set_data(p[:,ia],p[:,ib]); d3.set_data([dev[k,ia]],[dev[k,ib]])
        m3.set_data([moon_x[k]],[0])
        # ax4 全局俯视：地球/月球/L2 随 d 呼吸
        e4.set_data([-(1-GAMMA)*ds[k]],[0]); m4.set_data([GAMMA*ds[k]],[0])
        l2p4.set_data([L2_X_FACTOR*ds[k]],[0])
        t4l.set_data(p[:,0],p[:,1]); d4.set_data([dev[k,0]],[dev[k,1]])
        extra = [e4,m4,l2p4,t4l,d4]
        # L4/L5 呼吸点：仅对应 artist 存在时（L4/L5/L3 族）才算并更新
        if is_l45l3:
            l4k, l5k = l45_points(eph, times[k], "l1xyz")
            if l4p1 is not None:
                s3(l4p1, l4k[0], l4k[1], l4k[2])
                s3(l5p1, l5k[0], l5k[1], l5k[2])
                extra += [l4p1, l5p1]
            if l4p3 is not None:
                # 放大面板为 t_arr 静态轨道圈快照：标记固定在 t_arr 历元，与圈一致。
                l4p3.set_data([l4_0[ia]],[l4_0[ib]]); l5p3.set_data([l5_0[ia]],[l5_0[ib]])
                extra += [l4p3, l5p3]
            if l4p4 is not None:
                l4p4.set_data([l4k[0]],[l4k[1]]); l5p4.set_data([l5k[0]],[l5k[1]])
                extra += [l4p4, l5p4]
            txt.set_text("t=%.2f天 (%s)\nd=%.0fkm 月球x=%.0fkm\nL4=(%.0f,%.0f) L5=(%.0f,%.0f)" %
                         ((times[k]-t_dep).total_seconds()/86400,
                          "转移" if k<n1 else "注入后真实", ds[k], moon_x[k],
                          l4k[0], l4k[1], l5k[0], l5k[1]))
        else:
            txt.set_text("t=%.2f天 (%s)\nd=%.0fkm 月球x=%.0fkm" %
                         ((times[k]-t_dep).total_seconds()/86400,
                          "转移" if k<n1 else "注入后真实", ds[k], moon_x[k]))
        ax1.view_init(20, -62+16*k/max(frames-1,1))
        return tuple([t1l,d1,e1,m1,l2p1,t2l,d2,e2,m2,l2p2,t3l,d3,m3]+extra)

    ani = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)
    out = out or os.path.join(HERE, "%s_anim.gif" % TARGET.get("kind", "baseline"))
    ani.save(out, writer=PillowWriter(fps=max(1, int(1000/interval))), dpi=85)
    print("已写动图:", out)
    # MP4 转码默认关闭（仅输出 GIF）；需要时取消下面注释：
    # try:
    #     subprocess.run(["ffmpeg","-y","-loglevel","error","-i",out,
    #                     "-pix_fmt","yuv420p",out.replace(".gif",".mp4")],
    #                    check=True, timeout=300)
    #     print("已写 MP4:", out.replace(".gif",".mp4"))
    # except Exception:
    #     pass
    return out


# =========================================================================== #
# 9. 主流程
# =========================================================================== #
def main(argv=None):
    ap = argparse.ArgumentParser(description="文昌→NRHO/HALO 基准版（单脚本一条龙）")
    ap.add_argument("--start", default="2028-09-01")
    ap.add_argument("--days", type=int, default=45)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--phases", type=int, default=24)
    ap.add_argument("--top", type=int, default=10, help="修正前 N 个粗筛窗口")
    ap.add_argument("--tol-km", type=float, default=50.0)
    ap.add_argument("--coarse", default=os.path.join(HERE, "launch_windows.csv"))
    ap.add_argument("--refined", default=os.path.join(HERE, "refined_windows.csv"))
    ap.add_argument("--rescan", action="store_true", help="强制重算粗筛")
    ap.add_argument("--refine", action="store_true", help="强制重算真实修正")
    ap.add_argument("--frame", default="l1xyz", choices=["l1xyz", "icrf"])
    ap.add_argument("--no-plot", action="store_true", help="不画图不画动图")
    ap.add_argument("--no-anim", action="store_true", help="不画动图")
    ap.add_argument("--anim-laps", type=float, default=1.0)
    ap.add_argument("--orbit", default="nrho", choices=sorted(k.lower() for k in JPL_IC),
                    help="目标轨道（初值均取自 JPL Three-Body Periodic Orbits 目录）："
                         "共 %d 种，含 nrho/l1halo/l2halo/dro/Lyapunov/Axial/Vertical/"
                         "L4L5豆型(longp,short)/Butterfly/Dragonfly/LPO/DPO/共振/L3halo"
                         % len(JPL_IC))
    a = ap.parse_args(argv)

    eph = Ephemeris(BSP)
    # ---- 目标轨道选择：一律走 JPL 初值表，不做脚本内 shooting ----
    key = a.orbit
    if key not in JPL_IC:   # 大小写无关匹配（如 longpl4 → longpL4）
        _low = {k.lower(): k for k in JPL_IC}
        key = _low.get(key.lower(), a.orbit)
    cfg = JPL_IC[key]
    Y, period_days, label = make_orbit(key)
    TARGET.update(kind=key, label=label, plane=cfg.get("plane", "xz"),
                  laps=cfg["laps"], lap=cfg["lap"],
                  period_days=period_days, jpl=True)
    tag = key
    if a.coarse == os.path.join(HERE, "launch_windows.csv"):
        a.coarse = os.path.join(HERE, "%s_launch_windows.csv" % tag)
    if a.refined == os.path.join(HERE, "refined_windows.csv"):
        a.refined = os.path.join(HERE, "%s_refined_windows.csv" % tag)

    print("="*70)
    print("文昌 → %s 基准版 | γ=%.6f | 单圈 %.3f天 | L1xyz x: 地球 %.0fkm 月球 %.0fkm"
          % (TARGET["label"], GAMMA, TARGET["period_days"],
             -(1-GAMMA)*384400, GAMMA*384400))
    print("="*70)

    # 粗筛（CSV 头带参数指纹：换 --start/--days/--step/--phases 或改 DEP_DELTAS 自动重算）
    coarse_expect = coarse_params_key(tag, a.start, a.days, a.step, a.phases)
    wins = None
    if not a.rescan and os.path.exists(a.coarse):
        wins, prm = read_coarse(a.coarse, expect=coarse_expect)
        if wins is None:
            print("[缓存失效] %s\n  头部指纹: %s\n  本次参数: %s\n  → 重算粗筛"
                  % (a.coarse, _fmt_params(prm) or "(无)", _fmt_params(coarse_expect)))
    if wins is None:
        wins = coarse_scan(eph, Y, a.start, a.days, a.step, a.phases)
        if not wins:
            print("无可行窗口，请调整历元范围。")
            return
        write_coarse(a.coarse, wins, coarse_expect)
        print("已写粗筛:", a.coarse)
    else:
        print("复用粗筛 %d 行: %s" % (len(wins), a.coarse))

    # 真实修正（指纹含粗筛 md5：粗筛重算后修正自动失效；--refine 强制重算）
    refined_expect = refined_params_key(tag, a.top, a.tol_km, file_md5(a.coarse))
    refined = None
    if not a.refine and os.path.exists(a.refined):
        refined, prm = read_refined(a.refined, expect=refined_expect)
        if refined is None:
            print("[缓存失效] %s\n  头部指纹: %s\n  本次参数: %s\n  → 重算修正"
                  % (a.refined, _fmt_params(prm) or "(无)", _fmt_params(refined_expect)))
    if refined is None:
        results = []
        rows = wins[:a.top]
        for i, row in enumerate(rows):
            if "t_arr" in row:                       # 刚扫出的 dict 行
                t_arr, tau, tof_d = row["t_arr"], row["tau"], row["tof_d"]
                ddelta = row["dep_delta"]
            else:                                    # 回读的 CSV 行
                t_arr = parse_time(row["arr_utc"]); tau = float(row["tau"])
                tof_d = float(row["tof_days"])
                ddelta = float(row.get("dep_delta_deg", 180.0))
            d = refine(eph, Y, t_arr, tau, tof_d, dep_delta=ddelta, tol_km=a.tol_km)
            results.append(d)
            print("  [%2d] %s τ=%.3f Δθ=%.0f° dv1=%.3f dv2=%.3f err=%.1fkm inc=%.1f az=%.1f %s" %
                  (i, "OK " if d["ok"] else "BAD", tau, d["dep_delta"], d["dv1"], d["dv2"],
                   d["err"], d["inc"], d["az"], d["reason"]))
        write_refined(a.refined, results, refined_expect)
        print("已写修正:", a.refined)
        refined, _ = read_refined(a.refined)   # 统一回读 CSV，保证绘图字段口径一致
    else:
        print("复用修正 %d 行: %s" % (len(refined), a.refined))

    best, fallback = best_row(refined)
    if fallback:
        print("\n[警告] 修正结果中无可行窗口（全部 BAD）！")
        print("  ΔV 最小候选仅供诊断：%s → %s  τ=%s  reason=%s"
              % (best["dep_utc"], best["arr_utc"], best["tau"], best.get("reason", "")))
        print("  建议：调整 --start/--days 扫描范围，或放宽 --tol-km 后用 --refine --rescan 重算。")
        print("  （不输出可导入 GMAT 的状态——BAD 候选不可直接使用。）")
        return
    print("\n最优可行窗口: 出发 %s / 到达 %s  τ=%s" %
          (best["dep_utc"], best["arr_utc"], best["tau"]))
    print("  ΔV1=%s ΔV2=%s 合计=%s km/s  残差=%s km  倾角=%s° 射向=%s°" %
          (best["dv1_kms"], best["dv2_kms"], best["dv_total_kms"],
           best["err_km"], best["inc_deg"], best["az_deg"]))
    print("  出发 标准MJD=%s UTCModJulian=%s | 到达 标准MJD=%s UTCModJulian=%s" %
          (best["dep_std_mjd"], best["dep_gmat_mjd"],
           best["arr_std_mjd"], best["arr_gmat_mjd"]))
    if best.get("liftoff_utc"):
        am, cm = phase_times(best)
        print("  文昌: 起飞 %s → 上升段 %.1f°/%.1fmin(入轨纬度 %.1f°) → LEO滑行 %.1f°/%.1fmin(≤%.0f°) → ΔV1点火 %s"
              % (best["liftoff_utc"], float(best["ascent_ground_deg"]), am,
                 float(best["lat_inj_deg"]), float(best["coast_deg"]), cm,
                 COAST_MAX_DEG, best["burn_utc"]))

    # ---- 可导入 GMAT 的地心 ICRF 状态（控制台打印，唯一保留的数值输出）----
    arr_r = _vec(best, "arr", "_km")
    arr_v = np.array([float(best["arr_v%s_kms" % c]) for c in "xyz"])
    dep_r = _vec(best, "dep", "_km")
    dep_v = _vec(best, "vdep", "_kms")
    v_arr = np.array([float(best["varr_%s_kms" % c]) for c in "xyz"])
    dv2_vec = arr_v - v_arr          # ΔV2 矢量 = 目标轨道速度 − 转移末速度
    print("\n" + "-"*70)
    print("可导入 GMAT 的状态（地心 ICRF, J2000；位置 km, 速度 km/s）")
    # 先打印 ΔV1 点火（出发），再打印注入点（到达）
    print("  ΔV1 点火 (出发) 历元 (UTC Gregorian) %s (标准MJD %s / UTCModJulian %s)"
          % (best["dep_utc"], best["dep_std_mjd"], best["dep_gmat_mjd"]))
    print("    X = % .6f  Y = % .6f  Z = % .6f  km" % tuple(dep_r))
    print("    VX= % .9f VY= % .9f VZ= % .9f km/s" % tuple(dep_v))
    print("  注入点历元 (UTC Gregorian) %s (标准MJD %s / UTCModJulian %s)"
          % (best["arr_utc"], best["arr_std_mjd"], best["arr_gmat_mjd"]))
    print("    X = % .6f  Y = % .6f  Z = % .6f  km" % tuple(arr_r))
    print("    VX= % .9f VY= % .9f VZ= % .9f km/s" % tuple(arr_v))
    print("    ΔV2 三个分量 (目标速度−转移末速度): DX= % .9f DY= % .9f DZ= % .9f km/s (模=%s km/s)"
          % (dv2_vec[0], dv2_vec[1], dv2_vec[2], best["dv2_kms"]))
    print("-"*70)

    if a.no_plot:
        print("\n--no-plot：跳过绘图与动图。")
        return
    # 静图 PNG 默认关闭（仅输出控制台状态 + GIF 动图）；需要时取消下面注释：
    # plot_scene(eph, Y, best, frame=a.frame)
    if not a.no_anim:
        try:
            animate_scene(eph, Y, best, laps=a.anim_laps)
        except Exception as exc:
            # 绘图是可选环节：任何异常都只提示，不影响已输出的数值结果。
            print("\n[跳过动图] 绘图环境异常：%s: %s" % (type(exc).__name__, exc))


if __name__ == "__main__":
    main()
