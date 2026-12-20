"""lattice.py — 스펙트럼 격자(lattice) 기반 AI 생성 음원 탐지기 (2단계)

원리
  신경망 오디오 디코더는 업샘플링(transposed conv, zero-insertion) 과정에서
  특정 층의 입력 레이트 D의 정수배 위치(k·D Hz)에 미세한 스펙트럼 라인을 남긴다.
  이 라인은 곡 내용과 무관하게 곡 전체에 걸쳐 일정하게 존재한다.
  배속/피치 변경 시 격자 전체가 같은 비율로 이동하므로 로그 주파수 축에서
  평행이동(=배속 계수)으로 다룰 수 있다.

파이프라인
  1단계  카탈로그 검정 : 이미 아는 생성기 격자(Suno 200Hz)를 배속 ±10% 범위에서 탐색.
         곡을 NSEG 구간으로 나눠 구간별 z를 구하고 "곡 전체 일관성"으로 판정.
  2단계  미지 격자 스캔: 1단계에서 걸리지 않으면 간격 D를 100~6000Hz 전 범위로 스캔,
         Poisson + Bonferroni 보정 유의성으로 판정 (새 생성기 탐지용).
  공통   드론 검사     : 저역(300~3000Hz) 격자 점이 꽉 차 있으면 음악적 드론 가능성 → 수동검토.

구조 (대시보드용)
  measure(path, params) -> stats   오디오를 분석해 판정에 필요한 통계를 모두 계산 (무거움, 수 초~수십 초)
  decide(stats, params) -> verdict 캐시된 stats만으로 판정 (가벼움, 즉시)
  → "판정 파라미터"만 바꿀 때는 measure 결과(JSON)를 캐시해 두고 decide만 다시 호출하면 된다.
  → "분석 파라미터"를 바꾸면 measure부터 다시 돌려야 한다.

CLI
  python3 lattice.py 파일1 [파일2 ...]
  python3 lattice.py --set SEG_Q25=1.5 --set STRONG_MED=3.0 파일들   # 파라미터 덮어쓰기
  python3 lattice.py --json 파일들                                    # stats + verdict JSON 출력
  python3 lattice.py --decide-only cache.json --set SEG_Q25=1.5       # 캐시로 재판정만

검증 이력
  2026-12-18  라벨 30건(실제 AI 12: Suno 원본·변형·마스터링 희석, 사람 9, 합성 주입 8, 합성 드론 2)
"""
import sys, json, argparse, subprocess
import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import poisson

# =============================================================================
# 파라미터
#   [분석] = measure() 결과를 바꾼다 → 값 변경 시 오디오 재분석 필요
#   [판정] = decide()에서만 쓰인다   → 캐시된 stats로 즉시 재판정 가능 (대시보드 슬라이더 대상)
# 각 항목: 의미 / 현재값 근거 / 올리면·내리면 어떻게 되는지
# =============================================================================
DEFAULT_PARAMS = {
    # ---------------------------------------------------------------- 스펙트럼 분석 [분석]
    # FFT 길이. 44.1/48kHz에서 칸 폭 약 2.7~2.9Hz. 격자 라인이 1~2칸 폭이라 이 해상도가 필요.
    #   ↑ 해상도↑·시간 해상도↓·메모리↑ / ↓ 라인이 이웃 칸과 섞여 검출력↓
    "NFFT": 16384,
    # 프레임 이동 간격(샘플). NFFT의 절반(50% 중첩). 줄이면 프레임 수↑ → 계산량↑, 통계 안정성 약간↑
    "HOP": 8192,
    # 프레임 에너지 하위 몇 %를 버릴지. 무음·페이드 구간은 잔차가 불안정해서 제외.
    #   ↑ 조용한 곡에서 남는 프레임이 줄어듦 / ↓ 무음 구간 잡음이 섞임
    "QUIET_PCT": 30,
    # 스펙트럼 포락선(배경) 추정용 주파수 방향 median filter 폭(칸). 41칸 ≈ 115Hz.
    # 잔차 = 로그 스펙트럼 − 포락선. 좁은 라인만 남기는 역할.
    #   ↑ 넓은 피크까지 라인으로 잡음(악기 배음 혼입↑) / ↓ 라인 자체가 포락선에 흡수됨
    "ENV_BINS": 41,
    # 곡을 몇 구간으로 나눌지. 구간 일관성 판정의 단위.
    #   ↑ 구간당 프레임↓ → 구간 z가 출렁임 / ↓ 일관성 판정이 거칠어짐
    #   ※ 바꾸면 SEG_MIN(구간 수 기준)도 같은 비율로 조정할 것
    "NSEG": 8,
    # 격자 검사 하한 주파수(Hz). 이 아래는 음악의 배음·조성이 지배해 격자 신호가 묻힘.
    #   ↓ 조성 라인(으뜸음·딸림음 배음)이 격자로 오인될 위험↑
    "F_LO": 3000.0,
    # 대역폭(코덱 저역통과) 추정: 4kHz부터 250Hz 대역 평균이 1~4kHz 기준보다 이 값(dB) 이상
    # 떨어지는 첫 지점을 상한으로 잡는다. 그 위의 코덱 찌꺼기 라인(MP3 48kHz의 187.5Hz 구조 등)을 배제.
    #   ↑ 찌꺼기 영역까지 포함 → 오탐·오검출 위험 (50dB에서 실제로 발생) / ↓ 유효 고역을 잘라 검출력↓
    "BW_DROP_DB": 40.0,

    # ---------------------------------------------------------------- 1단계 카탈로그 [분석]
    # 이미 아는 생성기 격자: {이름: 기본 간격 Hz}. 새 생성기 프로파일을 측정하면 여기에 추가.
    #   ※ 간격이 다른 격자의 정수배 관계면(예: 600 = 3×200) 생성기 구분이 안 되고 먼저 걸린 쪽으로 표기됨
    "CATALOG": {"Suno (2026-11~12 samples)": 200.0},
    # 배속 탐색 범위. ±10%를 넘는 변경은 청감상 바로 드러나므로 실익이 적음.
    #   넓히면 탐색이 많아져 우연히 맞는 격자가 늘고(오탐↑) 계산량↑
    "SPEED_MIN": 0.90,
    "SPEED_MAX": 1.10,

    # ---------------------------------------------------------------- 1단계 판정 [판정]
    # 구간 z가 이 값 이상이면 "격자가 보이는 구간"으로 센다.
    "SEG_Z": 2.0,
    # 규칙 ①: 격자가 보이는 구간 수가 이 값 이상이면 의심. (NSEG=8 기준)
    #   근거: 사람 음원 9건 최대 4/8, 실제 AI 12건 최소 7/8
    #   ↓ 민감도↑ (5로 내려도 30건 내 오탐 없음, 단 사람 최대 4와 1구간 차)
    "SEG_MIN": 6,
    # 규칙 ②: 구간 z의 하위 25%값이 이 값 이상이면 의심. 규칙 ①과 OR로 결합.
    #   계단식인 ①보다 연속적이라, 희석된 AI에서 구간 한두 개가 떨어져도 버팀.
    #   근거: 사람 9건 최대 1.05(trusted), 마스터링 희석 AI 2.48·2.77, Suno 원본·변형 최소 3.68
    #   1.5로 내리면 민감도↑ (30건 내 오탐 없음, 사람 최대와 0.45 차). 해명 요청 운영이면 검토 가치 있음
    "SEG_Q25": 2.0,
    # 강한/약한 의심 경계: 구간 z 중앙값. 근거: 희석 AI 2.95~3.30(약한), Suno 원본·변형 ≥3.8(강한)
    "STRONG_MED": 3.5,
    # 추정 배속이 탐색 범위 끝에서 이 값 이내면 생성기 특정 안 함.
    # 다른 간격의 격자(예: 220Hz 드론)를 범위 끝까지 늘려 억지로 맞춘 경우가 여기 걸림.
    "SPEED_EDGE": 0.005,

    # ---------------------------------------------------------------- 2단계 미지 격자 [분석]
    # 지속 라인 기준: 포락선보다 LINE_DB 이상 솟고, 전체 구간 중 MIN_SEG_FRAC 이상에서 유지되는 칸.
    #   LINE_DB↓ / MIN_SEG_FRAC↓ → 약한 라인까지 포함(희석 신호 포착↑, 잡음 라인↑ → 우연 기대치도↑)
    #   근거: 3.0dB·75%에서는 Kitchen Jamboree를 놓침 → 2.0dB·62.5%로 완화
    "LINE_DB": 2.0,
    "MIN_SEG_FRAC": 0.625,
    # 간격 스캔 범위(Hz). 하한 아래는 격자 점이 너무 촘촘해 우연 일치가 급증.
    "D_MIN": 100.0,
    "D_MAX": 6000.0,
    # 라인 위치 허용 오차(FFT 칸 수). 1.5칸 ≈ ±4Hz
    "TOL_BINS": 1.5,

    # ---------------------------------------------------------------- 2단계 판정 [판정]
    # 미지 격자 의심 기준: −log10(Bonferroni 보정 p). 2.0 = p<0.01
    #   근거: 사람 음원 9건 최대 0.0, 합성 주입 검출 사례 10.4~31.2
    "SCORE_FLAG": 2.0,
    # 최소 매칭 라인 수. 격자 점이 이보다 적은 간격은 판정 대상에서 제외. [판정]처럼 보이지만
    # scan()에서 최적 간격 선택에도 쓰이므로 [분석]
    "MIN_MATCH": 5,

    # ---------------------------------------------------------------- 드론 검사
    # 저역 격자 커버리지 계산 대역(Hz) [분석]
    "DRONE_BAND": (300.0, 3000.0),
    # 저역 격자 점 중 라인이 있는 비율이 이 값 이상이면 드론 가능성 → 수동검토 [판정]
    #   근거: 합성 드론 1.00, Suno 원본 0.21~0.69, 희석 AI 0.07~0.15
    "DRONE_COV": 0.9,
    # 저역 격자 점이 이보다 적으면(간격이 넓어서) 드론 검사를 하지 않음 [판정]
    "DRONE_MIN_PTS": 8,
}

# 판정 파라미터 목록 (대시보드에서 캐시 재판정으로 바로 바꿀 수 있는 것들)
DECISION_KEYS = {"SEG_Z", "SEG_MIN", "SEG_Q25", "STRONG_MED", "SPEED_EDGE",
                 "SCORE_FLAG", "DRONE_COV", "DRONE_MIN_PTS"}


def make_params(**overrides):
    """기본값에 덮어쓰기. 오타로 없는 키를 넘기면 바로 에러를 내서 조용히 무시되는 일을 막는다."""
    unknown = set(overrides) - set(DEFAULT_PARAMS)
    if unknown:
        raise KeyError(f"알 수 없는 파라미터: {sorted(unknown)}")
    P = dict(DEFAULT_PARAMS)
    P.update(overrides)
    return P


# =============================================================================
# 오디오 → 잔차 스펙트럼
# =============================================================================
def load(path):
    """ffmpeg로 모노 float32 디코딩. 포맷(MP3/AAC/Opus/FLAC…) 무관."""
    sr = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                      "stream=sample_rate", "-of", "csv=p=0", path]).decode().split()[0])
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1", "-f", "f32le", "-"])
    return np.frombuffer(raw, np.float32), sr


def bandwidth(f, S_mean, P):
    """코덱 저역통과 지점 추정. 칸 단위 최댓값을 쓰지 않는 이유: 차단 대역 위의 희소한 찌꺼기 라인이
    대역폭을 부풀려 격자로 오인되기 때문 (BW_DROP_DB 주석 참고)."""
    ref = 10 * np.log10(np.median(S_mean[(f > 1000) & (f < 4000)]) + 1e-20)
    edge = 4000.0
    for b in np.arange(4000.0, f[-1] - 250, 250.0):
        lvl = 10 * np.log10(S_mean[(f >= b) & (f < b + 250)].mean() + 1e-20)
        if lvl < ref - P["BW_DROP_DB"]:
            break
        edge = b + 250
    return float(edge)


def spectra(x, sr, P):
    """프레임별 잔차 R(프레임×칸), 주파수축 f, 대역폭 bw.
    잔차 = 로그 파워 − 주파수 방향 median(포락선). 좁은 라인만 양수로 남는다."""
    n = (len(x) - P["NFFT"]) // P["HOP"]
    w = np.hanning(P["NFFT"]).astype(np.float32)
    S = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, P["NFFT"])[::P["HOP"]][:n] * w, axis=1)) ** 2
    e = S.sum(1)
    S = S[e > np.percentile(e, P["QUIET_PCT"])]
    Lg = 10 * np.log10(S + 1e-12)
    R = Lg - median_filter(Lg, size=(1, P["ENV_BINS"]), mode="nearest")
    f = np.fft.rfftfreq(P["NFFT"], 1 / sr)
    return f, R, bandwidth(f, S.mean(0), P)


def segment_medians(R, P):
    """구간별(NSEG) 시간 중앙값 잔차. 곡 전체에 걸친 일관성 판단의 재료."""
    return np.stack([np.median(R[s], 0) for s in np.array_split(np.arange(len(R)), P["NSEG"])])


# =============================================================================
# 1단계: 카탈로그 격자 검정
# =============================================================================
def catalog_test(f, med, M, bw, base, P):
    """기지 간격 base의 격자를 배속 범위에서 탐색해 관측값과 곡 내부 귀무분포를 비교.
    귀무분포: 같은 격자를 10~(base−10)Hz 평행이동한 위치들. 각 이동 격자에도 '똑같이'
    배속 탐색을 적용해 선택 편향을 없앤다 (관측만 최적화하면 사람 곡 z가 부풀었음)."""
    df = f[1]; lo, hi = P["F_LO"], bw - 300.0
    speeds = np.arange(P["SPEED_MIN"], P["SPEED_MAX"], 0.75 * df / hi)   # 고역 끝에서 반 칸 이하로 움직이는 간격
    pmax = lambda A, idx: np.maximum(A[..., idx], np.maximum(A[..., idx - 1], A[..., idx + 1]))  # ±1칸 허용

    def idx_for(s, o):
        D = base * s
        ks = np.arange(np.ceil((lo - o) / D), np.floor((hi - o) / D) + 1)
        return np.round((ks * D + o) / df).astype(int)

    def searched(o):
        vals = [pmax(med, idx_for(s, o)).mean() for s in speeds]
        j = int(np.argmax(vals))
        return vals[j], speeds[j], pmax(M, idx_for(speeds[j], o)).mean(1)

    obs, s_best, seg_obs = searched(0.0)
    nulls = [searched(o) for o in np.arange(10.0, base - 10.0, df / 2)]
    null = np.array([v for v, _, _ in nulls])
    seg_null = np.stack([sv for _, _, sv in nulls])
    seg_z = (seg_obs - seg_null.mean(0)) / seg_null.std(0)
    return dict(base=base, speed=float(s_best), z=float((obs - null.mean()) / null.std()),
                seg_z=[round(float(v), 2) for v in seg_z])


# =============================================================================
# 2단계: 미지 격자 스캔
# =============================================================================
def persistent_lines(f, R, bw, P, f_lo=None):
    """곡 전체에 지속되는 좁은 스펙트럼 라인의 주파수 목록 (포물선 보간으로 칸 이하 정밀도)."""
    f_lo = P["F_LO"] if f_lo is None else f_lo
    hi = bw - 300.0
    M = segment_medians(R, P)
    Mmax = np.maximum(M, np.maximum(np.roll(M, 1, 1), np.roll(M, -1, 1)))
    seg_frac = (Mmax > P["LINE_DB"]).mean(0)
    med = np.median(R, 0)
    cand = ((f > f_lo) & (f < hi) & (seg_frac >= P["MIN_SEG_FRAC"])
            & (med >= np.roll(med, 1)) & (med >= np.roll(med, -1)) & (med > 1.0))
    idx = np.where(cand)[0]
    a, b, c = med[idx - 1], med[idx], med[idx + 1]
    off = 0.5 * (a - c) / np.where(np.abs(a - 2 * b + c) < 1e-9, 1e-9, a - 2 * b + c)
    return dict(lines=(idx + np.clip(off, -0.5, 0.5)) * f[1], lo=f_lo, hi=hi, df=f[1])


def scan(info, P):
    """로그 주파수 축에서 간격 D를 연속 스캔. 각 D에서 격자에 맞는 라인 수 m을
    우연 기대치 λ = n·2tol/D 와 Poisson 비교, 독립 간격 수로 Bonferroni 보정."""
    fl, lo, hi, df = info["lines"], info["lo"], info["hi"], info["df"]
    n = len(fl); tol = P["TOL_BINS"] * df
    if n < P["MIN_MATCH"]:
        return dict(n_lines=n, best=None, score=0.0)
    step = 0.25 * tol / hi
    n_eff = (np.log(P["D_MAX"]) - np.log(P["D_MIN"])) / (2 * tol / hi)
    lf = np.log(fl); best = None
    for ld in np.arange(np.log(P["D_MIN"]), np.log(P["D_MAX"]), step):
        D = np.exp(ld)
        npts = int(hi // D) - int(np.ceil(lo / D)) + 1
        if npts < P["MIN_MATCH"]:
            continue
        k = np.round(np.exp(lf - ld))
        ok = (k >= 1) & (np.abs(fl - k * D) <= tol)
        m = int(len(np.unique(k[ok])))
        if m < P["MIN_MATCH"]:
            continue
        lam = n * min(1.0, 2 * tol / D)
        s = -np.log10(max(poisson.sf(m - 1, lam) * n_eff, 1e-300))
        if best is None or s > best["score"]:
            best = dict(D=round(float(D), 2), matched=m, lattice_pts=npts, chance=round(float(lam), 2), score=round(float(s), 2))
    return dict(n_lines=n, best=best, score=best["score"] if best else 0.0)


def lowband_coverage(f, R, bw, D, P):
    """DRONE_BAND 안의 격자 점 k·D 중 지속 라인이 있는 비율. 실제 드론은 기음·저차 배음이 강해
    이 대역을 채우고, 디코더 라인은 작아서 저역에서는 음악에 가려진다."""
    lo, hi = P["DRONE_BAND"]
    info = persistent_lines(f, R, bw, P, f_lo=150.0)
    pts = np.arange(np.ceil(lo / D), np.floor(hi / D) + 1) * D
    if len(pts) == 0:
        return None, 0
    cov = np.mean([np.any(np.abs(info["lines"] - q) <= P["TOL_BINS"] * info["df"]) for q in pts])
    return round(float(cov), 3), int(len(pts))


# =============================================================================
# measure: 판정에 필요한 통계를 모두 계산 (캐시 대상)
# =============================================================================
def measure(path, P=None):
    P = P or make_params()
    x, sr = load(path)
    f, R, bw = spectra(x, sr, P)
    med, M = np.median(R, 0), segment_medians(R, P)
    stats = dict(path=path, sr=sr, bw=round(bw), duration=round(len(x) / sr, 1),
                 analysis_params={k: v for k, v in P.items() if k not in DECISION_KEYS}, catalog=[])
    for name, base in P["CATALOG"].items():
        c = catalog_test(f, med, M, bw, base, P)
        c["name"] = name
        c["lowband_cov"], c["lowband_pts"] = lowband_coverage(f, R, bw, base * c["speed"], P)
        stats["catalog"].append(c)
    s = scan(persistent_lines(f, R, bw, P), P)
    if s["best"]:
        s["lowband_cov"], s["lowband_pts"] = lowband_coverage(f, R, bw, s["best"]["D"], P)
    stats["scan"] = s
    return stats


# =============================================================================
# decide: 캐시된 stats만으로 판정 (판정 파라미터만 사용 → 대시보드에서 즉시 재계산)
# =============================================================================
def decide(stats, P=None):
    """반환: grade(강한 의심 / 약한 의심 / 미지 격자 / 수동검토 / 통과), reason, 근거 수치."""
    P = P or make_params()

    def is_drone(cov, pts):
        return cov is not None and cov >= P["DRONE_COV"] and pts >= P["DRONE_MIN_PTS"]

    # ---- 1단계: 카탈로그
    for c in stats["catalog"]:
        z = np.array(c["seg_z"])
        n_seg = int((z >= P["SEG_Z"]).sum())
        q25 = float(np.percentile(z, 25))
        seg_med = float(np.median(z))
        rule1 = n_seg >= P["SEG_MIN"]
        rule2 = q25 >= P["SEG_Q25"]
        ev = dict(stage=1, catalog=c["name"], speed=round(c["speed"], 4), z=round(c["z"], 2),
                  n_seg=n_seg, nseg_total=len(z), seg_q25=round(q25, 2), seg_med=round(seg_med, 2),
                  rule_nseg=rule1, rule_q25=rule2, lowband_cov=c["lowband_cov"])
        if not (rule1 or rule2):
            continue
        if is_drone(c["lowband_cov"], c["lowband_pts"]):
            return dict(grade="수동검토", reason=f"격자 {c['base'] * c['speed']:.1f}Hz, 저역 {c['lowband_cov']:.0%} 충전 (음악적 드론 가능성)", **ev)
        if min(c["speed"] - P["SPEED_MIN"], P["SPEED_MAX"] - c["speed"]) < P["SPEED_EDGE"]:
            continue    # 배속이 탐색 범위 끝에 걸림 → 생성기 특정 불가, 2단계로 넘김
        grade = "강한 의심" if seg_med >= P["STRONG_MED"] else "약한 의심"
        hit = "+".join(k for k, v in (("구간수", rule1), ("하위25%", rule2)) if v)
        return dict(grade=grade, reason=f"[{c['name']}] 격자 일관 ({hit}), 배속 {c['speed']:.4f}", **ev)

    # ---- 2단계: 미지 격자
    s = stats["scan"]; b = s.get("best")
    ev = dict(stage=2, score=s["score"], D=b and b["D"], matched=b and b["matched"],
              lattice_pts=b and b["lattice_pts"], n_lines=s["n_lines"], lowband_cov=s.get("lowband_cov"))
    if b is None or s["score"] < P["SCORE_FLAG"]:
        return dict(grade="통과", reason="격자 없음 (판단 보류: 격자 부재가 사람 제작의 증명은 아님)", **ev)
    if is_drone(s.get("lowband_cov"), s.get("lowband_pts", 0)):
        return dict(grade="수동검토", reason=f"격자 {b['D']}Hz, 저역 {s['lowband_cov']:.0%} 충전 (음악적 드론 가능성)", **ev)
    return dict(grade="미지 격자", reason=f"D={b['D']}Hz, 점수 {s['score']}, {b['matched']}/{b['lattice_pts']} 라인", **ev)


def analyze(path, P=None):
    P = P or make_params()
    stats = measure(path, P)
    return stats, decide(stats, P)


# =============================================================================
# CLI
# =============================================================================
def _parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = json.loads(v) if v[:1] in "[{\"" else (int(v) if v.lstrip("-").isdigit() else float(v))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="스펙트럼 격자 기반 AI 생성 음원 탐지")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--set", action="append", help="파라미터 덮어쓰기 KEY=VALUE (여러 번 가능)")
    ap.add_argument("--json", action="store_true", help="stats + verdict를 JSON으로 출력")
    ap.add_argument("--decide-only", metavar="CACHE.json", help="measure 결과 캐시(JSON 리스트)로 재판정만 수행")
    a = ap.parse_args()
    P = make_params(**_parse_set(a.set))
    if a.decide_only:
        stale = [k for k in _parse_set(a.set) if k not in DECISION_KEYS]
        if stale:
            sys.exit(f"분석 파라미터 {stale}는 캐시 재판정으로 바꿀 수 없습니다. measure부터 다시 실행하세요.")
        for st in json.load(open(a.decide_only)):
            v = decide(st, P)
            print(f"{st['path'].split('/')[-1][:44]:44s} {v['grade']:6s} {v['reason']}")
        sys.exit()
    for path in a.files:
        st, v = analyze(path, P)
        if a.json:
            print(json.dumps(dict(stats=st, verdict=v), ensure_ascii=False))
        else:
            print(f"{path.split('/')[-1][:44]:44s} {v['grade']:6s} {v['reason']}", flush=True)
