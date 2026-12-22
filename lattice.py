"""lattice.py — C2PA 출처 선언 + 스펙트럼 격자(lattice) 기반 AI 생성 음원 탐지기

원리
  신경망 오디오 디코더는 업샘플링(transposed conv, zero-insertion) 과정에서
  특정 층의 입력 레이트 D의 정수배 위치(k·D Hz)에 미세한 스펙트럼 라인을 남긴다.
  이 라인은 곡 내용과 무관하게 곡 전체에 걸쳐 일정하게 존재한다.
  배속/피치 변경 시 격자 전체가 같은 비율로 이동하므로 로그 주파수 축에서
  평행이동(=배속 계수)으로 다룰 수 있다.

파이프라인
  0단계  C2PA 선언    : 파일 안의 AI 생성 선언을 읽어 우선 판정 (서명 검증은 하지 않음).
  1단계  카탈로그 검정 : 이미 아는 생성기 격자(Suno 200Hz)를 배속 ±10% 범위에서 탐색.
         곡을 NSEG 구간으로 나눠 구간별 z를 구하고 "곡 전체 일관성"으로 판정.
  2단계  미지 격자 스캔: 1단계에서 걸리지 않으면 간격 D를 100~6000Hz 전 범위로 스캔,
         Poisson + Bonferroni 보정 유의성으로 판정 (새 생성기 탐지용).
  1D     프레임 주기  : 위 단계가 모두 통과일 때, 고역 음량의 25Hz 코덱 주기를 검사 (최대 '약한 의심').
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
  2026-12-18  라벨 30건(실제 AI 11: Suno 원본·변형·마스터링 희석, 사람 9, 합성 주입 8, 합성 드론 2)
  2026-12-22  1B·1D 별도 실측: Lyria 6곡, 사람 17건 (상세는 SPEC.md 4.1.3, 6.2)
"""
import sys, json, argparse, subprocess, re, struct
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

    # ---------------------------------------------------------------- 1단계(B) iSTFT·디코더 아티팩트 (Liu & Liu, arXiv:2609.32050)
    # 1단계(A) 카탈로그 격자와 병렬(OR)로 동작해, 희소한 iSTFT(6k/10k/12k 등) 및 업샘플링(5512.5/11025 등) 피크를 탐지.
    # 후보 주파수 목록(Hz) [분석]
    "ARTIFACT_CANDIDATES": [
        3000.0, 4000.0, 5512.5, 6000.0, 8000.0, 8268.75, 9000.0,
        10000.0, 11025.0, 12000.0, 13781.25, 14000.0, 16000.0, 16537.5, 18000.0
    ],
    # 국소 배경 대역(Hz): 후보 빈 양옆 4~40Hz 중앙값 (논문 Section 3.1.2) [분석]
    "ART_BG_LO": 4.0,
    "ART_BG_HI": 40.0,
    # 주변 참조 중심 대역(Hz) 및 편측 개수: 후보 주변 8~40Hz 양옆 6개씩 (논문 Section 3.1.2) [분석]
    "ART_REF_LO": 8.0,
    "ART_REF_HI": 40.0,
    "ART_REF_PER_SIDE": 6,
    # 1단계(B) 병렬 탐지 사용 여부 및 판정 임계값 [판정]
    "USE_STAGE1B": True,
    # 후보 주파수별 구간 중앙값 초과 돌출도(ΔP, dB) 하한 [판정]
    "ART_EXCESS_DB": 3.0,
    # 개별 구간에서 아티팩트 검출로 세는 ΔP 기준(dB) [판정]
    "ART_SEG_DB": 2.0,
    # 후보 주파수가 일관 검출되었다고 인정할 최소 구간 수 (NSEG=8 기준) [판정]
    "ART_SEG_MIN": 6,
    # 규칙 ①: 일관 검출된 서로 다른 후보 주파수 최소 개수 [판정]
    "ART_MIN_PEAKS": 2,
    # 규칙 ②: 단독 후보 하나만으로도 의심 처리할지 [판정]. 기본 꺼짐.
    #   근거: 켜면 사람 17건 중 4건(Jeff Mills 5512.5Hz, 차이콥스키 발췌 3건 8000Hz)이 '강한 의심'으로 오탐.
    #   꺼져 있으면 단독 피크는 '통과' 사유에 참고로만 적는다.
    "ART_SINGLE_RULE": False,
    # 단독 강력 피크로 보는 기준(dB) [판정]. 규칙 ①을 충족한 곡에서는 '강한 의심' 승격 기준으로도 쓰인다
    "ART_SINGLE_STRONG_DB": 5.5,

    # ---------------------------------------------------------------- 1단계(D) 코덱 프레임 주기 (시간축)
    # 신경망 코덱의 토큰/프레임 레이트가 고역 음량 포락선에 남기는 주기 성분의 주파수(Hz) [분석]
    #   근거: 25Hz에서 Lyria 6곡 중 5곡 15.7~55.5배, 사람 17건(8건은 같은 앨범 발췌) 최대 5.5배
    #   판정은 25Hz만 사용. 50Hz는 사람 곡을 Opus로 인코딩해도 16~217배가 나와 참고로만 남긴다
    #   ※ 표본이 적은 탐색 단계 지표 → 다른 단계가 모두 '통과'일 때만 '약한 의심'으로 올린다
    "FR_FREQS": [25.0, 50.0],
    # 분석할 최대 길이(초, 곡 중앙). 길수록 주기 성분이 또렷해짐. 60초 미만은 검출력이 크게 떨어짐 [분석]
    "FR_MAX_SEC": 200.0,
    # 음량 변화량을 |변화량| 중앙값의 이 배수에서 자름 [분석]. 타격음이 약한 코덱 주기를 가리는 것을 막는다. 0이면 끔
    #   근거: 타악기가 강한 Lyria 곡(ai_3)의 50Hz가 5.4 → 11.9배. 1·2·4 모두 검출 결과 같음
    "FR_CLIP": 2.0,
    # 1단계(D) 사용 여부 [판정]
    "USE_STAGE1D": True,
    # 주변 배경 대비 배수 하한 [판정]. 임계값도 위 소표본에서 정한 잠정값
    "FR_MIN": 8.0,

    # ---------------------------------------------------------------- 0단계 C2PA [판정]
    # 파일 내 C2PA AI 생성 선언을 음향 판정보다 우선할지. False면 c2pa 정보만 남기고 음향 판정을 그대로 낸다.
    "USE_STAGE0": True,
}

# 판정 파라미터 목록 (대시보드에서 캐시 재판정으로 바로 바꿀 수 있는 것들)
DECISION_KEYS = {"SEG_Z", "SEG_MIN", "SEG_Q25", "STRONG_MED", "SPEED_EDGE",
                 "SCORE_FLAG", "DRONE_COV", "DRONE_MIN_PTS",
                 "USE_STAGE1B", "ART_EXCESS_DB", "ART_SEG_DB", "ART_SEG_MIN",
                 "ART_MIN_PEAKS", "ART_SINGLE_RULE", "ART_SINGLE_STRONG_DB",
                 "USE_STAGE1D", "FR_MIN", "USE_STAGE0"}


def make_params(**overrides):
    """기본값에 덮어쓰기. 오타로 없는 키를 넘기면 바로 에러를 내서 조용히 무시되는 일을 막는다."""
    unknown = set(overrides) - set(DEFAULT_PARAMS)
    if unknown:
        raise KeyError(f"알 수 없는 파라미터: {sorted(unknown)}")
    P = dict(DEFAULT_PARAMS)
    P.update(overrides)
    return P


# =============================================================================
# 0단계: C2PA 출처 선언 (dashboard.html의 inspectC2PA와 같은 규칙·키 이름)
#   ※ 구조와 선언값만 읽는다. 전자서명·인증서 체인 검증은 하지 않으므로 위조 선언을 걸러내지 못한다.
# =============================================================================
_AI_SOURCE_RE = re.compile(r"(trainedAlgorithmicMedia|compositeWithTrainedAlgorithmicMedia|algorithmicMedia|compositeSynthetic)", re.I)
_WATERMARK_RE = re.compile(r"(synthid|watermark|워터마크)", re.I)


def _cbor(b):
    """RFC 8949 CBOR 한 항목 디코딩 (C2PA assertion에 필요한 범위)."""
    pos = 0
    BREAK = object()

    def take(n):
        nonlocal pos
        if pos + n > len(b):
            raise ValueError("CBOR truncated")
        pos += n
        return b[pos - n:pos]

    def one():
        ib = take(1)[0]
        mt, ai = ib >> 5, ib & 0x1F
        if mt == 7:
            if ai == 31:
                return BREAK
            if ai in (25, 26, 27):
                return struct.unpack({25: ">e", 26: ">f", 27: ">d"}[ai], take(1 << (ai - 24)))[0]
            if ai == 24:
                take(1)
            return {20: False, 21: True}.get(ai)
        if ai < 24:
            n = ai
        elif ai <= 27:
            n = int.from_bytes(take(1 << (ai - 24)), "big")
        elif ai == 31 and mt in (2, 3, 4, 5):
            n = None                                    # 길이 미정
        else:
            raise ValueError("CBOR invalid length")
        if mt == 0:
            return n
        if mt == 1:
            return -1 - n
        if mt in (2, 3):
            if n is None:
                parts = list(items(None))
                return b"".join(parts) if mt == 2 else "".join(parts)
            raw = take(n)
            return raw if mt == 2 else raw.decode("utf-8", "replace")
        if mt == 4:
            return list(items(n))
        if mt == 5:
            kv = list(items(None if n is None else 2 * n))
            return {str(k): v for k, v in zip(kv[::2], kv[1::2])}
        return one()                                    # mt == 6: 태그 번호는 무시

    def items(n):
        i = 0
        while n is None or i < n:
            v = one()
            if v is BREAK:
                if n is None:
                    return
                raise ValueError("CBOR unexpected break")
            yield v
            i += 1

    return one()


def _jumbf_boxes(b, pos, end):
    out = []
    while pos + 8 <= end:
        size, typ, hdr = int.from_bytes(b[pos:pos + 4], "big"), b[pos + 4:pos + 8], 8
        if size == 1:
            size, hdr = int.from_bytes(b[pos + 8:pos + 16], "big"), 16
        elif size == 0:
            size = end - pos
        if size < hdr or pos + size > end:
            break
        out.append((typ, pos + hdr, pos + size))
        pos += size
    return out


def _x509_names(b, start, end):
    """서명 박스 안 DER에서 O(0A)/CN(03) 문자열만 추출."""
    out = []
    i = b.find(b"\x06\x03\x55\x04", start, end)
    while i != -1 and i + 8 < end:
        attr, tag, n, s = b[i + 4], b[i + 5], b[i + 6], i + 7
        if n == 0x81:
            n, s = b[i + 7], i + 8
        if attr in (0x03, 0x0A) and tag in (0x0C, 0x13, 0x14, 0x16) and 0 < n and b[i + 6] <= 0x81 and s + n <= end:
            v = b[s:s + n].decode("utf-8", "replace").strip()
            if v and len(v) <= 120 and (attr, v) not in out:
                out.append((attr, v))
        i = b.find(b"\x06\x03\x55\x04", i + 1, end)
    return [v for a, v in out if a == 0x0A] + [v for a, v in out if a == 0x03]


def inspect_c2pa(path):
    """파일 안의 C2PA 매니페스트에서 AI 생성 선언을 읽는다. 없거나 손상됐으면 present/isAiDeclared=False."""
    info = dict(present=False, isAiDeclared=False, aiSourceTypes=[], claimGenerator=None, provider=None,
                signers=[], actions=[], softBindings=[], watermarkMentioned=False)
    with open(path, "rb") as fp:
        b = fp.read()
    root, i = None, b.find(b"jumb")
    while i != -1:
        if i >= 4 and b[i + 8:i + 12] == b"jumd" and b[i + 12:i + 16] in (b"c2pa", b"c2ma"):
            size = int.from_bytes(b[i - 4:i], "big")
            if size >= 32 and i - 4 + size <= len(b):
                root = (i + 4, i - 4 + size)
                break
        i = b.find(b"jumb", i + 1)
    if root is None:
        return info
    info["present"] = True

    def visit(start, end):
        kids = _jumbf_boxes(b, start, end)
        if not kids or kids[0][0] != b"jumd" or kids[0][2] - kids[0][1] < 17:
            return
        ds, de = kids[0][1:]
        kind, label = b[ds:ds + 4], ""
        if b[ds + 16] & 2:
            label = b[ds + 17:de].split(b"\0", 1)[0].decode("utf-8", "replace")
        if kind == b"c2cs":
            info["signers"] += [n for n in _x509_names(b, start, end)
                                if n not in info["signers"] and not re.search(r"time.?stamp|tsa", n, re.I)]
        for typ, s, e in kids[1:]:
            if typ == b"jumb":
                visit(s, e)
                continue
            if typ != b"cbor":
                continue
            try:
                obj = _cbor(b[s:e])
            except (ValueError, TypeError, RecursionError, struct.error):
                continue
            if not isinstance(obj, dict):
                continue
            if kind == b"c2cl":
                cgi = obj.get("claim_generator_info")
                cgi = cgi[0] if isinstance(cgi, list) and cgi else cgi
                if isinstance(cgi, dict):
                    info["claimGenerator"] = f"{cgi.get('name') or ''} {cgi.get('version') or ''}".strip() or None
                elif isinstance(obj.get("claim_generator"), str):
                    info["claimGenerator"] = obj["claim_generator"]
                continue
            acts = obj.get("actions")
            for act in acts if isinstance(acts, list) else []:
                if not isinstance(act, dict):
                    continue
                dst, desc = act.get("digitalSourceType"), act.get("description")
                dst, desc = dst if isinstance(dst, str) else "", desc if isinstance(desc, str) else ""
                short = dst.split("/")[-1] or dst
                info["actions"].append(dict(action=str(act.get("action") or ""), description=desc, digitalSourceType=short))
                if _AI_SOURCE_RE.search(dst) and short not in info["aiSourceTypes"]:
                    info["aiSourceTypes"].append(short)
                info["watermarkMentioned"] |= bool(_WATERMARK_RE.search(desc))
            if "soft-binding" in label and isinstance(obj.get("alg"), str):
                info["softBindings"].append(obj["alg"])
            if isinstance(obj.get("providerName"), str):
                info["provider"] = obj["providerName"]
            if isinstance(obj.get("systemName"), str) and not info["claimGenerator"]:
                info["claimGenerator"] = f"{obj['systemName']} {obj.get('systemVersion') or ''}".strip()

    try:
        visit(*root)
    except RecursionError:      # 비정상적으로 깊은 중첩: 그때까지 읽은 내용만 사용
        pass
    info["isAiDeclared"] = bool(info["aiSourceTypes"])
    info["provider"] = info["provider"] or (info["signers"][0] if info["signers"] else None)
    return info


# =============================================================================
# 오디오 → 잔차 스펙트럼
# =============================================================================
def load(path, channels=1):
    """ffmpeg로 float32 디코딩. 포맷(MP3/AAC/Opus/FLAC…) 무관. channels=1이면 (N,), 2면 (N, 2)."""
    sr = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                      "stream=sample_rate", "-of", "csv=p=0", path]).decode().split()[0])
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-ac", str(channels), "-f", "f32le", "-"])
    x = np.frombuffer(raw, np.float32)
    return (x if channels == 1 else x.reshape(-1, channels)), sr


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
    """프레임별 잔차 R(프레임×칸), 로그 스펙트럼 Lg, 주파수축 f, 대역폭 bw.
    잔차 = 로그 파워 − 주파수 방향 median(포락선). 좁은 라인만 양수로 남는다."""
    n = (len(x) - P["NFFT"]) // P["HOP"]
    w = np.hanning(P["NFFT"]).astype(np.float32)
    S = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, P["NFFT"])[::P["HOP"]][:n] * w, axis=1)) ** 2
    e = S.sum(1)
    S = S[e > np.percentile(e, P["QUIET_PCT"])]
    Lg = 10 * np.log10(S + 1e-12)
    R = Lg - median_filter(Lg, size=(1, P["ENV_BINS"]), mode="nearest")
    f = np.fft.rfftfreq(P["NFFT"], 1 / sr)
    return f, R, Lg, bandwidth(f, S.mean(0), P)


# =============================================================================
# 1단계(B): iSTFT·업샘플링 디코더 아티팩트 검정 (Liu & Liu, arXiv:2609.32050)
# =============================================================================
def _lfcc_summary(x, sr, max_sec=30.0):
    """논문 Section 3.2: 20ms Hann / 10ms hop, 0~8kHz 70개 선형 필터뱅크 → 상위 40개 LFCC.
    정적/Δ/ΔΔ 사분위 범위(P90-P10)와 1~50Hz 시간 변조 8개 로그 대역 요약(진단용)."""
    use_x = x[:min(len(x), int(sr * max_sec))]
    win_len = max(64, int(round(0.020 * sr)))
    hop_len = max(32, int(round(0.010 * sr)))
    n_fft = 1 << (win_len - 1).bit_length()
    if len(use_x) < win_len + hop_len * 4:
        return None
    n_frames = (len(use_x) - win_len) // hop_len + 1
    w = np.hanning(win_len).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(use_x, win_len)[::hop_len][:n_frames] * w
    mag = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    f_max = min(8000.0, sr / 2.0)
    n_filt, n_ceps = 70, 40
    edges = np.linspace(0.0, f_max, n_filt + 2)
    fb = np.zeros((n_filt, len(freqs)), dtype=np.float32)
    for m in range(n_filt):
        lo, c, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (freqs - lo) / max(c - lo, 1e-9)
        dn = (hi - freqs) / max(hi - c, 1e-9)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    mel_e = np.log(mag @ fb.T + 1e-12)
    idx = np.arange(n_filt)
    k = np.arange(n_ceps)[:, None]
    dct_mat = np.cos(np.pi * (idx + 0.5) * k / n_filt).astype(np.float32)
    lfcc = mel_e @ dct_mat.T  # (T, 40)
    d1 = np.diff(lfcc, axis=0)
    d2 = np.diff(d1, axis=0)
    idr = lambda A: float(np.mean(np.percentile(A, 90, axis=0) - np.percentile(A, 10, axis=0)))
    # 1~50Hz 시간 변조 8개 로그 대역
    centered = lfcc - lfcc.mean(axis=0, keepdims=True)
    mod_fft = np.abs(np.fft.rfft(centered, axis=0))
    mod_f = np.fft.rfftfreq(centered.shape[0], d=hop_len / sr)
    bands = np.geomspace(1.0, min(50.0, (sr / hop_len) / 2.0 - 0.1), 9)
    mod_vals = []
    for b in range(8):
        sel = (mod_f >= bands[b]) & (mod_f < bands[b + 1])
        v = float(np.log1p(mod_fft[sel].mean())) if sel.any() else 0.0
        mod_vals.append(round(v, 3))
    return dict(
        frames=int(n_frames),
        idr_static=round(idr(lfcc), 3),
        idr_delta=round(idr(d1), 3),
        idr_delta2=round(idr(d2), 3),
        mod_bands=mod_vals,
    )


def decoder_artifact_test(x, sr, f, Lg, bw, P):
    """논문 Section 3.1.2: 평균 로그 스펙트럼의 국소 피크 돌출도 및 주변 참조 초과 돌출도(ΔP) 측정."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    df = float(f[1]); nbins = len(f)
    mean_lg = Lg.mean(axis=0)
    splits = np.array_split(np.arange(len(Lg)), P["NSEG"])
    seg_mean = np.stack([Lg[s].mean(axis=0) for s in splits])

    # 등록된 모든 후보 주파수 주변 ±3 FFT 빈은 배경·참조 계산에서 제외
    excl = np.zeros(nbins, dtype=bool)
    for fc in P["ARTIFACT_CANDIDATES"]:
        b = int(round(fc / df))
        excl[max(0, b - 3):min(nbins, b + 4)] = True

    d_lo = max(1, int(np.ceil(P["ART_BG_LO"] / df)))
    d_hi = max(d_lo + 1, int(np.floor(P["ART_BG_HI"] / df)))
    offsets = np.concatenate([np.arange(-d_hi, -d_lo + 1), np.arange(d_lo, d_hi + 1)])

    def local_prom(spec, center_bin):
        lo_b = max(0, center_bin - 1); hi_b = min(nbins, center_bin + 2)
        pk = float(np.max(spec[lo_b:hi_b]))
        idx = center_bin + offsets
        idx = idx[(idx >= 1) & (idx < nbins - 1)]
        idx = idx[~excl[idx]]
        if len(idx) < 4:
            return 0.0
        return pk - float(np.median(spec[idx]))

    def excess_prom(spec, fc):
        b = int(round(fc / df))
        prom = local_prom(spec, b)
        refs = []
        n_side = int(P["ART_REF_PER_SIDE"])
        r_lo, r_hi = P["ART_REF_LO"], P["ART_REF_HI"]
        for side in (-1.0, 1.0):
            for m in range(n_side):
                off_hz = r_lo + (r_hi - r_lo) * m / max(1, n_side - 1)
                rb = int(round((fc + side * off_hz) / df))
                if 2 <= rb < nbins - 2 and not excl[rb]:
                    refs.append(local_prom(spec, rb))
        ref_med = float(np.median(refs)) if refs else 0.0
        return prom, prom - ref_med

    hi_lim = bw - 300.0
    candidates = []
    for fc in P["ARTIFACT_CANDIDATES"]:
        if fc < P["F_LO"] or fc > hi_lim:
            continue
        prom, excess = excess_prom(mean_lg, fc)
        seg_ex = [round(float(excess_prom(seg_mean[g], fc)[1]), 2) for g in range(len(seg_mean))]
        candidates.append(dict(
            f=float(fc),
            prom=round(float(prom), 2),
            excess=round(float(excess), 2),
            seg_excess=seg_ex,
            seg_med=round(float(np.median(seg_ex)), 2),
            seg_q25=round(float(np.percentile(seg_ex, 25)), 2),
        ))

    # 광대역 국소 최솟값 배경 제거 잔차 요약 (Afchar et al. / 논문 Section 3.1.2)
    min_win = max(5, int(round(40.0 / df)) | 1)
    bg_min = uniform_filter1d(minimum_filter1d(mean_lg, size=min_win, mode="nearest"), size=min_win, mode="nearest")
    pos_res = np.maximum(0.0, mean_lg - bg_min)
    sel = (f >= P["F_LO"]) & (f <= hi_lim)
    if sel.any():
        vals = pos_res[sel]
        idxs = np.where(sel)[0]
        is_pk = (pos_res[idxs] >= np.roll(pos_res, 1)[idxs]) & (pos_res[idxs] >= np.roll(pos_res, -1)[idxs])
        pk_idx = idxs[is_pk]
        pk_idx = pk_idx[np.argsort(pos_res[pk_idx])[::-1][:8]]
        top_peaks = [dict(f=round(float(f[i]), 1), db=round(float(pos_res[i]), 2)) for i in pk_idx if pos_res[i] > 0.5]
        broadband = dict(
            max_db=round(float(vals.max()), 2),
            p99_db=round(float(np.percentile(vals, 99)), 2),
            top_peaks=top_peaks,
        )
    else:
        broadband = dict(max_db=0.0, p99_db=0.0, top_peaks=[])

    return dict(candidates=candidates, broadband=broadband, lfcc_summary=_lfcc_summary(x, sr))


# =============================================================================
# 1단계(D): 코덱 프레임 주기 (시간축). dashboard.html의 computeFrameRate와 같은 계산
# =============================================================================
FR_JUDGE_HZ = 25.0  # 판정에 쓰는 성분. 50Hz는 Opus 코덱(20ms 프레임)도 만들므로 참고만 한다
FR_NEAR = 0.06      # Hz. 25/50Hz 옆에 더 센 선이 있는지 보는 범위
FR_BANDS = [(2000, 4000), (4000, 6000), (6000, 8000), (8000, 10000), (10000, 12000), (12000, 15000)]


def frame_rate_test(xs, sr, P):
    """2kHz 이상 대역별 로그 음량 포락선의 스펙트럼에서 FR_FREQS 성분을 주변 배경 대비 배수로 측정.
    박자의 배음도 같은 주파수에 올 수 있으므로 두 가지를 표시해 판정에서 뺀다.
      off:  ±FR_NEAR 안에서 가장 센 선이 정확히 그 주파수에 있지 않음 (예: 124.9BPM 곡의 24.97Hz 박자선의 옆자락)
      grid: 일정 간격 d로 늘어선 선들의 일부"""
    N, H = 512, 128
    n = min(len(xs), int(P["FR_MAX_SEC"] * sr))
    off = (len(xs) - n) // 2
    T = (n - N) // H
    bands = [(int(np.ceil(a * N / sr)), int(np.floor(b * N / sr))) for a, b in FR_BANDS if b <= sr / 2]
    if T < 2048 or not bands:       # 약 6초 미만이거나 고역이 없는 음원
        return None
    w = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N))[:, None]
    view = np.lib.stride_tricks.sliding_window_view(xs[off:off + n], N, axis=0)[::H][:T]     # (T, ch, N)
    env = np.empty((len(bands), T))
    for s in range(0, T, 4096):
        pw = (np.abs(np.fft.rfft(view[s:s + 4096] * w[:, 0], axis=2)) ** 2).sum(1)
        for i, (a, b) in enumerate(bands):
            env[i, s:s + len(pw)] = np.log(pw[:, a:b + 1].sum(1) + 1e-10)
    M = 1 << (T - 1).bit_length()
    df = sr / H / M
    d = np.zeros((len(bands), T))
    d[:, 1:] = np.diff(env, axis=1)
    if P["FR_CLIP"] > 0:
        lim = P["FR_CLIP"] * np.sort(np.abs(d), axis=1)[:, T // 2, None]
        d = np.clip(d, -lim, lim)
    d[:, 1:] *= (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1, T) / T))
    pw = np.abs(np.fft.rfft(d, n=M, axis=1))[:, :M // 2] ** 2
    blk = int(1 / df + 0.5)         # 1Hz 블록 중앙값으로 정규화 → 배경이 평균 1
    for s in range(0, M // 2, blk):
        c = np.sort(pw[:, s:s + blk], axis=1)
        pw[:, s:s + blk] *= np.log(2) / (c[:, c.shape[1] // 2, None] + 1e-30)
    C = pw.mean(0)
    tol = max(0.008, df * 1.01)

    def at(f):
        a, z = int(np.floor((f - tol) / df + 0.5)), int(np.floor((f + tol) / df + 0.5))
        return float(C[max(a, 0):z + 1].max(initial=0.0))

    def tempo_grid(f, v):
        """f±d, f±2d 중 3곳 이상에도 선이 있으면 박자 배음으로 본다.
        좁은 간격(0.4~6Hz): 비슷한 세기(40% 이상)일 때만. 10%로 두면 디코더의 미세한 차이로 판정이 뒤집혔다.
        넓은 간격(6~12.6Hz, 8·16분음표): f가 그 정수배일 때 10% 이상. 없으면 125BPM 사람 곡이 오탐됐다."""
        def siblings(g, th):
            return sum(f + m * g > 0.3 and at(f + m * g) >= th for m in (-2, -1, 1, 2)) >= 3
        step = min(0.01, tol)
        for i in range(int(5.6 / step) + 1):
            if siblings(0.4 + i * step, max(5.0, 0.4 * v)):
                return round(0.4 + i * step, 2)
        n = 2
        while f / n > 6:
            if f / n <= 12.6 and siblings(f / n, max(5.0, 0.1 * v)):
                return round(f / n, 2)
            n += 1
        return 0.0

    peaks = []
    for f in P["FR_FREQS"]:
        v = at(f)
        a = int(np.floor((f - FR_NEAR) / df + 0.5))
        top = (a + int(np.argmax(C[a:int(np.floor((f + FR_NEAR) / df + 0.5)) + 1]))) * df
        peaks.append(dict(f=float(f), v=round(v, 2), grid=tempo_grid(top, v),
                          top=round(top, 3), off=bool(abs(top - f) > tol)))
    return dict(sec=round(n / sr, 1), peaks=peaks)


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
    f, R, Lg, bw = spectra(x, sr, P)
    med, M = np.median(R, 0), segment_medians(R, P)
    stats = dict(path=path, sr=sr, bw=round(bw), duration=round(len(x) / sr, 1),
                 analysis_params={k: v for k, v in P.items() if k not in DECISION_KEYS}, catalog=[])
    for name, base in P["CATALOG"].items():
        c = catalog_test(f, med, M, bw, base, P)
        c["name"] = name
        c["lowband_cov"], c["lowband_pts"] = lowband_coverage(f, R, bw, base * c["speed"], P)
        stats["catalog"].append(c)
    stats["artifacts"] = decoder_artifact_test(x, sr, f, Lg, bw, P)
    stats["frame_rate"] = frame_rate_test(load(path, 2)[0], sr, P)
    stats["c2pa"] = inspect_c2pa(path)
    s = scan(persistent_lines(f, R, bw, P), P)
    if s["best"]:
        s["lowband_cov"], s["lowband_pts"] = lowband_coverage(f, R, bw, s["best"]["D"], P)
    stats["scan"] = s
    return stats


# =============================================================================
# decide: 캐시된 stats만으로 판정 (판정 파라미터만 사용 → 대시보드에서 즉시 재계산)
#   1단계(A) 카탈로그 격자 || 1단계(B) iSTFT·디코더 아티팩트 병렬(OR) 결합
# =============================================================================
def decide(stats, P=None):
    """0단계 C2PA 선언이 있으면 'C2PA AI 확인'(음향 판정은 acoustic_*로 병기), 없으면 음향 판정."""
    P = P or make_params()
    v = decide_acoustic(stats, P)
    c = stats.get("c2pa")
    if not (P["USE_STAGE0"] and c and c.get("isAiDeclared")):
        return v
    gen = c.get("claimGenerator") or c.get("provider") or "C2PA 발급기관"
    wm = " · 워터마크 명시" if c.get("watermarkMentioned") else ""
    return dict(v, grade="C2PA AI 확인", stage=0,
                reason=f"[{gen}] C2PA AI 생성 선언 ({', '.join(c['aiSourceTypes'])}{wm}, 서명 미검증) · 음향 판정: {v['grade']}",
                acoustic_grade=v["grade"], acoustic_stage=v["stage"], acoustic_reason=v["reason"])


def frame_rate_hits(stats, P):
    """1단계(D) 기준을 넘고 박자 배음이 아닌 주기 성분 목록."""
    fr = stats.get("frame_rate")
    if not (P["USE_STAGE1D"] and fr):
        return []
    return [p for p in fr["peaks"] if p["f"] == FR_JUDGE_HZ and p["v"] >= P["FR_MIN"] and not p["grid"] and not p.get("off")]


def decide_acoustic(stats, P):
    """반환: grade(강한 의심 / 약한 의심 / 미지 격자 / 수동검토 / 통과), reason, 근거 수치."""

    def is_drone(cov, pts):
        return cov is not None and cov >= P["DRONE_COV"] and pts >= P["DRONE_MIN_PTS"]

    # ---- 1단계(A): 카탈로그 격자
    s1a_verdict = None
    s1a_drone = None
    for c in stats["catalog"]:
        z = np.array(c["seg_z"])
        n_seg = int((z >= P["SEG_Z"]).sum())
        q25 = float(np.percentile(z, 25))
        seg_med = float(np.median(z))
        rule1 = n_seg >= P["SEG_MIN"]
        rule2 = q25 >= P["SEG_Q25"]
        ev = dict(stage=1, substage="1A", catalog=c["name"], speed=round(c["speed"], 4), z=round(c["z"], 2),
                  n_seg=n_seg, nseg_total=len(z), seg_q25=round(q25, 2), seg_med=round(seg_med, 2),
                  rule_nseg=rule1, rule_q25=rule2, lowband_cov=c["lowband_cov"])
        if not (rule1 or rule2):
            continue
        if is_drone(c["lowband_cov"], c["lowband_pts"]):
            s1a_drone = dict(grade="수동검토", reason=f"격자 {c['base'] * c['speed']:.1f}Hz, 저역 {c['lowband_cov']:.0%} 충전 (음악적 드론 가능성)", **ev)
            break
        if min(c["speed"] - P["SPEED_MIN"], P["SPEED_MAX"] - c["speed"]) < P["SPEED_EDGE"]:
            continue    # 배속이 탐색 범위 끝에 걸림 → 생성기 특정 불가
        grade = "강한 의심" if seg_med >= P["STRONG_MED"] else "약한 의심"
        hit = "+".join(k for k, v in (("구간수", rule1), ("하위25%", rule2)) if v)
        s1a_verdict = dict(grade=grade, reason=f"[{c['name']}] 격자 일관 ({hit}), 배속 {c['speed']:.4f}", **ev)
        break

    if s1a_drone is not None:
        return s1a_drone

    # ---- 1단계(B): iSTFT·업샘플링 디코더 아티팩트 (병렬 OR)
    s1b_verdict = None
    single_note = ""
    art = stats.get("artifacts")
    if P.get("USE_STAGE1B", True) and art and art.get("candidates"):
        matched = []
        single_strong = []
        for cand in art["candidates"]:
            seg_hits = sum(1 for v in cand["seg_excess"] if v >= P["ART_SEG_DB"])
            if cand["seg_med"] >= P["ART_EXCESS_DB"] and seg_hits >= P["ART_SEG_MIN"]:
                matched.append((cand["seg_med"], cand["f"], seg_hits))
            if cand["seg_med"] >= P["ART_SINGLE_STRONG_DB"] and seg_hits >= P["ART_SEG_MIN"]:
                single_strong.append((cand["seg_med"], cand["f"], seg_hits))
        matched.sort(reverse=True)
        if len(matched) < P["ART_MIN_PEAKS"] and single_strong and not P["ART_SINGLE_RULE"]:
            sm, fc, _ = max(single_strong)
            single_note = f" · 참고: 1B 단독 피크 {fc:g}Hz(+{sm:.1f}dB), 단독으로는 판정하지 않음"
        elif len(matched) >= P["ART_MIN_PEAKS"] or single_strong:
            top_list = matched if len(matched) >= P["ART_MIN_PEAKS"] else sorted(single_strong, reverse=True)
            top_str = ", ".join(f"{int(round(fc)) if fc == int(fc) else fc}Hz(+{sm:.1f}dB)" for sm, fc, _ in top_list[:4])
            grade_b = "강한 의심" if (len(single_strong) >= 1 or len(matched) >= 3) else "약한 의심"
            s1b_verdict = dict(
                grade=grade_b, stage=1, substage="1B",
                art_matched=len(matched), art_peaks=[fc for _, fc, _ in top_list],
                reason=f"[1B iSTFT/디코더 아티팩트] {len(top_list)}개 후보 일관 검출 ({top_str})"
            )

    if s1a_verdict and s1b_verdict:
        grade = "강한 의심" if ("강한 의심" in (s1a_verdict["grade"], s1b_verdict["grade"])) else "약한 의심"
        out = dict(s1a_verdict)
        out["grade"] = grade
        out["substage"] = "1A+1B"
        out["art_matched"] = s1b_verdict["art_matched"]
        out["art_peaks"] = s1b_verdict["art_peaks"]
        out["reason"] = f"[1A+1B 병렬 탐지] {s1a_verdict['reason']} | {s1b_verdict['reason']}"
        return out
    if s1a_verdict:
        return s1a_verdict
    if s1b_verdict:
        return s1b_verdict

    # ---- 2단계: 미지 격자
    s = stats["scan"]; b = s.get("best")
    ev = dict(stage=2, score=s["score"], D=b and b["D"], matched=b and b["matched"],
              lattice_pts=b and b["lattice_pts"], n_lines=s["n_lines"], lowband_cov=s.get("lowband_cov"))
    if b is None or s["score"] < P["SCORE_FLAG"]:
        # ---- 1단계(D): 다른 단계가 모두 미검출일 때만, 최대 '약한 의심'
        fr = frame_rate_hits(stats, P)
        if fr:
            txt = ", ".join(f"{p['f']:g}Hz({p['v']:.1f}배)" for p in fr)
            return dict(ev, grade="약한 의심", stage=1, substage="1D", fr_peaks=[p["f"] for p in fr],
                        reason=f"[1D 코덱 프레임 주기] {txt}, 박자와 무관 (탐색 단계 지표: 추가 확인 필요)")
        return dict(grade="통과", reason="격자 없음 (판단 보류: 격자 부재가 사람 제작의 증명은 아님)" + single_note, **ev)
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
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        elif v[:1] in "[{\"":
            out[k] = json.loads(v)
        elif v.lstrip("-").isdigit():
            out[k] = int(v)
        else:
            out[k] = float(v)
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
