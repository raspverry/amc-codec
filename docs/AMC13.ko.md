# AMC13 — 학습형 조건부 복원

**실험적 연구 단계, 2026-12-15.** 목표는 동등한 화질에서 AVIF 대비
전체 파일 크기 30% 이상 감소이며, 달성 선언이 아니다. AF13·AD13은 외부
이미지 코덱을 포함하지 않고 기존 AMC 자체 웨이블릿 심벌 스트림을 재사용한다.

## 연구 근거 및 수학 검증

Wang 외, [A Theoretical Framework for Rate-Distortion Limits in Learned
Image Compression](https://arxiv.org/html/2601.09254v1) (2026 사전 공개 논문)
III-C/D 절은 분산 추정, 양자화와 조건부 문맥을 구분한다. 가우시안 테스트
채널과 reverse water-filling은 이론적 시뮬레이션이며 실제 이미지 파일이 아니다.
논문의 성능을 우리 코덱의 성능으로 옮기지 않고 수식을 검증했다.

독립 가우시안 변수의 분산 v, 할당 MSE d라면 d < v에서 최적 비트율은
R = (1/2) log2(v/d)이고, 그렇지 않으면 0이다. 총 왜곡 예산 D에 대해
KKT 조건으로 d_i = min(v_i, theta), 합은 D이다. 독립 잡음 N ~ N(0,d)에
대해 Y = eta X + N, eta = sqrt(1-d/v)인 채널의 분산은 v, 상호정보량은
R, 최적 선형 복원 eta Y의 MSE는 d이다. 높은 비트율 가우시안 가정에서
균일 스칼라 양자화의 shaping gap은 (1/2) log2(pi e / 6) = 0.2546143
bit/스칼라이다. 이것이 실제 파일에서 그대로 절감되는 것은 아니다.

[독립 수치 검사](../benchmarks/theory13.py)는 조건마다 가우시안 샘플
50만 개를 사용했다. 이론 상호정보량 2.000000, 0.792481, 0.096323 bit에
대해 표본 기반 가우시안 추정값은 1.998888, 0.792445, 0.095808이었다.
분산 [0.1, 0.5, 1, 3, 8, 16], 왜곡 예산 5에서 수위 theta=1.1333333,
비트율 4.0216229 bit이며 가능한 무작위 교란 3,766개 중 더 낮은 목적값은
없었다. 샘플 검사는 증명 자체가 아니며 KKT 조건이 근거이다.
[수치 결과 JSON](../benchmarks/public_reference/amc13_theory_2026-12-15.json).

Li 외, [Turbo principles meet compression](https://doi.org/10.1016/j.jvcir.2025.104643)
(2026년 1월)는 양자화 잡음을 채널로 해석하는 관점을, Ye 외,
[Variable-rate learned image compression with integer-arithmetic-only inference](https://doi.org/10.1016/j.jvcir.2025.104634)
(2025년 12월)는 다양한 비트율에서 정수 가중치를 활용하는 관점을 제공한다.
해당 두 논문의 초록 및 Wang 논문의 HTML 이론 절을 참고했으며, 논문의
구조·실험 결과를 재현했다고 주장하지 않는다.

## 알고리즘

**AF13:** 양자화와 위상 조건부 잔차 회귀. 원본 RGB X, 디코딩 RGB Y,
전송된 양자화 q에 대해 특징 F는 49차원 정수 벡터다. q 편향 항과 3개
정수 색 성분(휘도, R-G, B-G)에서 16개 주변 위치 차이를 추출하고 ±6q로
제한한다. 경계는 끝 픽셀을 복제한다. 2×2 위상 4개와 휘도 활동도
구간 3개에 따라 12개의 문맥을 만든다.

    W_c = (F_c^T F_c + lambda N_c I)^(-1) F_c^T (X-Y)_c

학습 시 특징·잔차를 q로 정규화하며, Q12 정수 가중치를 저장한다.
복원에서는 정수 곱셈·대칭 반올림·±2q 잔차 제한·8비트 RGB 클리핑을
거친다. 알파 채널은 보존한다. 확률적·생성형 이미지 복원이 아니다.
문맥 선택과 클리핑에 의해 비선형이다.

**AD13:** 웨이블릿 계수의 조건부 양자화 셀 평균을 학습한다. 정규화된
원본 계수 Z, 전송된 0이 아닌 정수 K, 문맥 C에 대해
T = sign(K) Z - |K|로 정의할 때 조건부 제곱 오차 최소값은
E[T | C, K != 0]이다.

    E[(T-a)^2 | C] = Var(T | C) + (E[T | C]-a)^2

양자화 방식, 색 성분, 방향, 스케일, 크기와 상위 심벌 크기로 문맥을
구성하고 정규화 평균 S/(N+p)를 Q12로 저장한다. 복원 시
step * (K + sign(K) * a * strength/4)를 적용한다. ±0.75 양자화 단위
제한으로 0 심벌과 부호를 보존하며 LL은 변경하지 않는다.
계수 오차는 CDF 9/7 역변환·반올림·클리핑으로 인해 RGB 오차와 같지
않으므로 실제 디코딩 RGB 화질을 기준으로 파일을 선택한다.

고정 모델 모드는 배포된 모델과 해시가 일치해야 하고, 내장 모델 모드는
파일 자체에 모델을 포함한다. AF13 가중치는 원시 3,528바이트, 압축
1,726바이트, AD13은 원시 576바이트, 압축 453바이트다. 양쪽 프레이밍
50바이트를 모두 계산한다.

## 학습·검증·테스트 분리

[scikit-image v0.25.2](https://github.com/scikit-image/scikit-image/tree/v0.25.2/skimage/data)
원본 파일 11개의 Git blob SHA를 대조했다.
[공식 데이터 출처 및 크레딧](https://scikit-image.org/docs/stable/api/skimage.data.html).
이미지 원본과 압축 비트스트림은 저장소에 재배포하지 않는다.
Pillow LANCZOS, 긴 변 최대 384픽셀, RGB로 변환한다.

| 분류 | 원본 |
|---|---|
| 학습 6개 | coffee, chelsea, brick, grass, gravel, hubble_deep_field |
| 검증 2개 | rocket, moon |
| 원본 분리 테스트 3개 | astronaut, camera, coins |
| 이전 v0.12 대조군 4개 | Grace Hopper, Minduka 패키지, china, flower |

패치가 아니라 원본 파일 기준 분리다. 다만 소규모이며 회색조 질감·과학
이미지도 포함하고 Kodak/CLIC/Tecnick 또는 제3자 블라인드 평가가 아니다.
학습 코드에서는 테스트 원본 픽셀을 읽지 않는다.

AF13: 108개 원본/설정, 270만 픽셀. q=[4,8,12,18,28,40],
wave_mix, wave_adapt, wave_mix_420. 검증으로 ridge=1.0 선택.
검증 평균 상대 MSE는 기본 복원보다 **0.8888% 악화**(strength 4).
AD13: 동일 설정의 7,142,259개 비제로 웨이블릿 심벌로 학습.
검증으로 pseudocount=256, strength=6(1.5배) 선택.
학습 정규화 계수 SSE 0.5851% 감소(기본 강도), 검증 평균 상대 RGB
MSE 0.5313% 감소(선택 강도). 전체 설정·출처 해시·검증 결과·모델 해시는
`amc13_*training*`, `amc13_ad_validation*` JSON으로 제공한다.

```sh
make build
# train13.DATA에 지정된 원본 11개를 local_data/amc13에 준비
OPENBLAS_NUM_THREADS=1 python benchmarks/train13.py --data local_data/amc13 --out out/af13
OPENBLAS_NUM_THREADS=1 python benchmarks/train13_latent.py --data local_data/amc13 --out out/ad13
python benchmarks/theory13.py --out out/theory13.json
python codec/amc13_auto.py encode input.png output.amc --target 40
python codec/amc13_auto.py decode output.amc decoded.png
# --fixed-models: 배포된 모델과 해시가 일치하는 디코더가 필요
make test
```

학습은 NumPy CPU에서 실행했다. M5 Max GPU 벤치마크는 수행하지 않았다.
AF13 정수 복원에 대한 독립 검증을 통과했지만 AD13 및 CDF 9/7 합성은
float64를 사용한다. Linux 테스트 38개 중 37개 통과, Apple Silicon
MLX 전용 1개 건너뜀. 제품용 보안 감사 또는 플랫폼 간 픽셀 일치 보장은 없다.

## 실제 AVIF 파일 비교

원본 분리 테스트 3장(긴 변 최대 384px) 및 v0.12 재사용 대조군 4장.
AVIF libaom speed 0, 4:4:4 및 4:2:0의 **실제 220개 설정**으로 인코딩·
디코딩 후 화질·바이트를 검사했다. RGB PSNR 35/40/45 dB 하한이며
정확히 같은 PSNR이나 BD-rate 비교는 아니다. SSIM도 기록했다.
AF13은 367개 그리드 설정을 기록했다. AD13은 AVIF 재사용을 AF13과
동시에 시작한 결과 원본 4장의 AVIF 대기 시간이 초과되었다. 해당
AD13 선택 후보 파일은 모두 이미 만들어져 있었으므로 실제 파일을
다시 디코딩하고 측정값을 복구했다. 이 4장의 저장되지 않은 그리드
설정은 합산하지 않았으며, 정상 완료한 3장 154개만 기록했다.
AVIF 전체 그리드는 완료된 AF13 실행을 기준으로 한다. 재실행 코드는
AVIF 실행 완료 후에만 재사용하도록 변경했다.

| 화질 하한 | AMC 웨이블릿·AF13·AD13 고정 모델 포함 계열 | 내장 모델 포함 계열 | AVIF | 고정 모델 총합 비율 |
|---|---:|---:|---:|---:|
| 35 dB | 96,530 | 96,545 | 83,288 | 1.1590 |
| 40 dB | 181,327 | 181,327 | 166,336 | 1.0901 |
| 45 dB | 301,720 | 301,720 | 325,205 | 0.9278 |

7장 파일 전체 바이트. 세 가지 웨이블릿 프로필을 비교한 것으로 AMC
전체 프로필의 최소값은 아니다. 40 dB에서 두 학습 모델은 기존 웨이블릿
최소값을 **0/7장** 갱신했다. 35 dB에서 제품 이미지의 고정 모델 모드가
4,090→4,075바이트(0.37%)로 15바이트 절감했으나 내장 모델은 개선 없음.
45 dB에서 두 모델 모두 최소값 갱신 없음. 45 dB의 총합 이점은 기존
웨이블릿 모드에서 이미 있던 것으로, 기하평균 용량 비율은 1.0538로
오히려 AVIF보다 크다. 30% 목표는 달성하지 못했다.

| 신규 원본 분리 테스트, 40 dB | AMC 웨이블릿 계열 바이트 | AVIF 바이트 |
|---|---:|---:|
| astronaut | 35,459 | 30,317 |
| camera | 19,768 | 16,734 |
| coins | 25,185 | 18,766 |
| 합계 | 80,412 | 65,817 |

신규 테스트에서는 총합 22.17%, 기하평균 22.85% 더 크다. 재사용한
v0.12 대조군 네 장의 기존 전체 계열 최소 용량은 98,313바이트,
AVIF 100,519바이트 대비 총합 2.19% 절감, 기하평균 17.56% 더 큼으로
그대로 유지되었다. 학습 모델이 기존 최소값을 갱신한 사례는 없다.

같은 내부 심벌 스트림의 화질 비교에서 AF13은 169개 쌍 중 101개
PSNR 개선(평균 +0.017754 dB, 63개 악화, 5개 동일), AD13은 168개
쌍 중 166개 개선(평균 +0.034071 dB, 2개 악화)했다.
이는 **같은 전체 파일 크기 비교가 아니다.** 새로운 프레이밍 50바이트와
내장 모델 비용까지 파일 비교에 포함했다. 40 dB 선택 파일에서는
강화된 복원 효과가 헤더비용 상쇄나 더 거친 정수 양자화 선택에
충분하지 않았다.
[전체 결과 및 해시](../benchmarks/public_reference/experiment13_summary_2026-12-15.json)
및 이미지별 `amc13_af_*`, `amc13_ad_*` JSON 참조.

```sh
# AF과 AVIF 실행 종료 후 AD에서 AVIF를 재사용한다.
OPENBLAS_NUM_THREADS=1 python benchmarks/experiment13.py --data local_data/amc13 --out out/af_eval --model codec/amc13_model.json --workers 7 --speed 0
OPENBLAS_NUM_THREADS=1 python benchmarks/experiment13.py --data local_data/amc13 --out out/ad_eval --model codec/amc13_latent_model.json --workers 5 --speed 0 --family ad --reuse-avif out/af_eval
python benchmarks/report13.py --af out/af_eval --ad out/ad_eval --out out/report13
```

중단된 실행에서 `recover13.py`로 실제 파일을 다시 디코딩해 측정값을
복구할 수 있지만 저장하지 않은 시험 메타데이터는 재생성할 수 없다.

### 40 dB의 더 넓은 AMC12 대조군

신규 원본 세 장에서 AMC12 스칼라·AR12-parent 파일을 추가 탐색하여
기존 방식의 astronaut 최소값을 34,493바이트로 낮췄다. 나머지 두
최소값은 동일하다. 확대 계열의 신규 원본 3장 합계는 79,446바이트,
AVIF 65,817바이트 대비 총합 20.71%, 기하평균 21.73% 더 큼(0/3장
승리). v0.12 기존 최소값 네 장을 포함한 7장 합계 177,759바이트,
AVIF 166,336바이트 대비 총합 6.87%, 기하평균 19.33% 더 큼(2/7장
승리, 30% 이상 절감 0장). AMC 전체 모드를 완전히 탐색한 결과는 아니다.

```sh
python benchmarks/control13.py --data local_data/amc13 --out out/amc12_controls
python benchmarks/report13.py --af out/af_eval --ad out/ad_eval --out out/report13 --controls out/amc12_controls/summary.json
```

[추가 대조군 데이터](../benchmarks/public_reference/amc13_amc12_controls_2026-12-15.json).
미세 복원 후처리보다 더 큰 원본 분리 사진 데이터셋과 양자화된 분석·합성
변환·문맥 확률·압축 비용의 공동 학습에 집중할 근거가 있다. 중요한
세부 정보 보호와 실측 비트스트림 바이트 기반 선택을 유지한다. M5 Max
GPU 검증은 아직 수행하지 않았고, 공동 학습으로 30% 달성을 보장하지 않는다.
