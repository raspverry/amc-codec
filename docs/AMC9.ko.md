# AMC9 — 학습형 비선형 예측 리프팅

[English](AMC9.md)

## 연구 방향

2026년 [Tree-Structured Vector Quantization for Efficient and Progressive Image Compression](https://arxiv.org/abs/2609.03641), [Efficient Learned Image Compression without Entropy Coding](https://arxiv.org/abs/2605.23323), [A Theoretical Framework for Rate-Distortion Limits in Learned Image Compression](https://arxiv.org/abs/2601.09254) 논문의 점진적 복원, 잠재값 의존성 제거, 율–왜곡 비용 계산을 참고했다. 논문 자체의 결과를 AMC 또는 동일 PSNR 기준 AVIF 비교 결과로 간주하지 않는다. 해당 논문의 아키텍처나 학습 가중치를 복제하지 않고 별도 고충실도 실험을 구현했다. AMC9는 엔트로피 압축을 사용한다.

## 가역 정수 리프팅과 복원 오차

홀수 해상도는 가장자리 값을 확장한다. 2×2 블록의 네 RGB 벡터 a,b,c,d에 대해 정수 연산으로 다음을 계산한다.

```
u=b-a; t=d-c
l=a+floor(u/2); k=c+floor(t/2)
V=k-l; D=t-u
L=l+floor(V/2); H=u+floor(D/2)
```

역변환은 리프팅 업데이트를 역순으로 빼고 세부 차이를 더한다. 양자화 전에는 완전히 가역이다. L은 원본 면적의 1/4인 저주파 이미지이고 H,V,D는 가로, 세로, 혼합 방향의 세부 정보를 표현한다. 다음은 대응하는 실수 선형 Haar 수식에서의 블록 제곱 오차다.

```
SSE = 4 eL² + eH² + eV² + eD²/4.
```

네 역변환식을 전개하면 교차항이 상쇄된다. 위 등식을 수치 검증하고 정수 왕복의 정확성을 홀수와 단일 픽셀 축에서도 검사한다. 실제 정수 리프팅의 내림, 클리핑, 패딩에서는 실수 등식이 정확한 오차를 보장하지 않으므로 벤치마크는 실제 복원 RGB 오차를 측정한다.

## 학습형 복원

저주파 L을 기존 AMC5 wave_mix로 인코딩하고 바로 복호화한 값을 예측에 사용해 인코더와 복호화기의 기준을 일치시킨다. 수식 기반 예측은 가로·세로 중앙 차분과 혼합 차분을 사용한다. 학습형 보정은 24 → 24 → 9 ReLU 신경망이며 주변 8개 RGB 차이 값을 입력으로 하고 9개 세부 보정 값을 출력한다. 두 층의 가중치와 편향을 자체 생성 훈련 데이터로 Adam 학습한다.

가중치는 Q10 부호 16비트 정수, 누산은 64비트 정수, 규정된 반올림과 제한을 사용한다. 학습형 파일마다 모델 전체의 실제 압축 용량(고정 모델 1,188바이트)을 포함하며 비학습형 파일에는 저장하지 않는다. 예측만으로 원본을 복원했다고 가정하지 않고 원본 세부 계수와 예측값 차이를 잔차로 기록한다. 잔차 RGB 벡터에는 가역 YCoCg 변환, 스칼라 양자화, 정수 부호화를 사용한다. 혼합 세부 계수의 양자화는 q>1일 때 2q이며 실수 오차 등식에 따른 초기 설계일 뿐 최적성을 보장하지 않는다. 동일한 양자화 계수에 대해 직접 문맥 부호화, 정수 5/3 변환 후 부호화, Zstandard를 경쟁시키고 실제 바이트가 가장 적은 패킷을 선택한다.

세 가지 비교:
- zero: 세부 계수 예측 없음.
- analytic: 가중치 전송이 없는 차분 기반 예측.
- learned: 수식 기반 예측과 학습 보정, 모델 전체 바이트 포함.

학습용 생성 이미지 24장(72,000개 샘플 벡터)과 별도 시드의 검증 이미지 8장(24,000개 벡터)을 분리했다. 기존 개발 사진이나 이후 생성 테스트용 시드는 학습에 사용하지 않았다. 소규모 합성 훈련 실험으로 실제 사진에 대한 일반화나 대규모 학습 코덱 성능을 보장하지 않는다.

## 파일 구조

36바이트 리틀엔디언 헤더, 저주파 AMC5 파일, 선택적인 Q10 모델 패킷, 세부 계수 패킷, RGBA의 경우 별도 무손실 알파 데이터가 이어진다. AVIF 등 외부 이미지 파일을 캡슐화하지 않는다. 학습형 예측과 리프팅은 정수 연산이지만 기존 내부 AMC5 변환은 부동소수점을 사용하므로 전체 플랫폼 간 비트 일치성과 프로덕션 안정성은 별도 검증이 필요하다.

## 재현

```sh
make test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/train9.py
python codec/amc9.py encode input.png output.amc --mode learned --base-q 3 --q 4 --model benchmarks/public_reference/amc9_model_q10_2026-12-15.json
python codec/amc9.py decode output.amc decoded.png
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment9.py --public --avif --speed 0 --model benchmarks/public_reference/amc9_model_q10_2026-12-15.json --out out/amc9_public
# 선택 사항: matplotlib 3.10.8 설치 예제 이미지 비교
python benchmarks/prepare9.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment9.py --input-dir out/experiment9/independent_inputs --avif --speed 0 --model benchmarks/public_reference/amc9_model_q10_2026-12-15.json --out out/amc9_independent
```

고정 모델 JSON에는 Base64로 인코딩한 실제 압축 모델 패킷, SHA-256 및 학습·검증 지표가 포함된다. 플랫폼에 따라 재학습 수치가 달라질 수 있으므로 고정 모델로 재현할 수 있다. 선택 설치 예제 이미지 원본은 저장소에 포함하지 않으며 Matplotlib는 코덱 필수 의존성이 아니다.

## 부호화 비용 추정 손실 대조 실험

첫 MSE 모델은 검증 세부 계수 예측 MSE를 38.2505에서 38.1026으로 낮췄으나 실제 파일이 작아지지 않았다. 동일한 훈련/검증 데이터, 시드, 구조, 학습 스텝으로 두 번째 모델을 훈련했다. 정규화된 오차 e, s=2/64에 대해 다음 미분 가능한 손실을 사용했다.

```
L(e) = (s/2) log(1+(e/s)^2) + 0.05 e²
dL/de = s e/(s²+e²) + 0.1 e.
```

잔차 크기의 로그 비용과 작은 MSE 항을 결합한 부호화 비용 근사이며 **정확한 엔트로피 또는 율–왜곡 목적 함수가 아니다.** L1 가중치 정규화와 Q10 가중치 8배수 양자화도 함께 적용했다. 손실과 가중치 처리 조건을 동시에 변경했으므로 각 효과를 따로 입증하지는 않는다. 실제 모델 패킷은 1,188바이트에서 199바이트로 83.25% 감소했다. 검증 세부 계수 MSE는 37.9578이었고 수식 기반 예측 대비 로그 비용 추정치는 1.06734에서 1.05387(1.26% 감소)였다. 이는 모델 진단이며 최종 이미지 압축률과 구분한다.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/train9.py --objective rate --out out/experiment9/rate_model.bin
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment9.py --public --modes learned --model benchmarks/public_reference/amc9_rate_model_q10_2026-12-15.json --out out/amc9_rate_public
```

파일 형식은 유지되며 학습형 파일에 모델 전체를 포함한다.

## 실제 측정 — 2026-12-15

AMC9 실제 인코딩·복호화 설정 1,013개(첫 실험 761개, 두 번째 252개), 생성 이미지 6장 및 기존 미사용 설치 예제 2장에 대한 신규 AVIF libaom speed 0 설정 246개를 측정했다. 35/40/45 dB, 각 모델과 제거 실험에서 선택된 실제 AMC9 파일 204개를 별도로 재복호화하여 SHA-256, 길이, PSNR, SSIM을 검증했다. 기존 개발 이미지 9장은 종전 AVIF 선택(speed 0 6장, speed 2 3장)을 재사용했다.

PSNR 40 dB 이상 개발 이미지 9장 결과:

| 비교 | 기하평균 용량 변화 | 개선 |
|---|---:|---:|
| 수식 예측 vs 무예측 | −3.19% | 6/9 |
| MSE 학습 vs 수식 예측 | +15.03% | 0/9 |
| 비용 근사 학습 vs MSE 학습 | −11.16% | 9/9 |
| 비용 근사 학습 vs 수식 예측 | +2.19% | 0/9 |

AMC9 전체 후보 최소값 총합은 473,529바이트, 기존 AVIF 총합은 330,964바이트였다(총 용량 43.08%, 기하평균 135.35% 더 큼). 기존 AMC 전체 모드 최소값은 갱신하지 못했다. 종전 AMC 전체 최소값의 AVIF 대비 기하평균 4.47%, 총합 0.12% 절감은 유지되며 새로운 성과가 아니다.

신규 AVIF speed 0, 4:4:4/4:2:0 및 임계값 세분화로 RGB PSNR 40 dB 이상 실측했다. 새 Grace Hopper 사진은 Matplotlib 3.10.8에 설치된 기존 JPEG 예제를 512×600에서 328×384로 축소했고 다른 예제는 128×128이다. 원본 이미지는 공개 저장소에 포함하지 않는다.

| 테스트 이미지 | AVIF 바이트 | AMC9 최소 바이트 | AVIF PSNR | AMC9 PSNR |
|---|---:|---:|---:|---:|
| Grace Hopper 사진 | 36,445 | 49,502 | 40.38 | 40.92 |
| 설치 제품 패키지 예제 | 2,540 | 6,801 | 40.32 | 41.25 |
| 생성 평탄 이미지 | 381 | 647 | 43.32 | 53.10 |
| 생성 그래픽 | 510 | 4,453 | 40.57 | 48.36 |
| 생성 질감 | 15,125 | 21,678 | 40.28 | 40.83 |
| 신규 절차적 생성 0 | 4,783 | 6,735 | 40.02 | 40.40 |
| 신규 절차적 생성 1 | 2,514 | 5,849 | 40.22 | 42.72 |
| 신규 절차적 생성 2 | 3,538 | 5,155 | 40.26 | 40.61 |

신규 8개 이미지에서 AMC9는 40 dB 기준 모두 AVIF보다 컸다. 비용 근사 모델은 초기 신경망보다 모든 샘플에서 개선됐지만 수식 예측보다 작아지지는 못했다. 비교 품질 하한이 정확히 같은 PSNR 또는 체감 품질을 보장하지 않고, 대규모 독립 사진 코퍼스도 아니다. 모델 오버헤드, 손실 정합, 양자화 간격, Haar와 기존 저주파 층의 한계가 남는다. AVIF 대비 30% 절감 달성 주장은 하지 않는다.

[개발 결과 집계](../benchmarks/public_reference/experiment9_development_aggregate_2026-12-15.json), [생성 데이터 실측](../benchmarks/public_reference/experiment9_public_2026-12-15.json), [설치 예제 실측](../benchmarks/public_reference/experiment9_independent_2026-12-15.json)에는 측정 조건과 선택 파일 해시 등을 포함한다. 개인 이미지·개별 결과·비트스트림은 공개하지 않는다.
