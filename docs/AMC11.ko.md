# AMC11 — 종단간 학습 다중 스케일 신경망 리프팅

[English](AMC11.md)

## 연구 목표와 구조

2026년 논문 [Multiple Scale Latents for Learned Image Compression](https://arxiv.org/abs/2608.10952)의 다중 해상도 잠재변수 의존성에서 연구 방향을 얻었다. 논문 성능은 AMC의 성능도 AVIF 비교 결과도 아니다. 해당 신경망을 복제하지 않고 자체 소형 실험 모델을 구현했다. AMC10의 계수 영역 학습과 달리 이번에는 RGB 복원 오차를 기준으로 변환·역변환·양자화·조건부 확률을 함께 학습한다. AVIF 대비 30% 절감은 아직 달성하지 못했다.

각 스케일에서 Haar 분해로 저주파 RGB L과 9개 상세 채널 D를 얻는다. 두 층 tanh 신경망 U, P를 이용해 다음과 같이 변환한다.

    L' = L + U(D)
    D' = D - P(F(L'))

F는 중심 RGB 및 네 방향 이웃과의 차분이다. 실수 산술에서 정확한 역변환은 D = D' + P(F(L')), L = L' - U(D)이며, 이를 역 Haar 변환한다. L'에 대해 3단계 재귀한다. 정규화한 픽셀 MSE에 1.5(q/4)^2/128^2 × 적분 라플라스 확률의 음의 로그우도(bits/pixel)를 더해 최적화한다. 양자화 간격은 exp(logstep) q/128이며 순전파에서 실제 반올림, 역전파에서 straight-through 추정기를 사용한다. 가산 잡음 모드에서 수치 미분으로 전체 학습 그래프를 검증했다. 불연속 반올림의 진정한 미분을 구한 것은 아니다.

가장 낮은 해상도는 독립 확률 모형으로, 더 세밀한 각 해상도는 이미 복호화한 정수 심벌에서 구한 8단계 활동도 문맥으로 확률을 조건화한다. 로그 스케일은 학습된 채널별 prior와 gain에 의존한다. 정수 문맥 스케줄을 사용한 indexed rANS 부호화·복호화를 구현했으며 기존 적응형 부호화, Zstandard, 고정 라플라스 rANS까지 실제 바이트로 경쟁시킨다.

## 학습 검증

두 모델 모두 독립된 생성 학습 이미지 96장(seed 110061), 검증 이미지 16장(seed 110077), 1,600 step, 48×48 패치 8개, 폭 32, 3단계, Adam, 학습률 0.002 및 q=3,5,8,12,18 조건을 사용했다. 대조군은 U/P를 영으로 고정하고 양자화·확률·gain만 학습했다. 실제 사진 대규모 학습이 아닌 CPU 검증용 모델이다.

| 모델 | 압축된 Q12 가중치 | 검증 목적함수 학습 전 | 학습 후 |
|---|---:|---:|---:|
| 고정 대조군 | 207 B | 0.00385329 | 0.00208129 |
| 학습 모델 | 6,279 B | 0.00387175 | 0.00161113 |

검증 목적함수는 학습 모델이 대조군보다 22.6% 낮지만 파일 용량 절감률과는 다르다. 공개 JSON에 가중치 및 학습 로그를 재현 가능하게 포함했다.

독립형 AM11 파일은 Q12 가중치, 잠재변수, 선택적 무손실 알파, 헤더, CRC 등 모든 바이트를 포함한다. 공유형 파일은 모델 대신 32바이트 SHA-256 식별자를 저장한다. 반드시 동일한 외부 모델이 필요하므로 독립형이 아니다. 외부 모델 1회 배포 용량도 별도 계산했다. 플랫폼별 부동소수점 복원이 비트 단위로 같다는 보장은 아직 없다.

## 실제 AVIF 비교

20장, 514개 AMC11 설정을 실제 인코딩·복호화했다. 선택된 120개 독립형/공유형 쌍(총 240개 파일)을 다시 복호화해 일치 여부를 검증했다. 새 합성 이미지 3장(seed 111099)에 대해 AVIF libaom speed 0, 4:4:4 및 4:2:0의 102개 설정도 새롭게 실험했다. 나머지 AVIF 결과는 이전 실험을 재사용했다. RGB PSNR 40 dB 이상 후보 중 최소 용량을 선택한 품질 하한 비교이며 정확히 동일 PSNR이나 BD-rate 비교는 아니다.

| 데이터 | 수 | AVIF 합계 B | 고정 독립형 B | 학습 독립형 B | 학습 공유형 B | 공유형+모델 1회 B |
|---|---:|---:|---:|---:|---:|---:|
| 기존 개발 세트(speed 0 6장, speed 2 3장) | 9 | 330,964 | 803,493 | 1,014,177 | 957,954 | 964,233 |
| 기존 합성 세트(speed 0) | 6 | 26,851 | 93,438 | 111,046 | 73,564 | 79,843 |
| 신규 합성 세트(speed 0) | 3 | 11,165 | 51,114 | 56,062 | 37,321 | 43,600 |
| 기존 외부 참조 세트(speed 0) | 2 | 38,985 | 98,902 | 115,781 | 103,287 | 109,566 |

신규 합성에서는 학습 공유형이 자체 고정 공유형보다 기하평균 29.07%, 합계 26.23% 작다. **AVIF가 아니라 자체 고정 대조군 대비**다. 모델 1회 비용을 더하면 신규 합성에서 AVIF의 3.905배다. AVIF 대비 독립형 승리 0/20, 공유형 승리 1/20, 기존 개발 세트의 최소 용량 갱신은 0/9다. 기존 전체 AMC 모드의 기하평균 AVIF 절감률 4.69%, 합계 절감 0.30%는 그대로 유지된다.

중요한 실패 결과: 총 2,056개 대역 패킷에서 적응형 1,781개, Zstandard 246개, 고정 rANS 29개, 조건부 indexed rANS 0개가 선택됐다. 문맥 부호화 자체는 정상이나 전송 비용을 포함하면 기존 부호화보다 나은 경우가 없었다. 합성 학습과 사진의 분포 차이, 조건부 확률 모형의 표현력 부족, 공간·채널 계층적 엔트로피 모형의 부재가 가능한 원인이지만 아직 인과관계가 실증되지 않았다.

## 실행

```sh
make build
make test
python codec/amc11.py encode input.png output.amc --q 6 --model benchmarks/public_reference/amc11_learned_model_2026-12-15.json
python codec/amc11.py decode output.amc decoded.png
python benchmarks/experiment11.py --dataset fresh --avif --workers 3 --out out/experiment11/reproduction --fixed benchmarks/public_reference/amc11_fixed_model_2026-12-15.json --learned benchmarks/public_reference/amc11_learned_model_2026-12-15.json
```

### Apple Silicon MLX

[MLX](https://ml-explore.github.io/mlx/build/html/index.html) 백엔드는 CPU와 동일한 그래프를 사용한다. 로컬 Linux에서 25개 테스트가 통과했으며 MLX 전용 1개는 건너뛰었다. [GitHub Actions](https://github.com/raspverry/amc-codec/actions/runs/49466454048)에서 Linux 전체 테스트와 Apple Silicon ARM64 MLX CPU 전체 테스트 및 5 step 학습 실행이 통과했다. MLX CPU 실행을 검증한 것이며 Metal GPU 실행이나 M5 Max GPU 성능은 아직 검증하지 않았다.

```sh
pip install -r requirements-mlx.txt
python benchmarks/train11.py --backend mlx --mlx-device gpu --steps 20 --batch 2 --width 4 --patch 16 --out out/mlx-smoke
python benchmarks/train11.py --backend mlx --mlx-device gpu --train-dir data/train --val-dir data/val --width 64 --steps 20000 --batch 16 --patch 128 --out out/mlx-large
```

가독성과 재현성을 위해 허가된 사진을 학습·검증·최종 평가 세트로 각각 분리한다. 로더는 동일 파일 해시 중복만 검출하므로 유사 이미지 중복은 별도 제거해야 한다. 개인 이미지, 체크포인트 및 분할 해시는 공개 저장소에 넣지 않는다. 재개 체크포인트는 가중치만 복구한다(Adam 상태 미저장). 다음 단계는 실제 사진 데이터 학습 및 동일 심벌에서 기존 적응형 모형을 이기는 공간·채널 조건부 엔트로피를 먼저 증명하고, 이후 AVIF speed 0과 전체 파일 RD 곡선 및 지각 품질을 평가하는 것이다. AMC11로 기존 최적 모드를 교체하지 않는다.
