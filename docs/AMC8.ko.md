# AMC8 — 공간 적응형 율–왜곡 경쟁

[English](AMC8.md)

## 연구 동기

한 장 안에서도 평탄한 배경, 미세한 질감, 글자 등은 다른 공간 통계를 보인다. Blard 외, [Spatial Competition for Low-Complexity Learned Image Compression](https://arxiv.org/abs/2605.13243) (2026)의 영역별 모델 경쟁을 참고했다. 논문이 보고한 절감률은 논문 자체 비교 대상에 대한 것으로 AMC가 AVIF를 이긴다는 증거가 아니다. AMC8은 독립적인 비신경망 실험이다. 분할하지 않는 영역과 이진 분할을 경쟁시키고, 모든 후보의 실제 인코딩·복호화 결과를 사용한다.

## 모델과 수식

RGB 원본과 복원 샘플 간 정수 제곱오차 합 D는 서로 겹치지 않는 영역끼리 더할 수 있다. 목표 PSNR을 P, 샘플 수를 N=3HW라 하면 다음 정수 예산을 만족해야 한다.

```
D <= floor(N * 255^2 * 10^(-P/10)).
```

영역마다 단일 RGB 색, 쌍선형 표면, 양자화된 표면 잔차, Zstandard 무손실 RGB, 기존 AMC5/AMC7의 일부 모드를 실제 파일로 생성하고 복원한 뒤 바이트와 SSE를 구한다. 쌍선형 표면은 일정 간격으로 샘플링한 좌표의 최소제곱법으로 적합한다. 네 모서리의 RGB 값은 부호 있는 16비트 정수로 저장한다. 복호화는 정수 보간·반올림·클리핑이며 잔차를 q=1로 양자화하면 정확히 복원할 수 있다.

가장 긴 분할 가능 축의 중간에서 나누는 후보의 비용은 다음과 같다.

```
R(부모) = 1 + R(왼쪽) + R(오른쪽)
D(부모) = D(왼쪽) + D(오른쪽)
```

1바이트 분할 태그뿐 아니라 각 영역의 태그와 길이 필드까지 포함한다. 다른 후보보다 바이트도 많고 오차도 큰 지배된 후보를 제거한다. 후보 제한을 해제하면 **정해진 유한 모드 후보와 중간점 분할 구조 안에서만** 정확한 최적해를 탐색한다. 기본값 64개의 Pareto 후보 제한을 사용하는 경우 근사 탐색이다. 최종 선택에서 비분할 후보도 보존한다. 각 최종 영역은 최소 35 dB를 충족하지만 글자 및 의미 정보 보호를 보장하지는 않는다.

25바이트 헤더와 선택적인 알파 데이터까지 실제 파일 용량에 포함한다. 외부 AVIF 등 이미지 비트스트림을 내부에 넣지 않는다.

## 파일 형식

- 리틀엔디언 헤더: AMC8 매직, 너비, 높이, 채널 수, 분할 트리 길이, 알파 길이, CRC32.
- 전위 순서 트리: 단색, 4개의 정수 RGB 모서리, AMC5/7 스트림, 가로/세로 중간점 분할, 무손실 RGB, 표면 잔차.
- 복호화 시 모델 적합이나 후보 탐색이 필요 없다. 복원에 필요한 모든 가중치·양자화 값·태그·데이터를 파일에 저장한다.
- 알파 채널은 별도 무손실 압축한다.
- 실험용 참조 복호화기이며 신뢰할 수 있는 입력에만 사용한다. 기존 내부 모드의 플랫폼 간 수치 일치성 및 프로덕션 안정성 검증은 남아 있다.

## 재현

```sh
make test
python codec/amc8.py encode input.png output.amc --psnr 40 --depth 2
python codec/amc8.py decode output.amc decoded.png
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment8.py --avif --speed 0 --min-side 48 --out out/amc8_synthetic
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment8.py --input-dir private_data --avif --speed 0 --out out/amc8_local
```

테스트는 Pareto 탐색을 전수 탐색과 대조하고, 두 색으로 구성된 이미지의 정확한 분할 바이트, 실제 복원 SSE, 알파 채널, CRC 및 내부 코덱 복호화를 검사한다. 벤치마크는 실제 파일 기준 RGB PSNR 35/40/45 dB와 SSIM, 속도, 분할 수를 기록한다. PSNR이나 SSIM 하나만으로 동등한 체감 화질이 증명되지 않는다.
