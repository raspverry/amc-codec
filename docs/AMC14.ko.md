# AMC14 — 원본 분리 벡터 부호화 및 비등방 양자화

[English](AMC14.md) · [실측 데이터](../benchmarks/public_reference/experiment14_summary_2026-12-15.json)

**AVIF보다 30% 작은 이미지라는 목표는 미달성했다.** Kodak 19의 기존 AMC 계열 최소값을 167바이트 줄였으며, 실패 결과도 재현 가능하게 공개한다.

## 최신 연구와 수식 검증

- Zhang 등, 2026 JVCIR, *Bridging distortion and perception: Variable-rate image compression with multi-level codebook learning* [DOI](https://doi.org/10.1016/j.jvcir.2026.104855). 공개 초록·서론에서 가변율 코드북 아이디어를 참고했다. 논문 전문 검증은 하지 않았다.
- Cao 등, 2026 ICML, *EF-LIC* [논문](https://proceedings.mlr.press/v306/cao26e.html). 벡터 양자화·조건부 표현을 참고했으나 논문 자체 구조나 지각 품질 성능을 재현한 것은 아니다. AMC14는 원본 보존형 RGB PSNR 비교다.

기존 4단 웨이블릿 변환의 고주파 계수 2×2 벡터를 휘도/색차·3방향의 6개 그룹으로 나눈다. 영벡터 포함 64개 코드워드와 스칼라 escape를 둔다. 학습 목적은 왜곡 제곱합 + 확률 부호 길이 근사(escape 추가 비용 포함) + 확률 스무딩 정규화이다.

고정 할당일 때 최적 중심은 조건부 평균이고, Q4 격자에서는 평균을 최근접 격자로 반올림하는 것이 제곱오차를 최소화한다. 확률 단체 제약에 대한 라그랑주 승수로 p_j=(n_j+α)/(N+65α), α=8을 도출한다. 할당·중심·확률을 교대로 최적화한 각 단계는 해당 학습 목적에서 비증가한다. 6그룹×3 람다, 18개 궤적 모두 수치 검증 통과. Q12 확률 양자화·실제 파일 머리말·모델 비용 이후 파일 용량도 비증가한다는 뜻은 아니다. 공통 검증 점수 D+0.22R에서 학습 코드북은 분석적 고정 딕셔너리 대비 0.5108% 개선하였다(6개 그룹 전부 개선). 이 점수는 실제 비트율이 아니다.

- **AV14:** 전체 벡터 또는 채널 선택형 스칼라/벡터 혼합. 정확한 스칼라 escape. 모델 원본 4,248바이트, Zstandard 내장 모델 2,826바이트, 헤더 62바이트. 고정 모델과 내장 모델 결과 분리.
- **AP14:** 2×2 부호·지지집합 3^4=81개 패턴 및 크기, 조건부 엔트로피. 기존 양자화와 복원 픽셀을 정확히 보존.
- **AQ14:** 밴드·색상 채널별 독립 1/4단위 양자화. 기존 AR12의 간결한 표현이 가능하면 사용, 아니면 Q2 스텝 세 개 전송. 정수 부모 스케일링은 sign(ka) floor((|ka|+floor(b/2))/b), AR12 기존 유리수 비율과 일치하는지 검증. 실제 패킷 길이·RGB 복원 오차로 선택하고 부모 조건부 부호화 재실행 및 복호 품질 확인.
- **AMC14 auto:** AR12/AV14/AP14/AQ14 후보 중 품질 하한을 충족하는 최소 실제 파일 선택. 기본 내장 모델 및 AR12 폴백. 이전 모든 형식을 검색하는 전체 계열 최솟값과는 다르다.

## 데이터와 비교 방법

BSDS500 원본 분리 학습 32장, 검증 8장; 390,000 / 97,500 벡터. 정규화 스텝 3,6,10,17,28,48. Kodak 01/07/13/19 네 장은 학습·검증에 사용하지 않았으며 384px로 축소(LANCZOS)하였다. **전체 Kodak 원본 해상도 공식 벤치마크 아님.** v0.12 대조군 4장은 원본 RGB 해시 일치 확인 후 재사용. AVIF는 재인코딩하지 않았다. 원본 파일 해시·경로·크기는 manifest에 공개했다. [Berkeley BSDS](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/)는 비상업 연구·교육용 데이터; Martin 등 ICCV 2001, Arbelaez 등 TPAMI 2011. 원본 사진과 인코딩 이미지 비공개, 학습 모델 연구용이며 상업적 이용 허가 여부 미확인.

전체 파일 바이트, RGB PSNR 40dB 이상, 복원 SSIM을 실측했다. AVIF speed 0, 4:4:4 및 4:2:0 후보의 품질 그리드+경계 탐색(전수 탐색 아님). 신규 4장 모두 AVIF 4:4:4가 최소. AMC12 기존 비교에는 AR12-parent·scalar·wave_mix·wave_adapt·wave_mix_420 및 엔트로피 재부호화 제한 그리드 사용. 아래 전체 계열 최소는 여러 실제 파일의 오프라인 최소를 뜻한다.

| Kodak | AVIF | AMC12 최소 | AQ14 후보 | 유지된 최소 | PSNR dB |
|---|---:|---:|---:|---:|---:|
| 01 | 36,141 | 39,842 | 39,906 | 39,842 | 40.0018 |
| 07 | 21,043 | 26,721 | 27,005 | 26,721 | 40.1060 |
| 13 | 52,712 | 51,332 | 52,233 | 51,332 | 40.0116 |
| 19 | 23,339 | 24,620 | 24,453 | 24,453 | 40.0034 |
| 합계 | 133,235 | 142,515 | 143,597 | 142,348 | — |

- 신규 4장: AVIF 대비 총합 6.84%, 기하평균 9.32% 더 큼. 1/4 승리, 30% 절감 0장. 19는 기존 AMC 계열 최소보다 0.68% 절감.
- 재사용 대조군 4장: 98,313 vs AVIF 100,519바이트, 총합 2.19% 작지만 기하평균 17.56% 더 큼.
- 전체 8장: 240,661 vs AVIF 233,754바이트, 총합 2.95%, 기하평균 13.37% 더 큼. 3/8 승리, 30% 절감 0장. 내장·고정 모델의 전체 계열 최소 동일.
- AV14 전체 벡터 밴드 선택 0개, 혼합형 5장 15개 밴드 선택에도 기존 계열 최소 갱신 0장. AP14 실제 패킷 96개 중 0개 승리. AQ14 원래 AR12-parent 후보 대비 3/8장 개선, 8장 원래 후보 비교 총합 0.61% 절감. 전체 기존 계열 최소 갱신 1장.
- PSNR 하한 비교이지 동일 PSNR 보간 BD-rate 결과는 아니고, 표본이 작다.

## 재현 및 실행

[영문 문서](AMC14.md)의 전체 재현 명령을 사용한다. [데이터 manifest](../benchmarks/public_reference/amc14_data_2026-12-15.json), [학습 궤적](../benchmarks/public_reference/amc14_training_2026-12-15.json), [분석 코드북 학습](../benchmarks/public_reference/amc14_analytic_training_2026-12-15.json), [AVIF 그리드](../benchmarks/public_reference/experiment14_avif_grid_2026-12-15.json), [AMC 대조군 그리드](../benchmarks/public_reference/experiment14_amc_grid_2026-12-15.json), [전체 결과](../benchmarks/public_reference/experiment14_summary_2026-12-15.json) 공개.

```sh
make build
make test
python codec/amc14_auto.py encode input.png result.amc --target 40
python codec/amc14_auto.py decode result.amc reconstructed.png
```

벤치마크 실행 환경: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, zstandard 0.25.0. 선택적 기존 대조군은 matplotlib 3.10.8, scikit-learn 1.8.0 및 rd12.py 사용. Linux 테스트 43개 중 42개 통과, MLX 전용 1개 생략. 홀수 해상도, 실제 벡터/혼합 패킷 역변환, alpha 보존, CRC/모델 digest, 정수 부모 스케일 및 복원 품질 확인. GPU 학습·이번 버전 Apple Silicon 교차 플랫폼 성능 자체는 아직 미검증. 실서비스 디코더 보안 검증 및 브라우저 지원 미완료.

## 다음 연구

작은 웨이블릿 코드북이나 부호화 조정에 그치지 말고, 충분한 허가 데이터로 전체 RGB 복원 오차와 실제 엔트로피를 함께 최적화하는 더 큰 학습형 분석/합성 변환 및 조건부 공간·채널 확률 모델이 필요하다. 잠긴 별도 원본 해상도 평가군, 여러 품질 점의 BD-rate, 속도·메모리·모델 배포 비용을 함께 확인해야 한다. 30% 달성 여부는 학습 점수가 아니라 실제 독립 평가로 판단한다.
