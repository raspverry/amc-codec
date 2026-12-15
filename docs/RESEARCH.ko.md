# 연구 기록

[English research log](RESEARCH.md)

## 2026-12-15 — 공개 연구 체크포인트

- AMC v0.5: 적응형 다중 스케일 및 팔레트 부호화. 반복 사용한 개발 이미지 9개, PSNR 40 dB 이상 조건에서 5/9 승리, AVIF 대비 기하평균 용량 비율 0.961326, 총합 비율 1.006668. 독립 또는 지각 화질 평가가 아닌 예비 결과.
- AMC v0.6: 4~64 픽셀 쿼드트리 직교 변환, 피라미드 잔차, 영상별 separable KLT. 실제 설정 745개에서 v0.5의 이미지별 최소 용량 개선 없음. 전체 계열의 최소 용량 유지. 실패도 기록한다.
- Parseval 항등식, 양자화 기저, reverse water filling, 무손실 심볼 왕복을 수치 검증했다. 가우시안 공분산 모델은 이론적 진단이며 실제 비트스트림 비트율이나 보편적인 하한은 아니다.
- 공인 독립 자연 사진 평가, 신경 코덱 학습, Apple Silicon 벤치마크는 미완료. 기존 비공개 이미지와 원시 데이터를 공개 저장소에서 제외한다.

## 후속 실험

1. 실제 정수 조건부 부호화와 결정론적 비선형 예측, 영상별 파라미터 비용 및 동일 심볼 ablation 검증.
2. 학습 분석·합성 변환, 원본 보존·지각 목적의 분리, 텍스트·색상 보호 영역 잔차.
3. 사용 권한이 확보된 고정 독립 데이터셋, 여러 품질점의 AVIF 기준, 기하평균 및 총합, 신뢰구간.
4. CPU와 Apple Silicon 빌드 재현, 실제 속도·메모리·호환성·모델 크기 측정.

## 참고 연구

- Tatwawadi 외 (2026), [What Matters in Practical Learned Image Compression](https://arxiv.org/abs/2605.05148). 지각 비교 결과와 PSNR 동등 비교는 서로 다르다. PICO 모델·코드 복제 없음.
- He 외 (2026), [Enhancing learned image compression through side information autoregression](https://doi.org/10.1016/j.jvcir.2026.104863). 조건부 엔트로피 개선과 부가 정보 비용을 함께 측정하는 연구 방향의 참고 사례. 직접 재현 아님.
- [A Theoretical Framework for Rate-Distortion Limits in Learned Image Compression](https://arxiv.org/abs/2601.09254) (2026). 가우시안 모델과 실측 비트율 구분의 참고 연구.

## 공개 합성 벤치마크 — quick 탐색

결정론적으로 생성한 이미지 3개, PSNR 40 dB 이상, AVIF speed 4, 실제 전체 파일 바이트:

| 이미지 | AVIF | AMC5 | AMC6 |
|---|---:|---:|---:|
| 그라데이션 | 614 | 68 | 270 |
| 그래픽 | 581 | 186 | 2,376 |
| 질감 | 22,262 | 17,581 | 16,323 |

실제 화질·설정은 `benchmarks/public_reference/synthetic_quick_2026-12-15.json` 참조. 작은 합성 테스트는 기능 재현용이지 독립 자연 사진 평가가 아니다. AVIF speed 0 및 더 조밀한 설정에서는 결과가 달라질 수 있다.
