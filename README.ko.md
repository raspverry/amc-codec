# AMC Codec — 적응형 다중 스케일 이미지 압축

[English README](README.md) · [연구 기록](docs/RESEARCH.ko.md)

AMC는 독립 정지 이미지 압축 코덱 연구 프로젝트입니다. **동등 화질에서 AVIF 대비 전체 파일 크기를 최소 30% 줄이는 것**을 목표로 합니다. 현재 달성된 성과가 아닌 연구 목표입니다.

## 개발 현황

| 단계 | 실험 결과 |
|---|---|
| v0.5 | 적응형 웨이블릿, 계층 확률 및 팔레트·표면 모드. 개발 이미지 9개에서 RGB PSNR 40 dB 이상을 기준으로 AVIF 대비 기하평균 용량 비율 0.9613, 총합 용량 비율 1.0067. |
| v0.6 | 적응형 변환 8종, 추가 실제 인코딩·디코딩 설정 745개. 동일 9개 이미지에서 v0.5 최저 용량을 이기지 못해 실험용으로 보존. |
| v0.7 실험 | [비선형 정수 잠재 예측 및 조건부 rANS](docs/AMC7.ko.md), 초기 실험으로 30% 달성 주장 없음. |
| v0.8 실험 | [공간 적응형 율–왜곡 경쟁](docs/AMC8.ko.md), 40 dB 기준 비분할 대비 기하평균 7.40% 절감, 기존 AMC 최소값 갱신 0/9장. AVIF 대비 신규 개선 없음. |
| v0.9 실험 | [학습형 비선형 예측 리프팅](docs/AMC9.ko.md), 비용 근사 모델이 첫 학습형 모델 대비 11.16% 절감했지만 수식 기반 및 AVIF보다 큼. 기존 최소값 갱신 없음. |
| v0.10 실험 | [변환·양자화·확률 모델 통합 학습](docs/AMC10.ko.md), 기존 최소값 1장 2.11% 갱신, 전체 모드 기준 AVIF 대비 기하평균 4.69% 절감. 30% 목표 미달성. |
| v0.11 실험 | [종단간 다중 스케일 신경망 리프팅](docs/AMC11.ko.md), 신규 합성 공유형에서 자체 대조군 대비 기하평균 29.07% 감소했으나 AVIF보다 큼. 기존 최소값 갱신 없음. |
| v0.12 실험 | [인과적 확률 혼합·RGB 율–왜곡 배분](docs/AMC12.ko.md), 공개 참조 8장 중 6장 기존 최소값 갱신. 13장 신규 비교의 합계는 AVIF보다 0.24% 큼, 기하평균 16.73% 큼. 30% 목표 미달성. |
| v0.13 실험 | [실제 사진 기반 조건부 복원](docs/AMC13.ko.md), AD13 166/168 심벌 쌍 PSNR 증가, 40 dB 기존 최소값 갱신 없음. 확대 계열 원본 분리 3장 총합 AVIF보다 20.71% 큼. 30% 미달성. |
| v0.14 실험 | [원본 분리 벡터·독립 채널 양자화](docs/AMC14.ko.md), 기존 계열 최소 1장 0.68% 개선. 신규 4장 총합 AVIF 대비 6.84% 더 큼. 30% 미달성. |
| 다음 단계 | 대규모 원본 분리 자연 사진으로 양자화·복원·공간/채널 조건부 엔트로피 공동 학습, 결정론적 복호화, 독립 평가. |

기존 개발 이미지는 반복 실험에 사용된 데이터이므로 공인 독립 벤치마크가 아닙니다. 개인 및 상업 이미지 원본은 공개 저장소에 포함하지 않습니다. 별도로 재현 가능한 합성 벤치마크와 사용자 지정 로컬 데이터 평가를 지원합니다.

## 설치 및 실행

Python 3.12 이상, C 컴파일러와 `requirements.txt`의 의존성이 필요합니다.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make build
make test
python codec/amc5.py encode input.png output.amc --mode wave_mix --q 12
python codec/amc5.py decode output.amc decoded.png
python codec/amc6.py encode input.png experimental.amc --mode tree32 --q 10
python codec/amc6.py decode experimental.amc decoded.png
python codec/amc7.py encode input.png conditional.amc --mode wave_context --q 10
python codec/amc7.py decode conditional.amc decoded.png
python codec/amc8.py encode input.png spatial.amc --psnr 40 --depth 2
python codec/amc8.py decode spatial.amc decoded.png
python codec/amc9.py encode input.png learned.amc --mode learned --model benchmarks/public_reference/amc9_model_q10_2026-12-15.json
python codec/amc9.py decode learned.amc decoded.png
python codec/amc10.py encode input.png joint.amc --mode hybrid --calibrate --adapt-steps --model benchmarks/public_reference/amc10_identity_model_2026-12-15.json
python codec/amc10.py decode joint.amc decoded.png
python codec/amc11.py encode input.png neural.amc --q 6 --model benchmarks/public_reference/amc11_learned_model_2026-12-15.json
python codec/amc11.py decode neural.amc decoded.png
python codec/amc12_rd.py encode input.png allocated.ar12 --target 40
python codec/amc12_rd.py recode allocated.ar12 parent.ar12
python codec/amc12_rd.py decode parent.ar12 decoded.png
python codec/amc13_auto.py encode input.png restored.amc --target 40
python codec/amc13_auto.py decode restored.amc decoded.png
python codec/amc14_auto.py encode input.png result.amc --target 40
python codec/amc14_auto.py decode result.amc reconstructed.png
make benchmark
```

개인 데이터는 `private_data`에 넣고 `python benchmarks/run.py --input-dir private_data --out out/private --speed 0`으로 평가합니다. 생성된 이미지, 비트스트림, 로컬 결과는 Git에 올라가지 않도록 제외했습니다. Linux 참조 테스트 및 이전 v0.12 Apple Silicon MLX CPU CI를 검증했습니다. M5 Max GPU 성능과 모든 플랫폼 간 픽셀 일치는 아직 검증하지 않았습니다.

## 연구 원칙

- 헤더, 학습 가중치, 부가 정보까지 모든 파일 바이트를 계산합니다.
- 최종 평가에는 동일 실제 화질, AVIF libaom speed 0, 4:4:4 및 4:2:0을 사용하며 픽셀 정확도와 지각 화질을 분리합니다.
- 성공뿐 아니라 실패한 실험과 한계도 기록합니다.
- 상품명·로고·글자 등의 중요한 세부 정보를 임의 생성하지 않습니다.
- 실험용 참조 구현입니다. 신뢰할 수 있는 파일에만 사용하며 아직 상용 보안 감사 및 기기별 동일 복호화 보증을 완료하지 않았습니다.

## 라이선스

공개 연구 저장소입니다. 별도의 배포·재사용 라이선스는 선택되지 않았습니다. 외부 의존성에는 각 프로젝트의 라이선스가 적용됩니다.
