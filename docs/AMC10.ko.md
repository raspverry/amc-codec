# AMC10 — 변환·비선형 양자화·확률 모델 통합 학습

[English](AMC10.md)

## 연구 방향

2026년 [학습형 이미지 압축의 율–왜곡 이론](https://arxiv.org/abs/2601.09254), [학습형 이미지 코딩과 실제 배포](https://arxiv.org/abs/2610.22421), [활성값·가중치 공동 양자화](https://arxiv.org/abs/2611.13707) 연구에서 변환·양자화·확률 모델의 상호 의존성을 참고했다. 논문의 결과를 AMC 또는 AVIF 대비 우리의 압축률로 해석하지 않는다. AMC10은 독립적인 소규모 변환 학습 실험이며 해당 신경망을 복제하거나 대규모 상용 오토인코더를 구현한 것이 아니다.

## 모델과 학습

기존 9/7 웨이블릿 계층과 고정 대립색 변환을 적용한다. 각 세부 서브밴드의 홀수 경계를 확장한 후 2×2×3 계수 벡터를 모으고 기준 양자화 간격 s로 나눈다. 벡터 x에 대해 직교 행렬 W, 비선형 변환 계수 c, 양자화 간격 d, Laplace 분포 척도 b를 동시에 학습한다.

```
z = x W
v = c asinh(z/c)
u = v/d
k = round(u)
z_hat = c sinh(k d/c)
x_hat = z_hat W^(-1)
```

비선형 계수와 간격은 잠재값 채널마다 다르다. 학습은 반올림 대신 [-0.5,0.5] 균등분포 잡음 eta를 사용하고, 정규화된 계수 MSE와 lambda=0.10을 곱한 Laplace 구간 확률의 비트 비용을 함께 최소화한다. 구간 확률은 F(u+eta+0.5)-F(u+eta-0.5)다. 실제 인코더는 양자화된 모델, 정수 심볼 및 실제 엔트로피 스트림을 사용한다. NumPy로 해석적 미분을 계산해 Adam 업데이트 후 SVD 극분해로 W를 직교 행렬에 투영한다. 직교 W에 대해서만 계수 오차와 벡터 복원 오차가 일치하며 전체 웨이블릿 및 경계 연산까지 직교라고 가정하지 않는다.

C=cosh((v+d eta)/c), e=c sinh((v+d eta)/c)-z, a=z/c일 때 dv/dz=1/sqrt(1+a²), dv/dlog(c)=v-z dv/dz, d(z_hat)/dlog(d)=C d eta이다. Laplace 구간 확률의 잠재값 및 로그 척도에 대한 미분도 계산한다. 변환·간격·비선형 계수·확률 모델에 대한 수식 미분을 별도의 중앙 유한차분과 대조한다.

생성 훈련 이미지 32장(98,400개 벡터), 별도 검증 이미지 8장(24,600개 벡터)으로 두 모델을 훈련했다. 하나는 W=항등 행렬로 고정하여 회전 학습 효과를 분리한다. Q14 행렬, Q8 비선형·간격 로그값, Q15 확률비를 압축해 파일마다 모델 전체를 전송한다. 고정 항등 모델은 95바이트, 학습 회전 모델은 362바이트이다. 개인 사진은 훈련에 사용하지 않았다.

## 실제 부호화 및 비트 할당

반올림·내림·올림·0 후보를 잠재값 복원 오차와 고정 CDF 비용으로 비교한다. 탈출 심볼 비용은 근사치이다. 새로운 정수 인터리브 rANS는 12개의 채널별 CDF를 단일 rANS 상태로 부호화한다. Q15 확률비에서 정수 점화식과 12비트 최대 나머지 정규화로 탈출 심볼을 포함하는 CDF를 생성하므로 별도의 실측 히스토그램 전송이 필요 없다. 학습 확률 rANS, AMC5 적응형 심볼, 선택적으로 척도 보정된 확률을 실제 바이트로 경쟁시킨다. 1바이트 척도 인덱스에 따라 Laplace 척도를 2의 거듭제곱 배로 조정한다. W가 정확히 항등 행렬이면 양자화 계수를 원래 3채널 공간 격자로 되돌려 문맥 상관관계를 활용할 수 있다. 잘려 나가는 경계 패딩의 값은 남는 픽셀에 영향을 주지 않는다.

혼합 모드는 정규화 계수 SSE 및 실제 바이트를 가중합하여 스칼라·학습 후보를 선택한다. 선택적인 서브밴드 간격 조절은 마커 및 인덱스 2바이트를 저장하며 1, 1.5, 2, 0.75, 1.25배 간격을 경쟁시킨다. 국소 근사 율–왜곡 최적화이므로 최적 RGB PSNR을 보장하지 않는다. 최종 벤치마크는 복호화한 RGB 이미지로 직접 측정한다. recode는 기존 학습 계수에 척도 보정 rANS와 공간 격자 부호화를 적용하여 복원 픽셀을 변경하지 않고 실제 파일 크기를 증가시키지 않는다. 간격 래퍼가 포함된 패킷은 recode에서 그대로 유지한다.

## 파일 구조 및 재현

32바이트 리틀엔디언 헤더(AM10, 해상도, 채널, q, 모드, 플래그, 모델·트리·알파 길이, CRC32), 필요할 경우 전체 모델, 길이를 포함하는 서브밴드 패킷, 알파 무손실 데이터로 구성된다. 기존 웨이블릿, 행렬 역변환, 비선형 합성은 부동소수점이므로 플랫폼 간 완전한 비트 일치성 및 비신뢰 파일 보안 강화는 별도 검증이 필요하다. 새 rANS C 구현과 Python 구현이 동일 테스트 심볼에 동일 비트열을 생성하는 것을 검사한다.

```sh
make test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/train10.py
python codec/amc10.py encode input.png output.amc --q 8 --mode hybrid --calibrate --adapt-steps --model benchmarks/public_reference/amc10_identity_model_2026-12-15.json
python codec/amc10.py decode output.amc decoded.png
python codec/amc10.py recode output.amc recoded.amc
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment10.py --dataset fresh --avif --speed 0 --identity benchmarks/public_reference/amc10_identity_model_2026-12-15.json --learned benchmarks/public_reference/amc10_learned_model_2026-12-15.json --out out/amc10_fresh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/recode10.py out/amc10_fresh --out out/amc10_recode
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/refine10.py out/amc10_fresh --fresh --model benchmarks/public_reference/amc10_identity_model_2026-12-15.json --out out/amc10_refine
```

실제 압축 모델의 Base64와 SHA-256, 학습·검증 지표를 공개한다. 수치 환경에 따라 재학습 결과가 달라질 수 있으며 원본 이미지와 생성 파일은 로컬에 유지한다.
