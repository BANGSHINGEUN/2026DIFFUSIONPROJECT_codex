# CFG 시각화 프로젝트 인수인계

저장소는 [BANGSHINGEUN/2026DIFFUSIONPROJECT_codex](https://github.com/BANGSHINGEUN/2026DIFFUSIONPROJECT_codex)입니다. 이 문서를 쓰기 직전의 구현은 `92334de`이며, 기본 브랜치는 `main`입니다. 실행, 데이터 재생성, 출처의 상세 안내는 [README.md](README.md)와 [NOTICE.md](NOTICE.md)에 있습니다.

## 프로젝트가 보여 주려는 것

**CFG를 강하게 걸면 같은 초기 노이즈에서 출발한 입자들이 왜 특정 가지로 모이고, 어떤 경우에 다양성이 줄어드는가?** 이 질문을 애니메이션, 실제 입자 궤적, 분석적 score field, 가지별 도착 통계로 설명하는 과학 시각화입니다. 고정된 노이즈에서의 이론적인 tilted density와 CFG ODE가 실제로 만드는 marginal의 차이도 함께 보여 줍니다.

- Autoguidance 논문 Figure 1은 두 클래스의 가지 모양 분포와 샘플의 품질·다양성 변화를 비교합니다. Figure 2는 중간 노이즈에서 학습된 conditional 및 unconditional density, 밀도 비율의 기울기, 그리고 그 score를 따라가는 궤적을 확대해 비교합니다. 이 프로젝트는 같은 NVIDIA EDM2 toy GMM의 분석적 score를 사용합니다. [논문](https://arxiv.org/abs/2406.02507)
- 원래 요청은 `CFG_Visualization_Project_Spec_v2.md`를 바탕으로 Sampling, Distributions, Fokker–Planck Consistency를 구현하는 것이었습니다. 이후 대화에서 **가지 다양성이 줄어드는 과정을 보여 주는 것**을 강조했고, Diversity 실험이 추가됐습니다.
- 원본 명세와 `lec06-guidance (1).pdf`, `project-announcement (3).pdf`, `Guiding a Diffusion Model with a Bad Version of Itself.pdf`는 채팅 첨부 자료였습니다. 로컬에서 원문이 필요하면 원본 파일을 참고하세요. 구현의 최신 UI 결정은 아래에 정리했습니다.

## 현재 구현

### Sampling

- 가운데 큰 캔버스 하나에서 클래스 A/B와 정수 `w = 0…8`을 고릅니다. `w = 0`은 Unconditional, `w = 1`은 Conditional, `w > 1`은 CFG extrapolation입니다. 기본값은 Class A, `w = 8`, 중간 노이즈 `σ ≈ 0.12`, Full grid, CFG 화살표만 켜진 상태입니다.
- `Reset`은 좌표별 표준편차 1인 공통 Gaussian 시작을 보여 줍니다. 처음 좌표 범위는 각 축에서 `[-1.5, 1.5]`입니다. `Play`와 시간 슬라이더는 저장된 궤적을 따라가며, `Final`은 `t = 0`입니다. 같은 입자 번호는 다른 `w`에서도 같은 초기 노이즈 표본을 가리킵니다.
- 입자 하나의 궤적을 표시합니다. 입자나 격자점을 클릭해 조사할 수 있고, 캔버스에 초점을 두고 좌우 방향키로 입자를 바꿀 수 있습니다. 드래그 박스는 원하는 영역을 확대하는 조작이며, `Fit view`는 현재 시간에서 다시 전체를 보여 줍니다.
- **Sampling time과 Target noise는 별개입니다.** 분산 시간은 `t = σ²`이고, 목표 분포의 추가 표준편차는 `σ_target ∈ {0, 0.02, 0.2}`입니다. 시간에 따른 밀도와 score는 `σ_eff = sqrt(t + σ_target²)`를 기준으로 합니다. 주황색 윤곽은 현재 시점의 목표 클래스 밀도로, 넓은 분포에서 가지 모양으로 변합니다. 중간 노이즈의 윤곽은 저장된 격자에서 보간하고, 종점은 선택한 Target noise의 격자를 씁니다.
- **최신 score 표기는 교재의 extrapolation 도식**입니다. 수식 카드 세 개로 Unconditional `s_u`, Conditional `s_c`, CFG `w s_c + (1 − w) s_u`를 켜고 끕니다. 세 화살표 모두 같은 격자점에서 출발합니다. 선택점에서 세 score를 켜면 끝점을 잇는 옅은 점선이 나타납니다. `w > 1`이면 CFG 끝점이 Conditional 끝점 너머로 이동합니다. 별도 Guidance 카드와 파란 Guidance 벡터는 마지막 사용자 요청에 따라 제거했습니다. `G = s_c − s_u`는 수치 계산과 Consistency에서 계속 사용합니다.
- **Full grid**는 score 1단위를 CSS 1px로 그립니다. 전체 벡터 중 최댓값에 맞추는 정규화는 시간이나 `w`를 바꿀 때 길이 비교를 어렵게 해 제거했습니다. 끝점이 화면 밖에 있으면 보이는 선분만 그립니다. **Density region**은 주황색 목표 클래스의 95% 최고밀도 윤곽 내부에 있는 격자점만 사용합니다. 노이즈가 내려갈수록 격자를 촘촘하게 하며, 데스크톱 예시에서 한 축의 후보점은 21개에서 65개까지 증가합니다. 너무 긴 벡터는 그리기 전에 생략하며, 컷오프는 기준 격자 간격의 1.5배로 계산해 시간에 따른 격자 세분화와 분리했습니다. 선택점에서는 생략된 score의 실제 크기도 읽을 수 있습니다. 입자 밀도 박스와 단위 길이 화살표는 탐색 중 검토한 이전 방식입니다.

### Diversity, Distributions, Consistency

| 섹션 | 현재 동작 |
| --- | --- |
| Diversity | 같은 초기 표본의 `w = 1`과 선택한 `w`의 도착 가지, 전이, 유효 가지 수를 비교합니다. `Trace a redirected particle`은 대응 입자를 Sampling에 선택합니다. Class A에서 유효 가지 수는 `w=1`의 5.63, `w=8`의 3.08이며 `w=3`에서는 6.87입니다. |
| Distributions | 이론적 tilted density, 실제 CFG marginal, signed difference, JS divergence를 보여 줍니다. 각 비교는 해당 tilt와 일치하는 초기 분포에서 시작합니다. |
| Consistency | 강의 6의 슬라이드 16에 대한 normalized Fokker–Planck residual 및 density-weighted residual을 표시합니다. `w=0,1`은 영 잔차 대조군입니다. 슬라이드의 원래 식과 단순화한 식을 독립 계산으로 비교합니다. |

강도 `w`와 대상 클래스는 섹션 간 동기화됩니다. Density와 Consistency는 Sampling의 65개 저장 프레임 중 별도 33개 비교 프레임에 맞춥니다. 아래 실험의 기저 데이터는 `σ_target = 0`이며, 가지 추적을 누르면 Sampling도 해당 preset으로 이동합니다.

## 해석할 때 중요한 구분

- 이 사이트의 궤적과 화살표는 두 클래스, 2,032개 성분의 원본 계열 GMM에서 계산한 실제 수치입니다. Sampling은 `N(0, I)`에서 출발하는 비교 실험입니다. 이 시작을 사용한 `w=1`은 정확한 conditional **score**를 따라가며, 목표 분포의 정확한 복원에는 해당 시점의 noisy conditional 초기 분포가 필요합니다.
- 고정 시점의 CFG score는 정규화한 `p_c^w p_u^(1−w)`의 score입니다. 시간별 tilt가 Gaussian heat diffusion의 Fokker–Planck 식을 만족하는지는 별도 검증 대상이고, 이것이 Distributions와 Consistency의 연결점입니다.
- 화살표는 해당 위치의 score입니다. 역방향에서는 분산 시간 `t`가 감소하고 PF-ODE가 `dx/dt = −s/2`이므로 입자의 진행 방향은 score와 같은 쪽입니다. 실제 파란 궤적은 매 스텝 score를 다시 계산해 적분한 결과입니다.
- pretrained EDM2 toy 모델은 검토한 후속 방향입니다. README에 공식 conditional 및 unconditional checkpoint로 궤적을 뽑는 예시가 있고, 웹에 탑재된 데이터는 현재 분석적 GMM입니다. 학습된 score를 추가해 비교할 경우 선명도와 다양성의 차이를 논문 Figure 1–2와 함께 읽을 수 있습니다. Fokker–Planck 비교에는 학습된 density에 대한 별도 검증이 필요합니다.

## 로컬 실행과 코드 위치

저장소 루트에서 서버를 띄우고 브라우저로 접속합니다. 커밋된 `data/`와 `vendor/`로 화면을 볼 수 있습니다. [로컬 사이트](http://localhost:3000/)

```sh
git pull --ff-only origin main
python3 -m http.server 3000
```

| 위치 | 수정할 내용 |
| --- | --- |
| [index.html](index.html), [style.css](style.css) | 화면 구조, 수식 카드, 컨트롤, 반응형 스타일 |
| [js/app.js](js/app.js) | `loadSampling`, `renderSampling`, `drawSamplingScores`, `samplingDensity`, `connectSamplingPointer`로 샘플링 UI와 데이터 연결 |
| [js/plots.js](js/plots.js), [js/math.js](js/math.js) | `fieldGrid`, `samplingDensityAt`, `densityFieldMask`, `arrow` 및 분석적 score |
| [js/diversity.js](js/diversity.js), [python/diversity.py](python/diversity.py) | 가지 비교 UI와 가지별 endpoint 통계 |
| [python/engine.py](python/engine.py), [python/kernel.cpp](python/kernel.cpp), [python/analysis.py](python/analysis.py) | GMM 평가, CPU Heun 적분, 밀도 비교와 잔차 계산 |
| [python/precompute.py](python/precompute.py), [python/target_noise.py](python/target_noise.py), [data/manifest.json](data/manifest.json) | 기본 프로필과 Target noise 프리셋 생산. 브라우저 데이터는 gzip 압축된 little-endian Float32와 JSON 메타데이터 |

별도 터미널에서 검증을 실행합니다. 브라우저 스모크 테스트의 Python 대조와 `validate.py`는 Linux/OpenMP 네이티브 커널을 사용합니다. Chromium 실행 파일을 따로 지정하려면 smoke test에 `--chromium <path>`를 추가할 수 있습니다. [재현 안내](README.md#reproduce-the-data-and-checks)

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt playwright==1.62.0
python -m playwright install chromium
python tests/browser_smoke.py --url http://127.0.0.1:3000/
python python/validate.py --quick
```

인수인계 시점에 Chromium 데스크톱·모바일 스모크 테스트와 빠른 수치 검증을 실행해 통과했습니다. 수치 검증은 594개 프로필 프레임, 정적 데이터, 가지 전이 통계를 확인했습니다.

화면을 빠르게 확인하려면 Sampling에서 **세 score 카드 → Example point → w = 2** 순서로 조작해 교재의 외삽 도식을 확인하세요. 다음으로 **Density region → Final**을 선택해 가지 주변의 격자를 보고, `Target noise`의 0과 0.2를 비교하면 시각화 동작을 한 번에 점검할 수 있습니다.
