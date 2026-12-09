# CueCraft Studio 웹사이트 배포 가이드 (Modal · 월 $30 무료 크레딧)

팀원들이 **Python·FFmpeg·모델 설치 없이 브라우저 링크 하나로 바로 접속**해 SFX/BGM 생성, 실시간 파형·3밴드 EQ 편집, 취향 학습, WAV/OGG 다운로드를 모두 사용할 수 있는 배포 가이드입니다.

- **2-Tier 비용 최적화 구조 ([modal_studio.py](../deploy/modal_studio.py))**:
  - **웹 UI · 파형 · EQ · 리뷰 · 다운로드**: 초경량 CPU 컨테이너 *(청취/편집 중 GPU 요금 0원)*
  - **AI 사운드 생성 (`Stable Audio Open Small` + `ACE-Step 1.5` + `CLAP 512D`)**: 생성 버튼을 누를 때만 NVIDIA L4 GPU가 깨어나고 90초 후 자동 종료(Scale-to-Zero)
  - **영구 저장소**: 팀 전체의 사운드 라이브러리와 취향 학습 데이터가 Modal Volume(`cuecraft-studio-data`)에 자동 저장

---

## 1. 최초 1회 배포 (본인 PC · 약 5분)

### ① Modal CLI 설치 및 무료 계정 연결
```powershell
.\.venv\Scripts\pip.exe install modal
.\.venv\Scripts\modal.exe setup
```
*(브라우저가 열리며 GitHub/Google 계정으로 로그인됩니다. Modal Starter 플랜은 매월 $30 무료 크레딧을 제공합니다.)*

### ② 시크릿 등록 (토큰 + 팀 전용 비밀번호)
```powershell
.\.venv\Scripts\modal.exe secret create cuecraft-secrets `
  HF_TOKEN=hf_본인의_Read_토큰 `
  GEMINI_API_KEY=AIza_본인의_무료_키 `
  STUDIO_PASSWORD=팀원과_공유할_비밀번호
```
> `STUDIO_PASSWORD`를 설정해 두면 웹사이트 접속 시 팀 로그인 화면이 뜨므로, 외부인이 GPU 크레딧을 사용하는 것을 안전하게 막을 수 있습니다.

### ③ 웹사이트 배포 실행
```powershell
.\.venv\Scripts\modal.exe deploy deploy/modal_studio.py
```
배포가 끝나면 터미널에 웹사이트 주소가 출력됩니다:
```text
https://<내-워크스페이스>--cuecraft-studio-web.modal.run
```
이제 팀원들에게 **위 링크 + 팀 비밀번호**만 공유하면 바로 접속해서 사용할 수 있습니다!

---

## 2. GitHub 푸시 시 자동 배포 켜기 (선택)

이 저장소에는 이미 [.github/workflows/deploy-modal.yml](../.github/workflows/deploy-modal.yml)이 포함되어 있습니다.

1. Modal 대시보드(`Settings → API Tokens`)에서 토큰 생성 (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`)
2. GitHub 저장소 → `Settings → Secrets and variables → Actions → New repository secret`에 위 2개 등록
3. 이후 `main` 브랜치에 `git push`할 때마다 웹사이트가 자동으로 최신 버전으로 재배포됩니다.

---

## (대안) AI GPU 워커만 단독 배포하기

팀원 PC에서 로컬 스튜디오를 실행해 Unity 프로젝트 폴더(`.meta` 보존)에 직접 내보내고 싶을 때는 [modal_worker.py](../deploy/modal_worker.py)만 단독 배포할 수 있습니다:
```powershell
.\.venv\Scripts\modal.exe secret create huggingface HF_TOKEN=hf_본인의_Read_토큰
.\.venv\Scripts\modal.exe deploy deploy/modal_worker.py
```
출력된 URL을 CueCraft Studio 우측 상단 **`설정` → `워커 설정 (Local/Modal)`**에 입력하면 됩니다.
