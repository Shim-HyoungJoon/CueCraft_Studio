# Modal 서버리스 GPU 워커 배포 가이드 (팀 공유 · 월 30달러 무료 크레딧)

로컬 PC에 NVIDIA GPU가 없거나, **팀원 전원에게 모델 다운로드 0GB · PC 사양 무관 · 100% 동일한 품질**로 `Stable Audio Open Small`(SFX), `ACE-Step 1.5`(BGM), 그리고 Step 3 취향 학습용 **`CLAP 512D` 텍스처 임베딩(`/embed/audio`)**을 한 번에 제공하고 싶을 때 사용합니다.

- **GPU**: NVIDIA L4 (24GB VRAM) — 요청 없을 때는 120초 후 자동 종료(Scale-to-Zero, 유휴 비용 0원)
- **예상 비용**: Modal Starter 플랜 **매월 30달러 무료 크레딧** 제공 (소~중규모 팀 월 생성량 기준 사실상 0원)
- **모델 캐시**: `soundforge-model-cache` 볼륨에 1회만 저장되므로 이후 콜드 스타트 시 재다운로드 없음

---

## 4단계 배포 절차 (약 5분)

### 1. Modal CLI 설치 및 무료 계정 로그인
```cmd
.venv\Scripts\activate.bat
pip install modal
modal setup
```
*(브라우저가 열리며 GitHub/Google 계정으로 로그인됩니다.)*

### 2. Hugging Face 시크릿 등록 (`Stable Audio Open Small`용)
```cmd
modal secret create huggingface HF_TOKEN=hf_본인의_Read_토큰
```

### 3. 원클릭 워커 배포
```cmd
modal deploy deploy/modal_worker.py
```
배포가 완료되면 터미널에 아래와 같은 HTTPS 주소가 출력됩니다:
```text
https://<내-워크스페이스>--soundforge-gpu-worker-api.modal.run
```

### 4. CueCraft Studio에 URL 연결 (팀원도 이 단계만 하면 끝!)
1. [start_studio.bat](../start_studio.bat) 실행 → 브라우저 우측 상단 **`설정` → `워커 설정 (Local/Modal)`** 탭 클릭
2. 실행 모드: **`remote`**, 워커 URL: 위에서 받은 `https://...modal.run` 붙여넣기 → **저장**
3. 또는 CLI 한 줄:
   ```cmd
   soundforge worker-config --mode remote --url https://<내-워크스페이스>--soundforge-gpu-worker-api.modal.run --project <게임폴더>
   ```

이제 웹 스튜디오의 **SFX 탭(`Stable Audio Open Small`)**과 **BGM 탭(`ACE-Step 1.5`)** 모두 2~15초 만에 NVIDIA L4 GPU에서 생성되며, 팀원 PC는 GPU도 모델 다운로드도 전혀 필요 없습니다!
