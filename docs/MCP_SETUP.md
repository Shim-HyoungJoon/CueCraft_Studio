# CueCraft Studio 사용 가이드 (웹 스튜디오 & MCP 연동)

명령어를 길게 입력할 필요 없이 **2가지 방법 중 편한 방식**으로 바로 사용하실 수 있습니다.

---

## 방법 1. 더블클릭으로 로컬 웹 스튜디오 열기

1. 프로젝트 폴더에서 `start_studio.bat`을 **더블클릭**합니다.
   - *(특정 Unity 프로젝트 폴더를 `start_studio.bat` 위로 드래그&드롭하면 그 프로젝트로 바로 열립니다!)*
2. 로컬 생성 워커(`127.0.0.1:8100`)와 웹 스튜디오(`127.0.0.1:8200`)가 자동으로 켜지고 브라우저가 열립니다.
3. 브라우저 화면에서:
   - 한국어 자연어로 원하는 사운드 입력 → **생성 준비** (자동으로 SFX/BGM 판단 + 영문 사운드 프롬프트 변환) → **지금 생성하기**
   - 파형에서 마우스로 시작/끝점 드래그 및 실시간 **3밴드 EQ** 조절 → **새 버전으로 저장**
   - 단축키 `Space`(재생), `1`/`2`(동일 레벨 A/B 비교)로 청취
   - **승인** → **Unity 게임 폴더로 내보내기 (`.meta` 보존)** 원클릭 완료!

---

## 방법 2. 코딩 에이전트(Antigravity / Cursor / Claude Code)에 MCP 연결하기

사용 중인 코딩 에이전트의 MCP 설정 파일에 아래 블록을 **딱 한 번만** 추가하세요.

```json
{
  "mcpServers": {
    "cuecraft": {
      "command": "<CueCraft-Studio-경로>/.venv/Scripts/soundforge.exe",
      "args": ["mcp", "--project", "<게임-프로젝트-경로>"]
    }
  }
}
```

> 특정 게임 프로젝트에 고정하려면 `--project` 경로를 실제 게임 프로젝트 루트 폴더로 지정하세요.

연결 후에는 채팅창에 자연어로 말하면 됩니다:
- *"이 프로젝트에 SoundForge 초기화하고 다크 판타지 RPG 스타일로 Audio Bible 잡아줘."*
- *"전투용 철검 타격음 3종 만들어주고 웹 프리뷰어 띄워줘."*
- *"내가 웹에서 다듬고 승인한 3종을 Unity 전투 폴더로 내보내줘."*
- *"지금까지 넣은 사운드 저작권 증빙 리포트 뽑아줘."*

---

## AI 모델 및 한국어 번역 설정

SoundForge는 상업용으로 안전한 오픈소스 AI 2종(`Stable Audio Open Small` + `ACE-Step 1.5`)으로 단일화되어 있습니다.

### 1. AI 워커 연결 (로컬 PC 또는 Modal 서버리스 GPU)
- **로컬 PC (SFX)**: Hugging Face에서 `stabilityai/stable-audio-open-small` 라이선스 동의 후 `.env`에 `HF_TOKEN=hf_xxxxxxxx`를 설정하고 `start_studio.bat`을 실행합니다.
- **Modal 서버리스 GPU (SFX + BGM + CLAP 512D, 월 $30 무료 크레딧)**: [MODAL_DEPLOY.md](./MODAL_DEPLOY.md)에 따라 배포한 URL을 웹 스튜디오 `설정 → 워커 설정`에 입력하면 로컬 GPU 없이도 팀원 모두가 빠르게 사용할 수 있습니다.

### 2. 한국어 프롬프트 자동 영문 번역 강화 (선택 · 0원)
기본 내장된 120+ 사운드 사전만으로도 `"물방울 소리의 메뉴 클릭음"` 같은 뉘앙스를 자동 번역하지만, `.env`에 무료 `GEMINI_API_KEY` (Google AI Studio) 또는 로컬 `OLLAMA_URL`을 넣으면 훨씬 섬세한 한국어 표현까지 자동으로 영문 사운드 디자인 프롬프트로 변환됩니다.
