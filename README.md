# EmergencySoundAssist

청각장애 운전자를 위한 **긴급 경고음 감지 보조 디바이스**.
차량 주변의 사이렌·경적을 AI로 감지해 **종류·방향·접근 여부**를 HUD 화면과 스마트폰·워치 알림으로 알려준다.

> 최종 출력 예: **"구급차, 후방, 접근 중"** (사이렌이면 차종까지)

---

## 시스템 구성

![시스템 구성](docs/images/system-architecture.png)

| 단계 | 구성 | 내용 |
|------|------|------|
| 입력 | ReSpeaker USB Mic Array (XVF-3000) | 마이크 4개 → USB 6채널. ch0 처리 음성 → 분류·접근·STT, ch1~4 원본 → 방향 추정, USB 제어 → 자체 DoA |
| 처리 | Jetson Orin Nano Super | `main.py`를 systemd로 자동 실행. 0.15초 단위로 오디오 캡처 |
| 감지·추정 | ONNX Runtime (TensorRT → CUDA → CPU) | 사이렌·경적 분류(2초 예비 · 5초 확정), 차종(구급·경찰·소방), 접근·멀어짐, 방향(SRP-PHAT · MUSIC) |
| 자막 | faster-whisper small (CTranslate2) | 평상시 주변 음성을 자막으로 변환. 백그라운드 워커로 실행, 긴급음이 감지되면 중단 |
| 경보 | 경보 상태기계 | ONSET · REMIND · CLEAR |
| 출력 | HUD (pygame) / BLE (bleak) | HUD에 차종·방향·접근·자막 표시, Android 폰 GATT 서버로 알림 → Wear OS 워치 진동 |

---

## 기능

| # | 기능 | 내용 | 담당 |
|---|------|------|------|
| ① | 소리 분류 | siren / horn / normal + 차종(구급/경찰/소방) | 이석우, 김달현 |
| ② | 방향 추정 | 전 / 후 / 좌 / 우 | 천자민 |
| ③ | 접근/멀어짐 | 도플러 + 음량 추세 | 김도윤 |
| ④ | STT 자막 (확장) | 확성기·외침·안내방송 → 텍스트 | 천자민 |

---

## 프로젝트 구조

```
core/         공통 데이터 약속 (types.py)
audio/        오디오 입력 (마이크/파일)
classifier/   ① 소리 분류 — CNN+Attn ONNX 검출 + 사이렌 차종
doa/          ② 방향 추정 — 자체 DoA · 다중음원 SRP/MUSIC · LED · 스무딩 · 진단
approach/     ③ 접근/멀어짐 — 실시간 도플러 + 음량 추세
stt/          ④ STT — faster-whisper 백그라운드 자막
pipeline/     결과 통합 (FusedResult → "구급차, 후방, 접근 중")
hud/          HUD 렌더러 (pygame · 방향 레이더 · 자막)
notify/       BLE 송신 (bleak → 폰 GATT 서버)
deploy/       Jetson systemd 서비스 (emergency-hud.service)
tools/        데이터 수집·HUD 데모 스크립트
evaluation/   벤치마크·평가 스크립트
docs/         설계 문서 → docs/README.md
```

---

## 설치

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -U pip
pip install -r requirements.txt
```

## 실행

```bash
# 통합 파이프라인
python main.py --demo                                              # 합성 사이렌 (1채널이라 방향은 미상)
python main.py --mic --channels 6                                  # ReSpeaker 자동 탐지 (미탐지 시 --device N)
python main.py --mic --channels 6 --stt --stt-model small          # + 평상시 자막 (노트북 데모는 tiny)
python main.py --mic --channels 6 --stt --stt-model small --hud    # + HUD (창모드 --hud-windowed / 반사 --hud-flip)

# 모듈 단독
python classify.py --demo             # ① 분류 + 차종 (합성 사이렌)
python classify.py --mic              # ① 실시간 마이크
python -m doa.multi_live --led        # ② 실시간 방향 + LED (ReSpeaker 필요)

# 테스트
python -m pytest -q
```

- 시작 로그 `[audio] 입력 장치: …`로 열린 마이크를 확인한다. 5초 연속 무음이면 경고가 뜬다.
- STT는 백그라운드 스레드에서 돌기 때문에 메인 루프를 막지 않고, 사이렌·경적이 들리면 자동으로 멈춘다.

### 차종 재학습용 데이터 수집

```bash
systemctl stop emergency-hud                     # HUD가 ReSpeaker를 잡고 있으면 해제
python tools/tag_siren.py --place 소방서앞        # 녹음하며 1구급/2경찰/3소방 입력 (Jetson)
python tools/cut_clips.py                        # 세션 → 5초 클립 + labels.csv (노트북)
```

자세한 실행 옵션 → [docs/running.md](docs/running.md) · [docs/doa/running.md](docs/doa/running.md)
Jetson 배포 → [docs/doa/jetson.md](docs/doa/jetson.md) · [docs/stt/jetson.md](docs/stt/jetson.md)

---

## 하드웨어

- NVIDIA Jetson Orin Nano Super Dev Kit (메모리 8GB, CPU·GPU 공유)
- microSD 128GB
- ReSpeaker USB Mic Array (XVF-3000, 4-mic)
- HUD 디스플레이
- Android 폰 + Wear OS 워치 (알림)

자세히 → [docs/hardware.md](docs/hardware.md)
