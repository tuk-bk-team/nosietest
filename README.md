# 다중 방어기술 기반 딥페이크 방지 이미지 보호 서비스

한국공학대학교 캡스톤디자인 (지도교수: 이보경 교수님)

얼굴인식 회피(LowKey 방식 앙상블 공격)와 생성형 AI 편집 방해(PhotoGuard 방식 VAE 공격)를 하나의 적대적 섭동으로 결합해, SNS에 올리는 사진을 딥페이크 악용으로부터 보호하는 서비스입니다.

## 폴더 구조

| 폴더 | 내용 |
|---|---|
| `archive/2026-11_yongwook/` | 2026년 11월까지의 프로토타입 (FastAPI 백엔드, Next.js 프론트엔드, Phase 1~9 실험 스크립트, 실험 보고서) |
| `yongwook/` | 이용욱 작업 폴더 |
| `jaeyoung/` | 윤재영 작업 폴더 |
| `geonseok/` | 박건석 작업 폴더 |
| `yuha/` | 진유하 작업 폴더 |
| `common/` | 팀 공용 코드 (검증이 끝난 서비스 코드와 공통 평가 스크립트) |

예전 README와 실험 기록은 `archive/2026-11_yongwook/README.md`, `archive/2026-11_yongwook/PHASE8_EXPERIMENTS.md`에 있습니다.

## 주의사항

- 이 저장소는 공개 저장소입니다. 얼굴 사진과 사진이 들어간 결과 파일은 올리지 않습니다 (`.gitignore`에 등록됨).
- 가상환경(venv), node_modules, 캐시 폴더도 올리지 않습니다.
