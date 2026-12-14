# AGENTS.md — gguf-lora-merger 하네스 요약

## 목적

Qwen4-35B-A3B 용 GGUF 모델 파일에 로라 1~2개를 오프라인으로 병합하는 도구입니다.
엔진·서버 없이 파이썬 + numpy만으로 동작합니다. 출력 GGUF는 `qwen4exp` 아키텍처 표준이며
Strata 엔진과 llama.cpp 계열 엔진 양쪽에서 쓸 수 있습니다. 두 엔진에서의 실행 검증(로드와 생성)을
모두 마쳤습니다 — 2026-12-14, UD-IQ2_XXS + output 로라로 확인했습니다.

`--strata`를 주면 병합 후 Strata 엔진 호환 변환까지 한 번에 수행합니다(합쳐진 텐서 분리, 파일 안 MTP
블록과 `split.*` 키 제거, PLE 테이블 제외). 변환은 shard 1(모델 본체)에만 하고, shard 2(PLE 테이블)는
변환할 필요 없이 원본 그대로 `--ple-gguf`로 함께 씁니다. 변환 로직은 Strata의 `qwen4_split_gguf.py`를
이식한 `strata_convert.py`에 있고, 이식 파일 동작 불변 규칙은 그대로 지킵니다.

## 가드레일

- 존댓말·쉬운 설명(eli5)으로 보고합니다. 한자·외국어 혼입·깨진 글자(U+FFFD)를 쓰지 않습니다.
- 코드 주석과 문서는 기존 이식 파일 관례대로 영어 원문을 유지합니다.
- 승인 없는 커밋·푸시를 하지 않습니다. 지정 파일 외를 수정하지 않습니다.
- 원본 도구와 이식 파일(merge_output.py·merge_attn.py·quants.py·quant_tables.py·gguf/*·write_guard.py·tests/*)의
  동작을 바꾸지 않습니다.
- 새 서드파티 의존성을 추가하지 않습니다. 허브 다운로드도 표준 라이브러리(urllib)만 씁니다.
  허브 입력은 로컬 경로·`hf-repo:`/`hf:` 사양·허브 링크(파일 직접 링크와 저장소 링크)를 모두 받고,
  저장소 링크는 터미널에서 파일 목록(하위 폴더 포함)을 번호로 고르는 방식입니다 — 상세는 `README.md`.
- 원본 모델 파일을 덮어쓰지 않습니다. 출력은 항상 새 경로입니다.
- 실패하면 중단하고 원인·상태를 보고합니다.

## 테스트 명령

```
python -m pytest tests/
```

기존 픽스처 테스트 3종이 전부 통과해야 합니다. 실제 모델 파일로 단위 테스트를 하지 않습니다(픽스처만 사용).

## 금지 사항

- 커밋·푸시·PR (별도 승인 필요)
- Q4_K output.weight 지원 확장 (2026-12-13 결정: 미지원 유지 — 재양자화 품질 미검증)
- GUI 추가 (별도 결정 사항)
- 기존 이식 파일의 동작 변경
- `[project.scripts]` 를 pyproject.toml에 추가하는 것 — 진입점은 `python -m qwen4_lora_merger` 로만 안내

## 검증 상태 (2026-12-14 완료)

- Strata 엔진: `--strata` 변환 산출물을 `--native`(trunk) + 원본 shard 2를 `--ple-gguf`로 넣어
  로드·생성까지 확인했습니다("The capital of France is" → "Paris", 디코드 46 tok/s).
- llama.cpp 계열(upstream master 빌드): 변환 안 한 병합본과 `--strata` 변환본 둘 다 로드·생성 확인.
  둘 다 PLE 테이블이 없으므로 원본 shard 2를 `--ple`(=`--shard`)로 함께 줘야 합니다.
- 검증에 쓴 모델·로라·팩 등 임시 파일은 전부 삭제했습니다.
- 남는 한계: 다른 양자화(IQ3 이상, Q6_K 계열)나 어텐션 로라·이중 로라 조합에서의 엔진 실행은
  검증하지 않았습니다(픽스처 단위 테스트는 통과).

## 원칙 문서 포인터

보편 개발 원칙(SOLID·DRY·KISS·YAGNI·관심사 분리·에러 처리·보안)은 다음 경로를 따릅니다.
프로젝트 규칙과 충돌하면 이 저장소 문서를 우선합니다.

- `C:\Users\dmsrhksk\.claude\skills\dev-principles\SKILL.md`
- 쉬운 설명 규칙: `C:\Users\dmsrhksk\.claude\skills\eli5-clarity\SKILL.md`
