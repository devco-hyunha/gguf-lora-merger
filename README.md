# gguf-lora-merger

Qwen4-35B-A3B GGUF 모델에 로라 1~2개를 병합하는 오프라인 도구입니다.
파이썬과 numpy만 있으면 되고, 엔진도 서버도 필요 없습니다.

병합 출력은 `qwen4exp` 아키텍처 표준 GGUF라서 Strata 엔진과 llama.cpp 계열 엔진 양쪽에서 쓸 수 있습니다.
두 엔진에서의 실행 검증(로드와 생성)을 모두 마쳤습니다 — 2026-12-14, UD-IQ2_XXS + output 로라로 확인했습니다.

## 설치

파이썬 3.10 이상과 numpy가 필요합니다.

```
pip install numpy
```

모델은 미리 양자화된 GGUF만 병합합니다. 허브에서 받거나 이미 가진 파일을 씁니다.

## 사용법

더블클릭으로 쓰려면 저장소 루트의 `scripts\run.bat`을 실행하면 됩니다. 파이썬·numpy 확인/자동 설치와 대화형 안내를 한 파일에서 처리합니다(명령 그대로 쓰려면 `scripts\run.bat merge --model ...`처럼 인자를 함께 줍니다).

```
python -m qwen4_lora_merger merge --model <모델> --lora <로라1> [--lora2 <로라2>] --out <새 출력 경로>
```

- `--model`: 로컬 파일 경로, 허브 사양 `hf-repo:<저장소>/<파일경로>` (`hf:` 접두사도 가능), 허브 링크도 그대로 입력할 수 있습니다 — 파일 직접 링크(`.../resolve/main/<파일경로>`)는 자동 다운로드, 저장소 링크(`https://huggingface.co/<저장소>`)는 허브에 물어보고 GGUF 파일 목록에서 번호로 고릅니다. 목록은 하위 폴더(`UD-IQ2_XXS/` 같은 양자화 폴더)까지 포함해서 나열되고, 번호를 잘못 눌러도 다시 물어봅니다. 목록 고르기는 터미널에서 실행할 때만 가능하고, 저장소가 샤드로 쪼개져 있으면 병합에 필요한 본체 파일(`00001-of-00002`)을 고른 뒤 shard 2는 `--ple`로 따로 줍니다.
- `--lora`, `--lora2`: 로라 파일입니다. `--model`과 똑같이 허브 사양·허브 링크(파일 직접 링크)를 그대로 줄 수 있고, 이 경우도 캐시에 받은 뒤 병합합니다. 2개를 주면 순서대로 이어 병합합니다. 종류는 파일 안의 텐서 이름으로 자동 판별합니다.
- `--out`: 생략할 수 있습니다. 생략하면 모델 파일 옆에 `<모델-stem>-merged.gguf`로 지고, 그 이름이 이미 있으면 `-2`, `-3`처럼 하나씩 늘려 씁니다. 줄 경우에도 항상 새 파일이라 원본 모델은 덮어써지지 않습니다.
- `--strata`: 출력 2종 중 하나를 고릅니다. 플래그가 없으면(기본) 외부 엔진(llama.cpp 계열)용 단일 파일로 병합만 합니다. `--strata`를 주면 병합 후 Strata 엔진 호환 변환까지 한 번에 수행합니다. 어떤 모드로 썼는지 화면에 한 줄 표시됩니다.

출력 2종 요약:
- 기본(플래그 없음): 단일 파일. `split.*` 키를 제거해서 llama.cpp 계열 엔진이 shard 모델로 오인하지 않게 합니다. llama.cpp 계열에서 로드와 생성을 확인했습니다. 이 파일은 PLE 테이블이 없으므로, llama.cpp 계열에는 원본 shard 2를 `--ple`(또는 `--shard`)로 함께 줘야 합니다.
- `--strata`: 병합 후 변환. 합쳐진 텐서를 분리하고(`attn_qkv_gate`를 `attn_qkv`와 `attn_gate`로), 파일 안 MTP 블록과 `split.*` 키를 제거하며, PLE 테이블(`per_layer_token_embd.weight`)은 출력에서 뺍니다. 이 출력은 Strata 엔진의 `--native`(trunk)에 쓰고, PLE 테이블은 원본 shard 2를 `--ple-gguf`로 그대로 함께 줍니다.

예시 — 허브에서 모델을 받아 병합:

```
python -m qwen4_lora_merger merge --model hf-repo:unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q6_K.gguf --lora lora.gguf --out merged.gguf
```

허브 링크를 그대로 붙여넣는 예시(저장소 링크는 파일 목록에서 번호로 고름):

```
python -m qwen4_lora_merger merge --model https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF --lora lora.gguf --out merged.gguf
python -m qwen4_lora_merger merge --model "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" --lora lora.gguf --out merged.gguf
```

예시 — 로라 2개를 이어 병합(모델·로라 모두 허브 주소). 실제로 병합해 본 조합과 같은 것입니다:

```
python -m qwen4_lora_merger merge --model "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" --lora "https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/resolve/main/qwen4-35b-a3b-multilingual-fix.gguf" --lora2 "https://huggingface.co/Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA/resolve/main/Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf" --out merged.gguf
```

각 주소가 어떤 파일인지:

- `--model`: `unsloth/Qwen4-35B-A3B-GGUF` 저장소의 UD-IQ2_XXS 양자화 중 샤드 1(본체, `00001-of-00002`). 샤드 2는 PLE 테이블이라 병합에 넣지 않고, 쓸 때 `--ple`로 함께 줍니다.
- `--lora`: LPFchan의 Multilingual Fix LoRA(output 로라). 아시아·유럽 언어권에서 이상한 문자가 새어 나오는 문제를 고치는 로라입니다.
- `--lora2`: Baguvics의 langleak-fix LoRA(어텐션 로라). 독일어·러시아어 답변 등에 중국어·영어 단어가 섞이는 언어 혼동 문제를 줄여주는 로라입니다.

`--lora`와 `--lora2`에 준 로라는 순서대로 이어 병합됩니다(1단계: output 로라, 2단계: 어텐션 로라). 위 주소들은 실제로 존재하는 파일이라 그대로 받아 쓸 수 있습니다.

받은 모델은 캐시 폴더에 저장합니다. 위치는 환경변수 `GGUF_LORA_MERGER_CACHE`, 저장소 루트의 `.cache/`, `%LOCALAPPDATA%` 순으로 정합니다.
대용량 파일(shard 1개 12~16 GB)은 시간이 걸립니다. 같은 크기의 파일이 이미 캐시에 있으면 다시 받지 않습니다.
허브에서 받는 파일은 링크에 적힌 브랜치와 상관없이 항상 `main` 브랜치 기준으로 받습니다.

## 지원 행렬

`output.weight`가 Q5_K 또는 Q6_K인 파일만 병합할 수 있습니다. 어텐션 로라 병합에는 별도 제한이 없습니다.

| 출처 | 지원 | 비고 |
| --- | --- | --- |
| unsloth/Qwen4-35B-A3B-GGUF | 22종 중 20종 | UD-IQ1_S, UD-IQ1_M 2종은 미지원 |
| ISTA-DASLab/GSQ-RCO-GGUF | 4종 전부 | |

- **미지원 사유**: Q4_K 2종은 재양자화 품질이 검증되지 않아 지원하지 않습니다 (2026-12-13 결정). 지원하지 않는 타입으로 시도하면 명확한 오류와 함께 거부됩니다.
- **shard 주의**: unsloth UD 파일은 shard 2개로 나뉘어 있어 병합은 shard 1(모델 본체)에서 하고, shard 2(PLE 테이블)는 건드리지 않습니다. Strata에 넣을 때는 `--strata`로 변환까지 한 번에 처리하고, shard 2는 원본 그대로 함께 씁니다.

## Strata에 넣기

`--strata`로 만들면 병합과 변환을 한 번에 처리합니다. 변환은 shard 1(모델 본체)에 대해서만 하고,
**shard 2(PLE 테이블)는 변환할 필요 없이 원본 그대로 사용합니다.** 변환은 합쳐진 텐서 분리, 파일 안
MTP 블록 제거, `split.*` 키 제거, PLE 테이블 제외로, Strata가 기대하는 trunk 형식에 맞춥니다.

```
# shard 1을 받아 병합 + 변환 한 번에
python -m qwen4_lora_merger merge --model <shard1> --lora <로라> --out trunk.gguf --strata

# Strata 엔진: 변환된 trunk는 --native, 원본 shard 2는 --ple-gguf로 그대로
strata generate --native trunk.gguf --ple-gguf <shard2>
```

변환 전 출력을 그대로 쓰거나 다른 엔진에 넣을 때는 `--strata` 없이 병합만 한 뒤 그 결과를 씁니다.
llama.cpp 계열에서도 변환한 trunk와 원본 shard 2를 함께 주면 똑같이 동작합니다(`--strata` 여부와 관계없이
PLE 테이블은 따로 필요합니다):

```
llama-cli -m trunk.gguf --ple <shard2> -p "프롬프트"
```

## 출처·라이선스

- 전체는 MIT 라이선스입니다 ([LICENSE](LICENSE) 참조).
- 병합 도구·양자화기·GGUF 리더/라이터는 Strata 저장소 코드에서 이식했습니다 (Strata MIT).
- `quant_tables.py`는 llama.cpp/ggml 계열 포맷 정의(MIT, ggml authors)에서 나온 테이블로 만든 파생물입니다.

## 개발

이 저장소에서 작업할 때는 [AGENTS.md](AGENTS.md)를 먼저 읽어 주세요.
테스트는 `python -m pytest tests/`로 확인합니다.
