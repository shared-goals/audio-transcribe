# Changelog

All notable changes to this project will be documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

## [0.25.0] - 2026-12-31

MINOR: новые движки по умолчанию для диаризации (sherpa-onnx вместо polyvoice VBx) и Rust-ASR (GigaAM Multilingual v2 ru+en вместо GigaAM-v4 ONNX), новый флаг `--diarizer`, аддитивное поле `binary_version` в `.audio-data`. Контракт `POST /v1/audio/transcriptions` не менялся; старые движки доступны как fallback.

### Added

- **Диаризация на sherpa-onnx по умолчанию (#113).** Rust `diarize` и `process --full` используют офлайн-модели pyannote segmentation 3.0 и WeSpeaker ResNet34-LM в `~/.audio-transcribe/models/sherpa-diar/` (установка скриптом `scripts/install-sherpa-diar-models.sh` с pinned URL и sha256, сеть в рантайме не нужна). `FastClusteringConfig.num_clusters` берётся из `--speakers` (точное K) или `-1` при неизвестном K. Прежний polyvoice VBx остаётся fallback через `--diarizer polyvoice` или `AUDIO_TRANSCRIBE_DIARIZER=polyvoice`. Бинарь линкует sherpa-onnx статически; офлайн-сборка — через `SHERPA_ONNX_ARCHIVE_DIR` / `SHERPA_ONNX_LIB_DIR`.
- **GigaAM Multilingual v2 ru+en — движок Rust-ASR по умолчанию (#116).** Rust-воркер `asr-worker --engine gigaam|auto` и `process --backend gigaam` используют GGUF Q8_0 `egorsok/gigaam-multilingual-v2-ruen-e2e-rnnt-gguf` (revision `fef088b3…`, sha256 `93b4e2af…`) через крейт `transcribe-cpp` 0.6.0 (Metal, локальный файл, языковой слот ru+en задаётся `language: "ru"`). Установка модели — `scripts/install-gigaam-ml-model.sh` с проверкой размера и sha256. Fallback: GigaAM-v4 ONNX (`--engine gigaam-v4`), затем whisper.cpp (`--engine whisper`); прежний движок по-прежнему доступен явно.
- **Число участников из карточки встречи и плановое `--expected-speakers` (#114).** `--expected-speakers` больше не склеивается с `--speakers` в отчёте диаризации: при отсутствии точного `--speakers` предупреждение формулируется как «по приглашению M» (`planned_speakers`), не навязывая точное число кластеров. В Vault watcher `audio-worker.sh` передаёт `--speakers` из frontmatter `num_speakers` (или `AUDIO_TRANSCRIBE_SPEAKERS`) либо `--expected-speakers` из frontmatter `expected_speakers` / числа участников карточки календаря.
- **Версия бинаря в `.audio-data` (#45).** Rust `process` записывает поле `binary_version` (`CARGO_PKG_VERSION`) рядом с `processing_time_s`, чтобы по артефакту было видно, какой версией бинаря он собран.

### Fixed

- **`--speakers N` больше не теряет малый кластер из-за гигиены (#117).** Python `diarize_and_update` и `pipeline` вызывали `merge_small_clusters` безусловно, сливая кластер короче 30 с / 2 % речи даже при явно заданном точном числе спикеров. Теперь при `num_speakers is not None` гигиена слияния пропускается, как и в Rust `hygiene`.

## [0.24.3] - 2026-12-20

### Fixed

- **README: устаревшая версия инсталлятора и ясность про публичное зеркало.** Раздел Install заявлял релиз `0.5.0` вместо фактического дефолта `install.sh` (`0.24.3`); в раздел Updates добавлено, что публичное GitHub-зеркало — релизный снимок без `.github` и Dependabot, а CI и обновления зависимостей живут в приватном репозитории.

## [0.24.2] - 2026-12-17

### Fixed

- **Санитизация зеркала для новых путей и хостов.** В `scripts/mirror-to-github.sh` добавлены замены `asr-host` → `asr-host` и `/Users/demo` → `/Users/demo`, иначе PII-скан останавливал публикацию snapshot 0.24.x (тестовый URL сервиса в `asr_service.rs` и пример пути в тесте `worker_kind`). Публичное зеркало GitHub публикуется из этого snapshot без `.github` и без Dependabot, с release-ассетами.

## [0.24.1] - 2026-12-17

### Changed

- **Публичное зеркало GitHub стало чисто релизным.** `scripts/mirror-to-github.sh` больше не включает `.github/workflows` и `.github/dependabot.yml` в санитизированный snapshot: CI и обновления зависимостей живут в приватном репозитории, поэтому на публичном зеркале не появляются красные проверки и устаревшие Dependabot PR. Скрипт при публикации закрывает старые Dependabot PR, удаляет прежние GitHub releases и сам собирает и загружает ассеты релиза (wheel, sdist, arm64 CLI/service tarball и `.sha256`) из санитизированного snapshot; заметки берутся из санитизированного `CHANGELOG.md`.

## [0.24.0] - 2026-12-17

MINOR: приоритетный планировщик ASR-сервиса и бюджет ядер для пакетных транскрибаций; прежнее поведение остаётся fallback через `AUDIO_TRANSCRIBE_SCHEDULER=legacy`.

### Added

- **Приоритетная очередь и пул живых воркеров ASR-сервиса.** `ASR_LIVE_WORKERS` (по умолчанию 2) поднимает два независимых Unix-socket воркера, `ASR_QUEUE_MAX` (8) ограничивает число ожидающих, `ASR_QUEUE_WAIT_MS` (8000) даёт ранний `429 busy:` вместо ожидания до 60 с; таймаут живого запроса считается от прихода и включает очередь. `/health` показывает `scheduler`, `live_workers`, `available_workers`, `queue_depth`, `queue_max` и `batch_leases`. В `transcribe` и `queue_reject` пишутся решение планировщика (`mode`, `priority`, `workers`, `queue_depth`, `queue_wait_ms`, `batch`, `decision`), причина отказа и ошибка; в `queue_reject` видны активные пакетные lease.
- **Бюджет ядер и приоритет пакетных `process`.** `audio-transcribe process` берёт batch-слот (`AUDIO_BATCH_MAX_CONCURRENT=1`, ожидание `AUDIO_BATCH_QUEUE_WAIT_S`), пишет lease в `~/.audio-transcribe/leases/batch-<pid>.json`, понижает nice (`AUDIO_BATCH_NICE=10`) и ограничивает потоки ORT/whisper бюджетом `cores - max(2, cores/4)` (`AUDIO_BATCH_THREADS` / `AUDIO_BATCH_RESERVE_CORES`). Сервис читает активные lease и указывает их в событиях каждого запроса.

### Changed

- **Обратимость одним конфигом.** `AUDIO_TRANSCRIBE_SCHEDULER=legacy` возвращает прежнее поведение: один Python-воркер без пула, ограничения очереди и ранних отказов, а пакетный `process` — без lease, nice и ограничения потоков.
- **Контракт `POST /v1/audio/transcriptions` и модель не менялись:** те же поля multipart и формат ответа; перегрузка отвечает HTTP 429 с `Retry-After: 1` и понятным `error.message`, ошибки воркера остаются 502.

## [0.23.0] - 2026-12-17

MINOR: удалена деградация T-one из Python-воркера и сервиса; отказ финального прохода теперь явная ошибка.

### Removed

- **T-one удалён из ASR-сервиса (#106).** Python-воркер больше не содержит `ToneEngine`/`merge_prompt` и не возвращает `degraded`/`tone_text`/`tone_error`; при ошибке `mlx-whisper` ответ `ok:false` (`final pass failed: …`), HTTP-фронт отдаёт 502. Аргументы `--tone-model-dir`/`--tone-prompt` ещё принимаются и игнорируются для совместимости существующих plist; `ASR_TONE_MODEL_DIR`/`ASR_TONE_PROMPT` из конфига сервиса и шаблона plist убраны, `/health` сохраняет поле `tone_model: null`. Из optional extra `asr` и `uv.lock` убрана зависимость `sherpa-onnx`. Локальный T-one в bb-плагине также удалён: резервный слой без пунктуации заменён явной ошибкой.

### Changed

- **Production-дефолт M5 не менялся:** Python/MLX-воркер остаётся на 0.22.0-линии; выпуск 0.23.0 — подготовка к отказу от T-one при следующем обновлении M5.

## [0.22.0] - 2026-12-17

MINOR: новая CLI-команда `audio-transcribe asr-worker`, новый контракт `/health` и событий сервиса, замер-гейт #107 и вывод `asr/live.py` из эксплуатации по #108.

### Added

- **Резидентный Rust-воркер ASR-сервиса (#107).** `audio-transcribe asr-worker --socket … --engine auto|gigaam|whisper` говорит по тому же Unix-socket JSON-lines протоколу, что Python-воркер: тёплые GigaAM-v4 ONNX / whisper.cpp, ответ `{"text", "engine"}`, те же тайминги и ошибки. `service/` не изменил HTTP-контракт, но `/health` теперь показывает `version`, `worker_kind`, `worker_cmd` и наблюдённый `engine`, а события `transcribe` пишут `engine`. Порог Silero VAD у воркера 0.25 (расширяет покрытие на шумных встречах с 48.7 до 71.5 с из 120) и тот же guard выдуманного текста, что у live. T-one в Rust нет: при недоступном движке — явная ошибка (`worker_start_failed` / HTTP 502), без молчаливой подмены.
- **Клиент сервиса в Rust читает многострочный `transcribeUrl` и резолвит конфиг как bb/прототип.** `Service::resolve` учитывает аргументы, `THUNDER_FORGE_ASR_URL`/`THUNDER_FORGE_ASR_TOKEN_FILE`, `~/.local/share/bb-thunder-forge/asr-service.json` (первый сервер, per-line token) и `bb plugin config thunder-forge --json`; отсутствующий token-файл даёт явную ошибку. Это закрывает пункт #108 про конфиг для `audio-transcribe live`.

### Changed

- **Замер-гейт #107: production-дефолт не переключён.** На Mac Studio M5 Rust GigaAM быстрее и лучше по пунктуации на коротких запросах (9/27/63/150 с: тёплый ответ 0.15/0.62/1.57/3.98 с против 0.46/1.27/3.76/10.21 с у Python/MLX; холодный старт 2.77–7.61 против 3.99 с), но на двух реальных шумных фрагментах встреч теряет текст (A: 249 против 862 знака; покрытие Silero VAD 71.5 с из 120; B: 447 против 641), whisper ближе (433/839), но тоже не паритетен на A; пик RSS до 7.0 ГБ. Python-воркер остаётся production-путём и rollback; подробная таблица — в README.
- **`audio-transcribe live` проверен как замена `asr/live.py` (#108), прототип удалён в bb-plugin-thunder-forge.** На M4 и M5 проверены файл, сервис, локальные GigaAM/whisper, многострочный конфиг и явные ошибки; на M5 нет устройства ввода, это зафиксировано.

## [0.21.9] - 2026-12-16

### Changed

- **Release bundle для M5 включает сервис и Python-пакет воркера.** `release.yml` собирает `audio-transcribe`, `audio-transcribe-service` и пакет `audio_transcribe` в один arm64-архив; CLI и сервис собираются с `--locked`. Это позволяет обновлять CLI, ASR-сервис и пакет воркера на Mac Studio M5 одной проверенной поставкой.
- **Публичное зеркало GitHub — allowlist и orphan-история.** `scripts/mirror-to-github.sh` переносит только исходники/сборку, санитизирует пути/хосты/имена, генерирует синтетическую parity-фикстуру для desktop-тестов, проверяет PII-скан и создаёт один чистый коммит вместо приватной истории. Старый публичный репозиторий требует отдельной очистки истории (force-push/пересоздание) с подтверждением владельца.

## [0.21.8] - 2026-12-15

### Fixed

- **`desktop/Cargo.lock` и `service/Cargo.lock` синхронизированы с `0.21.8` (#92 follow-up).** В выпуске `0.21.7` эти lockfiles остались на `0.21.6`, тогда как `rust/Cargo.lock` и `uv.lock` уже были `0.21.7`; теперь все версии и lockfiles сведены к `0.21.8`. В CI `cargo clippy --all-targets --locked` и `cargo test --locked` для rust, desktop и service не дают молча переписать lockfile.
- **Сторож согласованности версий.** Новый тест `tests/test_version_consistency.py` сверяет комментарий и значение по умолчанию в `install.sh`, `pyproject.toml`, `audio_transcribe.__version__`, `rust`/`desktop`/`service` `Cargo.toml` и заголовок `## [<версия>]` в `CHANGELOG.md`.
- **Уточнены формулировки 0.21.6 (#77, #83).** С `--no-align` пропускаются только `words[]`, которые добавляет выравниватель; слова, которые вернул whisper-движок, остаются. Правка `--resume false` относится к Rust-CLI `process`, Python-CLI по-прежнему пишет `.16k.wav` рядом с исходником.

## [0.21.7] - 2026-12-15

### Fixed

- **Установщик по умолчанию ставит актуальную версию (#84 follow-up).** `AUDIO_TRANSCRIBE_VERSION` в `install.sh` отставал на `0.21.4` из-за правки только строки комментария при прошлых релизах; теперь `install.sh` по умолчанию ставит `0.21.7`, как и остальные release-owned файлы.

## [0.21.6] - 2026-12-15

### Fixed

- **`--no-align` действительно отключает выравнивание слов (#77).** В `--split words` `attach_word_timings` вызывается только при `word_timings_enabled`: с `--no-align` в артефакт не добавляются `words[]`, которые строит выравниватель (слова, которые вернул whisper-движок, остаются), и не тратится время CTC-выравнивателя; ключ чекпойнта по-прежнему различает режимы. Добавлен тест `word_timings_follow_split_and_skip_align`.
- **Rust-CLI `process --resume false` не оставляет `<stem>.16k.wav` рядом с исходником (#83).** Рабочий файл препроцессинга всегда пишется в уникальный каталог под `state_dir/runs/` и удаляется после прогона (включая ошибку), а при `--keep-workdir` остаётся в рабочем каталоге прогона, не рядом с исходным аудио. Python-CLI путь не менялся: его `preprocess` по-прежнему пишет `.16k.wav` рядом с исходником. Добавлен тест `non_resume_run_keeps_16k_workspace_out_of_the_input_folder`.
- **`scripts/issue-new.sh` ставит все запрошенные метки и сверяет их в Gitea (#84).** `tea issues create` получает одну строку `-L` через запятую вместо повторяющегося флага, после создания скрипт читает метки тикета обратно и падает при расхождении.

## [0.21.5] - 2026-12-15

### Fixed

- **Строки транскрипта `process --full` и импорта используют легенду `Speaker A` (#98).** `format_meeting_note` в Rust и Python теперь передаёт легенду в `format_segment`, поэтому заметки `process --full`/импорта совпадают по форме меток с каноническими заметками Vault и `diarize`; `attribute`/`apply_speaker_mapping` перестают молча пропускать строки `SPEAKER_xx`. Parity-фикстуры перегенерированы, поведение `retime` и атрибуции на них проверено тестами.

## [0.21.4] - 2026-12-15

### Fixed

- **CI `pip-audit` зелёный (#97).** `filelock` поднят ограничением `>=4.3.0` и обновлён в `uv.lock`; оставшиеся advisory `torch 2.8.0` и `transformers 4.57.6` заблокированы требованиями WhisperX 3.8.6 (`torch~=2.8.0`, `huggingface-hub<1.0.0`) и явно перечислены в `.github/workflows/ci.yml` и `SECURITY.md` с условиями пересмотра.
- **Rust `diarize` не сдвигает метки спикеров и не оставляет `Unknown:` (#99, #100).** Сегмент без спикера в той же секунде теперь занимает свою строку и не отдаёт метку следующей реплике; пустой текст сегмента после диаризации даёт `[MM:SS] Speaker A:` без остаточного `Unknown:`. Предупреждение `--expected-speakers` приведено к Python-семантике, а текст транскрипта `diarize` закреплён тестом на побайтное совпадение с `process --full` по строкам без метки говорящего (#42/#93).

## [0.21.3] - 2026-12-15

### Fixed

- **CI: `ruff format --check` (#92).** Формат трёх Python-файлов (`attribution.py`, `stages/diarize_update.py`, `rust/tests/fixtures/parity/generate.py`) приведён к `ruff format`, иначе GitHub CI падал на шаге проверки формата после включения Rust-релиза. Локально `ruff check`, `ruff format --check`, `pytest` (481 passed, 1 skipped) чистые.

## [0.21.2] - 2026-12-15

### Fixed

- **Публичный CHANGELOG без приватного пути (#96).** Запись 0.21.1 сама называла домашний путь, поэтому PII-скан зеркала снова остановил публикацию; формулировка заменена, дерево тега v0.21.2 проходит скан.

## [0.21.1] - 2026-12-15

### Fixed

- **Публичные parity-фикстуры без приватных путей (#96).** `rust/tests/fixtures/parity/*` хранили абсолютный домашний путь в `audio_file`, поэтому PII-скан `scripts/mirror-to-github.sh` блокировал публичное зеркало GitHub и release workflow. `generate.py` теперь нормализует путь до `/meetings/audio/<file>`, фикстуры перегенерированы; parity-тесты и PII-скан проходят.

## [0.21.0] - 2026-12-15

### Added

- **Команда `diarize` над готовой заметкой (#42).** `audio-transcribe diarize <заметка.md> --audio-file <аудио> [--force]` считает polyvoice-диаризацию по существующему `.audio-data`, сохраняет текст транскрипта, добавляет спикеров, раздел `## Speakers`, маркер `diarization_ts` и `reanalyze: true`, обновляет `.audio-data`. Повторный запуск без `--force` отказывает, не пересчитывая модель. Это фаза 2 двухфазного контура watcher: фаза 1 (`process` без `--full`) остаётся валидной заметкой без спикеров.

### Changed

- **Rust-релиз и CI (#92).** Версии Rust-ядра, desktop, service и Python-пакета сведены к `0.21.0`; CI на macOS прогоняет `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` и `cargo test` для всех трёх крейтов; release workflow собирает macOS arm64 бинарь `audio-transcribe`, публикует tarball и SHA-256 рядом с Python-пакетом; добавлен `scripts/install-rust.sh` для установки из релиза или локального файла с проверкой версии и подписью.

Earlier development history and private fixtures are kept in the private repository.
