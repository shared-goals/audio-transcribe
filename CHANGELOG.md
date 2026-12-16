# Changelog

All notable changes to this project will be documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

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
