# audio-transcribe (Rust)

Rust-порт `audio-transcribe`. Срезы #17–#20: не-ML половина (очередь, чекпойнты, заметка,
атрибуция, CLI, декодирование аудио), ASR на whisper.cpp с таймингами слов через DTW и диаризация
на sherpa-onnx с точным числом спикеров (`polyvoice` — fallback). Эмбеддинги базы голосов (#21) ещё не входят.

Python остаётся рабочим путём: `.audio-data`, `~/.audio-transcribe/jobs.sqlite3`, `runs/`,
`history.json`, `.attribution/*.jsonl`, база голосов — общий формат, не второй экземпляр.

## Сборка и проверки

```bash
cd rust
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Крейт `sherpa-onnx` 2.0.4 статически линкуется из prebuilt-архива k2-fsa для вашей платформы; при первой сборке `build.rs` скачивает его из GitHub releases (`sherpa-onnx-v<версия>-osx-arm64-static-lib.tar.bz2` для macOS arm64, sha256 `9ad41dac6b0dec78a6750a494eb596c9eadce91e0f232bfe1b361b1ced7cd25e`). Для офлайн-сборки скачайте этот архив заранее и укажите путь к каталогу с ним, либо распакуйте и укажите `lib/` с `.a` файлами:

```bash
SHERPA_ONNX_ARCHIVE_DIR=/path/to/archives cargo build --release
# или
SHERPA_ONNX_LIB_DIR=/path/to/sherpa-onnx/lib cargo build --release
```

Внешних `.dylib` у sherpa-onnx в релизном бинаре нет — все C++-библиотеки и onnxruntime линкуются статически.

Паритет с Python проверяется на трёх реальных `.audio-data`: `cargo test --test parity`.
Фикстуры пересобираются из Python-реализации:

```bash
uv run python rust/tests/fixtures/parity/generate.py
```

## Установка релизного бинаря

Rust-CLI публикуется в GitHub release вместе с Python-пакетом: `audio-transcribe-<версия>-aarch64-apple-darwin.tar.gz` и `.sha256`. Установить последний релиз или конкретную версию:

```bash
scripts/install-rust.sh
scripts/install-rust.sh --version 0.21.0
scripts/install-rust.sh --from audio-transcribe-0.21.0-aarch64-apple-darwin.tar.gz
```

По умолчанию бинарь ставится в `~/.local/bin/audio-transcribe` (переопределяется `--dir` / `AUDIO_TRANSCRIBE_INSTALL_DIR`); скачанный архив сверяется с `.sha256`, на macOS бинарь подписывается ad-hoc, повторная установка той же версии ничего не делает без `--force`. Версия бинаря сверяется с запрошенной.

## ASR

Для Rust-воркера (`asr-worker`) и `process --backend gigaam` дефолт — **GigaAM Multilingual v2 ru+en** (`transcribe-cpp`, GGUF Q8_0 на Metal) из `~/.audio-transcribe/models/gigaam-multilingual-v2-ruen/`:

```bash
scripts/install-gigaam-ml-model.sh          # pinned URL + размер + sha256, ставит GGUF локально
audio-transcribe asr-worker --engine gigaam --socket /tmp/asr.sock
```

Вариант `-ruen-` GGUF держит усреднённый эмбеддинг `(E_ru + E_en)/2` в слоте `"ru"`, поэтому движок всегда передаёт в `RunOptions.language` значение `"ru"`. Fallback: GigaAM-v4 ONNX (`--engine gigaam-v4` или автоматически при отсутствии GGUF в режиме `gigaam`), затем whisper.cpp (`--engine whisper` или в режиме `auto`). Модели берутся только из локального каталога — в рантайме ничего не скачивается:

```bash
~/.audio-transcribe/models/gigaam-multilingual-v2-ruen/gigaam-multilingual-v2-ruen-e2e-rnnt-Q8_0.gguf
```

```bash
~/.audio-transcribe/models/ggml-large-v3.bin          # полные f16 веса, их выбирает первым
~/.audio-transcribe/models/ggml-large-v3-q5_0.bin     # квантованный запас для машин с малой памятью
~/.audio-transcribe/models/ggml-silero-v5.1.2.bin     # VAD для нарезки блоков
~/.audio-transcribe/terms.txt                         # термины для initial_prompt
```

`--model-path` и `--terms` переопределяют пути whisper-моделей. Промпт передаётся только `large-v2`; если первый
проход зацикливается (серия одинаковых реплик, повтор шестиграммы, повтор фразы от четырёх слов),
проход повторяется без промпта — иначе шумное начало записи превращается в повтор собственного
прайминга.

### GigaAM-v4 через ONNX (по умолчанию) и whisper.cpp (запас)

`--backend gigaam` — основной путь, когда установлен экспорт модели; `--backend whisper-cpp`
остаётся рабочим запасным движком. Окно и CLI выбирают `gigaam` автоматически, если каталог ниже
на месте; при ошибке загрузки графов CLI откатывается на whisper, а не теряет запись.

```bash
~/.audio-transcribe/models/gigaam-v4/rnnt_encoder.onnx    # энкодер + обе головы (953 МБ)
~/.audio-transcribe/models/gigaam-v4/rnnt_advance.onnx    # RNN-T декодирование внутри графа
~/.audio-transcribe/models/gigaam-v4/pieces_e2e.json      # таблица кусков для детокенизации
~/.audio-transcribe/models/gigaam-v4/libonnxruntime.dylib # ONNX Runtime рядом с графами
```

Словарь записи и хотворды к GigaAM не применяются: у неё свои пунктуация и регистр, промпта нет.
Подстановки (`<stem>.corrections.yaml`, `--corrections`) работают как обычно — это стадия после ASR.
Диаризация не зависит от бэкенда: она считается по аудио и размечает сегменты любого движка.

### Тайминги слов для движка без таймингов

`--split words` режет текст на смене говорящего по таймингам слов. У whisper.cpp они свои
(DTW), у GigaAM их нет: экспорт несёт весь цикл RNN-T-декодирования, `head_outputs` имеет
размерность 320 (ширина энкодера), а таблица кусков — 1024 записи, так что логитов по кадрам
в графах не остаётся. Для таких движков работает локальный CTC-выравниватель:

```bash
~/.audio-transcribe/models/aligner-ru/model_int8.onnx   # wav2vec2 large xlsr-53 russian, int8, 317 МБ
~/.audio-transcribe/models/aligner-ru/vocab.json        # 39 символов, `|` — разделитель слов
```

Скачивается один раз (публичный вес, без токена), в рантайме сеть не нужна. Кадр = 20 мс
(свёртки 5×2×2×2×2×2×2 при 16 кГц). Точность против whisper DTW на 81-секундной записи:
медиана 70 мс, 90-й перцентиль 170 мс. Без каталога `aligner-ru` `words` тихо работает как
`blocks` — молча подставлять чужие границы он не будет.

### Денойз копии для ASR

`process` и импорт в окне по умолчанию прогоняют копию записи через цепочку `arnndn=m=~/.audio-transcribe/models/rnnoise/std.rnnn,loudnorm=I=-20:TP=-2:LRA=11`; выключается `--denoise false`. Веса RNNoise — один файл 293 КБ (BSD-3, из `richardpl/arnndn-models`), скачивается один раз, в рантайме ничего не тянется:

```bash
mkdir -p ~/.audio-transcribe/models/rnnoise
curl -sL -o ~/.audio-transcribe/models/rnnoise/std.rnnn \
  https://raw.githubusercontent.com/richardpl/arnndn-models/master/std.rnnn
```

Без этого файла цепочка деградирует к встроенному в ffmpeg `highpass=f=90,afftdn=nf=-25,loudnorm=…` и говорит об этом в stderr — молчаливой подмены нет.

Замер на трёх трёхминутных срезах телефонной записи `61.m4a` (полоса до 4 кГц, SNR 9,5 дБ) прогоном самого `process`, слов и знаков на 1000:

| срез | как есть | дефолт (`arnndn` + loudnorm) |
|---|---|---|
| 5:00 | 141 / 290,8 | **197 / 319,8** |
| 45:00 | 292 / 277,4 | **338 / 272,2** |
| 70:00 | 199 / 276,4 | **212 / 353,8** |

До переключения дефолтом был `afftdn`: 180 / 244,4, 349 / 277,9 и **160** / 325,0 — на третьем срезе он терял пятую часть слов, RNNoise не теряет. WER без вычитанного эталона не считается (#23), поэтому выигрыш здесь — «модель слышит больше речи и ставит больше знаков», а не измеренная точность.

`loudnorm` в цепочке обязателен: денойзер снижает уровень, и без восстановления детектор речи теряет тихие реплики (23 реплики против 44 на измеренном срезе). Исходный файл не перезаписывается; флаг входит в ключ чекпойнта.

`--save-clean` дополнительно кладёт очищенную 16-кГц копию рядом с заметкой как `<stem>.clean.wav` — ту самую запись, которую слышала модель, чтобы её можно было прослушать. Окно сохраняет её при каждом импорте, в том числе когда препроцессинг взят из кэша. Копия начинается с первого сэмпла модели, а не записи: ведущая тишина обрезана, поэтому сверяя реплику по времени, вычтите `timing_offset_s` из заметки.

### Нарезка блоков

`process` режет запись на речевые блоки (silero VAD, не длиннее 15 с) и распознаёт каждый блок отдельным проходом. Один длинный проход whisper.cpp уходит в строчные «простыни»: на записи 4:36 (demo-meeting) он дал 0 знаков и 0 заглавных на 1000 слов против 249 знаков и 48 заглавных у прод-пути, который режет окна по 30 с; те же 15-секундные блоки дали на ней 338 знаков и 59 заглавных. Потолок блока замерен на записи 4:26 (demo): 30 с → 124 знака на 1000, 20 с → 159, 15 с → 194. Слова по трём эталонам: −7,5 % и −8,4 % от прод-пути (в баре 10 %), на короткой записи 1:25 — −12,8 %, то есть за баром. Без модели silero блоки режутся по паузам (5 с речи, пауза 0,2 с, потолок 15 с) и это видно предупреждением в stderr, а не молчаливой заменой. Третий режим нарезки — принудительные окна по 15 с (`BLOCK_MAX_S`): включается, когда ни VAD, ни паузы не нашли речи, но доля громких кадров длиной 0,1 с не меньше `LOUD_SHARE = 0,02` (2 % записи), где громкий кадр — тот, чей пик выше порога тишины `SILENCE_THRESHOLD ≈ 0,0178` (−35 дБ из `audio.rs`). Один щелчок даёт 1 кадр из 400 на сорока секундах (0,25 %) и остаётся тишиной. Выдуманный текст на файловом пути судят два правила с разными областями: `live::has_invention_marker` (четыре фиксированные фразы — «Продолжение следует…», «субтитры сделал», «редактор субтитров», `dimatorzok`) — по строке whisper, а `live::too_dense` (плотность больше `MAX_CHARS_PER_SECOND = 40` знаков в секунду) — по блоку. Плотность на строке удаляла короткие реальные реплики, а маркер на блоке уносил все пятнадцать секунд настоящей речи. Правило сужает выдумку, но не убирает её: концовки вне списка маркеров («Спасибо за просмотр!») до заметки доходят, а порог плотности `MAX_CHARS_PER_SECOND = 40` пропускает до ~600 знаков в пятнадцатисекундном куске — он ловит только явные циклы.

Это меняет решение #16: VAD здесь работает как нарезка блоков, а не только как обрезка тишины. Замер 25.11 (VAD против RMS на срезе 300–600 с через сервис на chez) остаётся в силе для канона live-сеансов и не отменяется.

## Диаризация

Дефолт — `sherpa-onnx` (pyannote segmentation 3.0 + WeSpeaker ResNet34-LM embeddings, fast clustering). Модели ставятся отдельным скриптом с pinned URL и проверкой sha256; в рантайме сеть не используется:

```bash
scripts/install-sherpa-diar-models.sh          # ставит в ~/.audio-transcribe/models/sherpa-diar
scripts/install-sherpa-diar-models.sh --check  # только проверка sha256 локальных файлов
~/.audio-transcribe/models/sherpa-diar/segmentation-3.0.onnx
~/.audio-transcribe/models/sherpa-diar/wespeaker_resnet34_LM.onnx

audio-transcribe process input.m4a -o out/ --full --speakers 2
audio-transcribe diarize meetings/note.md --speakers 2 --force
```

`--speakers N` передаётся в `FastClusteringConfig.num_clusters` и даёт **ровно N** кластеров; без `--speakers` ставится `num_clusters = -1` (авто-режим, порог `threshold = 0.5`). Кластеры не растворяются гигиеной, когда задан точный `--speakers`; без подсказки кластеры короче 30 с (или 2 % речи) переходят к ближайшему спикеру.

Прежний движок `polyvoice` (VBx) остаётся запасным: выбирается флагом `--diarizer polyvoice` у `diarize`/`process` или переменной `AUDIO_TRANSCRIBE_DIARIZER=polyvoice`. У него `max_speakers` — только потолок кластеризации, поэтому на длинных встречах он может схлопывать голоса. Его модели лежат в `~/.audio-transcribe/models/polyvoice/` (`powerset_int8.onnx`, `resnet34_int8.onnx`, `plda_*.npy`, 8 файлов).

## Команды

```bash
audio-transcribe process input.m4a -o out/            # ASR + заметка (диаризация — #20)
audio-transcribe process input.m4a -o out/ --denoise false   # A/B без денойза
audio-transcribe process input.m4a -o out/ --save-clean       # плюс <stem>.clean.wav для прослушивания
audio-transcribe retime note.md --dry-run             # вернуть обрезанную ведущую тишину
audio-transcribe stats -n 5
audio-transcribe learn corrected.md --original result.json
audio-transcribe attribute note.md --speaker SPEAKER_00 --label "[[actors/x|X]]"
```

`process` пишет `.audio-data/<stem>.json` и заметку тем же `format_meeting_note`, что Python:
`segments[]` с `start`/`end`/`text` и `words[]` из DTW, тайминги сдвинуты на обрезанную ведущую
тишину и записаны в `timing_offset_s`.

## Окно: библиотека, просмотр, импорт, запись

`desktop/` — окно Tauri, одно приложение на четыре режима. Слева библиотека записей (`library()`), справа просмотр: таблица «время · спикер · текст», плеер с двумя режимами («только реплика» и «продолжать по транскрипту»), правка спикера версией, `⚠` на репликах с эвристическими границами. Кнопки в шапке открывают импорт файла и живую запись.

Корни записей — `~/.audio-transcribe/imports/` (импорт), `~/.audio-transcribe/live/` (сеансы) и, если он указан, Vault. Vault не обязателен: без него окно работает и спикеров правит версиями заметки, а карточки акторов и кнопка «в Vault» появляются только когда он есть. Сеанс записи пока живёт как `draft.md` + `chunks.jsonl` (+ `canon_blocks.jsonl` после `finish`) и открывается тем же экраном просмотра; превращение сеанса в полноценную заметку `note.md` ещё не сделано.

```bash
# ~/.audio-transcribe/window.json — всё необязательное
{"vault": "~/…/knowledge", "audio_roots": ["~/Movies"]}
```

Аудио отдаётся окну своим протоколом `media://localhost/<token>` с byte-range (206), поэтому часовой файл начинает играть без чтения целиком и без файлового scope у webview. Паддинг окна реплики (±0,2 с) считается в ядре, не в JS. Импорт пишет в `~/.audio-transcribe/imports/` и остаётся полностью офлайновым; после прогона заметка сразу открывается в просмотре, а в Vault она попадает отдельной кнопкой и без перезаписи уже существующего файла. Копируются заметка, `.audio-data` и `.attribution`; аудио не копируется — Vault это git, а `audio_file` во frontmatter указывает на оригинал, который окно находит через `audio_roots`.

```bash
cd desktop && cargo build --release
./target/release/audio-transcribe-desktop   # окно; mic и системный звук — как в CLI live
```

## Установка на MacBook Air M1 (8 ГБ)

Собирается на любой Apple Silicon машине, переносится как бинарь — на самой M1 тулчейн не нужен.

```bash
# с машины сборки
rsync -a rust/target/release/audio-transcribe macbook-air-m1:.local/bin/
rsync -a desktop/target/release/audio-transcribe-desktop \
  /tmp/audio-transcribe.app/Contents/MacOS/audio-transcribe
codesign --force --deep -s - /tmp/audio-transcribe.app
rsync -a /tmp/audio-transcribe.app macbook-air-m1:Applications/
rsync -a ~/.audio-transcribe/models/ggml-large-v3.bin \
  ~/.audio-transcribe/models/ggml-silero-v5.1.2.bin \
  ~/.audio-transcribe/models/polyvoice macbook-air-m1:.audio-transcribe/models/
```

Замер на M1: 4:26 записи — 126 с (RTF 0,47 против 0,32 на M4), пик RSS 3,76 ГБ, прогон с мёртвыми
прокси и `HF_HUB_OFFLINE=1` проходит. Модель полная f16 (3,1 ГБ): квантованные веса остаются
запасом, но `resolve_model` предпочитает полные.
