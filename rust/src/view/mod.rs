//! The window's view of the library: which recordings exist, and what one recording says.
//!
//! Reads only what the pipeline already wrote — a `type: meeting` note and its
//! `.audio-data/<stem>.json`, or a live session directory with its JSONL. Nothing here writes.

use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::attribution::{self, rendered_label};
use crate::format::speaker_letter;
use crate::markdown::{self, MeetingDoc};
use crate::yaml::Node;

mod media;
mod segments;

pub use media::{byte_range, Media};
pub use segments::{play_window, wav_seconds, SegmentLine};

/// Directory a live session keeps its text in, when it has no `.audio-data` artifact.
pub(crate) const SESSION_FILES: [&str; 2] = ["canon_blocks.jsonl", "chunks.jsonl"];

/// Which of the three kinds of recording a row is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Import,
    Live,
    Vault,
}

impl Source {
    pub fn as_str(&self) -> &'static str {
        match self {
            Source::Import => "import",
            Source::Live => "live",
            Source::Vault => "vault",
        }
    }
}

/// A directory to scan. When two roots hold the same stem, the first one wins.
#[derive(Debug, Clone)]
pub struct Root {
    pub dir: PathBuf,
    pub source: Source,
}

/// One row of the sidebar.
#[derive(Debug, Clone)]
pub struct Entry {
    pub stem: String,
    pub title: String,
    pub date: Option<String>,
    pub duration: Option<String>,
    pub source: Source,
    /// The note, or the session directory when the recording is a live one.
    pub note_path: PathBuf,

    /// Clusters declared in the note's `speakers` frontmatter.
    pub speakers: usize,
    /// `audio_file` from the note's frontmatter, kept so playback lookup never re-reads the note.
    pub audio_file: Option<String>,
    /// Where the recording actually is, resolved once per scan: playback and a re-run both need it.
    pub audio_path: Option<PathBuf>,
    /// The system track, when the session recorded one next to the microphone. A two-track
    /// session keeps its microphone in `audio.wav` and the tap in `system.wav`, so a reply has to
    /// be played from the file it was recognised from.
    pub system_path: Option<PathBuf>,
}

impl Entry {
    /// Directory the artifact lives in: a session entry points at its directory, a note at a file.
    pub fn base_dir(&self) -> &Path {
        if self.note_path.is_dir() {
            self.note_path.as_path()
        } else {
            self.note_path.parent().unwrap_or(Path::new("."))
        }
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "stem": self.stem,
            "title": self.title,
            "date": self.date,
            "duration": self.duration,
            "source": self.source.as_str(),
            "note_path": self.note_path.display().to_string(),
            "has_audio": self.audio_path.is_some(),
            "audio_path": self.audio_path.as_ref().map(|path| path.display().to_string()),
            "system_path": self.system_path.as_ref().map(|path| path.display().to_string()),
            "speakers": self.speakers,
        })
    }
}

/// Every recording under `roots`, newest first. A stem seen twice keeps its first root.
pub fn discover(roots: &[Root], audio_roots: &[PathBuf]) -> Vec<Entry> {
    let mut entries: Vec<Entry> = Vec::new();
    for root in roots {
        let Ok(items) = std::fs::read_dir(&root.dir) else {
            continue;
        };
        for item in items.flatten() {
            let path = item.path();
            let entry = if path.is_dir() {
                session_entry(&path, root.source)
            } else if path.extension().and_then(|value| value.to_str()) == Some("md") {
                note_entry(&path, root.source)
            } else {
                None
            };
            let Some(entry) = entry else {
                continue;
            };
            if entries.iter().any(|seen| seen.stem == entry.stem) {
                continue;
            }
            entries.push(entry);
        }
    }
    entries.sort_by_key(|entry| std::cmp::Reverse(order_key(entry)));
    for entry in &mut entries {
        entry.audio_path = resolve_audio(entry, audio_roots);
    }
    entries
}

/// Newest first: the date when the note has one, then the stem, which begins with a date.
fn order_key(entry: &Entry) -> (Option<String>, String) {
    (entry.date.clone(), entry.stem.clone())
}

fn note_entry(path: &Path, source: Source) -> Option<Entry> {
    let text = std::fs::read_to_string(path).ok()?;
    let doc = markdown::parse_meeting(&text).ok()?;
    // Older notes predate the `type` convention: only an explicit foreign type is rejected.
    if let Some(kind) = doc.frontmatter_value("type").and_then(Node::as_str) {
        if kind != "meeting" {
            return None;
        }
    }
    // Calendar cards are also `type: meeting` but carry no transcript artifact.
    let field = |name: &str| doc.frontmatter_value(name).and_then(Node::as_str);
    if field("audio_data").is_none() && field("audio_file").is_none() {
        return None;
    }
    let stem = path.file_stem()?.to_string_lossy().into_owned();
    let audio_file = field("audio_file").map(str::to_owned);
    let date = field("date")
        .map(str::to_owned)
        .or_else(|| stem_date(&stem));
    // The import stage titles a dated recording `{date} meeting`, so two meetings recorded on one
    // day would carry the same name; the file name is what tells them apart in the list.
    let auto_title = date.as_ref().map(|date| crate::format::auto_title(date));
    let title = match field("title") {
        Some(title) if Some(title) == auto_title.as_deref() => stem.clone(),
        Some(title) => title.to_owned(),
        None => stem.clone(),
    };
    Some(Entry {
        title,
        date,
        duration: field("duration").map(str::to_owned),
        speakers: doc
            .frontmatter_value("speakers")
            .and_then(Node::as_map)
            .map_or(0, Vec::len),
        stem,
        source,
        note_path: path.to_path_buf(),
        audio_file,
        audio_path: None,
        system_path: None,
    })
}

/// A live session: a directory the recorder filled, recognised by its text files.
fn session_entry(dir: &Path, source: Source) -> Option<Entry> {
    if !SESSION_FILES.iter().any(|name| dir.join(name).is_file()) {
        return None;
    }
    let stem = dir.file_name()?.to_string_lossy().into_owned();
    Some(Entry {
        title: session_title(dir).unwrap_or_else(|| stem.clone()),
        date: stem_date(&stem),
        duration: segments::wav_duration(&dir.join("audio.wav")),
        stem,
        source,
        note_path: dir.to_path_buf(),
        speakers: 0,
        // A live session keeps `audio.wav` in its own directory; `resolve_audio` looks there first.
        audio_file: None,
        audio_path: None,
        system_path: dir
            .join("system.wav")
            .is_file()
            .then(|| dir.join("system.wav")),
    })
}

/// The canon, or the draft while the canon is still being written: its first words name the row.
fn session_title(dir: &Path) -> Option<String> {
    ["canon.md", "draft.md"].iter().find_map(|name| {
        let text = std::fs::read_to_string(dir.join(name)).ok()?;
        text.lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .map(|line| line.chars().take(80).collect())
    })
}

/// `2026-11-10_09-41-21` → `2026-11-10`: the stamp live sessions and notes are named with.
/// The date a note carries in its own file name, read by the same parser that writes it.
///
/// Two parsers used to disagree: a name shape accepted by `format` could be rejected here, and the
/// list then showed a different label for the same note.
fn stem_date(stem: &str) -> Option<String> {
    crate::format::date_from_name(stem).map(|date| date.format("%Y-%m-%d").to_string())
}

/// Locate the original audio: a live session's own recording, then the audio roots by file name,
/// then the absolute path recorded in the note. Never invents a playback source.
pub fn resolve_audio(entry: &Entry, audio_roots: &[PathBuf]) -> Option<PathBuf> {
    let beside = entry.base_dir().join("audio.wav");
    if beside.is_file() {
        return Some(beside);
    }
    let recorded = match entry.audio_file.as_deref() {
        Some(recorded) => recorded.to_owned(),
        None => note_field(entry, "audio_file")?,
    };
    let name = Path::new(&recorded).file_name()?;
    for root in audio_roots {
        let candidate = root.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let absolute = PathBuf::from(recorded);
    absolute.is_file().then_some(absolute)
}

fn note_field(entry: &Entry, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(&entry.note_path).ok()?;
    let doc = markdown::parse_meeting(&text).ok()?;
    doc.frontmatter_value(name)
        .and_then(Node::as_str)
        .map(str::to_owned)
}

/// One recording as the window opens it: the row, its segments and the log version behind them.
#[derive(Debug, Clone)]
pub struct OpenRecording {
    pub entry: Entry,
    pub segments: Vec<SegmentLine>,
    pub duration_s: f64,
    /// Length of the tap's own file, when the session kept one: a system reply is clamped against
    /// its own recording, not against the microphone track.
    pub system_duration_s: Option<f64>,
    pub attribution_version: i64,
}

/// Read one recording. Segment timings come from the artifact itself, so opening never needs the
/// audio file; the caller resolves it separately through [`resolve_audio`].
pub fn open(entry: &Entry) -> Result<OpenRecording> {
    // Segments arrive in the order their ASR answered; a session's log interleaves two tracks.
    let mut segments = segments::load(entry)?;
    segments.sort_by(|left, right| left.start.total_cmp(&right.start));
    let from_segments = segments
        .iter()
        .fold(0.0_f64, |end, segment| end.max(segment.end));
    // A live session's own recording can be shorter than its clock: the chunker counts frames the
    // file may not hold. The player seeks inside the file, so the file decides the end.
    let from_audio = segments::wav_seconds(&entry.base_dir().join("audio.wav"));
    Ok(OpenRecording {
        entry: entry.clone(),
        segments,
        system_duration_s: entry
            .system_path
            .as_ref()
            .and_then(|path| segments::wav_seconds(path)),
        duration_s: from_audio.unwrap_or(from_segments),
        attribution_version: attribution::current_version(&attribution::log_path(
            &entry.note_path,
        ))?,
    })
}

/// The label the window shows: `[[actors/x|Имя]]` → `Имя`, `SPEAKER_00` → `Спикер A`.
pub fn display_label(label: &str) -> String {
    let trimmed = label.trim();
    let inner = match trimmed
        .strip_prefix("[[")
        .and_then(|value| value.strip_suffix("]]"))
    {
        Some(link) => link.split_once('|').map_or(link, |(_, name)| name).trim(),
        None => trimmed,
    };
    match inner
        .strip_prefix("SPEAKER_")
        .and_then(|index| index.parse::<usize>().ok())
    {
        Some(index) => format!("Спикер {}", speaker_letter(index)),
        None => inner.to_owned(),
    }
}

/// `(slug, name)` from the Vault's actor cards; cards without `type: actor` or a name are skipped.
pub fn list_actors(dir: &Path) -> Vec<(String, String)> {
    let mut actors: Vec<(String, String)> = Vec::new();
    let Ok(items) = std::fs::read_dir(dir) else {
        return actors;
    };
    for item in items.flatten() {
        let path = item.path();
        if path.extension().and_then(|value| value.to_str()) != Some("md") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(doc) = markdown::parse_meeting(&text) else {
            continue;
        };
        if doc.frontmatter_value("type").and_then(Node::as_str) != Some("actor") {
            continue;
        }
        let name = ["full_name", "name"]
            .iter()
            .find_map(|key| doc.frontmatter_value(key).and_then(Node::as_str))
            .map(str::trim)
            .unwrap_or_default();
        let Some(slug) = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
        else {
            continue;
        };
        if !name.is_empty() {
            actors.push((slug, name.to_owned()));
        }
    }
    actors.sort_by_key(|(_, name)| name.to_lowercase());
    actors
}

pub(crate) fn note_doc(entry: &Entry) -> Option<MeetingDoc> {
    let text = std::fs::read_to_string(&entry.note_path).ok()?;
    markdown::parse_meeting(&text).ok()
}

pub(crate) fn speaker_labels(doc: &MeetingDoc) -> Vec<(String, Node)> {
    doc.frontmatter_value("speakers")
        .and_then(Node::as_map)
        .cloned()
        .unwrap_or_default()
}

pub(crate) fn label_of(speaker: &str, speakers: &[(String, Node)]) -> String {
    display_label(&rendered_label(speaker, speakers))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_note(dir: &Path, stem: &str, extra: &str) {
        std::fs::create_dir_all(dir.join(".audio-data")).expect("dirs");
        let note = format!(
            "---\ntype: meeting\ntitle: {stem}\ndate: '2026-01-01'\nduration: '01:00'\naudio_data: .audio-data/{stem}.json\n{extra}speakers:\n  SPEAKER_00: Speaker A\n  SPEAKER_01: Speaker B\n---\n\n## Transcript\n\n[00:01] Speaker A: раз\n"
        );
        std::fs::write(dir.join(format!("{stem}.md")), note).expect("note");
        std::fs::write(
            dir.join(format!(".audio-data/{stem}.json")),
            r#"{"segments": [{"start": 1.0, "end": 4.0, "text": "раз", "speaker": "SPEAKER_00"}]}"#,
        )
        .expect("artifact");
    }

    #[test]
    fn discover_keeps_the_first_root_for_a_duplicate_stem() {
        let directory = tempfile::tempdir().expect("tempdir");
        let imports = directory.path().join("imports");
        let vault = directory.path().join("vault/meetings");
        write_note(&imports, "2026-01-01_one", "");
        write_note(&vault, "2026-01-01_one", "");
        write_note(&vault, "2026-01-02_two", "");
        let roots = [
            Root {
                dir: imports.clone(),
                source: Source::Import,
            },
            Root {
                dir: vault.clone(),
                source: Source::Vault,
            },
        ];
        let entries = discover(&roots, &[]);
        assert_eq!(entries.len(), 2, "the duplicate stem is not listed twice");
        assert_eq!(entries[0].stem, "2026-01-02_two", "newest first");
        let duplicate = entries
            .iter()
            .find(|entry| entry.stem == "2026-01-01_one")
            .expect("duplicate");
        assert_eq!(duplicate.source, Source::Import, "the first root wins");
        assert_eq!(duplicate.note_path, imports.join("2026-01-01_one.md"));
        assert_eq!(duplicate.speakers, 2);
        assert!(duplicate.audio_path.is_none(), "no audio file anywhere");
    }

    #[test]
    fn a_note_titled_by_its_date_is_listed_under_its_file_name() {
        let directory = tempfile::tempdir().expect("tempdir");
        let imports = directory.path().join("imports");
        std::fs::create_dir_all(&imports).expect("dirs");
        for stem in [
            "2026-11-26_15-43-32_dir-vacations-planning",
            "2026-11-26_17-04-06_demo",
        ] {
            std::fs::write(
                imports.join(format!("{stem}.md")),
                format!(
                    "---\ntype: meeting\ntitle: 2026-11-26 meeting\ndate: '2026-11-26'\naudio_file: /tmp/{stem}.mp3\n---\n\n## Transcript\n"
                ),
            )
            .expect("note");
        }
        let roots = [Root {
            dir: imports.clone(),
            source: Source::Import,
        }];
        let entries = discover(&roots, &[]);
        let titles: Vec<&str> = entries.iter().map(|entry| entry.title.as_str()).collect();
        assert_eq!(
            titles,
            [
                "2026-11-26_17-04-06_demo",
                "2026-11-26_15-43-32_dir-vacations-planning"
            ],
            "two meetings of one day keep their own file names"
        );
    }

    #[test]
    fn discover_lists_a_live_session_directory() {
        let directory = tempfile::tempdir().expect("tempdir");
        let live = directory.path().join("live");
        let session = live.join("2026-11-10_09-41-21");
        std::fs::create_dir_all(&session).expect("session");
        std::fs::write(session.join("draft.md"), "привет, мир\n").expect("draft");
        std::fs::write(
            session.join("chunks.jsonl"),
            "{\"at_s\": 1.5, \"audio_s\": 2.0, \"text\": \"привет, мир\"}\n",
        )
        .expect("chunks");
        std::fs::write(session.join("audio.wav"), b"RIFF").expect("audio");
        let entries = discover(
            &[Root {
                dir: live,
                source: Source::Live,
            }],
            &[],
        );
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert_eq!(entry.stem, "2026-11-10_09-41-21");
        assert_eq!(entry.title, "привет, мир");
        assert_eq!(entry.date.as_deref(), Some("2026-11-10"));
        assert!(entry.audio_path.is_some());
        assert_eq!(entry.note_path, session);
    }

    #[test]
    fn resolve_audio_prefers_a_root_then_the_recorded_absolute_path() {
        let directory = tempfile::tempdir().expect("tempdir");
        let meetings = directory.path().join("meetings");
        let recordings = directory.path().join("Movies");
        std::fs::create_dir_all(&meetings).expect("dirs");
        std::fs::create_dir_all(&recordings).expect("dirs");
        let recorded = directory.path().join("elsewhere").join("talk.m4a");
        std::fs::create_dir_all(recorded.parent().expect("parent")).expect("dirs");
        std::fs::write(&recorded, b"x").expect("audio");
        write_note(
            &meetings,
            "2026-01-01_one",
            &format!("audio_file: {}\n", recorded.display()),
        );
        let entry = discover(
            &[Root {
                dir: meetings.clone(),
                source: Source::Vault,
            }],
            std::slice::from_ref(&recordings),
        )
        .remove(0);
        assert_eq!(resolve_audio(&entry, &[]), Some(recorded), "absolute path");
        std::fs::write(recordings.join("talk.m4a"), b"x").expect("copied");
        assert_eq!(
            resolve_audio(&entry, std::slice::from_ref(&recordings)),
            Some(recordings.join("talk.m4a")),
            "a configured root wins over the recorded path"
        );
    }

    #[test]
    fn display_label_strips_links_and_names_acoustic_clusters() {
        assert_eq!(
            display_label("[[actors/volynova|Волынова Юлия]]"),
            "Волынова Юлия"
        );
        assert_eq!(
            display_label("[[meetings/2026-11-12_x]]"),
            "meetings/2026-11-12_x"
        );
        assert_eq!(display_label("Speaker A"), "Speaker A");
        assert_eq!(display_label(" — "), "—");
        assert_eq!(display_label("SPEAKER_00"), "Спикер A");
        assert_eq!(display_label("SPEAKER_01"), "Спикер B");
        assert_eq!(display_label("SPEAKER_26"), "Спикер AA");
        assert_eq!(display_label("UNKNOWN"), "UNKNOWN");
    }

    #[test]
    fn list_actors_reads_cards_only() {
        let directory = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            directory.path().join("volynova.md"),
            "---\ntype: actor\nfull_name: Волынова Юлия\nactor_type: person\n---\n\nкарточка\n",
        )
        .expect("card");
        std::fs::write(
            directory.path().join("notes.md"),
            "---\ntype: note\nname: Заметка\n---\n",
        )
        .expect("note");
        std::fs::write(
            directory.path().join("nameless.md"),
            "---\ntype: actor\n---\n",
        )
        .expect("empty");
        assert_eq!(
            list_actors(directory.path()),
            vec![("volynova".to_owned(), "Волынова Юлия".to_owned())]
        );
        assert!(list_actors(&directory.path().join("absent")).is_empty());
    }

    /// A two-track session keeps the tap in `system.wav`: the player needs that path, or a system
    /// reply is played from the microphone file at a moment that belongs to another track.
    #[test]
    fn only_a_session_with_a_system_track_reports_its_path() {
        let directory = tempfile::tempdir().expect("tempdir");
        std::fs::write(directory.path().join("audio.wav"), b"RIFF").expect("audio");
        std::fs::write(directory.path().join("chunks.jsonl"), "").expect("chunks");

        let without = session_entry(directory.path(), Source::Live).expect("entry");
        assert!(without.system_path.is_none());

        std::fs::write(directory.path().join("system.wav"), b"RIFF").expect("system");
        let with = session_entry(directory.path(), Source::Live).expect("entry");
        assert_eq!(
            with.system_path.as_deref(),
            Some(directory.path().join("system.wav").as_path())
        );
    }
}
