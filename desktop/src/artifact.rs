//! One recording's own files, and the whole-recording operations the window makes on them.
//!
//! A recording is either a note — `<stem>.md` with its `.audio-data`, its `.attribution` log and the
//! cleaned copy — or a live session directory that holds the recording itself. Both move whole:
//! into the trash, or into the Vault. Nothing here deletes a recording outright.

use std::path::{Path, PathBuf};

use audio_transcribe::view;
use serde_json::{json, Value};

/// One recording, named by its stem and the directory it lives in.
pub(crate) struct Artifact {
    stem: String,
    base: PathBuf,
    kind: Kind,
}

/// What a recording is made of: a note-shaped artifact, or a live session directory.
pub(crate) enum Kind {
    Note,
    Session,
}

impl Artifact {
    /// The artifact the library scan points at: a session directory, or a note beside its data.
    pub(crate) fn of(entry: &view::Entry) -> Self {
        Self {
            stem: entry.stem.clone(),
            base: entry.base_dir().to_path_buf(),
            kind: if entry.note_path.is_dir() {
                Kind::Session
            } else {
                Kind::Note
            },
        }
    }

    /// A note the import road is about to write: the library has no note for this stem yet.
    pub(crate) fn import(stem: &str, imports: &Path) -> Self {
        Self {
            stem: stem.to_string(),
            base: imports.to_path_buf(),
            kind: Kind::Note,
        }
    }

    /// A live session by its directory; the recording is the directory itself.
    pub(crate) fn session(dir: &Path) -> Self {
        Self {
            stem: dir
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or_default()
                .to_string(),
            base: dir.to_path_buf(),
            kind: Kind::Session,
        }
    }

    /// The note itself, or the session directory that plays its part.
    pub(crate) fn note(&self) -> PathBuf {
        match self.kind {
            Kind::Note => self.base.join(format!("{}.md", self.stem)),
            Kind::Session => self.base.clone(),
        }
    }

    /// The segments the note was built from.
    pub(crate) fn data(&self) -> Option<PathBuf> {
        match self.kind {
            Kind::Note => Some(
                self.base
                    .join(".audio-data")
                    .join(format!("{}.json", self.stem)),
            ),
            Kind::Session => None,
        }
    }

    /// The attribution log the note's versions are appended to.
    pub(crate) fn log(&self) -> Option<PathBuf> {
        match self.kind {
            Kind::Note => Some(
                self.base
                    .join(".attribution")
                    .join(format!("{}.jsonl", self.stem)),
            ),
            Kind::Session => None,
        }
    }

    /// The cleaned copy the operator can listen to.
    pub(crate) fn clean(&self) -> Option<PathBuf> {
        match self.kind {
            Kind::Note => Some(self.base.join(format!("{}.clean.wav", self.stem))),
            Kind::Session => None,
        }
    }

    /// Everything the recording owns, in the order it is parked: the note first, then the rest.
    pub(crate) fn files(&self) -> Vec<PathBuf> {
        let mut files = vec![self.note()];
        files.extend(
            [self.data(), self.log(), self.clean()]
                .into_iter()
                .flatten(),
        );
        files
    }

    /// The one message a recording with nothing on disk gets, from a delete and a copy alike.
    pub(crate) fn no_artifacts(&self) -> String {
        format!("у записи {} нет артефактов для удаления", self.stem)
    }

    /// Move the whole recording into `<trash_root>/<stem>-<label><stamp>/`; `None` when the
    /// recording has nothing on disk to park.
    ///
    /// The note goes first: if it cannot move, nothing else does, so a half artifact never leaves
    /// the library. Every attempt is reported instead of aborting on the first failure.
    pub(crate) fn park(&self, trash_root: &Path, label: &str) -> Result<Option<Value>, String> {
        let present = match self.kind {
            Kind::Note => self.note().is_file(),
            Kind::Session => self.base.is_dir(),
        };
        if !present {
            return Ok(None);
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0);
        let target = trash_root.join(format!("{}-{label}{stamp}", self.stem));
        std::fs::create_dir_all(&target).map_err(|error| error.to_string())?;
        let note = self.note();
        let (mut moved, mut failed) = (Vec::new(), Vec::new());
        // Where each artifact came from, so a stopped run can put it back (`restore`).
        let mut pairs: Vec<Value> = Vec::new();
        for path in self.files() {
            if !path.exists() {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("artifact");
            let to = target.join(name);
            let outcome = std::fs::rename(&path, &to).or_else(|_| {
                // A directory cannot be renamed across volumes; copy then remove.
                let copied = if path.is_dir() {
                    copy_tree(&path, &to)
                } else {
                    std::fs::copy(&path, &to).map(|_| ())
                };
                copied.and_then(|_| {
                    if path.is_dir() {
                        std::fs::remove_dir_all(&path)
                    } else {
                        std::fs::remove_file(&path)
                    }
                })
            });
            match outcome {
                Ok(()) => {
                    pairs.push(
                        json!({"from": path.display().to_string(), "to": to.display().to_string()}),
                    );
                    moved.push(to.display().to_string());
                }
                Err(error) => {
                    failed.push(format!("{}: {error}", path.display()));
                    if path == note {
                        break;
                    }
                }
            }
        }
        if moved.is_empty() {
            let detail = failed.join("; ");
            // Nothing landed: the folder this attempt created would sit in the trash forever.
            let _ = std::fs::remove_dir(&target);
            return Err(if detail.is_empty() {
                self.no_artifacts()
            } else {
                format!("ничего не переместилось: {detail}")
            });
        }
        Ok(Some(json!({
            "trash": target.display().to_string(),
            "moved": moved,
            "pairs": pairs,
            "failed": failed,
        })))
    }

    /// Put a parked recording back where it came from, after a run that never produced a note.
    ///
    /// `park` reports every move as `{"from", "to"}`; a stopped run undoes them in reverse so the
    /// library keeps the transcript the operator already had.
    pub(crate) fn restore(parked: &Value) -> Vec<String> {
        let mut failed = Vec::new();
        let Some(moved) = parked.get("pairs").and_then(Value::as_array) else {
            return failed;
        };
        for entry in moved.iter().rev() {
            let (Some(from), Some(to)) = (
                entry.get("from").and_then(Value::as_str),
                entry.get("to").and_then(Value::as_str),
            ) else {
                continue;
            };
            if let Some(parent) = Path::new(from).parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Err(error) = std::fs::rename(to, from) {
                failed.push(format!("{from}: {error}"));
            }
        }
        // An empty folder named after the recording looks like a lost note; `remove_dir` refuses one
        // that still holds something.
        if let Some(trash) = parked.get("trash").and_then(Value::as_str) {
            let _ = std::fs::remove_dir(trash);
        }
        failed
    }

    /// Put the parked recording back after a run that wrote no note of its own.
    ///
    /// A run that did write its note keeps it: the previous copy waits in the trash instead of
    /// overwriting the result the operator asked for (#89). Returns the failures and, when the
    /// parked copy stayed in the trash, the folder it stayed in — that is what the message has to
    /// name.
    pub(crate) fn undo_failed(&self, parked: Option<&Value>) -> (Vec<String>, Option<String>) {
        if self.note().is_file() {
            let trash = parked
                .and_then(|parked| parked.get("trash"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            return (Vec::new(), trash);
        }
        (parked.map(Self::restore).unwrap_or_default(), None)
    }

    /// Copy the recording into the Vault, so the note reaches the canonical store.
    ///
    /// Two copies of one note is worse than none: the library dedupes by stem and would keep showing
    /// this import while the Vault copy drifted. The local copy is parked by the same rule the
    /// delete uses, so the volume fallback and the note-first rule apply here too; a failure here is
    /// a warning, because the Vault copy already succeeded.
    // Named after the command it serves; the recording is read again after the copy, so `&self`.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn into_vault(&self, vault: &Path, trash_root: &Path) -> Result<Value, String> {
        let meetings = vault.join("meetings");
        let mut copied: Vec<String> = Vec::new();
        let note_target = meetings.join(format!("{}.md", self.stem));
        if note_target.exists() {
            return Err(format!(
                "в Vault уже есть {}.md: правки в Vault не перезаписываю",
                self.stem
            ));
        }
        std::fs::create_dir_all(&meetings).map_err(|error| error.to_string())?;
        std::fs::copy(self.note(), &note_target)
            .map_err(|error| format!("заметка не скопировалась: {error}"))?;
        copied.push(note_target.display().to_string());
        for (from, to) in [
            (
                self.data(),
                meetings
                    .join(".audio-data")
                    .join(format!("{}.json", self.stem)),
            ),
            (
                self.log(),
                meetings
                    .join(".attribution")
                    .join(format!("{}.jsonl", self.stem)),
            ),
        ] {
            let Some(from) = from else {
                continue;
            };
            if !from.is_file() {
                continue;
            }
            if let Some(parent) = to.parent() {
                std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
            std::fs::copy(&from, &to)
                .map_err(|error| format!("{} не скопировался: {error}", from.display()))?;
            copied.push(to.display().to_string());
        }
        let (moved, failed) = match self.park(trash_root, "vault") {
            Ok(Some(parked)) => (
                parked["moved"].as_array().cloned().unwrap_or_default(),
                parked["failed"].as_array().cloned().unwrap_or_default(),
            ),
            Ok(None) => (Vec::new(), vec![json!(self.no_artifacts())]),
            Err(error) => (Vec::new(), vec![json!(error)]),
        };
        Ok(json!({
            "copied": copied,
            // The same key the delete returns: what left the library for the trash.
            "moved": moved,
            "failed": failed,
            "vault": vault.display().to_string(),
        }))
    }

    /// The canon `finish` wrote next to the draft, on the same timeline as `chunks.jsonl`.
    ///
    /// Only a session has one: a note's canon lives in the Vault note itself, so a note answers with
    /// the same refusal a session without the file does.
    pub(crate) fn canon(&self) -> Result<Vec<Value>, String> {
        let path = self.base.join("canon_blocks.jsonl");
        let not_ready = || format!("канон не готов: нет {}", path.display());
        if !matches!(self.kind, Kind::Session) {
            return Err(not_ready());
        }
        let text = std::fs::read_to_string(&path).map_err(|_| not_ready())?;
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).map_err(|error| error.to_string()))
            .collect()
    }
}

/// Recursive copy, used only when a recording sits on another volume than the trash.
fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let source = entry.path();
        let destination = to.join(entry.file_name());
        if source.is_dir() {
            copy_tree(&source, &destination)?;
        } else {
            std::fs::copy(&source, &destination)?;
        }
    }
    Ok(())
}
