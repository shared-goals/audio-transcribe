//! Text corrections: apply learned substitutions and learn new ones.

use anyhow::Result;
use regex::Regex;
use serde_json::Value;

use crate::difflib::{opcodes, Tag};
use crate::yaml::{self, Node};

/// Load corrections from YAML. Supports flat (legacy) and language-scoped format.
pub fn load_corrections(path: &std::path::Path, language: &str) -> Result<Corrections> {
    if !path.exists() {
        return Ok(Corrections::default());
    }
    let text = std::fs::read_to_string(path)?;
    if text.trim().is_empty() {
        return Ok(Corrections::default());
    }
    let document: serde_yaml_ng::Value = serde_yaml_ng::from_str(&text)?;
    let Some(map) = document.as_mapping() else {
        return Ok(Corrections::default());
    };
    let has_flat = map.contains_key(serde_yaml_ng::Value::String("substitutions".into()))
        || map.contains_key(serde_yaml_ng::Value::String("patterns".into()));
    let scope = if has_flat {
        map
    } else {
        match map
            .get(serde_yaml_ng::Value::String(language.into()))
            .and_then(|value| value.as_mapping())
        {
            Some(scope) => scope,
            None => return Ok(Corrections::default()),
        }
    };
    let substitutions = scope
        .get(serde_yaml_ng::Value::String("substitutions".into()))
        .and_then(|value| value.as_mapping())
        .map(|entries| {
            entries
                .iter()
                .map(|(key, value)| {
                    (
                        key.as_str().unwrap_or_default().to_string(),
                        value.as_str().unwrap_or_default().to_string(),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let patterns = scope
        .get(serde_yaml_ng::Value::String("patterns".into()))
        .and_then(|value| value.as_sequence())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let map = item.as_mapping()?;
                    Some((
                        map.get(serde_yaml_ng::Value::String("match".into()))
                            .and_then(|value| value.as_str())
                            .unwrap_or_default()
                            .to_string(),
                        map.get(serde_yaml_ng::Value::String("replace".into()))
                            .and_then(|value| value.as_str())
                            .unwrap_or_default()
                            .to_string(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(Corrections {
        substitutions,
        patterns,
    })
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Corrections {
    pub substitutions: Vec<(String, String)>,
    pub patterns: Vec<(String, String)>,
}

impl Corrections {
    /// Nothing to apply: the pipeline skips the whole stage on this.
    pub fn is_empty(&self) -> bool {
        self.substitutions.is_empty() && self.patterns.is_empty()
    }
}

/// Case-insensitive whole-word replacement of a substitution key.
///
/// The regex crate has no look-around, and a key that lands one letter short still reads as the
/// wrong word: `отц: МФЦ` rewrote «часть отца» into «часть МФЦа», and the shipped example
/// `мор: мир` corrupts «море». So the neighbours of every candidate match are checked by hand —
/// letters and digits on either side mean it is a piece of a longer word, not the mishearing.
fn replace_whole(text: &str, wrong: &str, correct: &str) -> (String, bool) {
    let needle: Vec<char> = wrong.trim().chars().collect();
    if needle.is_empty() {
        return (text.to_string(), false);
    }
    let chars: Vec<char> = text.chars().collect();
    let folded = |left: char, right: char| left.to_lowercase().eq(right.to_lowercase());
    let wordy = |c: char| c.is_alphanumeric();
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    let mut index = 0_usize;
    while index < chars.len() {
        let fits = chars.len() - index >= needle.len()
            && chars[index..index + needle.len()]
                .iter()
                .zip(&needle)
                .all(|(left, right)| folded(*left, *right));
        let whole = (index == 0 || !wordy(chars[index - 1]))
            && (index + needle.len() >= chars.len() || !wordy(chars[index + needle.len()]));
        if fits && whole {
            out.push_str(correct);
            changed = true;
            index += needle.len();
        } else {
            out.push(chars[index]);
            index += 1;
        }
    }
    (out, changed)
}

/// Apply substitutions and regex patterns to segment text and words.
/// Returns the modified segments and the replacement count.
pub fn apply_corrections(
    segments: &[Value],
    corrections: &Corrections,
) -> Result<(Vec<Value>, usize)> {
    let mut count = 0_usize;
    let patterns: Vec<(Regex, &str)> = corrections
        .patterns
        .iter()
        .map(|(pattern, replacement)| Ok((Regex::new(pattern)?, replacement.as_str())))
        .collect::<Result<Vec<_>>>()?;

    let mut result = Vec::with_capacity(segments.len());
    for segment in segments {
        let mut item = segment.clone();
        let mut text = segment
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        for (wrong, correct) in &corrections.substitutions {
            let (replaced, changed) = replace_whole(&text, wrong, correct);
            if changed {
                count += 1;
                text = replaced;
            }
        }
        if let Some(object) = item.as_object_mut() {
            object.insert("text".into(), Value::String(text.clone()));
            if let Some(Value::Array(words)) = object.get("words") {
                let words = words
                    .iter()
                    .map(|word| {
                        let mut word = word.clone();
                        if let Some(fields) = word.as_object_mut() {
                            let mut text = fields
                                .get("word")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string();
                            for (wrong, correct) in &corrections.substitutions {
                                text = replace_whole(&text, wrong, correct).0;
                            }
                            fields.insert("word".into(), Value::String(text));
                        }
                        word
                    })
                    .collect();
                object.insert("words".into(), Value::Array(words));
            }
            let mut text = object
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            for (regex, replacement) in &patterns {
                let replaced = regex.replace_all(&text, *replacement).to_string();
                if replaced != text {
                    count += 1;
                    text = replaced;
                }
            }
            object.insert("text".into(), Value::String(text));
        }
        result.push(item);
    }
    Ok((result, count))
}

/// Diff original and corrected lines to discover word-level substitutions.
pub fn learn_corrections(original: &[String], corrected: &[String]) -> Vec<(String, String)> {
    let mut learned: Vec<(String, String)> = Vec::new();
    for (original_line, corrected_line) in original.iter().zip(corrected.iter()) {
        let original_words: Vec<&str> = original_line.split_whitespace().collect();
        let corrected_words: Vec<&str> = corrected_line.split_whitespace().collect();
        for code in opcodes(&original_words, &corrected_words) {
            if code.tag != Tag::Replace {
                continue;
            }
            let left = code.first_end - code.first_start;
            let right = code.second_end - code.second_start;
            if left == right {
                for (before, after) in original_words[code.first_start..code.first_end]
                    .iter()
                    .zip(corrected_words[code.second_start..code.second_end].iter())
                {
                    if before != after {
                        push_unique(&mut learned, (*before).to_string(), (*after).to_string());
                    }
                }
            } else {
                push_unique(
                    &mut learned,
                    original_words[code.first_start..code.first_end].join(" "),
                    corrected_words[code.second_start..code.second_end].join(" "),
                );
            }
        }
    }
    learned
}

fn push_unique(learned: &mut Vec<(String, String)>, before: String, after: String) {
    match learned.iter_mut().find(|(key, _)| *key == before) {
        Some((_, value)) => *value = after,
        None => learned.push((before, after)),
    }
}

/// Merge learned substitutions into corrections.yaml, sorted like PyYAML's
/// `yaml.dump(..., allow_unicode=True)` defaults.
pub fn save_learned(path: &std::path::Path, learned: &[(String, String)]) -> Result<()> {
    let mut substitutions: Vec<(String, Node)> = Vec::new();
    let mut other: Vec<(String, Node)> = Vec::new();
    if path.exists() {
        let text = std::fs::read_to_string(path)?;
        let existing = yaml::parse(&text)?;
        for (key, value) in existing {
            if key == "substitutions" {
                if let Node::Map(entries) = value {
                    substitutions.extend(entries);
                }
            } else {
                other.push((key, value));
            }
        }
    }
    for (wrong, correct) in learned {
        substitutions.retain(|(key, _)| key != wrong);
        substitutions.push((wrong.clone(), Node::Str(correct.clone())));
    }
    let mut frontmatter = other;
    frontmatter.push(("substitutions".to_string(), Node::Map(substitutions)));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    crate::util::atomic_write_text(path, &format!("{}\n", yaml::dump_sorted(&frontmatter)))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn applies_case_insensitive_substitutions_to_text_and_words() {
        let segments = vec![json!({
            "start": 0.0,
            "end": 1.0,
            "text": "Файл Задолго до отчёта",
            "words": [{"word": "Задолго", "start": 0.1, "end": 0.4}],
        })];
        let corrections = Corrections {
            substitutions: vec![("задолго".to_string(), "за долго".to_string())],
            patterns: vec![],
        };
        let (applied, count) = apply_corrections(&segments, &corrections).expect("apply");
        assert_eq!(count, 1);
        assert_eq!(applied[0]["text"], "Файл за долго до отчёта");
        assert_eq!(applied[0]["words"][0]["word"], "за долго");
    }

    #[test]
    fn a_substitution_key_cannot_rewrite_the_inside_of_a_word() {
        let segments = vec![
            json!({"text": "Но часть отца, наверное, есть."}),
            json!({"text": "штатное расписание ОТЦ, внесенные изменения"}),
            json!({"text": "в море и в морях"}),
        ];
        let corrections = Corrections {
            substitutions: vec![
                ("отц".to_string(), "МФЦ".to_string()),
                ("мор".to_string(), "мир".to_string()),
            ],
            patterns: vec![],
        };
        let (applied, count) = apply_corrections(&segments, &corrections).expect("apply");
        assert_eq!(count, 1);
        assert_eq!(applied[0]["text"], "Но часть отца, наверное, есть.");
        assert_eq!(
            applied[1]["text"],
            "штатное расписание МФЦ, внесенные изменения"
        );
        assert_eq!(applied[2]["text"], "в море и в морях");
    }

    #[test]
    fn applies_regex_patterns() {
        let segments = vec![json!({"text": "29.02.2026 перенос"})];
        let corrections = Corrections {
            substitutions: vec![],
            patterns: vec![(r"(\d+)\.(\d+)\.(\d{4})".to_string(), "$3-$2-$1".to_string())],
        };
        let (applied, count) = apply_corrections(&segments, &corrections).expect("apply");
        assert_eq!(count, 1);
        assert_eq!(applied[0]["text"], "2026-02-29 перенос");
    }

    #[test]
    fn learns_word_replacements_and_ignores_pure_deletions() {
        let original = vec![
            "файл задолго до отчёта".to_string(),
            "мы делаем релиз в пятницу".to_string(),
        ];
        let corrected = vec![
            "файл до отчёта".to_string(),
            "мы делаем релиз в четверг".to_string(),
        ];
        let learned = learn_corrections(&original, &corrected);
        assert_eq!(
            learned,
            vec![("пятницу".to_string(), "четверг".to_string())]
        );
    }

    #[test]
    fn loads_language_scoped_and_flat_corrections() {
        let directory = tempfile::tempdir().expect("tempdir");
        let scoped = directory.path().join("scoped.yaml");
        std::fs::write(&scoped, "ru:\n  substitutions:\n    тест: тэст\n").expect("write");
        let loaded = load_corrections(&scoped, "ru").expect("load");
        assert_eq!(
            loaded.substitutions,
            vec![("тест".to_string(), "тэст".to_string())]
        );
        assert!(load_corrections(&scoped, "en").expect("load").is_empty());

        let flat = directory.path().join("flat.yaml");
        std::fs::write(&flat, "substitutions:\n  тест: тэст\n").expect("write");
        assert_eq!(
            load_corrections(&flat, "en").expect("load").substitutions,
            vec![("тест".to_string(), "тэст".to_string())]
        );
    }

    #[test]
    fn saving_learned_keeps_existing_entries_sorted() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("corrections.yaml");
        std::fs::write(&path, "substitutions:\n  старое: новое\n").expect("write");
        save_learned(
            &path,
            &[
                ("б".to_string(), "в".to_string()),
                ("а".to_string(), "г".to_string()),
            ],
        )
        .expect("save");
        let text = std::fs::read_to_string(&path).expect("read");
        assert_eq!(text, "substitutions:\n  а: г\n  б: в\n  старое: новое\n");
    }
}
