//! Meeting note parsing, section editing and PyYAML-compatible rendering.

use anyhow::Result;
use regex::Regex;

use crate::yaml::{self, Frontmatter, Node};

/// Canonical section order. `to_markdown` sorts by this; unknown sections follow.
pub const SECTION_ORDER: [&str; 6] = [
    "Speakers",
    "Summary",
    "Key Points",
    "Decisions",
    "Action Items",
    "Transcript",
];

/// Parsed meeting markdown document.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeetingDoc {
    pub frontmatter: Frontmatter,
    pub sections: Vec<(String, String)>,
    /// Section names in document order, duplicates preserved.
    pub section_order: Vec<String>,
}

impl MeetingDoc {
    pub fn section(&self, name: &str) -> Option<&str> {
        self.sections
            .iter()
            .find(|(section, _)| section == name)
            .map(|(_, content)| content.as_str())
    }

    /// Replace or insert a section; an existing section keeps its position.
    pub fn replace_section(&mut self, name: &str, content: &str, before: Option<&str>) {
        match self
            .sections
            .iter_mut()
            .find(|(section, _)| section == name)
        {
            Some((_, existing)) => *existing = content.to_string(),
            None => self.sections.push((name.to_string(), content.to_string())),
        }
        if !self.section_order.iter().any(|section| section == name) {
            match before.and_then(|before| {
                self.section_order
                    .iter()
                    .position(|section| section == before)
            }) {
                Some(index) => self.section_order.insert(index, name.to_string()),
                None => self.section_order.push(name.to_string()),
            }
        }
    }

    pub fn set_frontmatter(&mut self, key: &str, value: Node) {
        match self.frontmatter.iter_mut().find(|(name, _)| name == key) {
            Some((_, existing)) => *existing = value,
            None => self.frontmatter.push((key.to_string(), value)),
        }
    }

    pub fn frontmatter_value(&self, key: &str) -> Option<&Node> {
        self.frontmatter
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    /// Render back to markdown, byte-compatible with the Python writer.
    pub fn to_markdown(&self) -> String {
        let mut lines: Vec<String> = Vec::new();
        if !self.frontmatter.is_empty() {
            let mut frontmatter = self.frontmatter.clone();
            force_quote_wiki_links(&mut frontmatter);
            lines.push("---".to_string());
            lines.push(yaml::dump(&frontmatter));
            lines.push("---".to_string());
            lines.push(String::new());
        }

        let mut ordered: Vec<(usize, String)> = self
            .section_order
            .iter()
            .map(|name| {
                let rank = SECTION_ORDER
                    .iter()
                    .position(|canonical| canonical == name)
                    .unwrap_or(SECTION_ORDER.len());
                (rank, name.clone())
            })
            .collect();
        ordered.sort();

        for (_, name) in ordered {
            lines.push(format!("## {name}"));
            lines.push(String::new());
            let content = self.section(&name).unwrap_or("").to_string();
            if !content.is_empty() {
                lines.push(content.clone());
                if !content.ends_with('\n') {
                    lines.push(String::new());
                }
            }
        }

        if lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", lines.join("\n"))
        }
    }
}

fn force_quote_wiki_links(frontmatter: &mut Frontmatter) {
    for (_, value) in frontmatter.iter_mut() {
        if let Node::Map(entries) = value {
            for (_key, item) in entries.iter_mut() {
                if let Node::Str(text) = item {
                    if text.contains("[[") {
                        *item = Node::Dq(text.clone());
                    }
                }
            }
        }
    }
}

/// Parse meeting markdown into a `MeetingDoc`.
pub fn parse_meeting(text: &str) -> Result<MeetingDoc> {
    let mut doc = MeetingDoc::default();
    let mut body = text;

    if let Some(rest) = text.strip_prefix("---\n") {
        if let Some(end) = rest.find("\n---\n") {
            doc.frontmatter = yaml::parse(&rest[..end])?;
            body = &rest[end + "\n---\n".len()..];
        }
    }

    let heading = Regex::new(r"(?m)^## (.+)$").expect("valid section regex");
    let matches: Vec<_> = heading.find_iter(body).collect();
    for (index, found) in matches.iter().enumerate() {
        let heading_text = &body[found.start()..found.end()];
        let name = heading_text.trim_start_matches("## ").to_string();
        let start = found.end() + 1;
        let end = if index + 1 < matches.len() {
            matches[index + 1].start()
        } else {
            body.len()
        };
        let content = body[start.min(body.len())..end]
            .trim_matches('\n')
            .to_string();
        doc.sections.push((name.clone(), content));
        doc.section_order.push(name);
    }
    Ok(doc)
}

/// Parse the Speakers section into `SPEAKER_ID → label`.
pub fn parse_speaker_legend(doc: &MeetingDoc) -> Vec<(String, String)> {
    let legend_regex = Regex::new(r"- \*\*(.+?)\*\*: (SPEAKER_\d+)").expect("valid legend regex");
    let mut legend = Vec::new();
    for found in legend_regex.captures_iter(doc.section("Speakers").unwrap_or("")) {
        legend.push((found[2].to_string(), found[1].to_string()));
    }
    legend
}

/// Replace speaker labels in targeted positions only: transcript lines and legend.
pub fn apply_speaker_mapping(doc: &MeetingDoc, mapping: &[(String, String)]) -> MeetingDoc {
    let mut result = doc.clone();
    for (name, content) in result.sections.iter_mut() {
        for (old_name, new_name) in mapping {
            if name == "Transcript" {
                *content = content.replace(&format!("] {old_name}:"), &format!("] {new_name}:"));
            } else if name == "Speakers" {
                *content = content.replace(&format!("**{old_name}**"), &format!("**{new_name}**"));
            }
        }
    }
    result
}

/// Speaker IDs whose label is a `[[wiki-link]]`.
pub fn extract_wiki_links(speakers: &[(String, String)]) -> Vec<(String, String)> {
    let link = Regex::new(r"\[\[(.+?)]]").expect("valid wiki link regex");
    let mut result = Vec::new();
    for (speaker_id, label) in speakers {
        if let Some(found) = link.captures(label) {
            result.push((speaker_id.clone(), found[1].to_string()));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOTE: &str = "---\ntype: meeting\ntitle: 2026-11-10 meeting\ndate: '2026-11-10'\nspeakers:\n  SPEAKER_00: Speaker A\n  SPEAKER_01: Speaker B\n---\n\n## Summary\n\nКоротко.\n\n## Speakers\n\n- **Speaker A**: SPEAKER_00\n- **Speaker B**: SPEAKER_01\n\n## Transcript\n\n[00:01] Speaker A: первая реплика\n[00:05] Speaker B: вторая реплика\n";

    #[test]
    fn parses_frontmatter_and_sections() {
        let doc = parse_meeting(NOTE).expect("parse");
        assert_eq!(
            doc.frontmatter_value("type").and_then(Node::as_str),
            Some("meeting")
        );
        assert_eq!(doc.section_order, vec!["Summary", "Speakers", "Transcript"]);
        assert_eq!(doc.section("Summary"), Some("Коротко."));
        assert!(doc
            .section("Transcript")
            .expect("transcript")
            .starts_with("[00:01] Speaker A:"));
    }

    #[test]
    fn renders_canonical_order_and_keeps_unknown_sections() {
        let doc = parse_meeting(NOTE).expect("parse");
        let rendered = doc.to_markdown();
        let summary = rendered.find("## Summary").expect("summary");
        let speakers = rendered.find("## Speakers").expect("speakers");
        let transcript = rendered.find("## Transcript").expect("transcript");
        assert!(speakers < summary && summary < transcript);
        let canonical = NOTE.replace(
            "## Summary\n\nКоротко.\n\n## Speakers\n\n- **Speaker A**: SPEAKER_00\n- **Speaker B**: SPEAKER_01",
            "## Speakers\n\n- **Speaker A**: SPEAKER_00\n- **Speaker B**: SPEAKER_01\n\n## Summary\n\nКоротко.",
        );
        assert_eq!(
            rendered,
            format!("{}\n", canonical.trim_end_matches('\n')) + "\n"
        );
    }

    #[test]
    fn replace_section_inserts_before_marker() {
        let mut doc = parse_meeting(NOTE).expect("parse");
        doc.replace_section("Decisions", "решение", Some("Transcript"));
        assert_eq!(
            doc.section_order,
            vec!["Summary", "Speakers", "Decisions", "Transcript"]
        );
        doc.replace_section("Summary", "Новое.", None);
        assert_eq!(doc.section("Summary"), Some("Новое."));
        assert_eq!(doc.section_order.len(), 4);
    }

    #[test]
    fn speaker_mapping_touches_only_targeted_positions() {
        let doc = parse_meeting(NOTE).expect("parse");
        let mapped = apply_speaker_mapping(&doc, &[("Speaker A".to_string(), "Демо".to_string())]);
        let transcript = mapped.section("Transcript").expect("transcript");
        assert!(transcript.contains("] Демо: первая реплика"));
        assert!(transcript.contains("] Speaker B: вторая реплика"));
        assert!(mapped
            .section("Speakers")
            .expect("speakers")
            .contains("- **Демо**: SPEAKER_00"));
    }

    #[test]
    fn legend_and_wiki_links_roundtrip() {
        let doc = parse_meeting(NOTE).expect("parse");
        assert_eq!(
            parse_speaker_legend(&doc),
            vec![
                ("SPEAKER_00".to_string(), "Speaker A".to_string()),
                ("SPEAKER_01".to_string(), "Speaker B".to_string()),
            ]
        );
        let links = extract_wiki_links(&[(
            "SPEAKER_00".to_string(),
            "[[actors/anton|Демо]]".to_string(),
        )]);
        assert_eq!(
            links,
            vec![("SPEAKER_00".to_string(), "actors/anton|Демо".to_string())]
        );
    }

    #[test]
    fn document_without_frontmatter_renders_sections_only() {
        let doc = parse_meeting("## Transcript\n\n[00:00] Speaker A: текст\n").expect("parse");
        assert!(doc.frontmatter.is_empty());
        assert_eq!(
            doc.to_markdown(),
            "## Transcript\n\n[00:00] Speaker A: текст\n\n"
        );
        assert_eq!(parse_meeting("").expect("parse").to_markdown(), "");
    }
}
