//! PyYAML-compatible frontmatter emission and parsing.
//!
//! The Python pipeline writes YAML with `yaml.dump(..., allow_unicode=True,
//! default_flow_style=False, sort_keys=False)`. Byte-identical notes need the
//! same scalar style choices, so this module reimplements the decisions PyYAML
//! makes: a plain scalar is used unless it starts with an indicator, contains
//! `": "` / `" #"`, has leading/trailing whitespace, or would be resolved as a
//! non-string by the YAML 1.1 implicit resolvers.
//!
//! Known limitation: a scalar's style is decided from its value, not from how
//! it was quoted in the source. `date: 2026-01-01` written by hand loads as a
//! timestamp in PyYAML and is re-emitted unquoted; here it comes back as a
//! string and is re-emitted as `'2026-01-01'`.

use regex::Regex;
use serde_yaml_ng::Value as Yaml;

/// A frontmatter value with ordered mapping keys.
#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    /// A string always emitted with double quotes (wiki-links survive roundtrip).
    Dq(String),
    Seq(Vec<Node>),
    Map(Vec<(String, Node)>),
}

impl Node {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Node::Str(value) | Node::Dq(value) => Some(value),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&Vec<(String, Node)>> {
        match self {
            Node::Map(entries) => Some(entries),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Node> {
        self.as_map()?
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }
}

/// Ordered frontmatter map.
pub type Frontmatter = Vec<(String, Node)>;

/// Parse a YAML frontmatter block.
pub fn parse(block: &str) -> anyhow::Result<Frontmatter> {
    let value: Yaml = serde_yaml_ng::from_str(block)?;
    match convert(&value) {
        Node::Null => Ok(Vec::new()),
        Node::Map(entries) => Ok(entries),
        _ => Ok(Vec::new()),
    }
}

fn convert(value: &Yaml) -> Node {
    match value {
        Yaml::Null => Node::Null,
        Yaml::Bool(flag) => Node::Bool(*flag),
        Yaml::Number(number) => {
            if let Some(int) = number.as_i64() {
                Node::Int(int)
            } else if let Some(float) = number.as_f64() {
                Node::Float(float)
            } else {
                Node::Null
            }
        }
        Yaml::String(text) => Node::Str(text.clone()),
        Yaml::Sequence(items) => Node::Seq(items.iter().map(convert).collect()),
        Yaml::Mapping(entries) => Node::Map(
            entries
                .iter()
                .map(|(key, item)| (scalar_key(key), convert(item)))
                .collect(),
        ),
        _ => Node::Null,
    }
}

fn scalar_key(value: &Yaml) -> String {
    match value {
        Yaml::String(text) => text.clone(),
        Yaml::Bool(flag) => flag.to_string(),
        Yaml::Number(number) => number.to_string(),
        _ => String::new(),
    }
}

/// Render a frontmatter map as a YAML block without the surrounding `---`.
pub fn dump(frontmatter: &Frontmatter) -> String {
    let mut out = String::new();
    write_map(frontmatter, 0, &mut out);
    out.trim_end_matches('\n').to_string()
}

/// Render a frontmatter map with every mapping's keys sorted (PyYAML's
/// `sort_keys=True` default, which `yaml.dump` uses outside notes).
pub fn dump_sorted(frontmatter: &Frontmatter) -> String {
    let sorted = sort_map(frontmatter);
    dump(&sorted)
}

fn sort_map(entries: &[(String, Node)]) -> Frontmatter {
    let mut sorted: Frontmatter = entries
        .iter()
        .map(|(key, value)| {
            let value = match value {
                Node::Map(children) => Node::Map(sort_map(children)),
                Node::Seq(items) => Node::Seq(
                    items
                        .iter()
                        .map(|item| match item {
                            Node::Map(children) => Node::Map(sort_map(children)),
                            other => other.clone(),
                        })
                        .collect(),
                ),
                other => other.clone(),
            };
            (key.clone(), value)
        })
        .collect();
    sorted.sort_by(|left, right| left.0.cmp(&right.0));
    sorted
}

fn write_map(entries: &[(String, Node)], indent: usize, out: &mut String) {
    for (key, value) in entries {
        out.push_str(&" ".repeat(indent));
        out.push_str(&scalar(key));
        out.push(':');
        match value {
            Node::Map(children) if !children.is_empty() => {
                out.push('\n');
                write_map(children, indent + 2, out);
            }
            Node::Seq(items) if !items.is_empty() => {
                out.push('\n');
                for item in items {
                    out.push_str(&" ".repeat(indent));
                    out.push_str("- ");
                    write_inline(item, indent + 2, out);
                }
            }
            Node::Map(_) => out.push_str(" {}\n"),
            Node::Seq(_) => out.push_str(" []\n"),
            other => {
                out.push(' ');
                out.push_str(&inline(other));
                out.push('\n');
            }
        }
    }
}

fn write_inline(value: &Node, indent: usize, out: &mut String) {
    match value {
        Node::Map(children) if !children.is_empty() => {
            out.push('\n');
            write_map(children, indent + 2, out);
        }
        Node::Seq(items) if !items.is_empty() => {
            out.push('\n');
            for item in items {
                out.push_str(&" ".repeat(indent));
                out.push_str("- ");
                write_inline(item, indent + 2, out);
            }
        }
        Node::Map(_) => out.push_str("{}\n"),
        Node::Seq(_) => out.push_str("[]\n"),
        other => {
            out.push_str(&inline(other));
            out.push('\n');
        }
    }
}

fn inline(value: &Node) -> String {
    match value {
        Node::Null => "null".to_string(),
        Node::Bool(flag) => if *flag { "true" } else { "false" }.to_string(),
        Node::Int(number) => number.to_string(),
        Node::Float(number) => python_float(*number),
        Node::Str(text) => scalar(text),
        Node::Dq(text) => format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\"")),
        Node::Seq(_) | Node::Map(_) => "{}".to_string(),
    }
}

/// Format a float the way Python's `repr` does (shortest roundtrip, `.0` kept).
pub fn python_float(value: f64) -> String {
    if value.is_nan() {
        return ".nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { ".inf" } else { "-.inf" }.to_string();
    }
    // Python switches to exponent notation below 1e-4 and from 1e16 on.
    if value != 0.0 && (value.abs() < 1e-4 || value.abs() >= 1e16) {
        let rendered = format!("{value:e}");
        let (mantissa, exponent) = rendered.split_once('e').expect("exponent form");
        let mantissa = if mantissa.contains('.') {
            mantissa.to_string()
        } else {
            format!("{mantissa}.0")
        };
        let (sign, digits) = match exponent.strip_prefix('-') {
            Some(digits) => ('-', digits),
            None => ('+', exponent),
        };
        return format!("{mantissa}e{sign}{digits:0>2}");
    }
    let rendered = format!("{value}");
    if rendered.contains('.') {
        rendered
    } else {
        format!("{rendered}.0")
    }
}

fn scalar(text: &str) -> String {
    if plain_allowed(text) {
        text.to_string()
    } else {
        format!("'{}'", text.replace('\'', "''"))
    }
}

fn plain_allowed(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let first = text.chars().next().unwrap_or(' ');
    if "#,[]{}&*!|>'\"%@`".contains(first) {
        return false;
    }
    if "-?:".contains(first) {
        let rest = text.chars().nth(1);
        if rest.is_none() || rest == Some(' ') || rest == Some('\t') {
            return false;
        }
    }
    if text.starts_with(' ')
        || text.ends_with(' ')
        || text.starts_with('\t')
        || text.ends_with('\t')
    {
        return false;
    }
    if text.contains(": ") || text.contains(" #") || text.contains(":\t") {
        return false;
    }
    if text.chars().any(|ch| ch.is_control()) {
        return false;
    }
    !resolves_as_non_string(text)
}

fn resolves_as_non_string(text: &str) -> bool {
    use std::sync::OnceLock;
    static RESOLVERS: OnceLock<Vec<Regex>> = OnceLock::new();
    let resolvers = RESOLVERS.get_or_init(|| {
        [
            r"^(?:yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF)$",
            r"^(?:~|null|Null|NULL|)$",
            r"^(?:[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+)$",
            r"^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9_]+(?:[eE][-+][0-9]+)?|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$",
            r"^(?:[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]|[0-9][0-9][0-9][0-9]-[0-9][0-9]?-[0-9][0-9]?(?:[Tt]|[ \t]+)[0-9][0-9]?:[0-9][0-9]:[0-9][0-9](?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))?)$",
            r"^(?:<<)$",
            r"^(?:=)$",
        ]
        .iter()
        .map(|pattern| Regex::new(pattern).expect("valid resolver"))
        .collect()
    });
    resolvers.iter().any(|resolver| resolver.is_match(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_when_yaml_would_resolve_another_type() {
        assert_eq!(scalar("2026-01-01"), "'2026-01-01'");
        assert_eq!(scalar("true"), "'true'");
        assert_eq!(scalar("12"), "'12'");
        assert_eq!(scalar("1.5"), "'1.5'");
        assert_eq!(scalar(""), "''");
    }

    #[test]
    fn keeps_plain_text_and_times_plain() {
        assert_eq!(scalar("ru"), "ru");
        assert_eq!(scalar("04:25"), "04:25");
        assert_eq!(scalar("Speaker A"), "Speaker A");
        assert_eq!(scalar(".audio-data/x.json"), ".audio-data/x.json");
        assert_eq!(scalar("/tmp/a b.mp3"), "/tmp/a b.mp3");
        assert_eq!(scalar("Третья реплика, текст"), "Третья реплика, текст");
    }

    #[test]
    fn quotes_indicators_and_ambiguous_colons() {
        assert_eq!(scalar("[[Демо]]"), "'[[Демо]]'");
        assert_eq!(scalar("- item"), "'- item'");
        assert_eq!(scalar("a: b"), "'a: b'");
        assert_eq!(scalar("a #b"), "'a #b'");
        assert_eq!(scalar("don't"), "don't");
        assert_eq!(scalar("a 'b'"), "a 'b'");
    }

    #[test]
    fn dumps_nested_maps_and_sequences() {
        let frontmatter = vec![
            ("date".to_string(), Node::Str("2026-01-01".into())),
            ("reanalyze".to_string(), Node::Bool(true)),
            (
                "speakers".to_string(),
                Node::Map(vec![
                    ("SPEAKER_00".to_string(), Node::Str("Speaker A".into())),
                    ("SPEAKER_01".to_string(), Node::Dq("[[Демо]]".into())),
                ]),
            ),
            (
                "tags".to_string(),
                Node::Seq(vec![Node::Str("audio".into()), Node::Str("meeting".into())]),
            ),
            ("empty".to_string(), Node::Seq(vec![])),
        ];
        let expected = "date: '2026-01-01'\n\
                        reanalyze: true\n\
                        speakers:\n  \
                        SPEAKER_00: Speaker A\n  \
                        SPEAKER_01: \"[[Демо]]\"\n\
                        tags:\n- audio\n- meeting\n\
                        empty: []";
        assert_eq!(dump(&frontmatter), expected);
    }

    #[test]
    fn sorted_dump_sorts_nested_maps() {
        let frontmatter = vec![
            ("b".to_string(), Node::Str("один".into())),
            (
                "a".to_string(),
                Node::Map(vec![
                    ("z".to_string(), Node::Str("два".into())),
                    ("y".to_string(), Node::Str("три".into())),
                ]),
            ),
        ];
        assert_eq!(dump_sorted(&frontmatter), "a:\n  y: три\n  z: два\nb: один");
    }

    #[test]
    fn parses_frontmatter_block() {
        let block = "type: meeting\ndate: '2026-01-01'\nspeakers:\n  SPEAKER_00: Speaker A\nreanalyze: true\n";
        let frontmatter = parse(block).expect("parses");
        assert_eq!(
            frontmatter[0],
            ("type".to_string(), Node::Str("meeting".into()))
        );
        assert_eq!(frontmatter[1].1, Node::Str("2026-01-01".into()));
        assert_eq!(frontmatter[3].1, Node::Bool(true));
        assert_eq!(
            frontmatter[2].1.get("SPEAKER_00").and_then(Node::as_str),
            Some("Speaker A")
        );
    }

    #[test]
    fn float_matches_python_repr() {
        assert_eq!(python_float(68.3), "68.3");
        assert_eq!(python_float(0.0), "0.0");
        assert_eq!(python_float(12.0), "12.0");
        assert_eq!(python_float(1.25e-7), "1.25e-07");
    }
}
