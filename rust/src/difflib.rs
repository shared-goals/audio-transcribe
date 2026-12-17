//! `difflib.SequenceMatcher` on word lists, needed to learn corrections the
//! same way `audio_transcribe/stages/correct.py` does.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tag {
    Equal,
    Replace,
    Delete,
    Insert,
}

impl Tag {
    pub fn as_str(self) -> &'static str {
        match self {
            Tag::Equal => "equal",
            Tag::Replace => "replace",
            Tag::Delete => "delete",
            Tag::Insert => "insert",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Opcode {
    pub tag: Tag,
    pub first_start: usize,
    pub first_end: usize,
    pub second_start: usize,
    pub second_end: usize,
}

/// Matching blocks and their opcodes for two word sequences.
pub fn opcodes(first: &[&str], second: &[&str]) -> Vec<Opcode> {
    let blocks = matching_blocks(first, second);
    let mut codes = Vec::new();
    let (mut first_start, mut second_start) = (0_usize, 0_usize);
    for (block_a, block_b, size) in blocks {
        let mut tag = None;
        if first_start < block_a && second_start < block_b {
            tag = Some(Tag::Replace);
        } else if first_start < block_a {
            tag = Some(Tag::Delete);
        } else if second_start < block_b {
            tag = Some(Tag::Insert);
        }
        if let Some(tag) = tag {
            codes.push(Opcode {
                tag,
                first_start,
                first_end: block_a,
                second_start,
                second_end: block_b,
            });
        }
        first_start = block_a + size;
        second_start = block_b + size;
        if size > 0 {
            codes.push(Opcode {
                tag: Tag::Equal,
                first_start: block_a,
                first_end: first_start,
                second_start: block_b,
                second_end: second_start,
            });
        }
    }
    codes
}

fn matching_blocks(first: &[&str], second: &[&str]) -> Vec<(usize, usize, usize)> {
    let popular = popular_elements(second);
    let mut blocks = Vec::new();
    let mut queue = vec![(0_usize, first.len(), 0_usize, second.len())];
    while let Some((first_low, first_high, second_low, second_high)) = queue.pop() {
        let (start_a, start_b, size) = longest_match(
            first,
            second,
            first_low,
            first_high,
            second_low,
            second_high,
            &popular,
        );
        if size > 0 {
            blocks.push((start_a, start_b, size));
            if first_low < start_a && second_low < start_b {
                queue.push((first_low, start_a, second_low, start_b));
            }
            if start_a + size < first_high && start_b + size < second_high {
                queue.push((start_a + size, first_high, start_b + size, second_high));
            }
        }
    }
    blocks.sort_unstable();
    let mut merged: Vec<(usize, usize, usize)> = Vec::new();
    for block in blocks {
        let adjacent = merged
            .last()
            .is_some_and(|last| last.0 + last.2 == block.0 && last.1 + last.2 == block.1);
        if adjacent {
            let last = merged.last_mut().expect("non-empty");
            last.2 += block.2;
        } else {
            merged.push(block);
        }
    }
    merged.push((first.len(), second.len(), 0));
    merged
}

fn longest_match(
    first: &[&str],
    second: &[&str],
    first_low: usize,
    first_high: usize,
    second_low: usize,
    second_high: usize,
    popular: &[&str],
) -> (usize, usize, usize) {
    let mut best = (first_low, second_low, 0_usize);
    if first_low >= first_high || second_low >= second_high {
        return best;
    }
    let (mut best_i, mut best_j, mut best_size) = (first_low, second_low, 0_usize);
    let mut positions: Vec<usize> = Vec::new();
    for index in second_low..second_high {
        positions.push(index);
    }
    let mut j_previous = vec![0_usize; positions.len()];
    for (index, word) in first[first_low..first_high].iter().enumerate() {
        let index = index + first_low;
        let mut j_next = vec![0_usize; positions.len()];
        for (position, &j) in positions.iter().enumerate() {
            if word == &second[j] {
                let size = if position == 0 {
                    1
                } else {
                    j_previous[position - 1] + 1
                };
                j_next[position] = size;
                let better = size > best_size
                    || (size == best_size
                        && (index - size < best_i
                            || (index - size == best_i && j + 1 - size < best_j)));
                if better {
                    best_i = index + 1 - size;
                    best_j = j + 1 - size;
                    best_size = size;
                }
                let _ = popular;
            }
        }
        j_previous = j_next;
    }
    best = (best_i, best_j, best_size);
    best
}

fn popular_elements<'a>(second: &[&'a str]) -> Vec<&'a str> {
    if second.len() < 200 {
        return Vec::new();
    }
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for item in second {
        match counts.iter_mut().find(|(key, _)| key == item) {
            Some((_, count)) => *count += 1,
            None => counts.push((item, 1)),
        }
    }
    let threshold = second.len() / 100 + 1;
    counts
        .into_iter()
        .filter(|(_, count)| *count > threshold)
        .map(|(key, _)| key)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_word_level_replacement() {
        let first = ["файл", "задолго", "до", "отчёта"];
        let second = ["файл", "задолго", "до", "релиза"];
        let codes = opcodes(&first, &second);
        assert_eq!(
            codes,
            vec![
                Opcode {
                    tag: Tag::Equal,
                    first_start: 0,
                    first_end: 3,
                    second_start: 0,
                    second_end: 3
                },
                Opcode {
                    tag: Tag::Replace,
                    first_start: 3,
                    first_end: 4,
                    second_start: 3,
                    second_end: 4
                },
            ]
        );
    }

    #[test]
    fn reports_insert_and_delete() {
        let first = ["a", "b", "c"];
        let second = ["a", "c"];
        let codes = opcodes(&first, &second);
        assert!(codes.iter().any(|code| code.tag == Tag::Delete));
        let first = ["a", "c"];
        let second = ["a", "b", "c"];
        let codes = opcodes(&first, &second);
        assert!(codes.iter().any(|code| code.tag == Tag::Insert));
    }

    #[test]
    fn identical_sequences_have_one_equal_block() {
        let words = ["привет", "мир"];
        assert_eq!(
            opcodes(&words, &words),
            vec![Opcode {
                tag: Tag::Equal,
                first_start: 0,
                first_end: 2,
                second_start: 0,
                second_end: 2
            }]
        );
    }
}
