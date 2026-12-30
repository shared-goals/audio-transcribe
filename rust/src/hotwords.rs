//! Term nudging at the decoder instead of a prompt.
//!
//! A prompt is the only way whisper.cpp accepts hints, and measured 24.11.2026 it helps a whole file
//! but not a six-second live chunk. Here the terms are tokenised once and added to the logits of the
//! next token whenever the tail of the decoded text matches the beginning of a term, so the audio
//! still decides and nothing is echoed into the transcript.

use std::os::raw::{c_int, c_void};

use whisper_rs_sys::{whisper_context, whisper_state, whisper_token_data};

pub struct Hotwords {
    /// Token sequences of the terms, each starting at its first token.
    sequences: Vec<Vec<i32>>,
    vocab: usize,
    boost: f32,
}

impl Hotwords {
    pub fn new(sequences: Vec<Vec<i32>>, vocab: usize, boost: f32) -> Self {
        let sequences = sequences
            .into_iter()
            .filter(|sequence| sequence.len() >= 2)
            .collect();
        Self {
            sequences,
            vocab,
            boost,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.sequences.is_empty()
    }

    /// Boost the logit of every next token that would continue a term already started.
    pub fn apply(&self, ids: &[i32], logits: &mut [f32]) -> usize {
        let mut boosted = 0;
        for sequence in &self.sequences {
            // Longest suffix of the decoded text that matches the start of this term.
            for length in (1..sequence.len()).rev() {
                if ids.len() < length || ids[ids.len() - length..] != sequence[..length] {
                    continue;
                }
                let next = sequence[length] as usize;
                if next < logits.len() && next < self.vocab {
                    logits[next] += self.boost;
                    boosted += 1;
                }
                break;
            }
        }
        boosted
    }
}

/// The C callback whisper.cpp calls before sampling every token.
///
/// # Safety
/// Called from the C decoder with `user_data` pointing at a live [`Hotwords`] that outlives the
/// decode; it must not touch the whisper context or state.
pub unsafe extern "C" fn filter_logits(
    _ctx: *mut whisper_context,
    _state: *mut whisper_state,
    tokens: *const whisper_token_data,
    n_tokens: c_int,
    logits: *mut f32,
    user_data: *mut c_void,
) {
    if user_data.is_null() || logits.is_null() || tokens.is_null() {
        return;
    }
    let hotwords = &*(user_data as *const Hotwords);
    if hotwords.is_empty() {
        return;
    }
    let count = n_tokens.max(0) as usize;
    if std::env::var_os("AUDIO_TRANSCRIBE_DEBUG_HOTWORDS").is_some() {
        static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let ids: Vec<i32> = (0..count).map(|index| (*tokens.add(index)).id).collect();
            eprintln!(
                "hotwords callback: n_tokens={count} tail={:?}",
                &ids[count.saturating_sub(6)..]
            );
        }
    }
    let ids: Vec<i32> = (0..count).map(|index| (*tokens.add(index)).id).collect();
    let slice = std::slice::from_raw_parts_mut(logits, hotwords.vocab);
    let boosted = hotwords.apply(&ids, slice);
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static MAXN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let calls = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    HITS.fetch_add(boosted, std::sync::atomic::Ordering::Relaxed);
    MAXN.fetch_max(count, std::sync::atomic::Ordering::Relaxed);
    if std::env::var_os("AUDIO_TRANSCRIBE_DEBUG_HOTWORDS").is_some() && calls.is_multiple_of(10) {
        eprintln!(
            "hotwords: calls {calls} · boosts {} · max tokens {MAXN:?}",
            HITS.load(std::sync::atomic::Ordering::Relaxed),
            MAXN = MAXN.load(std::sync::atomic::Ordering::Relaxed)
        );
    }
}
