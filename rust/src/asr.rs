//! whisper.cpp parameters that the 13–16.11.2026 measurements pinned down.
//!
//! The engine binding itself lands with the ASR stage; these rules are the part
//! that must not silently regress:
//!
//! * `entropy_thold=2.8` (AH) plus, only as a loop workaround, `n_max_text_ctx=128`.
//!   The 128 came from the 48-minute loop (8 779 words and a run of 49 identical
//!   segments against 3 551 words and a run of 2), but it costs punctuation:
//!   whisper.cpp with `-mc 128` emits 0–3 signs per 1000 words on our meetings
//!   where the default context keeps 200–225. So the context limit is the second
//!   pass, not the first.
//! * The terminology prompt helps **only** `large-v2` (WER 14.85 % versus
//!   13.00 % for large-v3 without it). large-v3 goes 13.00 → 13.66 % and turbo
//!   17.24 → 23.34 % with punctuation collapsing from 71 to 24.9 signs/1000.
//! * Word timings come from DTW (`-nfa -dtw large.v3`); enabling flash-attn
//!   silently disables DTW, so asking for both is an error, not a warning.
//!   Plain token timestamps are a fallback: they keep the text but land about
//!   0.35 s off the Python alignment instead of 0.07 s.

use anyhow::Result;

/// Model families whose ASR behaviour was measured separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    LargeV2,
    LargeV3,
    Turbo,
}

impl ModelFamily {
    /// Resolve a CLI/`--model` value such as `large-v2` or `large-v3-turbo`.
    pub fn parse(model: &str) -> Result<Self> {
        match model {
            "large-v2" | "large-v2-q5_0" => Ok(ModelFamily::LargeV2),
            "large-v3" | "large-v3-q5_0" | "large-v3-q8_0" => Ok(ModelFamily::LargeV3),
            "turbo" | "large-v3-turbo" | "large-v3-turbo-q5_0" => Ok(ModelFamily::Turbo),
            other => {
                anyhow::bail!("unknown whisper model {other:?}; known: large-v2, large-v3, turbo")
            }
        }
    }

    /// The measured prompt rule: only large-v2 improves with a term prompt.
    pub fn accepts_prompt(self) -> bool {
        self == ModelFamily::LargeV2
    }
}

/// ASR parameters for one run.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrParams {
    pub family: ModelFamily,
    pub language: String,
    /// `-mc`: text context in tokens. `-1` is whisper.cpp's default; `128` is the
    /// anti-hallucination workaround that costs punctuation.
    pub n_max_text_ctx: i32,
    /// `-et 2.8`: entropy threshold, the second half of AH.
    pub entropy_thold: f32,
    /// Terminology prompt; dropped for families that get worse with it.
    pub initial_prompt: Option<String>,
    pub flash_attn: bool,
    /// Token timestamps: word timings from the decoder's token t0/t1.
    pub word_timings: bool,
    /// whisper.cpp DTW (`-nfa -dtw large.v3`). Off by default: with this build
    /// DTW collapses output (48 words, no punctuation, on a 4:37 recording),
    /// while plain token timestamps keep the text intact.
    pub dtw: bool,
}

impl AsrParams {
    /// The measured best configuration: large-v2 q5_0 + AH + term prompt, ru.
    pub fn large_v2(prompt: Option<String>) -> Self {
        Self {
            family: ModelFamily::LargeV2,
            language: "ru".to_string(),
            n_max_text_ctx: -1,
            entropy_thold: 2.8,
            initial_prompt: prompt,
            flash_attn: false,
            word_timings: true,
            dtw: true,
        }
    }

    /// Parameters for any measured model, dropping a prompt it would hurt.
    pub fn for_model(model: &str, prompt: Option<String>) -> Result<Self> {
        let family = ModelFamily::parse(model)?;
        Ok(Self {
            family,
            language: "ru".to_string(),
            n_max_text_ctx: -1,
            entropy_thold: 2.8,
            initial_prompt: if family.accepts_prompt() {
                prompt
            } else {
                None
            },
            flash_attn: false,
            word_timings: true,
            dtw: true,
        })
    }

    /// The prompt that will actually be passed to whisper.cpp.
    pub fn effective_prompt(&self) -> Option<&str> {
        if self.family.accepts_prompt() {
            self.initial_prompt.as_deref()
        } else {
            None
        }
    }

    /// DTW is silently dropped when flash-attn is on, so refuse the combination.
    pub fn validate(&self) -> Result<()> {
        if self.word_timings && self.flash_attn {
            anyhow::bail!(
                "flash-attn disables whisper.cpp DTW word timings: run without --flash-attn or drop word timings"
            );
        }
        if self.dtw && !self.word_timings {
            anyhow::bail!("DTW needs word timings enabled");
        }
        if !matches!(self.n_max_text_ctx, -1 | 128) {
            anyhow::bail!(
                "unexpected n_max_text_ctx={}; use -1 (default context) or 128 (loop workaround)",
                self.n_max_text_ctx
            );
        }
        // A diagnostic run may vary the threshold; the production default stays pinned.
        if (self.entropy_thold - 2.8).abs() > f32::EPSILON
            && std::env::var_os("AUDIO_TRANSCRIBE_DIAGNOSTIC").is_none()
        {
            anyhow::bail!(
                "entropy_thold changed ({}) ; a 48-minute recording loops without -et 2.8",
                self.entropy_thold
            );
        }
        Ok(())
    }

    /// Stable cache key for one transcript: the weight file plus every parameter that changes text.
    ///
    /// The model *name* is not enough — `large-v3` resolves to q5_0 or f16 depending on what is on
    /// disk, and a cache keyed on the name alone hands back the previous weights' text.
    pub fn fingerprint(&self, model_path: &std::path::Path) -> String {
        format!(
            "{}|family={:?}|mc={}|et={}|prompt={}|words={}|dtw={}|block_s={}",
            model_path.display(),
            self.family,
            self.n_max_text_ctx,
            self.entropy_thold,
            self.effective_prompt().is_some(),
            self.word_timings,
            self.dtw,
            crate::asr_whisper::BLOCK_MAX_S
        )
    }

    /// Build the `initial_prompt` from the project's term list.
    pub fn prompt_from_terms(terms: &[String]) -> Option<String> {
        let joined: Vec<&str> = terms
            .iter()
            .map(|term| term.trim())
            .filter(|term| !term.is_empty())
            .collect();
        if joined.is_empty() {
            None
        } else {
            Some(joined.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_defaults_are_pinned() {
        let params = AsrParams::large_v2(Some("ДФ, ПБС".into()));
        assert_eq!(params.n_max_text_ctx, -1);
        assert!((params.entropy_thold - 2.8).abs() < f32::EPSILON);
        assert_eq!(params.language, "ru");
        assert_eq!(params.effective_prompt(), Some("ДФ, ПБС"));
        params.validate().expect("defaults are valid");
    }

    #[test]
    fn prompt_is_dropped_for_v3_and_turbo() {
        for model in ["large-v3", "turbo"] {
            let params = AsrParams::for_model(model, Some("ДФ, ПБС".into())).expect("model");
            assert_eq!(
                params.effective_prompt(),
                None,
                "{model} must not get a prompt"
            );
        }
        let v2 = AsrParams::for_model("large-v2", Some("ДФ".into())).expect("model");
        assert_eq!(v2.effective_prompt(), Some("ДФ"));
    }

    #[test]
    fn flash_attn_with_word_timings_is_refused() {
        let mut params = AsrParams::large_v2(None);
        params.flash_attn = true;
        let error = params.validate().expect_err("must refuse");
        assert!(error.to_string().contains("DTW"));
        params.word_timings = false;
        params.dtw = false;
        params.validate().expect("timings off is fine");
    }

    #[test]
    fn changed_anti_hallucination_flags_are_refused() {
        let mut params = AsrParams::large_v2(None);
        params.entropy_thold = 2.4;
        assert!(params.validate().is_err());
        let mut params = AsrParams::large_v2(None);
        params.n_max_text_ctx = 224;
        assert!(params.validate().is_err());
        params.n_max_text_ctx = 128;
        params.validate().expect("128 is the loop workaround");
    }

    #[test]
    fn unknown_model_is_an_error() {
        assert!(ModelFamily::parse("medium").is_err());
        assert_eq!(
            ModelFamily::parse("large-v3-turbo").expect("model"),
            ModelFamily::Turbo
        );
    }

    #[test]
    fn prompt_is_built_from_terms() {
        assert_eq!(AsrParams::prompt_from_terms(&[]), None);
        assert_eq!(
            AsrParams::prompt_from_terms(&[" ДФ ".into(), String::new(), "ПБС".into()]),
            Some("ДФ, ПБС".into())
        );
    }
}
