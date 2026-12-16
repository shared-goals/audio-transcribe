//! Serving a recording to the webview: a token per path, and the byte range a media element asks
//! for. The webview cannot seek in a file path, so it asks for ranges instead.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use crate::util::text_sha256;

/// Token → path for the tracks the window currently offers.
#[derive(Debug, Default)]
pub struct Media {
    tokens: Mutex<HashMap<String, PathBuf>>,
}

impl Media {
    /// The token for `path`; registering the same path twice yields the same token.
    pub fn register(&self, path: PathBuf) -> String {
        let token = text_sha256(&path.to_string_lossy());
        self.tokens().insert(token.clone(), path);
        token
    }

    pub fn lookup(&self, token: &str) -> Option<PathBuf> {
        self.tokens().get(token).cloned()
    }

    fn tokens(&self) -> MutexGuard<'_, HashMap<String, PathBuf>> {
        self.tokens
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
}

/// `bytes=start-end` with an open end and clamping; `None` for anything unusable. No header means
/// the whole file.
pub fn byte_range(requested: Option<&str>, len: u64) -> Option<(u64, u64)> {
    let Some(value) = requested else {
        return len.checked_sub(1).map(|last| (0, last));
    };
    let spec = value.trim().strip_prefix("bytes=")?;
    let (start, end) = spec.split_once('-')?;
    if start.is_empty() {
        let suffix: u64 = end.trim().parse().ok()?;
        let start = len.saturating_sub(suffix);
        return len.checked_sub(1).map(|last| (start, last));
    }
    let start: u64 = start.trim().parse().ok()?;
    if start >= len {
        return None;
    }
    let end = if end.trim().is_empty() {
        len - 1
    } else {
        end.trim().parse::<u64>().ok()?.min(len - 1)
    };
    (end >= start).then_some((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_range_covers_closed_open_and_out_of_bounds() {
        assert_eq!(byte_range(Some("bytes=0-9"), 100), Some((0, 9)));
        assert_eq!(byte_range(Some("bytes=90-"), 100), Some((90, 99)));
        assert_eq!(
            byte_range(Some("bytes=0-999"), 100),
            Some((0, 99)),
            "clamped"
        );
        assert_eq!(byte_range(Some("bytes=-10"), 100), Some((90, 99)), "suffix");
        assert_eq!(
            byte_range(None, 100),
            Some((0, 99)),
            "no header is the whole file"
        );
        assert_eq!(byte_range(Some("bytes=100-"), 100), None, "past EOF");
        assert_eq!(byte_range(Some("bytes=99-98"), 100), None, "backwards");
        assert_eq!(byte_range(Some("pages=1-2"), 100), None, "not a byte range");
        assert_eq!(byte_range(None, 0), None, "an empty file has no range");
        assert_eq!(byte_range(Some("bytes=-10"), 0), None);
    }

    #[test]
    fn media_token_round_trips_and_repeats() {
        let media = Media::default();
        let path = PathBuf::from("/Users/demo/Movies/talk.m4a");
        let token = media.register(path.clone());
        assert_eq!(
            media.lookup(&token),
            Some(path.clone()),
            "the token maps back to the path"
        );
        assert_eq!(media.register(path), token, "the same path keeps its token");
        assert_eq!(media.lookup("nope"), None);
        assert!(!token.contains('/'), "a token is one URL segment");
    }
}
