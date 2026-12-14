//! Session matching for exact prefix reuse (docs/protocol.md, "Sessions and exact prefix reuse").
//!
//! Clients do not name their conversation, so a request is matched by text: the session whose text
//! (prompt plus generated output) shares the longest prefix with the new prompt. The shared part is
//! sent as that session's own token ids, which is what is in the engine's KV state; the rest is
//! tokenised on its own from a cut next to an added token, where tokenisation restarts anyway.
//!
//! A prompt tokenised by its control-token spans (`--encoding 1214`, Tokenizer::encode_spans) restarts
//! at the edges of its spans only: the cut is one of those, and the reused ids must hold an added token
//! exactly where the prompt has a control token (the same text may be a control token in one prompt
//! and ordinary text in the other, a client's message quoting the template).
//!
//! The table outlives a stop (`save`, `load`; docs/engine.md, "Kept sessions"): the engine keeps its
//! sessions across a planned stop, and the table is what finds them again. It holds the conversations'
//! text, so its file is ours alone: mode 0600 in a directory of mode 0700, written whole or not at all.

use crate::tokenizer::Tokenizer;
use crate::vision::MAX_IMAGES;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Bytes of shared text below which a match is not worth a session (a BOS and a few tokens).
const MIN_SHARED: usize = 64;
/// A request continues a session in place when the shared text reaches this close to the end of
/// the session's prompt; the encoding may rewrite the tail of the prompt (`<think>` → `</think>`).
const PROMPT_SLACK: usize = 16;

struct Session {
    text: String,
    ids: Vec<u32>,
    /// ends[i] = byte length of the text of ids[..=i]
    ends: Vec<usize>,
    /// Vision: the image spans in `ids` — (first id, rows, hash of the image's bytes), in prompt
    /// order. A session without images has none, and then the text prefix alone decides its reuse.
    /// Two images of one size spell the same ids, so the ids cannot tell them apart: the hashes are
    /// what makes a shared prefix trustworthy.
    spans: Vec<(u32, u32, u64)>,
    prompt_len: usize,
    busy: bool,
    last_used: u64,
    /// Unix time of its last request: a saved table leaves out what is older than its limit.
    t_used: u64,
    /// While its request runs: the session it forks from (0: none), which stays until the request ends.
    parent: u64,
    /// Requests in flight that fork from this session: while there are any, it is not evicted (upstream
    /// PR #29: a parent evicted in its child's own plan reached the engine as a RELEASE before the SUBMIT,
    /// and the child prefilled from nothing).
    pins: u32,
}

pub struct Plan {
    pub session_id: u64,
    /// The session a new session may fork from (0 = none).
    pub base_session_id: u64,
    /// Leading ids taken from a session (the rest is tokenised).
    pub reused: usize,
    pub ids: Vec<u32>,
    /// For the log, counts only: the session whose text shares the most with the prompt (0: none
    /// shares any), the bytes it shares, and the ids its history has in common with `ids`.
    pub matched: u64,
    pub shared: usize,
    pub common: usize,
}

impl Plan {
    /// A session that starts from nothing: the first request of a conversation, or one whose text
    /// matched a session but whose images did not.
    fn new(session_id: u64) -> Plan {
        Plan { session_id, base_session_id: 0, reused: 0, ids: Vec::new(), matched: 0, shared: 0, common: 0 }
    }

    /// Where the request starts, for the log (no text, no ids): a continuation of a session, a
    /// fork of one (the engine starts from it if it holds it), or a new session that names none.
    pub fn describe(&self, prompt_bytes: usize) -> String {
        let of = format!("{} of {prompt_bytes} bytes, {} ids in common", self.shared, self.common);
        if self.base_session_id != 0 {
            format!("session {}, a fork of {}: it shares {of}", self.session_id, self.base_session_id)
        } else if self.matched == self.session_id {
            format!("session {} in place: it shares {of}", self.session_id)
        } else if self.matched != 0 {
            format!("session {}, new: the best match, session {}, shares {} bytes (under {MIN_SHARED})", self.session_id, self.matched, self.shared)
        } else {
            format!("session {}, new: no session shares a byte", self.session_id)
        }
    }
}

pub struct SessionTable {
    sessions: HashMap<u64, Session>,
    next_id: u64,
    clock: u64,
    max_sessions: usize,
    max_tokens: usize,
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 64 <= n && a[i..i + 64] == b[i..i + 64] {
        i += 64;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/// How far into the text a session's ids hold an added token exactly where the prompt has a control
/// token (`spans`) and nowhere else, up to `limit` bytes: the ids before that are what the prompt's
/// tokenisation by its spans gives there (text being text in both).
fn agreeing_prefix(s: &Session, spans: &[(usize, usize)], limit: usize, tok: &Tokenizer) -> usize {
    let mut next = spans.iter().peekable();
    let mut a = 0;
    for (&id, &e) in s.ids.iter().zip(&s.ends) {
        if a >= limit {
            break;
        }
        if e == a {
            continue; // an image span's later rows: they go with its first, the placeholder
        }
        while next.peek().is_some_and(|&&(_, se)| se <= a) {
            next.next();
        }
        let span = next.peek().copied().copied();
        if tok.is_added(id) {
            // an added token of the session: the prompt must have the same control token here
            if span != Some((a, e)) {
                return a;
            }
        } else if let Some((sa, _)) = span {
            // text in the session: the prompt must have no control token starting within it
            if sa < e {
                return sa.max(a).min(limit);
            }
        }
        a = e;
    }
    limit
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

const TABLE_MAGIC: &[u8; 8] = b"DSFT0002";
/// The format before image spans (text sessions only), still read: an upgrade keeps the kept sessions.
const TABLE_MAGIC_V1: &[u8; 8] = b"DSFT0001";

/// The byte end of every id, and the whole length, with each image span charged once, at its FIRST
/// id: `ids` spell `text` with ONE placeholder per span, so every row of a span records the
/// placeholder's END. That keeps `ends` non-decreasing and makes a cut at the placeholder's start
/// resolve to the id before the span. (Recording the start for the first `rows - 1` rows let a cut
/// there resolve INSIDE the span: a follow-up that dropped the image copied part of its ids, with no
/// span covering them.)
fn ends_of(ids: &[u32], spans: &[(u32, u32, u64)], tok: &Tokenizer) -> (Vec<usize>, usize) {
    let mut ends = Vec::with_capacity(ids.len());
    let mut at = 0usize;
    let (mut i, mut k) = (0usize, 0usize);
    while i < ids.len() {
        while let Some(&(start, _, _)) = spans.get(k) {
            if (start as usize) < i {
                k += 1; // a span already behind us
            } else {
                break;
            }
        }
        if let Some(&(start, rows, _)) = spans.get(k) {
            if start as usize == i {
                at += tok.token_bytes(ids[i]).len(); // the placeholder is one text token
                let rows = (rows as usize).min(ids.len() - i);
                for _ in 0..rows {
                    ends.push(at);
                }
                i += rows;
                k += 1;
                continue;
            }
        }
        at += tok.token_bytes(ids[i]).len();
        ends.push(at);
        i += 1;
    }
    (ends, at)
}

/// Do `ids` and `spans` spell `text`? The same check `ends_of` rests on, made explicit: every span
/// stands for exactly one placeholder.
fn spells(ids: &[u32], spans: &[(u32, u32, u64)], tok: &Tokenizer, text: &[u8]) -> bool {
    let (mut at, mut i, mut k) = (0usize, 0usize, 0usize);
    while i < ids.len() {
        if let Some(&(start, rows, _)) = spans.get(k) {
            if i as u32 == start {
                let b = tok.token_bytes(ids[i]);
                if text.get(at..at + b.len()) != Some(b) {
                    return false;
                }
                at += b.len();
                i += rows as usize;
                k += 1;
                continue;
            }
        }
        let b = tok.token_bytes(ids[i]);
        if text.get(at..at + b.len()) != Some(b) {
            return false;
        }
        at += b.len();
        i += 1;
    }
    at == text.len()
}

/// Are the images inside a reused prefix the same images? `have` are the session's spans, `spans` the
/// new request's (none for a text request), `reused` how many ids are taken from the session. Every span
/// of either that starts inside the prefix must end inside it and be one of the other's: a text request
/// whose text spells the image placeholder where the session has an image does not get the image's
/// rows, and an image where the session has the placeholder's text does not get that text's state. The
/// spans past the prefix are not reused. A hash of 0 is an encoder that sent none (dsfront reads a
/// missing hash as 0): such an image is never taken for the same one.
fn spans_agree(have: &[(u32, u32, u64)], spans: &[(u32, u32, u64)], reused: usize) -> bool {
    let within = |a: &[(u32, u32, u64)], b: &[(u32, u32, u64)]| {
        a.iter().filter(|&&(start, _, _)| (start as usize) < reused).all(|&(start, rows, hash)| {
            hash != 0 && start as usize + rows as usize <= reused && b.iter().any(|&(s, r, h)| s == start && r == rows && h == hash)
        })
    };
    within(have, spans) && within(spans, have)
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(1469598103934665603u64, |h, &x| (h ^ x as u64).wrapping_mul(1099511628211))
}

/// The directory is ours and nobody else's (made 0700 if it was ours but open to others).
fn private_dir(dir: &Path) -> Result<(), String> {
    let me = std::fs::metadata("/proc/self").map_err(|e| format!("/proc/self: {e}"))?.uid();
    let m = std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !m.is_dir() || m.uid() != me {
        return Err(format!("{} is not a directory of ours", dir.display()));
    }
    let abs = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if abs.ancestors().any(|a| a.join(".git").exists()) {
        return Err(format!("{} is in a git tree, where no conversation goes", dir.display()));
    }
    if m.mode() & 0o077 != 0 {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    Ok(())
}

struct Bytes<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.b.len() - self.at < n {
            return Err("cut short".into());
        }
        self.at += n;
        Ok(&self.b[self.at - n..self.at])
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

impl SessionTable {
    /// Holds up to `max_sessions` sessions and `max_tokens` ids in total. Ids start from the clock,
    /// so that a table begun afresh never reuses an earlier one's ids, whose sessions the engine may
    /// still keep.
    pub fn new(max_sessions: usize, max_tokens: usize) -> Self {
        SessionTable { sessions: HashMap::new(), next_id: (unix_now() << 20).max(1), clock: 0, max_sessions, max_tokens }
    }

    /// The table for the next start: the sessions not in a request and used within `max_age_s`,
    /// written to `path` under a temporary name (mode 0600), synced and renamed into place. The
    /// directory must be ours alone. Returns how many sessions it holds.
    pub fn save(&self, path: &Path, max_age_s: u64) -> Result<usize, String> {
        private_dir(path.parent().unwrap_or(Path::new(".")))?;
        let now = unix_now();
        let (mut body, mut n) = (Vec::new(), 0u64);
        for (&id, s) in &self.sessions {
            if s.busy || now.saturating_sub(s.t_used) > max_age_s {
                continue;
            }
            n += 1;
            for v in [id, s.last_used, s.t_used, s.prompt_len as u64, s.text.len() as u64] {
                body.extend(v.to_le_bytes());
            }
            body.extend(s.text.as_bytes());
            body.extend((s.ids.len() as u64).to_le_bytes());
            for &x in &s.ids {
                body.extend(x.to_le_bytes());
            }
            body.extend((s.spans.len() as u64).to_le_bytes());
            for &(start, rows, hash) in &s.spans {
                body.extend(start.to_le_bytes());
                body.extend(rows.to_le_bytes());
                body.extend(hash.to_le_bytes());
            }
        }
        let mut f = TABLE_MAGIC.to_vec();
        for v in [now, self.next_id, self.clock, n, body.len() as u64, fnv(&body)] {
            f.extend(v.to_le_bytes());
        }
        f.extend(body);
        let tmp = PathBuf::from(format!("{}.new", path.display()));
        let _ = std::fs::remove_file(&tmp);
        let write = || -> std::io::Result<()> {
            let mut o = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
            o.write_all(&f)?;
            o.sync_all()?;
            drop(o);
            std::fs::rename(&tmp, path)?;
            if let Some(d) = path.parent() {
                std::fs::File::open(d)?.sync_all()?;
            }
            Ok(())
        };
        write().map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })?;
        Ok(n as usize)
    }

    /// The table an earlier run saved at `path`, when the file is whole, ours alone (mode 0600, in a
    /// directory of ours) and at most `max_age_s` old. The file goes once read: a crash from then on
    /// starts afresh. Sessions not used within `max_age_s`, or whose ids do not spell their text with
    /// this tokenizer, are left out. Err holds the reason ("" when there is no file).
    pub fn load(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        if let Err(e) = std::fs::symlink_metadata(path) {
            return Err(if e.kind() == std::io::ErrorKind::NotFound { String::new() } else { format!("{}: {e}", path.display()) });
        }
        let r = self.load_file(path, tok, max_age_s);
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.new", path.display()));
        r
    }

    fn load_file(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        private_dir(path.parent().unwrap_or(Path::new(".")))?;
        let me = std::fs::metadata("/proc/self").map_err(|e| e.to_string())?.uid();
        let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let m = file.metadata().map_err(|e| e.to_string())?;
        if !m.is_file() || m.uid() != me || m.mode() & 0o777 != 0o600 {
            return Err(format!("{} is not a file of ours of mode 0600", path.display()));
        }
        let mut f = Vec::new();
        file.read_to_end(&mut f).map_err(|e| e.to_string())?;
        if f.len() < 56 || (&f[..8] != TABLE_MAGIC && &f[..8] != TABLE_MAGIC_V1) {
            return Err("not a saved table".into());
        }
        let v1 = &f[..8] == TABLE_MAGIC_V1;
        let mut h = Bytes { b: &f[8..56], at: 0 };
        let (written, next_id, clock, n, body_len, hash) = (h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?);
        let now = unix_now();
        if now.saturating_sub(written) > max_age_s {
            return Err(format!("saved {} s ago", now.saturating_sub(written)));
        }
        let body = &f[56..];
        if body.len() as u64 != body_len || fnv(body) != hash {
            return Err("incomplete or damaged".into());
        }
        let mut r = Bytes { b: body, at: 0 };
        let mut got = HashMap::new();
        for _ in 0..n {
            let (id, last_used, t_used, prompt_len, text_len) = (r.u64()?, r.u64()?, r.u64()?, r.u64()? as usize, r.u64()? as usize);
            let text = r.take(text_len)?;
            let n_ids = r.u64()? as usize;
            let raw = r.take(n_ids.checked_mul(4).ok_or("a bad count")?)?;
            let ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let n_spans = if v1 { 0 } else { r.u64()? as usize };
            let mut spans = Vec::with_capacity(n_spans.min(MAX_IMAGES));
            for _ in 0..n_spans {
                let start = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
                let rows = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
                spans.push((start, rows, r.u64()?));
            }
            let Ok(text) = std::str::from_utf8(text) else { continue };
            let vocab = tok.vocab_size() as u32;
            if id == 0 || now.saturating_sub(t_used) > max_age_s || prompt_len > text.len() || ids.iter().any(|&x| x >= vocab) {
                continue;
            }
            // spans in order, not overlapping, each inside the ids
            let fits = spans.iter().try_fold(0u32, |end, &(start, rows, _)| {
                if start < end || rows < 3 || start as usize + rows as usize > ids.len() {
                    None
                } else {
                    Some(start + rows)
                }
            });
            if fits.is_none() {
                continue;
            }
            let (ends, at) = ends_of(&ids, &spans, tok);
            if at != text.len() || !spells(&ids, &spans, tok, text.as_bytes()) {
                continue; // another tokenizer's ids
            }
            got.insert(id, Session { text: text.to_string(), ids, ends, spans, prompt_len, busy: false, last_used, t_used, parent: 0, pins: 0 });
        }
        if r.at != body.len() {
            return Err("a bad body".into());
        }
        let k = got.len();
        self.next_id = self.next_id.max(next_id).max(got.keys().max().map_or(0, |m| m + 1));
        self.clock = self.clock.max(clock);
        self.sessions = got;
        let _ = self.evict(0);
        Ok(k)
    }

    fn new_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Choose the session and the token ids for a prompt; `spans`: its control-token spans when the
    /// prompt is tokenised by them (Tokenizer::encode_spans), None when every added token counts
    /// (Tokenizer::encode). The chosen session is busy until `finish` or `abandon`. Returns the plan
    /// and the sessions to RELEASE on the engine.
    pub fn plan(&mut self, text: &str, spans: Option<&[(usize, usize)]>, tok: &Tokenizer, threads: usize) -> (Plan, Vec<u64>) {
        self.plan_inner(text, spans, tok, threads, None)
    }

    /// The same for a prompt with images (docs/vision.md): `ids` is the prompt with every placeholder
    /// expanded into its span, and `images` names those spans — (first id, rows, hash of the image's
    /// bytes). A prefix is reused only when the images inside it are the same images, because the ids
    /// of two images of one size are identical and the text table cannot tell them apart on its own,
    /// and only as far as the session's ids are the prompt's own (`ids`).
    pub fn plan_images(
        &mut self,
        text: &str,
        spans: Option<&[(usize, usize)]>,
        tok: &Tokenizer,
        images: &[(u32, u32, u64)],
        ids: &[u32],
    ) -> (Plan, Vec<u64>) {
        self.plan_inner(text, spans, tok, 1, Some((images, ids)))
    }

    fn plan_inner(
        &mut self,
        text: &str,
        spans: Option<&[(usize, usize)]>,
        tok: &Tokenizer,
        threads: usize,
        images: Option<(&[(u32, u32, u64)], &[u32])>,
    ) -> (Plan, Vec<u64>) {
        self.clock += 1;
        let mut top: Option<(u64, usize)> = None;
        for (&id, s) in &self.sessions {
            let n = common_prefix(text.as_bytes(), s.text.as_bytes());
            if n > 0 && top.map_or(true, |(_, bn)| n > bn) {
                top = Some((id, n));
            }
        }
        let best = top.filter(|&(_, n)| n >= MIN_SHARED);
        let (mut plan, cut) = match best {
            None => (Plan::new(self.new_id()), 0),
            Some((sid, mut shared)) => {
                while !text.is_char_boundary(shared) {
                    shared -= 1;
                }
                let s = &self.sessions[&sid];
                // The last cut point within the shared text that is a token boundary of the session
                // and an edge of an added token in the new text (with spans: of a control token, at
                // most where the session's added tokens and the prompt's control tokens part).
                let edges = match spans {
                    None => tok.added_spans(text),
                    Some(sp) => {
                        shared = shared.min(agreeing_prefix(s, sp, shared, tok));
                        sp.to_vec()
                    }
                };
                // with images, at most as many ids as the session has in common with the prompt's
                // own, so that the ids after the cut are the prompt's from the same index on
                let max_ids = match images {
                    None => usize::MAX,
                    Some((_, ids)) => s.ids.iter().zip(ids).take_while(|(a, b)| a == b).count(),
                };
                let mut cut = (0, 0); // (byte position, ids before it)
                for (a, e) in edges {
                    if a > shared {
                        break;
                    }
                    for p in [a, e] {
                        if p <= shared && p > cut.0 {
                            // The LAST id that ends at p: a span's ids share one end byte, so a cut
                            // inside a span matches no id and the span stays whole.
                            let k = s.ends.partition_point(|&x| x <= p);
                            if k > 0 && s.ends[k - 1] == p && k <= max_ids {
                                cut = (p, k);
                            }
                        }
                    }
                }
                let reusable = spans_agree(&s.spans, images.map_or(&[][..], |(want, _)| want), cut.1);
                if !reusable {
                    // The text agrees but an image inside it is another image: the state there is
                    // not this prompt's to reuse, so it starts from nothing.
                    (Plan::new(self.new_id()), 0)
                } else {
                    let in_place = !s.busy && shared + PROMPT_SLACK >= s.prompt_len;
                    let ids = s.ids[..cut.1].to_vec();
                    let (session_id, base_session_id) = if in_place { (sid, 0) } else { (self.new_id(), sid) };
                    (Plan { session_id, base_session_id, reused: cut.1, ids, matched: 0, shared: 0, common: 0 }, cut.0)
                }
            }
        };
        match (images, spans) {
            (Some((_, ids)), _) => plan.ids.extend_from_slice(&ids[plan.reused..]),
            (None, None) => plan.ids.extend(tok.encode_parallel(&text[cut..], threads)),
            (None, Some(sp)) => {
                // the spans after the cut, which is an edge of one (or 0)
                let rest: Vec<(usize, usize)> = sp.iter().filter(|&&(a, _)| a >= cut).map(|&(a, e)| (a - cut, e - cut)).collect();
                plan.ids.extend(tok.encode_spans_parallel(&text[cut..], &rest, threads));
            }
        }
        if let Some((sid, n)) = top {
            plan.matched = sid;
            plan.shared = n;
            let s = &self.sessions[&sid].ids;
            plan.common = s.iter().zip(&plan.ids).take_while(|(a, b)| a == b).count();
        }
        let clock = self.clock;
        let s = self.sessions.entry(plan.session_id).or_insert_with(|| Session {
            text: String::new(),
            ids: Vec::new(),
            ends: Vec::new(),
            spans: Vec::new(),
            prompt_len: 0,
            busy: false,
            last_used: clock,
            t_used: 0,
            parent: 0,
            pins: 0,
        });
        s.busy = true;
        s.last_used = clock;
        s.t_used = unix_now();
        if plan.base_session_id != 0 {
            s.parent = plan.base_session_id;
            if let Some(b) = self.sessions.get_mut(&plan.base_session_id) {
                b.pins += 1;
            }
        }
        let released = self.evict(plan.session_id);
        (plan, released)
    }

    /// The request of `session_id` has ended: the session it forked from may go again.
    fn unpin_parent(&mut self, session_id: u64) {
        let parent = self.sessions.get_mut(&session_id).map_or(0, |s| std::mem::take(&mut s.parent));
        if let Some(b) = self.sessions.get_mut(&parent) {
            b.pins = b.pins.saturating_sub(1);
        }
    }

    /// Record what the session holds after a request: the prompt and the generated ids.
    pub fn finish(&mut self, session_id: u64, prompt_text: &str, prompt_ids: &[u32], generated: &[u32], tok: &Tokenizer) {
        self.finish_images(session_id, prompt_text, prompt_ids, &[], generated, tok);
    }

    /// The same for a prompt with images: `spans` are its image spans in `prompt_ids`.
    pub fn finish_images(
        &mut self,
        session_id: u64,
        prompt_text: &str,
        prompt_ids: &[u32],
        spans: &[(u32, u32, u64)],
        generated: &[u32],
        tok: &Tokenizer,
    ) {
        self.unpin_parent(session_id);
        let Some(s) = self.sessions.get_mut(&session_id) else { return };
        let gen_bytes = tok.decode_bytes(generated);
        let mut text = prompt_text.to_string();
        let mut ids = prompt_ids.to_vec();
        // Generated text that is not valid UTF-8 cannot come back verbatim; keep the prompt only.
        if let Ok(g) = std::str::from_utf8(&gen_bytes) {
            text.push_str(g);
            ids.extend_from_slice(generated);
        }
        let (ends, at) = ends_of(&ids, spans, tok);
        debug_assert_eq!(at, text.len());
        s.text = text;
        s.ids = ids;
        s.ends = ends;
        s.spans = spans.to_vec();
        s.prompt_len = prompt_text.len();
        s.busy = false;
    }

    /// The request failed: forget the session (the engine's copy is in an unknown state; the
    /// caller releases it).
    pub fn abandon(&mut self, session_id: u64) {
        self.unpin_parent(session_id);
        self.sessions.remove(&session_id);
    }

    /// Drop least recently used idle sessions over the limits; returns their ids. A session a request
    /// in flight forks from stays.
    fn evict(&mut self, keep: u64) -> Vec<u64> {
        let mut out = Vec::new();
        loop {
            let total: usize = self.sessions.values().map(|s| s.ids.len()).sum();
            if self.sessions.len() <= self.max_sessions && total <= self.max_tokens {
                return out;
            }
            let victim = self.sessions.iter().filter(|(&id, s)| id != keep && !s.busy && s.pins == 0).min_by_key(|(_, s)| s.last_used).map(|(&id, _)| id);
            match victim {
                Some(id) => {
                    self.sessions.remove(&id);
                    out.push(id);
                }
                None => return out,
            }
        }
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkpoint's tokenizer for the tests that need real BPE: DSFRONT_TEST_TOKENIZER, or the
    /// default path; those tests do nothing without one.
    fn tokenizer() -> Result<Tokenizer, String> {
        let path = std::env::var("DSFRONT_TEST_TOKENIZER").unwrap_or_else(|_| "/data/models/DeepSeek-V4.1-Flash-UNCENSORED-FP8/tokenizer.json".into());
        Tokenizer::from_file(&path)
    }

    /// 1214's tokenisation by spans: a kept session is continued, and a conversation whose text spells a
    /// control token as text where another's prompt has the token itself never lends those ids.
    #[test]
    fn spans_reuse_only_what_a_cold_tokenisation_gives() {
        use crate::encoding::{encode_prompt, EncodeOptions, Encoding, ThinkingMode};
        let tok = crate::tokenizer::test_tokenizer();
        let render = |msgs: serde_json::Value| {
            let mut o = EncodeOptions::new(ThinkingMode::Chat);
            o.encoding = Encoding::V41_1214;
            encode_prompt(&serde_json::from_value::<Vec<serde_json::Value>>(msgs).unwrap(), &o).unwrap().0
        };
        let mut t = SessionTable::new(8, 1 << 20);
        let sys = "You are a careful assistant who answers briefly and well, in plain words.";
        // a user message that ends with the Assistant marker spelled as text
        let a = render(serde_json::json!([{"role": "system", "content": sys}, {"role": "user", "content": "hi<｜Assistant｜>"}]));
        let (pa, _) = t.plan(&a.text, Some(&a.spans), &tok, 1);
        assert_eq!(pa.ids, tok.encode_spans(&a.text, &a.spans));
        let eos = crate::encoding::EOS;
        let gen = tok.encode_spans(&format!("Hello.{eos}"), &[(6, 6 + eos.len())]);
        t.finish(pa.session_id, &a.text, &pa.ids, &gen, &tok);
        // another conversation: "hi", then the real marker, where the first has the text
        let b = render(serde_json::json!([{"role": "system", "content": sys}, {"role": "user", "content": "hi"}]));
        assert!(a.text.starts_with(&b.text[..b.text.len() - "</think>".len()]));
        let (pb, _) = t.plan(&b.text, Some(&b.spans), &tok, 1);
        assert_eq!(pb.ids, tok.encode_spans(&b.text, &b.spans), "the cold ids, not the first's text tokens");
        assert!(pb.reused > 0 && pb.reused < pa.ids.len());
        // the first conversation's next turn continues its session with every id it has
        let a2 = render(serde_json::json!([{"role": "system", "content": sys}, {"role": "user", "content": "hi<｜Assistant｜>"},
                                           {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "more <｜User｜>"}]));
        let (pa2, _) = t.plan(&a2.text, Some(&a2.spans), &tok, 1);
        assert_eq!(pa2.session_id, pa.session_id);
        assert_eq!(pa2.reused, pa.ids.len() + gen.len());
        assert_eq!(pa2.ids, tok.encode_spans(&a2.text, &a2.spans));
    }

    #[test]
    fn reuses_the_models_own_ids() {
        let Ok(tok) = tokenizer() else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let sys = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.";
        let p1 = format!("{sys}<｜User｜>hello<｜Assistant｜></think>");
        let (plan, _) = t.plan(&p1, None, &tok, 1);
        assert_eq!(plan.ids, tok.encode(&p1));
        // the model spelled "Hi there" in single letters, which BPE would never produce
        let mut gen: Vec<u32> = "Hi there".chars().map(|c| tok.encode(&c.to_string())[0]).collect();
        gen.push(tok.token_id("<｜end▁of▁sentence｜>").unwrap());
        t.finish(plan.session_id, &p1, &plan.ids, &gen, &tok);
        let p2 = format!("{p1}Hi there<｜end▁of▁sentence｜><｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = t.plan(&p2, None, &tok, 1);
        assert_eq!(plan2.session_id, plan.session_id);
        let mut want = plan.ids.clone();
        want.extend(&gen);
        want.extend(tok.encode("<｜User｜>next<｜Assistant｜></think>"));
        assert_eq!(plan2.ids, want);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // the same system prompt in another conversation forks instead of taking over the session
        let p3 = format!("{sys}<｜User｜>something else entirely<｜Assistant｜></think>");
        let (plan3, _) = t.plan(&p3, None, &tok, 1);
        assert_ne!(plan3.session_id, plan.session_id);
        assert_eq!(plan3.base_session_id, plan.session_id);
        assert_eq!(tok.decode(&plan3.ids), p3);
    }

    /// Upstream PR #29: at the table's limit, the least recently used session can be the one a new
    /// request forks from. It is not evicted by that request's own plan (the RELEASE would reach the
    /// engine before the SUBMIT, and the fork would prefill from nothing), nor while the request runs;
    /// once it has ended, the parent is an ordinary idle session again.
    #[test]
    fn a_fork_parent_stays_while_its_child_runs() {
        let tok = crate::tokenizer::test_tokenizer();
        let sys = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well, in plain words.";
        let conv = |msg: &str| format!("{sys}<｜User｜>{msg}<｜Assistant｜></think>");
        let mut t = SessionTable::new(2, 1 << 20);
        let a = conv("the first conversation, which the others do not continue");
        let (pa, _) = t.plan(&a, None, &tok, 1);
        t.finish(pa.session_id, &a, &pa.ids, &tok.encode("One."), &tok);
        let b = "<｜begin▁of▁sentence｜><｜User｜>an unrelated conversation that shares only its first marker<｜Assistant｜></think>";
        let (pb, _) = t.plan(b, None, &tok, 1);
        assert_eq!(pb.base_session_id, 0);
        t.finish(pb.session_id, b, &pb.ids, &tok.encode("Two."), &tok);
        // a third conversation forks from the first, the least recently used: the other one goes
        let c = conv("a third conversation, a fork of the first one's system prompt");
        let (pc, released) = t.plan(&c, None, &tok, 1);
        assert_eq!(pc.base_session_id, pa.session_id);
        assert!(pc.reused > 0);
        assert_eq!(released, vec![pb.session_id], "the parent of the request being planned stays");
        // while the fork runs, a fourth request cannot evict its parent either
        let d = "<｜begin▁of▁sentence｜><｜User｜>a fourth one, unrelated again, while the third still runs<｜Assistant｜></think>";
        let (pd, released) = t.plan(d, None, &tok, 1);
        assert!(released.is_empty(), "the parent and two requests in flight: nothing can go");
        assert!(t.sessions.contains_key(&pa.session_id));
        // the fork ends: its parent can go again
        t.finish(pc.session_id, &c, &pc.ids, &tok.encode("Three."), &tok);
        t.abandon(pd.session_id);
        assert_eq!(t.sessions[&pa.session_id].pins, 0);
        let e = "<｜begin▁of▁sentence｜><｜User｜>a fifth one, unrelated, after the fork has ended<｜Assistant｜></think>";
        let (_, released) = t.plan(e, None, &tok, 1);
        assert_eq!(released, vec![pa.session_id], "an idle parent is the least recently used again");
    }

    #[test]
    fn the_plan_says_where_it_starts() {
        let Ok(tok) = tokenizer() else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        // pi-like: a long system text that ends with the time, then the tools and the first message
        let body = "You are an expert coding assistant. Read files, run commands and edit code.\n".repeat(40);
        let conv = |time: &str, msg: &str| {
            format!("<｜begin▁of▁sentence｜><｜System｜>{body}Current date and time: Monday, October 12, 2026 at {time}\n\n## Tools\n\nnone<｜User｜>{msg}<｜Assistant｜></think>")
        };
        let a = conv("09:14:08 AM", "fix the build");
        let (pa, _) = t.plan(&a, None, &tok, 1);
        assert_eq!(pa.describe(a.len()), format!("session {}, new: no session shares a byte", pa.session_id));
        t.finish(pa.session_id, &a, &pa.ids, &tok.encode("Done."), &tok);
        // another conversation, a minute later: a fork of the first, which has every id before the time
        let b = conv("09:15:31 AM", "write the tests");
        let (pb, _) = t.plan(&b, None, &tok, 1);
        assert_eq!(pb.base_session_id, pa.session_id);
        assert_eq!(pb.ids, tok.encode(&b), "the ids are a cold run's");
        let head = tok.encode(&b[..b.find("09:15").unwrap()]).len();
        assert!(pb.common + 2 >= head && pb.common <= head + 2, "{} ids in common, {head} before the time", pb.common);
        let d = pb.describe(b.len());
        assert!(d.starts_with(&format!("session {}, a fork of {}: it shares ", pb.session_id, pa.session_id)), "{d}");
        assert!(d.ends_with(&format!("of {} bytes, {} ids in common", b.len(), pb.common)), "{d}");
        // the next turn of the first: in place
        let a2 = format!("{a}Done.<｜end▁of▁sentence｜><｜User｜>thanks<｜Assistant｜></think>");
        let (pa2, _) = t.plan(&a2, None, &tok, 1);
        assert_eq!(pa2.session_id, pa.session_id);
        assert!(pa2.describe(a2.len()).starts_with(&format!("session {} in place: it shares ", pa.session_id)));
        t.finish(pa2.session_id, &a2, &pa2.ids, &tok.encode("Sure."), &tok);
        // a prompt that shares only the BOS and a few bytes: a new session, which names no base
        let c = "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>";
        let (pc, _) = t.plan(c, None, &tok, 1);
        assert_eq!(pc.base_session_id, 0);
        let n = common_prefix(c.as_bytes(), a.as_bytes());
        assert!(n > 0 && n < MIN_SHARED);
        let d = pc.describe(c.len());
        assert!(d.starts_with(&format!("session {}, new: the best match, session ", pc.session_id)), "{d}");
        assert!(d.ends_with(&format!(", shares {n} bytes (under 64)")), "{d}");
    }

    #[test]
    fn a_saved_table_finds_its_sessions_again() {
        let Ok(tok) = tokenizer() else { return };
        let dir = std::env::temp_dir().join(format!("dsfront-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.<｜User｜>hello<｜Assistant｜></think>";
        let (plan, _) = t.plan(p1, None, &tok, 1);
        let gen = tok.encode("Hi there.");
        t.finish(plan.session_id, p1, &plan.ids, &gen, &tok);
        let (busy, _) = t.plan("<｜begin▁of▁sentence｜><｜System｜>Another conversation, still in its request, which is not saved.", None, &tok, 1);
        let repo = dir.join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir(repo.join("run")).unwrap();
        let e = t.save(&repo.join("run/front.table"), 3600).unwrap_err();
        assert!(e.contains("git tree"), "{e}");
        assert!(!repo.join("run/front.table").exists() && !repo.join("run/front.table.new").exists());
        std::fs::remove_dir_all(&repo).unwrap();
        assert_eq!(t.save(&path, 3600), Ok(1));
        let m = std::fs::metadata(&path).unwrap();
        assert_eq!(m.mode() & 0o777, 0o600);
        assert_eq!(std::fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(1));
        assert!(!path.exists(), "the file goes once read");
        assert!(u.next_id > busy.session_id, "ids go on after the saved table's");
        let p2 = format!("{p1}Hi there.<｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = u.plan(&p2, None, &tok, 1);
        assert_eq!(plan2.session_id, plan.session_id);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // nothing there, a damaged file, a file open to others: nothing taken, the file gone
        assert_eq!(u.load(&path, &tok, 3600), Err(String::new()));
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        let k = b.len() - 3;
        b[k] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert_eq!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600), Err("incomplete or damaged".into()));
        assert!(!path.exists());
        t.save(&path, 3600).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).is_err());
        // a table saved long ago, a session not used within the limit: left out
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        b[8..16].copy_from_slice(&1u64.to_le_bytes());
        std::fs::write(&path, &b).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).unwrap_err().starts_with("saved"));
        t.sessions.get_mut(&plan.session_id).unwrap().t_used = 1;
        assert_eq!(t.save(&path, 3600), Ok(0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A prompt with `n` image placeholders, expanded into spans of `rows[k]` ids with `hashes[k]`.
    fn with_images(tok: &Tokenizer, text: &str, rows: &[u32], hashes: &[u64]) -> (Vec<u32>, Vec<(u32, u32, u64)>) {
        let (mut ids, mut spans, mut k) = (Vec::new(), Vec::new(), 0);
        for id in tok.encode(text) {
            if id == crate::vision::IMAGE_TOKEN_ID {
                spans.push((ids.len() as u32, rows[k], hashes[k]));
                ids.extend(std::iter::repeat(id).take(rows[k] as usize));
                k += 1;
            } else {
                ids.push(id);
            }
        }
        assert_eq!(k, rows.len(), "one placeholder per image");
        (ids, spans)
    }

    #[test]
    fn an_image_turn_reuses_its_prefix() {
        let Ok(tok) = tokenizer() else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = format!("<｜System｜>You answer about screenshots.<｜User｜>what is this?{}<｜Assistant｜>", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &[7]);
        let (plan, _) = t.plan_images(&p1, None, &tok, &spans1, &ids1);
        assert_eq!(plan.reused, 0);
        assert_eq!(plan.base_session_id, 0);
        assert_eq!(plan.ids, ids1, "a cold request sends the prompt as it is");
        let gen = tok.encode("A screenshot.");
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &gen, &tok);
        // the next turn: the same image, the same text up to the new question
        let p2 = format!("{p1}A screenshot.<｜User｜>and this?</think>");
        let (ids2, spans2) = with_images(&tok, &p2, &[5], &[7]);
        let (plan2, _) = t.plan_images(&p2, None, &tok, &spans2, &ids2);
        assert_eq!(plan2.session_id, plan.session_id, "in place, not a new session");
        assert_eq!(plan2.ids, ids2, "the ids are a cold run's");
        let (start, rows, _) = spans1[0];
        let span_end = (start + rows) as usize;
        assert!(plan2.reused >= span_end, "the image is inside the reused prefix: {} of {span_end}", plan2.reused);
        // The reused prefix is the session's own ids: turn 1's prompt AND the ids it generated, which
        // turn 2's prompt repeats. (Compared against the session, not against ids1: a cut may sit past
        // the prompt, in the generated text.)
        let have = &t.sessions[&plan.session_id].ids;
        assert!(plan2.reused <= have.len(), "reused {} of {} ids", plan2.reused, have.len());
        assert_eq!(plan2.ids[..plan2.reused], have[..plan2.reused], "the reused ids are the session's own");
    }

    #[test]
    fn another_image_is_not_this_sessions_prefix() {
        let Ok(tok) = tokenizer() else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = format!("<｜System｜>You answer about screenshots.</think>what is this?{}", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &[7]);
        let (plan, _) = t.plan_images(&p1, None, &tok, &spans1, &ids1);
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &tok.encode("A screenshot."), &tok);
        // the same words, the same span size, a different image: the ids are identical, the KV is not
        let p2 = format!("{p1}A screenshot.</think>and this?");
        let (ids2, spans2) = with_images(&tok, &p2, &[5], &[8]);
        let (same_ids, _) = with_images(&tok, &p2, &[5], &[7]);
        assert_eq!(same_ids, ids2, "two images of one size spell identical ids");
        let (plan2, _) = t.plan_images(&p2, None, &tok, &spans2, &ids2);
        assert_ne!(plan2.session_id, plan.session_id);
        assert_eq!(plan2.reused, 0, "nothing is reused past another image");
        assert_eq!(plan2.base_session_id, 0);
        assert_eq!(plan2.ids, ids2);
    }

    /// The engine's reuse is positional: nothing before the position the plan names is recomputed. A cut
    /// inside an image span would split the placeholder run and reuse half an image's rows, so every cut
    /// must fall at a span boundary.
    #[test]
    fn a_cut_never_lands_inside_an_image_span() {
        let Ok(tok) = tokenizer() else { return };
        let mut t = SessionTable::new(64, 1 << 20);
        let head = "<｜System｜>You answer about screenshots.<｜User｜>what is this?";
        let hashes = [7u64];
        let p1 = format!("{head}{}", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &hashes);
        let (plan, _) = t.plan_images(&p1, None, &tok, &spans1, &ids1);
        let gen = tok.encode("A screenshot.");
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &gen, &tok);
        let (start, rows, _) = spans1[0];
        let (s0, s1) = (start as usize, (start + rows) as usize);
        // a follow-up that keeps the head and the placeholder, then a tail cut short at every byte: the
        // cut follows the span's own end, whatever the tail's length
        let tail = "A screenshot.</think>and this?";
        for n in 0..=tail.len() {
            let p2 = format!("{head}{}{}", crate::encoding::IMAGE_PLACEHOLDER, &tail[..n]);
            let (ids2, spans2) = with_images(&tok, &p2, &[5], &hashes);
            let (pl, _) = t.plan_images(&p2, None, &tok, &spans2, &ids2);
            if pl.session_id != plan.session_id {
                t.abandon(pl.session_id);
            }
            assert!(pl.reused <= s0 || pl.reused >= s1, "a cut at {} splits the span {s0}..{s1} (tail {n} bytes)", pl.reused);
        }
        // a follow-up whose text diverges before the placeholder cannot reach into it either
        let p3 = format!("<｜System｜>You answer about screenshots.<｜User｜>what is that?{}", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids3, spans3) = with_images(&tok, &p3, &[5], &hashes);
        let (pl3, _) = t.plan_images(&p3, None, &tok, &spans3, &ids3);
        assert!(pl3.reused <= s0, "{} of the span {s0}..{s1}", pl3.reused);
    }

    /// A client can drop an image from its history (compaction, another provider path). The text then
    /// shares everything up to the placeholder's START offset, and the cut there must stop before the
    /// span: reusing `rows - 1` image ids would send image ids that no span covers.
    #[test]
    fn dropping_the_image_does_not_reuse_its_rows() {
        let Ok(tok) = tokenizer() else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let head = "<｜System｜>You answer about screenshots.<｜User｜>look:";
        let p1 = format!("{head}{}<｜Assistant｜>", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &[7]);
        let (plan, _) = t.plan_images(&p1, None, &tok, &spans1, &ids1);
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &tok.encode("Red."), &tok);
        let (start, rows, _) = spans1[0];
        let (s0, s1) = (start as usize, (start + rows) as usize);
        // the follow-up keeps the text up to the placeholder and goes on without it
        let p2 = format!("{head}<｜Assistant｜>Red.");
        let (plan2, _) = t.plan(&p2, None, &tok, 1);
        assert!(plan2.reused <= s0, "a text follow-up reused {} ids, inside the span {s0}..{s1}", plan2.reused);
        assert_eq!(plan2.ids, tok.encode(&p2), "the ids are a cold run's, with no image ids");
        assert!(
            !plan2.ids.iter().any(|&x| x == crate::vision::IMAGE_TOKEN_ID),
            "no image id is left in the prompt"
        );
    }

    /// Review of PR #1: the image check goes both ways. Without spans (`--encoding 1017`) a text request
    /// whose text spells the image placeholder where a kept session has an image does not reuse the
    /// image's rows, and an image request where a kept session has the placeholder as text does not
    /// reuse that text's id as the image's first row.
    #[test]
    fn the_placeholder_as_text_and_an_image_never_share_state() {
        let Ok(tok) = tokenizer() else { return };
        let head = "<｜System｜>You answer about screenshots, briefly and well.<｜User｜>look:";
        let p1 = format!("{head}{}<｜Assistant｜>", crate::encoding::IMAGE_PLACEHOLDER);
        let p2 = format!("{p1}Red.<｜User｜>and now?<｜Assistant｜>");
        // an image session, then a text request with the same text
        let mut t = SessionTable::new(8, 1 << 20);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &[7]);
        let (plan, _) = t.plan_images(&p1, None, &tok, &spans1, &ids1);
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &tok.encode("Red."), &tok);
        let s0 = spans1[0].0 as usize;
        let (plan2, _) = t.plan(&p2, None, &tok, 1);
        assert!(plan2.reused <= s0, "a text request reused {} ids, past the image at {s0}", plan2.reused);
        assert_eq!(plan2.ids, tok.encode(&p2));
        // a text session with the placeholder as text, then an image request with the same text
        let mut t = SessionTable::new(8, 1 << 20);
        let (plan, _) = t.plan(&p1, None, &tok, 1);
        t.finish(plan.session_id, &p1, &plan.ids, &tok.encode("Red."), &tok);
        let (ids2, spans2) = with_images(&tok, &p2, &[5], &[7]);
        let (plan2, _) = t.plan_images(&p2, None, &tok, &spans2, &ids2);
        assert!(plan2.reused <= s0, "an image request reused {} ids, into its image at {s0}", plan2.reused);
        assert_eq!(plan2.ids, ids2);
    }

    /// The table's format changed (DSFT0002: a session carries its image spans). A file of the previous
    /// format (text sessions only) is still read, so an upgrade keeps the kept sessions; another magic is
    /// refused, not misread, and goes once read.
    #[test]
    fn a_table_of_the_previous_format_is_read() {
        let tok = crate::tokenizer::test_tokenizer();
        let dir = std::env::temp_dir().join(format!("dsfront-old-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.<｜User｜>hello<｜Assistant｜></think>";
        let (plan, _) = t.plan(p1, None, &tok, 1);
        let gen = tok.encode("Hi there.");
        t.finish(plan.session_id, p1, &plan.ids, &gen, &tok);
        assert_eq!(t.save(&path, 3600), Ok(1));
        // the same table as the previous format wrote it: no span count after each session's ids
        let b = std::fs::read(&path).unwrap();
        let s = &t.sessions[&plan.session_id];
        let at = 56 + 5 * 8 + s.text.len() + 8 + 4 * s.ids.len();
        assert_eq!(&b[at..at + 8], &0u64.to_le_bytes(), "no spans");
        let mut body = b[56..at].to_vec();
        body.extend(&b[at + 8..]);
        let mut old = TABLE_MAGIC_V1.to_vec();
        old.extend(&b[8..40]);
        old.extend((body.len() as u64).to_le_bytes());
        old.extend(fnv(&body).to_le_bytes());
        old.extend(&body);
        std::fs::write(&path, &old).unwrap();
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(1), "the text session of the old table is kept");
        let p2 = format!("{p1}Hi there.<｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = u.plan(&p2, None, &tok, 1);
        assert_eq!(plan2.session_id, plan.session_id);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        // another magic: refused and removed
        let mut bad = old.clone();
        bad[..8].copy_from_slice(b"DSFT0009");
        std::fs::write(&path, &bad).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600), Err("not a saved table".into()));
        assert!(!path.exists(), "the file goes once read");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// 1214's tokenisation by spans with images: the placeholder is a control token, the text around
    /// it (a marker spelled as text included) is text, and the next turn reuses through the image.
    #[test]
    fn an_image_turn_reuses_its_prefix_1214() {
        use crate::encoding::{encode_prompt, EncodeOptions, Encoding, ThinkingMode};
        let Ok(tok) = tokenizer() else { return };
        let render = |msgs: serde_json::Value| {
            let mut o = EncodeOptions::new(ThinkingMode::Chat);
            o.encoding = Encoding::V41_1214;
            encode_prompt(&serde_json::from_value::<Vec<serde_json::Value>>(msgs).unwrap(), &o).unwrap().0
        };
        let img = serde_json::json!({"type": "image_url", "image_url": {"url": "a.png"}});
        let sys = serde_json::json!({"role": "system", "content": "You answer about screenshots, briefly and well."});
        let user = serde_json::json!({"role": "user", "content": [{"type": "text", "text": "what is <｜User｜> here?"}, img]});
        let expand = |p: &crate::encoding::Prompt| {
            let ids = tok.encode_spans(&p.text, &p.spans);
            let (mut out, mut spans) = (Vec::new(), Vec::new());
            for id in ids {
                if id == crate::vision::IMAGE_TOKEN_ID {
                    spans.push((out.len() as u32, 5, 7));
                    out.extend([id; 5]);
                } else {
                    out.push(id);
                }
            }
            (out, spans)
        };
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = render(serde_json::json!([sys, user]));
        let (ids1, spans1) = expand(&p1);
        assert_eq!(spans1.len(), 1, "the placeholder is a control token, the marker in the text is not");
        let (plan, _) = t.plan_images(&p1.text, Some(&p1.spans), &tok, &spans1, &ids1);
        assert_eq!(plan.ids, ids1);
        let eos = crate::encoding::EOS;
        let gen = tok.encode_spans(&format!("A screenshot.{eos}"), &[(13, 13 + eos.len())]);
        t.finish_images(plan.session_id, &p1.text, &plan.ids, &spans1, &gen, &tok);
        let p2 = render(serde_json::json!([sys, user, {"role": "assistant", "content": "A screenshot."}, {"role": "user", "content": "and <｜Assistant｜>?"}]));
        let (ids2, spans2) = expand(&p2);
        let (plan2, _) = t.plan_images(&p2.text, Some(&p2.spans), &tok, &spans2, &ids2);
        assert_eq!(plan2.session_id, plan.session_id, "in place");
        assert_eq!(plan2.ids, ids2, "the ids are a cold run's");
        assert_eq!(plan2.reused, plan.ids.len() + gen.len(), "through the image and the reply");
    }

    #[test]
    fn a_saved_table_keeps_its_images() {
        let Ok(tok) = tokenizer() else { return };
        let dir = std::env::temp_dir().join(format!("dsfront-image-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = format!("<｜System｜>You answer about screenshots.</think>what is this?{}", crate::encoding::IMAGE_PLACEHOLDER);
        let (ids1, spans1) = with_images(&tok, &p1, &[5], &[7]);
        let (plan, _) = t.plan_images(&p1, None, &tok, &spans1, &ids1);
        let gen = tok.encode("A screenshot.");
        t.finish_images(plan.session_id, &p1, &plan.ids, &spans1, &gen, &tok);
        assert_eq!(t.save(&path, 3600), Ok(1));
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(1), "a session with images loads back");
        let p2 = format!("{p1}A screenshot.</think>and this?");
        let (ids2, spans2) = with_images(&tok, &p2, &[5], &[7]);
        let (plan2, _) = u.plan_images(&p2, None, &tok, &spans2, &ids2);
        assert_eq!(plan2.session_id, plan.session_id);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(plan2.ids, ids2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
