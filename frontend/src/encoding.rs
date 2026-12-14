//! Port of the publisher's DeepSeek-V4.1 chat encoding (`encoding/encoding.py`), text only.
//! A derivative of that MIT-licensed code (Copyright (c) 2023 DeepSeek, `ref/LICENSE-deepseek`; the
//! root `NOTICE`).
//!
//! Messages stay as JSON values (OpenAI chat format) and every function mirrors its Python
//! counterpart, including the quirks: Python truthiness (`content or ""`), `str()` of non-string
//! values formatted into templates, `json.dumps`/`json.loads` behaviour for tool schemas and
//! arguments (pyjson.rs), and an error wherever the Python raises. `dsfront enccheck` compares it
//! byte for byte with encoding.py over cases from tools/gen_encoding_cases.py.
//!
//! The prompt also carries the byte spans of its template control tokens (`Prompt`, 1214's
//! `_Prompt`), which `--encoding 1214` tokenises by (Tokenizer::encode_spans, `tokenize_prompt`);
//! `dsfront enccheck` checks those ids against 1214's encoding.py over cases from
//! tools/gen_tokenize_cases.py.
//!
//! The parse side has the reference's strict parser and `StreamParser`, an incremental decoder for
//! streamed output that finds DSML tool calls anywhere in the generation and reports malformed or
//! unfinished protocol as an error (`protocol_error`) instead of passing it on as content.

use crate::pyjson::{dumps as to_json, py_str, truthy, write_escaped};
use serde_json::{json, Map, Value};

pub const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML: &str = "｜DSML｜";
pub const USER_SP: &str = "<｜User｜>";
pub const ASSISTANT_SP: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_SP: &str = "<｜latest_reminder｜>";
pub const SYSTEM_SP: &str = "<｜System｜>";
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

const TASK_TOKENS: [(&str, &str); 6] = [
    ("action", "<｜action｜>"),
    ("query", "<｜query｜>"),
    ("authority", "<｜authority｜>"),
    ("domain", "<｜domain｜>"),
    ("title", "<｜title｜>"),
    ("read_url", "<｜read_url｜>"),
];

/// encoding.py's REASONING_EFFORT_MAPPINGS and default.
pub const EFFORT_NAMES: [(&str, i64); 4] = [("low", 25), ("high", 50), ("xhigh", 75), ("max", 100)];
/// DeepSeek-V4.1-Flash-1017's encoding.py: no "xhigh", and each name one step up.
pub const EFFORT_NAMES_1017: [(&str, i64); 3] = [("low", 50), ("high", 75), ("max", 100)];
pub const DEFAULT_EFFORT_NAME: &str = "high";

/// Which publisher's encoding.py the port follows. All are the V4.1 format; 1017's adds tool
/// namespaces (`namespace::name`), keeps the reasoning within a turn across tool calls (a user message
/// of tool results alone does not start a turn), keeps a tool result's own content blocks, merges tool
/// messages before images are collected, and renames the effort tiers (EFFORT_NAMES_1017). 1214's
/// renders the same text as 1017's and tokenises it differently: only the template's control tokens
/// (`Prompt::spans`) keep their ids, and the same strings in user text, tool results and the like are
/// ordinary text (Tokenizer::encode_spans).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Encoding {
    /// `deepseek-ai/DeepSeek-V4.1-Flash` @ fb2764a5 (ref/encoding), and its uncensored variant.
    #[default]
    V41,
    /// `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ 1bae0e10 (ref/encoding-1017).
    V41_1017,
    /// `deepseek-ai/DeepSeek-V4.1-Flash-1214`: 1017's prompt text, tokenised by its control-token spans.
    V41_1214,
}

impl Encoding {
    pub fn parse(s: &str) -> Result<Self, EncodeError> {
        match s {
            "v4.1" | "v41" => Ok(Encoding::V41),
            "1017" | "v4.1-1017" => Ok(Encoding::V41_1017),
            "1214" | "v4.1-1214" => Ok(Encoding::V41_1214),
            _ => Err(err(format!("unknown encoding `{s}`: v4.1, 1017 or 1214"))),
        }
    }

    /// 1017's prompt format (1214 renders the same text).
    pub fn is_1017(self) -> bool {
        matches!(self, Encoding::V41_1017 | Encoding::V41_1214)
    }

    /// Whether a prompt is tokenised by its control-token spans (Tokenizer::encode_spans) rather than
    /// by matching every added token wherever it occurs (Tokenizer::encode).
    pub fn tokenizes_spans(self) -> bool {
        self == Encoding::V41_1214
    }

    fn effort_names(self) -> &'static [(&'static str, i64)] {
        if self.is_1017() {
            &EFFORT_NAMES_1017
        } else {
            &EFFORT_NAMES
        }
    }
}

/// A rendered prompt and the byte ranges of its template control tokens, in order (1214's
/// `_Prompt`). The text is the same whatever the encoding; only 1214's tokenisation reads the spans.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prompt {
    pub text: String,
    pub spans: Vec<(usize, usize)>,
}

/// The eight grounding markers an assistant can write and be given back: control tokens in
/// assistant content, reasoning and tool-call arguments (1214's `_GROUNDING_TOKENS`).
pub const GROUNDING_TOKENS: [&str; 8] =
    ["<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>", "<｜/box｜>", "<｜box｜>", "<｜/ref｜>", "<｜ref｜>"];

impl Prompt {
    /// Ordinary text.
    fn push(&mut self, s: &str) {
        self.text.push_str(s);
    }

    /// A control token (nothing for an empty one, as `_special("")`).
    fn special(&mut self, s: &str) {
        if !s.is_empty() {
            let a = self.text.len();
            self.text.push_str(s);
            self.spans.push((a, self.text.len()));
        }
    }

    fn append(&mut self, p: Prompt) {
        let off = self.text.len();
        self.spans.extend(p.spans.into_iter().map(|(a, e)| (a + off, e + off)));
        self.text.push_str(&p.text);
    }

    /// Text in which every occurrence of `markers` (leftmost first; none is a prefix of another) is a
    /// control token: this module's own template text, the grounding markers of assistant text, and
    /// the image placeholders that process_image_messages wrote.
    fn marked(&mut self, s: &str, markers: &[&str]) {
        let mut rest = s;
        while let Some((p, m)) = markers.iter().filter_map(|m| rest.find(m).map(|p| (p, *m))).min_by_key(|&(p, _)| p) {
            self.push(&rest[..p]);
            self.special(m);
            rest = &rest[p + m.len()..];
        }
        self.push(rest);
    }

    fn join(parts: Vec<Prompt>, sep: &str) -> Prompt {
        let mut out = Prompt::default();
        for (i, part) in parts.into_iter().enumerate() {
            if i > 0 {
                out.push(sep);
            }
            out.append(part);
        }
        out
    }

    fn of(s: &str, markers: &[&str]) -> Prompt {
        let mut p = Prompt::default();
        p.marked(s, markers);
        p
    }
}

/// Assistant text (1214's `_assistant_content`): the grounding markers are control tokens.
fn assistant_text(s: &str) -> Prompt {
    Prompt::of(s, &GROUNDING_TOKENS)
}

/// Text that went through process_image_messages: the image placeholders in it are images (a
/// placeholder typed as text is refused before), so they are control tokens.
fn with_images(s: &str) -> Prompt {
    Prompt::of(s, &[IMAGE_PLACEHOLDER])
}

const TOOL_CALLS_BLOCK: &str = " calls";
const TOOL_CALL_TAG: &str = " invoke";
const TOOL_PARAM_TAG: &str = " parameter";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThinkingMode {
    Chat,
    Thinking,
}

impl ThinkingMode {
    pub fn parse(s: &str) -> Result<Self, EncodeError> {
        match s {
            "chat" => Ok(ThinkingMode::Chat),
            "thinking" => Ok(ThinkingMode::Thinking),
            _ => Err(err(format!("Invalid thinking_mode `{s}`"))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EncodeError(pub String);

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn err(s: impl Into<String>) -> EncodeError {
    EncodeError(s.into())
}

pub struct EncodeOptions<'a> {
    pub thinking_mode: ThinkingMode,
    pub context: Option<&'a [Value]>,
    pub drop_thinking: bool,
    pub add_default_bos_token: bool,
    /// An int in [1, 100] or one of the encoding's effort names; None (or JSON null) means the default.
    pub reasoning_effort: Option<&'a Value>,
    pub encoding: Encoding,
}

impl<'a> EncodeOptions<'a> {
    pub fn new(thinking_mode: ThinkingMode) -> Self {
        EncodeOptions {
            thinking_mode,
            context: None,
            drop_thinking: true,
            add_default_bos_token: true,
            reasoning_effort: None,
            encoding: Encoding::V41,
        }
    }
}

// ------------------------------------------------------------------ small helpers

fn get<'v>(m: &'v Value, k: &str) -> Option<&'v Value> {
    m.as_object().and_then(|o| o.get(k))
}

fn get_str<'v>(m: &'v Value, k: &str) -> Option<&'v str> {
    get(m, k).and_then(Value::as_str)
}

fn role(m: &Value) -> Option<&str> {
    get_str(m, "role")
}

/// Python `x or ""` followed by formatting into a template.
fn or_empty(v: Option<&Value>) -> String {
    if truthy(v) {
        py_str(v.unwrap())
    } else {
        String::new()
    }
}

fn obj_mut(m: &mut Value) -> &mut Map<String, Value> {
    m.as_object_mut().expect("message is an object")
}

fn is_task_set(m: &Value) -> bool {
    !matches!(get(m, "task"), None | Some(Value::Null))
}

// ------------------------------------------------------------------ OpenAI-format conversions

/// Python None: absent or JSON null.
fn py_none(v: Option<&Value>) -> bool {
    matches!(v, None | Some(Value::Null))
}

/// Python `"::" in x` for a namespace: a substring of a str, a key of a dict, an item of a list.
fn py_contains_sep(v: &Value) -> Result<bool, EncodeError> {
    match v {
        Value::String(s) => Ok(s.contains("::")),
        Value::Object(o) => Ok(o.contains_key("::")),
        Value::Array(a) => Ok(a.iter().any(|x| x.as_str() == Some("::"))),
        _ => Err(err("TypeError: argument of type is not iterable")),
    }
}

/// encoding.py (1017) _split_tool_name: `namespace::name` into its parts, checking an explicit namespace
/// against the prefix. The namespace comes back as given (None, or any value) unless the name carries one.
fn split_tool_name(name: Option<&Value>, namespace: Option<&Value>) -> Result<(Option<Value>, String), EncodeError> {
    let name = match name {
        None => return Err(err("KeyError: 'name'")),
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(err("AttributeError: tool name has no attribute 'partition'")),
    };
    let mut namespace = if py_none(namespace) { None } else { namespace.cloned() };
    let mut name = name.to_string();
    if let Some((prefix, bare)) = name.split_once("::") {
        if !(namespace.is_none() || namespace.as_ref().and_then(Value::as_str) == Some(prefix)) {
            return Err(err(format!("Conflicting tool namespaces: {} != {prefix}", py_str(namespace.as_ref().unwrap()))));
        }
        let (p, b) = (prefix.to_string(), bare.to_string());
        namespace = Some(Value::String(p));
        name = b;
    }
    if name.contains("::") {
        return Err(err(format!("Tool name must not contain '::': {name}")));
    }
    if let Some(ns) = &namespace {
        if py_contains_sep(ns)? {
            return Err(err(format!("Tool namespace must not contain '::': {}", py_str(ns))));
        }
    }
    Ok((namespace, name))
}

/// encoding.py (1017) _tool_name_for_encoding: the name as the prompt writes it, `namespace::name` or
/// `name`; a namespace object stands for its "name".
fn tool_name_for_encoding(tool: &Value) -> Result<String, EncodeError> {
    let ns = match get(tool, "namespace") {
        Some(Value::Object(o)) => Some(o.get("name").ok_or_else(|| err("KeyError: 'name'"))?),
        other => other,
    };
    let (ns, name) = split_tool_name(get(tool, "name"), ns)?;
    Ok(match ns {
        None => name,
        Some(ns) => format!("{}::{name}", py_str(&ns)),
    })
}

/// The name of a tool call the model wrote, for the API. 1017's decode_dsml_to_arguments splits
/// `namespace::name`, and its tool_calls_to_openai_format puts the namespace beside the function; a name
/// with a second `::`, which it refuses, is reported as written. V4.1 reports every name as written.
pub fn api_tool_name(enc: Encoding, name: &str) -> (Option<&str>, &str) {
    if enc.is_1017() {
        if let Some((ns, bare)) = name.split_once("::") {
            if !bare.contains("::") {
                return (Some(ns), bare);
            }
        }
    }
    (None, name)
}

fn tools_from_openai_format(tools: &Value, enc: Encoding) -> Result<Vec<Value>, EncodeError> {
    let arr = tools.as_array().ok_or_else(|| err("tools must be a list"))?;
    if !enc.is_1017() {
        return arr.iter().map(|t| get(t, "function").cloned().ok_or_else(|| err("KeyError: 'function'"))).collect();
    }
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        let t = t.as_object().ok_or_else(|| err("AttributeError: tool is not an object"))?;
        let mut f = match t.get("function") {
            None => return Err(err("KeyError: 'function'")),
            Some(Value::Object(f)) => f.clone(),
            Some(_) => return Err(err("TypeError: tool function is not a dict")),
        };
        if !py_none(t.get("namespace")) {
            f.insert("namespace".into(), t["namespace"].clone());
        }
        let name = tool_name_for_encoding(&Value::Object(f.clone()))?;
        f.insert("name".into(), Value::String(name));
        if let Some(Value::Object(ns)) = f.shift_remove("namespace") {
            if truthy(ns.get("description")) {
                let nd = ns["description"].as_str().ok_or_else(|| err("TypeError: namespace description is not a str"))?;
                let fd = match f.get("description") {
                    d if !truthy(d) => "",
                    Some(Value::String(s)) => s.as_str(),
                    Some(_) => return Err(err("TypeError: tool description is not a str")),
                    None => unreachable!(),
                };
                let d = format!("{nd}\n{fd}");
                f.insert("description".into(), Value::String(d));
            }
        }
        out.push(Value::Object(f));
    }
    Ok(out)
}

/// (name, arguments) per call. Under 1017 the name is the one the prompt writes, namespace included.
fn tool_calls_from_openai_format(tcs: &Value, enc: Encoding) -> Result<Vec<(Value, Value)>, EncodeError> {
    let arr = tcs.as_array().ok_or_else(|| err("tool_calls must be a list"))?;
    arr.iter()
        .map(|tc| {
            let f = get(tc, "function").ok_or_else(|| err("KeyError: 'function'"))?;
            if !enc.is_1017() {
                let name = get(f, "name").cloned().ok_or_else(|| err("KeyError: 'name'"))?;
                let args = get(f, "arguments").cloned().ok_or_else(|| err("KeyError: 'arguments'"))?;
                return Ok((name, args));
            }
            if !f.is_object() {
                return Err(err("TypeError: tool call function is not a dict"));
            }
            // `tool_call.get("namespace") or function.get("namespace")`
            let ns = get(tc, "namespace").filter(|v| truthy(Some(v))).or_else(|| get(f, "namespace"));
            let (ns, name) = split_tool_name(get(f, "name"), ns)?;
            let args = get(f, "arguments").cloned().ok_or_else(|| err("KeyError: 'arguments'"))?;
            let mut call = json!({"name": name});
            if let Some(ns) = ns {
                call["namespace"] = ns;
            }
            Ok((Value::String(tool_name_for_encoding(&call)?), args))
        })
        .collect()
}

pub fn tool_calls_to_openai_format(calls: &[(String, String)]) -> Vec<Value> {
    calls
        .iter()
        .map(|(name, args)| json!({"type": "function", "function": {"name": name, "arguments": args}}))
        .collect()
}

/// encoding.py decode_dsml_to_arguments: rebuild a JSON arguments string from DSML parameters.
fn decode_dsml_to_arguments(args: &[(String, String, String)]) -> String {
    let parts: Vec<String> = args
        .iter()
        .map(|(k, v, is_str)| {
            let value = if is_str == "true" { to_json(&Value::String(v.clone())) } else { v.clone() };
            format!("{}: {}", to_json(&Value::String(k.clone())), value)
        })
        .collect();
    format!("{{{}}}", parts.join(", "))
}

// ------------------------------------------------------------------ preprocessing

/// encoding.py merge_tool_messages. Under 1017 a tool message's content blocks are its result when
/// its content is not a string, and a user message's list content is its blocks.
pub fn merge_tool_messages(messages: &[Value], enc: Encoding) -> Vec<Value> {
    let mut merged: Vec<Value> = Vec::new();
    for msg in messages {
        let mut msg = msg.clone();
        match role(&msg) {
            Some("tool") => {
                let mut content = get(&msg, "content").cloned().unwrap_or(json!(""));
                if enc.is_1017()
                    && truthy(get(&msg, "content_blocks"))
                    && !matches!(get(&msg, "content"), Some(Value::String(_)))
                {
                    content = get(&msg, "content_blocks").unwrap().clone();
                }
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": get(&msg, "tool_call_id").cloned().unwrap_or(json!("")),
                    "content": content,
                });
                let last_is_merged_user = merged
                    .last()
                    .map_or(false, |m| role(m) == Some("user") && get(m, "content_blocks").is_some());
                if last_is_merged_user {
                    if let Some(Value::Array(b)) = obj_mut(merged.last_mut().unwrap()).get_mut("content_blocks") {
                        b.push(block);
                    }
                } else {
                    merged.push(json!({"role": "user", "content_blocks": [block]}));
                }
            }
            Some("user") => {
                let blocks = match get(&msg, "content_blocks") {
                    None | Some(Value::Null) => match get(&msg, "content").cloned().unwrap_or(json!("")) {
                        c @ Value::Array(_) if enc.is_1017() => c,
                        c => json!([{"type": "text", "text": c}]),
                    },
                    Some(b) => b.clone(),
                };
                let extend = merged.last().map_or(false, |m| {
                    role(m) == Some("user") && get(m, "content_blocks").is_some() && !is_task_set(m)
                });
                if extend {
                    if let (Some(Value::Array(dst)), Value::Array(src)) =
                        (obj_mut(merged.last_mut().unwrap()).get_mut("content_blocks"), blocks)
                    {
                        dst.extend(src);
                    }
                } else {
                    obj_mut(&mut msg).insert("content_blocks".into(), blocks);
                    merged.push(msg);
                }
            }
            _ => merged.push(msg),
        }
    }
    merged
}

/// encoding.py sort_tool_results_by_call_order (in place).
pub fn sort_tool_results_by_call_order(messages: &mut [Value]) {
    let mut order: Vec<(String, usize)> = Vec::new();
    for msg in messages.iter_mut() {
        let r = role(msg).map(str::to_string);
        if r.as_deref() == Some("assistant") && truthy(get(msg, "tool_calls")) {
            order.clear();
            if let Some(tcs) = get(msg, "tool_calls").and_then(Value::as_array) {
                for (idx, tc) in tcs.iter().enumerate() {
                    let id = get(tc, "id");
                    let id = if truthy(id) {
                        id.cloned()
                    } else {
                        Some(get(tc, "function").and_then(|f| get(f, "id")).cloned().unwrap_or(json!("")))
                    };
                    if let Some(id) = id {
                        if truthy(Some(&id)) {
                            let key = to_json(&id);
                            if let Some(e) = order.iter_mut().find(|(k, _)| *k == key) {
                                e.1 = idx;
                            } else {
                                order.push((key, idx));
                            }
                        }
                    }
                }
            }
        } else if r.as_deref() == Some("user") && truthy(get(msg, "content_blocks")) {
            let blocks = match get(msg, "content_blocks").and_then(Value::as_array) {
                Some(b) => b.clone(),
                None => continue,
            };
            let is_tr = |b: &Value| get_str(b, "type") == Some("tool_result");
            let mut tool_blocks: Vec<Value> = blocks.iter().filter(|b| is_tr(b)).cloned().collect();
            if tool_blocks.len() > 1 && !order.is_empty() {
                let key_of = |b: &Value| {
                    let id = to_json(get(b, "tool_use_id").unwrap_or(&json!("")));
                    order.iter().find(|(k, _)| *k == id).map_or(0, |(_, i)| *i)
                };
                tool_blocks.sort_by_key(|b| key_of(b)); // stable, like Python's sorted
                let mut it = tool_blocks.into_iter();
                let new_blocks: Vec<Value> =
                    blocks.into_iter().map(|b| if is_tr(&b) { it.next().unwrap() } else { b }).collect();
                obj_mut(msg).insert("content_blocks".into(), Value::Array(new_blocks));
            }
        }
    }
}

fn is_image_block(b: &Value) -> bool {
    matches!(get_str(b, "type"), Some("image") | Some("image_url"))
}

fn extract_image(b: &Value) -> Result<Value, EncodeError> {
    let mut rec = Map::new();
    rec.insert("type".into(), json!("image"));
    if get_str(b, "type") == Some("image_url") {
        let url = match get(b, "image_url") {
            Some(Value::String(s)) => json!(s),
            Some(v) if truthy(Some(v)) => get(v, "url").cloned().unwrap_or(json!("")),
            _ => json!(""),
        };
        rec.insert("url".into(), url);
    } else {
        for k in ["source", "url", "data"] {
            if let Some(v) = get(b, k) {
                rec.insert(k.into(), v.clone());
            }
        }
    }
    if !["source", "url", "data"].iter().any(|k| truthy(rec.get(*k))) {
        return Err(err("Image block does not contain a valid source"));
    }
    Ok(Value::Object(rec))
}

fn process_image_blocks(blocks: &[Value]) -> Result<(Vec<Value>, Vec<Value>), EncodeError> {
    let mut new_blocks = Vec::new();
    let mut images = Vec::new();
    for block in blocks {
        if !block.is_object() {
            new_blocks.push(block.clone());
            continue;
        }
        if is_image_block(block) {
            new_blocks.push(json!({"type": "text", "text": IMAGE_PLACEHOLDER}));
            images.push(extract_image(block)?);
        } else if get_str(block, "type") == Some("tool_result") && get(block, "content").map_or(false, Value::is_array) {
            let mut b = block.clone();
            let inner = get(block, "content").unwrap().as_array().unwrap().clone();
            let (nb, nested) = process_image_blocks(&inner)?;
            obj_mut(&mut b).insert("content".into(), Value::Array(nb));
            new_blocks.push(b);
            images.extend(nested);
        } else if get_str(block, "type") == Some("text") {
            let text = or_empty(get(block, "text"));
            if text.contains(IMAGE_PLACEHOLDER) {
                return Err(err("Text block contains the image placeholder. Images should be separate content blocks."));
            }
            new_blocks.push(block.clone());
        } else {
            new_blocks.push(block.clone());
        }
    }
    Ok((new_blocks, images))
}

/// The image placeholder typed as ordinary text (a doc, a log, an error message quoted back) is not an
/// image slot. Rewrite it with ASCII bars in every string of a request, so it tokenises as plain text and
/// the request is served; the reference encoder rejects such requests. Image parts are unaffected: their
/// placeholder is inserted later, by process_image_blocks.
pub fn neutralize_image_placeholder(v: &mut Value) {
    match v {
        Value::String(s) => {
            if s.contains(IMAGE_PLACEHOLDER) {
                *s = s.replace(IMAGE_PLACEHOLDER, "<|deepseek_image|>");
            }
        }
        Value::Array(a) => a.iter_mut().for_each(neutralize_image_placeholder),
        Value::Object(o) => o.values_mut().for_each(neutralize_image_placeholder),
        _ => {}
    }
}

fn validate_no_image_sp_tokens(msg: &Value) -> Result<(), EncodeError> {
    if let Some(Value::String(c)) = get(msg, "content") {
        if c.contains(IMAGE_PLACEHOLDER) {
            return Err(err("Message content contains the image special token."));
        }
    }
    if let Some(Value::String(c)) = get(msg, "reasoning_content") {
        if c.contains(IMAGE_PLACEHOLDER) {
            return Err(err("reasoning_content contains the image special token"));
        }
    }
    Ok(())
}

/// encoding.py process_image_messages: list content becomes content_blocks, images become placeholders.
pub fn process_image_messages(messages: &[Value]) -> Result<(Vec<Value>, Vec<Value>), EncodeError> {
    let mut processed = Vec::new();
    let mut images = Vec::new();
    for msg in messages {
        let mut msg = msg.clone();
        if !msg.is_object() {
            return Err(err("message must be an object"));
        }
        validate_no_image_sp_tokens(&msg)?;
        if get(&msg, "content").map_or(false, Value::is_array) && get(&msg, "content_blocks").is_none() {
            let c = obj_mut(&mut msg).shift_remove("content").unwrap();
            obj_mut(&mut msg).insert("content_blocks".into(), c);
        }
        if truthy(get(&msg, "content_blocks")) {
            let blocks = get(&msg, "content_blocks").unwrap().as_array().cloned().ok_or_else(|| err("content_blocks must be a list"))?;
            let (nb, imgs) = process_image_blocks(&blocks)?;
            images.extend(imgs);
            let needs_content = !matches!(get(&msg, "content"), Some(Value::String(_)));
            if needs_content {
                let mut texts = Vec::new();
                for b in &nb {
                    if b.is_object() && get_str(b, "type") == Some("text") {
                        match get(b, "text") {
                            None => texts.push(String::new()),
                            Some(Value::String(s)) => texts.push(s.clone()),
                            Some(_) => return Err(err("TypeError: text block text must be a string")),
                        }
                    }
                }
                obj_mut(&mut msg).insert("content".into(), json!(texts.join("\n\n")));
            }
            obj_mut(&mut msg).insert("content_blocks".into(), Value::Array(nb));
        }
        processed.push(msg);
    }
    Ok((processed, images))
}

// ------------------------------------------------------------------ rendering

fn render_reasoning_effort(index: usize, mode: ThinkingMode, effort: Option<&Value>, enc: Encoding) -> Result<String, EncodeError> {
    let names = enc.effort_names();
    let budget = match effort {
        None | Some(Value::Null) => names.iter().find(|(n, _)| *n == DEFAULT_EFFORT_NAME).unwrap().1,
        Some(Value::String(s)) => names
            .iter()
            .find(|(n, _)| n == s)
            .map(|(_, b)| *b)
            .ok_or_else(|| err(format!("Invalid reasoning effort for deepseek_v41: {s}")))?,
        Some(Value::Number(n)) => {
            let t = n.to_string();
            match (t.contains(['.', 'e', 'E']), t.parse::<i64>()) {
                (false, Ok(v)) if (1..=100).contains(&v) => v,
                _ => return Err(err(format!("Invalid reasoning effort for deepseek_v41: {t}"))),
            }
        }
        Some(v) => return Err(err(format!("Invalid reasoning effort for deepseek_v41: {v}"))),
    };
    if index == 0 && mode == ThinkingMode::Thinking {
        Ok(format!(
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        ))
    } else {
        Ok(String::new())
    }
}

fn render_tools(tools: &[Value]) -> Prompt {
    let schemas: Vec<String> = tools.iter().map(to_json).collect();
    // The template's own DSML and thinking tokens are control tokens; the schemas, which hold the
    // client's text, go in at the NUL and are ordinary text.
    let template = tools_template();
    let (head, tail) = template.split_once('\0').unwrap();
    let marks = [DSML, THINK_START, THINK_END];
    let mut p = Prompt::of(head, &marks);
    p.push(&schemas.join("\n"));
    p.marked(tail, &marks);
    p
}

fn tools_template() -> String {
    let d = DSML;
    let b = TOOL_CALLS_BLOCK;
    let c = TOOL_CALL_TAG;
    let p = TOOL_PARAM_TAG;
    format!(
        "## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{d}{b}>\" block like the following:

<{d}{b}>
<{d}{c} name=\"$TOOL_NAME\">
<{d}{p} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{d}{p}>
...
</{d}{c}>
<{d}{c} name=\"$TOOL_NAME2\">
...
</{d}{c}>
</{d}{b}>

String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.

If thinking_mode is enabled (triggered by {THINK_START}), you MUST output your complete reasoning inside {THINK_START}...{THINK_END} BEFORE any tool calls or final response.

Otherwise, output directly after {THINK_END} with tool calls or final response.

### Available Tool Schemas

{}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
",
        '\0'
    )
}

/// json.loads, or None where Python raises.
fn py_json_loads(s: &str) -> Option<Value> {
    crate::pyjson::loads(s)
}

/// encoding.py encode_arguments_to_dsml.
fn encode_arguments_to_dsml(arguments: &Value) -> Prompt {
    let mut args = arguments.clone();
    if !args.is_object() {
        for _ in 0..2 {
            match &args {
                Value::String(s) => match py_json_loads(s) {
                    Some(v) => args = v,
                    None => break,
                },
                _ => break,
            }
        }
        if !args.is_object() {
            args = json!({"arguments": arguments.clone()});
        }
    }
    let mut out = Vec::new();
    for (k, v) in args.as_object().unwrap() {
        let (is_str, value) = match v {
            Value::String(s) => ("true", s.clone()),
            other => ("false", to_json(other)),
        };
        let mut p = Prompt::default();
        p.push("<");
        p.special(DSML);
        p.push(&format!("{TOOL_PARAM_TAG} name=\""));
        p.append(assistant_text(k));
        p.push(&format!("\" string=\"{is_str}\">"));
        p.append(assistant_text(&value));
        p.push("</");
        p.special(DSML);
        p.push(&format!("{TOOL_PARAM_TAG}>"));
        out.push(p);
    }
    Prompt::join(out, "\n")
}

/// The tool-call block of an assistant message, from (name, arguments) pairs in the OpenAI form
/// (arguments a JSON string or an object): `\n\n<｜DSML｜ calls>...</｜DSML｜ calls>`.
pub fn render_tool_calls(calls: &[(Value, Value)]) -> String {
    render_tool_calls_prompt(calls).text
}

/// render_tool_calls with its control tokens: the DSML tokens, and the grounding markers of the
/// arguments. The names are ordinary text.
fn render_tool_calls_prompt(calls: &[(Value, Value)]) -> Prompt {
    let list: Vec<Prompt> = calls
        .iter()
        .map(|(name, args)| {
            let mut p = Prompt::default();
            p.push("<");
            p.special(DSML);
            p.push(&format!("{TOOL_CALL_TAG} name=\"{}\">\n", py_str(name)));
            p.append(encode_arguments_to_dsml(args));
            p.push("\n</");
            p.special(DSML);
            p.push(&format!("{TOOL_CALL_TAG}>"));
            p
        })
        .collect();
    let mut p = Prompt::default();
    p.push("\n\n<");
    p.special(DSML);
    p.push(&format!("{TOOL_CALLS_BLOCK}>\n"));
    p.append(Prompt::join(list, "\n"));
    p.push("\n</");
    p.special(DSML);
    p.push(&format!("{TOOL_CALLS_BLOCK}>"));
    p
}

/// encoding.py find_last_user_index (mid-conversation system messages count as user). Under 1017 a
/// user message whose blocks hold no text or image, tool results alone, does not start a turn.
pub fn find_last_user_index(messages: &[Value], enc: Encoding) -> Result<Option<usize>, EncodeError> {
    for i in (0..messages.len()).rev() {
        let r = role(&messages[i]);
        if !(r == Some("user") || (r == Some("system") && i > 0)) {
            continue;
        }
        let blocks = get(&messages[i], "content_blocks");
        if enc.is_1017() && truthy(blocks) {
            let blocks = blocks.unwrap().as_array().ok_or_else(|| err("AttributeError: content block is not an object"))?;
            let mut starts_turn = false;
            for b in blocks {
                if !b.is_object() {
                    return Err(err("AttributeError: content block is not an object"));
                }
                if matches!(get_str(b, "type"), Some("text") | Some("image") | Some("image_url")) {
                    starts_turn = true;
                    break;
                }
            }
            if !starts_turn {
                continue;
            }
        }
        return Ok(Some(i));
    }
    Ok(None)
}

fn render_message(
    index: usize,
    messages: &[Value],
    mode: ThinkingMode,
    drop_thinking: bool,
    effort: Option<&Value>,
    enc: Encoding,
) -> Result<Prompt, EncodeError> {
    let msg = &messages[index];
    let last_user = find_last_user_index(messages, enc)?;
    let r = role(msg);
    let content = get(msg, "content");
    let tools = if truthy(get(msg, "tools")) { Some(tools_from_openai_format(get(msg, "tools").unwrap(), enc)?) } else { None };
    let tool_calls = if truthy(get(msg, "tool_calls")) {
        Some(tool_calls_from_openai_format(get(msg, "tool_calls").unwrap(), enc)?)
    } else {
        None
    };
    let wo_eos = truthy(get(msg, "wo_eos"));

    let effort_prompt = render_reasoning_effort(index, mode, effort, enc)?;
    let mut prompt = Prompt::default();
    if index == 0 && (!effort_prompt.is_empty() || r == Some("system")) {
        prompt.special(SYSTEM_SP);
    }
    prompt.push(&effort_prompt);

    match r {
        Some("system") => {
            if index > 0 {
                prompt.special(SYSTEM_SP);
            }
            prompt.append(with_images(&or_empty(content)));
            if let Some(t) = &tools {
                prompt.push("\n\n");
                prompt.append(render_tools(t));
            }
            if truthy(get(msg, "response_format")) {
                prompt.push("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                prompt.push(&to_json(get(msg, "response_format").unwrap()));
            }
        }
        Some("user") => {
            prompt.special(USER_SP);
            if truthy(get(msg, "content_blocks")) {
                let blocks = get(msg, "content_blocks").unwrap().as_array().ok_or_else(|| err("content_blocks must be a list"))?;
                let mut parts = Vec::new();
                for b in blocks {
                    if !b.is_object() {
                        return Err(err("AttributeError: content block is not an object"));
                    }
                    match get_str(b, "type") {
                        Some("text") => parts.push(match get(b, "text") {
                            None => Prompt::default(),
                            Some(Value::String(s)) => with_images(s),
                            Some(_) => return Err(err("TypeError: text must be a string")),
                        }),
                        Some("tool_result") => {
                            let tc = get(b, "content").cloned().unwrap_or(json!(""));
                            let text = match &tc {
                                Value::Array(items) => {
                                    let mut tp = Vec::new();
                                    for it in items {
                                        if !it.is_object() {
                                            return Err(err("AttributeError: tool result block is not an object"));
                                        }
                                        if get_str(it, "type") == Some("text") {
                                            tp.push(match get(it, "text") {
                                                None => Prompt::default(),
                                                Some(Value::String(s)) => with_images(s),
                                                Some(_) => return Err(err("TypeError: text must be a string")),
                                            });
                                        } else {
                                            tp.push(Prompt::of(&format!("[Unsupported {}]", py_str(get(it, "type").unwrap_or(&Value::Null))), &[]));
                                        }
                                    }
                                    Prompt::join(tp, "\n\n")
                                }
                                other => Prompt::of(&py_str(other), &[]),
                            };
                            let mut part = Prompt::default();
                            part.push("<tool_result>");
                            part.append(text);
                            part.push("</tool_result>");
                            parts.push(part);
                        }
                        _ => parts.push(Prompt::of(&format!("[Unsupported {}]", py_str(get(b, "type").unwrap_or(&Value::Null))), &[])),
                    }
                }
                prompt.append(Prompt::join(parts, "\n\n"));
            } else {
                // `prompt += content or ""`: concatenation, so only a string will do.
                match content {
                    Some(Value::String(s)) => prompt.append(with_images(s)),
                    c if !truthy(c) => {}
                    _ => return Err(err("TypeError: user content must be a string")),
                }
            }
        }
        Some("latest_reminder") => {
            prompt.special(LATEST_REMINDER_SP);
            prompt.append(with_images(&py_str(content.unwrap_or(&Value::Null))));
        }
        Some("tool") => {
            return Err(err("deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"))
        }
        Some("assistant") => {
            let tc_content = match &tool_calls {
                Some(tcs) => render_tool_calls_prompt(tcs),
                None => Prompt::default(),
            };
            // 1214's _assistant_content searches its text, which must then be a str
            let assistant_str = |v: Option<&Value>| -> Result<String, EncodeError> {
                if enc == Encoding::V41_1214 && truthy(v) && !v.unwrap().is_string() {
                    return Err(err("TypeError: expected string or bytes-like object"));
                }
                Ok(or_empty(v))
            };
            let summary = assistant_str(content)?;
            let rc = assistant_str(get(msg, "reasoning_content"))?;
            let prev_has_task = index >= 1 && is_task_set(&messages[index - 1]);
            if mode == ThinkingMode::Thinking && !prev_has_task {
                let after_last_user = match last_user {
                    Some(lu) => index > lu,
                    None => true,
                };
                if !drop_thinking || after_last_user {
                    prompt.append(assistant_text(&rc));
                    prompt.special(THINK_END);
                }
            }
            // the content's image placeholders (from image parts) are images as well
            let mut marks = GROUNDING_TOKENS.to_vec();
            marks.push(IMAGE_PLACEHOLDER);
            prompt.append(Prompt::of(&summary, &marks));
            prompt.append(tc_content);
            if !wo_eos {
                prompt.special(EOS);
            }
        }
        other => return Err(err(format!("Unknown role: {}", other.map_or("None".to_string(), |s| s.to_string())))),
    }

    // Transition tokens, depending on what follows.
    if index + 1 < messages.len() && !matches!(role(&messages[index + 1]), Some("assistant") | Some("latest_reminder")) {
        return Ok(prompt);
    }
    if is_task_set(msg) {
        let task = get(msg, "task").unwrap();
        let t = task.as_str().and_then(|t| TASK_TOKENS.iter().find(|(n, _)| *n == t));
        let (name, tok) = t.ok_or_else(|| err(format!("Invalid task: '{}'", py_str(task))))?;
        if *name != "action" {
            prompt.special(tok);
        } else {
            prompt.special(ASSISTANT_SP);
            prompt.special(if mode != ThinkingMode::Thinking { THINK_END } else { THINK_START });
            prompt.special(tok);
        }
    } else if r == Some("user") || (r == Some("system") && index > 0) {
        prompt.special(ASSISTANT_SP);
        let at_or_after_last_user = match last_user {
            Some(lu) => index >= lu,
            None => true,
        };
        if !drop_thinking && mode == ThinkingMode::Thinking {
            prompt.special(THINK_START);
        } else if drop_thinking && mode == ThinkingMode::Thinking && at_or_after_last_user {
            prompt.special(THINK_START);
        } else {
            prompt.special(THINK_END);
        }
    }
    Ok(prompt)
}

/// encoding.py _drop_thinking_messages.
fn drop_thinking_messages(messages: &[Value], enc: Encoding) -> Result<Vec<Value>, EncodeError> {
    let last_user = find_last_user_index(messages, enc)?;
    let keep = ["user", "system", "tool", "latest_reminder", "direct_search_results"];
    let mut out = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        let r = role(msg);
        let late = match last_user {
            Some(lu) => idx >= lu,
            None => true,
        };
        if r.map_or(false, |r| keep.contains(&r)) || late {
            out.push(msg.clone());
        } else if r == Some("assistant") {
            let mut m = msg.clone();
            obj_mut(&mut m).shift_remove("reasoning_content");
            out.push(m);
        }
    }
    Ok(out)
}

/// encoding.py _encode_messages_text. V4.1's merges the tool messages and sorts the results here;
/// 1017's gets them merged and sorted (encode_messages).
fn encode_messages_text(messages: &[Value], o: &EncodeOptions, context: &[Value]) -> Result<Prompt, EncodeError> {
    let enc = o.encoding;
    let (messages, context): (Vec<Value>, Vec<Value>) = if !enc.is_1017() {
        let merged = merge_tool_messages(messages, enc);
        let mut all: Vec<Value> = context.iter().cloned().chain(merged).collect();
        sort_tool_results_by_call_order(&mut all);
        let messages: Vec<Value> = all.split_off(context.len());
        let context: Vec<Value> = if context.is_empty() {
            Vec::new()
        } else {
            let mut c = merge_tool_messages(context, enc);
            sort_tool_results_by_call_order(&mut c);
            c
        };
        (messages, context)
    } else {
        (messages.to_vec(), context.to_vec())
    };
    let mut full: Vec<Value> = context.iter().cloned().chain(messages.iter().cloned()).collect();

    let mut prompt = Prompt::default();
    if o.add_default_bos_token && context.is_empty() {
        prompt.special(BOS);
    }
    let effective_drop = o.drop_thinking && !full.iter().any(|m| truthy(get(m, "tools")));
    // Signed, as in Python: with odd roles in the context the count can come out negative (nothing
    // is rendered then).
    let (num_to_render, context_len): (isize, isize) = if o.thinking_mode == ThinkingMode::Thinking && effective_drop {
        full = drop_thinking_messages(&full, enc)?;
        let n = full.len() as isize - drop_thinking_messages(&context, enc)?.len() as isize;
        (n, full.len() as isize - n)
    } else {
        (messages.len() as isize, context.len() as isize)
    };
    for idx in 0..num_to_render.max(0) {
        let i = idx + context_len;
        if i < 0 || i as usize >= full.len() {
            return Err(err("IndexError: message index out of range"));
        }
        prompt.append(render_message(i as usize, &full, o.thinking_mode, effective_drop, o.reasoning_effort, enc)?);
    }
    Ok(prompt)
}

/// encoding.py encode_messages (text): the prompt string, plus the image records it found.
pub fn encode_messages(messages: &[Value], o: &EncodeOptions) -> Result<(String, Vec<Value>), EncodeError> {
    encode_prompt(messages, o).map(|(p, images)| (p.text, images))
}

/// encode_messages with the prompt's control-token spans (1214's `_Prompt`; Tokenizer::encode_spans).
pub fn encode_prompt(messages: &[Value], o: &EncodeOptions) -> Result<(Prompt, Vec<Value>), EncodeError> {
    if o.encoding.is_1017() {
        // validated before the merge, which can drop a tool message's own fields; the images are
        // collected once the tool results are in their final order
        let ctx = o.context.unwrap_or(&[]);
        for m in ctx.iter().chain(messages) {
            validate_no_image_sp_tokens(m)?;
        }
        let context = merge_tool_messages(ctx, o.encoding);
        let mut all: Vec<Value> = context.iter().cloned().chain(merge_tool_messages(messages, o.encoding)).collect();
        sort_tool_results_by_call_order(&mut all); // in place, so the context comes out sorted too
        let merged = all.split_off(context.len());
        let context = if all.is_empty() { Vec::new() } else { process_image_messages(&all)?.0 };
        let (processed, images) = process_image_messages(&merged)?;
        let prompt = encode_messages_text(&processed, o, &context)?;
        return Ok((prompt, images));
    }
    let context = match o.context {
        Some(c) if !c.is_empty() => process_image_messages(c)?.0,
        _ => Vec::new(),
    };
    let (processed, images) = process_image_messages(messages)?;
    let prompt = encode_messages_text(&processed, o, &context)?;
    Ok((prompt, images))
}

// ------------------------------------------------------------------ parsing model output

/// The earliest occurrence of any stop string at or after `index`:
/// (new index, text before it, matched stop).
fn read_until_stop<'a>(index: usize, text: &'a str, stops: &[&'a str]) -> (usize, &'a str, Option<&'a str>) {
    let mut best: Option<(usize, &str)> = None;
    for s in stops {
        if let Some(p) = text[index..].find(s) {
            let p = index + p;
            if best.map_or(true, |(bp, _)| p < bp) {
                best = Some((p, s));
            }
        }
    }
    match best {
        Some((p, s)) => (p + s.len(), &text[index..p], Some(s)),
        None => (text.len(), &text[index..], None),
    }
}

/// Python `re` `\s` on str patterns: str.isspace().
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

/// `^\s*name="(.*?)">\n$` with DOTALL.
fn match_tool_name(s: &str) -> Option<String> {
    let t = s.trim_start_matches(py_isspace);
    let rest = t.strip_prefix("name=\"")?;
    let mut from = 0;
    while let Some(p) = rest[from..].find("\">\n") {
        let end = from + p + 3;
        if end == rest.len() || (end + 1 == rest.len() && rest.ends_with('\n')) {
            return Some(rest[..from + p].to_string());
        }
        from += p + 1;
    }
    None
}

/// `^ name="(.*?)" string="(true|false)">` of match_param's pattern: the name, the flag and where
/// the value starts. The lazy name ends at the first `" string="` that a flag and `">` follow, which
/// the text up to there decides: what it finds in a parameter that is still arriving stays found.
fn match_param_head(s: &str) -> Option<(&str, &'static str, usize)> {
    const NAME: &str = " name=\"";
    const STRING: &str = "\" string=\"";
    let rest = s.strip_prefix(NAME)?;
    let mut from = 0;
    while let Some(p) = rest[from..].find(STRING) {
        let name_end = from + p;
        let after = &rest[name_end + STRING.len()..];
        for flag in ["true", "false"] {
            if after.strip_prefix(flag).is_some_and(|x| x.starts_with("\">")) {
                return Some((&rest[..name_end], flag, NAME.len() + name_end + STRING.len() + flag.len() + 2));
            }
        }
        from = name_end + 1;
    }
    None
}

/// `^ name="(.*?)" string="(true|false)">(.*?)<$` with DOTALL.
fn match_param(s: &str) -> Option<(String, String, String)> {
    let (name, flag, at) = match_param_head(s)?;
    // The lazy value runs up to a '<' that ends the string (or precedes a final newline). Whether
    // there is one does not depend on where the name ended, so no later `" string="` is tried.
    let v = &s[at..];
    let value = v.strip_suffix('<').or_else(|| v.strip_suffix("<\n"))?;
    Some((name.to_string(), flag.to_string(), value.to_string()))
}

/// encoding.py parse_tool_calls: (new index, last stop, [(name, arguments json)]).
fn parse_tool_calls(mut index: usize, text: &str) -> Result<(usize, Option<String>, Vec<(String, String)>), EncodeError> {
    let calls_end = format!("</{DSML}{TOOL_CALLS_BLOCK}>");
    let call_start = format!("<{DSML}{TOOL_CALL_TAG}");
    let call_end = format!("</{DSML}{TOOL_CALL_TAG}");
    let param_start = format!("<{DSML}{TOOL_PARAM_TAG}");
    let param_end = format!("/{DSML}{TOOL_PARAM_TAG}");
    let mut calls = Vec::new();
    let mut stop: Option<String> = None;
    while index < text.len() {
        let (i, between, s) = read_until_stop(index, text, &[&call_start, &calls_end]);
        index = i;
        if between != ">\n" {
            return Err(err(format!("Tool call format error: expected '>\\n' but got '{between}'")));
        }
        stop = s.map(str::to_string);
        if s == Some(calls_end.as_str()) {
            break;
        }
        if s.is_none() {
            return Err(err("Missing special token in tool calls"));
        }
        let (i, name_content, s) = read_until_stop(index, text, &[&param_start, &call_end]);
        index = i;
        stop = s.map(str::to_string);
        let name = match_tool_name(name_content).ok_or_else(|| err(format!("Tool name format error: '{name_content}'")))?;
        let mut args: Vec<(String, String, String)> = Vec::new();
        while stop.as_deref() == Some(param_start.as_str()) {
            let (i, pc, _) = read_until_stop(index, text, &[&param_end]);
            index = i;
            let (pname, flag, value) = match_param(pc).ok_or_else(|| err(format!("Parameter format error: '{pc}'")))?;
            if args.iter().any(|(k, _, _)| *k == pname) {
                return Err(err(format!("Duplicate parameter name: '{pname}'")));
            }
            args.push((pname, value, flag));
            let (i, c, s) = read_until_stop(index, text, &[&param_start, &call_end]);
            index = i;
            stop = s.map(str::to_string);
            if c != ">\n" {
                return Err(err(format!("Parameter format error: expected '>\\n' but got '{c}'")));
            }
        }
        calls.push((name, decode_dsml_to_arguments(&args)));
    }
    Ok((index, stop, calls))
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParsedMessage {
    pub content: String,
    pub reasoning_content: String,
    /// (name as the model wrote it, `namespace::name` under 1017 too (api_tool_name splits it),
    /// arguments as a JSON string)
    pub tool_calls: Vec<(String, String)>,
}

impl ParsedMessage {
    /// A StreamParser's deltas, added in order, are the message: a tool call sent in pieces is put
    /// together (its index is its place among the calls).
    pub fn add(&mut self, d: Delta) {
        match d {
            Delta::Reasoning(s) => self.reasoning_content.push_str(&s),
            Delta::Content(s) => self.content.push_str(&s),
            Delta::ToolCall(_, name, args) => self.tool_calls.push((name, args)),
            Delta::ToolCallStart(_, name) => self.tool_calls.push((name, String::new())),
            Delta::ToolArgs(i, piece) => {
                if let Some((_, args)) = self.tool_calls.get_mut(i) {
                    args.push_str(&piece);
                }
            }
        }
    }
}

/// encoding.py parse_message_from_completion_text: the whole completion, ending with EOS. 1017's
/// refuses a tool name it cannot split (a second `::`).
pub fn parse_message_from_completion_text(text: &str, mode: ThinkingMode, enc: Encoding) -> Result<ParsedMessage, EncodeError> {
    let tc_start = format!("\n\n<{DSML}{TOOL_CALLS_BLOCK}");
    let mut index = 0;
    let mut reasoning = String::new();
    if mode == ThinkingMode::Thinking {
        let (i, delta, stop) = read_until_stop(index, text, &[THINK_END, &tc_start]);
        index = i;
        reasoning = delta.to_string();
        if stop != Some(THINK_END) {
            return Err(err("Invalid thinking format: missing </think>"));
        }
    }
    let (i, delta, stop) = read_until_stop(index, text, &[EOS, &tc_start]);
    index = i;
    let summary = delta.to_string();
    let mut stop = stop.map(str::to_string);
    let mut calls = Vec::new();
    if stop.as_deref() == Some(tc_start.as_str()) {
        let (i, s, c) = parse_tool_calls(index, text)?;
        index = i;
        calls = c;
        if enc.is_1017() {
            for (name, _) in &calls {
                split_tool_name(Some(&Value::String(name.clone())), None)?;
            }
        }
        let _ = s;
        let (i, rest, s) = read_until_stop(index, text, &[EOS]);
        index = i;
        stop = s.map(str::to_string);
        if !rest.is_empty() {
            return Err(err("Unexpected content after tool calls"));
        }
    } else if stop.as_deref() != Some(EOS) {
        return Err(err("Invalid format: missing EOS token"));
    }
    if index != text.len() || !(stop.is_none() || stop.as_deref() == Some(EOS)) {
        return Err(err("Unexpected content at end"));
    }
    for sp in [BOS, EOS, THINK_START, THINK_END, DSML] {
        if summary.contains(sp) || reasoning.contains(sp) {
            return Err(err(format!("Unexpected special token '{sp}' in content")));
        }
    }
    Ok(ParsedMessage { content: summary, reasoning_content: reasoning, tool_calls: calls })
}

// ------------------------------------------------------------------ streaming parser

/// What the model has said so far, split the way the API reports it.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    /// A complete tool call: (index, name, arguments JSON).
    ToolCall(usize, String, String),
    /// A tool call whose arguments follow in pieces (StreamParser::stream_args): (index, name).
    ToolCallStart(usize, String),
    /// The next piece of that call's arguments JSON: (index, text). A call's pieces, in order, are
    /// the arguments its ToolCall would have carried.
    ToolArgs(usize, String),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase { Reasoning, Content, Calls, Name, Param, AfterParam, Failed, Done }

const DSML_OPEN: &str = "<｜DSML｜";
const DSML_CLOSE: &str = "</｜DSML｜";

/// Incremental output protocol decoder. Markers are recognized at any position, including
/// across UTF-8/token/chunk boundaries. Malformed protocol is never downgraded to API text.
/// Complete calls are atomic; unfinished or ambiguous arguments are not executed.
///
/// With `stream_args` (upstream PR #7) a tool call is not held until its end: its name goes out when
/// it has parsed (ToolCallStart) and its arguments as they arrive (ToolArgs), a value's text as soon
/// as neither the value's end nor a reserved token that clean_protocol would take out can start in
/// it. Reasoning, content and the verdict are what they are without it, and so is every call that
/// parses. A call that does not parse is a protocol error as without it: the client has the start
/// and the pieces sent so far, then the error, and the call does not count in tool_calls_seen.
pub struct StreamParser {
    phase: Phase,
    buf: String,
    calls: usize,
    name: String,
    args: Vec<(String,String,String)>,
    tools: bool,
    error: Option<&'static str>,
    pub saw_eos: bool,
    /// Bytes of the pushed text taken out of `buf` so far: the position in the pushed text up to
    /// which every byte's place (text, or inside a tool-call block) is decided.
    consumed: usize,
    /// Where the open tool-call block starts, and the closed blocks: positions in the pushed text
    /// (the loop guard leaves their tokens out, server.rs).
    tool_open: Option<usize>,
    tool_spans: Vec<(usize, usize)>,
    stream_args: bool,
    /// stream_args: what of the parameter being read has gone out. None before its name, then its
    /// (cleaned) value so far.
    value_sent: Option<String>,
}

/// Remove reserved model-only tokens, not arbitrary XML/code, from a complete parameter. This tree:
/// an ASCII `<|` goes only when it spells a reserved token (ascii_reserved), a marker that never
/// closes is text, not the end of the value, and the grounding markers (GROUNDING_TOKENS) stay, as
/// in encoding.py's parse_tool_calls.
fn clean_protocol(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while !rest.is_empty() {
        let marks = [THINK_START, THINK_END, "<｜", "<|", "</｜", "</|"];
        let found = marks.iter().filter_map(|m| rest.find(m).map(|p| (p, *m))).min_by_key(|x| x.0);
        let Some((p, m)) = found else { out.push_str(rest); break };
        out.push_str(&rest[..p]); rest = &rest[p..];
        if m == "<|" || m == "</|" {
            match ascii_reserved(&rest[m.len()..]) {
                Some(Some(n)) => rest = &rest[m.len() + n..],
                _ => { out.push('<'); rest = &rest[1..] }
            }
            continue
        }
        let end = if m == THINK_START || m == THINK_END { Some(m.len()) }
            else if let Some(p)=rest.find('>') {
                if rest[..p].ends_with('｜') || rest[..p].ends_with('|') { Some(p+1) }
                else { out.push_str(&rest[..p+1]);rest=&rest[p+1..];continue }
            } else { None };
        match end {
            Some(n) => {
                if GROUNDING_TOKENS.contains(&&rest[..n]) { out.push_str(&rest[..n]) }
                rest = &rest[n..]
            }
            None => { out.push_str(rest); break }
        }
    }
    out
}

/// After an ASCII `<|` or `</|`: Some(Some(n)) when the next `n` bytes close a reserved-token
/// spelling (`name|>`, a name without whitespace, `<` or `>`, at most 64 bytes), Some(None) when the
/// text cannot be one (ordinary text such as F#'s or Elm's `<|` operator), None while it may still
/// become one.
fn ascii_reserved(rest: &str) -> Option<Option<usize>> { reserved_close(rest, '|') }

/// ascii_reserved for the bar `bar`: `|`, or the full-width `｜` of the model's own tokens.
fn reserved_close(rest: &str, bar: char) -> Option<Option<usize>> {
    let mut it = rest.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if i >= 64 || c.is_whitespace() || c == '<' || c == '>' {
            return Some(None);
        }
        if c == bar {
            match it.peek() {
                Some(&(j, '>')) => return Some(Some(j + 1)),
                None => return None,
                Some(_) => {}
            }
        }
    }
    None
}

/// After `</｜DSML｜` in reasoning or content: Some(Some(n)) when the next `n` bytes close a stray
/// closing tag (` calls>`, `invoke>`: a tag name between optional spaces, at most 64 bytes),
/// Some(None) when the text cannot be one, None while it may still become one.
fn dsml_close_tag(rest: &str) -> Option<Option<usize>> {
    let (mut name, mut after) = (false, false);
    for (i, c) in rest.char_indices() {
        if i >= 64 {
            return Some(None);
        }
        match c {
            '>' if name => return Some(Some(i + 1)),
            ' ' | '\t' => after = name,
            c if (c.is_ascii_alphanumeric() || c == '_') && !after => name = true,
            _ => return Some(None),
        }
    }
    None
}

/// How much of a parameter value that is still arriving clean_protocol has decided: the text before
/// the first marker whose fate depends on what follows (an unclosed `<｜`, an ASCII `<|` that may
/// still spell a reserved token, the start of a marker cut off at the end). clean_protocol of that
/// prefix is a prefix of clean_protocol of the whole value, whatever follows.
fn decided_len(s: &str) -> usize {
    let marks = [THINK_START, THINK_END, "<｜", "<|", "</｜", "</|"];
    let mut at = 0;
    loop {
        let rest = &s[at..];
        let Some((p, m)) = marks.iter().filter_map(|m| rest.find(m).map(|p| (p, *m))).min_by_key(|x| x.0) else {
            return s.len() - StreamParser::holdback(rest, &marks);
        };
        let start = at + p;
        if m == THINK_START || m == THINK_END {
            at = start + m.len();
        } else if m == "<|" || m == "</|" {
            match ascii_reserved(&s[start + m.len()..]) {
                Some(Some(n)) => at = start + m.len() + n,
                Some(None) => at = start + 1,
                None => return start,
            }
        } else {
            match s[start..].find('>') {
                Some(q) => at = start + q + 1, // taken out or kept through the '>': decided either way
                None => return start,
            }
        }
    }
}

/// Find a DSML tag, tolerating both released tag-name spellings. Returned offsets are
/// UTF-8 boundaries. The payload is never normalized or scanned as markup before its close.
fn closing(s: &str, name: &str) -> Option<(usize, usize)> {
    let mut from = 0;
    while let Some(p) = s[from..].find(DSML_CLOSE) {
        let start = from + p; let end = s[start..].find('>')? + start + 1;
        if s[start+DSML_CLOSE.len()..end-1].trim() == name { return Some((start, end)) }
        from = end;
    }
    None
}

fn opening(s: &str, name: &str) -> Option<(usize,usize)> {
    let mut from=0;
    while let Some(p)=s[from..].find(DSML_OPEN) {
        let start=from+p;let tail=&s[start+DSML_OPEN.len()..];let t=tail.trim_start();
        if t.starts_with(name) && t[name.len()..].chars().next().map_or(false,|c| c.is_whitespace() || c=='>') {
            return Some((start,start+DSML_OPEN.len()+tail.len()-t.len()+name.len()))
        }
        from=start+DSML_OPEN.len();
    }
    None
}

impl StreamParser {
    pub fn new(mode: ThinkingMode) -> Self { Self::with_tools(mode, true) }
    pub fn with_tools(mode: ThinkingMode, tools: bool) -> Self {
        Self { phase: if mode == ThinkingMode::Thinking { Phase::Reasoning } else { Phase::Content },
            buf: String::new(), calls: 0, name: String::new(), args: Vec::new(), tools, error: None, saw_eos: false,
            consumed: 0, tool_open: None, tool_spans: Vec::new(), stream_args: false, value_sent: None }
    }
    /// Tool calls in pieces (ToolCallStart, ToolArgs) instead of whole (ToolCall).
    pub fn stream_args(mut self, on: bool) -> Self { self.stream_args = on; self }
    pub fn tool_calls_seen(&self) -> usize { self.calls }
    pub fn protocol_error(&self) -> Option<&'static str> { self.error }
    /// Whether a tool-call block is open: its start in the pushed text (bytes).
    pub fn tool_call_open(&self) -> Option<usize> { self.tool_open }
    /// Whether the pushed text's bytes `a..b` touch a tool-call block, open or closed (an empty
    /// range: whether `a` is inside one).
    pub fn in_tool_span(&self, a: usize, b: usize) -> bool {
        let hit = |s: usize, e: usize| if a == b { s <= a && a < e } else { a < e && s < b };
        self.tool_open.is_some_and(|s| hit(s, usize::MAX)) || self.tool_spans.iter().rev().any(|&(s, e)| hit(s, e))
    }
    fn open_block(&mut self) { if self.tool_open.is_none() { self.tool_open = Some(self.consumed) } }
    fn close_block(&mut self) { if let Some(s) = self.tool_open.take() { self.tool_spans.push((s, self.consumed)) } }
    pub fn push(&mut self, text: &str, out: &mut Vec<Delta>) {
        if matches!(self.phase, Phase::Done | Phase::Failed) { return }
        self.buf.push_str(text); self.advance(out, false);
    }
    pub fn finish(&mut self, out: &mut Vec<Delta>) {
        self.advance(out, true);
        if matches!(self.phase, Phase::Name | Phase::Param | Phase::AfterParam) { self.fail("incomplete tool invocation") }
        self.buf.clear(); self.phase = Phase::Done;
    }
    fn fail(&mut self, message: &'static str) { self.error = Some(message); self.buf.clear(); self.phase = Phase::Failed; }
    fn consume(&mut self, n: usize) { self.buf.drain(..n); self.consumed += n; }
    fn text(&self, s: String, out: &mut Vec<Delta>) {
        if !s.is_empty() { out.push(if self.phase == Phase::Reasoning { Delta::Reasoning(s) } else { Delta::Content(s) }); }
    }
    /// Any reserved marker in a name is refused (clean_protocol keeps text it cannot take for a token).
    fn name_ok(name: &str) -> bool {
        ![THINK_START, THINK_END, "<｜", "<|", "</｜", "</|", "｜DSML｜"].iter().any(|m| name.contains(m)) && clean_protocol(name) == name
    }
    fn emit_call(&mut self,out:&mut Vec<Delta>) {
        if !Self::name_ok(&self.name) { self.fail("reserved token in tool name");return }
        if self.stream_args {
            // the name and the parameters have gone out: what is left closes the object
            out.push(Delta::ToolArgs(self.calls, if self.args.is_empty() { "{}" } else { "}" }.into()));
            self.name.clear();
        } else {
            out.push(Delta::ToolCall(self.calls,std::mem::take(&mut self.name),decode_dsml_to_arguments(&self.args)));
        }
        self.calls+=1;self.args.clear();
    }
    /// stream_args: the next piece of the arguments JSON, as decode_dsml_to_arguments writes it, for
    /// the parameter `name`, of whose cleaned value `value` has arrived (all of it if `done`).
    fn args_piece(&self, name: &str, flag: &str, value: &str, done: bool) -> String {
        let is_str = flag == "true";
        let mut piece = String::new();
        let sent = match &self.value_sent {
            Some(v) => v.len(),
            None => {
                piece.push_str(if self.args.is_empty() { "{" } else { ", " });
                piece.push_str(&to_json(&Value::String(name.to_string())));
                piece.push_str(": ");
                if is_str { piece.push('"') }
                0
            }
        };
        if is_str { write_escaped(&mut piece, &value[sent..]) } else { piece.push_str(&value[sent..]) }
        if done && is_str { piece.push('"') }
        piece
    }
    fn send_args(&self, piece: String, out: &mut Vec<Delta>) {
        if !piece.is_empty() { out.push(Delta::ToolArgs(self.calls, piece)) }
    }
    /// stream_args: what has arrived of the parameter in `buf`, whose end has not: its name once
    /// match_param_head has it, then its value up to what could still be the start of the value's
    /// end or of a reserved token, cleaned. What goes out is a prefix of the value the parameter
    /// will have, and of a parameter that will not parse, nothing past where it stops.
    fn send_arriving(&mut self, out: &mut Vec<Delta>) {
        const VALUE_STOPS: [&str; 6] = ["/｜DSML｜ parameter", "/｜DSML｜parameter", "</｜DSML｜ parameter", "</｜DSML｜parameter",
            "<\n/｜DSML｜ parameter", "<\n/｜DSML｜parameter"];
        let segment = format!(" {}", self.buf.trim_start());
        let Some((name, flag, at)) = match_param_head(&segment) else { return };
        if self.args.iter().any(|(k, _, _)| k == name) { return } // a repeated name: the call fails at its end
        let raw = &segment[at..];
        let raw = &raw[..raw.len() - Self::holdback(raw, &VALUE_STOPS)];
        let value = clean_protocol(&raw[..decided_len(raw)]);
        if let Some(v) = &self.value_sent {
            if value.len() <= v.len() { return }
            debug_assert!(value.starts_with(v.as_str()));
        }
        let piece = self.args_piece(name, flag, &value, false);
        self.send_args(piece, out);
        self.value_sent = Some(value);
    }
    fn holdback(s: &str, markers: &[&str]) -> usize {
        markers.iter().flat_map(|m| (1..m.len().min(s.len()+1)).rev().filter(|&k| s.is_char_boundary(s.len()-k) && m.starts_with(&s[s.len()-k..]))).max().unwrap_or(0)
    }
    fn advance(&mut self, out: &mut Vec<Delta>, at_end: bool) {
        loop {
            match self.phase {
                Phase::Reasoning | Phase::Content => {
                    let markers = [EOS, THINK_START, THINK_END, "\n\n<｜DSML｜", DSML_OPEN, DSML_CLOSE, "<｜", "<|", "</｜", "</|", "｜DSML｜"];
                    let hit = markers.iter().filter_map(|m| self.buf.find(m).map(|p| (p, *m))).min_by_key(|x| x.0);
                    let Some((p, marker)) = hit else {
                        let keep = Self::holdback(&self.buf, &markers);
                        let n = self.buf.len()-keep;
                        self.text(self.buf[..n].to_string(), out); self.consume(n);
                        // At EOF a reserved-marker prefix is withheld, never flushed as content.
                        if at_end {
                            if !(self.buf.starts_with("<｜") || self.buf.starts_with("<|") || self.buf.starts_with("</｜") || self.buf.starts_with("</|") || self.buf.starts_with("<thi") || self.buf.starts_with("</thi") || self.buf.starts_with("｜DS")) {
                                self.text(self.buf.clone(), out);
                            }
                            self.buf.clear()
                        }
                        return
                    };
                    if !at_end {
                        let pending = Self::holdback(&self.buf, &markers);
                        let start = self.buf.len() - pending;
                        if pending > 0 && start < p {
                            self.text(self.buf[..start].to_string(), out); self.consume(start); return
                        }
                    }
                    if p > 0 { self.text(self.buf[..p].to_string(), out); self.consume(p); }
                    if marker == "\n\n<｜DSML｜" { self.consume(2); continue }
                    if marker == EOS { self.saw_eos = true; self.buf.clear(); self.phase = Phase::Done; return }
                    if marker == THINK_END { self.consume(marker.len()); self.phase = Phase::Content; continue }
                    // A <think> is a control token, never text (encoding.py refuses it in content): in
                    // content it is dropped and the text after it stays content, as a stray </think> is.
                    if marker == THINK_START { self.consume(marker.len()); continue }
                    if marker == "<|" || marker == "</|" || marker == "<｜" || marker == "</｜" {
                        // A reserved token (`<|name|>`, `<｜name｜>`: no whitespace, at most 64 bytes) is
                        // dropped, but for the grounding markers, which are the answer's own (1214's
                        // encoding.py keeps them in content); any other `<|` or `<｜` is text.
                        let bar = if marker.ends_with('|') { '|' } else { '｜' };
                        match reserved_close(&self.buf[marker.len()..], bar) {
                            Some(Some(n)) => {
                                let n = marker.len() + n;
                                if GROUNDING_TOKENS.contains(&&self.buf[..n]) { self.text(self.buf[..n].to_string(), out) }
                                self.consume(n); continue
                            }
                            Some(None) => { self.text("<".into(), out); self.consume(1); continue }
                            None if at_end => { self.text("<".into(), out); self.consume(1); continue }
                            None => return,
                        }
                    }
                    // A ｜DSML｜ with no `<` before it opens nothing: the token alone goes.
                    if marker == DSML { self.consume(marker.len()); continue }
                    if marker == DSML_CLOSE {
                        // A stray closing tag (`</｜DSML｜ invoke>`) is dropped; text with no tag name and
                        // `>` close after it stays text.
                        match dsml_close_tag(&self.buf[marker.len()..]) {
                            Some(Some(n)) => { self.consume(marker.len() + n); continue }
                            Some(None) => { self.text("<".into(), out); self.consume(1); continue }
                            None if at_end => { self.text("<".into(), out); self.consume(1); continue }
                            None => return,
                        }
                    }
                    let Some(e) = self.buf.find('>') else { if at_end { self.buf.clear() } return };
                    // DSML_OPEN: a tool-call block, or malformed protocol
                    let tag = self.buf[DSML_OPEN.len()..e].trim().to_string();
                    if tag == "calls" || tag == "tool_calls" {
                        if !self.tools { self.fail("tool protocol without declared tools"); return }
                        self.open_block(); self.consume(e+1); self.phase = Phase::Calls; continue
                    }
                    if let Some((0,end))=opening(&self.buf,"invoke") {
                        if !self.tools { self.fail("tool protocol without declared tools");return }
                        self.open_block(); self.consume(end);self.phase=Phase::Name;continue
                    }
                    self.fail("unrecognized tool protocol tag"); return
                }
                Phase::Calls => {
                    let n = self.buf.len()-self.buf.trim_start().len(); self.consume(n);
                    if self.buf.is_empty() { return }
                    if self.buf.starts_with(EOS) { self.saw_eos=true; self.buf.clear(); self.phase=Phase::Done; return }
                    if let Some((0, end)) = closing(&self.buf, "calls").or_else(|| closing(&self.buf, "tool_calls")) {
                        self.consume(end); self.close_block(); self.phase=Phase::Content; continue
                    }
                    if self.buf.starts_with(DSML_CLOSE) && !self.buf.contains('>') {
                        if at_end { self.fail("incomplete closing tool tag") } return
                    }
                    if self.buf.starts_with(DSML_OPEN) {
                        if let Some((0,end))=opening(&self.buf,"invoke") { self.consume(end);self.phase=Phase::Name;continue }
                        if !self.buf.contains('>') && !at_end { return }
                        self.fail("invalid tool invocation header"); return
                    }
                    // Wait for split markers; never return malformed protocol as content.
                    if !at_end && [DSML_OPEN, DSML_CLOSE, EOS].iter().any(|m| m.starts_with(&self.buf)) { return }
                    self.fail("invalid tool block framing"); return
                }
                Phase::Name => {
                    let param = opening(&self.buf, "parameter");
                    let end = closing(&self.buf, "invoke");
                    let next = match (param, end) {
                        (Some(a), Some(b)) if a.0 < b.0 => Some((a.0,a.1,false)),
                        (_,Some(b)) => Some((b.0,b.1,true)),
                        (Some(a),None) => Some((a.0,a.1,false)),
                        _ => None,
                    };
                    let Some((p, consumed, done)) = next else { if at_end { self.fail("incomplete tool invocation") } return };
                    let header = self.buf[..p].trim();
                    let Some(name) = header.strip_prefix("name=\"").and_then(|h| h.strip_suffix("\">")) else { self.fail("invalid tool invocation header"); return };
                    self.name = name.to_string(); self.args.clear(); self.consume(consumed);
                    if self.stream_args {
                        if !Self::name_ok(&self.name) { self.fail("reserved token in tool name"); return }
                        out.push(Delta::ToolCallStart(self.calls, self.name.clone()));
                    }
                    if done { self.emit_call(out); if self.error.is_some() { return } self.phase=Phase::Calls; } else { self.phase=Phase::Param; }
                }
                Phase::Param => {
                    let stops = ["/｜DSML｜ parameter", "/｜DSML｜parameter"];
                    let hit = stops.iter().filter_map(|m| self.buf.find(m).map(|p| (p,*m))).min_by_key(|x|x.0);
                    let Some((p,m)) = hit else {
                        if at_end { self.fail("incomplete tool parameter") } else if self.stream_args { self.send_arriving(out) }
                        return
                    };
                    let tail = p+m.len();
                    let Some(extra) = self.buf[tail..].find('>') else { if at_end { self.fail("incomplete parameter close") } return };
                    let segment = format!(" {}", self.buf[..p].trim_start());
                    let Some((name,flag,value)) = match_param(&segment) else { self.fail("invalid tool parameter"); return };
                    if self.args.iter().any(|(n,_,_)| n==&name) { self.fail("duplicate tool parameter"); return }
                    let value=clean_protocol(&value);
                    if flag=="false" && serde_json::from_str::<Value>(&value).is_err() { self.fail("invalid JSON tool parameter"); return }
                    if self.stream_args {
                        // what went out is a prefix of the value (send_arriving); if not, fail closed
                        if self.value_sent.as_ref().is_some_and(|v| !value.starts_with(v.as_str())) {
                            self.fail("tool argument pieces disagree"); return
                        }
                        let piece = self.args_piece(&name, &flag, &value, true);
                        self.send_args(piece, out);
                        self.value_sent = None;
                    }
                    self.args.push((name,value,flag));self.consume(tail+extra+1);self.phase=Phase::AfterParam;
                }
                Phase::AfterParam => {
                    let n=self.buf.len()-self.buf.trim_start().len();self.consume(n);
                    if self.buf.is_empty() { if at_end { self.fail("incomplete tool invocation") } return }
                    if let Some((0,end))=closing(&self.buf,"invoke") { self.consume(end);self.emit_call(out);if self.error.is_some() { return }self.phase=Phase::Calls;continue }
                    if let Some((0,end))=opening(&self.buf,"parameter") { self.consume(end);self.phase=Phase::Param;continue }
                    if self.buf.starts_with("</") {
                        let Some(end)=self.buf.find('>') else { if at_end { self.fail("incomplete closing tag") } return };
                        self.consume(end+1);continue
                    }
                    if !at_end && [DSML_OPEN,DSML_CLOSE].iter().any(|m| m.starts_with(&self.buf) || self.buf.starts_with(m)) { return }
                    self.fail("invalid parameter framing");return
                }
                Phase::Failed | Phase::Done => { self.buf.clear(); return }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tool loop with no tools declared: 1017 keeps the turn's reasoning across the tool result,
    /// V4.1 drops it (the byte-exact check is enccheck against each encoding.py).
    #[test]
    fn reasoning_across_tool_calls_1017() {
        let msgs: Vec<Value> = serde_json::from_str(
            r#"[{"role":"user","content":"q"},
                {"role":"assistant","reasoning_content":"first thought","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"a","content":"r"}]"#,
        )
        .unwrap();
        let mut o = EncodeOptions::new(ThinkingMode::Thinking);
        let (v41, _) = encode_messages(&msgs, &o).unwrap();
        o.encoding = Encoding::V41_1017;
        let (e1017, _) = encode_messages(&msgs, &o).unwrap();
        assert!(!v41.contains("first thought"));
        assert!(e1017.contains("first thought</think>"));
        assert!(e1017.ends_with("<tool_result>r</tool_result><｜Assistant｜><think>"));
    }

    #[test]
    fn tool_namespaces_1017() {
        let msgs: Vec<Value> = serde_json::from_str(
            r#"[{"role":"system","content":"","tools":[{"type":"function","namespace":{"name":"web","description":"Web tools."},
                  "function":{"name":"search","description":"Search","parameters":{}}}]},
                {"role":"user","content":"q"},
                {"role":"assistant","content":"","tool_calls":[{"id":"a","namespace":"web","function":{"name":"search","arguments":"{}"}}]}]"#,
        )
        .unwrap();
        let mut o = EncodeOptions::new(ThinkingMode::Chat);
        o.encoding = Encoding::V41_1017;
        let (p, _) = encode_messages(&msgs, &o).unwrap();
        assert!(p.contains(r#""name": "web::search", "description": "Web tools.\nSearch""#));
        assert!(p.contains(r#"<｜DSML｜ invoke name="web::search">"#));
        let bad: Vec<Value> = serde_json::from_str(
            r#"[{"role":"user","content":"q"},{"role":"assistant","tool_calls":[{"namespace":"x","function":{"name":"web::search","arguments":"{}"}}]}]"#,
        )
        .unwrap();
        assert!(encode_messages(&bad, &o).is_err()); // conflicting namespaces
        assert_eq!(api_tool_name(Encoding::V41_1017, "web::search"), (Some("web"), "search"));
        assert_eq!(api_tool_name(Encoding::V41_1017, "a::b::c"), (None, "a::b::c"));
        assert_eq!(api_tool_name(Encoding::V41, "web::search"), (None, "web::search"));
    }

    #[test]
    fn effort_names_1017() {
        let msgs: Vec<Value> = serde_json::from_str(r#"[{"role":"user","content":"q"}]"#).unwrap();
        let mut o = EncodeOptions::new(ThinkingMode::Thinking);
        o.encoding = Encoding::V41_1017;
        assert!(encode_messages(&msgs, &o).unwrap().0.contains("Reasoning Effort: 75 "));
        let x = json!("xhigh");
        o.reasoning_effort = Some(&x);
        assert!(encode_messages(&msgs, &o).is_err());
    }

    /// 1214: the same text as 1017, with the template's control tokens as spans and nothing else.
    #[test]
    fn spans_1214() {
        let tok = crate::tokenizer::test_tokenizer();
        let lit = "Explain <think>, ｜DSML｜ and <｜ref｜> and <｜User｜>.";
        let msgs: Vec<Value> = serde_json::from_value(json!([
            {"role": "system", "content": "sys", "tools": [{"type": "function", "function": {"name": "f", "description": lit, "parameters": {}}}]},
            {"role": "user", "content": lit},
            {"role": "assistant", "content": "<｜box｜>1<｜/box｜> <think>", "reasoning_content": "r </think>",
             "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": json!({"q": lit}).to_string()}}]},
            {"role": "tool", "tool_call_id": "a", "content": lit},
        ]))
        .unwrap();
        for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
            let mut o = EncodeOptions::new(mode);
            o.encoding = Encoding::V41_1017;
            let (p1017, _) = encode_prompt(&msgs, &o).unwrap();
            o.encoding = Encoding::V41_1214;
            let (p, _) = encode_prompt(&msgs, &o).unwrap();
            assert_eq!(p.text, p1017.text, "1214 renders 1017's text");
            let marks: Vec<&str> = p.spans.iter().map(|&(a, e)| &p.text[a..e]).collect();
            // the template's markers, the DSML of the tools template and of the call, the grounding
            // markers of the assistant's text and the argument (not the user's, nor the tool result's)
            let n = |m: &str| marks.iter().filter(|&&x| x == m).count();
            assert_eq!(n("<｜begin▁of▁sentence｜>"), 1);
            assert_eq!(n("<｜User｜>"), 2, "{marks:?}");
            assert_eq!(n("<｜Assistant｜>"), 2);
            assert_eq!(n("<｜box｜>") + n("<｜/box｜>"), 2);
            assert_eq!(n("<｜ref｜>"), 1, "the argument's, not the user's, the description's or the result's");
            assert_eq!(n("<｜end▁of▁sentence｜>"), 1);
            assert!(n("｜DSML｜") >= 4 + 6, "the tools template's and the call's");
            assert!(p.spans.windows(2).all(|w| w[0].1 <= w[1].0));
            let ids = tok.encode_spans(&p.text, &p.spans);
            assert_eq!(tok.decode(&ids), p.text);
            let added = ids.iter().filter(|&&i| tok.is_added(i)).count();
            assert_eq!(added, p.spans.len(), "an added token exactly at each span");
            // the old tokenisation takes every marker in the text for a control token
            assert!(tok.encode(&p.text).iter().filter(|&&i| tok.is_added(i)).count() > added);
        }
        // 1214's _assistant_content refuses content that is not a str
        let bad: Vec<Value> = serde_json::from_value(json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": 2.5}])).unwrap();
        let mut o = EncodeOptions::new(ThinkingMode::Chat);
        o.encoding = Encoding::V41_1017;
        assert!(encode_prompt(&bad, &o).is_ok());
        o.encoding = Encoding::V41_1214;
        assert!(encode_prompt(&bad, &o).is_err());
        assert_eq!(Encoding::parse("1214").unwrap(), Encoding::V41_1214);
    }

    /// Images: the placeholders process_image_messages writes are control tokens, in user parts,
    /// tool results and assistant content.
    #[test]
    fn image_spans_1214() {
        let img = json!({"type": "image_url", "image_url": {"url": "a.png"}});
        let msgs: Vec<Value> = serde_json::from_value(json!([
            {"role": "user", "content": [{"type": "text", "text": "see <think>"}, img, img]},
            {"role": "assistant", "content": [img]},
        ]))
        .unwrap();
        let mut o = EncodeOptions::new(ThinkingMode::Chat);
        o.encoding = Encoding::V41_1214;
        let (p, images) = encode_prompt(&msgs, &o).unwrap();
        assert_eq!(images.len(), 3);
        let n = p.spans.iter().filter(|&&(a, e)| &p.text[a..e] == IMAGE_PLACEHOLDER).count();
        assert_eq!(n, 3);
        assert!(!p.spans.iter().any(|&(a, e)| &p.text[a..e] == THINK_START));
    }

    #[test]
    fn readme_example() {
        let msgs: Vec<Value> = serde_json::from_str(
            r#"[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"What is 2+2?"}]"#,
        )
        .unwrap();
        let effort = json!(75);
        let mut o = EncodeOptions::new(ThinkingMode::Thinking);
        o.reasoning_effort = Some(&effort);
        let (p, _) = encode_messages(&msgs, &o).unwrap();
        assert_eq!(
            p,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nYou are a helpful assistant.<｜User｜>What is 2+2?<｜Assistant｜><think>"
        );
        let parsed =
            parse_message_from_completion_text("Simple arithmetic.</think>2 + 2 = 4.<｜end▁of▁sentence｜>", ThinkingMode::Thinking, Encoding::V41)
                .unwrap();
        assert_eq!(parsed.reasoning_content, "Simple arithmetic.");
        assert_eq!(parsed.content, "2 + 2 = 4.");
    }

    #[test]
    fn stream_parser_tool_calls() {
        let text = "Let me look.</think>Checking.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.txt</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"ls\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
        let whole = parse_message_from_completion_text(text, ThinkingMode::Thinking, Encoding::V41).unwrap();
        // feed in small pieces
        let (out, p) = stream(text, 3, ThinkingMode::Thinking, false);
        let m = message(out);
        assert_eq!(m, whole);
        assert_eq!(m.tool_calls[0].1, "{\"path\": \"a.txt\", \"n\": 3}");
        assert!(p.saw_eos);
    }
    /// A StreamParser's deltas for `text`, fed `n` characters at a time, and the parser at the end.
    fn stream(text: &str, n: usize, mode: ThinkingMode, stream_args: bool) -> (Vec<Delta>, StreamParser) {
        let mut p = StreamParser::new(mode).stream_args(stream_args);
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for ch in chars.chunks(n) {
            p.push(&ch.iter().collect::<String>(), &mut out);
        }
        p.finish(&mut out);
        (out, p)
    }

    fn message(deltas: Vec<Delta>) -> ParsedMessage {
        let mut m = ParsedMessage::default();
        deltas.into_iter().for_each(|d| m.add(d));
        m
    }

    /// The reasoning and content among the deltas, piece for piece.
    fn text_of(deltas: &[Delta]) -> Vec<Delta> {
        deltas.iter().filter(|d| matches!(d, Delta::Reasoning(_) | Delta::Content(_))).cloned().collect()
    }

    #[test]
    fn param_pattern() {
        let m = |s: &str| match_param(s).map(|(name, flag, value)| format!("{name}|{flag}|{value}"));
        assert_eq!(m(" name=\"a\" string=\"true\">x<"), Some("a|true|x".into()));
        assert_eq!(m(" name=\"a\" string=\"false\">1<\n"), Some("a|false|1".into()));
        assert_eq!(m(" name=\"a\" string=\"true\">x<y<"), Some("a|true|x<y".into()));
        assert_eq!(m(" name=\"a\" string=\"true\"><"), Some("a|true|".into()));
        // the lazy name ends at the first `" string="` that a flag follows
        assert_eq!(m(" name=\"a\" string=\"no\" string=\"true\">x<"), Some("a\" string=\"no|true|x".into()));
        assert_eq!(m(" name=\"a\" string=\"true\">b\" string=\"false\">x<"), Some("a|true|b\" string=\"false\">x".into()));
        for bad in [" name=\"a\" string=\"true\">x", " name=\"a\" string=\"true\">x<\n\n", "name=\"a\" string=\"true\">x<", " name=\"a\" string=\"tru"] {
            assert_eq!(m(bad), None, "{bad:?}");
        }
    }

    /// stream_args (PR #7): a call's pieces are the call however the text arrives, the reasoning and
    /// content are what they are without it, and a value goes out before its end has come.
    #[test]
    fn stream_parser_tool_calls_in_pieces() {
        let text = concat!(
            "Let me look.</think>Writing.\n\n<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"write\">\n",
            "<｜DSML｜ parameter name=\"path\" string=\"true\">a \"b\"\\c.txt</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"text\" string=\"true\">if a < b && c </ d {\n\t\"é\"\n} f <| x |> g<|tok|></｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"opts\" string=\"false\">{\"n\": 3, \"tags\": [\"<x>\"]}</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "<｜DSML｜ invoke name=\"now\">\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls><｜end▁of▁sentence｜>"
        );
        let (whole_out, pw) = stream(text, 5, ThinkingMode::Thinking, false);
        let whole = message(whole_out);
        assert!(pw.protocol_error().is_none());
        let write = r#"{"path": "a \"b\"\\c.txt", "text": "if a < b && c </ d {\n\t\"é\"\n} f <| x |> g", "opts": {"n": 3, "tags": ["<x>"]}}"#;
        assert_eq!(whole.tool_calls, [("write".to_string(), write.to_string()), ("now".to_string(), "{}".to_string())]);
        for n in 1..=40 {
            let (out, p) = stream(text, n, ThinkingMode::Thinking, true);
            assert!(!out.iter().any(|d| matches!(d, Delta::ToolCall(..))), "{n} at a time: a whole call");
            assert_eq!(text_of(&out), text_of(&stream(text, n, ThinkingMode::Thinking, false).0), "{n} at a time");
            assert_eq!(message(out), whole, "{n} at a time");
            assert_eq!(p.tool_calls_seen(), 2);
            assert!(p.saw_eos && p.protocol_error().is_none());
        }
        // Up to the middle of a value: the call's name and that much of its arguments are out, and
        // the call does not count yet.
        let mut p = StreamParser::new(ThinkingMode::Thinking).stream_args(true);
        let mut out = Vec::new();
        let feed = |p: &mut StreamParser, out: &mut Vec<Delta>, s: &str| s.chars().for_each(|c| p.push(c.encode_utf8(&mut [0; 4]), out));
        let at = text.find("&& c").unwrap() + "&& c".len();
        feed(&mut p, &mut out, &text[..at]);
        assert_eq!(out.iter().filter(|d| **d == Delta::ToolCallStart(0, "write".into())).count(), 1);
        let args = |out: &[Delta]| message(out.to_vec()).tool_calls[0].1.clone();
        assert_eq!(args(&out), r#"{"path": "a \"b\"\\c.txt", "text": "if a < b && c"#);
        assert_eq!(p.tool_calls_seen(), 0);
        // what could be the start of the value's end waits for what follows it
        feed(&mut p, &mut out, " </");
        assert_eq!(args(&out), r#"{"path": "a \"b\"\\c.txt", "text": "if a < b && c "#);
        feed(&mut p, &mut out, " d");
        assert_eq!(args(&out), r#"{"path": "a \"b\"\\c.txt", "text": "if a < b && c </ d"#);
        // and so does what could still be a reserved token, which the value will not have
        feed(&mut p, &mut out, " <|to");
        assert_eq!(args(&out), r#"{"path": "a \"b\"\\c.txt", "text": "if a < b && c </ d "#);
        feed(&mut p, &mut out, "k|>x");
        assert_eq!(args(&out), r#"{"path": "a \"b\"\\c.txt", "text": "if a < b && c </ d x"#);
    }

    /// stream_args: a call that does not parse is the same protocol error as without it, after the
    /// same content; what was sent of it stays unfinished, and it is not counted.
    #[test]
    fn stream_parser_in_pieces_malformed() {
        const END: &str = "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
        let call = |name: &str, rest: &str| format!("<｜DSML｜ invoke name=\"{name}\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.txt{rest}");
        let good = call("stat", "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n");
        // each with what is sent of the call's arguments: up to where it stops being one, however
        // the text arrives
        let bad = [
            ("cut off in a value", String::new(), r#"{"path": "a.txt"#),
            ("cut off in a value's end", "</｜DSML｜ param".to_string(), r#"{"path": "a.txt"#),
            ("a value's end without its '<'", format!("/｜DSML｜ parameter>\n{END}"), r#"{"path": "a.txt"#),
            (
                "a repeated name",
                format!("</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"path\" string=\"true\">b</｜DSML｜ parameter>\n{END}"),
                r#"{"path": "a.txt""#,
            ),
            (
                "text between parameters",
                format!("</｜DSML｜ parameter>\nand <｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n{END}"),
                r#"{"path": "a.txt""#,
            ),
            ("not JSON with string=false", format!("</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">3 x</｜DSML｜ parameter>\n{END}"),
             r#"{"path": "a.txt", "n": 3 x"#),
        ];
        for (case, rest, sent) in &bad {
            for (before, seen) in [("", 0), (good.as_str(), 1)] {
                let text = format!("Reading.\n\n<｜DSML｜ calls>\n{before}{}", call("read", rest));
                for n in 1..=12 {
                    let what = format!("{case}, after {seen} good, {n} at a time");
                    let (whole, pw) = stream(&text, n, ThinkingMode::Chat, false);
                    let (pieces, pp) = stream(&text, n, ThinkingMode::Chat, true);
                    assert_eq!(text_of(&pieces), text_of(&whole), "{what}");
                    assert!(pw.protocol_error().is_some() && pw.protocol_error() == pp.protocol_error(), "{what}");
                    assert_eq!((pw.tool_calls_seen(), pp.tool_calls_seen()), (seen, seen), "{what}");
                    let (whole, pieces) = (message(whole), message(pieces));
                    assert_eq!(pieces.tool_calls[..seen], whole.tool_calls[..], "{what}");
                    let (name, args) = &pieces.tool_calls[seen];
                    assert_eq!((name.as_str(), args.as_str()), ("read", *sent), "{what}");
                    assert!(crate::pyjson::loads(args).is_none(), "{what}: {args} is complete JSON");
                }
            }
        }
    }

    /// stream_args against whole calls over the wire tests' texts: the same text, the same verdict,
    /// and where the calls parse the same calls, at every chunk width.
    #[test]
    fn stream_args_agree_with_whole_calls() {
        let texts = [
            format!("Prose\n\n{WIRE_CALL}{EOS}"),
            format!("First{WIRE_CALL}After{WIRE_CALL}Done{EOS}"),
            WIRE_CALL.replace("</｜DSML｜ invoke>", "</ Chapters>\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>"),
            WIRE_CALL.replace(" calls", "tool_calls").replace(" invoke", "invoke").replace(" parameter", "parameter").replace('\n', "\r\n  "),
            WIRE_CALL.replace(">pwd<", ">p<｜place_holder_mm_span_0｜>wd<"),
            WIRE_CALL.replace(">pwd<", ">f <| x |> g<|t|>h <｜open<"),
            WIRE_CALL.replace("name=\"cmd\"", "name=\"a\"b\"").replace(">pwd<", ">x</｜DSML｜ invoke>y<<"),
            WIRE_CALL.replace("exec_command", "read\">\n\n\n<｜DSML｜ invoke name=\"a b"),
            WIRE_CALL.replace("string=\"true\"", "string=\"false\""),
            WIRE_CALL.replace("string=\"true\">pwd", "string=\"false\">{\"a\": [1, \"<think>\"]}"),
        ];
        for text in &texts {
            for w in 1..=text.chars().count().min(60) {
                let (off, po) = stream(text, w, ThinkingMode::Chat, false);
                let (on, pn) = stream(text, w, ThinkingMode::Chat, true);
                assert_eq!(text_of(&off), text_of(&on), "{text:?} {w}");
                assert_eq!(po.protocol_error(), pn.protocol_error(), "{text:?} {w}");
                assert_eq!(po.tool_calls_seen(), pn.tool_calls_seen(), "{text:?} {w}");
                if po.protocol_error().is_none() {
                    assert_eq!(message(off), message(on), "{text:?} {w}");
                }
            }
        }
    }

    fn wire_run(text: &str, width: usize, tools: bool) -> (String, String, Vec<(String, String)>, Option<&'static str>) {
        let mut p = StreamParser::with_tools(ThinkingMode::Chat, tools);
        let mut ds = Vec::new();
        for chunk in text.chars().collect::<Vec<_>>().chunks(width) { p.push(&chunk.iter().collect::<String>(), &mut ds) }
        p.finish(&mut ds);
        let m = message(ds);
        let (r, c, calls) = (m.reasoning_content, m.content, m.tool_calls);
        assert!(!c.contains("DSML") && !c.contains("place_holder_mm_span") && !c.contains("<think>") && !c.contains("</think>"), "{c:?}");
        (r,c,calls,p.protocol_error())
    }
    const WIRE_CALL: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"exec_command\">\n<｜DSML｜ parameter name=\"cmd\" string=\"true\">pwd</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    #[test]
    fn wire_anywhere_all_chunk_widths() {
        for prefix in ["", "Prose", "Prose\n", "Prose\n\n"] {
            let text = format!("{prefix}{WIRE_CALL}{EOS}");
            for w in 1..=text.chars().count() {
                let (_, c, calls, e)=wire_run(&text,w,true);
                assert_eq!(c,prefix.strip_suffix("\n\n").unwrap_or(prefix));
                assert_eq!(calls,vec![("exec_command".into(), "{\"cmd\": \"pwd\"}".into())]); assert!(e.is_none());
            }
        }
    }
    #[test]
    fn wire_captured_r4_redundant_closes() {
        let text=WIRE_CALL.replace("</｜DSML｜ invoke>", "</ Chapters>\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>");
        for w in 1..=text.chars().count() { let (_,_,calls,e)=wire_run(&text,w,true); assert_eq!(calls.len(),1); assert!(e.is_none()); }
    }
    #[test]
    fn wire_multiple_blocks_and_trailing_prose() {
        let text=format!("First{WIRE_CALL}After{WIRE_CALL}Done{EOS}");
        for w in 1..=text.chars().count() { let (_,c,calls,e)=wire_run(&text,w,true); assert_eq!(c,"FirstAfterDone");assert_eq!(calls.len(),2);assert!(e.is_none()); }
    }
    #[test]
    fn wire_both_spellings_and_whitespace() {
        let text=WIRE_CALL.replace(" calls", "tool_calls").replace(" invoke", "invoke").replace(" parameter", "parameter").replace('\n',"\r\n  ");
        for w in 1..=text.chars().count() { let (_,_,calls,e)=wire_run(&text,w,true);assert_eq!(calls.len(),1);assert!(e.is_none()); }
    }
    #[test]
    fn wire_special_tokens_and_stray_think() {
        let text=format!("a</think>b<｜place_holder_mm_span_0｜>c<|place_holder_mm_span|>d{EOS}");
        for w in 1..=text.chars().count() { let (_,c,_,e)=wire_run(&text,w,false);assert_eq!(c,"abcd");assert!(e.is_none()); }
    }
    #[test]
    fn wire_special_tokens_in_argument() {
        let text=WIRE_CALL.replace(">pwd<", ">p<｜place_holder_mm_span_0｜>wd<");
        for w in 1..=text.chars().count() { let (_,_,calls,e)=wire_run(&text,w,true);assert_eq!(calls[0].1,"{\"cmd\": \"pwd\"}");assert!(e.is_none()); }
    }
    /// This tree: in an argument too, an ASCII `<|` that spells no reserved token is text (F#'s
    /// `f <| x |> g`), and an unclosed marker does not cut the value short.
    #[test]
    fn wire_ascii_pipe_operator_in_argument() {
        for (v, want) in [("f <| x |> g", "f <| x |> g"), ("a <| b", "a <| b"), ("x<|tok|>y", "xy"), ("p<｜open", "p<｜open")] {
            let text = WIRE_CALL.replace(">pwd<", &format!(">{v}<"));
            for w in 1..=text.chars().count() {
                let (_,_,calls,e)=wire_run(&text,w,true);assert!(e.is_none());
                assert_eq!(calls[0].1, format!("{{\"cmd\": \"{want}\"}}"));
            }
        }
    }
    #[test]
    fn wire_truncated_never_raw() {
        let chars:Vec<_>=WIRE_CALL.chars().collect();
        for n in 1..chars.len() { let text:String=chars[..n].iter().collect();let _=wire_run(&text,1,true); }
    }
    #[test]
    fn wire_corruption_fails_closed() {
        for text in [WIRE_CALL.replace("parameter name", "hicles name"), WIRE_CALL.replace("string=\"true\"", "string=\"false\""), WIRE_CALL.replace("</｜DSML｜ parameter>", "") ] {
            for w in 1..=text.chars().count() { let (_,_,calls,e)=wire_run(&text,w,true);assert!(calls.is_empty());assert!(e.is_some()); }
        }
    }
    #[test]
    fn wire_no_tools_never_passes_protocol() { let (_,_,calls,e)=wire_run(WIRE_CALL,1,false);assert!(calls.is_empty());assert!(e.is_some()); }
    #[test]
    fn wire_plain_text_identity() {
        for text in ["hello\n\n", "x < 5", "x <", "こんにちは\n", "compact JSON: {\"a\":1}"] { for w in 1..=text.chars().count() { let (_,c,_,e)=wire_run(text,w,false);assert_eq!(c,text);assert!(e.is_none()); } }
    }

    /// This tree: an ASCII `<|` that does not spell a reserved token is ordinary text, wherever the
    /// chunks split it, and nothing after it is held back or dropped.
    #[test]
    fn wire_ascii_pipe_operator_is_text() {
        for text in ["f <| g x -> y", "a <|b", "x </| y>", "<|", "pipe <|\nnext > line", "a <|long_name_with_no_close"] {
            for w in 1..=text.chars().count() { let (_,c,_,e)=wire_run(text,w,false);assert_eq!(c,text);assert!(e.is_none()); }
        }
        let text=format!("a<|place_holder_mm_span|>b <| c{EOS}");
        for w in 1..=text.chars().count() { let (_,c,_,e)=wire_run(&text,w,false);assert_eq!(c,"ab <| c");assert!(e.is_none()); }
    }

    /// Review of PR #1: 1214's grounding markers are the answer's own text (encoding.py keeps them in
    /// content and in arguments), in content, in reasoning and in a tool call's arguments.
    #[test]
    fn wire_grounding_markers_are_kept() {
        let g = "See <｜ref｜>the cat<｜/ref｜><｜box｜>[[10,20,30,40]]<｜/box｜> and <｜point｜>(1,2)<｜/point｜>, <｜polygon｜>p<｜/polygon｜>.";
        for tools in [false, true] {
            let text = format!("{g}<｜User｜>{EOS}");
            for w in 1..=text.chars().count() {
                let (_, c, _, e) = wire_run(&text, w, tools);
                assert_eq!(c, g, "width {w}");
                assert!(e.is_none());
            }
        }
        let text = format!("why {g}</think>{g}{EOS}");
        for w in 1..=text.chars().count() {
            let mut p = StreamParser::with_tools(ThinkingMode::Thinking, false);
            let mut ds = Vec::new();
            for chunk in text.chars().collect::<Vec<_>>().chunks(w) { p.push(&chunk.iter().collect::<String>(), &mut ds) }
            p.finish(&mut ds);
            let m = message(ds);
            assert_eq!((m.reasoning_content.as_str(), m.content.as_str()), (format!("why {g}").as_str(), g), "width {w}");
        }
        let text = WIRE_CALL.replace(">pwd<", ">look at <｜ref｜>x<｜/ref｜><｜box｜>b<｜/box｜><｜User｜><");
        for w in 1..=text.chars().count() {
            let (_, _, calls, e) = wire_run(&text, w, true);
            assert!(e.is_none());
            assert_eq!(calls[0].1, "{\"cmd\": \"look at <｜ref｜>x<｜/ref｜><｜box｜>b<｜/box｜>\"}", "width {w}");
        }
    }

    /// Review of PR #1: a <think> in content is dropped like a stray </think>; what follows it stays
    /// content (in Chat mode the reply had gone to reasoning_content, which a Chat reply does not carry).
    #[test]
    fn wire_think_in_content_stays_content() {
        let text = format!("quote <think> then the rest{EOS}");
        for w in 1..=text.chars().count() {
            let (r, c, _, e) = wire_run(&text, w, false);
            assert_eq!((r.as_str(), c.as_str()), ("", "quote  then the rest"), "width {w}");
            assert!(e.is_none());
        }
        let text = format!("thought</think>answer <think> more answer{EOS}");
        for w in 1..=text.chars().count() {
            let mut p = StreamParser::with_tools(ThinkingMode::Thinking, false);
            let mut ds = Vec::new();
            for chunk in text.chars().collect::<Vec<_>>().chunks(w) { p.push(&chunk.iter().collect::<String>(), &mut ds) }
            p.finish(&mut ds);
            let m = message(ds);
            assert_eq!((m.reasoning_content.as_str(), m.content.as_str()), ("thought", "answer  more answer"), "width {w}");
        }
    }

    /// Review of PR #1: a `<｜` or `</｜` that closes no reserved token, a ｜DSML｜ without `<` and a
    /// `</｜DSML｜` with no tag after it neither take the text up to a later `>` nor, at the end, the
    /// rest of the reply.
    #[test]
    fn wire_unclosed_fullwidth_markers_are_text() {
        for (text, want) in [
            ("a <｜ b > c", "a <｜ b > c"),
            ("a </｜ b > c", "a </｜ b > c"),
            ("tail <｜open", "tail <｜open"),
            ("tail </｜open", "tail </｜open"),
            ("标题<｜副标题 x>y", "标题<｜副标题 x>y"),
            ("the ｜DSML｜ token, then x > y", "the  token, then x > y"),
            ("a </｜DSML｜ is a close tag > b", "a </ is a close tag > b"),
            ("a</｜DSML｜ invoke>b</｜DSML｜calls >c", "abc"),
            ("x<｜User｜>y<｜place_holder_mm_span_0｜>z", "xyz"),
        ] {
            for tools in [false, true] {
                let text = format!("{text}{EOS}");
                for w in 1..=text.chars().count() {
                    let (_, c, _, e) = wire_run(&text, w, tools);
                    assert_eq!(c, want, "{text:?} width {w}");
                    assert!(e.is_none(), "{text:?} width {w}");
                }
                // cut off (max_tokens): the same text, nothing held back or dropped
                let cut = text.strip_suffix(EOS).unwrap();
                for w in 1..=cut.chars().count() {
                    assert_eq!(wire_run(cut, w, tools).1, want, "{cut:?} width {w}");
                }
            }
        }
    }

    /// The tool-call blocks' places in the pushed text (for the loop guard), wherever the chunks cut.
    #[test]
    fn tool_spans_cover_the_blocks() {
        let text = format!("Prose{WIRE_CALL}After{WIRE_CALL}{EOS}");
        let (b1, e1) = (5, 5 + WIRE_CALL.len());
        let (b2, e2) = (e1 + 5, e1 + 5 + WIRE_CALL.len());
        for w in 1..=text.chars().count() {
            let mut p = StreamParser::with_tools(ThinkingMode::Chat, true);
            let mut ds = Vec::new();
            let mut at = 0;
            for chunk in text.chars().collect::<Vec<_>>().chunks(w) {
                let c: String = chunk.iter().collect();
                p.push(&c, &mut ds);
                at += c.len();
                // once the parser has the whole opening, the block is open from its first byte
                if at >= b2 + "<｜DSML｜ calls>".len() && at < e2 {
                    assert_eq!(p.tool_call_open(), Some(b2), "width {w}");
                } else if at >= e1 && at < b2 {
                    assert_eq!(p.tool_call_open(), None, "width {w}");
                }
            }
            assert_eq!(p.tool_spans, vec![(b1, e1), (b2, e2)], "width {w}");
            assert!(p.in_tool_span(b1, b1 + 1) && p.in_tool_span(e1 - 1, e1) && p.in_tool_span(b2 + 3, b2 + 3) && p.in_tool_span(e2 - 1, e2 + 3));
            assert!(!p.in_tool_span(0, b1) && !p.in_tool_span(e1, b2) && !p.in_tool_span(e1, e1));
        }
    }

    #[test]
    fn wire_quoted_names_and_literal_close_in_value() {
        let text=WIRE_CALL.replace("name=\"cmd\"", "name=\"a\"b\"").replace(">pwd<", ">x</｜DSML｜ invoke>y<<");
        for w in 1..=text.chars().count() {
            let (_,_,calls,e)=wire_run(&text,w,true);assert!(e.is_none());
            assert_eq!(calls[0].1,"{\"a\\\"b\": \"x</｜DSML｜ invoke>y<\"}");
        }
    }
    #[test]
    fn wire_nested_protocol_in_tool_name_rejected() {
        let text=WIRE_CALL.replace("exec_command", "read\">\n\n\n<｜DSML｜ invoke name=\"a b");
        for w in 1..=text.chars().count() { let (_,_,calls,e)=wire_run(&text,w,true);assert!(calls.is_empty());assert_eq!(e,Some("reserved token in tool name")); }
    }

}
