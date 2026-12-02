/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Generic delimited JSON tool-call dialect (`<open>{"name":...,"arguments":...}<close>`).

use crate::Result;
use serde_json::Value;

pub struct TaggedJson;

/// Returns true when scanning `text` ends inside an unclosed JSON string literal,
/// meaning an apparent closing delimiter appeared inside a string value.
fn ends_in_json_string(text: &str) -> bool {
    let mut in_string = false;
    let mut escaped = false;
    for byte in text.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
        } else if byte == b'"' {
            in_string = true;
        }
    }
    in_string
}

impl TaggedJson {
    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Vec<(String, String)>> {
        let trimmed = body.trim();
        let value: Value = serde_json::from_str(trimmed)
            .map_err(|error| format!("invalid tagged JSON tool call: {error}"))?;
        let object = value
            .as_object()
            .ok_or("tagged JSON tool call must be a JSON object")?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or("tagged JSON tool call requires a nonempty string name")?;
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        if eos && function.is_some_and(|f| f["strict"].as_bool() == Some(true)) {
            return Err("incomplete strict tagged JSON tool call".into());
        }
        let arguments = match object.get("arguments") {
            None | Some(Value::Null) => "{}".to_owned(),
            Some(Value::Object(_)) => object["arguments"].to_string(),
            Some(Value::String(raw)) => {
                let parsed: Value = serde_json::from_str(raw.trim())
                    .map_err(|error| format!("tagged JSON tool call arguments string is invalid JSON: {error}"))?;
                if !parsed.is_object() {
                    return Err("tagged JSON tool call arguments must be a JSON object".into());
                }
                parsed.to_string()
            }
            Some(_) => return Err("tagged JSON tool call arguments must be a JSON object".into()),
        };
        Ok(vec![(name.to_owned(), arguments)])
    }
}

impl super::tagged::ToolDialect for TaggedJson {
    const NAME: &'static str = "tagged JSON";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "";
    const CLOSE: &'static str = "";

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, false)
    }

    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Option<Vec<(String, String)>>> {
        if ends_in_json_string(body) {
            return Ok(None);
        }
        Self::parse_body(body, tools, false).map(Some)
    }

    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart, TaggedOutput, ToolDialect};
    use crate::output::{Event, Input, ModelOutput, Termination};
    use serde_json::json;

    #[test]
    fn parses_object_string_and_omitted_arguments() {
        assert_eq!(
            TaggedJson::parse(r#"{"name":"search","arguments":{"q":"café","n":2}}"#, &[]).unwrap(),
            vec![("search".into(), r#"{"q":"café","n":2}"#.into())]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"ping","arguments":"{\"ok\":true}"}"#, &[]).unwrap(),
            vec![("ping".into(), r#"{"ok":true}"#.into())]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"ping"}"#, &[]).unwrap(),
            vec![("ping".into(), "{}".into())]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"ping","arguments":null}"#, &[]).unwrap(),
            vec![("ping".into(), "{}".into())]
        );
    }

    #[test]
    fn rejects_malformed_or_non_object_payloads() {
        for body in [
            "",
            "[]",
            r#"{"name":""}"#,
            r#"{"arguments":{}}"#,
            r#"{"name":"f","arguments":[1,2]}"#,
            r#"{"name":"f","arguments":"not json"}"#,
            r#"{"name":"f","arguments":"[]"}"#,
            r#"{"name":"f","arguments":{}} trailing"#,
        ] {
            assert!(TaggedJson::parse(body, &[]).is_err(), "{body}");
        }
    }

    #[test]
    fn streams_custom_delimiters_and_allows_closing_tag_inside_json_string() {
        let tools = vec![json!({"function":{"name":"echo","parameters":{"type":"object"}}})];
        let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let stream = r#"before<ctrl3>{"name":"echo","arguments":{"text":"use <ctrl4> literally"}}<ctrl4>after"#;
        let mut events = Vec::new();
        for ch in stream.chars() {
            events.extend(parser.push(Input::Text(&ch.to_string())).unwrap());
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let mut content = String::new();
        let mut calls = Vec::new();
        for event in events {
            match event {
                Event::Content(text) => content.push_str(&text),
                Event::ToolBegin { name, .. } => calls.push((name, String::new())),
                Event::ToolArguments { text, .. } => calls.last_mut().unwrap().1.push_str(&text),
                _ => {}
            }
        }
        assert_eq!(content, "beforeafter");
        assert_eq!(
            calls,
            vec![("echo".into(), r#"{"text":"use <ctrl4> literally"}"#.into())]
        );
    }

    #[test]
    fn eos_accepts_complete_non_strict_and_rejects_strict_calls() {
        let non_strict = vec![json!({"function":{"name":"ping"}})];
        let strict = vec![json!({"function":{"name":"ping","strict":true}})];
        assert_eq!(
            TaggedJson::parse_eos(r#"{"name":"ping","arguments":{}}"#, &non_strict).unwrap(),
            vec![("ping".into(), "{}".into())]
        );
        assert!(TaggedJson::parse_eos(r#"{"name":"ping","arguments":{}}"#, &strict).is_err());
    }
}
