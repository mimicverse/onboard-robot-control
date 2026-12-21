// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Inline-tensor ONNX protobuf qualification and metadata property parser.
//!
//! Rejects any ONNX graph, training sub-graph, or function containing external tensor data
//! references so all loaded policy models are strictly self-contained inline binaries.

use prost::Message;
use std::io;

const COMMAND_PROPERTY: &str = "command_semantics";

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

/// Qualified ONNX model metadata key-value properties.
pub struct Metadata(Vec<Property>);

/// Verifies that raw ONNX protobuf bytes contain exclusively inline tensors and returns all
/// declared model metadata properties without requiring any specific protocol key.
pub fn qualify_inline(bytes: &[u8]) -> io::Result<Metadata> {
    let model = Model::decode(bytes).map_err(io::Error::other)?;
    let graph = model.graph.ok_or_else(|| invalid("missing ONNX graph"))?;
    let inline_ok = graph.inline()
        && model.training.iter().all(|t| {
            t.initialization
                .iter()
                .chain(&t.algorithm)
                .all(Graph::inline)
        })
        && model
            .functions
            .iter()
            .all(|f| f.nodes.iter().all(Node::inline) && f.attrs.iter().all(Attribute::inline));
    if !inline_ok {
        return Err(invalid("ONNX external tensor data is forbidden"));
    }
    Ok(Metadata(model.metadata))
}

/// Verifies that raw ONNX protobuf bytes contain exclusively inline tensors and a single
/// `command_semantics` metadata property matching `command_semantics`.
pub fn qualify(bytes: &[u8], command_semantics: &str) -> io::Result<Metadata> {
    let metadata = qualify_inline(bytes)?;
    if metadata.get(COMMAND_PROPERTY).ok() != Some(command_semantics) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "policy ONNX requires one {COMMAND_PROPERTY} property equal to {command_semantics}"
            ),
        ));
    }
    Ok(metadata)
}

impl Metadata {
    pub fn get(&self, key: &str) -> io::Result<&str> {
        let mut props = self.0.iter().filter(|p| p.key == key);
        match (props.next(), props.next()) {
            (Some(p), None) if !p.value.is_empty() => Ok(&p.value),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ONNX requires one nonempty {key} property"),
            )),
        }
    }

    pub fn optional_str(&self, key: &str) -> io::Result<Option<&str>> {
        let mut props = self.0.iter().filter(|p| p.key == key);
        match (props.next(), props.next()) {
            (None, _) => Ok(None),
            (Some(p), None) if !p.value.is_empty() => Ok(Some(&p.value)),
            (Some(_), None) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ONNX optional metadata {key} must not be empty"),
            )),
            (Some(_), Some(_)) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ONNX metadata contains duplicate {key} property"),
            )),
        }
    }

    pub fn optional_bool(&self, key: &str) -> io::Result<Option<bool>> {
        match self.optional_str(key)? {
            None => Ok(None),
            Some("true") => Ok(Some(true)),
            Some("false") => Ok(Some(false)),
            Some(_) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ONNX boolean metadata {key} must be \"true\" or \"false\""),
            )),
        }
    }
}

/// Strictly parses a comma-separated ONNX metadata string list, trimming each entry and
/// rejecting empty raw input or any empty element such as `"j0,,j1"` or `"j0,"`.
pub fn parse_csv_strings(raw: &str, label: &str) -> io::Result<Vec<String>> {
    if raw.trim().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("ONNX metadata {label} must not be empty"),
        ));
    }
    let mut out = Vec::new();
    for entry in raw.split(',') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ONNX metadata {label} contains empty CSV entry"),
            ));
        }
        out.push(trimmed.to_owned());
    }
    Ok(out)
}

fn parse_csv_numbers<T: Copy>(
    raw: &str,
    expected: usize,
    allow_scalar_broadcast: bool,
    label: &str,
    parse_finite: impl Fn(&str) -> Option<T>,
) -> io::Result<Vec<T>> {
    if raw.trim().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("ONNX metadata {label} must not be empty"),
        ));
    }
    let mut out = Vec::with_capacity(expected);
    for entry in raw.split(',') {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ONNX metadata {label} contains empty CSV entry"),
            ));
        }
        let val = parse_finite(trimmed).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ONNX metadata {label} contains non-numeric or non-finite entry"),
            )
        })?;
        out.push(val);
    }
    if allow_scalar_broadcast && let [single] = out.as_slice() {
        return Ok(vec![*single; expected]);
    }
    if out.len() != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "ONNX metadata {label} count {} != expected {expected}",
                out.len()
            ),
        ));
    }
    Ok(out)
}

/// Strictly parses a comma-separated list of finite `f64` values from ONNX metadata, rejecting
/// empty elements, non-finite numbers, and mismatched counts.
pub fn parse_csv_f64(
    raw: &str,
    expected: usize,
    allow_scalar_broadcast: bool,
    label: &str,
) -> io::Result<Vec<f64>> {
    parse_csv_numbers(raw, expected, allow_scalar_broadcast, label, |s| {
        s.parse::<f64>().ok().filter(|v| v.is_finite())
    })
}

/// Strictly parses a comma-separated list of finite `f32` values from ONNX metadata, rejecting
/// empty elements, non-finite numbers, and mismatched counts.
pub fn parse_csv_f32(
    raw: &str,
    expected: usize,
    allow_scalar_broadcast: bool,
    label: &str,
) -> io::Result<Vec<f32>> {
    parse_csv_numbers(raw, expected, allow_scalar_broadcast, label, |s| {
        s.parse::<f32>().ok().filter(|v| v.is_finite())
    })
}

#[derive(Message)]
struct Model {
    #[prost(message, optional, tag = "7")]
    graph: Option<Graph>,
    #[prost(message, repeated, tag = "14")]
    metadata: Vec<Property>,
    #[prost(message, repeated, tag = "20")]
    training: Vec<Training>,
    #[prost(message, repeated, tag = "25")]
    functions: Vec<Function>,
}

#[derive(Message)]
struct Property {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}

#[derive(Message)]
struct Training {
    #[prost(message, repeated, tag = "1")]
    initialization: Vec<Graph>,
    #[prost(message, repeated, tag = "2")]
    algorithm: Vec<Graph>,
}

#[derive(Message)]
struct Function {
    #[prost(message, repeated, tag = "7")]
    nodes: Vec<Node>,
    #[prost(message, repeated, tag = "11")]
    attrs: Vec<Attribute>,
}

#[derive(Message)]
struct Graph {
    #[prost(message, repeated, tag = "1")]
    nodes: Vec<Node>,
    #[prost(message, repeated, tag = "5")]
    initializers: Vec<ProtoTensor>,
    #[prost(message, repeated, tag = "15")]
    sparse: Vec<SparseTensor>,
}

impl Graph {
    fn inline(&self) -> bool {
        self.nodes.iter().all(Node::inline)
            && self.initializers.iter().all(ProtoTensor::inline)
            && self.sparse.iter().all(SparseTensor::inline)
    }
}

#[derive(Message)]
struct Node {
    #[prost(message, repeated, tag = "5")]
    attrs: Vec<Attribute>,
}

impl Node {
    fn inline(&self) -> bool {
        self.attrs.iter().all(Attribute::inline)
    }
}

#[derive(Message)]
struct Attribute {
    #[prost(message, repeated, tag = "5")]
    tensor: Vec<ProtoTensor>,
    #[prost(message, repeated, tag = "6")]
    graph: Vec<Graph>,
    #[prost(message, repeated, tag = "10")]
    tensors: Vec<ProtoTensor>,
    #[prost(message, repeated, tag = "11")]
    graphs: Vec<Graph>,
    #[prost(message, repeated, tag = "22")]
    sparse: Vec<SparseTensor>,
    #[prost(message, repeated, tag = "23")]
    sparse_tensors: Vec<SparseTensor>,
}

impl Attribute {
    fn inline(&self) -> bool {
        self.tensor
            .iter()
            .chain(&self.tensors)
            .all(ProtoTensor::inline)
            && self.graph.iter().chain(&self.graphs).all(Graph::inline)
            && self
                .sparse
                .iter()
                .chain(&self.sparse_tensors)
                .all(SparseTensor::inline)
    }
}

#[derive(Message)]
struct SparseTensor {
    #[prost(message, repeated, tag = "1")]
    values: Vec<ProtoTensor>,
    #[prost(message, repeated, tag = "2")]
    indices: Vec<ProtoTensor>,
}

impl SparseTensor {
    fn inline(&self) -> bool {
        self.values
            .iter()
            .chain(&self.indices)
            .all(ProtoTensor::inline)
    }
}

#[derive(Message)]
struct ProtoTensor {
    #[prost(message, repeated, tag = "13")]
    external: Vec<External>,
    #[prost(int32, tag = "14")]
    location: i32,
}

impl ProtoTensor {
    fn inline(&self) -> bool {
        self.external.is_empty() && self.location == 0
    }
}

#[derive(Message)]
struct External {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_csv_parsers_reject_empty_items_and_non_finite_values() {
        assert_eq!(
            parse_csv_strings("j0, j1 ,j2", "joint_names").unwrap(),
            vec!["j0", "j1", "j2"]
        );
        for bad in ["", "   ", "j0,,j1", ",j0", "j0,", "j0, ,j1"] {
            assert!(
                parse_csv_strings(bad, "joint_names").is_err(),
                "expected rejection for {bad:?}"
            );
        }

        assert_eq!(
            parse_csv_f64("1.0, -2.5", 2, false, "limits").unwrap(),
            vec![1.0, -2.5]
        );
        assert_eq!(
            parse_csv_f32("0.25", 3, true, "action_scale").unwrap(),
            vec![0.25f32; 3]
        );
        for bad in ["", "1.0,,2.0", "1.0,NaN", "1.0,inf", "1.0,"] {
            assert!(
                parse_csv_f64(bad, 2, false, "limits").is_err(),
                "expected rejection for {bad:?}"
            );
        }
    }
}
