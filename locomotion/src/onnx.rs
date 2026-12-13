// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Check the properties of the exact model bytes before loading the actor.

use prost::Message;
use std::io;

const COMMAND_PROPERTY: &str = "command_semantics";

pub(super) fn qualify_inline(bytes: &[u8]) -> io::Result<Metadata> {
    let model = Model::decode(bytes).map_err(io::Error::other)?;
    let graph = model
        .graph
        .ok_or_else(|| crate::invalid("missing ONNX graph"))?;
    if graph.inline()
        && model.training.iter().all(|training| {
            training
                .initialization
                .iter()
                .chain(&training.algorithm)
                .all(Graph::inline)
        })
        && model.functions.iter().all(|function| {
            function.nodes.iter().all(Node::inline) && function.attrs.iter().all(Attribute::inline)
        })
    {
        Ok(Metadata(model.metadata))
    } else {
        Err(crate::invalid("ONNX external tensor data is forbidden"))
    }
}

pub(super) fn qualify(bytes: &[u8], command_semantics: &str) -> io::Result<Metadata> {
    let metadata = qualify_inline(bytes)?;
    if metadata.get(COMMAND_PROPERTY).ok() != Some(command_semantics) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Walk ONNX requires one {COMMAND_PROPERTY} property equal to {command_semantics}"
            ),
        ));
    }
    Ok(metadata)
}

pub(super) struct Metadata(Vec<Property>);

impl Metadata {
    #[cfg(test)]
    pub(super) fn from_entries(entries: std::collections::BTreeMap<String, String>) -> Self {
        Self(
            entries
                .into_iter()
                .map(|(key, value)| Property { key, value })
                .collect(),
        )
    }

    pub fn get(&self, key: &str) -> io::Result<&str> {
        let mut properties = self.0.iter().filter(|property| property.key == key);
        match (properties.next(), properties.next()) {
            (Some(property), None) if !property.value.is_empty() => Ok(&property.value),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ONNX requires one nonempty {key} property"),
            )),
        }
    }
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
    initializers: Vec<Tensor>,
    #[prost(message, repeated, tag = "15")]
    sparse: Vec<SparseTensor>,
}

impl Graph {
    fn inline(&self) -> bool {
        self.nodes.iter().all(Node::inline)
            && self.initializers.iter().all(Tensor::inline)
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
    tensor: Vec<Tensor>,
    #[prost(message, repeated, tag = "6")]
    graph: Vec<Graph>,
    #[prost(message, repeated, tag = "10")]
    tensors: Vec<Tensor>,
    #[prost(message, repeated, tag = "11")]
    graphs: Vec<Graph>,
    #[prost(message, repeated, tag = "22")]
    sparse: Vec<SparseTensor>,
    #[prost(message, repeated, tag = "23")]
    sparse_tensors: Vec<SparseTensor>,
}

impl Attribute {
    fn inline(&self) -> bool {
        self.tensor.iter().chain(&self.tensors).all(Tensor::inline)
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
    values: Vec<Tensor>,
    #[prost(message, repeated, tag = "2")]
    indices: Vec<Tensor>,
}

impl SparseTensor {
    fn inline(&self) -> bool {
        self.values.iter().chain(&self.indices).all(Tensor::inline)
    }
}

#[derive(Message)]
struct Tensor {
    #[prost(message, repeated, tag = "13")]
    external: Vec<External>,
    #[prost(int32, tag = "14")]
    location: i32,
}

impl Tensor {
    fn inline(&self) -> bool {
        self.external.is_empty() && self.location == 0
    }
}

#[derive(Message)]
struct External {}
