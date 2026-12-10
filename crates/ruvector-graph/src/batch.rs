//! Batched changes applied to a [`GraphDB`](crate::GraphDB) as one unit.

use crate::edge::Edge;
use crate::node::Node;
use crate::types::{EdgeId, NodeId};

/// A set of changes applied to a graph together by [`GraphDB::apply_batch`].
///
/// Changes are applied in a fixed order: edges are removed, nodes are removed
/// (taking every remaining edge attached to them along), nodes are upserted,
/// then edges are upserted. A node or edge that is both removed and upserted
/// in the same batch ends up present, with the upserted value. A removed node
/// still takes its attached edges with it, even if it is upserted again: to keep
/// the edges that point at a node you replace, leave it out of `remove_nodes`.
/// This makes "replace everything that came from one source file" a single batch.
///
/// [`GraphDB::apply_batch`]: crate::GraphDB::apply_batch
#[derive(Debug, Clone, Default)]
pub struct GraphBatch {
    /// Edges to remove. Ids that are not in the graph are ignored.
    pub remove_edges: Vec<EdgeId>,
    /// Nodes to remove together with every edge that starts or ends at them.
    /// Ids that are not in the graph are ignored.
    pub remove_nodes: Vec<NodeId>,
    /// Nodes to insert, or to replace when the id already exists.
    pub upsert_nodes: Vec<Node>,
    /// Edges to insert, or to replace when the id already exists. Both
    /// endpoints must exist once the nodes above have been applied.
    pub upsert_edges: Vec<Edge>,
}

impl GraphBatch {
    /// Create an empty batch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the batch holds no changes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.remove_edges.is_empty()
            && self.remove_nodes.is_empty()
            && self.upsert_nodes.is_empty()
            && self.upsert_edges.is_empty()
    }
}

/// What [`GraphDB::apply_batch`](crate::GraphDB::apply_batch) changed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BatchSummary {
    /// Nodes that were in the graph and were removed.
    pub nodes_removed: usize,
    /// Edges that were in the graph and were removed, including the edges
    /// removed because a node they touch was removed.
    pub edges_removed: usize,
    /// Nodes inserted or replaced.
    pub nodes_upserted: usize,
    /// Edges inserted or replaced.
    pub edges_upserted: usize,
}
