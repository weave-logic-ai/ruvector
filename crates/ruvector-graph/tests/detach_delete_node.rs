//! `GraphDB::detach_delete_node` removes a node and every edge attached to it.

use ruvector_graph::{Edge, GraphDB, NodeBuilder};

fn node(db: &GraphDB, id: &str) {
    db.create_node(NodeBuilder::new().id(id).label("N").build())
        .unwrap();
}

fn edge(db: &GraphDB, id: &str, from: &str, to: &str, kind: &str) {
    db.create_edge(Edge::new(
        id.to_string(),
        from.to_string(),
        to.to_string(),
        kind.to_string(),
        Default::default(),
    ))
    .unwrap();
}

/// a -> b, b -> c, c -> b, b -> b (self-loop), a -> c.
fn sample() -> GraphDB {
    let db = GraphDB::new();
    for id in ["a", "b", "c"] {
        node(&db, id);
    }
    edge(&db, "ab", "a", "b", "CALLS");
    edge(&db, "bc", "b", "c", "CALLS");
    edge(&db, "cb", "c", "b", "REFERENCES");
    edge(&db, "bb", "b", "b", "CALLS");
    edge(&db, "ac", "a", "c", "CALLS");
    db
}

#[test]
fn removes_node_and_all_incident_edges() {
    let db = sample();

    assert!(db.detach_delete_node("b").unwrap());

    assert!(db.get_node("b").is_none());
    assert_eq!(db.node_count(), 2);
    assert_eq!(db.edge_count(), 1, "only a -> c is left");
    for gone in ["ab", "bc", "cb", "bb"] {
        assert!(db.get_edge(gone).is_none(), "edge {gone} should be gone");
    }
    assert!(db.get_edge("ac").is_some());
}

#[test]
fn indexes_forget_the_removed_edges() {
    let db = sample();
    db.detach_delete_node("b").unwrap();

    assert!(db.get_outgoing_edges(&"a".to_string()).len() == 1);
    assert!(db.get_incoming_edges(&"c".to_string()).len() == 1);
    assert!(db.get_outgoing_edges(&"b".to_string()).is_empty());
    assert!(db.get_incoming_edges(&"b".to_string()).is_empty());
    assert_eq!(db.get_edges_by_type("CALLS").len(), 1);
    assert!(db.get_edges_by_type("REFERENCES").is_empty());
}

#[test]
fn missing_node_returns_false_and_changes_nothing() {
    let db = sample();
    assert!(!db.detach_delete_node("nope").unwrap());
    assert_eq!(db.node_count(), 3);
    assert_eq!(db.edge_count(), 5);
}

#[test]
fn plain_delete_node_still_leaves_edges() {
    // Pins the documented behaviour of `delete_node` so the two stay distinct.
    let db = sample();
    assert!(db.delete_node("b").unwrap());
    assert_eq!(db.edge_count(), 5);
}

#[cfg(feature = "storage")]
#[test]
fn storage_removes_node_and_edges_together_across_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("graph.redb");

    {
        let db = GraphDB::with_storage(&path).unwrap();
        for id in ["a", "b", "c"] {
            node(&db, id);
        }
        edge(&db, "ab", "a", "b", "CALLS");
        edge(&db, "bc", "b", "c", "CALLS");
        edge(&db, "bb", "b", "b", "CALLS");
        edge(&db, "ac", "a", "c", "CALLS");
        assert!(db.detach_delete_node("b").unwrap());
    }

    let reopened = GraphDB::with_storage(&path).unwrap();
    assert!(reopened.get_node("b").is_none());
    assert_eq!(reopened.node_count(), 2);
    assert_eq!(reopened.edge_count(), 1);
    assert!(reopened.get_edge("ac").is_some());
    assert!(reopened.get_outgoing_edges(&"b".to_string()).is_empty());
}
