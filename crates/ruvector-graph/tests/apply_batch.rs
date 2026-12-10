//! `GraphDB::apply_batch` applies removals and upserts as one unit.

use ruvector_graph::{Edge, GraphBatch, GraphDB, Node, NodeBuilder, PropertyValue};

fn node(id: &str, label: &str, file: &str) -> Node {
    NodeBuilder::new()
        .id(id)
        .label(label)
        .property("file", file)
        .build()
}

fn edge(id: &str, from: &str, to: &str, kind: &str) -> Edge {
    Edge::new(
        id.to_string(),
        from.to_string(),
        to.to_string(),
        kind.to_string(),
        Default::default(),
    )
}

/// a.rs holds f and g; b.rs holds h. h calls f, g calls f, f calls h.
fn seeded() -> GraphDB {
    let db = GraphDB::new();
    let batch = GraphBatch {
        upsert_nodes: vec![
            node("f", "Function", "a.rs"),
            node("g", "Function", "a.rs"),
            node("h", "Function", "b.rs"),
        ],
        upsert_edges: vec![
            edge("hf", "h", "f", "CALLS"),
            edge("gf", "g", "f", "CALLS"),
            edge("fh", "f", "h", "CALLS"),
        ],
        ..GraphBatch::new()
    };
    let summary = db.apply_batch(batch).unwrap();
    assert_eq!((summary.nodes_upserted, summary.edges_upserted), (3, 3));
    db
}

fn replace_a_rs() -> GraphBatch {
    GraphBatch {
        remove_nodes: vec!["f".into(), "g".into()],
        upsert_nodes: vec![
            node("f2", "Function", "a.rs"),
            node("g", "Function", "a.rs"),
        ],
        upsert_edges: vec![
            edge("gf2", "g", "f2", "CALLS"),
            edge("f2h", "f2", "h", "CALLS"),
        ],
        ..GraphBatch::new()
    }
}

#[test]
fn replacing_a_file_removes_inbound_edges_of_removed_nodes() {
    let db = seeded();
    let summary = db.apply_batch(replace_a_rs()).unwrap();

    assert_eq!(summary.nodes_removed, 2);
    assert_eq!(summary.edges_removed, 3, "hf, gf and fh touch f or g");
    assert_eq!((summary.nodes_upserted, summary.edges_upserted), (2, 2));
    assert_eq!(db.node_count(), 3);
    assert_eq!(db.edge_count(), 2);
    assert!(
        db.get_edge("hf").is_none(),
        "inbound edge from b.rs is gone"
    );
    assert!(db.get_node("f").is_none());
    assert!(
        db.get_node("g").is_some(),
        "removed then upserted stays present"
    );
}

#[test]
fn indexes_match_a_fresh_build_of_the_same_end_state() {
    let db = seeded();
    db.apply_batch(replace_a_rs()).unwrap();

    let fresh = GraphDB::new();
    fresh
        .apply_batch(GraphBatch {
            upsert_nodes: vec![
                node("h", "Function", "b.rs"),
                node("f2", "Function", "a.rs"),
                node("g", "Function", "a.rs"),
            ],
            upsert_edges: vec![
                edge("gf2", "g", "f2", "CALLS"),
                edge("f2h", "f2", "h", "CALLS"),
            ],
            ..GraphBatch::new()
        })
        .unwrap();

    let ids = |edges: Vec<Edge>| {
        let mut v: Vec<String> = edges.into_iter().map(|e| e.id).collect();
        v.sort();
        v
    };
    for n in ["f", "g", "h", "f2"] {
        let n = n.to_string();
        assert_eq!(
            ids(db.get_outgoing_edges(&n)),
            ids(fresh.get_outgoing_edges(&n)),
            "out {n}"
        );
        assert_eq!(
            ids(db.get_incoming_edges(&n)),
            ids(fresh.get_incoming_edges(&n)),
            "in {n}"
        );
    }
    assert_eq!(
        ids(db.get_edges_by_type("CALLS")),
        ids(fresh.get_edges_by_type("CALLS"))
    );
    let by_file = |d: &GraphDB| {
        d.get_nodes_by_property("file", &PropertyValue::from("a.rs"))
            .len()
    };
    assert_eq!(by_file(&db), by_file(&fresh));
    assert_eq!(db.get_nodes_by_label("Function").len(), 3);
}

#[test]
fn upsert_reindexes_a_changed_node_and_edge() {
    let db = seeded();
    db.apply_batch(GraphBatch {
        upsert_nodes: vec![node("h", "Method", "c.rs")],
        upsert_edges: vec![edge("hf", "h", "g", "REFERENCES")],
        ..GraphBatch::new()
    })
    .unwrap();

    assert_eq!(db.get_nodes_by_label("Method").len(), 1);
    assert_eq!(db.get_nodes_by_label("Function").len(), 2);
    assert!(db
        .get_nodes_by_property("file", &PropertyValue::from("b.rs"))
        .is_empty());
    assert_eq!(db.get_edges_by_type("REFERENCES").len(), 1);
    assert_eq!(db.get_edges_by_type("CALLS").len(), 2);
    assert_eq!(
        db.get_incoming_edges(&"f".to_string()).len(),
        1,
        "hf moved off f"
    );
    assert_eq!(db.get_incoming_edges(&"g".to_string()).len(), 1);
}

#[test]
fn an_edge_with_a_missing_endpoint_rejects_the_whole_batch() {
    let db = seeded();
    let result = db.apply_batch(GraphBatch {
        remove_nodes: vec!["f".into()],
        upsert_nodes: vec![node("z", "Function", "z.rs")],
        upsert_edges: vec![edge("zq", "z", "missing", "CALLS")],
        ..GraphBatch::new()
    });

    let message = result.unwrap_err().to_string();
    assert!(
        message.contains("missing"),
        "names the missing node: {message}"
    );
    assert_eq!(db.node_count(), 3, "nothing was removed or added");
    assert_eq!(db.edge_count(), 3);
    assert!(db.get_node("f").is_some() && db.get_node("z").is_none());
}

#[test]
fn an_edge_to_a_node_removed_in_the_same_batch_is_rejected() {
    let db = seeded();
    let result = db.apply_batch(GraphBatch {
        remove_nodes: vec!["h".into()],
        upsert_edges: vec![edge("new", "f", "h", "CALLS")],
        ..GraphBatch::new()
    });
    assert!(result.is_err());
    assert_eq!(db.node_count(), 3);
}

#[test]
fn unknown_ids_and_empty_batches_are_ignored() {
    let db = seeded();
    let summary = db
        .apply_batch(GraphBatch {
            remove_edges: vec!["nope".into()],
            remove_nodes: vec!["nope".into()],
            ..GraphBatch::new()
        })
        .unwrap();
    assert_eq!(summary, Default::default());
    assert!(GraphBatch::new().is_empty());
    assert_eq!((db.node_count(), db.edge_count()), (3, 3));
}

#[test]
fn listed_edges_and_cascade_edges_are_counted_once() {
    let db = seeded();
    let summary = db
        .apply_batch(GraphBatch {
            remove_edges: vec!["hf".into()],
            remove_nodes: vec!["f".into()],
            ..GraphBatch::new()
        })
        .unwrap();
    assert_eq!(
        summary.edges_removed, 3,
        "hf listed and via f, plus gf and fh"
    );
}

#[cfg(feature = "storage")]
#[test]
fn storage_round_trip_matches_memory_after_reopen() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("graph.redb");
    {
        let db = GraphDB::with_storage(&path).unwrap();
        db.apply_batch(GraphBatch {
            upsert_nodes: vec![
                node("f", "Function", "a.rs"),
                node("g", "Function", "a.rs"),
                node("h", "Function", "b.rs"),
            ],
            upsert_edges: vec![
                edge("hf", "h", "f", "CALLS"),
                edge("gf", "g", "f", "CALLS"),
                edge("fh", "f", "h", "CALLS"),
            ],
            ..GraphBatch::new()
        })
        .unwrap();
        db.apply_batch(replace_a_rs()).unwrap();
        // A rejected batch must not reach disk either.
        assert!(db
            .apply_batch(GraphBatch {
                remove_nodes: vec!["h".into()],
                upsert_edges: vec![edge("bad", "g", "gone", "CALLS")],
                ..GraphBatch::new()
            })
            .is_err());
    }

    let db = GraphDB::with_storage(&path).unwrap();
    assert_eq!(db.node_count(), 3);
    assert_eq!(db.edge_count(), 2);
    assert!(db.get_node("f").is_none() && db.get_node("f2").is_some());
    assert!(db.get_edge("hf").is_none() && db.get_edge("f2h").is_some());
    assert_eq!(db.get_incoming_edges(&"f2".to_string()).len(), 1);
    assert_eq!(db.get_outgoing_edges(&"f".to_string()).len(), 0);
}

#[test]
fn a_node_removed_and_upserted_loses_its_inbound_edges_unless_it_stays_out_of_remove_nodes() {
    // f has inbound edges hf and gf. Listing f in remove_nodes cascades them away.
    let db = seeded();
    db.apply_batch(GraphBatch {
        remove_nodes: vec!["f".into()],
        upsert_nodes: vec![node("f", "Function", "a.rs")],
        ..GraphBatch::new()
    })
    .unwrap();
    assert!(db.get_node("f").is_some());
    assert!(db.get_edge("hf").is_none() && db.get_edge("gf").is_none());

    // Leaving f out of remove_nodes keeps them.
    let db = seeded();
    db.apply_batch(GraphBatch {
        upsert_nodes: vec![node("f", "Function", "a.rs")],
        ..GraphBatch::new()
    })
    .unwrap();
    assert!(db.get_edge("hf").is_some() && db.get_edge("gf").is_some());
}
