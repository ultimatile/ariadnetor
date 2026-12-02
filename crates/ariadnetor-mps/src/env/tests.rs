use super::*;

#[test]
fn malformed_edge_bond_mpo_detail_is_distinct() {
    // The mpo arm of `edge_bond_detail` adds the identity-flux clause that
    // the bra / ket / wildcard text omits; rendering an mpo edge must
    // surface it, so deleting that arm (collapsing to the wildcard) is
    // observable.
    let mpo = BraketEnvError::MalformedEdgeBond { leg: "mpo_left" }.to_string();
    assert!(mpo.contains("fusing to identity flux"));

    let bra = BraketEnvError::MalformedEdgeBond { leg: "bra_left" }.to_string();
    assert!(!bra.contains("fusing to identity flux"));
}
