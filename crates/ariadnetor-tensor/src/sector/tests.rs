use super::*;

/// Verify the three algebraic laws for any Sector implementation.
fn assert_sector_laws<S: Sector>(a: &S, b: &S) {
    let id = S::identity();

    // Identity
    assert_eq!(a.fuse(&id), *a);
    assert_eq!(id.fuse(a), *a);

    // Inverse
    assert_eq!(a.fuse(&a.dual()), id);
    assert_eq!(a.dual().fuse(a), id);

    // Commutativity
    assert_eq!(a.fuse(b), b.fuse(a));
}

#[test]
fn z2_laws() {
    let s0 = Z2Sector::new(0);
    let s1 = Z2Sector::new(1);
    assert_sector_laws(&s0, &s1);
    assert_sector_laws(&s1, &s1);
}

#[test]
fn z2_fusion_table() {
    let z0 = Z2Sector::new(0);
    let z1 = Z2Sector::new(1);
    assert_eq!(z0.fuse(&z0), z0);
    assert_eq!(z0.fuse(&z1), z1);
    assert_eq!(z1.fuse(&z0), z1);
    assert_eq!(z1.fuse(&z1), z0);
}

#[test]
fn z2_dual() {
    assert_eq!(Z2Sector::new(0).dual(), Z2Sector::new(0));
    assert_eq!(Z2Sector::new(1).dual(), Z2Sector::new(1));
}

#[test]
fn z2_ord() {
    assert!(Z2Sector::new(0) < Z2Sector::new(1));
}

#[test]
#[should_panic(expected = "Z2Sector value must be 0 or 1")]
fn z2_invalid_value() {
    Z2Sector::new(2);
}

#[test]
fn u1_laws() {
    let s0 = U1Sector(0);
    let s1 = U1Sector(1);
    let s_neg = U1Sector(-3);
    assert_sector_laws(&s0, &s1);
    assert_sector_laws(&s1, &s_neg);
    assert_sector_laws(&s_neg, &s0);
}

#[test]
fn u1_fusion() {
    assert_eq!(U1Sector(2).fuse(&U1Sector(3)), U1Sector(5));
    assert_eq!(U1Sector(-1).fuse(&U1Sector(1)), U1Sector(0));
}

#[test]
fn u1_dual() {
    assert_eq!(U1Sector(3).dual(), U1Sector(-3));
    assert_eq!(U1Sector(0).dual(), U1Sector(0));
}

#[test]
fn u1_ord() {
    assert!(U1Sector(-1) < U1Sector(0));
    assert!(U1Sector(0) < U1Sector(1));
}

#[test]
fn tuple_laws() {
    let a = (U1Sector(1), Z2Sector::new(0));
    let b = (U1Sector(-2), Z2Sector::new(1));
    assert_sector_laws(&a, &b);
}

#[test]
fn tuple_fusion() {
    let a = (U1Sector(1), Z2Sector::new(1));
    let b = (U1Sector(2), Z2Sector::new(1));
    assert_eq!(a.fuse(&b), (U1Sector(3), Z2Sector::new(0)));
}

#[test]
fn tuple_identity_and_dual() {
    let id = <(U1Sector, Z2Sector)>::identity();
    assert_eq!(id, (U1Sector(0), Z2Sector::new(0)));

    let s = (U1Sector(3), Z2Sector::new(1));
    assert_eq!(s.dual(), (U1Sector(-3), Z2Sector::new(1)));
}

#[test]
fn tuple_ord() {
    // Lexicographic: U1 compared first, then Z2
    let a = (U1Sector(0), Z2Sector::new(1));
    let b = (U1Sector(1), Z2Sector::new(0));
    assert!(a < b);
}

#[test]
fn nested_tuple() {
    // (U1 × Z2) × U1 — verifies blanket impl composes
    let a = ((U1Sector(1), Z2Sector::new(0)), U1Sector(2));
    let b = ((U1Sector(-1), Z2Sector::new(1)), U1Sector(3));
    assert_sector_laws(&a, &b);
}
