use super::*;

#[test]
fn test_intern_idempotent() {
    let id1 = LabelId::intern("i");
    let id2 = LabelId::intern("i");
    assert_eq!(id1, id2);
}

#[test]
fn test_prime_operations() {
    let i = LabelId::intern("test_i");
    assert_eq!(i.prime().name(), "test_i'");
    assert_eq!(i.primes(2).name(), "test_i''");
}

#[test]
fn test_fresh_unique() {
    let f1 = LabelId::fresh();
    let f2 = LabelId::fresh();
    assert_ne!(f1, f2);
}
