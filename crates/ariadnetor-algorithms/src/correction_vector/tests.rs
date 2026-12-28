use super::*;

#[test]
fn the_target_weight_enters_as_its_square_root() {
    let params = CorrectionVectorParams {
        max_sweeps: 1,
        overlap_tol: 0.0,
        h_target_weight: 0.25,
        cg: CgParams::default(),
        trunc: crate::test_fixtures::dense_fixtures::NO_TRUNC,
    };
    let constants = Constants::<f64>::new(0.0, 1.0, &params).expect("valid");
    assert_eq!(constants.h_amplitude, 0.5);
}
