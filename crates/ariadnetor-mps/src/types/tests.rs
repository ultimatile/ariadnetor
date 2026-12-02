use super::CanonicalForm;

#[test]
#[should_panic(expected = "center_site: the chain must have at least one site")]
fn center_site_rejects_an_empty_chain() {
    CanonicalForm::Left.center_site(0);
}
