//! Products of MPOs.

use ariadnetor_core::Scalar;
use ariadnetor_linalg::contract;
use ariadnetor_tensor::{DenseLayout, DenseStorage, OpsFor};

use crate::chain::assert_bonds_match;
use crate::{Mpo, TensorChain};

impl<T: Scalar> Mpo<DenseStorage<T>, DenseLayout> {
    /// The MPO of the operator product `self · rhs`, in which `rhs` acts
    /// first. Dense only.
    ///
    /// The result is not compressed: each of its bond dimensions is the
    /// product of those of the factors.
    ///
    /// # Panics
    ///
    /// Panics if the MPOs have no sites or differ in length, if the ket
    /// dimension of `self` differs from the bra dimension of `rhs` on a site,
    /// or if two neighboring sites of an MPO disagree on the dimension of
    /// their bond.
    pub fn product<B: OpsFor<DenseStorage<T>>>(&self, backend: &B, rhs: &Self) -> Self {
        assert_eq!(
            self.len(),
            rhs.len(),
            "Mpo::product: the MPOs must have equal lengths"
        );
        assert_bonds_match(self, "Mpo::product");
        assert_bonds_match(rhs, "Mpo::product");

        let sites = self
            .sites()
            .iter()
            .zip(rhs.sites())
            .map(|(left, right)| {
                // `m` is the ket leg of `left` and the bra leg of `right`.
                let site = contract(backend, left, right, "ambc,dkmf->adkbcf").expect(
                    "Mpo::product: the ket dimensions of the left MPO must equal \
                     the bra dimensions of the right one",
                );
                let s = site.shape();
                site.reshape_logical(vec![s[0] * s[1], s[2], s[3], s[4] * s[5]])
            })
            .collect();
        Self::from_sites(sites)
    }
}
