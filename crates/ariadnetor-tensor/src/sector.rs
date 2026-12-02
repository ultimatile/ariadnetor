//! Sector trait and concrete types for abelian symmetries.
//!
//! A sector labels an irreducible representation of an abelian symmetry group.
//! The [`Sector`] trait provides fusion (tensor-product selection rule),
//! identity, and dual operations that drive block-sparse tensor construction.

use std::fmt::Debug;
use std::hash::Hash;

/// Abelian symmetry sector.
///
/// For abelian groups the fusion of two sectors is unique and commutative.
/// The following algebraic laws must hold for every implementation:
///
/// - **Identity**: `s.fuse(&S::identity()) == s`
/// - **Inverse**: `s.fuse(&s.dual()) == S::identity()`
/// - **Commutativity**: `s.fuse(&t) == t.fuse(&s)`
///
/// `Ord` is required so that index types can keep sectors in sorted order
/// for binary search and merge operations.
pub trait Sector: Clone + Eq + Ord + Hash + Debug {
    /// Fuse two sectors (tensor-product selection rule).
    fn fuse(&self, other: &Self) -> Self;

    /// The identity (trivial) sector.
    fn identity() -> Self;

    /// The dual (conjugate) sector, mapping incoming ↔ outgoing.
    fn dual(&self) -> Self;
}

// ---------------------------------------------------------------------------
// Z2
// ---------------------------------------------------------------------------

/// Z₂ symmetry sector (values 0 or 1).
///
/// Fusion rule: (a + b) mod 2.
/// Every element is self-dual.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Z2Sector(u8);

impl Z2Sector {
    /// Create a Z₂ sector. Panics if `value` is not 0 or 1.
    pub fn new(value: u8) -> Self {
        assert!(value <= 1, "Z2Sector value must be 0 or 1, got {value}");
        Self(value)
    }

    /// Return the inner value (0 or 1).
    pub fn value(self) -> u8 {
        self.0
    }
}

impl Sector for Z2Sector {
    fn fuse(&self, other: &Self) -> Self {
        Self(self.0 ^ other.0)
    }

    fn identity() -> Self {
        Self(0)
    }

    fn dual(&self) -> Self {
        *self
    }
}

// ---------------------------------------------------------------------------
// U1
// ---------------------------------------------------------------------------

/// U(1) symmetry sector (integer charge).
///
/// Fusion rule: a + b.
/// Dual: −a.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U1Sector(pub i32);

impl Sector for U1Sector {
    fn fuse(&self, other: &Self) -> Self {
        Self(
            self.0
                .checked_add(other.0)
                .expect("U1Sector charge overflow"),
        )
    }

    fn identity() -> Self {
        Self(0)
    }

    fn dual(&self) -> Self {
        Self(self.0.checked_neg().expect("U1Sector charge overflow"))
    }
}

// ---------------------------------------------------------------------------
// Direct-product symmetry via tuples
// ---------------------------------------------------------------------------

impl<A: Sector, B: Sector> Sector for (A, B) {
    fn fuse(&self, other: &Self) -> Self {
        (self.0.fuse(&other.0), self.1.fuse(&other.1))
    }

    fn identity() -> Self {
        (A::identity(), B::identity())
    }

    fn dual(&self) -> Self {
        (self.0.dual(), self.1.dual())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests;
