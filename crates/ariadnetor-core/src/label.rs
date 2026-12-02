//! Lightweight label identifier (interned string)

use dashmap::DashMap;
use once_cell::sync::Lazy;
use std::sync::atomic::{AtomicU64, Ordering};

/// Interned identifier for a tensor-leg label: a cheap `Copy` handle
/// backed by a process-global string interner.
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct LabelId(u64);

static INTERNER: Lazy<LabelInterner> = Lazy::new(LabelInterner::default);

struct LabelInterner {
    name_to_id: DashMap<String, u64>,
    id_to_name: DashMap<u64, String>,
    next_id: AtomicU64,
}

impl Default for LabelInterner {
    fn default() -> Self {
        Self {
            name_to_id: DashMap::new(),
            id_to_name: DashMap::new(),
            next_id: AtomicU64::new(1),
        }
    }
}

impl LabelId {
    /// Return the id for `name`, interning it on first use; idempotent
    /// for equal names.
    pub fn intern(name: &str) -> Self {
        if let Some(id) = INTERNER.name_to_id.get(name) {
            return LabelId(*id);
        }
        let id = INTERNER.next_id.fetch_add(1, Ordering::SeqCst);
        INTERNER.name_to_id.insert(name.to_string(), id);
        INTERNER.id_to_name.insert(id, name.to_string());
        LabelId(id)
    }

    /// Resolve this id back to its interned name.
    pub fn name(&self) -> String {
        INTERNER
            .id_to_name
            .get(&self.0)
            .map(|e| e.value().clone())
            .unwrap_or_else(|| format!("<unknown:{}>", self.0))
    }

    /// Mint a fresh, unique label with an internal temporary name.
    pub fn fresh() -> Self {
        let id = INTERNER.next_id.fetch_add(1, Ordering::SeqCst);
        let name = format!("_tmp_{}", id);
        INTERNER.name_to_id.insert(name.clone(), id);
        INTERNER.id_to_name.insert(id, name);
        LabelId(id)
    }

    /// Return the label with one prime (`'`) appended.
    pub fn prime(&self) -> Self {
        Self::intern(&format!("{}'", self.name()))
    }

    /// Return the label with `n` primes (`'`) appended.
    pub fn primes(&self, n: usize) -> Self {
        Self::intern(&format!("{}{}", self.name(), "'".repeat(n)))
    }

    /// Remove a single trailing prime, if present; otherwise return the label unchanged.
    pub fn unprime(&self) -> Self {
        let name = self.name();
        if let Some(stripped) = name.strip_suffix('\'') {
            Self::intern(stripped)
        } else {
            *self
        }
    }

    /// Strip all trailing primes, returning the base (unprimed) label.
    pub fn base(&self) -> Self {
        Self::intern(self.name().trim_end_matches('\''))
    }
}

/// Intern a [`LabelId`] from a string expression.
#[macro_export]
macro_rules! label {
    ($name:expr) => {
        $crate::LabelId::intern($name)
    };
}

/// Mint a fresh, unique [`LabelId`].
#[macro_export]
macro_rules! fresh {
    () => {
        $crate::LabelId::fresh()
    };
}

#[cfg(test)]
mod tests;
