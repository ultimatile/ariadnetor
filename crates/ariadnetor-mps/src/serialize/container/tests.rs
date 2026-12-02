use std::fs;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard};

use ariadnetor_tensor::{DenseLayout, DenseStorage, DenseTensorData, MemoryOrder, Tensor};

use super::{MAX_TEMP_ATTEMPTS, MpsIoError, TEMP_COUNTER, load_mps_from_path, save_mps_to_path};
use crate::{Mps, TensorChain};

/// Held by every unit test that saves to a path, so no save consumes
/// counter values a retry test has planted names for.
static COUNTER_LOCK: Mutex<()> = Mutex::new(());

/// Take [`COUNTER_LOCK`] for the rest of the calling test.
pub(in crate::serialize) fn lock_temp_counter() -> MutexGuard<'static, ()> {
    COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const FILE_NAME: &str = "state.mps";

fn tiny_mps() -> Mps<DenseStorage<f64>, DenseLayout> {
    Mps::from_sites(vec![Tensor::from_data(DenseTensorData::from_raw_parts(
        vec![0.6, 0.8],
        vec![1, 2, 1],
        MemoryOrder::ColumnMajor,
    ))])
}

/// A fresh, empty directory unique to this process and `label`.
fn scratch_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ariadnetor_mps_{label}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Occupy the temp names `save_mps_to_path` derives from counter values
/// in `counters`.
fn plant_temp_names(dir: &Path, counters: Range<u64>) {
    for k in counters {
        let name = format!("{FILE_NAME}.tmp.{}.{k}", std::process::id());
        fs::write(dir.join(name), b"").expect("plant temp name");
    }
}

#[test]
fn save_to_path_retries_past_taken_temp_names() {
    let _guard = lock_temp_counter();
    let dir = scratch_dir("temp_name_collision");
    let next = TEMP_COUNTER.load(Ordering::Relaxed);
    plant_temp_names(&dir, next..next + 4);

    let path = dir.join(FILE_NAME);
    save_mps_to_path(&tiny_mps(), &path).expect("a free temp name follows the taken ones");

    let loaded: Mps<DenseStorage<f64>, DenseLayout> =
        load_mps_from_path(&path).expect("load the saved state");
    assert_eq!(loaded.site(0).data_slice(), tiny_mps().site(0).data_slice());
    fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn save_to_path_gives_up_after_bounded_temp_name_collisions() {
    let _guard = lock_temp_counter();
    let dir = scratch_dir("temp_name_exhaustion");
    let next = TEMP_COUNTER.load(Ordering::Relaxed);
    plant_temp_names(&dir, next..next + u64::from(MAX_TEMP_ATTEMPTS) + 32);

    let path = dir.join(FILE_NAME);
    let err = save_mps_to_path(&tiny_mps(), &path)
        .expect_err("every temp name in the destination directory is taken");
    assert!(
        matches!(&err, MpsIoError::Io(e) if e.kind() == io::ErrorKind::AlreadyExists),
        "got {err:?}"
    );
    assert!(
        !path.exists(),
        "a failed save must not create the destination"
    );
    fs::remove_dir_all(&dir).expect("remove scratch dir");
}

#[test]
fn save_to_path_does_not_retry_other_open_errors() {
    let _guard = lock_temp_counter();
    let dir = scratch_dir("temp_name_missing_dir");
    let path = dir.join("missing").join(FILE_NAME);

    let before = TEMP_COUNTER.load(Ordering::Relaxed);
    let err =
        save_mps_to_path(&tiny_mps(), &path).expect_err("the destination directory does not exist");
    let consumed = TEMP_COUNTER.load(Ordering::Relaxed) - before;

    assert!(
        matches!(&err, MpsIoError::Io(e) if e.kind() == io::ErrorKind::NotFound),
        "got {err:?}"
    );
    // The retry budget is for taken names only: a missing directory
    // fails without spending it.
    assert!(
        consumed < u64::from(MAX_TEMP_ATTEMPTS),
        "{consumed} temp names tried for a non-collision error"
    );
    fs::remove_dir_all(&dir).expect("remove scratch dir");
}
