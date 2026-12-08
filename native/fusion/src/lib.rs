//! Inferd's admission code runs in-process beside nanoattention's single GPU executor.
mod queue;
use queue::Admission;
use tokio::sync::OwnedSemaphorePermit;

#[unsafe(no_mangle)]
pub extern "C" fn nano_admission_new(waiting: usize) -> *mut Admission {
    Box::into_raw(Box::new(Admission::new(1, waiting)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nano_admission_take(gate: &Admission) -> *mut OwnedSemaphorePermit {
    gate.try_admit()
        .ok()
        .map_or(std::ptr::null_mut(), |p| Box::into_raw(Box::new(p)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nano_admission_release(permit: *mut OwnedSemaphorePermit) {
    if !permit.is_null() {
        drop(unsafe { Box::from_raw(permit) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nano_admission_free(gate: *mut Admission) {
    if !gate.is_null() {
        drop(unsafe { Box::from_raw(gate) });
    }
}

/// Apply inferd ADR 0023's pre-load fit check with its 1 GiB headroom.
/// Metal reports a recommended per-device working set and current allocations.
/// The estimate is measured from the previous incremental private sequence.
#[unsafe(no_mangle)]
pub extern "C" fn nano_slot_fits(recommended: u64, allocated: u64, estimate: u64) -> bool {
    recommended == 0 || recommended.saturating_sub(allocated) >= estimate.saturating_add(1 << 30)
}

/// Charge each live prefix snapshot in 64 MiB units. Dropping a failed
/// partial reservation returns every permit to inferd's admission pool.
#[unsafe(no_mangle)]
pub extern "C" fn nano_snapshot_reserve(
    gate: &Admission,
    bytes: usize,
) -> *mut OwnedSemaphorePermit {
    let units = bytes.div_ceil(64 << 20).max(1);
    nano_admission_weighted(gate, units)
}

/// Reserve units priced by the caller. Every constituent permit has the same lifetime.
#[unsafe(no_mangle)]
pub extern "C" fn nano_admission_weighted(
    gate: &Admission,
    units: usize,
) -> *mut OwnedSemaphorePermit {
    if units == 0 || units > gate.capacity() {
        return std::ptr::null_mut();
    }
    let Ok(mut first) = gate.try_admit() else {
        return std::ptr::null_mut();
    };
    for _ in 1..units {
        let Ok(next) = gate.try_admit() else {
            return std::ptr::null_mut();
        };
        first.merge(next);
    }
    Box::into_raw(Box::new(first))
}

#[cfg(test)]
mod resource_tests {
    use super::*;
    #[test]
    fn a_failed_multiblock_request_returns_its_partial_permits() {
        let gate = Admission::new(1, 2);
        let first = nano_snapshot_reserve(&gate, 128 << 20);
        assert!(!first.is_null());
        assert!(nano_snapshot_reserve(&gate, 128 << 20).is_null());
        assert_eq!(gate.available_permits(), 1);
        unsafe { nano_admission_release(first) };
        assert_eq!(gate.available_permits(), 3);
    }
}
