// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Instrumentation for the L1 RSS attribution experiment.

use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;

const LIMITS: [usize; 10] = [
    256,
    1024,
    2048,
    4096,
    8192,
    16384,
    65536,
    262144,
    1048576,
    usize::MAX,
];

#[derive(Debug, Default)]
struct Gauge {
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl Gauge {
    fn add(&self, value: usize) {
        let live = self.live.fetch_add(value, Relaxed) + value;
        self.peak.fetch_max(live, Relaxed);
    }

    fn remove(&self, value: usize) {
        self.live.fetch_sub(value, Relaxed);
    }
}

#[derive(Default)]
struct Bucket {
    calls: AtomicUsize,
    rows: AtomicUsize,
    max_rows: AtomicUsize,
    reserved: AtomicUsize,
    max_reserved: AtomicUsize,
    final_bytes: AtomicUsize,
    max_distinct: AtomicUsize,
    grew: AtomicUsize,
}

#[derive(Default)]
struct Worker {
    name: OnceLock<String>,
    reserved: Gauge,
    maps: Gauge,
    buckets: [Bucket; LIMITS.len()],
}

static ALL_BYTES: Gauge = Gauge {
    live: AtomicUsize::new(0),
    peak: AtomicUsize::new(0),
};
static ALL_MAPS: Gauge = Gauge {
    live: AtomicUsize::new(0),
    peak: AtomicUsize::new(0),
};
static WORKERS: OnceLock<[Worker; 256]> = OnceLock::new();
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static SLOT: &'static Worker = {
        let index = NEXT_SLOT.fetch_add(1, Relaxed);
        let slot = &WORKERS.get_or_init(|| std::array::from_fn(|_| Worker::default()))[index];
        let current = std::thread::current();
        slot.name.set(format!("{}@{index}", current.name().unwrap_or("unnamed"))).unwrap();
        slot
    };
}

pub(super) fn legacy() -> bool {
    static LEGACY: OnceLock<bool> = OnceLock::new();
    *LEGACY.get_or_init(|| std::env::var_os("VORTEX_RSS_CENSUS_LEGACY").is_some())
}

pub(super) struct Reservation {
    worker: &'static Worker,
    bucket: usize,
    bytes: usize,
}

impl std::fmt::Debug for Reservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Reservation").field(&self.bytes).finish()
    }
}

impl Reservation {
    pub(super) fn new(valid: usize, bytes: usize) -> Self {
        let worker = SLOT.with(|worker| *worker);
        let bucket = LIMITS.partition_point(|&limit| limit < valid);
        let row = &worker.buckets[bucket];
        row.calls.fetch_add(1, Relaxed);
        row.rows.fetch_add(valid, Relaxed);
        row.max_rows.fetch_max(valid, Relaxed);
        row.reserved.fetch_add(bytes, Relaxed);
        row.max_reserved.fetch_max(bytes, Relaxed);
        Self::track(worker, bucket, bytes)
    }

    fn track(worker: &'static Worker, bucket: usize, bytes: usize) -> Self {
        ALL_BYTES.add(bytes);
        ALL_MAPS.add(1);
        worker.reserved.add(bytes);
        worker.maps.add(1);
        Self {
            worker,
            bucket,
            bytes,
        }
    }

    pub(super) fn finish(&mut self, distinct: usize, final_bytes: usize) {
        let row = &self.worker.buckets[self.bucket];
        row.final_bytes.fetch_add(final_bytes, Relaxed);
        row.max_distinct.fetch_max(distinct, Relaxed);
        if final_bytes > self.bytes {
            row.grew.fetch_add(1, Relaxed);
            let growth = final_bytes - self.bytes;
            self.bytes = final_bytes;
            ALL_BYTES.add(growth);
            self.worker.reserved.add(growth);
        }
    }
}

impl Clone for Reservation {
    fn clone(&self) -> Self {
        Self::track(self.worker, self.bucket, self.bytes)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.worker.reserved.remove(self.bytes);
        self.worker.maps.remove(1);
        ALL_BYTES.remove(self.bytes);
        ALL_MAPS.remove(1);
    }
}

/// Emit the test-only integer reservation census after the workload drains.
pub fn report_integer_reservation_census() {
    let Some(workers) = WORKERS.get() else {
        panic!("no integer hash maps observed");
    };
    eprintln!(
        "INT_RESERVE_TOTAL legacy={} bytes_peak={} maps_peak={} bytes_live={} maps_live={}",
        legacy(),
        ALL_BYTES.peak.load(Relaxed),
        ALL_MAPS.peak.load(Relaxed),
        ALL_BYTES.live.load(Relaxed),
        ALL_MAPS.live.load(Relaxed)
    );
    for worker in workers {
        let Some(name) = worker.name.get() else {
            continue;
        };
        eprintln!(
            "INT_RESERVE_WORKER name={name:?} bytes_peak={} maps_peak={} bytes_live={}",
            worker.reserved.peak.load(Relaxed),
            worker.maps.peak.load(Relaxed),
            worker.reserved.live.load(Relaxed)
        );
        for (limit, row) in LIMITS.into_iter().zip(&worker.buckets) {
            let calls = row.calls.load(Relaxed);
            if calls != 0 {
                eprintln!(
                    "INT_RESERVE_BUCKET name={name:?} valid_limit={limit} calls={calls} rows={} max_rows={} allocated={} max_allocated={} final_bytes={} max_distinct={} grew={}",
                    row.rows.load(Relaxed),
                    row.max_rows.load(Relaxed),
                    row.reserved.load(Relaxed),
                    row.max_reserved.load(Relaxed),
                    row.final_bytes.load(Relaxed),
                    row.max_distinct.load(Relaxed),
                    row.grew.load(Relaxed)
                );
            }
        }
    }
}
