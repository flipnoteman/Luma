//! The device parameter set of the cost model (wave 5, COST-MODEL §1): every number a decision of the
//! model may read, with the value today's code implies as its default, so that a model on all
//! defaults reproduces today's estimates bit for bit.

use super::{CostModel, MemoryModel, TransferModel};

/// Ids of the fields the calibration file keeps beyond the legacy cost and memory numbers
/// (FORMAT 3, see [`DiskCache::load_fields`](super::DiskCache::load_fields)). Ids are never reused.
pub mod field {
    /// H2: host cost of one launch call, nanoseconds.
    pub const SUBMIT_NS: u16 = 1;
    /// H4: host cost of a flush, nanoseconds.
    pub const FLUSH_NS: u16 = 2;
    /// H5: the wait round trip beyond the work itself, nanoseconds.
    pub const SYNC_NS: u16 = 3;
    /// D8: device-side time between dependent kernels of one batch, nanoseconds.
    pub const GAP_NS: u16 = 4;
    /// D7b: invocations in flight that saturate DRAM.
    pub const MEM_PARALLELISM: u16 = 5;
    /// D7c: invocations that saturate the ALUs.
    pub const ALU_PARALLELISM: u16 = 6;
    /// H8: loading a built kernel from the disk index, nanoseconds (not measured until the index exists).
    pub const DISK_LOAD_NS: u16 = 7;
    /// Diagnostic, not a parameter: how long the last exit measurement ran (thread, sync, probes), nanoseconds.
    pub const LAST_EXIT_NS: u16 = 8;
    /// Diagnostic: the time the exit's jobs had left when that measurement started, nanoseconds. `LAST_EXIT_NS` never exceeds it.
    pub const LAST_EXIT_BUDGET_NS: u16 = 9;
    /// The fields the exit measurement fills, in the order it takes them (one per exit).
    pub const MEASURED_AT_EXIT: [u16; 6] = [SUBMIT_NS, FLUSH_NS, SYNC_NS, GAP_NS, MEM_PARALLELISM, ALU_PARALLELISM];
    /// The id of the field that counts the exits that contributed to field `id`: a field the exit measurement fills holds the mean of
    /// the medians of its exits, and is adopted once that count reaches [`SAMPLES_TO_ADOPT`].
    pub const fn count_of(id: u16) -> u16 {
        COUNT_BASE | id
    }
    /// Ids from here up count the exits of the field in their low bits (see [`count_of`]).
    pub const COUNT_BASE: u16 = 0x100;
    /// How many exits contribute to a measured field before a context adopts it: a probe that fits in an exit's budget is a median of
    /// a few dozen repetitions, and a few such medians are what a stored number rests on.
    pub const SAMPLES_TO_ADOPT: f64 = 3.0;
}

/// When a launch of a batch reaches the device (COST-MODEL §3.2, `S_i`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Release {
    /// At the launch call (the CPU backend, and a driver that starts work at once).
    AtRecord,
    /// When the batch is flushed (wgpu: nothing runs before `queue.submit`).
    AtFlush,
}

/// The numbers the cost model computes with. `Option` fields are the ones a device may not have, or
/// that nothing measured yet; `None` keeps the incumbent behaviour of the rules that read them.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct DeviceParams {
    /// H1: nanoseconds per thousand instructions of luma's host work.
    pub host_ns_per_kinstr: f64,
    /// H2: host cost of one launch call, nanoseconds. Default: `launch_us * 1e3`.
    pub submit_ns: f64,
    /// H4: host cost of a flush, nanoseconds.
    pub flush_ns: f64,
    /// H5: the wait round trip beyond the work itself, nanoseconds.
    pub sync_ns: f64,
    /// H6: host to device rate, GB/s.
    pub h2d_gbs: f64,
    /// H6: device to host rate, GB/s.
    pub d2h_gbs: f64,
    /// H6: cost of a small readback, nanoseconds; `None` until measured.
    pub readback_ns: Option<f64>,
    /// H8: loading a built kernel from the disk index, nanoseconds; `None` until the index exists.
    pub disk_load_ns: Option<f64>,
    /// D1: DRAM bandwidth, GB/s.
    pub dram_gbs: f64,
    /// D2: L2 bandwidth, GB/s; `None` keeps the rules that need it off.
    pub l2_gbs: Option<f64>,
    /// D2: L2 size, bytes.
    pub l2_bytes: Option<u64>,
    /// D3: workgroup-memory bandwidth, GB/s.
    pub shared_gbs: Option<f64>,
    /// D4: simple f32 operations per nanosecond.
    pub f32_ops_per_ns: f64,
    /// D4: cost of a `Df32` operation in f32 units.
    pub df32_factor: f64,
    /// D4: cost of an `f64` operation in f32 units.
    pub f64_factor: Option<f64>,
    /// D6: compute units. `None` where the backend cannot tell: the rules that read it stay off, and
    /// `Tuning::compute_units` keeps its fallback of 82.
    pub units: Option<u32>,
    /// D7a: resident threads per compute unit.
    pub resident_threads_per_unit: u32,
    /// D7b: invocations in flight that saturate DRAM; `None`: the model does not derate memory time.
    pub mem_parallelism: Option<f64>,
    /// D7c: invocations that saturate the ALUs; `None`: `2 * f32_ops_per_ns`, as `kernel_ns_on` has it.
    pub alu_parallelism: Option<f64>,
    /// D8: device time between dependent kernels of a batch, nanoseconds (on a [`Release::AtFlush`]
    /// backend also the gap between a flush and the device starting).
    pub gap_ns: f64,
    /// D9: nanoseconds per dependent load; cross-checks D7b.
    pub latency_ns: Option<f64>,
    /// When launches reach the device.
    pub release: Release,
    /// Which of the [`field`]s were measured (a bit per id) rather than defaulted.
    pub measured: u32,
}

impl DeviceParams {
    /// The default of H1: 1000 ns of `LAZY_ROUTE_EXTRA_NS` over about 20k instructions.
    pub const HOST_NS_PER_KINSTR: f64 = 50.0;
    /// The default of D7a.
    pub const RESIDENT_THREADS_PER_UNIT: u32 = 1536;

    /// Every parameter at its default for a device of `cost`'s numbers: what today's code implies.
    pub const fn from_cost(cost: &CostModel) -> DeviceParams {
        DeviceParams {
            host_ns_per_kinstr: Self::HOST_NS_PER_KINSTR,
            submit_ns: cost.launch_us * 1e3,
            flush_ns: 0.0,
            sync_ns: 0.0,
            h2d_gbs: 10.0,
            d2h_gbs: 5.0,
            readback_ns: None,
            disk_load_ns: None,
            dram_gbs: cost.bandwidth_gbs,
            l2_gbs: None,
            l2_bytes: None,
            shared_gbs: None,
            f32_ops_per_ns: cost.f32_ops_per_ns,
            df32_factor: cost.df32_factor,
            f64_factor: cost.f64_factor,
            units: None,
            resident_threads_per_unit: Self::RESIDENT_THREADS_PER_UNIT,
            mem_parallelism: None,
            alu_parallelism: None,
            gap_ns: 0.0,
            latency_ns: None,
            release: Release::AtRecord,
            measured: 0,
        }
    }

    /// [`DeviceParams::from_cost`] with the memory model's numbers.
    pub fn new(cost: &CostModel, memory: Option<&MemoryModel>) -> DeviceParams {
        let mut params = DeviceParams::from_cost(cost);
        if let Some(memory) = memory {
            params.l2_gbs = Some(memory.l2_gbs);
            params.l2_bytes = memory.l2_bytes;
            params.shared_gbs = memory.shared_gbs;
            params.latency_ns = Some(memory.latency_ns);
            if let Some(TransferModel { h2d_gbs, d2h_gbs, .. }) = memory.transfer {
                params.h2d_gbs = h2d_gbs;
                params.d2h_gbs = d2h_gbs;
            }
        }
        params
    }

    /// The numbers of [`CostModel::TEST`] with every other parameter at its default: for tests.
    pub const TEST: DeviceParams = DeviceParams::from_cost(&CostModel::TEST);

    /// The cost model these parameters carry.
    pub fn cost_model(&self) -> CostModel {
        CostModel::new(self.submit_ns / 1e3, self.dram_gbs, self.f32_ops_per_ns, self.df32_factor, self.f64_factor)
    }

    /// Bandwidth of data that stays on the chip, GB/s: workgroup memory where known, else DRAM's.
    pub fn onchip_gbs(&self) -> f64 {
        self.shared_gbs.unwrap_or(self.dram_gbs)
    }

    /// D7c with its default.
    pub fn alu_parallelism(&self) -> f64 {
        self.alu_parallelism.unwrap_or(2.0 * self.f32_ops_per_ns)
    }

    /// Whether `id` was measured.
    pub fn is_measured(&self, id: u16) -> bool {
        self.measured & (1 << id) != 0
    }

    /// The first of the [`field::MEASURED_AT_EXIT`] that is not measured yet.
    pub fn next_missing(&self) -> Option<u16> {
        field::MEASURED_AT_EXIT.into_iter().find(|&id| !self.is_measured(id))
    }

    /// Takes the stored `fields` (ids this version does not know are ignored; values that are not positive numbers are ignored). A
    /// field the exit measurement fills counts only once enough exits contributed to it (see [`field::count_of`]).
    pub fn adopt(&mut self, fields: &[(u16, f64)]) {
        let value_of = |id: u16| fields.iter().rev().find(|f| f.0 == id).map(|f| f.1).filter(|v| v.is_finite() && *v > 0.0);
        for id in [field::SUBMIT_NS, field::FLUSH_NS, field::SYNC_NS, field::GAP_NS, field::MEM_PARALLELISM, field::ALU_PARALLELISM, field::DISK_LOAD_NS] {
            let Some(value) = value_of(id) else { continue };
            if field::MEASURED_AT_EXIT.contains(&id) && value_of(field::count_of(id)).is_none_or(|n| n < field::SAMPLES_TO_ADOPT) {
                continue;
            }
            match id {
                field::SUBMIT_NS => self.submit_ns = value,
                field::FLUSH_NS => self.flush_ns = value,
                field::SYNC_NS => self.sync_ns = value,
                field::GAP_NS => self.gap_ns = value,
                field::MEM_PARALLELISM => self.mem_parallelism = Some(value),
                field::ALU_PARALLELISM => self.alu_parallelism = Some(value),
                _ => self.disk_load_ns = Some(value),
            }
            self.measured |= 1 << id;
        }
    }
}
