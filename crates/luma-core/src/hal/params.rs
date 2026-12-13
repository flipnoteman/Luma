//! The device parameter set of the cost model (wave 5, COST-MODEL §1): every number a decision of the
//! model may read, with the value today's code implies as its default, so that a model on all
//! defaults reproduces today's estimates bit for bit.

use super::{CostModel, MemoryModel, TransferModel, TuningProfile};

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
    /// H8: loading a built kernel from the disk index, nanoseconds: the median of the loads a process made (see `JitState::indexed`).
    pub const DISK_LOAD_NS: u16 = 7;
    /// H1: host nanoseconds per thousand instructions of luma's own host work, from the time of a probe of known instruction count.
    pub const HOST_NS_PER_KINSTR: u16 = 11;
    /// K8: host cost of capturing a graph that does not depend on its size, nanoseconds (the intercept of the capture time over launches).
    pub const CAPTURE_NS: u16 = 16;
    /// K8: host cost of capturing one launch into a graph, nanoseconds (the slope).
    pub const CAPTURE_LAUNCH_NS: u16 = 17;
    /// K8: what replaying a graph of launches saves per launch over recording them one by one, nanoseconds (the slope of the difference).
    pub const GRAPH_SAVED_LAUNCH_NS: u16 = 18;
    /// K8: what replaying a graph costs beyond its launches, nanoseconds (the intercept of the difference: the replay's own call).
    pub const GRAPH_REPLAY_NS: u16 = 19;
    /// The fields one probe of graph capture and replay fills at once; a device that does not capture graphs leaves them [`TRIED`].
    pub const GRAPH: [u16; 4] = [CAPTURE_NS, CAPTURE_LAUNCH_NS, GRAPH_SAVED_LAUNCH_NS, GRAPH_REPLAY_NS];
    /// D11: device time of an empty kernel, nanoseconds (the slope of dependent one-element launches less D8).
    pub const KERNEL_FLOOR_NS: u16 = 10;
    /// K10: what one launch timed on the device (as a trial of an override times its launches) adds to the wall of a launch, nanoseconds: the
    /// median over dependent one-element launches of the difference to the same launches untimed.
    pub const TIMED_LAUNCH_NS: u16 = 20;
    /// H9: what acquiring a kernel costs the call that asks for it, where the backend compiles on the calling thread (wgpu, Metal): the
    /// cost of a kernel whatever its size, nanoseconds (the intercept of the acquisition time over the instructions of the lowered program).
    pub const COMPILE_NS: u16 = 21;
    /// H9: the same, nanoseconds per instruction of the lowered program (the slope).
    pub const COMPILE_INSTR_NS: u16 = 22;
    /// The fields one probe of acquiring kernels fills at once; a device that compiles in the background leaves them [`TRIED`].
    pub const COMPILE: [u16; 2] = [COMPILE_NS, COMPILE_INSTR_NS];
    /// Retired ids, never reused: 5 and 6 were D7b and D7c, the invocation counts that saturate DRAM and the ALUs (swept by a probe; COST-MODEL
    /// revision 4 has no such knee: memory time is derated by Little's law from D1 and D9), 8 and 9 were diagnostics of the exit measurement,
    /// `0x100 | id` counted its samples.
    pub const RETIRED: [u16; 4] = [5, 6, 8, 9];
    /// The fields the calibration at open measures, in the order it takes them (COST-MODEL §2). [`DISK_LOAD_NS`] is measured by real loads.
    pub const MEASURED_AT_OPEN: [u16; 13] =
        [HOST_NS_PER_KINSTR, SUBMIT_NS, FLUSH_NS, SYNC_NS, GAP_NS, KERNEL_FLOOR_NS, CAPTURE_NS, CAPTURE_LAUNCH_NS, GRAPH_SAVED_LAUNCH_NS, GRAPH_REPLAY_NS, TIMED_LAUNCH_NS, COMPILE_NS, COMPILE_INSTR_NS];
    /// What a probe that was tried and gave no number leaves as the field's value: the field is not measured again (until a number replaces
    /// it), and is not adopted.
    pub const TRIED: f64 = -1.0;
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
    /// H2: host cost of one launch call, nanoseconds. Default: [`DeviceParams::default_submit_ns`].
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
    /// D8: device time between dependent kernels of a batch, nanoseconds (on a [`Release::AtFlush`]
    /// backend also the gap between a flush and the device starting).
    pub gap_ns: f64,
    /// D9: nanoseconds per dependent load. The model derates memory time with it where invocations keep too little in flight (Little's law:
    /// `dram_gbs * latency_ns / 4` invocations keep DRAM busy) and charges a walk of dependent cells a latency each; `None`: neither term.
    pub latency_ns: Option<f64>,
    /// D10: how many times slower a random read of a table beyond the L2 is than a streamed one (the memory model's `gather_factor`);
    /// `None` without a memory model: gathers are charged as streams.
    pub gather_factor: Option<f64>,
    /// D11: device time of an empty kernel, nanoseconds, which every kernel pays on top of its work. 0 until measured.
    pub kernel_floor_ns: f64,
    /// When launches reach the device.
    pub release: Release,
    /// K8: host cost of capturing a graph beyond its launches, nanoseconds. Default 0.
    pub capture_ns: f64,
    /// K8: host cost of capturing one launch, nanoseconds. Default: [`DeviceParams::DEFAULT_PAYING_REPLAYS`] times the saving, so that with
    /// every K8 parameter at its default a graph pays after the 8 replays the library asked for before it measured anything.
    pub capture_launch_ns: f64,
    /// K8: saving of one launch replayed in a graph over recorded one by one, nanoseconds. Default 1000 (replay.rs: "about a microsecond
    /// saved per launch").
    pub graph_saved_launch_ns: f64,
    /// K8: cost of one replay beyond its launches, nanoseconds. Default 0.
    pub graph_replay_ns: f64,
    /// K10: what one launch timed on the device adds to the wall of a launch, nanoseconds. Default 0 (nothing measured: a trial is not
    /// charged for its timings).
    pub timed_launch_ns: f64,
    /// H9: what acquiring a kernel costs the call that asks for it, whatever its size, nanoseconds; `None` where the backend compiles in the
    /// background (the call does not wait for it) or nothing measured it: the rules that price acquisition stay off.
    pub compile_ns: Option<f64>,
    /// H9: what acquiring a kernel costs per instruction of its lowered program, nanoseconds (see `compile_ns`).
    pub compile_instr_ns: Option<f64>,
    /// Which of the [`field`]s were measured (a bit per id) rather than defaulted.
    pub measured: u32,
}

impl DeviceParams {
    /// The default of H1 (what a device that did not measure it has): 50 ns per thousand instructions, a core at 20 instructions a nanosecond.
    pub const HOST_NS_PER_KINSTR: f64 = 50.0;
    /// The default of D7a.
    pub const RESIDENT_THREADS_PER_UNIT: u32 = 1536;
    /// The default of `graph_saved_launch_ns`.
    pub const DEFAULT_GRAPH_SAVED_LAUNCH_NS: f64 = 1000.0;
    /// Replays that paid for capturing a graph before the cost model priced it (`jit::PAYING_REPLAYS` was 8): the default capture cost
    /// is that many replays' saving.
    pub const DEFAULT_PAYING_REPLAYS: f64 = 8.0;

    /// The H2 default of a tuning profile, nanoseconds: the launch cost its fixed numbers had (2.9 us on NVIDIA, 32 us on the software
    /// device, 2 us elsewhere), used where the device's submit cost was not measured (calibration off, or no probe result).
    pub const fn default_submit_ns(profile: TuningProfile) -> f64 {
        match profile {
            TuningProfile::Nvidia => 2900.0,
            TuningProfile::Cpu => 32_000.0,
            _ => 2000.0,
        }
    }

    /// Every parameter at its default for a device of `cost`'s numbers whose launch call costs the host `submit_ns`.
    pub const fn from_cost(cost: &CostModel, submit_ns: f64) -> DeviceParams {
        DeviceParams {
            host_ns_per_kinstr: Self::HOST_NS_PER_KINSTR,
            submit_ns,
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
            gap_ns: 0.0,
            latency_ns: None,
            gather_factor: None,
            kernel_floor_ns: 0.0,
            release: Release::AtRecord,
            capture_ns: 0.0,
            capture_launch_ns: Self::DEFAULT_PAYING_REPLAYS * Self::DEFAULT_GRAPH_SAVED_LAUNCH_NS,
            graph_saved_launch_ns: Self::DEFAULT_GRAPH_SAVED_LAUNCH_NS,
            graph_replay_ns: 0.0,
            timed_launch_ns: 0.0,
            compile_ns: None,
            compile_instr_ns: None,
            measured: 0,
        }
    }

    /// [`DeviceParams::from_cost`] with the memory model's numbers.
    pub fn new(cost: &CostModel, memory: Option<&MemoryModel>, submit_ns: f64) -> DeviceParams {
        let mut params = DeviceParams::from_cost(cost, submit_ns);
        if let Some(memory) = memory {
            params.l2_gbs = Some(memory.l2_gbs);
            params.l2_bytes = memory.l2_bytes;
            params.shared_gbs = memory.shared_gbs;
            params.latency_ns = Some(memory.latency_ns);
            params.gather_factor = Some(memory.gather_factor);
            if let Some(TransferModel { h2d_gbs, d2h_gbs, .. }) = memory.transfer {
                params.h2d_gbs = h2d_gbs;
                params.d2h_gbs = d2h_gbs;
            }
        }
        params
    }

    /// The numbers of [`CostModel::TEST`] with every other parameter at its default (a launch call of 2.9 us): for tests.
    pub const TEST: DeviceParams = DeviceParams::from_cost(&CostModel::TEST, 2900.0);

    /// These parameters with `change` applied.
    pub fn with(mut self, change: impl FnOnce(&mut DeviceParams)) -> DeviceParams {
        change(&mut self);
        self
    }

    /// The cost model these parameters carry.
    pub fn cost_model(&self) -> CostModel {
        CostModel::new(self.dram_gbs, self.f32_ops_per_ns, self.df32_factor, self.f64_factor)
    }

    /// What acquiring a kernel of `instructions` lowered instructions costs the call that asks for it (H9), nanoseconds; `None` where
    /// nothing measured it.
    pub fn acquire_ns(&self, instructions: u64) -> Option<f64> {
        Some(self.compile_ns? + self.compile_instr_ns? * instructions as f64)
    }

    /// What one launch costs in a stream of launches of kernels that do nothing, nanoseconds: the recurrence's steady state
    /// (COST-MODEL §3.2). The host records a launch every `submit_ns`; the device finishes one every `gap_ns` plus the empty kernel's
    /// time; the slower of the two paces the stream. It is the per-launch term of a kernel's estimate (`kernel_ns`) and of the rules that
    /// weigh launches against traffic.
    pub fn launch_ns(&self) -> f64 {
        self.submit_ns.max(self.gap_ns + self.kernel_floor_ns)
    }

    /// Bandwidth of data that stays on the chip, GB/s: workgroup memory where known, else DRAM's.
    pub fn onchip_gbs(&self) -> f64 {
        self.shared_gbs.unwrap_or(self.dram_gbs)
    }

    /// Whether `id` was measured.
    pub fn is_measured(&self, id: u16) -> bool {
        self.measured & (1 << id) != 0
    }

    /// Host nanoseconds to capture a graph of `launches` launches.
    pub fn capture_cost_ns(&self, launches: usize) -> f64 {
        self.capture_ns + self.capture_launch_ns * launches as f64
    }

    /// What replaying a graph of `launches` launches saves over recording them one by one, nanoseconds (not positive where the
    /// replay's own cost is more than the launches save).
    pub fn replay_saving_ns(&self, launches: usize) -> f64 {
        self.graph_saved_launch_ns * launches as f64 - self.graph_replay_ns
    }

    /// The launches a loop of unknown length makes one by one before it captures a graph of `launches` launches: as many as capturing costs
    /// (a launch recorded one by one costs `submit_ns`). A loop that stops sooner never gets a capture back, and one that goes on has
    /// spent no more than the capture would have cost (the rent-or-buy rule: at most twice the best choice either way). `capture_scale`
    /// is how many times more the captures of the context cost than [`DeviceParams::capture_cost_ns`] said (see `jit::replay::CaptureSeen`; 1
    /// where none was seen): the probes capture the same launch again and again with every cache warm, a loop captures once between its
    /// own work.
    pub fn warm_launches(&self, launches: usize, capture_scale: f64) -> usize {
        (self.capture_cost_ns(launches) * capture_scale / self.submit_ns.max(1.0)).ceil() as usize
    }

    /// Whether a one-shot loop captures a unit of `launches` launches now, having made `made` launches one by one and with `replays` of
    /// the unit to go: the replays pay ([`DeviceParams::paying_replays`]) and the loop has made as many launches as the capture costs
    /// ([`DeviceParams::warm_launches`]).
    pub fn loop_unit_pays(&self, launches: usize, replays: usize, made: usize, capture_scale: f64) -> bool {
        self.paying_replays(launches, capture_scale).is_some_and(|need| replays >= need) && made >= self.warm_launches(launches, capture_scale)
    }

    /// The replays after which capturing a graph of `launches` launches has paid for itself: `ceil(capture / saving)`, the capture cost
    /// `capture_scale` times what the probes measured (see [`DeviceParams::warm_launches`]). `None` where a replay saves nothing, so that no
    /// number of them pays.
    pub fn paying_replays(&self, launches: usize, capture_scale: f64) -> Option<usize> {
        let saving = self.replay_saving_ns(launches);
        (saving > 0.0).then(|| (self.capture_cost_ns(launches) * capture_scale / saving).ceil().max(1.0) as usize)
    }

    /// Takes the stored `fields` (ids this version does not know are ignored; values that are not positive numbers are ignored).
    pub fn adopt(&mut self, fields: &[(u16, f64)]) {
        let value_of = |id: u16| fields.iter().rev().find(|f| f.0 == id).map(|f| f.1).filter(|v| v.is_finite() && *v > 0.0);
        for id in [field::HOST_NS_PER_KINSTR, field::SUBMIT_NS, field::FLUSH_NS, field::SYNC_NS, field::GAP_NS, field::KERNEL_FLOOR_NS, field::DISK_LOAD_NS, field::TIMED_LAUNCH_NS]
            .into_iter()
            .chain(field::GRAPH)
            .chain(field::COMPILE)
        {
            let Some(value) = value_of(id) else { continue };
            match id {
                field::HOST_NS_PER_KINSTR => self.host_ns_per_kinstr = value,
                field::SUBMIT_NS => self.submit_ns = value,
                field::FLUSH_NS => self.flush_ns = value,
                field::SYNC_NS => self.sync_ns = value,
                field::GAP_NS => self.gap_ns = value,
                field::CAPTURE_NS => self.capture_ns = value,
                field::CAPTURE_LAUNCH_NS => self.capture_launch_ns = value,
                field::GRAPH_SAVED_LAUNCH_NS => self.graph_saved_launch_ns = value,
                field::GRAPH_REPLAY_NS => self.graph_replay_ns = value,
                field::KERNEL_FLOOR_NS => self.kernel_floor_ns = value,
                field::TIMED_LAUNCH_NS => self.timed_launch_ns = value,
                field::COMPILE_NS => self.compile_ns = Some(value),
                field::COMPILE_INSTR_NS => self.compile_instr_ns = Some(value),
                _ => self.disk_load_ns = Some(value),
            }
            self.measured |= 1 << id;
        }
    }
}
