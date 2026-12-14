//! Device personas: the facts a planning decision reads about a device, frozen, for the plan-only
//! [`NullBackend`](super::null::NullBackend) (COST-MODEL §5.2-5.3).
//!
//! A persona carries what the backend of that device reports (its [`DeviceInfo`], its matrix-product
//! tiles, its capability flags) and what a context measured when it calibrated (the [`CostModel`] and
//! [`MemoryModel`]). The numbers are the ones stored by the calibration of the devices we own: the
//! calibration files of the RTX 3090 (desktop) and the RTX 3080 Laptop, the numbers the backends
//! report at open, and the profile fallbacks. Nothing here is measured at run time.

use super::*;

/// A device whose planning decisions the null backend reproduces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Persona {
    /// What the CPU backend of the development machine reports with calibration off: the fixed numbers of its tuning profile and
    /// no memory model. Must give the decisions of a build before the persona existed, run on the CPU backend with
    /// `LUMA_CALIBRATE=0` and 16 worker threads.
    Defaults,
    /// RTX 3090 through CUDA.
    Rtx3090Cuda,
    /// RTX 3090 through wgpu (Vulkan).
    Rtx3090Wgpu,
    /// RTX 3080 Laptop through CUDA.
    Rtx3080lCuda,
    /// RTX 3080 Laptop through wgpu (Vulkan).
    Rtx3080lWgpu,
    /// The CPU backend on one worker thread, calibrated.
    Cpu1t,
    /// The CPU backend on 16 worker threads, calibrated.
    Cpu16t,
    /// A GPU of the generic tuning profile through wgpu (the profile's fixed numbers, measured on an AMD Raphael iGPU).
    GenericWgpu,
    /// An Apple M5 Pro (20 GPU cores, 24 GiB of unified memory) through Metal, as the Metal backend reports it and a calibration on it measured.
    AppleM5ProMetal,
}

impl Persona {
    /// Every persona, in the order the snapshots list them.
    pub const ALL: [Persona; 9] = [
        Persona::Defaults,
        Persona::Rtx3090Cuda,
        Persona::Rtx3090Wgpu,
        Persona::Rtx3080lCuda,
        Persona::Rtx3080lWgpu,
        Persona::Cpu1t,
        Persona::Cpu16t,
        Persona::GenericWgpu,
        Persona::AppleM5ProMetal,
    ];

    /// The name snapshots and `--persona` use.
    pub const fn name(self) -> &'static str {
        match self {
            Persona::Defaults => "defaults",
            Persona::Rtx3090Cuda => "rtx3090-cuda",
            Persona::Rtx3090Wgpu => "rtx3090-wgpu",
            Persona::Rtx3080lCuda => "rtx3080l-cuda",
            Persona::Rtx3080lWgpu => "rtx3080l-wgpu",
            Persona::Cpu1t => "cpu-1t",
            Persona::Cpu16t => "cpu-16t",
            Persona::GenericWgpu => "generic-wgpu",
            Persona::AppleM5ProMetal => "apple-m5pro-metal",
        }
    }

    /// The persona named `name` (see [`Persona::name`]).
    pub fn parse(name: &str) -> Option<Persona> {
        Persona::ALL.into_iter().find(|persona| persona.name() == name.trim())
    }

    /// The backend this persona plays.
    pub const fn backend(self) -> BackendKind {
        match self {
            Persona::Defaults | Persona::Cpu1t | Persona::Cpu16t => BackendKind::Cpu,
            Persona::Rtx3090Cuda | Persona::Rtx3080lCuda => BackendKind::Cuda,
            Persona::Rtx3090Wgpu | Persona::Rtx3080lWgpu | Persona::GenericWgpu => BackendKind::Wgpu,
            Persona::AppleM5ProMetal => BackendKind::Metal,
        }
    }

    /// Everything the null backend of this persona answers.
    pub fn spec(self) -> NullSpec {
        let mut spec = self.base_spec();
        // The K8 probe's means over two jobs on each machine (examples of PLAN 5b-6): CUDA on the RTX 3090 and the RTX 3080 Laptop GPU,
        // and the CPU backend on the 3090's host.
        spec.graph_costs = match self {
            Persona::Cpu1t | Persona::Cpu16t => Some([1.0, 126.0, 17.0, 157.0]),
            Persona::Rtx3090Cuda => Some([1806.0, 734.0, 649.0, 397.0]),
            Persona::Rtx3080lCuda => Some([2378.0, 977.0, 693.0, 572.0]),
            // Medians of seven calibrations on a machine other jobs were using: capture and per-launch cost are measured, the saving
            // and the replay cost sat at the probe's floor of 1 ns.
            Persona::AppleM5ProMetal => Some([101.14, 34.23, 1.0, 1.0]),
            Persona::Defaults | Persona::Rtx3090Wgpu | Persona::Rtx3080lWgpu | Persona::GenericWgpu => None,
        };
        // The launch terms (H2, D8, D11) of the C1 experiment on each device (`replay-data/params-*.json` of the wave-5 spec: the host cost of a
        // launch call, the device-side gap between dependent launches, and the empty kernel's time, which is the slope of dependent
        // tiny launches less the gap), and, for the CPU backend, the fields its calibration file stores. `None`: the profile's default.
        spec.launch_costs = match self {
            Persona::Cpu1t | Persona::Cpu16t => Some([312.94, 1.0, 242.0]),
            Persona::Rtx3090Cuda => Some([1348.5, 0.0, 1830.0]),
            Persona::Rtx3090Wgpu => Some([785.9, 0.0, 1862.2]),
            Persona::Rtx3080lCuda => Some([1474.0, 0.0, 1659.0]),
            Persona::Rtx3080lWgpu => Some([2334.0, 1059.0, 2436.0]),
            // Submit cost: median of seven calibrations; the empty kernel is the least of the seven (a busy device only adds to it).
            Persona::AppleM5ProMetal => Some([281.25, 1.0, 179.58]),
            Persona::Defaults | Persona::GenericWgpu => None,
        };
        spec
    }

    fn base_spec(self) -> NullSpec {
        match self {
            Persona::Defaults => cpu_spec(self, 16, CostModel::CPU, None),
            Persona::Cpu16t => cpu_spec(self, 16, CPU_16T_COST, Some(CPU_16T_MEMORY)),
            Persona::Cpu1t => cpu_spec(self, 1, CPU_16T_COST, Some(CPU_16T_MEMORY)),
            Persona::Rtx3090Cuda => cuda_spec(self, "NVIDIA GeForce RTX 3090", 82, 25_282_543_616, 6 << 20, 21_312_569_344, RTX3090_CUDA_COST, Some(RTX3090_CUDA_MEMORY)),
            Persona::Rtx3080lCuda => cuda_spec(self, "NVIDIA GeForce RTX 3080 Laptop GPU", 48, 16_779_509_760, 4 << 20, 15_561_654_272, RTX3080L_CUDA_COST, Some(RTX3080L_CUDA_MEMORY)),
            Persona::Rtx3090Wgpu => wgpu_spec(self, "NVIDIA GeForce RTX 3090", TuningProfile::Nvidia, Some(82), 25_769_803_776, RTX3090_WGPU_COST, Some(RTX3090_WGPU_MEMORY)),
            Persona::Rtx3080lWgpu => wgpu_spec(self, "NVIDIA GeForce RTX 3080 Laptop GPU", TuningProfile::Nvidia, Some(48), 17_179_869_184, RTX3080L_WGPU_COST, Some(RTX3080L_WGPU_MEMORY)),
            Persona::GenericWgpu => wgpu_spec(self, "Generic wgpu GPU (AMD Raphael iGPU)", TuningProfile::Generic, Some(2), 16 << 30, CostModel::GENERIC, None),
            Persona::AppleM5ProMetal => metal_spec(self, APPLE_M5PRO_COST, Some(APPLE_M5PRO_MEMORY)),
        }
    }
}

/// What the null backend of a persona reports: the device, its capabilities, and the numbers a calibration measured.
#[derive(Clone, Debug)]
pub struct NullSpec {
    /// The persona.
    pub persona: Persona,
    /// What the device reports (see [`Backend::info`]).
    pub info: DeviceInfo,
    /// [`Backend::l2_cache_bytes`].
    pub l2_cache_bytes: Option<u64>,
    /// [`Backend::storage_offset_align`].
    pub storage_offset_align: u64,
    /// [`Backend::memory_now`]: constant.
    pub memory_now: Option<MemoryNow>,
    /// [`Backend::texture_caps`].
    pub texture_caps: Option<TextureCaps>,
    /// [`Backend::gemm_tiles`] of the units in the order of [`gemm_unit_index`].
    pub gemm_tiles: [&'static [(u32, u32)]; GEMM_UNITS],
    /// [`Backend::gemm_half`].
    pub gemm_half: bool,
    /// [`Backend::gemm_ragged`].
    pub gemm_ragged: bool,
    /// [`Backend::gemm_hooks`].
    pub gemm_hooks: bool,
    /// [`Backend::gemm_fma_hooks`].
    pub gemm_fma_hooks: bool,
    /// [`Backend::launches_on_record`].
    pub launches_on_record: bool,
    /// [`Backend::can_time_launches`].
    pub can_time_launches: bool,
    /// [`Backend::native_line_solve`].
    pub native_line_solve: bool,
    /// [`Backend::native_matmul`].
    pub native_matmul: Option<u32>,
    /// Whether [`Backend::compile_batched_matmul`] has a native kernel.
    pub native_batched_matmul: bool,
    /// [`Backend::pinned_staging`].
    pub pinned_staging: bool,
    /// [`Backend::transfers_free_stage_on_record`].
    pub transfers_free_stage_on_record: bool,
    /// [`Backend::ring_batch_bytes`].
    pub ring_batch_bytes: u64,
    /// Whether [`Backend::capture_graph`] captures.
    pub capture_graphs: bool,
    /// What the device measured of graphs (the K8 probe, in the order of `params::field::GRAPH`): capture, capture per launch, saving per
    /// launch and replay cost, nanoseconds. `None`: the defaults.
    pub graph_costs: Option<[f64; 4]>,
    /// What the device measured of a launch (the order of `params::field`: `SUBMIT_NS`, `GAP_NS`, `KERNEL_FLOOR_NS`), nanoseconds.
    /// `None`: the profile's default submit cost and no gap or floor.
    pub launch_costs: Option<[f64; 3]>,
    /// The device's cost model (stored calibration, or the profile's numbers).
    pub cost: CostModel,
    /// The device's memory model (stored calibration), if it has one.
    pub memory: Option<MemoryModel>,
}

impl NullSpec {
    /// The device parameters of the persona: the cost and memory models' numbers, and what it measured of launches and graphs.
    pub fn device_params(&self) -> DeviceParams {
        let mut params = DeviceParams::new(&self.cost, self.memory.as_ref(), DeviceParams::default_submit_ns(self.info.profile));
        if let Some([submit, gap, floor]) = self.launch_costs {
            params.submit_ns = submit;
            params.gap_ns = gap;
            params.kernel_floor_ns = floor;
        }
        if let Some([capture, per_launch, saved, replay]) = self.graph_costs {
            params.capture_ns = capture;
            params.capture_launch_ns = per_launch;
            params.graph_saved_launch_ns = saved;
            params.graph_replay_ns = replay;
        }
        params
    }
}

/// The matrix-product units a [`NullSpec`] lists tiles for.
pub const GEMM_UNITS: usize = 8;

/// The index of `unit` in [`NullSpec::gemm_tiles`].
pub fn gemm_unit_index(unit: GemmUnit) -> Option<usize> {
    Some(match unit {
        GemmUnit::Fma => 0,
        GemmUnit::Tf32 => 1,
        GemmUnit::F16 => 2,
        GemmUnit::Bf16 => 3,
        GemmUnit::CoopF16 => 4,
        GemmUnit::F16Operands => 5,
        GemmUnit::CoopF16Operands => 6,
        GemmUnit::Bf16Operands => 7,
    })
}

const NO_TILES: &[(u32, u32)] = &[];
const APPLE_F32_TILES: &[(u32, u32)] = &[(64, 64), (64, 32), (32, 64), (32, 32)];
const APPLE_HALF_TILES: &[(u32, u32)] = &[(64, 64), (64, 32), (32, 64)];
const TENSOR_TILES: &[(u32, u32)] = &[(128, 128), (128, 64), (64, 128), (64, 64)];
const SGEMM_TILES: &[(u32, u32)] = &[(128, 256), (64, 128), (128, 64), (64, 64), (64, 32), (32, 64), (32, 32)];
const COOP_TILES: &[(u32, u32)] = &[(128, 128), (64, 64)];

/// What `luma-cpu` reports for `threads` worker threads.
fn cpu_spec(persona: Persona, threads: u32, cost: CostModel, memory: Option<MemoryModel>) -> NullSpec {
    NullSpec {
        persona,
        info: DeviceInfo {
            backend: BackendKind::Cpu,
            name: format!("CPU (x86_64, {threads} threads)"),
            cpu: true,
            zero_copy: true,
            profile: TuningProfile::Cpu,
            features: Features::TIMESTAMP_QUERY | Features::SUBGROUP | Features::SHADER_F16 | Features::SHADER_F64,
            subgroup_size: Some((4, 4)),
            memory_bytes: None,
            ieee_f32_intrinsics: true,
            hardware_fma: Some(true),
            limits: DeviceLimits {
                max_buffer_bytes: (1u64 << 31) & !3,
                max_storage_buffers: 256,
                max_uniform_bytes: 65536,
                uniform_align: 16,
                max_dynamic_uniforms: u32::MAX,
                max_workgroups_per_dim: 65535,
                max_workgroup_size: [1024, 1024, 64],
                max_workgroup_invocations: 1024,
                max_workgroup_storage_bytes: 65536,
            },
            compute_units: Some(threads),
            threads_per_unit: None,
        },
        l2_cache_bytes: None,
        storage_offset_align: 16,
        memory_now: None,
        texture_caps: None,
        gemm_tiles: [NO_TILES; GEMM_UNITS],
        gemm_half: false,
        gemm_ragged: false,
        gemm_hooks: false,
        gemm_fma_hooks: false,
        launches_on_record: true,
        can_time_launches: true,
        native_line_solve: true,
        native_matmul: Some(threads),
        native_batched_matmul: true,
        pinned_staging: false,
        transfers_free_stage_on_record: false,
        ring_batch_bytes: 0,
        capture_graphs: true,
        graph_costs: None,
        launch_costs: None,
        cost,
        memory,
    }
}

/// What `luma-cuda` reports for a compute capability 8.6 device.
#[allow(clippy::too_many_arguments)]
fn cuda_spec(persona: Persona, name: &str, multiprocessors: u32, memory_bytes: u64, l2: u64, free_now: u64, cost: CostModel, memory: Option<MemoryModel>) -> NullSpec {
    NullSpec {
        persona,
        info: DeviceInfo {
            backend: BackendKind::Cuda,
            name: name.to_owned(),
            cpu: false,
            zero_copy: false,
            profile: TuningProfile::Nvidia,
            features: Features::TIMESTAMP_QUERY | Features::SUBGROUP | Features::SHADER_F16 | Features::SHADER_F64,
            subgroup_size: Some((32, 32)),
            memory_bytes: Some(memory_bytes),
            ieee_f32_intrinsics: true,
            hardware_fma: Some(true),
            limits: DeviceLimits {
                max_buffer_bytes: memory_bytes.max(1 << 30) & !3,
                max_storage_buffers: 256,
                max_uniform_bytes: 65536,
                uniform_align: 16,
                max_dynamic_uniforms: u32::MAX,
                max_workgroups_per_dim: 65535,
                max_workgroup_size: [1024, 1024, 64],
                max_workgroup_invocations: 1024,
                max_workgroup_storage_bytes: 49152,
            },
            compute_units: Some(multiprocessors),
            threads_per_unit: Some(1536),
        },
        l2_cache_bytes: Some(l2),
        storage_offset_align: 16,
        memory_now: Some(MemoryNow { free: free_now, total: memory_bytes }),
        texture_caps: Some(TextureCaps { max_dim: 32768, pitch_align: 32, aliases: true }),
        gemm_tiles: [SGEMM_TILES, TENSOR_TILES, TENSOR_TILES, TENSOR_TILES, NO_TILES, TENSOR_TILES, NO_TILES, TENSOR_TILES],
        gemm_half: true,
        gemm_ragged: true,
        gemm_hooks: true,
        gemm_fma_hooks: false,
        launches_on_record: true,
        can_time_launches: true,
        native_line_solve: false,
        native_matmul: None,
        native_batched_matmul: false,
        pinned_staging: true,
        transfers_free_stage_on_record: false,
        ring_batch_bytes: 0,
        capture_graphs: true,
        graph_costs: None,
        launch_costs: None,
        cost,
        memory,
    }
}

/// What `luma-wgpu` reports for a Vulkan device with cooperative matrices.
fn wgpu_spec(persona: Persona, name: &str, profile: TuningProfile, compute_units: Option<u32>, memory_bytes: u64, cost: CostModel, memory: Option<MemoryModel>) -> NullSpec {
    let coop = profile == TuningProfile::Nvidia;
    NullSpec {
        persona,
        info: DeviceInfo {
            backend: BackendKind::Wgpu,
            name: name.to_owned(),
            cpu: false,
            zero_copy: false,
            profile,
            features: Features::TIMESTAMP_QUERY | Features::SUBGROUP | Features::SHADER_F16 | Features::SHADER_F64 | if coop { Features::EXPERIMENTAL_COOPERATIVE_MATRIX } else { Features::NONE },
            subgroup_size: Some((32, 32)),
            memory_bytes: Some(memory_bytes),
            ieee_f32_intrinsics: false,
            hardware_fma: None,
            limits: DeviceLimits {
                max_buffer_bytes: 2_147_483_644,
                max_storage_buffers: 524_288,
                max_uniform_bytes: 65536,
                uniform_align: 64,
                max_dynamic_uniforms: 15,
                max_workgroups_per_dim: 65535,
                max_workgroup_size: [1024, 1024, 64],
                max_workgroup_invocations: 1024,
                max_workgroup_storage_bytes: 49152,
            },
            compute_units,
            threads_per_unit: None,
        },
        l2_cache_bytes: None,
        storage_offset_align: 32,
        memory_now: None,
        texture_caps: Some(TextureCaps { max_dim: 32768, pitch_align: 256, aliases: false }),
        gemm_tiles: [NO_TILES, NO_TILES, NO_TILES, NO_TILES, if coop { COOP_TILES } else { NO_TILES }, NO_TILES, if coop { COOP_TILES } else { NO_TILES }, NO_TILES],
        gemm_half: false,
        gemm_ragged: false,
        gemm_hooks: false,
        gemm_fma_hooks: false,
        launches_on_record: false,
        can_time_launches: true,
        native_line_solve: false,
        native_matmul: None,
        native_batched_matmul: false,
        pinned_staging: true,
        transfers_free_stage_on_record: true,
        ring_batch_bytes: 0,
        capture_graphs: false,
        graph_costs: None,
        launch_costs: None,
        cost,
        memory,
    }
}

/// What `luma-metal` reports for an Apple M5 Pro.
fn metal_spec(persona: Persona, cost: CostModel, memory: Option<MemoryModel>) -> NullSpec {
    const MEMORY_BYTES: u64 = 19_069_665_280;
    NullSpec {
        persona,
        info: DeviceInfo {
            backend: BackendKind::Metal,
            name: "Apple M5 Pro".to_owned(),
            cpu: false,
            zero_copy: true,
            profile: TuningProfile::Apple,
            features: Features::TIMESTAMP_QUERY | Features::SUBGROUP | Features::SHADER_F16,
            subgroup_size: Some((32, 32)),
            memory_bytes: Some(MEMORY_BYTES),
            ieee_f32_intrinsics: false,
            hardware_fma: Some(true),
            limits: DeviceLimits {
                max_buffer_bytes: 14_302_248_960,
                max_storage_buffers: 256,
                max_uniform_bytes: 65536,
                uniform_align: 16,
                max_dynamic_uniforms: u32::MAX,
                max_workgroups_per_dim: 65535,
                max_workgroup_size: [1024, 1024, 1024],
                max_workgroup_invocations: 1024,
                max_workgroup_storage_bytes: 32768,
            },
            compute_units: Some(20),
            threads_per_unit: Some(1024),
        },
        l2_cache_bytes: Some(16 << 20),
        storage_offset_align: 16,
        memory_now: Some(MemoryNow { free: MEMORY_BYTES, total: MEMORY_BYTES }),
        texture_caps: Some(TextureCaps { max_dim: 16384, pitch_align: 16, aliases: true }),
        gemm_tiles: [APPLE_F32_TILES, NO_TILES, APPLE_HALF_TILES, APPLE_HALF_TILES, NO_TILES, APPLE_HALF_TILES, NO_TILES, APPLE_HALF_TILES],
        gemm_half: true,
        gemm_ragged: true,
        gemm_hooks: false,
        gemm_fma_hooks: true,
        launches_on_record: false,
        can_time_launches: true,
        native_line_solve: false,
        native_matmul: None,
        native_batched_matmul: false,
        pinned_staging: false,
        transfers_free_stage_on_record: false,
        ring_batch_bytes: 0,
        capture_graphs: true,
        graph_costs: None,
        launch_costs: None,
        cost,
        memory,
    }
}

// The calibrations stored in the cache directories of the two machines (`cost-<device>.bin`, see `DiskCache::load_calibration`).

/// `cost-cuda-sm86-d9d6bd2ea9469ee6` (RTX 3090, CUDA).
const RTX3090_CUDA_COST: CostModel = CostModel::new(787.535626586085, 27736.308014207298, 22.45434937035841, Some(53.50729092670326));
const RTX3090_CUDA_MEMORY: MemoryModel = MemoryModel {
    l2_bytes: Some(6291456),
    l2_exact: true,
    l2_gbs: 1582.601947608881,
    shared_gbs: Some(8140.702813243426),
    strided_factor: [1.4005321434668205, 4.096810082470464, 4.107723732774504],
    gather_factor: 12.042577363888414,
    transpose_factor: 2.1617798550733167,
    latency_ns: 33.40719223022461,
    transfer: Some(TransferModel { h2d_gbs: 26.731487205633982, d2h_gbs: 26.271808005461935, overlap_derate: 0.02855151206143845 }),
};

/// `cost-vulkan-10de-2204-e0f487a49c786f95` (RTX 3090, wgpu).
const RTX3090_WGPU_COST: CostModel = CostModel::new(555.3691475671673, 8044.019185927822, 15.569324241056462, Some(22.858118902558935));
const RTX3090_WGPU_MEMORY: MemoryModel = MemoryModel {
    l2_bytes: None,
    l2_exact: false,
    l2_gbs: 1178.790959112247,
    shared_gbs: Some(4584.6720520408435),
    strided_factor: [1.2050299401197604, 3.0269574059428312, 3.0612646405302604],
    gather_factor: 8.077610816103642,
    transpose_factor: 2.830062139871201,
    latency_ns: 54.028656005859375,
    transfer: None,
};

/// `cost-cuda-sm86-018c61afcb01b1b8` (RTX 3080 Laptop, CUDA).
const RTX3080L_CUDA_COST: CostModel = CostModel::new(351.60313388428887, 12592.368573665184, 23.051780096576437, Some(52.36566523101821));
const RTX3080L_CUDA_MEMORY: MemoryModel = MemoryModel {
    l2_bytes: Some(4194304),
    l2_exact: true,
    l2_gbs: 1182.231678434939,
    shared_gbs: Some(4267.158225842187),
    strided_factor: [1.4728662918498479, 4.351051266063578, 4.404773101961448],
    gather_factor: 10.515455909705782,
    transpose_factor: 1.8188223917822117,
    latency_ns: 36.89684295654297,
    transfer: Some(TransferModel { h2d_gbs: 12.707918202871875, d2h_gbs: 13.16437245819932, overlap_derate: 0.03551649633488421 }),
};

/// `cost-vulkan-10de-249c-419c64ff6a5ca43a` (RTX 3080 Laptop, wgpu).
const RTX3080L_WGPU_COST: CostModel = CostModel::new(337.4689475917341, 9242.909151948557, 25.667876826268568, Some(35.9515534446508));
const RTX3080L_WGPU_MEMORY: MemoryModel = MemoryModel {
    l2_bytes: Some(8388608),
    l2_exact: false,
    l2_gbs: 1062.8592085635182,
    shared_gbs: Some(4403.674195349295),
    strided_factor: [1.4040342232926077, 4.408164210971557, 4.294657273994266],
    gather_factor: 9.8399487197157,
    transpose_factor: 2.1019997647475375,
    latency_ns: 40.496212005615234,
    transfer: None,
};

/// `cost-cpu-ec3b074e140316ad` (the development machine's CPU backend). The file is keyed by the host's instruction sets, not by the thread
/// count, so a process on one worker thread loads this calibration too: `cpu-1t` takes it as today's binary does.
const CPU_16T_COST: CostModel = CostModel::new(96.72903592194666, 98.6098204465656, 5.53012528846175, Some(2.442817164658853));
const CPU_16T_MEMORY: MemoryModel = MemoryModel {
    l2_bytes: None,
    l2_exact: false,
    l2_gbs: 63.135004747435715,
    shared_gbs: None,
    strided_factor: [1.423510889530307, 1.4900048106358785, 1.7428124726668417],
    gather_factor: 2.0885124201871776,
    transpose_factor: 1.8678572990466193,
    latency_ns: 63.05283737182618,
    transfer: None,
};


/// `cost-metal-a714bbf16bee5417` (Apple M5 Pro, Metal): the median of each number over seven calibrations in empty cache directories,
/// taken while other jobs shared the GPU (one of the seven read a third of the throughput and is outvoted).
const APPLE_M5PRO_COST: CostModel = CostModel::new(225.0692511856949, 1394.185028859904, 5.27973869877449, None);
const APPLE_M5PRO_MEMORY: MemoryModel = MemoryModel {
    l2_bytes: Some(16777216),
    l2_exact: true,
    l2_gbs: 359.37389779311786,
    shared_gbs: Some(1410.4545209764406),
    strided_factor: [1.4806388025775459, 4.677901409170102, 8.89823703972041],
    gather_factor: 7.920537952330405,
    transpose_factor: 1.2968599826305123,
    latency_ns: 50.03341316252497,
    transfer: None,
};
