use super::*;
use luma_core::hal::{BindingInfo, BindingKind};

/// A launch of a test: its `(buffer, writes)` arguments, a buffer given by a number, and the
/// buffer of its workgroup counts.
type Touches<'a> = (&'a [(u64, bool)], Option<u64>);

/// What each launch of `launches` must follow.
fn orders(launches: &[Touches<'_>]) -> Vec<Vec<usize>> {
    let mut hazards = Hazards::default();
    let mut after = Vec::new();
    launches
        .iter()
        .enumerate()
        .map(|(index, (args, counts))| {
            hazards.follow(index, args.iter().copied(), *counts, &mut after);
            after.clone()
        })
        .collect()
}

#[test]
fn an_edge_through_another_launch_is_dropped() {
    // 1 and 2 follow 0, 3 follows both.
    let preds = vec![vec![], vec![0], vec![0], vec![1, 2]];
    let mut seen = vec![0u32; 5];
    let mut stack = Vec::new();
    let mut after = vec![0, 1, 2];
    reduce(&preds, &mut after, &mut seen, 1, &mut stack);
    assert_eq!(after, vec![1, 2]);
    let mut after = vec![0, 3];
    reduce(&preds, &mut after, &mut seen, 2, &mut stack);
    assert_eq!(after, vec![3]);
    let mut after = vec![1, 2];
    reduce(&preds, &mut after, &mut seen, 3, &mut stack);
    assert_eq!(after, vec![1, 2]);
}

#[test]
fn launches_follow_the_buffers_they_share() {
    let (a, b, c, d) = (16, 32, 48, 64);
    let got = orders(&[
        (&[(a, false), (b, true)], None),               // 0: b = f(a)
        (&[(a, false), (c, true)], None),               // 1: reads a with 0, writes another buffer: independent
        (&[(b, false), (c, false), (d, true)], None),   // 2: reads what 0 and 1 wrote (RAW)
        (&[(a, true)], None),                           // 3: overwrites what 0 and 1 read (WAR)
        (&[(b, true), (b, false)], None),               // 4: writes what 0 wrote and 2 read (WAW, WAR); a repeat binding is one access
        (&[(a, false)], None),                          // 5: reads what 3 wrote (RAW) and nothing else
        (&[(d, false), (a, true)], Some(c)),            // 6: after the writer of d and of c, the readers of a since 3 (5), the writer of a (3)
    ]);
    assert_eq!(got, vec![vec![], vec![], vec![0, 1], vec![0, 1], vec![0, 2], vec![3], vec![1, 2, 3, 5]]);
}

#[test]
fn a_missing_driver_is_no_adapter() {
    // SAFETY: only looks for the libraries.
    let present = unsafe { sys::is_culib_present() };
    match open_backend() {
        Ok(_) => assert!(present),
        Err(error) => {
            if !present {
                assert!(matches!(error, BackendError::NoAdapter(_)), "{error:?}");
            }
        }
    }
}

fn open_backend() -> Result<CudaBackend, BackendError> {
    CudaBackend::new()
}

/// A device whose matrix product kernels exist, or `None` (the test is skipped).
fn gemm_backend() -> Option<(CudaBackend, GemmSpec)> {
    let backend = match open_backend() {
        Ok(backend) => backend,
        Err(error) => {
            println!("SKIPPED: no CUDA device ({error})");
            return None;
        }
    };
    let Some(&(rows, cols)) = backend.gemm_tiles(GemmUnit::Fma).first() else {
        println!("SKIPPED: the device has no native matrix product kernels");
        return None;
    };
    Some((backend, GemmSpec::new(rows, cols, false, false, GemmUnit::Fma)))
}

#[test]
fn a_cubin_is_stored_and_loaded_without_the_jit() {
    let Ok(backend) = open_backend() else {
        println!("SKIPPED: no CUDA device");
        return;
    };
    let shared = &backend.shared;
    if shared.kernels.dir().is_none() {
        println!("SKIPPED: the disk cache is off");
        return;
    }
    // A module nobody else builds: the kernel's name carries the process id.
    let stem = format!("cubin-test-{:016x}", cache::fnv1a(std::process::id().to_string().as_bytes()));
    let ptx = ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry kernel_a()\n{\nret;\n}\n".to_owned();
    let (_, first) = shared.cached_function(&stem, "kernel_a", || Ok((ptx, Duration::ZERO))).expect("the PTX compiles");
    assert!(first.nvvm.is_some(), "a fresh stem is built");
    // A lone build: a thread of its own stores the cubin.
    let start = Instant::now();
    while shared.kernels.load_blob(&stem, CUBIN_MAGIC).is_none() {
        assert!(start.elapsed() < Duration::from_secs(60), "the cubin of a lone build is never stored");
        std::thread::sleep(Duration::from_millis(2));
    }
    let (_, second) = shared.cached_function(&stem, "kernel_a", || panic!("the cubin is in the cache")).expect("the cubin loads");
    assert!(second.nvvm.is_none(), "the second load takes the cubin");
    // A stored image that is not a cubin is dropped and rebuilt.
    assert!(shared.kernels.store_blob(&stem, CUBIN_MAGIC, b"not a cubin"));
    let ptx = ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry kernel_a()\n{\nret;\n}\n".to_owned();
    let (_, fourth) = shared.cached_function(&stem, "kernel_a", || Ok((ptx, Duration::ZERO))).expect("a stale entry is rebuilt");
    assert!(fourth.nvvm.is_some());
    shared.kernels.remove_blob(&stem);
}

#[test]
fn a_kernel_built_cold_again_has_its_cubin_when_the_second_build_returns() {
    let Ok(backend) = open_backend() else {
        println!("SKIPPED: no CUDA device");
        return;
    };
    let shared = &backend.shared;
    if shared.kernels.dir().is_none() {
        println!("SKIPPED: the disk cache is off");
        return;
    }
    let stem = format!("cubin-test-again-{:016x}", cache::fnv1a(std::process::id().to_string().as_bytes()));
    let ptx = || ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry kernel_b()\n{\nret;\n}\n".to_owned();
    shared.kernels.remove_blob(&stem);
    shared.cached_function(&stem, "kernel_b", || Ok((ptx(), Duration::ZERO))).expect("the PTX compiles");
    // (A context that opens again and asks for a kernel no cubin of the disk cache serves yet: it recurs.)
    shared.cached_function(&stem, "kernel_b", || Ok((ptx(), Duration::ZERO))).expect("the PTX compiles again");
    assert!(shared.kernels.has_blob(&stem), "the second cold build made the cubin itself: the worker waits for a second of quiet");
    shared.kernels.remove_blob(&stem);
}

#[test]
fn an_index_record_round_trips_and_a_damaged_one_is_refused() {
    let record = IndexRecord {
        stem: "cubin-00ab".into(),
        workgroup: [64, 2, 1],
        shared_bytes: 128,
        param_abis: vec![CudaArgAbi::DevicePtr, CudaArgAbi::InlineUniform { size: 24 }, CudaArgAbi::UniformPtr, CudaArgAbi::Texture, CudaArgAbi::Unbound],
        array_lengths: vec![0, 2],
        strides: vec![4, 16],
    };
    let bytes = record.encode();
    assert_eq!(IndexRecord::decode(&bytes), Some(record));
    for cut in 0..bytes.len() {
        assert_eq!(IndexRecord::decode(&bytes[..cut]), None, "a record cut at {cut} is refused");
    }
    let mut other = IndexRecord::decode(&bytes).unwrap();
    other.stem = "../cubin-00ab".into();
    assert_eq!(IndexRecord::decode(&other.encode()), None, "a stem that names no kernel file is refused");
    let mut regenerated = bytes.clone();
    regenerated[0] ^= 1;
    assert_eq!(IndexRecord::decode(&regenerated), None, "a record of another revision of the code generator names a binary it made, not ours");
}

#[test]
fn a_kernel_is_loaded_by_its_record_and_a_stale_record_loads_nothing() {
    let Ok(backend) = open_backend() else {
        println!("SKIPPED: no CUDA device");
        return;
    };
    let shared = &backend.shared;
    if shared.kernels.dir().is_none() {
        println!("SKIPPED: the disk cache is off");
        return;
    }
    let stem = format!("cubin-test-idx-{:016x}", cache::fnv1a(std::process::id().to_string().as_bytes()));
    let record = IndexRecord { stem: stem.clone(), workgroup: [32, 1, 1], shared_bytes: 0, param_abis: vec![CudaArgAbi::DevicePtr], array_lengths: Vec::new(), strides: Vec::new() }.encode();
    assert!(backend.load_indexed(&record).is_none(), "no binary, no kernel");
    // A marker for a binary that no build is making is dropped.
    let marker = format!("kidx-test-{:016x}", cache::fnv1a(stem.as_bytes()));
    backend.index_store(&marker, b"payload".to_vec(), &record);
    assert!(!shared.kernels.has_blob(&marker) && !shared.markers.waiting(&stem), "no marker names a binary that is not there and never will be");
    // A marker for a binary that is being built waits for it.
    let ptx = format!(".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry {ENTRY}()\n{{\nret;\n}}\n");
    shared
        .cached_function(&stem, ENTRY, || {
            backend.index_store(&marker, b"payload".to_vec(), &record);
            assert!(!shared.kernels.has_blob(&marker) && shared.markers.waiting(&stem), "the marker waits for the binary");
            Ok((ptx, Duration::ZERO))
        })
        .expect("the PTX compiles");
    let start = Instant::now();
    while !(backend.has_binary(&stem) && shared.kernels.has_blob(&marker)) {
        assert!(start.elapsed() < Duration::from_secs(60), "the cubin of a lone build is never stored, or its marker is not written");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(shared.kernels.load_blob(&marker, luma_core::hal::kidx::KERNEL_INDEX_MAGIC).as_deref(), Some(&b"payload"[..]));
    shared.kernels.remove_blob(&marker);
    // With the binary kept, a marker is written at once.
    backend.index_store(&marker, b"payload".to_vec(), &record);
    assert!(shared.kernels.has_blob(&marker));
    shared.kernels.remove_blob(&marker);
    let raw = backend.load_indexed(&record).expect("the kernel loads by its record");
    let kernel = raw.resolve::<CudaKernel>().unwrap();
    assert_eq!((kernel.stem.as_deref(), kernel.workgroup, kernel.param_abis.clone()), (Some(stem.as_str()), [32, 1, 1], vec![CudaArgAbi::DevicePtr]));
    assert_eq!(backend.index_record(&raw).as_deref(), Some(&record[..]), "a loaded kernel records as it was");
    // A binary that is not one: the record is stale, and what is damaged is dropped.
    assert!(shared.kernels.store_blob(&stem, CUBIN_MAGIC, b"not a cubin"));
    assert!(backend.load_indexed(&record).is_none());
    assert!(!shared.kernels.has_blob(&stem));
    shared.kernels.remove_blob(&format!("cumod-{}", stem.trim_start_matches("cubin-")));
}

#[test]
fn a_marker_of_a_kernel_whose_build_fails_is_not_kept() {
    let Ok(backend) = open_backend() else {
        println!("SKIPPED: no CUDA device");
        return;
    };
    let shared = &backend.shared;
    if shared.kernels.dir().is_none() {
        println!("SKIPPED: the disk cache is off");
        return;
    }
    let stem = format!("cubin-test-fail-{:016x}", cache::fnv1a(std::process::id().to_string().as_bytes()));
    let record = IndexRecord { stem: stem.clone(), workgroup: [32, 1, 1], shared_bytes: 0, param_abis: vec![CudaArgAbi::DevicePtr], array_lengths: Vec::new(), strides: Vec::new() }.encode();
    let marker = format!("kidx-test-{:016x}", cache::fnv1a(stem.as_bytes()));
    let failed = shared.cached_function(&stem, ENTRY, || {
        // The context that built the kernel closes while the kernel compiles.
        backend.index_store(&marker, b"payload".to_vec(), &record);
        assert!(shared.markers.waiting(&stem));
        Err(BackendError::ShaderCompile("the compile fails".into()))
    });
    assert!(failed.is_err());
    assert!(!shared.markers.waiting(&stem) && !shared.markers.building(&stem), "a failed build leaves nothing parked");
    assert!(!shared.kernels.has_blob(&marker), "and no marker names a kernel that was never built");
}

#[test]
fn a_lone_linked_build_leaves_its_cubin_for_the_next_process() {
    let Ok(backend) = open_backend() else {
        println!("SKIPPED: no CUDA device");
        return;
    };
    let shared = &backend.shared;
    if shared.kernels.dir().is_none() {
        println!("SKIPPED: the disk cache is off");
        return;
    }
    // A linked kernel (the native GEMM kernels' stem) that only this process builds; no other build runs, so it is a lone build
    // loaded from the PTX, and a thread of its own links the cubin.
    let stem = format!("cubin-gtest-{:016x}", cache::fnv1a(std::process::id().to_string().as_bytes()));
    let ptx = ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry kernel_b()\n{\nret;\n}\n".to_owned();
    let (_, first) = shared.cached_function(&stem, "kernel_b", || Ok((ptx, Duration::ZERO))).expect("the PTX compiles");
    assert!(first.nvvm.is_some(), "a fresh stem is built");
    let start = Instant::now();
    while shared.kernels.load_blob(&stem, CUBIN_MAGIC).is_none() {
        assert!(start.elapsed() < Duration::from_secs(60), "the cubin of a lone build is never stored");
        std::thread::sleep(Duration::from_millis(2));
    }
    let (_, second) = shared.cached_function(&stem, "kernel_b", || panic!("the cubin is in the cache")).expect("the cubin loads");
    assert!(second.nvvm.is_none());
    shared.kernels.remove_blob(&stem);
}

/// A product kernel whose table gives some classes to the link's build launches that build with the kernel's workgroup memory; above
/// 48 KiB the driver refuses the launch of a function that did not opt in (`CUDA_ERROR_INVALID_VALUE`), and only the whole-program build
/// had: `luma-bench` `compute/matmul` was skipped from the second process on, once the exit's timing had given a class to the link.
#[test]
fn the_linked_build_of_a_product_kernel_launches_with_the_workgroup_memory_of_the_kernel() {
    let Ok(backend) = open_backend() else {
        println!("SKIPPED: no CUDA device");
        return;
    };
    let shared = &backend.shared;
    if shared.disk.dir().is_none() || !crate::ptxjit::available() {
        println!("SKIPPED: no disk cache, or no whole-program compiler");
        return;
    }
    let bytes: u32 = 64 * 1024;
    let optin = shared.ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN).unwrap_or(0);
    if i64::from(optin) < i64::from(bytes) {
        println!("SKIPPED: the device gives a workgroup {optin} bytes of shared memory");
        return;
    }
    // An empty kernel under the stems of a product kernel that only this process builds, both cubins and a table that gives every class to the link.
    let hex = format!("test-{:016x}", cache::fnv1a(std::process::id().to_string().as_bytes()));
    let (stem, link_stem, table_stem) = (format!("cubin-g{hex}"), format!("cubin-l{hex}"), format!("gpick-{hex}"));
    let ptx = ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry main()\n{\nret;\n}\n".to_owned();
    let mut image = ptx.clone().into_bytes();
    image.push(0);
    for (name, whole) in [(&stem, true), (&link_stem, false)] {
        let cubin = crate::jit::compile_cubin(&shared.ctx, &image, whole).expect("the PTX compiles");
        assert!(shared.disk.store_blob(name, CUBIN_MAGIC, &cubin));
    }
    let table = crate::gemm_pick::Table { timed: u16::MAX, linked: u16::MAX };
    assert!(shared.disk.store_blob(&table_stem, PTX_MAGIC, &table.to_bytes()));
    let spec = GemmSpec::new(64, 64, false, false, GemmUnit::Fma);
    let bench = crate::gemm_pick::GemmBench::of(&spec, 128, bytes).expect("a plain product");

    let (_, pick) = shared.cached_gemm(&stem, Some(bench), &GemmSource::Text(ptx), 128, bytes).expect("the kernel loads");
    let pick = pick.expect("the kernel has a table");
    let linked = pick.linked.as_ref().and_then(crate::gemm_pick::Link::get).expect("the link's build is taken");
    assert_eq!(pick.table, table);
    shared.ctx.bind_to_thread().unwrap();
    let stream = shared.ctx.new_stream().unwrap();
    // SAFETY: the kernel takes no parameters and touches no memory; the launch finishes before the stream drops.
    let launched = unsafe { result::launch_kernel(linked.cu_function(), (1, 1, 1), (128, 1, 1), bytes, stream.cu_stream(), &mut []) };
    let synced = stream.synchronize();
    for name in [&stem, &link_stem, &table_stem] {
        shared.disk.remove_blob(name);
    }
    launched.expect("the launch of the link's build takes the kernel's workgroup memory");
    synced.unwrap();
}

fn wait_ready(kernel: &RawKernel) {
    let start = Instant::now();
    while !kernel.is_ready() {
        assert!(start.elapsed() < Duration::from_secs(60), "the kernel never finished compiling");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The kernel of `spec` as a launchable one, once compiled.
fn gemm_kernel(backend: &CudaBackend, spec: &GemmSpec) -> CompiledKernel {
    let raw = backend.compile_gemm(spec, None).expect("the backend plans the product");
    wait_ready(&raw);
    let binding = |name: &str, kind| BindingInfo { name: name.into(), kind, element_stride: None, min_size: None };
    let bindings = vec![
        binding("c", BindingKind::StorageReadWrite),
        binding("a", BindingKind::StorageRead),
        binding("b", BindingKind::StorageRead),
        BindingInfo { min_size: Some(32), ..binding("u", BindingKind::Uniform) },
    ];
    CompiledKernel::new("gemm".into(), raw, bindings, 4, None, [1, 1, 1])
}

/// The buffers of one product of `m x k` by `k x n`, a single workgroup per output tile, and the call that records its launch.
fn gemm_launch<'a>(backend: &'a CudaBackend, kernel: &'a CompiledKernel, spec: &GemmSpec, m: u32, n: u32, k: u32) -> impl FnOnce() + 'a {
    let make = |bytes: u64| backend.create_buffer(bytes, BufferUsage::STORAGE, false).expect("a buffer");
    let (c, a, b) = (make(u64::from(m) * u64::from(n) * 4), make(u64::from(m) * u64::from(k) * 4), make(u64::from(k) * u64::from(n) * 4));
    let mut uniform = Vec::new();
    for value in [m, n, k, k, k, n, 0, 0] {
        uniform.extend_from_slice(&value.to_le_bytes());
    }
    let grid = [n.div_ceil(spec.cols), m.div_ceil(spec.rows), 1];
    let size = [grid[0] * spec.cols, grid[1] * spec.rows, 1];
    move || {
        let args = [RawArg::write(&c, c.size()), RawArg::read(&a, a.size()), RawArg::read(&b, b.size()), RawArg::Uniform(&uniform)];
        backend.record_launch(kernel, Dispatch::Direct(grid), size, &args).expect("the launch is recorded");
    }
}

/// Records one product of `m x k` by `k x n`, a single workgroup per output tile.
fn launch_gemm(backend: &CudaBackend, kernel: &CompiledKernel, spec: &GemmSpec, m: u32, n: u32, k: u32) {
    gemm_launch(backend, kernel, spec, m, n, k)();
}

#[test]
fn a_gemm_kernel_compiles_in_the_background() {
    let Some((backend, spec)) = gemm_backend() else { return };
    let raw = backend.compile_gemm(&spec, None).expect("the backend plans the product");
    // Loading the PTX takes a driver call on a worker thread: it is not done on return.
    assert!(!raw.is_ready(), "compile_gemm returned a loaded module");
    wait_ready(&raw);
    raw.resolve::<CudaKernel>().expect("the module loads");
}

#[test]
fn an_armed_launch_reports_a_time() {
    let Some((backend, spec)) = gemm_backend() else { return };
    let kernel = gemm_kernel(&backend, &spec);
    assert!(backend.can_time_launches());
    // Not armed: nothing is reported.
    launch_gemm(&backend, &kernel, &spec, 1024, 1024, 1024);
    backend.sync(Duration::ZERO).unwrap();
    let mut out = Vec::new();
    backend.drain_launch_times(&mut out);
    assert!(out.is_empty(), "{out:?}");
    backend.time_next_launch(7);
    launch_gemm(&backend, &kernel, &spec, 1024, 1024, 1024);
    // The tag was taken by that launch: the next one is not timed.
    launch_gemm(&backend, &kernel, &spec, 1024, 1024, 1024);
    backend.sync(Duration::ZERO).unwrap();
    backend.drain_launch_times(&mut out);
    assert_eq!(out.len(), 1, "{out:?}");
    assert_eq!(out[0].0, 7);
    assert!(out[0].1 > Duration::ZERO, "{out:?}");
    backend.drain_launch_times(&mut out);
    assert_eq!(out.len(), 1);
}

/// Holds the backend's stream until [`StreamGate::open`]: everything submitted after [`StreamGate::close`] is queued behind it, so work
/// is unfinished for exactly as long as a test wants, not for as long as a kernel happens to run. The device synchronizing calls of the
/// other threads (freeing a buffer, loading a module) wait for the gate too: a test closes it for as short a time as it can and makes
/// no call that waits for the stream while it is closed.
struct StreamGate(Arc<(Mutex<bool>, std::sync::Condvar)>);

impl StreamGate {
    fn close(backend: &CudaBackend) -> StreamGate {
        /// The host function the stream runs: returns when the gate is open (or, so that a test that never opens it fails instead of
        /// hanging, after 20 seconds).
        unsafe extern "C" fn hold(gate: *mut c_void) {
            // SAFETY: the `Arc` that `close` leaked for this one call.
            let gate = unsafe { Arc::from_raw(gate.cast::<(Mutex<bool>, std::sync::Condvar)>()) };
            let open = lock(&gate.0);
            let _ = gate.1.wait_timeout_while(open, Duration::from_secs(20), |open| !*open);
        }
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        backend.bind().expect("the context binds");
        // SAFETY: the stream is live; the host function calls no driver function and owns its reference to the gate.
        unsafe { sys::cuLaunchHostFunc(backend.stream.cu_stream(), Some(hold), Arc::into_raw(Arc::clone(&gate)).cast_mut().cast()) }.result().expect("the host function is queued");
        StreamGate(gate)
    }

    fn open(&self) {
        *lock(&self.0.0) = true;
        self.0.1.notify_all();
    }
}

impl Drop for StreamGate {
    /// A test that fails with the gate closed does not hold the device for the other tests.
    fn drop(&mut self) {
        self.open();
    }
}

/// The body of `draining_never_blocks_on_unfinished_work`, in a process of its own: the gate holds the whole device, and in a process whose
/// other tests run on threads one of them loading a module (which waits for every stream) could hold the driver's lock while this
/// thread's launch waits for it, with the gate waiting for this thread.
#[test]
fn draining_never_blocks_on_unfinished_work() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["backend::tests::draining_child", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env("LUMA_OWN_PROCESS", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
#[ignore = "run by draining_never_blocks_on_unfinished_work in a child process"]
fn draining_child() {
    if std::env::var_os("LUMA_OWN_PROCESS").is_none() {
        println!("SKIPPED: only the test that starts this one gives it a process of its own");
        return;
    }
    let Some((backend, spec)) = gemm_backend() else { return };
    let kernel = gemm_kernel(&backend, &spec);
    // Everything the launch needs is made before the gate closes: the buffers, and what the first launch of a kernel makes (a function loaded
    // from its module, the timing events, a slot of the uniform ring). The driver calls that synchronize the device (loading a module, say)
    // wait for the gate, so one made by the launch below would hold this thread until the gate gave up.
    let mut out = Vec::new();
    backend.time_next_launch(1);
    launch_gemm(&backend, &kernel, &spec, 1024, 1024, 1024);
    backend.sync(Duration::ZERO).unwrap();
    backend.drain_launch_times(&mut out);
    assert_eq!(out.len(), 1, "{out:?}");
    out.clear();
    let launch = gemm_launch(&backend, &kernel, &spec, 1024, 1024, 1024);
    backend.time_next_launch(3);
    // The launch is queued behind the gate: unfinished at the drain whatever the load on the host.
    let gate = StreamGate::close(&backend);
    launch();
    backend.flush_batch().unwrap();
    backend.drain_launch_times(&mut out);
    assert!(out.is_empty(), "{out:?}");
    assert!(backend.pending.load(Ordering::Relaxed) == 0 && lock(&backend.state).timed.len() == 1);
    gate.open();
    backend.sync(Duration::ZERO).unwrap();
    backend.drain_launch_times(&mut out);
    assert_eq!(out.len(), 1, "{out:?}");
    assert_eq!(out[0].0, 3);
    assert!(out[0].1 > Duration::ZERO);
}

#[test]
fn a_graph_capture_is_never_armed() {
    let Some((backend, spec)) = gemm_backend() else { return };
    let kernel = gemm_kernel(&backend, &spec);
    let make = |bytes: u64| backend.create_buffer(bytes, BufferUsage::STORAGE, false).expect("a buffer");
    let (c, a, b) = (make(64 * 64 * 4), make(64 * 64 * 4), make(64 * 64 * 4));
    let mut uniform = Vec::new();
    for value in [64u32, 64, 64, 64, 64, 64, 0, 0] {
        uniform.extend_from_slice(&value.to_le_bytes());
    }
    let args = [RawArg::write(&c, c.size()), RawArg::read(&a, a.size()), RawArg::read(&b, b.size()), RawArg::Uniform(&uniform)];
    let grid = [64u32.div_ceil(spec.cols), 64u32.div_ceil(spec.rows), 1];
    let launch = GraphLaunch { kernel: &kernel, dispatch: Dispatch::Direct(grid), size: [64, 64, 1], args: &args };

    // Armed, then the launch goes into a graph: the tag is dropped.
    backend.time_next_launch(1);
    let graph = backend.capture_graph(&[launch]).expect("the graph is captured");
    assert!(lock(&backend.state).armed.is_none());
    launch_gemm(&backend, &kernel, &spec, 256, 256, 256);
    backend.record_graph(&*graph, 0).unwrap();
    // Armed, then the batch is flushed: the tag is dropped too.
    backend.time_next_launch(2);
    backend.flush_batch().unwrap();
    launch_gemm(&backend, &kernel, &spec, 256, 256, 256);
    backend.sync(Duration::ZERO).unwrap();
    let mut out = Vec::new();
    backend.drain_launch_times(&mut out);
    assert!(out.is_empty(), "{out:?}");
}
