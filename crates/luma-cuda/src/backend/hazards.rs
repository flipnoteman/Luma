//! Buffer identities of a launch and the ordering of a captured graph.

use super::*;

/// The device address that tells the buffer apart from every other one a launch touches (a
/// texture: that of the buffer it reads, or of its own copy).
pub(super) fn access_key(buffer: &Buffer) -> Result<u64, BackendError> {
    match buffer.downcast_ref::<CudaTexture>() {
        Some(texture) => Ok(texture.key()),
        None => device_ptr(buffer),
    }
}

pub(super) fn device_ptr(buffer: &Buffer) -> Result<sys::CUdeviceptr, BackendError> {
    buffer.downcast_ref::<CudaBuffer>().map(|b| b.dptr).ok_or_else(|| BackendError::KernelBinding("a buffer of another backend was passed to a CUDA kernel".into()))
}

/// The grid a dispatch launches (an indirect one launches its upper bound; the kernel itself
/// retires the workgroups beyond the counts), the device address of its counts (0 when direct)
/// and the buffer holding them.
pub(super) fn resolve_dispatch<'a>(dispatch: Dispatch<'a>) -> Result<([u32; 3], u64, Option<&'a Buffer>), BackendError> {
    match dispatch {
        Dispatch::Direct(workgroups) => Ok((workgroups, 0, None)),
        Dispatch::Indirect { buffer, offset, max_workgroups } => Ok((max_workgroups, device_ptr(buffer)? + offset, Some(buffer))),
    }
}

/// The accesses to one buffer since it was last written, while a graph is captured.
#[derive(Default)]
pub(super) struct Touch {
    /// The launch that wrote it last.
    pub(super) writer: Option<usize>,
    /// The launches that read it since.
    pub(super) readers: Vec<usize>,
}

/// Orders the launches of a graph by the buffers they touch: a launch follows the last writer of
/// every buffer it touches (read after write, write after write) and, when it writes one, every
/// reader since (write after read). Launches that share no buffer, or only read one together,
/// get no edge between them and may run concurrently. Buffers are told apart by device address:
/// every buffer is a block of its own, and a pool buffer handed out again is the same address.
#[derive(Default)]
pub(super) struct Hazards {
    pub(super) touched: std::collections::HashMap<u64, Touch>,
    pub(super) accesses: Vec<(u64, bool)>,
}

impl Hazards {
    /// Records the next launch (numbered `index`) and puts into `after` the earlier launches it
    /// must follow, sorted and without repeats. `args` are the buffers it binds (device address,
    /// whether it may write it), `counts` the buffer holding its workgroup counts, which it reads.
    pub(super) fn follow(&mut self, index: usize, args: impl Iterator<Item = (u64, bool)>, counts: Option<u64>, after: &mut Vec<usize>) {
        self.accesses.clear();
        self.accesses.extend(args);
        self.accesses.extend(counts.map(|ptr| (ptr, false)));
        // One entry per buffer, a write if any binding of it is one.
        self.accesses.sort_unstable();
        self.accesses.dedup_by(|later, earlier| {
            let same = later.0 == earlier.0;
            if same {
                earlier.1 |= later.1;
            }
            same
        });
        after.clear();
        for &(ptr, writes) in &self.accesses {
            let touch = self.touched.entry(ptr).or_default();
            after.extend(touch.writer);
            if writes {
                after.extend(touch.readers.iter().copied());
                touch.writer = Some(index);
                touch.readers.clear();
            } else {
                touch.readers.push(index);
            }
        }
        after.sort_unstable();
        after.dedup();
    }
}

/// Alignment of the offset of a bound storage range (the rule for vector loads).
pub(super) const STORAGE_OFFSET_ALIGN: u64 = 16;

/// Most launches looked at to find the edges a launch has through others (see [`reduce`]).
pub(super) const REDUCE_BUDGET: usize = 512;

/// Drops from `after` (sorted) the launches another one in it already follows, through `preds`
/// (what each earlier launch follows): an edge to such a launch only costs the driver a wait.
/// Looks at no more than [`REDUCE_BUDGET`] launches; what it did not reach stays.
pub(super) fn reduce(preds: &[Vec<usize>], after: &mut Vec<usize>, seen: &mut [u32], epoch: u32, stack: &mut Vec<usize>) {
    let Some(&low) = after.first() else { return };
    if after.len() < 2 {
        return;
    }
    stack.clear();
    for &d in after.iter() {
        stack.extend(preds[d].iter().copied().filter(|&p| p >= low));
    }
    let mut budget = REDUCE_BUDGET;
    while let Some(n) = stack.pop() {
        if seen[n] == epoch {
            continue;
        }
        if budget == 0 {
            break;
        }
        budget -= 1;
        seen[n] = epoch;
        stack.extend(preds[n].iter().copied().filter(|&p| p >= low));
    }
    after.retain(|&d| seen[d] != epoch);
}

/// How many launches a graph needs per launch of its longest chain for its launches to be
/// captured with edges of their own: a graph that is mostly a chain is captured as one (measured
/// on an RTX 3090: as fast as with edges, and without the driver's cost of branches).
pub(super) const MIN_PARALLELISM: f64 = 1.5;

/// What every launch of `launches` that runs follows (indices among those that run), from the
/// buffers they touch; `None` when the launches have too little to run side by side to pay for
/// the edges (see [`MIN_PARALLELISM`]).
pub(super) fn capture_order(launches: &[GraphLaunch<'_>], dispatches: &[([u32; 3], u64, Option<&Buffer>)]) -> Result<Option<Vec<Vec<usize>>>, BackendError> {
    let mut hazards = Hazards::default();
    let mut preds: Vec<Vec<usize>> = Vec::new();
    let mut level: Vec<u32> = Vec::new();
    let mut seen = vec![0u32; launches.len()];
    let (mut after, mut stack, mut accesses) = (Vec::new(), Vec::new(), Vec::new());
    for (launch, &(grid, _, counts)) in launches.iter().zip(dispatches) {
        if grid.contains(&0) {
            continue;
        }
        accesses.clear();
        for (_, arg) in launch.kernel.bound(launch.args) {
            if let RawArg::Storage { buffer, writable, .. } = arg {
                accesses.push((access_key(buffer)?, *writable));
            }
        }
        hazards.follow(preds.len(), accesses.iter().copied(), counts.map(device_ptr).transpose()?, &mut after);
        reduce(&preds, &mut after, &mut seen, preds.len() as u32 + 1, &mut stack);
        level.push(1 + after.iter().map(|&d| level[d]).max().unwrap_or(0));
        preds.push(after.clone());
    }
    let longest = level.iter().copied().max().unwrap_or(0);
    Ok((preds.len() as f64 >= MIN_PARALLELISM * f64::from(longest)).then_some(preds))
}

/// Makes the next launch captured on `stream` follow exactly the nodes `after` (indices into
/// `nodes`), `current` being what the stream's capture follows now.
///
/// # Safety
/// `stream` must be capturing and `nodes` must be nodes of its capture graph.
pub(super) unsafe fn follow_nodes(stream: &CudaStream, nodes: &[sys::CUgraphNode], after: &[usize], current: &mut Vec<usize>) -> Result<(), BackendError> {
    if current == after {
        return Ok(());
    }
    let mut handles: Vec<sys::CUgraphNode> = after.iter().map(|&n| nodes[n]).collect();
    // SAFETY: per the caller's contract; the driver copies the handles.
    unsafe { sys::cuStreamUpdateCaptureDependencies(stream.cu_stream(), handles.as_mut_ptr(), handles.len(), sys::CUstreamUpdateCaptureDependencies_flags::CU_STREAM_SET_CAPTURE_DEPENDENCIES as u32) }
        .result()
        .map_err(gpu)?;
    current.clear();
    current.extend_from_slice(after);
    Ok(())
}

/// The node the last launch captured on `stream` created.
///
/// # Safety
/// `stream` must be capturing.
pub(super) unsafe fn last_node(stream: &CudaStream) -> Result<sys::CUgraphNode, BackendError> {
    let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    let mut graph = std::ptr::null_mut();
    let mut deps: *const sys::CUgraphNode = std::ptr::null();
    let mut count = 0usize;
    // SAFETY: the out-pointers are live; the dependency array is read before the next call.
    unsafe { sys::cuStreamGetCaptureInfo_v2(stream.cu_stream(), &mut status, std::ptr::null_mut(), &mut graph, &mut deps, &mut count) }.result().map_err(gpu)?;
    if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE || count != 1 {
        return Err(BackendError::Gpu(format!("a captured launch left {count} nodes to follow ({status:?})")));
    }
    // SAFETY: `count == 1` entries at `deps`.
    Ok(unsafe { *deps })
}
