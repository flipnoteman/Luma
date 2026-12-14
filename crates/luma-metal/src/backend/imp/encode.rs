//! `MetalBackend`: the command stream, encoders, commit and the encoding of launches and captured graphs.

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use block2::RcBlock;
use luma_core::{
    BackendError,
    BindingKind,
    CompiledKernel,
    Dispatch,
    RawArg,
};
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder,
    MTLCommandBuffer,
    MTLCommandBufferStatus,
    MTLCommandEncoder,
    MTLCommandQueue,
    MTLComputeCommandEncoder,
    MTLSize,
};

use crate::codegen::MslAbi;

use super::{
    Batch,
    Bound,
    GraphAbi,
    GraphArgEntry,
    GraphCmd,
    GraphDirectArg,
    GraphDispatch,
    Item,
    lock,
    MetalBackend,
    MetalBuffer,
    MetalExecGraph,
    MetalKernel,
    MtlCommandBuffer,
    push_lengths,
    raw,
    Retired,
    set_buffer,
    set_bytes,
    SET_BYTES_MAX,
    use_resource,
};
use super::texture::{Images, is_image};

impl MetalBackend {
    // -- Encoding --

    fn command_buffer<'a>(&self, batch: &'a mut Batch) -> Result<&'a ProtocolObject<dyn MTLCommandBuffer>, BackendError> {
        if batch.cb.is_none() {
            let cb = autoreleasepool(|_| self.queue.commandBuffer())
                .ok_or_else(|| BackendError::Gpu("could not create a Metal command buffer".into()))?;
            batch.cb = Some(cb);
            self.open_work.store(true, Ordering::Release);
        }
        Ok(batch.cb.as_deref().expect("initialized above"))
    }

    fn end_blit(batch: &mut Batch) {
        if let Some(blit) = batch.blit.take() {
            blit.endEncoding();
        }
    }

    fn end_compute(batch: &mut Batch) {
        if let Some(compute) = batch.compute.take() {
            compute.endEncoding();
        }
        batch.bound = Bound::default();
        batch.resident.clear();
    }

    /// The open compute encoder; a blit encoder in the way ends first.
    pub(super) fn compute_encoder(&self, batch: &mut Batch) -> Result<NonNull<ProtocolObject<dyn MTLComputeCommandEncoder>>, BackendError> {
        if let Some(compute) = &batch.compute {
            return Ok(NonNull::from(&**compute));
        }
        Self::end_blit(batch);
        let cb = self.command_buffer(batch)?;
        let compute = autoreleasepool(|_| cb.computeCommandEncoder())
            .ok_or_else(|| BackendError::Gpu("could not create a Metal compute encoder".into()))?;
        let ptr = NonNull::from(&*compute);
        batch.compute = Some(compute);
        Ok(ptr)
    }

    /// The open blit encoder; a compute encoder in the way ends first, so that what is
    /// recorded here runs after the launches recorded before and before those recorded after.
    pub(super) fn blit_encoder<'a>(&self, batch: &'a mut Batch) -> Result<&'a ProtocolObject<dyn MTLBlitCommandEncoder>, BackendError> {
        if batch.blit.is_none() {
            Self::end_compute(batch);
            let cb = self.command_buffer(batch)?;
            let blit = autoreleasepool(|_| cb.blitCommandEncoder())
                .ok_or_else(|| BackendError::Gpu("could not create a Metal blit encoder".into()))?;
            batch.blit = Some(blit);
        }
        Ok(batch.blit.as_deref().expect("initialized above"))
    }

    /// Commits the pending command buffer, if there is one, and retires what it reads.
    pub(super) fn commit_locked(&self, batch: &mut Batch) -> Option<MtlCommandBuffer> {
        self.commit_timed(batch, None)
    }

    /// Commits the pending command buffer; with `timing`, its GPU time is reported under that
    /// tag by the completion handler, which `drain_launch_times` reads without waiting.
    pub(super) fn commit_timed(&self, batch: &mut Batch, timing: Option<u64>) -> Option<MtlCommandBuffer> {
        Self::end_compute(batch);
        Self::end_blit(batch);
        batch.dispatches = 0;
        self.dispatches_pending.store(0, Ordering::Relaxed);
        let cb = batch.cb.take()?;
        let seq = self.submitted.load(Ordering::Relaxed) + 1;
        let done = Arc::clone(&self.done);
        let times = timing.map(|tag| (tag, Arc::clone(&self.launch_times)));
        let block = RcBlock::new(move |finished: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal passes the command buffer that completed, alive for the call.
            let finished = unsafe { finished.as_ref() };
            if let Some((tag, times)) = &times
                && finished.status() != MTLCommandBufferStatus::Error
            {
                let seconds = finished.GPUEndTime() - finished.GPUStartTime();
                if seconds.is_finite() && seconds > 0.0 {
                    lock(times).push((*tag, Duration::from_secs_f64(seconds)));
                }
            }
            let error = (finished.status() == MTLCommandBufferStatus::Error).then(|| match finished.error() {
                Some(error) => error.localizedDescription().to_string(),
                None => "the command buffer failed without an error".to_owned(),
            });
            done.complete(seq, error);
        });
        // SAFETY: the block is a valid pointer and Metal copies it.
        unsafe { cb.addCompletedHandler(RcBlock::as_ptr(&block)) };
        // The sequence number is published before the commit and `open_work` cleared after
        // it, which `recycle_mappable` relies on to tag buffers with a number that is never
        // too small.
        self.submitted.store(seq, Ordering::Release);
        cb.commit();
        self.open_work.store(false, Ordering::Release);
        let mut retired = lock(&self.retired);
        for chunk in batch.chunks.drain(..).chain(batch.chunk.take()) {
            retired.push(Retired { ready_after: seq, item: Item::Chunk(chunk) });
        }
        for buffer in batch.uploads.drain(..) {
            retired.push(Retired { ready_after: seq, item: Item::Upload(buffer) });
        }
        Some(cb)
    }

    /// Records that the command buffer `seq` touches `buf`; called under the batch lock.
    #[inline]
    pub(super) fn mark_used(&self, buf: &MetalBuffer, seq: u64) {
        buf.last_used.store(seq, Ordering::Relaxed);
    }

    /// The highest sequence number known to have completed.
    #[inline]
    pub(super) fn poll_done(&self) -> u64 {
        self.done.contiguous.load(Ordering::Acquire)
    }

    /// Binds the argument buffer `packed` at slot 1.
    fn bind_packed(&self, batch: &mut Batch, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, packed: &[u8]) -> Result<(), BackendError> {
        if packed.len() <= SET_BYTES_MAX {
            set_bytes(encoder, &mut batch.bound, packed, 1);
        } else {
            let (buf, offset) = self.uniform_slot(batch, packed)?;
            set_buffer(encoder, &mut batch.bound, &buf, offset as usize, 1);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_launch(
        &self,
        batch: &mut Batch,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        kernel: &CompiledKernel,
        native: &MetalKernel,
        dispatch: Dispatch<'_>,
        size: [u32; 3],
        args: &[RawArg<'_>],
    ) -> Result<(), BackendError> {
        let next_seq = self.submitted.load(Ordering::Relaxed) + 1;
        let id = kernel.raw.id();
        if batch.bound.pipeline != id {
            encoder.setComputePipelineState(&native.pipeline);
            batch.bound.pipeline = id;
        }
        let grid = [size[0], size[1], size[2], 0];
        set_bytes(encoder, &mut batch.bound, bytemuck::bytes_of(&grid), 0);

        match native.abi {
            MslAbi::Direct => {
                let mut slot = 1;
                let mut images = Images::default();
                for ((_, arg), info) in kernel.bound(args).zip(&kernel.bindings) {
                    match arg {
                        RawArg::Storage { buffer, .. } if is_image(info.kind) => {
                            self.bind_image(encoder, &mut batch.bound, &mut images, buffer, info.kind == BindingKind::Sampler, next_seq)?;
                            continue;
                        }
                        RawArg::Storage { buffer, .. } => {
                            let buf = raw(buffer)?;
                            self.mark_used(buf, next_seq);
                            set_buffer(encoder, &mut batch.bound, buf, buffer.offset() as usize, slot);
                        }
                        RawArg::Uniform(bytes) if bytes.len() <= SET_BYTES_MAX => set_bytes(encoder, &mut batch.bound, bytes, slot),
                        RawArg::Uniform(bytes) => {
                            let (buf, offset) = self.uniform_slot(batch, bytes)?;
                            set_buffer(encoder, &mut batch.bound, &buf, offset as usize, slot);
                        }
                    }
                    slot += 1;
                }
                if !native.array_lengths.is_empty() {
                    let mut lengths = std::mem::take(&mut batch.scratch);
                    lengths.clear();
                    push_lengths(native, args, &mut lengths);
                    set_bytes(encoder, &mut batch.bound, &lengths, slot);
                    batch.scratch = lengths;
                }
            }
            MslAbi::ArgBuffer => {
                let mut packed = std::mem::take(&mut batch.scratch);
                packed.clear();
                let mut images = Images::default();
                for ((_, arg), info) in kernel.bound(args).zip(&kernel.bindings) {
                    let address = match arg {
                        RawArg::Storage { buffer, .. } if is_image(info.kind) => {
                            self.bind_image(encoder, &mut batch.bound, &mut images, buffer, info.kind == BindingKind::Sampler, next_seq)?;
                            continue;
                        }
                        RawArg::Storage { buffer, writable, .. } => {
                            let buf = raw(buffer)?;
                            self.mark_used(buf, next_seq);
                            use_resource(encoder, &mut batch.resident, buf, *writable) + buffer.offset()
                        }
                        RawArg::Uniform(bytes) => {
                            let (buf, offset) = self.uniform_slot(batch, bytes)?;
                            use_resource(encoder, &mut batch.resident, &buf, false) + offset
                        }
                    };
                    packed.extend_from_slice(&address.to_ne_bytes());
                }
                push_lengths(native, args, &mut packed);
                // `LumaArgs` is 8-byte aligned.
                packed.resize(packed.len().next_multiple_of(8), 0);
                self.bind_packed(batch, encoder, &packed)?;
                batch.scratch = packed;
            }
        }

        let own = native.group.unwrap_or(kernel.workgroup);
        let group = MTLSize { width: own[0] as usize, height: own[1] as usize, depth: own[2] as usize };
        match dispatch {
            Dispatch::Direct([x, y, z]) => {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: x as usize, height: y as usize, depth: z as usize }, group);
            }
            Dispatch::Indirect { buffer, offset, .. } => {
                let counts = raw(buffer)?;
                self.mark_used(counts, next_seq);
                // SAFETY: the gate kernels of the crate keep three `u32`s at `offset`.
                unsafe { encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(&counts.raw, offset as usize, group) };
            }
        }
        Ok(())
    }

    /// Encodes one captured launch into the open compute encoder; `seq` is the sequence
    /// number of the command buffer being recorded.
    pub(super) fn encode_graph_cmd(
        &self,
        batch: &mut Batch,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        graph: &MetalExecGraph,
        cmd: &GraphCmd,
        seq: u64,
    ) -> Result<(), BackendError> {
        if batch.bound.pipeline != cmd.pipeline_id {
            encoder.setComputePipelineState(&cmd.pipeline);
            batch.bound.pipeline = cmd.pipeline_id;
        }
        set_bytes(encoder, &mut batch.bound, bytemuck::bytes_of(&cmd.grid), 0);

        match &cmd.abi {
            GraphAbi::Direct { args: (start, end), lengths } => {
                let mut slot = 1;
                let mut images = Images::default();
                for arg in &graph.direct_args[*start as usize..*end as usize] {
                    match arg {
                        GraphDirectArg::Image(buffer, sampler) => {
                            self.bind_image(encoder, &mut batch.bound, &mut images, buffer, *sampler, seq)?;
                            continue;
                        }
                        GraphDirectArg::Storage(buffer, offset) => {
                            let buf = buffer.get();
                            self.mark_used(buf, seq);
                            set_buffer(encoder, &mut batch.bound, buf, *offset, slot);
                        }
                        GraphDirectArg::InlineUniform(range) => set_bytes(encoder, &mut batch.bound, graph.slice(*range), slot),
                        GraphDirectArg::LargeUniform(range) => {
                            let (buf, offset) = self.uniform_slot(batch, graph.slice(*range))?;
                            set_buffer(encoder, &mut batch.bound, &buf, offset as usize, slot);
                        }
                    }
                    slot += 1;
                }
                if let Some(lengths) = lengths {
                    set_bytes(encoder, &mut batch.bound, graph.slice(*lengths), slot);
                }
            }
            GraphAbi::ArgBuffer { entries, lengths, packed } => {
                let mut images = Images::default();
                for entry in entries {
                    match entry {
                        GraphArgEntry::Storage { buffer, writable, .. } => {
                            let buf = buffer.get();
                            self.mark_used(buf, seq);
                            use_resource(encoder, &mut batch.resident, buf, *writable);
                        }
                        GraphArgEntry::Image(buffer, sampler) => self.bind_image(encoder, &mut batch.bound, &mut images, buffer, *sampler, seq)?,
                        GraphArgEntry::Uniform(_) => {}
                    }
                }
                if let Some(packed) = packed {
                    self.bind_packed(batch, encoder, graph.slice(*packed))?;
                } else {
                    let mut packed = std::mem::take(&mut batch.scratch);
                    packed.clear();
                    for entry in entries {
                        let address = match entry {
                            GraphArgEntry::Image(..) => continue,
                            GraphArgEntry::Storage { buffer, offset, .. } => buffer.get().gpu_addr + offset,
                            GraphArgEntry::Uniform(range) => {
                                let (buf, offset) = self.uniform_slot(batch, graph.slice(*range))?;
                                use_resource(encoder, &mut batch.resident, &buf, false) + offset
                            }
                        };
                        packed.extend_from_slice(&address.to_ne_bytes());
                    }
                    packed.extend_from_slice(graph.slice(*lengths));
                    packed.resize(packed.len().next_multiple_of(8), 0);
                    self.bind_packed(batch, encoder, &packed)?;
                    batch.scratch = packed;
                }
            }
        }

        match &cmd.dispatch {
            GraphDispatch::Direct([x, y, z]) => {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: *x as usize, height: *y as usize, depth: *z as usize }, cmd.group);
            }
            GraphDispatch::Indirect { buffer, offset } => {
                let counts = buffer.get();
                self.mark_used(counts, seq);
                // SAFETY: the gate kernels of the crate keep three `u32`s at `offset`.
                unsafe { encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(&counts.raw, *offset, cmd.group) };
            }
        }
        Ok(())
    }

    // -- Waiting --

    pub(super) fn spin_until(&self, target: u64, budget: Duration) -> bool {
        if self.done.reached(target) {
            return true;
        }
        if budget.is_zero() {
            return false;
        }
        let start = Instant::now();
        while start.elapsed() < budget {
            if self.done.reached(target) {
                return true;
            }
            std::hint::spin_loop();
        }
        self.done.reached(target)
    }
}
