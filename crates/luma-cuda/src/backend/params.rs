//! The launch parameter array.

use super::*;

/// A block of inline uniform bytes; keeps every inline uniform 16-byte aligned.
#[derive(Clone, Copy)]
#[repr(align(16))]
pub(super) struct Aligned16 {
    /// Only its address and alignment are used: the bytes are written through a pointer into the vector.
    _bytes: [u8; 16],
}

/// The kernel parameters of one launch, kept between launches to avoid allocating.
#[derive(Default)]
pub(super) struct Params {
    pub(super) grid: [u32; 4],
    pub(super) indirect: u64,
    pub(super) vals: Vec<u64>,
    pub(super) lens: Vec<u32>,
    pub(super) inline: Vec<Aligned16>,
    pub(super) ptrs: Vec<*mut c_void>,
}


// SAFETY: `ptrs` points into the other fields of the same value and is rebuilt for every launch.
unsafe impl Send for Params {}

impl Params {
    /// Fills the parameter array of `luma_main` for a launch; `uniform` gives the device address
    /// of the copy of a uniform passed by pointer.
    pub(super) fn build(
        &mut self,
        native: &CudaKernel,
        kernel: &CompiledKernel,
        grid: [u32; 4],
        indirect: u64,
        args: &[RawArg<'_>],
        uniform: &mut dyn FnMut(&[u8]) -> Result<u64, BackendError>,
    ) -> Result<(), BackendError> {
        kernel.check_offsets(args, STORAGE_OFFSET_ALIGN)?;
        self.vals.clear();
        self.lens.clear();
        self.inline.clear();
        self.ptrs.clear();
        self.grid = grid;
        self.indirect = indirect;

        let mut bound = 0usize;
        for ((position, arg), abi) in kernel.bound(args).zip(&native.param_abis) {
            bound += 1;
            match (abi, arg) {
                (CudaArgAbi::DevicePtr, RawArg::Storage { buffer, .. }) => self.vals.push(device_ptr(buffer)? + buffer.offset()),
                (CudaArgAbi::InlineUniform { size }, RawArg::Uniform(bytes)) => {
                    // Each uniform starts on a 16-byte boundary, zero-padded to its size.
                    let at = self.inline.len();
                    self.inline.resize(at + size.div_ceil(16), Aligned16 { _bytes: [0; 16] });
                    let n = bytes.len().min(*size);
                    // SAFETY: `n` bytes fit in the blocks just added.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.inline.as_mut_ptr().add(at).cast::<u8>(), n) };
                }
                (CudaArgAbi::UniformPtr, RawArg::Uniform(bytes)) => {
                    let address = uniform(bytes)?;
                    self.vals.push(address);
                }
                (CudaArgAbi::Texture, RawArg::Storage { buffer, .. }) => self.vals.push(texture::object(buffer)?),
                (CudaArgAbi::Unbound, RawArg::Storage { .. }) => {}
                _ => return Err(BackendError::KernelBinding(format!("argument {position} does not match the kind of its binding"))),
            }
        }
        if bound != native.param_abis.len() {
            return Err(BackendError::KernelArgCount { expected: native.param_abis.len(), actual: bound });
        }
        for (&binding, &stride) in native.array_lengths.iter().zip(&native.strides) {
            let length = match args.get(binding as usize) {
                Some(RawArg::Storage { bytes, .. }) => (*bytes / u64::from(stride.max(1))) as u32,
                _ => 0,
            };
            self.lens.push(length);
        }

        self.ptrs.push(self.grid.as_mut_ptr().cast());
        self.ptrs.push((&mut self.indirect as *mut u64).cast());
        let (mut value, mut at) = (0usize, 0usize);
        for abi in &native.param_abis {
            match abi {
                CudaArgAbi::InlineUniform { size } => {
                    // SAFETY: `at` stays within the `inline` blocks laid out above.
                    self.ptrs.push(unsafe { self.inline.as_mut_ptr().add(at) }.cast());
                    at += size.div_ceil(16);
                }
                CudaArgAbi::Unbound => {}
                _ => {
                    self.ptrs.push((&mut self.vals[value] as *mut u64).cast());
                    value += 1;
                }
            }
        }
        for length in &mut self.lens {
            self.ptrs.push((length as *mut u32).cast());
        }
        Ok(())
    }
}
