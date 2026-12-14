//! 2-D textures over the memory of a storage buffer, and the samplers a kernel reads them with.

use std::sync::atomic::Ordering;

use luma_core::{BackendError, BindingKind, Buffer, BufferUsage, TextureCaps, TextureDesc, TextureFilter, TextureFormat};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLComputeCommandEncoder, MTLDevice, MTLPixelFormat, MTLSamplerAddressMode, MTLSamplerDescriptor, MTLSamplerMinMagFilter,
    MTLSamplerMipFilter, MTLSamplerState, MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};

use super::{Bound, MetalBackend, NEXT_RAW_ID, raw};

/// The largest width and height of a texture over a buffer.
const MAX_DIM: u32 = 16384;

type MtlTexture = Retained<ProtocolObject<dyn MTLTexture>>;
type MtlSampler = Retained<ProtocolObject<dyn MTLSamplerState>>;

/// What a device needs to make textures: the alignment of their rows and the two samplers.
pub(super) struct TextureSupport {
    pitch_align: u64,
    nearest: MtlSampler,
    linear: MtlSampler,
}

// SAFETY: sampler states are immutable once created, and Metal documents them as thread safe.
unsafe impl Send for TextureSupport {}
// SAFETY: see above.
unsafe impl Sync for TextureSupport {}

impl TextureSupport {
    /// `None` where textures over buffers cannot give exact fetches and hardware filtering of `f32`.
    pub(super) fn probe(device: &ProtocolObject<dyn MTLDevice>) -> Option<TextureSupport> {
        if !device.supports32BitFloatFiltering() || !device.hasUnifiedMemory() {
            return None;
        }
        let align = |format| device.minimumLinearTextureAlignmentForPixelFormat(format) as u64;
        let pitch_align = align(MTLPixelFormat::R32Float).max(align(MTLPixelFormat::RGBA32Float)).max(1);
        let sampler = |filter| {
            autoreleasepool(|_| {
                let desc = MTLSamplerDescriptor::new();
                desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
                desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
                desc.setNormalizedCoordinates(true);
                desc.setMinFilter(filter);
                desc.setMagFilter(filter);
                desc.setMipFilter(MTLSamplerMipFilter::NotMipmapped);
                device.newSamplerStateWithDescriptor(&desc)
            })
        };
        Some(TextureSupport { pitch_align, nearest: sampler(MTLSamplerMinMagFilter::Nearest)?, linear: sampler(MTLSamplerMinMagFilter::Linear)? })
    }

    pub(super) fn caps(&self) -> TextureCaps {
        TextureCaps { max_dim: MAX_DIM, pitch_align: u32::try_from(self.pitch_align).unwrap_or(u32::MAX), aliases: true }
    }
}

/// A texture reading the memory of a storage buffer, held by a [`Buffer`] of usage
/// [`BufferUsage::TEXTURE`].
#[derive(Debug)]
pub(super) struct MetalTexture {
    raw: MtlTexture,
    /// The sampler of the texture's filter.
    sampler: MtlSampler,
    /// Keys the encoder binding cache: unique per texture, and per filter for samplers.
    id: u64,
    sampler_id: u64,
    /// The buffer the texture shows, which a launch marks as used so that nothing writes it meanwhile.
    source: Buffer,
}

// SAFETY: textures and sampler states may be used from any thread; they are only bound under the
// batch lock.
unsafe impl Send for MetalTexture {}
// SAFETY: see above.
unsafe impl Sync for MetalTexture {}

impl luma_core::NativeBuffer for MetalTexture {}

/// The texture `buffer` is, or why it is not one.
pub(super) fn texture(buffer: &Buffer) -> Result<&MetalTexture, BackendError> {
    buffer.downcast_ref::<MetalTexture>().ok_or_else(|| BackendError::KernelBinding("a texture binding was given something that is not a Metal texture".into()))
}

/// Checks that `buffer` is what a launch can bind: a Metal buffer, or a Metal texture for the
/// bindings of a texture or sampler.
pub(super) fn check_arg(buffer: &Buffer) -> Result<(), BackendError> {
    if buffer.usage().contains(BufferUsage::TEXTURE) { texture(buffer).map(|_| ()) } else { raw(buffer).map(|_| ()) }
}

/// Whether a binding of this kind takes a texture buffer.
pub(super) fn is_image(kind: BindingKind) -> bool {
    matches!(kind, BindingKind::Texture2d | BindingKind::Sampler)
}

/// How many textures and samplers of a launch are bound so far; they are numbered apart from the
/// buffers, in the order of their bindings.
#[derive(Default)]
pub(super) struct Images {
    textures: usize,
    samplers: usize,
}

/// Binds `texture` as the next texture (or, with `sampler`, the next sampler) of the encoder.
fn set_image(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, bound: &mut Bound, texture: &MetalTexture, sampler: bool, index: usize) {
    let (cache, id) = if sampler { (&mut bound.samplers, texture.sampler_id) } else { (&mut bound.textures, texture.id) };
    if let Some(slot) = cache.get_mut(index) {
        if *slot == id {
            return;
        }
        *slot = id;
    }
    // SAFETY: the code generator numbers textures and samplers apart from the buffers, within
    // Metal's limits; the command buffer retains the resource until it completes.
    unsafe {
        if sampler {
            encoder.setSamplerState_atIndex(Some(&*texture.sampler), index);
        } else {
            encoder.setTexture_atIndex(Some(&*texture.raw), index);
        }
    }
}

impl MetalBackend {
    /// Binds the texture or sampler `buffer` is for to the next slot of its kind, and marks the
    /// buffer it reads as used by the command buffer `seq`.
    pub(super) fn bind_image(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        bound: &mut Bound,
        images: &mut Images,
        buffer: &Buffer,
        sampler: bool,
        seq: u64,
    ) -> Result<(), BackendError> {
        let tex = texture(buffer)?;
        self.mark_used(raw(&tex.source)?, seq);
        let index = if sampler { &mut images.samplers } else { &mut images.textures };
        set_image(encoder, bound, tex, sampler, *index);
        *index += 1;
        Ok(())
    }

    pub(super) fn texture_caps_of(&self) -> Option<TextureCaps> {
        self.shared.textures.as_ref().map(TextureSupport::caps)
    }

    pub(super) fn make_texture(&self, source: &Buffer, offset: u64, pitch: u64, desc: &TextureDesc) -> Result<Buffer, BackendError> {
        let support = self.shared.textures.as_ref().ok_or_else(|| BackendError::Unsupported("the device has no textures over buffers".into()))?;
        let (w, h) = (u64::from(desc.width), u64::from(desc.height));
        if w == 0 || h == 0 || desc.width > MAX_DIM || desc.height > MAX_DIM {
            return Err(BackendError::Unsupported(format!("a {w}x{h} texture (up to {MAX_DIM}x{MAX_DIM} are possible)")));
        }
        let row = w * u64::from(desc.format.texel_bytes());
        let at = source.offset() + offset;
        if pitch < row || !pitch.is_multiple_of(support.pitch_align) || !at.is_multiple_of(support.pitch_align) || offset + pitch * (h - 1) + row > source.size() {
            return Err(BackendError::KernelBinding(format!("a {w}x{h} texture does not fit {} bytes at offset {offset} with rows {pitch} bytes apart", source.size())));
        }
        let native = raw(source)?;
        let format = match desc.format {
            TextureFormat::R32Float => MTLPixelFormat::R32Float,
            TextureFormat::Rgba32Float => MTLPixelFormat::RGBA32Float,
        };
        let view: Option<MtlTexture> = autoreleasepool(|_| {
            // SAFETY: a plain constructor; the sizes are checked above.
            let tdesc = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(format, w as usize, h as usize, false) };
            tdesc.setStorageMode(MTLStorageMode::Shared);
            tdesc.setUsage(MTLTextureUsage::ShaderRead);
            native.raw.newTextureWithDescriptor_offset_bytesPerRow(&tdesc, at as usize, pitch as usize)
        });
        let raw = view.ok_or_else(|| BackendError::Gpu(format!("Metal refused a {w}x{h} texture over a buffer")))?;
        let (sampler, sampler_id) = match desc.filter {
            TextureFilter::Nearest => (support.nearest.clone(), 1),
            TextureFilter::Linear => (support.linear.clone(), 2),
        };
        let id = NEXT_RAW_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Buffer::new(pitch * (h - 1) + row, BufferUsage::TEXTURE, MetalTexture { raw, sampler, id, sampler_id, source: source.clone() }))
    }
}
