//! A store that reads through shifts or views runs on the kernel that knows where its piece starts (the segmented one) wherever the
//! launch is cut into several pieces: by the segments of an array (`chunk_bytes`), by a slab (`slab_bytes`), or by the memory budget.
//! Every piece source is forced on its own, over arrays of mixed element sizes (`f32` and the 8-byte `C32`, whose segments are half
//! as long), and compared bit for bit with the same program on a context whose arrays fit one buffer.

use luma::{Array, C32, Context, ContextOptions, PadMode, SplitMode};

fn whole() -> Context {
    Context::with_options(ContextOptions::from_env().split(SplitMode::Off)).expect("a device is available")
}

fn cut(options: ContextOptions) -> Context {
    Context::with_options(options.chunk_bytes(4096).split(SplitMode::Auto)).expect("a device is available")
}

fn bits(v: Vec<f32>) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Programs that read an `f32` array and a `C32` array through shifts and views.
fn programs(ctx: &Context, n: usize) -> Vec<Vec<u32>> {
    let xs: Vec<f32> = (0..n).map(|i| ((i * 37) % 101) as f32 * 0.125 - 5.0).collect();
    let zs: Vec<C32> = (0..n).map(|i| C32::new(((i * 13) % 59) as f32, ((i * 7) % 23) as f32 - 9.0)).collect();
    let x = Array::from_slice_on(ctx, &xs, n).unwrap();
    let z = Array::from_slice_on(ctx, &zs, n).unwrap();
    let shifted = (x.shift(3) + z.shift(2).real()).to_vec().unwrap();
    let flipped = (x.flip(0) - z.flip(0).real()).to_vec().unwrap();
    let padded = (x.pad([(0, 2)], PadMode::Wrap).slice(0, 2..n + 2) * 0.5 + z.shift(1).imag()).to_vec().unwrap();
    let wide = (z.shift(-5) + z.flip(0)).to_vec().unwrap();
    vec![bits(shifted), bits(flipped), bits(padded), wide.iter().flat_map(|c| [c.re.to_bits(), c.im.to_bits()]).collect()]
}

fn check(name: &str, options: ContextOptions) {
    for n in [300, 900, 1500, 5 * 1024 + 17] {
        let want = programs(&whole(), n);
        assert_eq!(programs(&cut(options.clone()), n), want, "{name}, {n} elements");
    }
}

#[test]
fn segments_of_mixed_element_sizes() {
    check("segments", ContextOptions::from_env());
}

#[test]
fn slabs_below_the_segment() {
    for bytes in [256, 1024] {
        check(&format!("slab_bytes {bytes}"), ContextOptions::from_env().slab_bytes(Some(bytes)));
    }
}

#[test]
fn chunks_set_by_chunk_bytes() {
    for chunk in [1024, 2048] {
        for n in [300, 900, 1500] {
            let want = programs(&whole(), n);
            let ctx = Context::with_options(ContextOptions::from_env().chunk_bytes(chunk).split(SplitMode::Auto)).unwrap();
            assert_eq!(programs(&ctx, n), want, "chunk_bytes {chunk}, {n} elements");
        }
    }
}

#[test]
fn slabs_shortened_by_the_memory_budget() {
    for budget in [1 << 14, 1 << 15, 1 << 17] {
        check(&format!("memory_budget {budget}"), ContextOptions::from_env().memory_budget(budget));
    }
}

/// A file of one segment (its length fits one buffer) is streamed: the schedule runs its stores in slabs, and a small budget sets the
/// slab length below the segment without any pin. The stage has a transient (`y`), which the budget bound is set by.
#[test]
fn slabs_shortened_by_the_budget_over_a_file() {
    let path = std::env::temp_dir().join(format!("luma-piece-base-{}", std::process::id()));
    let n = 1000;
    let xs: Vec<f32> = (0..n).map(|i| ((i * 37) % 101) as f32 * 0.125 - 5.0).collect();
    std::fs::write(&path, bytemuck::cast_slice::<f32, u8>(&xs)).unwrap();
    let run = |ctx: &Context| {
        let x = Array::<f32>::open_on(ctx, &path, luma::FileOptions::raw().shape(n)).unwrap();
        // A long chain is cut into several kernels: the cut results are transients of the stage, and the last kernel reads one through
        // shifts and views.
        let w = {
            let mut y = x.clone();
            for k in 0..300 {
                y = (&y * 1.0009 + (k % 5) as f32 * 0.25).abs() - (&y * 0.001);
            }
            (&y * 0.5 + x.shift(3) + x.flip(0) - x.shift(-7)).to_vec().unwrap()
        };
        bits(w)
    };
    let want = run(&whole());
    for budget in [1 << 12, 1 << 13, 1 << 14, 1 << 16] {
        let ctx = cut(ContextOptions::from_env().memory_budget(budget).host_budget(Some(1 << 16)));
        assert_eq!(run(&ctx), want, "memory_budget {budget}");
    }
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(path.with_extension("luma"));
}
