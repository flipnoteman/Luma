//! The SIFT pipeline: octaves of blurred images, keypoint detection and descriptors on the device.

use crate::array::Array;
use crate::builtin::Builtin;
use crate::context::RawArg;
use crate::ops::{fold_workgroups, Outcome};
use crate::shape::Shape;
use crate::vision::{invalid, Kernel as Any, Keypoints, plane, tile_grid, to_u32};

use super::{BORDER, Kernel, ORI_GROUPS};
use super::super::{Kernel as Descriptors, resize};

/// A Gaussian filter as ArrayFire builds them: `min(round(6 sigma + 1) | 1, 31)` taps.
fn gauss_taps(sigma: f32) -> Vec<f32> {
    let len = ((sigma * 6.0 + 1.0).round() as usize | 1).min(31);
    let sigma = f64::from(sigma);
    let mut taps: Vec<f32> = (0..len)
        .map(|i| {
            let x = i as i32 - (len as i32 - 1) / 2;
            (1.0 / (2.0 * std::f64::consts::PI * sigma * sigma).sqrt() * (-f64::from(x * x) / (2.0 * sigma * sigma)).exp()) as f32
        })
        .collect();
    let sum: f32 = taps.iter().sum();
    for t in &mut taps {
        *t /= sum;
    }
    taps
}

/// One octave of the detection: its pyramid and the number of oriented points.
struct Octave {
    stack: Array<f32>,
    dims: [usize; 2],
    oriented: [Array<f32>; 2],
    oriented_layer: Array<u32>,
    oriented_resp: Array<f32>,
    oriented_size: Array<f32>,
    oriented_ori: Array<f32>,
    max_oriented: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    image: &Array<f32>,
    gloh: bool,
    n_layers: u32,
    contrast_thr: f32,
    edge_thr: f32,
    init_sigma: f32,
    double_input: bool,
    img_scale: f32,
    feature_ratio: f32,
) -> Outcome<Option<(Keypoints, Array<f32>)>> {
    let name = if gloh { "gloh" } else { "sift" };
    let ctx = image.context();
    let [h, w] = plane(image, name)?;
    if h < 15 || w < 15 {
        return Err(invalid(format!("{name} takes an image of at least 15 x 15, got {h} x {w}")));
    }
    if n_layers == 0 {
        return Err(invalid(format!("{name}: n_layers is 0")));
    }
    let valid = |v: f32, min: f32| v.is_finite() && v > min;
    if !valid(contrast_thr, 0.0) || !(edge_thr.is_finite() && edge_thr >= 1.0) || !valid(init_sigma, 0.5) || !valid(img_scale, 0.0) || !valid(feature_ratio, 0.0) {
        return Err(invalid(format!(
            "{name}: contrast_thr {contrast_thr} and intensity_scale {img_scale} and feature_ratio {feature_ratio} must be positive, edge_thr {edge_thr} at least 1, init_sigma {init_sigma} above 0.5"
        )));
    }
    image.storage()?;
    let nl = n_layers as usize;
    let layers = nl + 3;
    let mut min_dim = h.min(w);
    if double_input {
        min_dim *= 2;
    }
    let n_octaves = ((min_dim as f64).ln() / 2f64.ln()).floor() as i64 - 2;
    if n_octaves < 1 {
        return Ok(None);
    }
    let n_octaves = n_octaves as usize;
    let (ih, iw) = if double_input { (2 * h, 2 * w) } else { (h, w) };
    // Gaussian filters: the one of the initial image and one per layer.
    let init_s = if double_input { (init_sigma * init_sigma - 0.25 * 4.0).sqrt().max(0.1) } else { (init_sigma * init_sigma - 0.25).sqrt().max(0.1) };
    let k = 2f32.powf(1.0 / n_layers as f32);
    let mut sig = vec![init_sigma; layers];
    for (i, v) in sig.iter_mut().enumerate().skip(1) {
        let prev = k.powf((i - 1) as f32) * init_sigma;
        let total = prev * k;
        *v = (total * total - prev * prev).sqrt();
    }
    let mut tap_arrays: Vec<(Array<f32>, u32)> = Vec::new();
    for s in std::iter::once(init_s).chain(sig.iter().skip(1).copied()) {
        let taps = gauss_taps(s);
        let len = taps.len();
        tap_arrays.push((Array::from_slice_on(ctx, &taps, Shape::from(len))?, len as u32));
    }
    let launch = |kernel: Kernel| ctx.builtin(Builtin::Vision(Any::Descriptors(Descriptors::Sift(kernel))), "f32");
    // One pass of the blur from `src` (at `so`) to `dst` (at `dofs`) with the taps `tap`.
    let blur_pass = |axis: u8, src: &Array<f32>, so: usize, dst: &Array<f32>, dofs: usize, dims: [usize; 2], tap: usize| -> Outcome<()> {
        let (sp, sb) = src.ready()?;
        let (dp, db) = dst.ready()?;
        let (tp, tb) = tap_arrays[tap].0.ready()?;
        let len = tap_arrays[tap].1;
        let params = [to_u32(dims[0], "height")?, to_u32(dims[1], "width")?, to_u32(so, "offset")?, to_u32(dofs, "offset")?, len / 2, len, 0, 0];
        let kernel = launch(Kernel::Blur { axis })?;
        let args = [RawArg::read(sp.buffer(), sb), RawArg::write(dp.buffer(), db), RawArg::read(tp.buffer(), tb), RawArg::Uniform(bytemuck::bytes_of(&params))];
        ctx.launch(&kernel, tile_grid(ctx, params[0].div_ceil(32), params[1].div_ceil(8))?, [params[0], params[1], 1], &args)?;
        Ok(())
    };
    // Dimensions of the octaves and their stacks.
    let mut dims: Vec<[usize; 2]> = Vec::with_capacity(n_octaves);
    for o in 0..n_octaves {
        dims.push(if o == 0 { [ih, iw] } else { [dims[o - 1][0] / 2, dims[o - 1][1] / 2] });
    }
    let first_stack = Array::<f32>::alloc(ctx, Shape::from([dims[0][0], dims[0][1], layers]))?;
    let tmp = Array::<f32>::alloc(ctx, Shape::from(dims[0]))?;
    // The initial image: resize, then both passes of the blur into plane 0.
    if double_input {
        let big = Array::<f32>::alloc(ctx, Shape::from([ih, iw]))?;
        resize::launch(image, [h, w], &big, [ih, iw])?;
        blur_pass(0, &big, 0, &tmp, 0, [ih, iw], 0)?;
    } else {
        blur_pass(0, image, 0, &tmp, 0, [ih, iw], 0)?;
    }
    blur_pass(1, &tmp, 0, &first_stack, 0, [ih, iw], 0)?;
    // Pyramid.
    let mut stacks: Vec<Array<f32>> = vec![first_stack];
    for o in 0..n_octaves {
        let [oh, ow] = dims[o];
        if o > 0 {
            let stack = Array::<f32>::alloc(ctx, Shape::from([oh, ow, layers]))?;
            let prev = &stacks[o - 1];
            resize::launch_at(prev, nl * dims[o - 1][0] * dims[o - 1][1], dims[o - 1], &stack, 0, [oh, ow])?;
            stacks.push(stack);
        }
        let plane_len = oh * ow;
        for l in 1..layers {
            blur_pass(0, &stacks[o], (l - 1) * plane_len, &tmp, 0, [oh, ow], l)?;
            blur_pass(1, &tmp, 0, &stacks[o], l * plane_len, [oh, ow], l)?;
        }
    }
    // Detection.
    let counters = Array::<u32>::zeros_on(ctx, Shape::from(4 * n_octaves))?;
    let fix = (65536.0 * img_scale).clamp(1.0, 16_777_216.0);
    let mut octaves: Vec<Option<Octave>> = Vec::new();
    for o in 0..n_octaves {
        let [oh, ow] = dims[o];
        if oh < 2 * BORDER as usize + 1 || ow < 2 * BORDER as usize + 1 {
            octaves.push(None);
            continue;
        }
        let max_feat = ((oh * ow) as f32 * feature_ratio).ceil() as usize;
        let max_feat = max_feat.max(1);
        let plane_len = to_u32(oh * ow, "octave size")?;
        if (layers as u64 + 1) * u64::from(plane_len) >= u64::from(u32::MAX) {
            return Err(invalid("sift: the image is too large for the 32-bit locations of its extrema"));
        }
        let max_oriented = 3 * max_feat;
        let cand_pos = Array::<u32>::alloc(ctx, Shape::from(max_feat))?;
        let cand_layer = Array::<u32>::alloc(ctx, Shape::from(max_feat))?;
        let table_len = (2 * max_feat).next_power_of_two().max(64);
        let table = Array::<u32>::zeros_on(ctx, Shape::from(table_len))?;
        let int_x = Array::<f32>::alloc(ctx, Shape::from(max_feat))?;
        let int_y = Array::<f32>::alloc(ctx, Shape::from(max_feat))?;
        let int_l = Array::<u32>::alloc(ctx, Shape::from(max_feat))?;
        let int_r = Array::<f32>::alloc(ctx, Shape::from(max_feat))?;
        let int_z = Array::<f32>::alloc(ctx, Shape::from(max_feat))?;
        let or_x = Array::<f32>::alloc(ctx, Shape::from(max_oriented))?;
        let or_y = Array::<f32>::alloc(ctx, Shape::from(max_oriented))?;
        let or_l = Array::<u32>::alloc(ctx, Shape::from(max_oriented))?;
        let or_r = Array::<f32>::alloc(ctx, Shape::from(max_oriented))?;
        let or_z = Array::<f32>::alloc(ctx, Shape::from(max_oriented))?;
        let or_o = Array::<f32>::alloc(ctx, Shape::from(max_oriented))?;
        {
            let (g_pin, g_bytes) = stacks[o].ready()?;
            let (cp_pin, cp_bytes) = cand_pos.ready()?;
            let (cl_pin, cl_bytes) = cand_layer.ready()?;
            let (ct_pin, ct_bytes) = counters.ready()?;
            let (tb_pin, tb_bytes) = table.ready()?;
            let (ix_pin, ix_bytes) = int_x.ready()?;
            let (iy_pin, iy_bytes) = int_y.ready()?;
            let (il_pin, il_bytes) = int_l.ready()?;
            let (ir_pin, ir_bytes) = int_r.ready()?;
            let (iz_pin, iz_bytes) = int_z.ready()?;
            let (ox_pin, ox_bytes) = or_x.ready()?;
            let (oy_pin, oy_bytes) = or_y.ready()?;
            let (ol_pin, ol_bytes) = or_l.ready()?;
            let (or_pin, or_bytes) = or_r.ready()?;
            let (oz_pin, oz_bytes) = or_z.ready()?;
            let (oo_pin, oo_bytes) = or_o.ready()?;
            let (hh, ww, mf) = (to_u32(oh, "height")?, to_u32(ow, "width")?, to_u32(max_feat, "feature limit")?);
            // Extrema.
            let params = [hh, ww, n_layers, mf, (0.5 * contrast_thr / n_layers as f32).to_bits(), plane_len, 4 * o as u32, 0];
            let kernel = launch(Kernel::Extrema)?;
            let args = [
                RawArg::read(g_pin.buffer(), g_bytes),
                RawArg::write(cp_pin.buffer(), cp_bytes),
                RawArg::write(cl_pin.buffer(), cl_bytes),
                RawArg::write(ct_pin.buffer(), ct_bytes),
                RawArg::Uniform(bytemuck::bytes_of(&params)),
            ];
            ctx.launch(&kernel, tile_grid(ctx, (hh - 2 * BORDER).div_ceil(32), (ww - 2 * BORDER).div_ceil(8))?, [hh, ww, 1], &args)?;
            // Interpolation.
            let params = [
                hh,
                ww,
                n_layers,
                mf,
                o as u32,
                4 * o as u32,
                4 * o as u32 + 1,
                to_u32(table_len - 1, "table")?,
                contrast_thr.to_bits(),
                edge_thr.to_bits(),
                init_sigma.to_bits(),
                img_scale.to_bits(),
                plane_len,
                0,
                0,
                0,
            ];
            let kernel = launch(Kernel::Interp)?;
            let args = [
                RawArg::read(g_pin.buffer(), g_bytes),
                RawArg::read(cp_pin.buffer(), cp_bytes),
                RawArg::read(cl_pin.buffer(), cl_bytes),
                RawArg::write(ct_pin.buffer(), ct_bytes),
                RawArg::write(tb_pin.buffer(), tb_bytes),
                RawArg::write(ix_pin.buffer(), ix_bytes),
                RawArg::write(iy_pin.buffer(), iy_bytes),
                RawArg::write(il_pin.buffer(), il_bytes),
                RawArg::write(ir_pin.buffer(), ir_bytes),
                RawArg::write(iz_pin.buffer(), iz_bytes),
                RawArg::Uniform(bytemuck::bytes_of(&params)),
            ];
            ctx.launch(&kernel, fold_workgroups(ctx, mf.div_ceil(256))?, [mf, 1, 1], &args)?;
            // Orientation.
            let params = [hh, ww, n_layers, mf, o as u32, 4 * o as u32 + 1, 4 * o as u32 + 2, to_u32(max_oriented, "feature limit")?, fix.to_bits(), u32::from(double_input), plane_len, 0];
            let kernel = launch(Kernel::Orient)?;
            let args = [
                RawArg::read(g_pin.buffer(), g_bytes),
                RawArg::read(ix_pin.buffer(), ix_bytes),
                RawArg::read(iy_pin.buffer(), iy_bytes),
                RawArg::read(il_pin.buffer(), il_bytes),
                RawArg::read(ir_pin.buffer(), ir_bytes),
                RawArg::read(iz_pin.buffer(), iz_bytes),
                RawArg::write(ct_pin.buffer(), ct_bytes),
                RawArg::write(ox_pin.buffer(), ox_bytes),
                RawArg::write(oy_pin.buffer(), oy_bytes),
                RawArg::write(ol_pin.buffer(), ol_bytes),
                RawArg::write(or_pin.buffer(), or_bytes),
                RawArg::write(oz_pin.buffer(), oz_bytes),
                RawArg::write(oo_pin.buffer(), oo_bytes),
                RawArg::Uniform(bytemuck::bytes_of(&params)),
            ];
            let groups = mf.min(ORI_GROUPS);
            ctx.launch(&kernel, [groups, 1, 1], [groups * 256, 1, 1], &args)?;
        }
        octaves.push(Some(Octave { stack: stacks[o].clone(), dims: dims[o], oriented: [or_x, or_y], oriented_layer: or_l, oriented_resp: or_r, oriented_size: or_z, oriented_ori: or_o, max_oriented }));
    }
    // The only synchronization: the numbers of oriented points.
    let counts = counters.to_vec()?;
    let n_or: Vec<usize> = octaves.iter().enumerate().map(|(o, oc)| oc.as_ref().map_or(0, |oc| (counts[4 * o + 2] as usize).min(oc.max_oriented))).collect();
    let total: usize = n_or.iter().sum();
    if total == 0 {
        return Ok(None);
    }
    let desc_len = if gloh { 272 } else { 128 };
    let out_x = Array::<f32>::alloc(ctx, Shape::from(total))?;
    let out_y = Array::<f32>::alloc(ctx, Shape::from(total))?;
    let out_s = Array::<f32>::alloc(ctx, Shape::from(total))?;
    let out_o = Array::<f32>::alloc(ctx, Shape::from(total))?;
    let out_z = Array::<f32>::alloc(ctx, Shape::from(total))?;
    let out_d = Array::<f32>::alloc(ctx, Shape::from([desc_len, total]))?;
    {
        let (ox_pin, ox_bytes) = out_x.ready()?;
        let (oy_pin, oy_bytes) = out_y.ready()?;
        let (os_pin, os_bytes) = out_s.ready()?;
        let (oo_pin, oo_bytes) = out_o.ready()?;
        let (oz_pin, oz_bytes) = out_z.ready()?;
        let (od_pin, od_bytes) = out_d.ready()?;
        let mut offset = 0usize;
        for (o, oc) in octaves.iter().enumerate() {
            let Some(oc) = oc else { continue };
            let n = n_or[o];
            if n == 0 {
                continue;
            }
            let (g_pin, g_bytes) = oc.stack.ready()?;
            let (x_pin, x_bytes) = oc.oriented[0].ready()?;
            let (y_pin, y_bytes) = oc.oriented[1].ready()?;
            let (l_pin, l_bytes) = oc.oriented_layer.ready()?;
            let (r_pin, r_bytes) = oc.oriented_resp.ready()?;
            let (z_pin, z_bytes) = oc.oriented_size.ready()?;
            let (o_pin, o_bytes) = oc.oriented_ori.ready()?;
            let mut scale = 1.0 / (1u32 << o) as f32;
            if double_input {
                scale *= 2.0;
            }
            let [oh, ow] = oc.dims;
            let params = [to_u32(oh, "height")?, to_u32(ow, "width")?, to_u32(n, "count")?, to_u32(offset, "count")?, scale.to_bits(), fix.to_bits(), to_u32(oh * ow, "octave size")?, 0];
            let kernel = launch(Kernel::Describe { gloh })?;
            let args = [
                RawArg::read(g_pin.buffer(), g_bytes),
                RawArg::read(x_pin.buffer(), x_bytes),
                RawArg::read(y_pin.buffer(), y_bytes),
                RawArg::read(l_pin.buffer(), l_bytes),
                RawArg::read(r_pin.buffer(), r_bytes),
                RawArg::read(z_pin.buffer(), z_bytes),
                RawArg::read(o_pin.buffer(), o_bytes),
                RawArg::write(ox_pin.buffer(), ox_bytes),
                RawArg::write(oy_pin.buffer(), oy_bytes),
                RawArg::write(os_pin.buffer(), os_bytes),
                RawArg::write(oo_pin.buffer(), oo_bytes),
                RawArg::write(oz_pin.buffer(), oz_bytes),
                RawArg::write(od_pin.buffer(), od_bytes),
                RawArg::Uniform(bytemuck::bytes_of(&params)),
            ];
            let count = params[2];
            ctx.launch(&kernel, fold_workgroups(ctx, count)?, [count * 256, 1, 1], &args)?;
            offset += n;
        }
    }
    Ok(Some((Keypoints { x: out_x, y: out_y, score: out_s, orientation: out_o, size: out_z }, out_d)))
}
