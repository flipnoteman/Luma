//! The break-evens of lazy-site probing (wave 5b-2, COST-MODEL §3.3): how often a call site probes, how many lone forces a lazy site
//! takes before it goes back to eager and how far a site backs off after fruitless probes, derived from what a probe costs and what a
//! site that absorbs gains, on the device's parameters.
//!
//! Whether a consumer comes is not something the model can know when a product is made, so the online machinery of [`super::sites`]
//! stays; only its constants are functions of costs. A site that probes makes one call lazy; if a chain runs in the product's kernel the
//! site stays lazy (and never needs another probe), otherwise the lazy product is forced alone:
//!
//! - **`route_ns`**, the host work of a lazy product forced alone over the eager call;
//! - **`tail_ns`**, where a launch reaches the device when it is recorded: the product starts at its force instead of its call, and
//!   where nothing else is queued behind it the device idles for as long as the host recorded in between, at most the product's own
//!   device time;
//! - **`shift_ns`**, where a launch waits for the batch's submit: the buffer the force takes late shifts the pool order of a loop, and
//!   each launch after it binds other buffers than the iteration before, a bind group each (6cb4672b), which costs about a launch
//!   ([`DeviceParams::launch_ns`]);
//! - **`gain_ns`**, what each call of a site that absorbs saves: the pass over the product that the chain no longer makes, less the
//!   extra host work of absorbing.
//!
//! A probe costs `route + tail + shift`, a lone force at a site that is already lazy `route + tail`. A site that would absorb loses
//! `gain_ns` at every call that it is eager and a site that never does loses the probe's cost at each probe: the two losses are equal
//! where the probe period is `ceil(probe_ns / gain_ns)` calls. A lazy site stops being lazy after the lone forces at which the loss of
//! staying (`alone_ns` each) equals the gain of the absorbing calls it would give up: `1 + gain_ns / alone_ns` in a row (a site that
//! absorbs one call in `n` gains where `n` calls cost less than `gain_ns`, so `n` lone forces in a row say it does not). After a
//! fruitless probe the next waits twice as long, as many times as a probe costs more than the host work it is made of
//! (`log2(probe_ns / route_ns)`): the perturbation and the idle device of one probe are paid for by a longer wait, and the host work
//! alone is not.
//!
//! - **`first_ns`**, the one-off host work of the first lazy product of a site over the eager call: the form lowered, the kernel found,
//!   code the eager route does not run (and, on a call that finds it cold, a page fault a line). The first call of a site is a probe
//!   that waits until a call's gain pays `first_ns` back: it launches at the call, as do the calls after it, until the site has made as
//!   many as the wait (`ceil(first_ns / gain_ns)` rounded up to a power of two less one, at most 7), and then it probes. A site that
//!   gains at once (a product whose lazy kernel saves a pass that costs more than `first_ns` in one call) is lazy at its first call.
//!
//! **The compile of the kernels the lazy route needs** (wave 5b-2, first calls): a chain that runs in the product's kernel changes the programs
//! of everything that reads the product, so the first lazy call of a site finds kernels it has to compile (`ml/train/sgd_small` on wgpu:
//! eight consumers of one product, 0.35 -> 6.7 ms on an RTX 3090, 0.49 -> 8.8 ms on a 3080 Laptop, where `LUMA_FORCE=lazy:off` has none).
//! Which kernels is known only by making the call, so they cannot be built ahead of it; what is known is what a compile costs on this device
//! ([`luma_core::DiskCache::mean_compile_ns`], timed by the backend where it compiles), and it is added to `first_ns`: a site that gains less per call
//! waits for as many calls as pay the compile back before it probes (at most [`MAX_FIRST_WAIT_LOG2`]: the gain is the model's own), and the
//! first probe of a site that finds it has waited too little (the compile was not measured at the site's first call) goes on waiting
//! ([`note`]); a site that has probed has built its lazy route's kernels, and a compile it has paid is not asked again.
//!
//! **Measured** (CPU backend, one thread, callgrind over 1000 calls of a 4x4 product; `cargo test -p luma --lib route_instructions
//! --release -- --ignored`, `K2_MODE=lazy|eager`, `K2_CHAIN=1`): a lazy product forced alone costs 3.6k instructions over the eager call
//! (`LONE_ROUTE_KINSTR`), a chain absorbed into a lazy product 5.8k over the eager product and its separate pass (`ABSORB_KINSTR`); the
//! host's wall time agrees (0.3-0.7 us a probe on the CPU, 0.2-0.6 us on an RTX 3080 Laptop through CUDA). Tail: with 50 us of host
//! work between the call and the force a lazy product that is forced alone costs the product's device time up to those 50 us (RTX 3080
//! Laptop, CUDA: 11 us at 256^3, 34 us at 512^3, 51 us at 1024^3), and with a batch of 64 behind it nothing beyond the host work (0.6 us).
//! Shift: 32 products of 32^3 on wgpu (RTX 3080 Laptop), one lazy and forced alone every 45 iterations: +31 us in the 39 iterations after
//! it, about one submit's worth per launch. The report tests are in `probe_report`.

use super::sites::{Economy, SiteSlot};
use crate::array::Array;
use crate::context::Context;
use crate::jit::cost::{device_ns, Kernel};
use luma_core::{DeviceParams, Release};

/// Thousands of host instructions of a lazy product that is forced alone, over the eager call.
const LONE_ROUTE_KINSTR: f64 = 3.6;
/// Thousands of host-instruction equivalents of the one-off work of the first lazy product of a site over the eager call, cold: 57k
/// instructions more than the eager first call over the five lazy sites of `ml/train/sgd_small` (callgrind, CUDA), which took 41 us of
/// wall (RTX 3090: `LUMA_FORCE=lazy:off` first_ms 0.191 ms against 0.232 ms), 8 us a site; the sites' code is cold at the first call, so the
/// wall of a kinstr there is several of the steady ones. 80 kinstr at H1 = 100 ns is 8 us.
const FIRST_ROUTE_KINSTR: f64 = 80.0;
/// The most a site waits for its first probe, as a log2 of the calls less one: seven calls. The first step of a program (the case timed as
/// `first_ms`) makes a site a few calls; what a loop gains by being lazy from its first call is lost for every call a site waits.
pub(crate) const MAX_FIRST_WAIT_LOG2: u8 = 3;
/// Thousands of host instructions of a chain absorbed into a lazy product, over the eager product and the chain's own launch.
const ABSORB_KINSTR: f64 = 5.8;
/// Thousands of host instructions that a part of a lazy `concat` join costs over writing the join at once (a view, a comparison and a
/// select, the nodes of each, and the conversion: 1.07 us a part at 16 parts on the CPU backend at the default H1).
const CONCAT_PART_KINSTR: f64 = 21.0;

/// The log2 of the calls between two probes of a site whose probes cost `probe_ns` and whose calls would gain `gain_ns`: the period
/// at which the loss of waiting equals the loss of probing, rounded up to a power of two. A site that cannot gain never probes again
/// (the longest period the table counts).
pub(crate) fn period_log2(probe_ns: f64, gain_ns: f64) -> u8 {
    if gain_ns.is_nan() || gain_ns <= 0.0 || !probe_ns.is_finite() {
        return Economy::MAX_PERIOD_LOG2;
    }
    let calls = (probe_ns / gain_ns).ceil().max(1.0);
    if calls >= f64::from(1u32 << Economy::MAX_PERIOD_LOG2) {
        return Economy::MAX_PERIOD_LOG2;
    }
    (calls as u32).next_power_of_two().ilog2() as u8
}

/// A probe of `slot` for a product of `outputs` elements over `k` (asked of every lazy call of the site): what it costs and what the site
/// gains give the site its constants. Nothing happens for a call that is not a probe.
pub(crate) fn note_probe(ctx: &Context, slot: SiteSlot, outputs: f64, k: f64) {
    if slot.is_probe() {
        let economy = product(&ctx.params(), ctx.is_cpu(), outputs, k);
        ctx.jit().sites.set_economy(slot, Economy { first_log2: 0, ..economy });
    }
}

/// The host work of a lazy product forced alone over the eager call, in ns (the model's: [`LONE_ROUTE_KINSTR`]).
fn route_ns(p: &DeviceParams) -> f64 {
    p.host_ns_per_kinstr * LONE_ROUTE_KINSTR
}

/// The economy of a site whose lone force of a product (`outputs` elements over `k`) spent time creating buffers the pool had none idle
/// for since `alloc_before` (a reading of [`super::sites::Sites::alloc_ns`]), when that is more than the model's own lone force: the
/// model prices a lone force at [`route_ns`] (a buffer the pool has idle costs the eager call the same), but the buffer a lazy product
/// takes late, when the pool's idle ones are in use, is one the eager call may not have needed, and a new one costs far more (0.34 ms
/// for 1 MiB on wgpu, an RTX 3080 Laptop, against the 0.4 us of the model). The break-evens of [`product`] over the cost measured: the
/// period at which probing it costs what a call gains, the lone forces a site keeps for the gain, the doublings after a probe that found nothing.
pub(crate) fn lone_force_economy(ctx: &Context, alloc_before: u64, outputs: f64, k: f64) -> Option<Economy> {
    // A context whose state is pinned (a persona, which runs nothing) measures nothing: what it plans does not depend on timing.
    if ctx.gpu_state_pinned() {
        return None;
    }
    let p = ctx.params();
    let alloc_ns = ctx.jit().sites.alloc_ns().saturating_sub(alloc_before) as f64;
    // An allocation shorter than the host work of a lone force is noise the model does not price.
    (alloc_ns >= route_ns(&p)).then(|| priced(&p, ctx.is_cpu(), outputs, k, alloc_ns))
}

/// The elements of the pass a lazy product's kernel saves: its output, and the operands it reads as expressions instead of evaluating them.
fn fused_elems(lhs: &Array<f32>, rhs: &Array<f32>, outputs: f64) -> f64 {
    let fused: usize = [lhs, rhs].iter().filter(|operand| operand.pending().is_some() || operand.structured().is_some()).map(|operand| operand.len()).sum();
    outputs + fused as f64
}

/// The first call of a site of matrix products `lhs` x `rhs` (`outputs` elements over `k`), asked as the probe it was decided to be:
/// what a probe costs, what the site gains and how many calls the one-off work of the lazy route needs to be paid back give the site its
/// constants, and a call that is to wait launches at the call (`true`). Other calls: a probe notes its economy as [`note_probe`] does, and the
/// first probe of the site launches at the call too where the compile of the kernels the lazy route needs, measured since the site's first
/// call, is not paid back yet (the site goes on waiting for as many calls as pay it).
pub(crate) fn note(ctx: &Context, lhs: &Array<f32>, rhs: &Array<f32>, slot: SiteSlot, outputs: f64, k: f64) -> bool {
    let params = ctx.params();
    if !slot.is_first() {
        note_probe(ctx, slot, outputs, k);
        if slot.is_probe()
            && ctx.jit().sites.waits_for_first()
            && let Some(compile_ns) = ctx.hal().disk_cache().mean_compile_ns()
        {
            let wait = first_wait_log2(&params, fused_elems(lhs, rhs, outputs), Some(compile_ns));
            return ctx.jit().sites.defer_probe(slot, wait);
        }
        return false;
    }
    let mut economy = product(&params, ctx.is_cpu(), outputs, k);
    economy.first_log2 = first_wait_log2(&params, fused_elems(lhs, rhs, outputs), ctx.hal().disk_cache().mean_compile_ns());
    ctx.jit().sites.set_economy(slot, economy);
    let waits = economy.first_log2 > 0 && ctx.jit().sites.waits_for_first();
    if waits {
        ctx.jit().sites.note_deferred(slot);
    }
    waits
}

/// The economy of a site whose products are `outputs` elements over a contraction of `k`, on a device that executes on the host's own
/// threads (`on_host`: a software device, whose launch runs the kernel before it returns, so that a late launch overlaps nothing and
/// has no tail) or beside it.
pub(crate) fn product(p: &DeviceParams, on_host: bool, outputs: f64, k: f64) -> Economy {
    priced(p, on_host, outputs, k, 0.0)
}

/// [`product`] for a lone force that took `extra_ns` more than the model's `route_ns` (see [`lone_force_economy`]).
fn priced(p: &DeviceParams, on_host: bool, outputs: f64, k: f64, extra_ns: f64) -> Economy {
    let model_ns = route_ns(p);
    let route_ns = model_ns + extra_ns;
    // The product's own device time, with a square product's sides: `4 (mn + k (m + n))` bytes and `2 k mn` operations.
    let side = outputs.sqrt();
    let tail_ns = match p.release {
        Release::AtRecord if on_host => 0.0,
        Release::AtRecord => device_ns(p, &Kernel::flat(4.0 * (outputs + 2.0 * k * side), 2.0 * k * outputs, outputs)),
        Release::AtFlush => 0.0,
    };
    let alone_ns = route_ns + tail_ns;
    // The probe's perturbation lasts the launches of the calls that follow it, one bind group each, until the site probes again: the
    // period it solves for (see `shifted`).
    let saved_ns = device_ns(p, &Kernel::flat(8.0 * outputs, 3.0 * outputs, f64::INFINITY));
    let gain_ns = saved_ns - p.host_ns_per_kinstr * ABSORB_KINSTR;
    let (period, probe_ns) = match p.release {
        Release::AtRecord => (period_log2(alone_ns, gain_ns), alone_ns),
        Release::AtFlush => shifted(p, route_ns, gain_ns),
    };
    let first_log2 = first_wait_log2(p, outputs, None);
    let alone_limit = if gain_ns > 0.0 { (1.0 + gain_ns / alone_ns).ceil().min(255.0) as u8 } else { 1 };
    let max_backoff = ((probe_ns / model_ns).log2().ceil().max(0.0) as u8).min(Economy::MAX_BACKOFF);
    Economy { period_log2: period, first_log2, alone_limit, max_backoff }
}

/// The log2 of the calls (plus one) a site waits for its first probe, for products whose lazy kernel saves the pass over `elems` elements
/// (the output, and an operand that is an expression it reads instead of evaluating first): the one-off work of the lazy route over what
/// each call gains, rounded up to a power of two, and at most [`MAX_FIRST_WAIT_LOG2`]. The one-off is [`FIRST_ROUTE_KINSTR`] of host work
/// and, where the backend has timed what compiling a kernel takes (`compile_ns`), a compile (the kernels the route needs that the eager one
/// does not have). A call's gain here is the model's own, which a lazy product's kernel can exceed in ways it does not see (`ml/classic/logreg`
/// gains 125 us a call where the model says 5), so that a site the model says cannot gain is still probed once, after the calls of a loop that
/// has gone on for a while: what a longer wait would save is the compile, and what it would cost is every call a site that does gain waits.
fn first_wait_log2(p: &DeviceParams, elems: f64, compile_ns: Option<f64>) -> u8 {
    let saved_ns = device_ns(p, &Kernel::flat(8.0 * elems, 3.0 * elems, f64::INFINITY));
    let gain_ns = saved_ns - p.host_ns_per_kinstr * ABSORB_KINSTR;
    let one_off_ns = p.host_ns_per_kinstr * FIRST_ROUTE_KINSTR + compile_ns.unwrap_or(0.0);
    period_log2(one_off_ns, gain_ns).min(MAX_FIRST_WAIT_LOG2)
}

/// The period and the probe cost of a site on a device that releases launches at the flush: a probe shifts the pool order for the
/// `period` calls after it, a bind group each, so the period solves `period * gain = route + period * rebind` and the site probes only
/// where a call's gain exceeds the bind group it costs the calls after the probe. A bind group costs about what a launch costs the
/// stream, [`DeviceParams::launch_ns`], and not `submit_ns`, the host's cost of recording a launch whose bind group is cached (128 ns on
/// an RTX 3080 Laptop through wgpu, where a launch is 2.2 us): with `submit_ns` every product of `ml/train/sgd_small` (16384 outputs)
/// probed every second call, and the lone forces shifted the pool order of the step: median 0.317 ms against 0.287 with every product
/// launched at its call (RTX 3080 Laptop, wgpu), 0.5.2 0.286.
fn shifted(p: &DeviceParams, route_ns: f64, gain_ns: f64) -> (u8, f64) {
    let rebind_ns = p.launch_ns();
    let net_ns = gain_ns - rebind_ns;
    let log2 = period_log2(route_ns, net_ns);
    (log2, route_ns + rebind_ns * f64::from(1u32 << log2))
}

/// The log2 of the calls between two probes of a `concat` call site (see `jit::stack::ConcatSites`) whose joins are `bytes` long and
/// `parts` parts: a probe makes the join lazy (the chain of views and selects of each part) instead of writing it at once, and a join
/// that a reader fuses saves the pass that writes it (its launch and the bytes it writes and the reader reads again) against the lazy
/// expression's extra work, `lazy_ns` over the whole join.
pub(crate) fn concat(p: &DeviceParams, parts: usize, bytes: f64, lazy_ns: f64, launch_ns: f64) -> u8 {
    let probe_ns = parts as f64 * p.host_ns_per_kinstr * CONCAT_PART_KINSTR;
    let gain_ns = launch_ns + device_ns(p, &Kernel::flat(2.0 * bytes, 0.0, f64::INFINITY)) - lazy_ns;
    period_log2(probe_ns, gain_ns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lone_force_that_took_a_buffer_far_dearer_than_the_model_prices_probes_less_and_keeps_fewer_lone_forces() {
        let p = DeviceParams::TEST;
        let outputs = 1e6;
        let model = product(&p, false, outputs, 64.0);
        // The model's own lone force, and a buffer of 0.34 ms against the product's gain a call.
        assert_eq!(priced(&p, false, outputs, 64.0, 0.0), model);
        let dear = priced(&p, false, outputs, 64.0, 340_000.0);
        assert!(dear.period_log2 > model.period_log2 && dear.alone_limit < model.alone_limit && dear.max_backoff >= model.max_backoff, "{dear:?} {model:?}");
        assert!(dear.alone_limit <= 2, "{dear:?}");
        assert!(priced(&p, false, outputs, 64.0, 3_400.0).period_log2 <= dear.period_log2);
    }

    #[test]
    fn a_site_that_cannot_gain_never_probes_again() {
        assert_eq!(period_log2(1000.0, 0.0), Economy::MAX_PERIOD_LOG2);
        assert_eq!(period_log2(1000.0, -5.0), Economy::MAX_PERIOD_LOG2);
        assert_eq!(period_log2(1000.0, f64::NAN), Economy::MAX_PERIOD_LOG2);
    }

    #[test]
    fn the_period_is_the_probe_cost_over_the_gain_rounded_up_to_a_power_of_two() {
        assert_eq!(period_log2(1000.0, 1000.0), 0);
        assert_eq!(period_log2(1000.0, 4000.0), 0, "a probe cheaper than a call's gain probes every call");
        assert_eq!(period_log2(1000.0, 400.0), 2, "3 calls round up to 4");
        assert_eq!(period_log2(1000.0, 250.0), 2);
        assert_eq!(period_log2(1000.0, 249.0), 3);
        assert_eq!(period_log2(1e12, 1.0), Economy::MAX_PERIOD_LOG2);
    }

    #[test]
    fn a_site_waits_for_its_first_probe_until_the_one_off_work_of_the_lazy_route_is_paid_back() {
        let p = DeviceParams::TEST;
        let mut last = u8::MAX;
        for outputs in [1e2, 1e3, 1e4, 1e5, 1e6, 1e7] {
            let first = product(&p, false, outputs, 64.0).first_log2;
            assert!(first <= last, "{outputs} outputs: {first} after {last}");
            last = first;
        }
        assert!(last < MAX_FIRST_WAIT_LOG2, "a product of 1e7 outputs does not wait the longest");
        assert_eq!(product(&p, false, 4.0, 8.0).first_log2, MAX_FIRST_WAIT_LOG2, "a product that cannot gain waits the longest, and is probed then");
        // An operand that is an expression adds the pass its kernel saves by reading it.
        assert!(first_wait_log2(&p, 4.0 + 1e7, None) < first_wait_log2(&p, 4.0, None));
    }

    #[test]
    fn a_site_waits_for_the_calls_that_pay_back_the_compile_of_the_kernels_of_its_lazy_route() {
        let p = DeviceParams::TEST;
        // A product that gains much per call pays the host work at once; a compile (1 ms: a pipeline of wgpu) is paid by more calls.
        let big = 1e7;
        assert_eq!(first_wait_log2(&p, big, None), 0);
        let priced = first_wait_log2(&p, big, Some(1e6));
        assert!(priced > 0, "{priced}");
        // The wait grows with the compile and shrinks with what a call gains, and is never longer than the first wait ever was.
        let (dear, cheap_product) = (first_wait_log2(&p, big, Some(1e8)), first_wait_log2(&p, big * 100.0, Some(1e6)));
        assert!(dear >= priced && cheap_product <= priced, "{dear} {priced} {cheap_product}");
        assert_eq!(first_wait_log2(&p, 16.0, Some(1e9)), MAX_FIRST_WAIT_LOG2);
    }

    #[test]
    fn a_bigger_product_gains_more_and_probes_no_less_often() {
        let p = DeviceParams::TEST;
        let mut last = u8::MAX;
        for outputs in [1e2, 1e3, 1e4, 1e5, 1e6, 1e7] {
            let period = product(&p, false, outputs, 64.0).period_log2;
            assert!(period <= last, "{outputs} outputs: {period} after {last}");
            last = period;
        }
    }

    #[test]
    fn a_join_of_more_parts_costs_more_to_probe_and_probes_less_often() {
        let p = DeviceParams::TEST;
        let periods: Vec<u8> = [2usize, 8, 32, 128].iter().map(|&parts| concat(&p, parts, 4e6, 0.0, p.submit_ns)).collect();
        assert!(periods.windows(2).all(|w| w[0] <= w[1]), "{periods:?}");
    }

    #[test]
    fn a_device_that_releases_at_the_flush_probes_only_where_a_call_gains_more_than_a_bind_group() {
        let mut p = DeviceParams::TEST;
        p.release = Release::AtFlush;
        // 1e3 outputs: the saved pass is far under a submit.
        assert_eq!(product(&p, false, 1e3, 64.0).period_log2, Economy::MAX_PERIOD_LOG2);
        // Outputs whose saved pass is several submits: it probes, and backs off more than where probes do not shift anything.
        let big = product(&p, false, 1e7, 64.0);
        assert!(big.period_log2 < Economy::MAX_PERIOD_LOG2, "{big:?}");
        p.release = Release::AtRecord;
        assert!(product(&p, false, 1e7, 64.0).max_backoff >= 1);
    }

    #[test]
    fn a_device_whose_launch_call_is_cheap_but_whose_launch_is_not_does_not_probe_small_products() {
        // The numbers an RTX 3080 Laptop measured through wgpu: a launch call costs the host 128 ns where its bind group is cached, and a
        // launch 2.2 us in the stream; a bind group made after the pool order shifted costs about the second.
        let mut p = DeviceParams::TEST;
        p.release = Release::AtFlush;
        p.host_ns_per_kinstr = 117.9;
        p.submit_ns = 128.6;
        p.gap_ns = 1500.0;
        p.kernel_floor_ns = 705.0;
        p.dram_gbs = 337.8;
        assert!((p.launch_ns() - 2205.0).abs() < 1.0);
        for outputs in [640.0, 2560.0, 5120.0, 16384.0] {
            let economy = product(&p, false, outputs, 256.0);
            assert_eq!(economy.period_log2, Economy::MAX_PERIOD_LOG2, "{outputs} outputs gain less than the bind group a probe shifts: {economy:?}");
        }
    }

    #[test]
    fn a_launch_that_runs_on_the_host_has_no_tail() {
        let p = DeviceParams::TEST;
        let beside = product(&p, false, 1e6, 1024.0);
        let inline = product(&p, true, 1e6, 1024.0);
        assert!(inline.alone_limit > beside.alone_limit && inline.period_log2 <= beside.period_log2, "{inline:?} {beside:?}");
    }

    #[test]
    fn a_site_that_gains_more_per_call_gives_up_after_more_lone_forces() {
        let p = DeviceParams::TEST;
        let limits: Vec<u8> = [1e5, 1e6, 1e7].iter().map(|&outputs| product(&p, false, outputs, 8.0).alone_limit).collect();
        assert!(limits.windows(2).all(|w| w[0] <= w[1]), "{limits:?}");
        assert_eq!(product(&p, false, 4.0, 8.0).alone_limit, 1, "a product that cannot gain stops being lazy at its first lone force");
    }
}
