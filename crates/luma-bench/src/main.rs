//! `luma-bench`: workload benchmark suites for Luma.
//!
//! ```text
//! cargo run --release -p luma-bench -- [--quick] [--suite ml,cfd,...] [--only <substring>|<case>$] [--json out.jsonl] [--iters N]
//!                                      [--list-groups] [--group suite/group,...] [--warm] [--tune]
//! ```
//!
//! `--only` picks a group by `suite/group` and a case by `suite/group/case` or `group/case` (any substring of the full name
//! picks cases inside a group that is selected); a run whose `--only` / `--group` selects no case exits 3.
//! `--list-groups` prints the units (`suite/group`, or the `suite/prefix` of a case outside any group) of the selected suites,
//! one per line, and runs nothing; `--group` runs only those units; `--warm` keeps the GPU busy for 250 ms before the context opens (so that a calibration measures a warm GPU) and 400 ms after.
//! `tools/benchab.sh` uses them to alternate two binaries unit by unit.
//!
//! `--persona <name>` opens the plan-only null backend of a device persona (`luma::Persona`) instead of a device: nothing runs, results are
//! not verified, and cases whose control flow reads device data run a fixed number of loop steps. `--counters <path>` writes the event counters
//! (`luma::Counter`) of each case's first four calls as JSONL instead of timing it; `tools/perfsnap` runs both with and without
//! `LUMA_BENCH_DECISIONS`, in separate processes.
//!
//! `--tune` runs the selected cases inside `Context::tune` (the tuning file of W4-U7 is written to the cache dir).
//!
//! `--iters N` times every selected case with exactly N calls (no calibration, no profile run); it is for
//! `tools/hosttime`, which counts instructions under callgrind.
//!
//! `LUMA_BENCH_DECISIONS=<path>` also writes the planner's decisions of every case as JSONL, cold and
//! warm, after the timed runs (pinned `LUMA_CALIBRATE=0`, `LUMA_TELEMETRY=off`); `tools/decisiondiff`
//! compares two such files.
//!
//! `LUMA_BENCH_LOG=1` prints luma's debug log on stderr (`luma: compiled ...` per generated kernel, `luma: loaded ...` per kernel the
//! structural kernel index loaded without generating it).
//!
//! The backend comes from the environment (`LUMA_BACKEND=cuda|wgpu|metal|cpu`, `LUMA_DEVICE`).
//! Every case is verified against a host reference before it is timed. `tools/benchcmp.py A B`
//! compares two JSON files and flags regressions; `tools/benchref.sh` runs a luma ref through
//! the GPU queue.

#[macro_use]
mod verify;
mod harness;
mod null;
mod suites;

/// `LUMA_BENCH_LOG=debug`: the debug log of luma (which kernels were generated, which were loaded by the structural index) on stderr.
struct StderrLog;

impl log::Log for StderrLog {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.target().starts_with("luma")
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            eprintln!("{}", record.args());
        }
    }

    fn flush(&self) {}
}

use luma::*;

fn main() {
    if std::env::var_os("LUMA_BENCH_LOG").is_some() {
        let _ = log::set_logger(&StderrLog);
        log::set_max_level(log::LevelFilter::Debug);
    }
    let mut quick = false;
    let mut only = None;
    let mut json = None;
    let mut suites: Option<Vec<String>> = None;
    let mut iters: Option<usize> = None;
    let mut groups: Option<Vec<String>> = None;
    let mut list_groups = false;
    let mut warm = false;
    let mut tune = false;
    let mut persona: Option<luma::Persona> = None;
    let mut counters: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--quick" => quick = true,
            "--only" => only = args.next(),
            "--json" => json = args.next(),
            "--suite" => suites = args.next().map(|s| s.split(',').map(str::to_string).collect()),
            "--iters" => iters = Some(args.next().and_then(|v| v.parse().ok()).filter(|n| *n > 0).expect("--iters takes a positive integer")),
            "--list-groups" => list_groups = true,
            "--warm" => warm = true,
            "--tune" => tune = true,
            "--persona" => {
                let name = args.next().unwrap_or_default();
                persona = Some(luma::Persona::parse(&name).unwrap_or_else(|| {
                    eprintln!("unknown persona {name:?}; one of: {}", luma::Persona::ALL.map(luma::Persona::name).join(", "));
                    std::process::exit(2);
                }));
            }
            "--skip-null-excluded" => null::apply_everywhere(),
            "--counters" => counters = Some(args.next().expect("--counters takes a path")),
            "--group" => groups = args.next().map(|s| s.split(',').map(str::to_string).collect()),
            "--list" => {
                for (name, _) in suites::ALL {
                    println!("{name}");
                }
                return;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    let decisions = std::env::var("LUMA_BENCH_DECISIONS").ok().filter(|p| !p.is_empty());
    if decisions.is_some() {
        // Pinned, so that choices near a threshold cannot flip between two runs being compared.
        // SAFETY: nothing else runs yet (no threads have been started).
        unsafe {
            std::env::set_var("LUMA_CALIBRATE", "0");
            std::env::set_var("LUMA_TELEMETRY", "off");
        }
    }
    if warm && !list_groups {
        // Before the real context opens, so that a calibration it makes (an empty cache dir) measures a GPU at its working clocks.
        let ctx = Context::with_options(ContextOptions::from_env().calibrate(false)).expect("no device");
        harness::warm_gpu(&ctx, 250);
    }
    let mut options = ContextOptions::from_env();
    if let Some(persona) = persona {
        // Nothing runs: no result to verify, and a kernel asked for ahead is built where it is asked for.
        verify::disable();
        options = options.persona(persona).synchronous_builds(true);
    }
    harness::set_options(options);
    let ctx = Context::with_options(options).expect("no device");
    let banner = format!("luma-bench: backend {:?}, device {}, quick {quick}", ctx.backend(), ctx.device_name());
    if list_groups {
        eprintln!("{banner}");
    } else {
        println!("{banner}");
    }
    if decisions.is_some() || counters.is_some() {
        // Whether `eval` postpones follows how busy the GPU is, so which steps fuse into one kernel
        // would follow its timing: treat the GPU as idle, whatever it does (a busy GPU would leave
        // the arrays the cases drop uncomputed).
        ctx.set_assume_idle(true);
    }
    let filtered = only.is_some() || groups.is_some();
    let only_text = only.clone().unwrap_or_default();
    let mut h = harness::Harness::new(ctx, quick, only, json.as_deref());
    h.iters = iters;
    h.groups = groups;
    h.list = list_groups;
    if let Some(path) = &counters {
        h.count_events(path);
    }
    if warm {
        h.warm_up();
    }
    if let Some(path) = decisions {
        h.log_decisions(&path);
    }
    let run_all = |h: &mut harness::Harness| {
        for (name, run) in suites::ALL {
            if suites.as_ref().is_some_and(|s| !s.iter().any(|x| x == name)) {
                continue;
            }
            h.suite = name.to_string();
            run(h);
        }
    };
    if tune {
        // Every selected case runs inside `Context::tune`: rivals are verified and timed, and the tuning file is written (the numbers
        // of this run are not measurements).
        let ctx = h.ctx.clone();
        match ctx.tune(|| run_all(&mut h)) {
            Ok(((), report)) => {
                println!("{report}");
                println!("explore: {}", ctx.tune_summary());
            }
            Err(error) => {
                eprintln!("luma-bench: --tune: {error}");
                std::process::exit(2);
            }
        }
    } else {
        run_all(&mut h);
    }
    if list_groups {
        for unit in h.listed.borrow().iter() {
            println!("{unit}");
        }
        return;
    }
    if filtered && h.selected == 0 && h.skipped.is_empty() {
        eprintln!(
            "luma-bench: --only '{only_text}' / --group selected no case (a group is picked by `suite/group`, a case by `suite/group/case` or `group/case`; --list-groups shows the groups)"
        );
        std::process::exit(3);
    }
    if !h.skipped.is_empty() {
        println!("\n{} case(s) skipped:", h.skipped.len());
        for (name, why) in &h.skipped {
            println!("  {name}: {why}");
        }
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The no-generic guard of W2-R0: no bench case reaches the generic lowering. API operations never do (their strategies are
    /// today's code), and recognition and the rewrite rules only make forms for patterns no bench case has; a `generic-*` decision
    /// in the log would mean an operation fell through to the fallback. Every case of the suites runs once on the CPU backend
    /// with its decisions recorded.
    #[test]
    #[ignore = "runs every case of five suites once (about a minute in release); the gate runs it with --release -- --ignored"]
    fn no_bench_case_reaches_the_generic_lowering() {
        let options = ContextOptions::from_env().backend(BackendKind::Cpu).device(DeviceKind::Cpu).calibrate(false);
        let ctx = Context::with_options(options).expect("a CPU context");
        ctx.set_assume_idle(true);
        let path = std::env::temp_dir().join(format!("luma-bench-no-generic-{}.jsonl", std::process::id()));
        let mut h = harness::Harness::new(ctx, true, None, None);
        h.iters = Some(1);
        h.log_decisions(path.to_str().unwrap());
        for (name, run) in suites::ALL {
            if ["jit", "cfd", "ml", "datasci", "compute"].contains(name) {
                h.suite = name.to_string();
                run(&mut h);
            }
        }
        drop(h);
        let log = std::fs::read_to_string(&path).expect("the decision log");
        let _ = std::fs::remove_file(&path);
        let generic: Vec<&str> = log.lines().filter(|line| line.contains("\"site\":\"Comprehension\"") && line.contains("\"chosen\":\"generic-")).collect();
        assert!(generic.is_empty(), "{} decisions reached the generic lowering, the first: {}", generic.len(), generic[0]);
    }
}
