//! The machine that runs a program on luma and on the oracle side by side and compares them.

use std::sync::atomic::Ordering;

use crate::{
    Array,
    Context,
    Df32,
    LumaError,
};

use super::{
    Arr,
    Cx,
    Fail,
    first_difference,
    kind_of,
    limit_or_fail,
    Machine,
    Num,
    SKIPPED,
};
use super::generator::{LoopKind, Stmt};
use super::luma_side::{eval_group, luma_iterate_all, luma_iterate_until, luma_stmt, ty_of};
use super::oracle::{
    ErrKind,
    HostArray,
    Ty,
};
use super::oracle_side::{host_get, host_iterate, host_stmt};

impl Machine {
    pub(super) fn new(ctx: Context, math: bool, files: bool) -> Machine {
        Machine { cx: Cx { ctx, math, files, io: None }, luma: Vec::new(), host: Vec::new() }
    }

    fn truncate(&mut self, len: usize) {
        self.luma.truncate(len);
        self.host.truncate(len);
    }

    /// Compares variable `i` on both sides.
    fn check_var(&self, i: usize, at: &str) -> Result<(), Fail> {
        let (Some(l), Some(h)) = (self.luma.get(i).and_then(Option::as_ref), self.host.get(i).and_then(Option::as_ref)) else {
            return Ok(());
        };
        let describe = format!("{at}: variable {i} ({:?} {:?})", h.ty, h.dims);
        if l.dims() != h.dims || l.ty() != h.ty {
            return Err(Fail::Mismatch(format!("{describe}: luma is {:?} {:?}", l.ty(), l.dims())));
        }
        let got = l.read().map_err(|e| self.failed(&e, &format!("{describe}: reading")))?;
        match first_difference(self.cx.math, h.ty, &got, &h.data()) {
            Some((k, l, h)) => Err(Fail::Mismatch(format!("{describe}: element {k} is {l} on luma, {h} on the oracle"))),
            None => Ok(()),
        }
    }

    /// An error of luma: a limit or a failure, or, when I/O failures are injected, the expected end of the program.
    fn failed(&self, error: &LumaError, what: &str) -> Fail {
        if self.cx.io.is_some() {
            return Fail::Limit(format!("{what}: injected failure: {error}"));
        }
        limit_or_fail(error, what)
    }

    pub(super) fn check_all(&self, at: &str) -> Result<(), Fail> {
        (0..self.luma.len()).try_for_each(|i| self.check_var(i, at))
    }

    /// Runs a top-level statement (`created` is the number of variables it creates when it
    /// works) or a statement of a loop body (`None`).
    ///
    /// A statement that only creates arrays and that luma refuses for a documented limit (a
    /// scan of a double-float array, an operation on an array split over several buffers)
    /// makes dead variables instead: later statements that read one are skipped too.
    pub(super) fn step(&mut self, stmt: &Stmt, at: &str, created: Option<usize>) -> Result<(), Fail> {
        if let Some(n) = created
            && stmt.mentions().iter().any(|&i| i < self.luma.len() && self.luma[i].is_none())
        {
            self.dead(n);
            return Ok(());
        }
        match stmt {
            Stmt::Loop { kind, steps, states, body, next } => self.run_loop(*kind, *steps, states, body, next, at),
            Stmt::Fetch { var } => self.check_var(*var, at),
            _ => {
                let before = self.luma.len();
                let host = host_stmt(&mut self.host, stmt, self.cx.math);
                let luma = luma_stmt(&self.cx, &mut self.luma, stmt);
                if let (Some(n), Ok(()), Err(error)) = (created, &host, &luma)
                    && stmt.creates_only()
                    && matches!(kind_of(error), ErrKind::Chunked | ErrKind::Unsupported)
                {
                    self.truncate(before);
                    self.dead(n);
                    return Ok(());
                }
                self.compare_outcomes(host, luma, at)
            }
        }
    }

    /// `n` variables that do not exist (luma refused what creates them).
    fn dead(&mut self, n: usize) {
        SKIPPED.fetch_add(1, Ordering::Relaxed);
        for _ in 0..n {
            self.luma.push(None);
            self.host.push(None);
        }
    }

    fn compare_outcomes(&self, host: Result<(), ErrKind>, luma: Result<(), LumaError>, at: &str) -> Result<(), Fail> {
        if let Err(e) = &luma
            && matches!(kind_of(e), ErrKind::Chunked | ErrKind::Unsupported)
        {
            return Err(Fail::Limit(format!("{at}: {e}")));
        }
        match (host, luma) {
            (Ok(()), Ok(())) => {
                if self.host.len() != self.luma.len() {
                    return Err(Fail::Mismatch(format!("{at}: the sides created different numbers of variables")));
                }
                Ok(())
            }
            (Err(h), Err(l)) if kind_of(&l) == h => Ok(()),
            // A deferred step that failed on an injected transfer fails the statement that pulls it, before that statement's own check
            // (a shape error, say) could: the failure of the transfer is the program's expected end.
            (Err(_), Err(l)) if self.cx.io.is_some() && matches!(l.root(), LumaError::Io { .. }) => Err(Fail::Limit(format!("{at}: injected failure: {l}"))),
            (Err(h), Err(l)) => Err(Fail::Mismatch(format!("{at}: luma failed with {l}, the oracle with {h:?}"))),
            (Err(h), Ok(())) => Err(Fail::Mismatch(format!("{at}: luma succeeded where the oracle fails with {h:?}"))),
            (Ok(()), Err(l)) if self.cx.io.is_some() => Err(Fail::Limit(format!("{at}: injected failure: {l}"))),
            (Ok(()), Err(l)) => Err(Fail::Mismatch(format!("{at}: luma failed where the oracle succeeds: {l}"))),
        }
    }

    fn run_loop(&mut self, kind: LoopKind, steps: usize, states: &[usize], body: &[Stmt], next: &[usize], at: &str) -> Result<(), Fail> {
        match kind {
            LoopKind::PerStepEval => self.per_step(steps, states, body, next, at),
            LoopKind::IterateAll | LoopKind::IterateUntilAll => self.iterate(kind, steps, states, body, next, at),
        }
    }

    /// A host loop: the states are copies, every step runs the body and evaluates the new
    /// states, in lockstep with the oracle.
    fn per_step(&mut self, steps: usize, states: &[usize], body: &[Stmt], next: &[usize], at: &str) -> Result<(), Fail> {
        let base = self.luma.len();
        let n = states.len();
        for &s in states {
            let copy = with_arr!(self.luma[s].as_ref().expect("live"), a => Arr::from_copy(a));
            self.luma.push(Some(copy));
            let host = host_get(&self.host, s).copied();
            self.host.push(Some(host));
        }
        for t in 0..steps {
            self.truncate(base + n);
            for (k, stmt) in body.iter().enumerate() {
                self.step(stmt, &format!("{at}.body[{k}] (step {t})"), None)?;
            }
            let luma: Vec<Option<Arr>> = next.iter().map(|&i| self.luma[i].clone()).collect();
            let host: Vec<Option<HostArray>> = next.iter().map(|&i| self.host[i].clone()).collect();
            self.truncate(base);
            self.luma.extend(luma);
            self.host.extend(host);
            let vars: Vec<usize> = (base..base + n).collect();
            let evaluated = eval_group::<f32>(&self.luma, &vars)
                .and_then(|()| eval_group::<u32>(&self.luma, &vars))
                .and_then(|()| eval_group::<i32>(&self.luma, &vars))
                .and_then(|()| eval_group::<bool>(&self.luma, &vars))
                .and_then(|()| eval_group::<Df32>(&self.luma, &vars));
            evaluated.map_err(|e| self.failed(&e, &format!("{at}: eval (step {t})")))?;
        }
        Ok(())
    }

    /// `iterate_all` / `iterate_until_all`: the body runs once on luma (traced), `steps` times
    /// on the oracle.
    fn iterate(&mut self, kind: LoopKind, steps: usize, states: &[usize], body: &[Stmt], next: &[usize], at: &str) -> Result<(), Fail> {
        let until = kind == LoopKind::IterateUntilAll;
        let (finals, host_steps) = host_iterate(&mut self.host, steps, states, body, next, until, self.cx.math)
            .map_err(|e| Fail::Mismatch(format!("{at}: the oracle failed in the loop body: {e:?} (generator bug)")))?;
        let ty = ty_of(&self.luma, states[0]);
        let cx = &self.cx;
        let env = &mut self.luma;
        let mut once = || -> Result<(Vec<Arr>, Option<usize>), LumaError> {
            match (until, ty, states.len()) {
                (false, Ty::F32, 1) => luma_iterate_all::<f32, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::F32, 2) => luma_iterate_all::<f32, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::U32, 1) => luma_iterate_all::<u32, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::U32, 2) => luma_iterate_all::<u32, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::I32, 1) => luma_iterate_all::<i32, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::I32, 2) => luma_iterate_all::<i32, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::Bool, 1) => luma_iterate_all::<bool, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::Bool, 2) => luma_iterate_all::<bool, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::Df32, 1) => luma_iterate_all::<Df32, 1>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (false, Ty::Df32, 2) => luma_iterate_all::<Df32, 2>(cx, env, steps, states, body, next).map(|r| (r, None)),
                (true, Ty::F32, 1) => luma_iterate_until::<1>(cx, env, steps, states, body, next).map(|(r, s)| (r, Some(s))),
                (true, Ty::F32, 2) => luma_iterate_until::<2>(cx, env, steps, states, body, next).map(|(r, s)| (r, Some(s))),
                _ => panic!("loop over {} {ty:?} states", states.len()),
            }
        };
        // A loop whose body only builds arrays runs again twice first, from the same call site, so
        // that the call whose result is checked runs from the program of the earlier ones and from
        // a launch started before the body was traced (see `jit::rerun`).
        if !until && body.iter().all(Stmt::creates_only) {
            for _ in 0..2 {
                drop(once());
            }
        }
        let run = once();
        let (results, luma_steps) = run.map_err(|e| self.failed(&e, &format!("{at}: loop")))?;
        if let Some(luma_steps) = luma_steps
            && luma_steps != host_steps
        {
            return Err(Fail::Mismatch(format!("{at}: iterate_until_all ran {luma_steps} steps, the oracle {host_steps}")));
        }
        self.luma.extend(results.into_iter().map(Some));
        self.host.extend(finals.into_iter().map(Some));
        Ok(())
    }
}

impl Arr {
    /// A new array holding the current values (`Array::copy`).
    fn from_copy<T: Num>(a: &Array<T>) -> Arr {
        T::wrap(a.copy())
    }
}
