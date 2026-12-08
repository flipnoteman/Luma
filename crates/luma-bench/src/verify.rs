//! Whether the cases verify their results.
//!
//! A run on the plan-only null backend (`--persona`) executes nothing, so a result read back is zeros and a check against a host
//! reference would fail. Inside this crate `assert!` and `assert_eq!` are these macros: they evaluate their operands
//! as the std ones do (the readbacks and launches of the checking code stay part of the case) and fail only while verifying.

use std::sync::atomic::{AtomicBool, Ordering};

static VERIFY: AtomicBool = AtomicBool::new(true);

/// Whether results are checked (always, except on a persona).
pub fn on() -> bool {
    VERIFY.load(Ordering::Relaxed)
}

/// Turns the checks off (a persona's run).
pub fn disable() {
    VERIFY.store(false, Ordering::Relaxed);
}

macro_rules! assert {
    ($cond:expr $(,)?) => {{
        let holds: bool = $cond;
        if $crate::verify::on() {
            ::std::assert!(holds, "assertion failed: {}", stringify!($cond));
        }
    }};
    ($cond:expr, $($arg:tt)+) => {{
        let holds: bool = $cond;
        if $crate::verify::on() {
            ::std::assert!(holds, $($arg)+);
        }
    }};
}

macro_rules! assert_eq {
    ($left:expr, $right:expr $(,)?) => {
        match (&$left, &$right) {
            (left, right) => {
                if $crate::verify::on() {
                    ::std::assert_eq!(*left, *right);
                }
            }
        }
    };
    ($left:expr, $right:expr, $($arg:tt)+) => {
        match (&$left, &$right) {
            (left, right) => {
                if $crate::verify::on() {
                    ::std::assert_eq!(*left, *right, $($arg)+);
                }
            }
        }
    };
}
