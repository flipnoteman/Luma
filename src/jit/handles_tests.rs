//! The handles that kernel keys hold for registered things (gates, epilogues, functions, contraction forms) are the same in every process,
//! whatever else the process registered before: the name of a marker of the structural index is a hash of keys that hold them, and
//! processes that share a cache directory (the tests of one nextest run) register in different orders.

use std::hash::Hash;
use std::process::Command;

use crate::builtin::{GateId, UnOp};
use crate::gpu::hash::content_id;
use crate::jit::OpKind;
use crate::jit::calls;
use crate::jit::comprehension::lower::contract::{ContractForm, intern_form};
use crate::jit::structured::epilogue::{AxisEpiId, EpiId, EpiProgram, StepOperand};

const THIS_TEST: &str = "jit::kidx_tests::handles_tests::handles_are_the_same_in_every_registration_order";
const CHILD: &str = "jit::kidx_tests::handles_tests::the_handles_registered_in_reverse";

/// One thing to register: its name and what registering it gives, as a number that tells handles apart.
type Item = (&'static str, Box<dyn Fn() -> u64>);

fn handle<T: Hash>(value: &T) -> u64 {
    content_id(value)
}

fn items() -> Vec<Item> {
    let epilogue = |op: UnOp| EpiProgram::step(OpKind::Unary(op), StepOperand::None);
    let mut items: Vec<Item> = Vec::new();
    for (name, source) in [("gate a", "fn luma_stopped_a() {}"), ("gate b", "fn luma_stopped_b() {}"), ("gate c", "fn luma_stopped_c() {}")] {
        items.push((name, Box::new(move || handle(&GateId::register(source)))));
    }
    for (name, function) in [("fn a", "ha_f"), ("fn b", "hb_f"), ("fn c", "hc_f")] {
        items.push((name, Box::new(move || u64::from(calls::register(function, &format!("fn {function}(x: f32) -> f32 {{ return x; }}"), 1).unwrap()))));
    }
    for (name, op) in [("epilogue neg", UnOp::Neg), ("epilogue abs", UnOp::Abs), ("epilogue sqrt", UnOp::Sqrt)] {
        items.push((name, Box::new(move || handle(&EpiId::of(Some(&epilogue(op)))))));
    }
    for (name, op) in [("axis epilogue neg", UnOp::Neg), ("axis epilogue abs", UnOp::Abs), ("axis epilogue sqrt", UnOp::Sqrt)] {
        items.push((name, Box::new(move || handle(&AxisEpiId::intern(vec![Some(epilogue(op).key())])))));
    }
    for (name, op) in [("form neg", UnOp::Neg), ("form abs", UnOp::Abs), ("form sqrt", UnOp::Sqrt)] {
        items.push((name, Box::new(move || u64::from(intern_form(ContractForm::with_epilogue(epilogue(op).key()))))));
    }
    items
}

/// Registers every item in the order given by `order` and returns `name=handle` lines.
fn register(order: impl Iterator<Item = usize>) -> Vec<String> {
    let items = items();
    let mut lines: Vec<String> = order.map(|at| format!("{}={}", items[at].0, (items[at].1)())).collect();
    lines.sort();
    lines
}

/// Run by [`handles_are_the_same_in_every_registration_order`] in a process of its own: registers the items in reverse and prints them.
#[test]
#[ignore = "a child of handles_are_the_same_in_every_registration_order"]
fn the_handles_registered_in_reverse() {
    for line in register((0..items().len()).rev()) {
        println!("HANDLE {line}");
    }
}

#[test]
fn handles_are_the_same_in_every_registration_order() {
    let forward = register(0..items().len());
    let output = Command::new(std::env::current_exe().unwrap()).args([CHILD, "--exact", "--ignored", "--nocapture", "--test-threads=1"]).output().expect("the test binary runs");
    assert!(output.status.success(), "the child failed: {}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8_lossy(&output.stdout);
    let mut reverse: Vec<String> = text.lines().filter_map(|line| line.split_once("HANDLE ")).map(|(_, rest)| rest.to_owned()).collect();
    reverse.sort();
    assert_eq!(reverse.len(), forward.len(), "the child printed its handles: {text}");
    assert_eq!(forward, reverse, "a handle depends on the order the process registered things in ({THIS_TEST})");
    // Equal things have one handle, different things different handles.
    let handles: std::collections::HashSet<&str> = forward.iter().map(|line| line.split_once('=').unwrap().1).collect();
    assert_eq!(handles.len(), forward.len(), "{forward:?}");
}
