//! The WGSL/CUDA text of a row-resident kernel and its launch (see [`super`]).

use super::*;

/// What the identity of a reduction is, as a WGSL expression.
pub(super) fn identity(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Sum | ReduceOp::SumSquares => "0.0",
        ReduceOp::Max => "bitcast<f32>(0xff800000u)",
        ReduceOp::Min => "bitcast<f32>(0x7f800000u)",
        _ => unreachable!("the kernel runs sums, extrema and sums of squares"),
    }
}

/// The subgroup operation combining a reduction.
pub(super) fn subgroup_op(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Sum | ReduceOp::SumSquares => "subgroupAdd",
        ReduceOp::Max => "subgroupMax",
        ReduceOp::Min => "subgroupMin",
        _ => unreachable!("the kernel runs sums, extrema and sums of squares"),
    }
}

impl Plan {
    /// The text of the value of instruction `k`.
    pub(super) fn value(&self, k: usize, first: bool) -> String {
        let name = |a: u32| if a == NONE { "0u".to_owned() } else { format!("t{a}") };
        match self.instrs[k].kind {
            Kind::Row(b) => {
                if first { format!("in{b}[base + q]") } else { format!("sh{b}[off + q]") }
            }
            Kind::Col(b) => format!("col{b}[q]"),
            Kind::PerRow(b) => format!("pr{b}[row]"),
            Kind::RowAt(b, at) => format!("in{b}[base + {at}u]"),
            Kind::Scalar(s) => format!("p.s{s}"),
            Kind::Red(j) => format!("r{j}"),
            Kind::Op(op) => {
                let args = self.instrs[k].args;
                operation(op, &name(args[0]), &name(args[1]), &name(args[2]), "q").expect("an operation of values, not a shift")
            }
        }
    }

    pub(super) fn type_of(&self, k: usize) -> &'static str {
        match self.instrs[k].kind {
            Kind::Op(op) => op.out_ty().wgsl(),
            _ => "f32",
        }
    }

    /// The statements of the values that do not depend on the cell and that `needed` asks for and `emitted` does not hold yet.
    pub(super) fn constants(&self, needed: &[bool], emitted: &mut [bool]) -> String {
        let mut src = String::new();
        for k in 0..self.instrs.len() {
            if needed[k] && !self.instrs[k].varying && !emitted[k] {
                emitted[k] = true;
                let _ = writeln!(src, "    let t{k}: {} = {};", self.type_of(k), self.value(k, false));
            }
        }
        src
    }

    /// The statements of the values that depend on the cell, for the body of a loop over `q`.
    pub(super) fn variants(&self, needed: &[bool], first: bool) -> String {
        let mut src = String::new();
        for k in 0..self.instrs.len() {
            if self.instrs[k].varying && (needed[k] || (first && matches!(self.instrs[k].kind, Kind::Row(_)))) {
                let _ = writeln!(src, "        let t{k}: {} = {};", self.type_of(k), self.value(k, first));
                if first
                    && let Kind::Row(b) = self.instrs[k].kind
                {
                    let _ = writeln!(src, "        sh{b}[off + q] = t{k};");
                }
            }
        }
        src
    }

    /// The WGSL of the kernel.
    pub(crate) fn wgsl(&self, config: Config) -> String {
        let (wg, g) = (config.workgroup, config.group);
        let rg = config.rows_per_group();
        let stages = self.stages.len();
        let mut src = String::new();
        src.push_str("struct Params { n: u32, rows: u32, ");
        for k in 0..self.scalars.len() {
            let _ = write!(src, "s{k}: f32, ");
        }
        src.push_str("}\n");
        let mut binding = 0;
        let mut declare = |src: &mut String, access: &str, name: &str| {
            let _ = writeln!(src, "@group(1) @binding({binding}) var<storage, {access}> {name}: array<f32>;");
            binding += 1;
        };
        declare(&mut src, "read_write", "out");
        for j in 0..stages {
            declare(&mut src, "read_write", &format!("red{j}"));
        }
        for b in 0..self.row_inputs.len() {
            declare(&mut src, "read", &format!("in{b}"));
        }
        for b in 0..self.col_inputs.len() {
            declare(&mut src, "read", &format!("col{b}"));
        }
        for b in 0..self.row_vectors.len() {
            declare(&mut src, "read", &format!("pr{b}"));
        }
        let _ = writeln!(src, "@group(1) @binding({binding}) var<uniform> p: Params;");
        for b in 0..self.row_inputs.len() {
            let _ = writeln!(src, "var<workgroup> sh{b}: array<f32, {}>;", rg * config.cap);
        }
        let scratch = config.scratch(stages);
        if scratch > 0 {
            let _ = writeln!(src, "var<workgroup> rd: array<f32, {scratch}>;");
        }
        for (j, stage) in self.stages.iter().enumerate() {
            let combine = crate::builtin::ReduceElem::Plain("f32").combine(stage.op);
            let _ = writeln!(src, "fn c{j}(u: f32, v: f32) -> f32 {{ return {combine}; }}");
        }
        let _ = write!(
            src,
            "@compute @workgroup_size({wg})
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wgid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let rg = lid / {g}u;
    let lane = lid - rg * {g}u;
    let row_raw = (wgid.x + wgid.y * nwg.x) * {rg}u + rg;
    let live = row_raw < p.rows;
    let row = min(row_raw, p.rows - 1u);
    let n = p.n;
    let base = row * n;
    let off = rg * {cap}u;
    let lim = select(0u, n, live);
",
            cap = config.cap
        );
        let mut emitted = vec![false; self.instrs.len()];
        for (j, stage) in self.stages.iter().enumerate() {
            let needed = self.needed(stage.operand);
            src.push_str(&self.constants(&needed, &mut emitted));
            let first = j == 0;
            let value = format!("t{}", stage.operand);
            let value = if stage.op == ReduceOp::SumSquares { format!("{value} * {value}") } else { value };
            let _ = write!(
                src,
                "    var acc{j}: f32 = {};
    for (var q = lane; q < n; q += {g}u) {{
{}        acc{j} = c{j}(acc{j}, {value});
    }}
",
                identity(stage.op),
                self.variants(&needed, first)
            );
            src.push_str(&self.combine(j, stage.op, config));
            let needed_value = self.needed(stage.value);
            src.push_str(&self.constants(&needed_value, &mut emitted));
            let _ = writeln!(src, "    if (lane == 0u && live) {{ red{j}[row] = t{}; }}", stage.value);
        }
        let needed = self.needed(self.out);
        src.push_str(&self.constants(&needed, &mut emitted));
        let _ = write!(
            src,
            "    for (var q = lane; q < lim; q += {g}u) {{
{}        out[base + q] = t{};
    }}
}}
",
            self.variants(&needed, false),
            self.out
        );
        let helpers = crate::builtin::special_helpers(|needle| src.contains(needle));
        src.push_str(&helpers);
        src
    }

    /// The statements that combine `acc{j}` across the lanes of the group into `r{j}`.
    pub(super) fn combine(&self, j: usize, op: ReduceOp, config: Config) -> String {
        let (wg, g) = (config.workgroup, config.group);
        let mut src = String::new();
        if config.warp {
            let _ = writeln!(src, "    let w{j} = {}(acc{j});", subgroup_op(op));
            if g == SUBGROUP {
                let _ = writeln!(src, "    let r{j} = w{j};");
            } else {
                let warps = g / SUBGROUP;
                let slot = (j as u32) * config.rows_per_group() * warps;
                let _ = writeln!(src, "    if ((lane & {}u) == 0u) {{ rd[{slot}u + rg * {warps}u + (lane >> 5u)] = w{j}; }}\n    workgroupBarrier();", SUBGROUP - 1);
                let _ = writeln!(src, "    var r{j}: f32 = rd[{slot}u + rg * {warps}u];");
                for k in 1..warps {
                    let _ = writeln!(src, "    r{j} = c{j}(r{j}, rd[{slot}u + rg * {warps}u + {k}u]);");
                }
            }
        } else {
            let slot = (j as u32) * wg;
            let _ = write!(
                src,
                "    rd[{slot}u + lid] = acc{j};
    workgroupBarrier();
    for (var s = {half}u; s > 0u; s = s >> 1u) {{
        if (lane < s) {{ rd[{slot}u + lid] = c{j}(rd[{slot}u + lid], rd[{slot}u + lid + s]); }}
        workgroupBarrier();
    }}
    let r{j}: f32 = rd[{slot}u + rg * {g}u];
",
                half = g / 2
            );
        }
        src
    }

    /// The text that names this plan's kernel: everything the WGSL depends on.
    pub(crate) fn key(&self, config: Config) -> String {
        let mut key = format!("rownorm {config:?} in{} col{} pr{} s{} out{}", self.row_inputs.len(), self.col_inputs.len(), self.row_vectors.len(), self.scalars.len(), self.out);
        for instr in &self.instrs {
            let _ = write!(key, "|{:?}{:?}{}", instr.kind, instr.args, u8::from(instr.varying));
        }
        for stage in &self.stages {
            let _ = write!(key, "|{:?}:{}:{}:{}", stage.op, stage.operand, stage.raw, stage.value);
        }
        key
    }

    pub(super) fn label(&self) -> String {
        let ops: Vec<&str> = self
            .stages
            .iter()
            .map(|stage| match stage.op {
                ReduceOp::Sum => "sum",
                ReduceOp::SumSquares => "sumsq",
                ReduceOp::Max => "max",
                _ => "min",
            })
            .collect();
        format!("FusedRowNorm({}) f32", ops.join("+"))
    }

    /// The kernel of the plan, built on first use; `None` where the device refuses it (the chain then runs as the launches it has
    /// otherwise, and the kernel is not asked for again).
    pub(crate) fn kernel(&self, ctx: &Context, config: Config) -> Option<Arc<crate::kernel::KernelCore>> {
        let key = self.key(config);
        if crate::gpu::lock(&ctx.jit().rownorm.refused).contains(&key) {
            return None;
        }
        let built = ctx.jit().scan_kernel(ctx, key.clone(), &self.label(), || self.wgsl(config)).and_then(|core| {
            core.raw.resolve_any().map_err(crate::error::LumaError::from)?;
            Ok(core)
        });
        match built {
            Ok(core) => Some(core),
            Err(error) => {
                log::warn!("luma: the row-resident kernel {} was refused: {error}", self.label());
                crate::gpu::lock(&ctx.jit().rownorm.refused).push(key);
                None
            }
        }
    }

    /// Runs the kernel: the stored values as a new buffer, and the values of the reductions handed to the values that stand for them.
    pub(crate) fn run(self, ctx: &Context, core: &Arc<crate::kernel::KernelCore>, config: Config) -> Result<Storage, Failure> {
        let launch = Launch { core: Arc::clone(core), config, n: self.n, rows: self.rows, stages: self.stages.len() };
        let (out, reds) = match launch.run(ctx, self.buffers(), &self.scalars) {
            Ok(made) => made,
            Err(error) => {
                crate::jit::plancache::taint("a row-resident launch failed");
                return Err(error);
            }
        };
        for node in &self.nodes {
            node.fused.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        crate::jit::plancache::row_launched(&self, &launch, &out, &reds);
        for (stage, red) in self.stages.iter().zip(reds) {
            stage.structured.adopt(red);
        }
        Ok(out)
    }

    /// The buffers the kernel reads.
    pub(in crate::jit) fn buffers(&self) -> Buffers<'_> {
        Buffers { rows: &self.row_inputs, columns: &self.col_inputs, vectors: &self.row_vectors }
    }

    /// The words of the uniform scalars, in the order of the slots.
    pub(in crate::jit) fn scalars(&self) -> &[u32] {
        &self.scalars
    }

    /// The pending nodes the kernel computes.
    pub(in crate::jit) fn nodes(&self) -> &[Arc<Node>] {
        &self.nodes
    }

    /// The values of the reductions the kernel computes, in the order of their buffers.
    pub(in crate::jit) fn values(&self) -> impl Iterator<Item = &Arc<Structured>> {
        self.stages.iter().map(|stage| &stage.structured)
    }
}
