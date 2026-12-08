//! The two scalar fields the checker evaluates in (`f64` and ℤ/p) and the evaluation of an expression over arrays.

use crate::array::Array;
use crate::jit::UnOp;
use crate::ops::select;

use super::{T, Zp};
use super::super::table::*;

impl<V: Copy> T<V> {
    /// The element at row `r`, column `c` of this matrix broadcast to a larger one: an extent of 1 repeats.
    fn at(&self, r: usize, c: usize) -> V {
        self.data[(if self.rows == 1 { 0 } else { r }) * self.cols + if self.cols == 1 { 0 } else { c }]
    }
}

pub(super) trait Num: Copy {
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn zero() -> Self;
    /// `None`: the constant is not representable.
    fn cst(c: f64) -> Option<Self>;
    /// Operations outside the field; `None` makes the rule not fingerprintable.
    fn min(self, o: Self) -> Option<Self>;
    fn max(self, o: Self) -> Option<Self>;
    fn cmp(self, c: Cmp, o: Self) -> Option<Self>;
    fn select(self, a: Self, b: Self) -> Option<Self>;
    fn unary(self, op: UnOp) -> Option<Self>;
    fn powf(self, p: f64) -> Option<Self>;
}

impl Num for f64 {
    fn add(self, o: f64) -> f64 {
        self + o
    }
    fn sub(self, o: f64) -> f64 {
        self - o
    }
    fn mul(self, o: f64) -> f64 {
        self * o
    }
    fn div(self, o: f64) -> f64 {
        self / o
    }
    fn neg(self) -> f64 {
        -self
    }
    fn zero() -> f64 {
        0.0
    }
    fn cst(c: f64) -> Option<f64> {
        Some(c)
    }
    fn min(self, o: f64) -> Option<f64> {
        Some(f64::min(self, o))
    }
    fn max(self, o: f64) -> Option<f64> {
        Some(f64::max(self, o))
    }
    fn cmp(self, c: Cmp, o: f64) -> Option<f64> {
        let t = match c {
            Cmp::Lt => self < o,
            Cmp::Le => self <= o,
            Cmp::Gt => self > o,
            Cmp::Ge => self >= o,
            Cmp::Eq => self == o,
            Cmp::Ne => self != o,
        };
        Some(f64::from(u8::from(t)))
    }
    fn select(self, a: f64, b: f64) -> Option<f64> {
        Some(if self != 0.0 { a } else { b })
    }
    fn unary(self, op: UnOp) -> Option<f64> {
        Some(match op {
            UnOp::Neg => -self,
            UnOp::Abs => self.abs(),
            UnOp::Floor => self.floor(),
            UnOp::Ceil => self.ceil(),
            UnOp::Trunc => self.trunc(),
            UnOp::Sqrt => self.sqrt(),
            UnOp::Sign => {
                if self.is_nan() {
                    self
                } else if self > 0.0 {
                    1.0
                } else if self < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            _ => panic!("unary {op:?} has no f64 reference"),
        })
    }
    fn powf(self, p: f64) -> Option<f64> {
        Some(f64::powf(self, p))
    }
}

pub(super) const P: u64 = (1 << 31) - 1;

impl Zp {
    fn pow(self, mut e: u64) -> Zp {
        let (mut base, mut acc) = (self, Zp(1));
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(base);
            }
            base = base.mul(base);
            e >>= 1;
        }
        acc
    }
    fn inv(self) -> Zp {
        self.pow(P - 2)
    }
}

impl Num for Zp {
    fn add(self, o: Zp) -> Zp {
        Zp((self.0 + o.0) % P)
    }
    fn sub(self, o: Zp) -> Zp {
        Zp((self.0 + P - o.0) % P)
    }
    fn mul(self, o: Zp) -> Zp {
        Zp(self.0 * o.0 % P)
    }
    fn div(self, o: Zp) -> Zp {
        self.mul(o.inv())
    }
    fn neg(self) -> Zp {
        Zp((P - self.0) % P)
    }
    fn zero() -> Zp {
        Zp(0)
    }
    /// A dyadic rational `m / 2^s` (every finite `f64` is one, if `m` is small enough).
    fn cst(c: f64) -> Option<Zp> {
        for s in 0..=60u32 {
            let scaled = c * (1u64 << s) as f64;
            if scaled.fract() == 0.0 && scaled.abs() < 9e15 {
                let m = scaled as i64;
                let magnitude = Zp(m.unsigned_abs() % P);
                let value = if m < 0 { magnitude.neg() } else { magnitude };
                return Some(value.mul(Zp(2).pow(u64::from(s)).inv()));
            }
        }
        None
    }
    fn min(self, _: Zp) -> Option<Zp> {
        None
    }
    fn max(self, _: Zp) -> Option<Zp> {
        None
    }
    fn cmp(self, _: Cmp, _: Zp) -> Option<Zp> {
        None
    }
    fn select(self, _: Zp, _: Zp) -> Option<Zp> {
        None
    }
    fn unary(self, op: UnOp) -> Option<Zp> {
        if op == UnOp::Neg { Some(self.neg()) } else { None }
    }
    fn powf(self, p: f64) -> Option<Zp> {
        if p == -1.0 {
            Some(self.inv())
        } else if p >= 0.0 && p.fract() == 0.0 {
            Some(self.pow(p as u64))
        } else {
            None
        }
    }
}

/// Evaluates `e` over `vars`; `None` if it leaves the field (ℤ/p) or a constant is unrepresentable.
pub(super) fn eval<N: Num>(e: &E, vars: &[T<N>]) -> Option<T<N>> {
    fn zip<N: Num>(a: T<N>, b: T<N>, f: impl Fn(N, N) -> Option<N>) -> Option<T<N>> {
        let (rows, cols) = (a.rows.max(b.rows), a.cols.max(b.cols));
        let at = |t: &T<N>, i: usize| t.at(i / cols, i % cols);
        let data = (0..rows * cols).map(|i| f(at(&a, i), at(&b, i))).collect::<Option<Vec<_>>>()?;
        Some(T { rows, cols, data })
    }
    fn map<N: Num>(a: T<N>, f: impl Fn(N) -> Option<N>) -> Option<T<N>> {
        let data = a.data.iter().map(|&v| f(v)).collect::<Option<Vec<_>>>()?;
        Some(T { rows: a.rows, cols: a.cols, data })
    }
    let go = |e: &E| eval(e, vars);
    match e {
        E::Var(i) => Some(vars[usize::from(*i)].clone()),
        E::Const(c) => Some(T { rows: 1, cols: 1, data: vec![N::cst(*c)?] }),
        E::Neg(a) => map(go(a)?, |v| Some(v.neg())),
        E::Add(a, b) => zip(go(a)?, go(b)?, |p, q| Some(p.add(q))),
        E::Sub(a, b) => zip(go(a)?, go(b)?, |p, q| Some(p.sub(q))),
        E::Mul(a, b) => zip(go(a)?, go(b)?, |p, q| Some(p.mul(q))),
        E::Div(a, b) => zip(go(a)?, go(b)?, |p, q| Some(p.div(q))),
        E::Min(a, b) => zip(go(a)?, go(b)?, N::min),
        E::Max(a, b) => zip(go(a)?, go(b)?, N::max),
        E::Cmp(c, a, b) => zip(go(a)?, go(b)?, |p, q| p.cmp(*c, q)),
        E::Select(c, a, b) => {
            let (c, a, b) = (go(c)?, go(a)?, go(b)?);
            let (rows, cols) = (c.rows.max(a.rows).max(b.rows), c.cols.max(a.cols).max(b.cols));
            let at = |t: &T<N>, i: usize| t.at(i / cols, i % cols);
            let data = (0..rows * cols).map(|i| at(&c, i).select(at(&a, i), at(&b, i))).collect::<Option<Vec<_>>>()?;
            Some(T { rows, cols, data })
        }
        E::Unary(op, a) => map(go(a)?, |v| v.unary(*op)),
        E::Powf(a, p) => map(go(a)?, |v| v.powf(*p)),
        E::Sum { axis, of } => {
            let a = go(of)?;
            // luma's axis 0 is the fastest one: the columns of a row.
            Some(if *axis == 0 {
                let data = (0..a.rows).map(|i| (0..a.cols).fold(N::zero(), |s, j| s.add(a.data[i * a.cols + j]))).collect();
                T { rows: a.rows, cols: 1, data }
            } else {
                let data = (0..a.cols).map(|j| (0..a.rows).fold(N::zero(), |s, i| s.add(a.data[i * a.cols + j]))).collect();
                T { rows: 1, cols: a.cols, data }
            })
        }
        E::Matmul(a, b) => {
            let (a, b) = (go(a)?, go(b)?);
            assert_eq!(a.cols, b.rows, "matmul shapes");
            let mut data = Vec::with_capacity(a.rows * b.cols);
            for i in 0..a.rows {
                for j in 0..b.cols {
                    data.push((0..a.cols).fold(N::zero(), |s, l| s.add(a.data[i * a.cols + l].mul(b.data[l * b.cols + j]))));
                }
            }
            Some(T { rows: a.rows, cols: b.cols, data })
        }
        E::Transpose(a) => {
            let a = go(a)?;
            let data = (0..a.cols).flat_map(|j| (0..a.rows).map(move |i| (i, j))).map(|(i, j)| a.data[i * a.cols + j]).collect();
            Some(T { rows: a.cols, cols: a.rows, data })
        }
        E::Diag(a) => {
            let a = go(a)?;
            let n = a.rows.min(a.cols);
            Some(T { rows: n, cols: 1, data: (0..n).map(|i| a.data[i * a.cols + i]).collect() })
        }
        E::Eye(i) => {
            let n = vars[usize::from(*i)].rows;
            let (one, zero) = (N::cst(1.0)?, N::zero());
            Some(T { rows: n, cols: n, data: (0..n * n).map(|p| if p / n == p % n { one } else { zero }).collect() })
        }
        E::Bcast { of, .. } => go(of),
        E::Trace(a) => {
            let a = go(a)?;
            let n = a.rows.min(a.cols);
            Some(T { rows: 1, cols: 1, data: vec![(0..n).fold(N::zero(), |s, i| s.add(a.data[i * a.cols + i]))] })
        }
        E::Cat { axis, a, b } => {
            let (a, b) = (go(a)?, go(b)?);
            Some(if *axis == 0 {
                assert_eq!(a.rows, b.rows, "cat shapes");
                let data = (0..a.rows).flat_map(|i| a.data[i * a.cols..(i + 1) * a.cols].iter().chain(&b.data[i * b.cols..(i + 1) * b.cols]).copied().collect::<Vec<_>>()).collect();
                T { rows: a.rows, cols: a.cols + b.cols, data }
            } else {
                assert_eq!(a.cols, b.cols, "cat shapes");
                T { rows: a.rows + b.rows, cols: a.cols, data: a.data.iter().chain(&b.data).copied().collect() }
            })
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The luma program of an expression.
// ---------------------------------------------------------------------------------------------

pub(super) enum Val {
    A(Array<f32>),
    B(Array<bool>),
    K(f32),
}

fn arith(op: char, a: Val, b: Val) -> Val {
    use Val::{A, K};
    match (a, b) {
        (K(p), K(q)) => K(match op {
            '+' => p + q,
            '-' => p - q,
            '*' => p * q,
            _ => p / q,
        }),
        (A(p), A(q)) => A(match op {
            '+' => &p + &q,
            '-' => &p - &q,
            '*' => &p * &q,
            _ => &p / &q,
        }),
        (A(p), K(q)) => A(match op {
            '+' => &p + q,
            '-' => &p - q,
            '*' => &p * q,
            _ => &p / q,
        }),
        (K(p), A(q)) => A(match op {
            '+' => p + &q,
            '-' => p - &q,
            '*' => p * &q,
            _ => p / &q,
        }),
        _ => panic!("arithmetic on a comparison"),
    }
}

fn compare(c: Cmp, a: Val, b: Val) -> Val {
    use Val::{A, B, K};
    let flip = |c: Cmp| match c {
        Cmp::Lt => Cmp::Gt,
        Cmp::Gt => Cmp::Lt,
        Cmp::Le => Cmp::Ge,
        Cmp::Ge => Cmp::Le,
        c => c,
    };
    macro_rules! by {
        ($c:expr, $p:expr, $q:expr) => {
            match $c {
                Cmp::Lt => $p.lt($q),
                Cmp::Le => $p.le($q),
                Cmp::Gt => $p.gt($q),
                Cmp::Ge => $p.ge($q),
                Cmp::Eq => $p.eq($q),
                Cmp::Ne => $p.ne($q),
            }
        };
    }
    match (a, b) {
        (A(p), A(q)) => B(by!(c, p, &q)),
        (A(p), K(q)) => B(by!(c, p, q)),
        (K(p), A(q)) => B(by!(flip(c), q, p)),
        _ => panic!("comparison of constants"),
    }
}

pub(super) fn to_val(e: &E, vars: &[Array<f32>]) -> Val {
    use Val::{A, B, K};
    let go = |e: &E| to_val(e, vars);
    match e {
        E::Var(i) => A(vars[usize::from(*i)].clone()),
        E::Const(c) => K(*c as f32),
        E::Neg(a) => match go(a) {
            A(a) => A(-&a),
            K(k) => K(-k),
            B(_) => panic!("negated comparison"),
        },
        E::Add(a, b) => arith('+', go(a), go(b)),
        E::Sub(a, b) => arith('-', go(a), go(b)),
        E::Mul(a, b) => arith('*', go(a), go(b)),
        E::Div(a, b) => arith('/', go(a), go(b)),
        E::Min(a, b) => match (go(a), go(b)) {
            (A(p), A(q)) => A(p.minimum(&q)),
            (A(p), K(q)) | (K(q), A(p)) => A(p.minimum(q)),
            _ => panic!("min of constants"),
        },
        E::Max(a, b) => match (go(a), go(b)) {
            (A(p), A(q)) => A(p.maximum(&q)),
            (A(p), K(q)) | (K(q), A(p)) => A(p.maximum(q)),
            _ => panic!("max of constants"),
        },
        E::Cmp(c, a, b) => compare(*c, go(a), go(b)),
        E::Select(c, a, b) => {
            let (A(a), A(b)) = (go(a), go(b)) else { panic!("select of constants") };
            match go(c) {
                B(m) => A(select(&m, &a, &b)),
                A(c) => A(select(&c.ne(0.0), &a, &b)),
                K(_) => panic!("select on a constant"),
            }
        }
        E::Unary(op, a) => {
            let A(a) = go(a) else { panic!("unary of a constant") };
            A(match op {
                UnOp::Abs => a.abs(),
                UnOp::Floor => a.floor(),
                UnOp::Ceil => a.ceil(),
                UnOp::Sign => a.sign(),
                UnOp::Sqrt => a.sqrt(),
                _ => panic!("unary {op:?} has no array form in the harness"),
            })
        }
        E::Powf(a, p) => {
            let A(a) = go(a) else { panic!("powf of a constant") };
            A(a.powf(*p as f32))
        }
        E::Sum { axis, of } => {
            let A(a) = go(of) else { panic!("sum of a constant") };
            A(a.sum_axis(usize::from(*axis)))
        }
        E::Matmul(a, b) => {
            let (A(a), A(b)) = (go(a), go(b)) else { panic!("matmul of constants") };
            A(a.matmul(&b))
        }
        E::Transpose(a) => {
            let A(a) = go(a) else { panic!("transpose of a constant") };
            A(a.transpose())
        }
        E::Diag(a) => {
            let A(a) = go(a) else { panic!("diag of a constant") };
            A(a.diag(0))
        }
        E::Eye(i) => {
            let [_, rows, ..] = vars[usize::from(*i)].shape().dims();
            A(Array::identity_on(vars[usize::from(*i)].context(), [rows, rows]).unwrap())
        }
        E::Bcast { of, .. } => go(of),
        E::Trace(a) => {
            let A(a) = go(a) else { panic!("trace of a constant") };
            A(a.diag(0).sum())
        }
        E::Cat { axis, a, b } => {
            let (A(a), A(b)) = (go(a), go(b)) else { panic!("cat of constants") };
            A(crate::concat(usize::from(*axis), [&a, &b]))
        }
    }
}

/// The program `e` builds over `vars` (the spec's `to_array`; a comparison stays a bool array).
fn to_array(e: &E, vars: &[Array<f32>]) -> Array<f32> {
    match to_val(e, vars) {
        Val::A(a) => a,
        Val::K(c) => Array::full_on(vars[0].context(), vars[0].shape(), c).unwrap(),
        Val::B(_) => panic!("to_array of a comparison: use eval_bits"),
    }
}

pub(super) fn canonical(v: f32) -> u32 {
    if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() }
}
