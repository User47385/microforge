//! Micrograd-style reverse-mode autodiff on a dynamic graph.
//!
//! This is the pedagogical half of the project (Karpathy's `micrograd` in
//! Rust).  A computation graph is built from `Rc<RefCell<Node>>`, so operators
//! can freely share children; `backward()` topologically sorts the graph from
//! the loss and applies the chain rule in reverse.
//!
//! The training hot path does **not** use this module: `crate::mlp` implements
//! the same math on a flat `Vec<f32>` with hand-written backprop, which is what
//! makes distributed training fast.  Keeping both around is deliberate: the
//! dynamic engine is the executable specification / debugging tool.

use std::cell::RefCell;
use std::collections::HashSet;
use std::ops::{Add, Mul, Sub};
use std::rc::Rc;

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    None,
    Add,
    Sub,
    Mul,
    Tanh,
    Pow(f64),
}

#[derive(Debug)]
pub struct Node {
    pub data: f64,
    pub grad: f64,
    pub op: Op,
    pub children: Vec<Rc<RefCell<Node>>>,
}

pub type Tensor = Rc<RefCell<Node>>;

pub fn make_node(data: f64) -> Tensor {
    Rc::new(RefCell::new(Node {
        data,
        grad: 0.0,
        op: Op::None,
        children: Vec::new(),
    }))
}

fn make_op(data: f64, op: Op, children: Vec<Tensor>) -> Tensor {
    Rc::new(RefCell::new(Node {
        data,
        grad: 0.0,
        op,
        children,
    }))
}

/// A value in the autodiff graph.  Cheap to clone (it is an `Rc` handle).
#[derive(Clone, Debug)]
pub struct Value(pub Tensor);

impl Value {
    pub fn new(data: f64) -> Self {
        Value(make_node(data))
    }

    pub fn data(&self) -> f64 {
        self.0.borrow().data
    }

    pub fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    pub fn set_data(&self, v: f64) {
        self.0.borrow_mut().data = v;
    }

    pub fn add(&self, other: &Value) -> Value {
        let v = self.data() + other.data();
        Value(make_op(v, Op::Add, vec![self.0.clone(), other.0.clone()]))
    }

    pub fn sub(&self, other: &Value) -> Value {
        let v = self.data() - other.data();
        Value(make_op(v, Op::Sub, vec![self.0.clone(), other.0.clone()]))
    }

    pub fn mul(&self, other: &Value) -> Value {
        let v = self.data() * other.data();
        Value(make_op(v, Op::Mul, vec![self.0.clone(), other.0.clone()]))
    }

    pub fn tanh(&self) -> Value {
        let v = self.data().tanh();
        Value(make_op(v, Op::Tanh, vec![self.0.clone()]))
    }

    pub fn powf(&self, e: f64) -> Value {
        let v = self.data().powf(e);
        Value(make_op(v, Op::Pow(e), vec![self.0.clone()]))
    }

    /// Topological sort + reverse accumulation.  The root gradient is 1.
    pub fn backward(&self) {
        let root = &self.0;
        let mut topo: Vec<Tensor> = Vec::new();
        let mut visited: HashSet<*const RefCell<Node>> = HashSet::new();
        build_topo(root, &mut visited, &mut topo);

        for n in &topo {
            n.borrow_mut().grad = 0.0;
        }
        root.borrow_mut().grad = 1.0;

        for node in topo.iter().rev() {
            let (op, g, kids, data) = {
                let n = node.borrow();
                (n.op, n.grad, n.children.clone(), n.data)
            };
            match op {
                Op::Add => {
                    for k in kids {
                        k.borrow_mut().grad += g;
                    }
                }
                Op::Sub => {
                    kids[0].borrow_mut().grad += g;
                    kids[1].borrow_mut().grad -= g;
                }
                Op::Mul => {
                    let av = kids[0].borrow().data;
                    let bv = kids[1].borrow().data;
                    kids[0].borrow_mut().grad += g * bv;
                    kids[1].borrow_mut().grad += g * av;
                }
                Op::Tanh => {
                    // d tanh(x) / dx = 1 - tanh(x)^2
                    let d = 1.0 - data * data;
                    kids[0].borrow_mut().grad += g * d;
                }
                Op::Pow(e) => {
                    let base = kids[0].borrow().data;
                    kids[0].borrow_mut().grad += g * e * base.powf(e - 1.0);
                }
                Op::None => {}
            }
        }
    }
}

fn build_topo(node: &Tensor, visited: &mut HashSet<*const RefCell<Node>>, topo: &mut Vec<Tensor>) {
    let ptr = Rc::as_ptr(node);
    if visited.contains(&ptr) {
        return;
    }
    visited.insert(ptr);
    let children = node.borrow().children.clone();
    for child in &children {
        build_topo(child, visited, topo);
    }
    topo.push(node.clone());
}

impl Add for &Value {
    type Output = Value;
    fn add(self, rhs: Self) -> Value {
        Value::add(self, rhs)
    }
}

impl Sub for &Value {
    type Output = Value;
    fn sub(self, rhs: Self) -> Value {
        Value::sub(self, rhs)
    }
}

impl Mul for &Value {
    type Output = Value;
    fn mul(self, rhs: Self) -> Value {
        Value::mul(self, rhs)
    }
}

impl Add<f64> for &Value {
    type Output = Value;
    fn add(self, rhs: f64) -> Value {
        Value::add(self, &Value::new(rhs))
    }
}

impl Mul<f64> for &Value {
    type Output = Value;
    fn mul(self, rhs: f64) -> Value {
        Value::mul(self, &Value::new(rhs))
    }
}

// ---------------------------------------------------------------------------
// XOR demo: train a 2-4-1 tanh MLP with the dynamic graph
// ---------------------------------------------------------------------------

struct DemoNet {
    /// weights[l][out][in]
    w: Vec<Vec<Vec<Value>>>,
    b: Vec<Vec<Value>>,
}

impl DemoNet {
    fn new(sizes: &[usize], rng: &mut Rng) -> Self {
        let mut w = Vec::new();
        let mut b = Vec::new();
        for win in sizes.windows(2) {
            let (nin, nout) = (win[0], win[1]);
            let mut layer = Vec::new();
            for _ in 0..nout {
                let mut row = Vec::new();
                for _ in 0..nin {
                    row.push(Value::new(rng.range_f32(-1.0, 1.0) as f64));
                }
                layer.push(row);
            }
            w.push(layer);
            b.push((0..nout).map(|_| Value::new(0.0)).collect());
        }
        DemoNet { w, b }
    }

    fn forward(&self, x: &[f64]) -> Value {
        let mut cur: Vec<Value> = x.iter().map(|&v| Value::new(v)).collect();
        let last = self.w.len() - 1;
        for l in 0..self.w.len() {
            let mut next = Vec::with_capacity(self.w[l].len());
            for (j, row) in self.w[l].iter().enumerate() {
                let mut z = self.b[l][j].clone();
                for (i, w) in row.iter().enumerate() {
                    z = &z + &(&cur[i] * w);
                }
                next.push(if l == last { z } else { z.tanh() });
            }
            cur = next;
        }
        cur.into_iter().next().expect("one output")
    }

    fn params(&self) -> Vec<Value> {
        let mut out = Vec::new();
        for layer in &self.w {
            for row in layer {
                out.extend(row.iter().cloned());
            }
        }
        for layer in &self.b {
            out.extend(layer.iter().cloned());
        }
        out
    }
}

/// Train the Rc-graph MLP on XOR and print the loss curve.  Slow by design;
/// this demonstrates that the dynamic engine is mathematically correct.
pub fn demo() {
    println!("== micrograd 动态图自动微分演示（Rc<RefCell<Node>>） ==");
    let xs = [[0.0f64, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let ys = [-1.0f64, 1.0, 1.0, -1.0];
    let mut rng = Rng::new(42);
    let net = DemoNet::new(&[2, 8, 1], &mut rng);
    let params = net.params();
    let lr = 0.1;

    for epoch in 0..200 {
        // Full-batch MSE: sum over samples of (out - y)^2, normalised by 4.
        let mut loss: Option<Value> = None;
        for (x, &y) in xs.iter().zip(ys.iter()) {
            let out = net.forward(x);
            let diff = &out - &Value::new(y);
            let sq = &(&diff * &diff) * (1.0 / xs.len() as f64);
            loss = Some(match loss {
                Some(acc) => &acc + &sq,
                None => sq,
            });
        }
        let loss = loss.expect("loss");
        loss.backward();

        for p in &params {
            let g = p.grad();
            p.set_data(p.data() - lr * g);
        }
        if epoch % 25 == 0 || epoch == 199 {
            println!("epoch {:3}  loss {:.6}", epoch, loss.data());
        }
    }

    println!("最终预测（目标 ±1）:");
    for (x, &y) in xs.iter().zip(ys.iter()) {
        let out = net.forward(x).data();
        println!("  x={:?}  y={:+.1}  out={:+.4}", x, y, out);
    }
    println!("动态图引擎完成（该实现用于教学与梯度校验，训练主路径为扁平化手写反传）。");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expr(a: f64, b: f64, c: f64) -> f64 {
        let a = Value::new(a);
        let b = Value::new(b);
        let c = Value::new(c);
        let d = (&(&a * &b) + &c).tanh();
        let e = &(&d * &d) + &(&a * 3.0);
        e.data()
    }

    #[test]
    fn numeric_gradient_check() {
        let (a0, b0, c0) = (0.7, -1.3, 0.2);
        let a = Value::new(a0);
        let b = Value::new(b0);
        let c = Value::new(c0);
        let d = (&(&a * &b) + &c).tanh();
        let e = &(&d * &d) + &(&a * 3.0);
        e.backward();
        assert!((e.data() - expr(a0, b0, c0)).abs() < 1e-12);

        let eps = 1e-6;
        let cases = [
            (
                a.grad(),
                (expr(a0 + eps, b0, c0) - expr(a0 - eps, b0, c0)) / (2.0 * eps),
            ),
            (
                b.grad(),
                (expr(a0, b0 + eps, c0) - expr(a0, b0 - eps, c0)) / (2.0 * eps),
            ),
            (
                c.grad(),
                (expr(a0, b0, c0 + eps) - expr(a0, b0, c0 - eps)) / (2.0 * eps),
            ),
        ];
        for (i, (got, want)) in cases.iter().enumerate() {
            assert!(
                (got - want).abs() < 1e-7,
                "grad {i}: autodiff {got}, numeric {want}"
            );
        }
    }

    #[test]
    fn shared_subexpression_gradients_accumulate() {
        // y = x*x + x*x  => dy/dx = 4x
        let x = Value::new(1.5);
        let s = &x * &x;
        let y = &s + &s;
        y.backward();
        assert!((x.grad() - 4.0 * 1.5).abs() < 1e-12);
    }

    #[test]
    fn pow_rule() {
        let x = Value::new(2.0);
        let y = x.powf(3.0);
        y.backward();
        assert!((x.grad() - 12.0).abs() < 1e-9);
    }
}
