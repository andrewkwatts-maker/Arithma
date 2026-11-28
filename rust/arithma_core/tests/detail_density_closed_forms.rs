//====== Arithma/rust/arithma_core/tests/detail_density_closed_forms.rs ======//
//! Acceptance for `arithma_core::numerical::detail_density`: stationary and
//! inflection points against closed forms, node count against `∫ρ`, and the
//! interpolation error at the placed nodes against `ε`.

use arithma_core::expression::{ArithmaBindings, ArithmaExpression as E, Evaluable};
use arithma_core::numerical::detail_density::{detail_density, Density};
use std::f64::consts::PI;

const EPS: f64 = 1.0e-6;
const POINT_TOL: f64 = 1.0e-9;
const COUNT_TOL: f64 = 0.02;

fn x() -> E {
    E::var("x")
}

fn eval(e: &E, at: f64) -> f64 {
    let mut b = ArithmaBindings::new();
    b.insert("x".to_string(), at);
    e.evaluate(&b).expect("test field evaluates")
}

/// Largest linear-interpolation error over each cell, sampled finely.
fn max_interp_error(e: &E, nodes: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for w in nodes.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (fa, fb) = (eval(e, a), eval(e, b));
        for k in 1..8 {
            let t = k as f64 / 8.0;
            let p = a + (b - a) * t;
            worst = worst.max((eval(e, p) - (fa + (fb - fa) * t)).abs());
        }
    }
    worst
}

fn assert_points(label: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{label}: got {got:?}, want {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < POINT_TOL, "{label}: {g} vs {w}");
    }
}

fn check(label: &str, e: &E, lo: f64, hi: f64, stationary: &[f64], inflections: &[f64]) -> Density {
    let d = detail_density(e, lo, hi, EPS).expect(label);
    assert_points(&format!("{label} stationary"), &d.stationary, stationary);
    assert_points(&format!("{label} inflections"), &d.inflections, inflections);
    let count = (d.nodes.len() - 1) as f64;
    assert!(
        (count - d.total).abs() <= COUNT_TOL * d.total,
        "{label}: {count} nodes vs total {}",
        d.total
    );
    let err = max_interp_error(e, &d.nodes);
    assert!(err <= EPS, "{label}: interpolation error {err} > {EPS}");
    d
}

#[test]
fn detail_density_closed_forms() {
    let rho_scale = (1.0 / (8.0 * EPS)).sqrt();

    let sin = E::sin(x());
    let d = check("sin", &sin, 0.5, 6.5, &[PI / 2.0, 3.0 * PI / 2.0], &[PI, 2.0 * PI]);
    assert!(d.total > 0.0);
    // ∫₀^π sqrt(sin) = sqrt(π) Γ(3/4) / Γ(5/4)
    let half = check("sin [0,pi]", &sin, 0.0, PI, &[PI / 2.0], &[0.0, PI]);
    let want = rho_scale * 2.396_280_469_535_6;
    assert!((half.total - want).abs() < 1.0e-4 * want, "{} vs {want}", half.total);

    let cube = E::pow(x(), E::from_i64(3));
    let d = check("x^3", &cube, -2.0, 2.0, &[0.0], &[0.0]);
    // ∫₋₂² sqrt(6|x|) = sqrt(6) · 2 · (2/3) · 2^{3/2}
    let want = (6.0_f64 / (8.0 * EPS)).sqrt() * 2.0 * (2.0 / 3.0) * 2.0_f64.powf(1.5);
    assert!((d.total - want).abs() < 1.0e-4 * want, "{} vs {want}", d.total);

    let gauss = E::exp(E::neg(E::mul(x(), x())));
    let r = (0.5_f64).sqrt();
    check("exp(-x^2)", &gauss, -3.0, 3.0, &[0.0], &[-r, r]);

    let smooth_abs = E::sqrt(E::add(E::mul(x(), x()), E::from_f64(0.01)));
    let d = check("|x| surrogate", &smooth_abs, -1.0, 1.0, &[0.0], &[]);
    let uniform = 2.0 * rho_scale * (2.0_f64 / 0.1_f64.powf(1.5)).sqrt().max(1.0);
    assert!(d.total < uniform, "adaptive budget must beat a uniform grid");
}

#[test]
fn detail_density_rejects_bad_input() {
    assert!(detail_density(&x(), 1.0, 0.0, EPS).is_err());
    assert!(detail_density(&x(), 0.0, 1.0, 0.0).is_err());
}
