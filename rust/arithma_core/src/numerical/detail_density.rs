//====== Arithma/rust/arithma_core/src/numerical/detail_density.rs ======//
//! # Detail density
//!
//! Where a scalar field needs samples, derived from its second derivative.
//! Piecewise-linear interpolation error on a cell of width `h` is
//! `h² |f''| / 8`, so spacing `h = 1 / ρ` with
//! `ρ(x) = sqrt(|f''(x)| / (8 ε))` meets tolerance `ε` (de Boor
//! equidistribution). Samples sit at equal steps of `N(x) = ∫ ρ dx`, and
//! `N(hi)` is the node budget.
//!
//! The calculus is Arithma's own: `f''` comes from
//! `crate::calculus::differentiation`, stationary and inflection points from
//! [`ArithmaCriticalPoints`]. The field variable is `x`.

use std::collections::HashMap;

use crate::calculus::differentiation::differentiate;
use crate::expression::{ArithmaBindings, ArithmaExpression, Evaluable};
use crate::numerical::critical_points::{
    ArithmaCriticalPoints, ArithmaCriticalPointsConfig, ArithmaSearchRange,
};

/// Variable the field is expressed in.
const DENSITY_VAR: &str = "x";
/// Quadrature cells used to integrate `ρ` and invert `N`.
const DENSITY_GRID_CELLS: usize = 8192;
/// Scan cells used to bracket stationary and inflection points.
const DENSITY_SCAN_CELLS: usize = 512;
/// `f''` probes per cell when checking the tolerance bound (plus both ends).
const DENSITY_CELL_PROBES: usize = 8;
/// Fixed-point passes when sizing one cell.
const DENSITY_STEP_PASSES: usize = 24;
/// Target fill of the tolerance bound per cell: ratio lands in `[fill, 1]`.
const DENSITY_FILL: f64 = 0.995;
/// Shrink factor while a cell is still over tolerance.
const DENSITY_SHRINK: f64 = 0.99;
/// Node count guard, as a multiple of `∫ρ` plus a fixed slack.
const DENSITY_NODE_CAP: f64 = 4.0;
const DENSITY_NODE_SLACK: usize = 64;
/// Residual threshold for the derivative roots (tighter than the default).
const DENSITY_ROOT_RESIDUAL: f64 = 1.0e-13;

/// Result of a detail-density analysis over `[lo, hi]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Density {
    /// Sample positions at equal steps of `N(x)`, including both endpoints.
    pub nodes: Vec<f64>,
    /// `∫ ρ dx` over the domain: the real-valued node budget.
    pub total: f64,
    /// Points where `f'' = 0` and the concavity flips.
    pub inflections: Vec<f64>,
    /// Points where `f' = 0`.
    pub stationary: Vec<f64>,
}

/// Evaluate `f''` at `x`, naming the point when it is not finite.
fn eval_second(second: &ArithmaExpression, x: f64) -> Result<f64, String> {
    let mut bindings: ArithmaBindings = HashMap::with_capacity(1);
    bindings.insert(DENSITY_VAR.to_string(), x);
    let y = second.evaluate(&bindings)?;
    if y.is_finite() {
        Ok(y)
    } else {
        Err(format!("detail_density: f''({x}) is non-finite: {y}"))
    }
}

/// Reject a domain or tolerance that cannot define a density.
fn validate(lo: f64, hi: f64, eps: f64) -> Result<(), String> {
    if !(lo.is_finite() && hi.is_finite() && lo < hi) {
        return Err(format!("detail_density: invalid domain [{lo}, {hi}]"));
    }
    if !(eps.is_finite() && eps > 0.0) {
        return Err(format!("detail_density: eps must be positive, got {eps}"));
    }
    Ok(())
}

/// `N(hi) = ∫ ρ dx` by the trapezoid rule on `DENSITY_GRID_CELLS` cells.
fn total_density(second: &ArithmaExpression, lo: f64, hi: f64, eps: f64) -> Result<f64, String> {
    let h = (hi - lo) / DENSITY_GRID_CELLS as f64;
    let rho = |x: f64| -> Result<f64, String> {
        Ok((eval_second(second, x)?.abs() / (8.0 * eps)).sqrt())
    };
    let mut total = 0.0;
    let mut prev = rho(lo)?;
    for i in 1..=DENSITY_GRID_CELLS {
        let x = if i == DENSITY_GRID_CELLS { hi } else { lo + h * i as f64 };
        let cur = rho(x)?;
        total += 0.5 * (prev + cur) * h;
        prev = cur;
    }
    Ok(total)
}

/// `h² max|f''| / (8 ε)` over the cell `[a, b]`; `<= 1` means the
/// interpolation tolerance holds in that cell.
fn cell_ratio(second: &ArithmaExpression, a: f64, b: f64, eps: f64) -> Result<f64, String> {
    let mut peak = 0.0_f64;
    for k in 0..=DENSITY_CELL_PROBES {
        let x = a + (b - a) * k as f64 / DENSITY_CELL_PROBES as f64;
        peak = peak.max(eval_second(second, x)?.abs());
    }
    Ok((b - a) * (b - a) * peak / (8.0 * eps))
}

/// The node after `a`: the widest cell whose bound `h² max|f''| / 8` meets `eps`.
///
/// Fixed-point on `h <- h / sqrt(ratio)` (the bound grows as `h²`), started from
/// the whole remaining span, then shrunk until the bound holds. The step is the
/// local `1 / ρ` taken at the cell's *largest* curvature, which is what keeps the
/// tolerance true where `ρ` rises across a cell (a square-root cusp at a zero of
/// `f''`), at a count within a fraction of a percent of `∫ρ`.
fn next_node(second: &ArithmaExpression, a: f64, hi: f64, eps: f64) -> Result<f64, String> {
    let span = hi - a;
    let mut h = span;
    for _ in 0..DENSITY_STEP_PASSES {
        let ratio = cell_ratio(second, a, (a + h).min(hi), eps)?;
        if (DENSITY_FILL..=1.0).contains(&ratio) {
            break;
        }
        h = if ratio > 0.0 { (h / ratio.sqrt() * DENSITY_FILL.sqrt()).min(span) } else { span };
    }
    while h < span && cell_ratio(second, a, a + h, eps)? > 1.0 {
        h *= DENSITY_SHRINK;
    }
    Ok(if a + h >= hi { hi } else { a + h })
}

/// March from `lo` to `hi` placing nodes with [`next_node`].
fn place_nodes(
    second: &ArithmaExpression,
    lo: f64,
    hi: f64,
    eps: f64,
    budget: f64,
) -> Result<Vec<f64>, String> {
    let cap = (budget * DENSITY_NODE_CAP).ceil() as usize + DENSITY_NODE_SLACK;
    let mut out = vec![lo];
    while out[out.len() - 1] < hi {
        if out.len() > cap {
            return Err(format!("detail_density: node count exceeded {cap} on [{lo}, {hi}]"));
        }
        out.push(next_node(second, out[out.len() - 1], hi, eps)?);
    }
    Ok(out)
}

/// Stationary and inflection positions of `expr` over `[lo, hi]`.
fn special_points(expr: &ArithmaExpression, lo: f64, hi: f64) -> Result<(Vec<f64>, Vec<f64>), String> {
    let analyser = ArithmaCriticalPoints::with_config(ArithmaCriticalPointsConfig {
        convergence_threshold: DENSITY_ROOT_RESIDUAL,
        max_search_iterations: DENSITY_SCAN_CELLS,
        ..ArithmaCriticalPointsConfig::default()
    });
    let range = ArithmaSearchRange::new(lo, hi);
    let stationary = analyser.find_stationary_points(expr, DENSITY_VAR, range)?;
    let inflections = analyser.find_inflection_points(expr, DENSITY_VAR, range)?;
    Ok((
        stationary.iter().map(|p| p.x).collect(),
        inflections.iter().map(|p| p.x).collect(),
    ))
}

/// Detail density of `expr(x)` over `[lo, hi]` for interpolation tolerance `eps`.
///
/// Nodes are marched so each cell's bound `h² max|f''| / 8` just meets `eps`
/// (equidistribution of `∫ ρ dx` with the cell maximum, not the mean);
/// `total` is that integral and the node count tracks it within a fraction of
/// a percent. Kinks (a jump in `f'`) are not visible to
/// the symbolic derivative: pass a smooth surrogate. Fails early, naming the
/// point, when `f''` is non-finite on the sample grid.
pub fn detail_density(
    expr: &ArithmaExpression,
    lo: f64,
    hi: f64,
    eps: f64,
) -> Result<Density, String> {
    validate(lo, hi, eps)?;
    let second = differentiate(&differentiate(expr, DENSITY_VAR)?, DENSITY_VAR)?;
    let total = total_density(&second, lo, hi, eps)?;
    let nodes = place_nodes(&second, lo, hi, eps, total)?;
    let (stationary, inflections) = special_points(expr, lo, hi)?;
    Ok(Density {
        nodes,
        total,
        inflections,
        stationary,
    })
}
