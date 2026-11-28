//====== Arithma/rust/arithma_core/src/numerical/mod.rs ======//
//!copyright (c) 2025 Andrew Keith Watts. All rights reserved.
//!
//!This is the intellectual property of Andrew Keith Watts. Unauthorized
//!reproduction, distribution, or modification of this code, in whole or in part,
//!without the express written permission of Andrew Keith Watts is strictly prohibited.
//!
//!For inquiries, please contact AndrewKWatts@Gmail.com

//! # Numerical methods
//!
//! Bisection, Newton-Raphson, secant; critical-point and interval analysis.
//! Mirrors `pt_arithmos::math::numerical`.
//!
//! ## Submodules
//!
//! - [`methods`] — the generic `solve_with_method` dispatcher and the
//!   underlying iterative solvers.
//! - [`critical_points`] — local maxima/minima/saddles.
//! - [`interval_analysis`] — interval arithmetic for guaranteed bounds.
//! - [`precise_interval`] — exact-rational evaluation of closed-form
//!   constant expressions to a requested bit precision.
//! - [`root_finding`] — bisection / Newton-Raphson / secant.

pub mod critical_points;
pub mod detail_density;
pub mod interval_analysis;
pub mod methods;
pub mod precise_interval;
pub mod root_finding;

pub use critical_points::{ArithmaCriticalPoint, ArithmaCriticalPointKind};
pub use detail_density::{detail_density, Density};
pub use interval_analysis::ArithmaInterval;
pub use methods::{solve_with_method, ArithmaNumericalMethod};
pub use crate::rational::Rational;
pub use precise_interval::{evaluate_precise, PreciseInterval};
pub use root_finding::{
    find_root_bisection, find_root_newton_raphson, find_root_secant, ArithmaRootFindingConfig,
    ArithmaRootFindingResult,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numerical_re_exports_resolve() {
        let _: Option<ArithmaInterval> = None;
        let _: Option<ArithmaNumericalMethod> = None;
    }
}
