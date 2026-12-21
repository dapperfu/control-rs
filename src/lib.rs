//! control_rs: a 1:1 Rust port of python-control.
//!
//! Module layout mirrors `control/<module>.py`; the crate root re-exports
//! the public names of the python `control` namespace.

pub mod config;
pub mod ctrlutil;
pub mod error;
pub mod exception;
pub mod frdata;
pub mod iosys;
pub mod linalg;
pub mod linalg_fast;
pub mod lti;
pub mod sisotool;
pub mod rlocus;
pub mod pzmap;
pub mod grid;
pub mod descfcn;
pub mod nichols;
pub mod freqplot;
pub mod margins;
pub mod mateqn;
pub mod statesp;
pub mod xferfcn;

// wave-1 modules (each agent adds its own `pub mod` line and re-exports below)
pub mod bdalg;
pub mod canonical;
pub mod modelsimp;
pub mod sysnorm;
pub mod passivity;
pub mod stochsys;
pub mod statefbk;
pub mod robust;
pub mod flatsys;
pub mod nlsys;
pub mod optimal;
pub mod optimize;
pub mod delay;
pub mod dtime;
pub mod ctrlplot;
pub mod ode;
pub mod phaseplot;
pub mod timeplot;
pub mod timeresp;

pub use config::{
    defaults, reset_defaults, set_defaults, use_fbs_defaults, use_legacy_defaults,
    use_matlab_defaults,
};
pub use ctrlutil::{db2mag, issys, mag2db, unwrap};
pub use error::{Error, Result};
pub use exception::{cvxopt_check, pandas_check, slycot_check};
pub use frdata::{FRD, FrequencyResponseData, frd, frd_from};
pub use iosys::{
    InputOutputSystem, IoOptions, IoSignals, NamedSignal, SignalSpec, Timebase, common_timebase,
    iosys_repr, isctime, isdtime, issiso, timebase,
};
pub use linalg::{CMat, Mat, c64};
pub use lti::{
    FrequencyResponseOptions, Lti, System, bandwidth, damp, dcgain, evalfr, freqresp,
    frequency_response, poles, zeros,
};
pub use mateqn::{care, dare, dlyap, lyap};
pub use statesp::{
    LinearICSystem, RssOptions, SampleMethod, StateSpace, drss, linfnorm, rss, ss, ss_from, ss2io,
    ssdata, summing_junction, tf2io, tf2ss,
};
pub use xferfcn::{TransferFunction, ss2tf, tf, tf_from, tf_siso, tf_var, tfdata, zpk};
pub use delay::pade;
pub use dtime::{SampleSystemOptions, c2d, sample_system};
pub use margins::{disk_margins, margin, phase_crossover_frequencies, stability_margins};
pub use bdalg::{
    Block, append, combine_tf, connect, feedback, negate, parallel, series, split_tf,
};
pub use canonical::{
    bdschur, canonical_form, modal_form, observable_form, reachable_form, similarity_transform,
};
pub use modelsimp::{
    MarkovOptions, ModelReductionOptions, balanced_reduction, balred, eigensys_realization, era,
    hankel_singular_values, hsvd, markov, minimal_realization, minreal, model_reduction, modred,
};
pub use freqplot::{FrequencyResponseList, NyquistResponseData, NyquistResponseList, bode, bode_plot, gangof4, gangof4_plot, gangof4_response, nyquist, nyquist_plot, nyquist_response, singular_values_plot, singular_values_response};
pub use nichols::{nichols, nichols_grid, nichols_plot};
pub use descfcn::{DescribingFunctionNonlinearity, DescribingFunctionResponse, describing_function, describing_function_plot, describing_function_response, friction_backlash_nonlinearity, relay_hysteresis_nonlinearity, saturation_nonlinearity};
pub use pzmap::{PoleZeroData, PoleZeroList, pole_zero_map, pole_zero_plot, pzmap};
pub use rlocus::{rlocus, root_locus, root_locus_map, root_locus_plot};
pub use sisotool::{rootlocus_pid_designer, sisotool};
pub use passivity::{get_input_ff_index, get_output_fb_index, ispassive, solve_passivity_LMI};
pub use robust::{augw, h2syn, hinfsyn, mixsyn};
pub use statefbk::{
    acker, create_statefbk_iosystem, ctrb, dlqr, gram, lqr, obsv, place, place_acker, place_varga,
};
pub use stochsys::{correlation, create_estimator_iosystem, dlqe, lqe, white_noise};
pub use sysnorm::{norm, system_norm};
pub use nlsys::{
    InputOutputResponse, InterconnectedSystem, NonlinearIOSystem, OperatingPoint, connection_table,
    find_eqpt, find_operating_point, input_output_response, interconnect, linearize, nlsys,
};

/// Purpose: Reset faer's global parallelism to single-threaded when the library loads.
/// Rationale: faer's `rayon` feature is enabled only so the LU behind `linalg::solve` can thread large matrices, and that feature switches faer's default for every other operation to multi-threaded. Measured threading did not help below n = 1536, so everything else stays `Par::Seq`; a program can still call `faer::set_global_parallelism` after start-up.
/// Constraints: Runs before `main`; it only stores an atomic and touches no other runtime state.
/// Reference: Req: SRS-STATESP-012, plans/20261220_193608_faer-lu-for-solve-inv.md
#[ctor::ctor(unsafe)]
fn faer_sequential_by_default() {
    faer::set_global_parallelism(faer::Par::Seq);
}
