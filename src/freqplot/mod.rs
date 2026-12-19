//! Frequency domain plots (`control/freqplot.py`): Bode, Nyquist, singular
//! value and gang-of-four plots. Each plot function returns the computed
//! data in a backend-neutral [`crate::ctrlplot::ControlPlot`].

pub mod bode;
pub mod gangof4;
pub mod nyquist;
pub mod singular_values;

pub use bode::{BodeData, BodePlotOptions, DisplayMargins, WrapPhase, bode, bode_data, bode_plot};
pub use gangof4::{gangof4, gangof4_plot, gangof4_response};
pub use nyquist::{
    IndentDirection, NyquistPlotOptions, NyquistResponseData, NyquistResponseList,
    NyquistResponseOptions, gen_prefix, get_pow1000, nyquist, nyquist_plot,
    nyquist_plot_responses, nyquist_response,
};
pub use singular_values::{
    SingularValuesOptions, singular_values_plot, singular_values_plot_responses,
    singular_values_response,
};

use crate::ctrlplot::ControlPlot;
use crate::error::{Error, Result};
use crate::frdata::FrequencyResponseData;

/// Purpose: List of frequency responses (`FrequencyResponseList`).
/// Rationale: A `Vec` newtype whose `plot()` dispatches on the common `plot_type` (`bode`, `nichols`, `svplot`) as python.
/// Reference: Req: SRS-FREQPLOT-012, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/freqplot.py, FrequencyResponseList
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrequencyResponseList(pub Vec<FrequencyResponseData>);

impl std::ops::Deref for FrequencyResponseList {
    type Target = Vec<FrequencyResponseData>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl FrequencyResponseList {
    /// Plot with the plot type of the responses (or `plot_type` if given).
    pub fn plot(&self, plot_type: Option<&str>) -> Result<ControlPlot> {
        let pt = match plot_type {
            Some(p) => p.to_string(),
            None => {
                let mut pt: Option<String> = None;
                for r in &self.0 {
                    let t = r.plot_type.clone().unwrap_or_else(|| "bode".into());
                    if pt.as_ref().is_some_and(|p| *p != t) {
                        return Err(Error::Type(
                            "inconsistent plot_types in data; set plot_type to 'bode', 'nichols', or 'svplot'".into(),
                        ));
                    }
                    pt = Some(t);
                }
                pt.unwrap_or_else(|| "bode".into())
            }
        };
        let systems: Vec<crate::lti::System> = self.0.iter().cloned().map(Into::into).collect();
        match pt.as_str() {
            "bode" => bode_plot(&systems, &BodePlotOptions::default()),
            "svplot" => singular_values_plot_responses(&self.0, &SingularValuesOptions::default()),
            "nichols" => crate::nichols::nichols_plot(&systems, &Default::default()),
            _ => Err(Error::Value(format!("unknown plot type '{pt}'"))),
        }
    }
}
