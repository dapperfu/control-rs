//! Time domain simulation of linear systems (port of `control/timeresp.py`).
//!
//! * [`data`]: `TimeResponseData` / `TimeResponseList` result containers
//! * [`simulate`]: `forced_response`, `step_response`, `initial_response`, `impulse_response`
//! * [`stepinfo`]: `step_info`
//! * [`timevec`]: automatic time vector selection

pub mod data;
pub mod simulate;
pub mod stepinfo;
pub mod timevec;

pub use data::{
    NdArray, TimeResponseData, TimeResponseDataOptions, TimeResponseList, TimeSignal, process_labels,
    process_time_response,
};
pub use simulate::{
    ArrayArg, ForcedResponseOptions, StepResponseOptions, forced_response, forced_response_list, impulse_response,
    impulse_response_list, initial_response, initial_response_list, step_response, step_response_list,
};
pub use stepinfo::{StepInfo, StepInfoOptions, StepInfoResult, step_info, step_info_data, step_info_siso_data};
pub use timevec::{default_time_vector, default_time_vector_list, ideal_tfinal_and_dt};
