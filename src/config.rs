//! Package-wide default parameters (`control.config`).
//!
//! Python keeps a mutable module-level dict `control.config.defaults`. Here
//! the dictionary is thread-local, keyed by `"module.param"`, with
//! [`serde_json::Value`] values so strings, numbers, lists and dicts can be
//! stored exactly as in python.

use std::cell::RefCell;
use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::error::{Error, Result};

/// Value type stored in the defaults dictionary.
pub type ConfigValue = Value;

/// Defaults dictionary type.
pub type Defaults = BTreeMap<String, Value>;

fn factory_defaults() -> Defaults {
    let entries: Vec<(&str, Value)> = vec![
        ("control.default_dt", json!(0)),
        ("control.squeeze_frequency_response", Value::Null),
        ("control.squeeze_time_response", Value::Null),
        (
            "ctrlplot.rcParams",
            json!({"axes.labelsize": "small", "axes.titlesize": "small",
                   "figure.titlesize": "medium", "legend.fontsize": "x-small",
                   "xtick.labelsize": "small", "ytick.labelsize": "small"}),
        ),
        ("forced_response.return_x", json!(false)),
        ("freqplot.Hz", json!(false)),
        ("freqplot.dB", json!(false)),
        ("freqplot.deg", json!(true)),
        ("freqplot.feature_periphery_decades", json!(1)),
        ("freqplot.freq_label", json!("Frequency [{units}]")),
        ("freqplot.grid", json!(true)),
        ("freqplot.magnitude_label", json!("Magnitude")),
        ("freqplot.number_of_samples", json!(1000)),
        ("freqplot.share_frequency", json!("col")),
        ("freqplot.share_magnitude", json!("row")),
        ("freqplot.share_phase", json!("row")),
        ("freqplot.title_frame", json!("axes")),
        ("freqplot.wrap_phase", json!(false)),
        ("iosys.converted_system_name_prefix", json!("")),
        ("iosys.converted_system_name_suffix", json!("$converted")),
        ("iosys.duplicate_system_name_prefix", json!("")),
        ("iosys.duplicate_system_name_suffix", json!("$copy")),
        ("iosys.indexed_system_name_prefix", json!("")),
        ("iosys.indexed_system_name_suffix", json!("$indexed")),
        ("iosys.linearized_system_name_prefix", json!("")),
        ("iosys.linearized_system_name_suffix", json!("$linearized")),
        ("iosys.repr_format", json!("eval")),
        ("iosys.repr_show_count", json!(true)),
        ("iosys.sampled_system_name_prefix", json!("")),
        ("iosys.sampled_system_name_suffix", json!("$sampled")),
        ("iosys.state_name_delim", json!("_")),
        ("nichols.grid", json!(true)),
        ("nyquist.arrow_size", json!(8)),
        ("nyquist.arrows", json!(3)),
        ("nyquist.blend_fraction", json!(0.15)),
        (
            "nyquist.circle_style",
            json!({"color": "black", "linestyle": "dashed", "linewidth": 1}),
        ),
        ("nyquist.encirclement_threshold", json!(0.05)),
        ("nyquist.indent_direction", json!("right")),
        ("nyquist.indent_points", json!(200)),
        ("nyquist.indent_radius", json!(0.0001)),
        ("nyquist.max_curve_magnitude", json!(15)),
        ("nyquist.max_curve_offset", json!(0.02)),
        ("nyquist.mirror_style", json!(["--", ":"])),
        ("nyquist.primary_style", json!(["-", "-."])),
        ("nyquist.start_marker", json!("o")),
        ("nyquist.start_marker_size", json!(4)),
        ("optimal.minimize_kwargs", json!({})),
        ("optimal.minimize_method", Value::Null),
        ("optimal.minimize_options", json!({})),
        ("optimal.solve_ivp_method", Value::Null),
        ("optimal.solve_ivp_options", json!({})),
        ("phaseplot.arrow_size", json!(8)),
        ("phaseplot.arrow_style", Value::Null),
        ("phaseplot.arrows", json!(2)),
        ("phaseplot.separatrices_radius", json!(0.1)),
        ("pzmap.buffer_factor", json!(1.05)),
        ("pzmap.expansion_factor", json!(1.8)),
        ("pzmap.grid", json!(false)),
        ("pzmap.marker_size", json!(6)),
        ("pzmap.marker_width", json!(1.5)),
        ("rlocus.grid", json!(true)),
        ("sisotool.initial_gain", json!(1)),
        ("statesp.latex_maxsize", json!(10)),
        ("statesp.latex_num_format", json!(".3g")),
        ("statesp.latex_repr_type", json!("partitioned")),
        ("statesp.remove_useless_states", json!(false)),
        (
            "timeplot.input_props",
            json!([{"color": "tab:red"}, {"color": "tab:purple"}, {"color": "tab:brown"},
                   {"color": "tab:olive"}, {"color": "tab:cyan"}]),
        ),
        (
            "timeplot.output_props",
            json!([{"color": "tab:blue"}, {"color": "tab:orange"}, {"color": "tab:green"},
                   {"color": "tab:pink"}, {"color": "tab:gray"}]),
        ),
        ("timeplot.sharex", json!("col")),
        ("timeplot.sharey", json!(false)),
        ("timeplot.time_label", json!("Time [s]")),
        (
            "timeplot.trace_props",
            json!([{"linestyle": "-"}, {"linestyle": "--"}, {"linestyle": ":"}, {"linestyle": "-."}]),
        ),
        ("xferfcn.display_format", json!("poly")),
        ("xferfcn.floating_point_format", json!(".4g")),
    ];
    entries
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
}

thread_local! {
    static DEFAULTS: RefCell<Defaults> = RefCell::new(factory_defaults());
}

/// Purpose: Read access to the package defaults dictionary (`control.config.defaults`).
/// Rationale: A thread-local copy replaces python's module dict; this returns a snapshot.
/// Reference: Req: SRS-CONFIG-001, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/config.py, defaults
pub fn defaults() -> Defaults {
    DEFAULTS.with(|d| d.borrow().clone())
}

/// Look up one default value by its full `"module.param"` key.
pub fn get(key: &str) -> Option<Value> {
    DEFAULTS.with(|d| d.borrow().get(key).cloned())
}

/// Look up a numeric default (`None` if missing or not numeric).
pub fn get_f64(key: &str) -> Option<f64> {
    get(key).and_then(|v| v.as_f64())
}

/// Look up a boolean default (`None` if missing or not a bool).
pub fn get_bool(key: &str) -> Option<bool> {
    get(key).and_then(|v| v.as_bool())
}

/// Look up a string default (`None` if missing or not a string).
pub fn get_str(key: &str) -> Option<String> {
    get(key).and_then(|v| v.as_str().map(str::to_string))
}

/// Register additional defaults (used by modules that own their own
/// parameters). Existing keys are left untouched.
pub fn register_defaults(entries: &[(&str, Value)]) {
    DEFAULTS.with(|d| {
        let mut d = d.borrow_mut();
        for (k, v) in entries {
            d.entry((*k).to_string()).or_insert_with(|| v.clone());
        }
    });
}

/// Purpose: Set default values of parameters for a module (`set_defaults`).
/// Rationale: Keyword arguments become a slice of `(key, value)` pairs; unknown keys are rejected like python's TypeError.
/// Reference: Req: SRS-CONFIG-002, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/config.py, set_defaults
pub fn set_defaults(module: &str, keywords: &[(&str, Value)]) -> Result<()> {
    DEFAULTS.with(|d| {
        let mut d = d.borrow_mut();
        for (key, _) in keywords {
            let keyname = format!("{module}.{key}");
            if !d.contains_key(&keyname) && !d.contains_key(&format!("deprecated.{keyname}")) {
                return Err(Error::Type(format!("unrecognized keyword: {key}")));
            }
        }
        for (key, val) in keywords {
            d.insert(format!("{module}.{key}"), val.clone());
        }
        Ok(())
    })
}

/// Purpose: Reset all defaults to their factory values (`reset_defaults`).
/// Rationale: Rebuild the dictionary but keep keys registered by other modules.
/// Reference: Req: SRS-CONFIG-003, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/config.py, reset_defaults
pub fn reset_defaults() {
    DEFAULTS.with(|d| {
        let mut d = d.borrow_mut();
        for (k, v) in factory_defaults() {
            d.insert(k, v);
        }
    });
}

/// Purpose: Use MATLAB compatible configuration settings (`use_matlab_defaults`).
/// Rationale: Same keys and values as python.
/// Reference: Req: SRS-CONFIG-004, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/config.py, use_matlab_defaults
pub fn use_matlab_defaults() {
    set_defaults(
        "freqplot",
        &[
            ("dB", json!(true)),
            ("deg", json!(true)),
            ("Hz", json!(false)),
            ("grid", json!(true)),
        ],
    )
    .expect("known keys");
    set_defaults("freqplot", &[("magnitude_label", json!("Magnitude"))]).expect("known keys");
}

/// Purpose: Use Feedback Systems (FBS) compatible settings (`use_fbs_defaults`).
/// Rationale: Same keys and values as python.
/// Reference: Req: SRS-CONFIG-005, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/config.py, use_fbs_defaults
/// Reference: K. J. Astrom, R. M. Murray, Feedback Systems, 2nd ed., Princeton University Press, 2021
pub fn use_fbs_defaults() {
    set_defaults(
        "freqplot",
        &[
            ("dB", json!(false)),
            ("deg", json!(true)),
            ("Hz", json!(false)),
            ("grid", json!(false)),
        ],
    )
    .expect("known keys");
    set_defaults("freqplot", &[("magnitude_label", json!("Gain"))]).expect("known keys");
    set_defaults("nyquist", &[("mirror_style", json!("--"))]).expect("known keys");
}

fn parse_version(version: &str) -> Option<(u32, u32, u32)> {
    let v = version.strip_prefix(['v', 'V']).unwrap_or(version);
    if let Some(r) = version.strip_prefix("REL-0.") {
        if let Ok(m @ 1..=2) = r.parse::<u32>() {
            return Some((0, m, 0));
        }
    }
    let early = version
        .strip_prefix("control-0.")
        .or_else(|| v.strip_prefix("0."));
    if let Some(r) = early {
        let b = r.as_bytes();
        if b.len() == 2 && (b'3'..=b'6').contains(&b[0]) && (b'a'..=b'd').contains(&b[1]) {
            return Some((0, u32::from(b[0] - b'0'), u32::from(b[1] - b'a' + 1)));
        }
    }
    let parts: Vec<&str> = v.split('.').collect();
    if (parts.len() == 2 || parts.len() == 3)
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit()))
    {
        let n: Vec<u32> = parts.iter().map(|p| p.parse().unwrap_or(0)).collect();
        return Some((n[0], n[1], *n.get(2).unwrap_or(&0)));
    }
    None
}

/// Purpose: Restore defaults of an earlier python-control release (`use_legacy_defaults`).
/// Rationale: Version parsing and the (intentionally verbatim) python release conditions are reproduced.
/// Reference: Req: SRS-CONFIG-006, plans/20261219_124159_port-python-control-to-rust.md
/// Reference: python-control/control/config.py, use_legacy_defaults
pub fn use_legacy_defaults(version: &str) -> Result<(u32, u32, u32)> {
    let (major, minor, patch) = parse_version(version)
        .ok_or_else(|| Error::Value("Version number not recognized. Try M.N.P format.".into()))?;
    reset_defaults();
    let set = |m: &str, kw: &[(&str, Value)]| set_defaults(m, kw).expect("known keys");
    // Python precedence: `major == 0 and minor < 10 or (minor == 10 and patch < 2)`.
    if (major == 0 && minor < 10) || (minor == 10 && patch < 2) {
        set(
            "nyquist",
            &[
                ("arrows", json!(2)),
                ("max_curve_magnitude", json!(20)),
                ("blend_fraction", json!(0)),
                ("indent_points", json!(50)),
            ],
        );
    }
    if (major == 0 && minor < 9) || (minor == 9 && patch < 2) {
        set(
            "nyquist",
            &[
                ("indent_radius", json!(0.1)),
                ("max_curve_magnitude", json!(f64::MAX)),
                ("max_curve_offset", json!(0)),
                ("primary_style", json!(["-", "-"])),
                ("mirror_style", json!(["--", "--"])),
                ("start_marker_size", json!(0)),
            ],
        );
    }
    if major == 0 && minor < 9 {
        set("control", &[("default_dt", Value::Null)]);
        set(
            "iosys",
            &[
                ("state_name_delim", json!(".")),
                ("duplicate_system_name_prefix", json!("copy of ")),
                ("duplicate_system_name_suffix", json!("")),
                ("linearized_system_name_prefix", json!("")),
                ("linearized_system_name_suffix", json!("_linearized")),
            ],
        );
        set("statesp", &[("remove_useless_states", json!(true))]);
        set("forced_response", &[("return_x", json!(true))]);
        set("control", &[("squeeze_time_response", json!(true))]);
        set("nyquist", &[("mirror_style", json!("-"))]);
    }
    Ok((major, minor, patch))
}
