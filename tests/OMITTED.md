statesp_test.py::test_returnScipySignalLTI — returns a scipy.signal object; only the shape fixture is checked.
statesp_test.py::test_constructor_warns / test_copy_constructor — python argument-type and copy semantics have no Rust equivalent.
statesp_test.py::test_matrix_to_state_space — numpy.matrix deprecation path.
xferfcn_test.py::test_constructor_bad_input_type — Rust types reject non-numeric input at compile time.
xferfcn_test.py::test_freqresp_deprecated / test_returnScipySignalLTI — python deprecation warnings and scipy objects.
xferfcn_test.py::test_html_repr — Jupyter HTML layout; only the LaTeX body is checked.
config_test.py::test_get_param / test_kwarg_* — python keyword-argument plumbing replaced by Options structs.
bdalg_test.py::test_feedback_args (non-system arguments) / TestEnsureTf::test_error_ensure (non-numeric input) — Rust types reject these at compile time.
bdalg_test.py::testConnect FutureWarning check — the python deprecation warning is not emitted.
modelsimp_test.py::testMarkovSignature (positional-argument count errors, TimeResponseData input) — Rust signatures fix the arguments; TimeResponseData is passed as its outputs/inputs arrays.
modelsimp_test.py::testModredUnstable / discrete_test.py::test_sample_system_prewarp_warning (pytest.warns) — python warnings have no Rust equivalent (written to stderr).
timeresp_test.py::test_timeresp_aliases / test_squeeze_exception / test_forced_response_legacy (kwarg aliases, invalid squeeze values) — keyword aliases and untyped squeeze values do not exist with typed Options structs.
timeresp_test.py::test_impulse_response_warnD / test_step_info_invalid warnings / test_no_pandas — python warnings and pandas availability have no Rust equivalent (to_pandas returns a column table).
timeresp_test.py tests passing NonlinearIOSystem to forced/step responses — nlsys systems are simulated with nlsys::input_output_response; timeresp takes LTI systems.
timeplot_test.py::test_response_plots (matplotlib rendering parameters), test_axes_setup, test_linestyles, test_relabel (FutureWarning) — matplotlib Axes/Line2D internals; layout, labels, legends and colours are covered in tests/timeplot.rs.
ctrlplot_test.py::test_find_respplot_functions / test_plot_ax_processing / test_tickmark_label_processing / test_rcParams font rendering / test_deprecation_warnings — inspect matplotlib objects or python warnings; data-level equivalents are in tests/ctrlplot.rs.
phaseplot_test.py::test_phase_plot_zorder / test_stream_plot_magnitude / test_basic_phase_plots (savefigs) — matplotlib zorder, colormap and streamplot rendering details; streamplot returns gridded field data instead.
