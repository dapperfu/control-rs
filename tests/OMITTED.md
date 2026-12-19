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
statefbk_test.py::test_lqr_call_format / test_lqr_errors (TypeError "unrecognized keywords", "must pass an array") / test_statefbk_errors (FutureWarning 'type', duplicate keywords) — python *args/**kwargs and type checks; Rust signatures are typed (lqr/lqr_sys, LqrOptions, StatefbkOptions).
statefbk_test.py::test_lqr_slycot_not_installed / testLQR_warning / testDLQR_warning / test_care / test_dare — slycot availability and warnings; SLICOT is always present via rlicot, care/dare are covered in tests/mateqn.rs.
statefbk_test.py::test_gainsched_unicycle / test_gainsched_1d / test_gainsched_default_indices / test_create_statefbk_params — gain-scheduled and parameterized nonlinear controllers need scipy interpolators and a NonlinearIOSystem controller; create_statefbk_iosystem returns NotImplemented for gain scheduling after the python argument checks (errors covered in tests/statefbk.rs).
statefbk_test.py::test_statefbk_iosys (rss-random variants, 'nonlinear'/'iosystem' linearize) — replaced by deterministic systems in tests/statefbk.rs; nonlinear controller types return their equivalent linear realization.
stochsys_test.py::test_estimator_iosys / statefbk_test.py::test_statefbk_iosys_unused with estimator=create_estimator_iosystem(...) — create_statefbk_iosystem accepts a linear StateSpace estimator only; a NonlinearIOSystem estimator is not yet supported.
stochsys_test.py::test_lqe_call_format / test_estimator_errors (TypeError, tf input) / test_oep / test_mhe / test_indices — python keyword/type errors, and optimal-estimation problems that belong to optimal.py (tests/optimal.rs).
robust_test.py::TestAugw siso_almost_equal sub-block checks — covered by the augw fixture cases (exact A, B, C, D) in tests/robust.rs.
passivity_test.py::test_oo_style — python method syntax (sys.ispassive()); covered by ispassive tests.
sysnorm_test.py MATLAB comparisons — encoded in tests/fixtures/sysnorm.json and run for both slycot and scipy methods.
nlsys_test.py::test_ICsystem_str, test_nlsys_params_str — python __str__/repr formatting of function objects; no Rust equivalent
nlsys_test.py::test_lti_nlsys_response, test_nlsys_impulse — depend on timeresp step/impulse_response (W1-C); input_output_response itself is covered
interconnect_test.py::test_summing_junction, test_summation_exceptions — summing_junction belongs to statesp (foundation tests)
interconnect_test.py::test_interconnect_implicit(rss/tf parametrizations), test_interconnect_docstring, test_interconnect_doctest, test_interconnect_series/feedback/partial_feedback, test_interconnect_rewrite, test_string_inputoutput, test_linear_interconnect, test_interconnect_zero_input_one_output, test_interconnect_exceptions — represented by tests/nlsys.rs interconnect cases; python warning/isinstance checks and tf-based systems not ported
optimal_test.py::test_discrete_lqr, test_mpc_iosystem_aircraft, test_mpc_iosystem_rename, test_optimal_logging, test_optimal_doc, test_ocp_argument_errors, test_oep_argument_errors, test_optimal_basis_simple, test_constraint_specification — slycot/logging/kwargs-error checks are python-only; slow doc examples omitted
flatsys_test.py::(kinematic car, bspline and constraint variants), bspline_test.py::(remaining cases) — long nonlinear optimization examples not ported; core APIs covered in tests/flatsys.rs
sisotool_test.py::test_sisotool (mouse-click gain updates), rlocus_test.py::test_root_locus_zoom, test_root_locus_plots(interactive=True) — interactive matplotlib event handling; sisotool/rootlocus_pid_designer data side is in tests/sisotool.rs
freqplot_test.py::(figure/axes/legend/title layout checks on matplotlib artists), nyquist_test.py::test_linestyle_checks, test_nyquist_legacy, test_nyquist_arrows, kwargs_test.py — matplotlib artist and kwargs plumbing; plot data covered by the ControlPlot checks in tests/freqplot.rs
freqplot_test.py, nyquist_test.py, pzmap_test.py, descfcn_test.py — python warning assertions (pytest.warns) are not ported; the crate does not emit python warnings
nichols_test.py::test_ax, test_labels_clipped, test_minimal_phase, test_fixed_view — matplotlib axes state; nichols.json closed_loop_contours case uses complex magnitudes and is replaced by real-valued python reference values
descfcn_test.py::test_static_nonlinear_call (NonlinearIOSystem SIMO/MISO parts) — covered by nlsys; saturation call tested in tests/descfcn.rs
grid.py (sgrid axisartist curvilinear grid) — matplotlib axisartist rendering; tick-radius placement approximated, see src/grid.rs

## Per-test omissions from the W2 audit (see tests/PORTING.md)
bdalg_test.py::TestFeedback.testSSTF — python test body is `pass` (not implemented upstream)
bdalg_test.py::TestFeedback.testTFSS — python test body is `pass` (not implemented upstream)
config_test.py::TestConfig.test_get_param — tests private _get_param kwargs helper
config_test.py::TestConfig.test_default_deprecation — FutureWarning on deprecated keys (python warnings)
config_test.py::TestConfig.test_fbs_bode — reads matplotlib line data
config_test.py::TestConfig.test_matlab_bode — reads matplotlib line data
config_test.py::TestConfig.test_custom_bode_default — reads matplotlib line data
config_test.py::TestConfig.test_bode_number_of_samples — reads matplotlib line data
config_test.py::TestConfig.test_bode_feature_periphery_decade — reads matplotlib line data
config_test.py::TestConfig.test_get_param_last — tests private _get_param kwargs helper
config_test.py::TestConfig.test_repr_format — eval() of repr string is python-only
config_test.py::test_config_context_manager — python context manager on defaults dict
ctrlplot_test.py::test_find_respplot_functions — introspects python module namespace for *_plot functions
ctrlplot_test.py::test_plot_ax_processing — matplotlib ax keyword reuse
ctrlplot_test.py::test_tickmark_label_processing — matplotlib tick label visibility
ctrlplot_test.py::test_deprecation_warnings — checks pytest.warns FutureWarning only
descfcn_test.py::test_describing_function_plot — matplotlib artists
discrete_test.py::TestDiscrete.test_sample_system_prewarp_warning — checks pytest.warns UserWarning only
discrete_test.py::TestDiscrete.test_discrete_bode — compares bode() of a discrete tf via matplotlib wrapper; discrete frequency response is covered in tests/freqplot.rs
docstrings_test.py::test_parameter_docs — python docstring checks
docstrings_test.py::test_deprecated_functions — python docstring checks
docstrings_test.py::test_iosys_primary_classes — python docstring checks
docstrings_test.py::test_iosys_attribute_lists — python docstring checks
docstrings_test.py::test_iosys_container_classes — python docstring checks
docstrings_test.py::test_iosys_intermediate_classes — python docstring checks
docstrings_test.py::test_iosys_factory_functions — python docstring checks
docstrings_test.py::test_check_parameter_docs — python docstring checks
flatsys_test.py::TestFlatSys.test_kinematic_car_ocp — NOT PORTED: constrained kinematic-car OCP over several solver methods/initial guesses (slow, solver-specific)
flatsys_test.py::TestFlatSys.test_flatsys_factory_function — checks python function-object identity and positional/keyword argument forms of fs.flatsys; the Rust factory has one typed signature (used in tests/flatsys.rs::test_nonlinear_flat_system)
frd_test.py::TestFRD.testBadInputType — frd() with missing or non-numeric arguments is rejected by the Rust type system at compile time
frd_test.py::TestFRD.test_string_representation — only prints the object (capsys), no assertion
frd_test.py::TestFRD.test_freqresp_deprecated — python deprecation warning
frd_test.py::TestFRD.test_repr_str — python repr()/eval round-trip text formatting
frd_test.py::TestFRD.test_unrecognized_keyword — python **kwargs TypeError; Rust options are typed
frd_test.py::test_to_pandas — pandas DataFrame output
frd_test.py::test_signal_labels — numpy string-key indexing of response arrays (python __getitem__ plumbing); Rust indexes by position
freqplot_test.py::test_manual_response_limits — matplotlib autoscaled ylim sharing between subplot rows
freqplot_test.py::test_line_styles — matplotlib linestyle/color kwargs of Line2D objects
freqplot_test.py::test_first_arg_listable — python single-object vs list return-type polymorphism; Rust APIs always take and return lists
freqplot_test.py::test_bode_share_options — matplotlib sharex/sharey axis linking
freqplot_test.py::test_freqplot_omega_limits — visible matplotlib tick positions
freqplot_test.py::test_gangof4_trace_labels — matplotlib legend label text of plotted lines
freqplot_test.py::test_freqplot_line_labels — matplotlib legend label text of plotted lines
freqplot_test.py::test_line_labels_bode — matplotlib legend label text of plotted lines
freqplot_test.py::test_freqplot_ax_keyword — matplotlib ax= keyword reuse of existing Axes
freqplot_test.py::test_suptitle — matplotlib suptitle x position and set_plot_title frame/kwargs
freqplot_test.py::test_freqresplist_unknown_kw — python unknown **kwargs error; Rust options are typed
freqplot_test.py::test_singular_values_plot_colors — matplotlib colour cycle of plotted lines
freqresp_test.py::test_bode_basic — control.matlab bode() wrapper drawing matplotlib lines; bode data covered by tests/freqplot.rs::fixture_frequency_response
freqresp_test.py::test_superimpose — counts matplotlib Line2D objects of superimposed legacy bode() calls
freqresp_test.py::test_bode_margin — reads coordinates of matplotlib margin marker lines; margins in the plot title are covered by tests/freqplot.rs::test_bode_plot_layout
freqresp_test.py::test_options — config.defaults effect on matplotlib line counts and kwarg plumbing
freqresp_test.py::test_singular_values_plot_mpl_superimpose_nyq — inspects the matplotlib Nyquist-frequency marker line of superimposed plt figures
interconnect_test.py::test_summation_exceptions — non-string/int arguments (np.pi, dimension=False) cannot be expressed with typed SignalSpec/Option<usize>
interconnect_test.py::test_interconnect_docstring — docstring example
interconnect_test.py::test_interconnect_doctest — doctest example
iosys_test.py::TestIOSys.test_iosys_unspecified — needs an nlsys with no sizes; control_rs nlsys requires sizes (no deferred size inference)
iosys_test.py::TestIOSys.test_linearize_named_signals — sets python defaults for linearized-system naming via editsdefaults/copy_names kwargs plumbing; linearized names covered by tests/iosys.rs::test_extended_names
iosys_test.py::TestIOSys.test_connect_spec_warnings — checks pytest.warns text for deprecated connection forms
iosys_test.py::TestIOSys.test_sys_naming_convention — resets the global InputOutputSystem._idCounter and uses legacy 0.8.4 naming; generic sys[i] naming covered by tests/iosys.rs::test_labels_and_lookup
iosys_test.py::TestIOSys.test_signals_naming_convention_0_8_4 — legacy 0.8.4 naming defaults (python-only config path)
iosys_test.py::TestIOSys.test_linearize_concatenation — ragged nested x0 list ([0, array([0,0])]) has no typed equivalent; linearize takes a flat &[f64]
iosys_test.py::TestIOSys.test_operand_badtype — TypeError for non-system operands is enforced by the Rust type system
iosys_test.py::TestIOSys.test_neg_badsize — needs an nlsys with no sizes; control_rs nlsys requires sizes (no deferred size inference)
iosys_test.py::TestIOSys.test_bad_signal_list — TypeError for integer signal names; SignalSpec only holds a count or strings
iosys_test.py::TestIOSys.test_docstring_example — docstring example
iosys_test.py::test_input_output_broadcasting — ragged list broadcasting of U and X0 (python list-of-arrays); input_output_response takes one row per input and a flat X0
iosys_test.py::test_ss_nonlinear — deprecated ss(updfcn, outfcn) overload (FutureWarning); nlsys is the API, covered by tests/nlsys.rs::test_nlsys_basic
kwargs_test.py::test_kwarg_search — inspects python function signatures for **kwargs
kwargs_test.py::test_matplotlib_kwargs — matplotlib keyword plumbing
kwargs_test.py::test_response_plot_kwargs — matplotlib keyword plumbing
lti_test.py::TestLTI.test_squeeze_exceptions — squeeze keyword and non-1D omega arrays have no typed equivalent (Rust takes &[f64]/&[c64], no squeeze option)
margin_test.py::test_mimo_disk_margin_exception — checks the error raised when slycot is missing; SLICOT (rlicot) is always available
mateqn_test.py::TestMatrixEquations.test_lyap_g_ill_conditioned_E_scipy — pytest.warns on a UserWarning
mateqn_test.py::TestMatrixEquations.test_is_symmetric_complex_hermitian — complex Hermitian input to private _is_symmetric; the Rust solvers take real matrices only
matlab2_test.py::TestControlMatlab.test_dcgain_mimo — control.matlab wrapper is outside the SRS
matlab2_test.py::TestControlMatlab.test_dcgain_siso — control.matlab wrapper is outside the SRS
matlab2_test.py::TestControlMatlab.test_dcgain_2 — control.matlab wrapper is outside the SRS
matlab2_test.py::TestControlMatlab.test_step — control.matlab wrapper is outside the SRS
matlab2_test.py::TestControlMatlab.test_impulse — control.matlab wrapper is outside the SRS
matlab2_test.py::TestControlMatlab.test_impulse_mimo — control.matlab wrapper is outside the SRS
matlab2_test.py::TestControlMatlab.test_initial — control.matlab wrapper is outside the SRS
matlab2_test.py::TestControlMatlab.test_check_convert_shape — control.matlab wrapper is outside the SRS
matlab2_test.py::TestControlMatlab.test_lsim — control.matlab wrapper is outside the SRS
matlab2_test.py::TestControlMatlab.test_convert_MIMO_to_SISO — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testParallel — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testSeries — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testFeedback — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testPoleZero — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testPZmap — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testStep — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testStep_mimo — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testStepinfo — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testImpulse — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testImpulse_mimo — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testInitial — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testInitial_mimo — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testLsim — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testLsim_mimo — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.test_lsim_mimo_dtime — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testMargin — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testDcgain — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testDcgain_mimo — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testBode — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testRlocus — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testRlocus_list — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testNyquist — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testNichols — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testNichols_logspace — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testNichols_ngrid — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testFreqresp — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testEvalfr — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testEvalfr_mimo — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testHsvd — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testBalred — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testModred — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testPlace_varga — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testPlace — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testAcker — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testLQR — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testRss — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testDrss — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testCtrb — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testObsv — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testGram — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testPade — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testOpers — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testUnwrap — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testSISOssdata — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testMIMOssdata — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testSISOtfdata — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testDamp — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testConnect — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testConnect2 — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testFRD — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testMinreal — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testSS2cont — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.testCombi01 — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.test_tf_string_args — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.test_matlab_wrapper_exceptions — control.matlab wrapper is outside the SRS
matlab_test.py::TestMatlab.test_matlab_freqplot_passthru — control.matlab wrapper is outside the SRS
namedio_test.py::test_duplicate_sysname — only checks pytest.warns "duplicate object found"
namedio_test.py::test_named_signal_repr — eval(repr(NamedSignal)) round trip of numpy array reprs
nichols_test.py::TestNicholsGrid.test_ax — matplotlib current-axes (plt.gca/sca) handling
nichols_test.py::TestNicholsGrid.test_labels_clipped — matplotlib Text clip_on property
nlsys_test.py::test_lti_nlsys_response — initial/step/forced_response accept only the LTI System enum in control_rs; nonlinear-vs-linear simulation agreement covered by tests/iosys.rs::test_nonlinear_iosys
nlsys_test.py::test_nlsys_impulse — impulse_response takes the LTI System enum, so passing a nonlinear system is a compile error
nlsys_test.py::test_ICsystem_str — InterconnectedSystem has no str()/Display port; printed-form check is python-only
nyquist_test.py::test_linestyle_checks — matplotlib primary/mirror linestyle argument validation
nyquist_test.py::test_nyquist_legacy — legacy (count, contour) tuple return and python warnings
optimal_test.py::test_mpc_iosystem_aircraft — NOT PORTED: closed-loop MPC simulation of the aircraft model (slow test); MPC construction and saturation are covered by tests/optimal.rs::test_mpc_iosystem
optimal_test.py::test_optimal_logging — checks printed log output (capsys)
optimal_test.py::test_ocp_argument_errors — TypeError/unrecognized-keyword and constraint-tuple type plumbing with no typed equivalent
optimal_test.py::test_optimal_doc — NOT PORTED: documentation example (kinematic car OCP with several methods), slow
optimal_test.py::test_oep_argument_errors — unrecognized-keyword TypeErrors; the continuous-time MPC NotImplemented check is in tests/optimal.rs::test_mpc_iosystem
passivity_test.py::test_oo_style — python method alias sys.ispassive(); the Rust free function is tested in tests/passivity.rs::ispassive_ctime
phaseplot_test.py::TestPhasePlot.testInvPendLogtime — legacy logtime/timepts arrow placement on matplotlib quiver artists
phaseplot_test.py::TestPhasePlot.testNoArrows — legacy arrows=False only changes matplotlib artists
phaseplot_test.py::test_phase_plot_zorder — matplotlib zorder of artists
phaseplot_test.py::test_stream_plot_magnitude — matplotlib streamplot colormap/linewidth by magnitude
phaseplot_test.py::test_basic_phase_plots — documentation figure generation
pzmap_test.py::test_pzmap — checks matplotlib marker artists, axis titles and grid kwargs; pole/zero data covered by tests/pzmap.rs::fixture_pole_zero_map
response_test.py::test_response_plot — compares matplotlib figures from response.plot() against plot functions; the data paths are covered by tests/timeplot.rs, tests/freqplot.rs and tests/rlocus.rs
rlocus_test.py::TestRootLocus.test_root_locus_plot_grid — counts matplotlib grid line artists and AxisArtist spines
rlocus_test.py::TestRootLocus.test_root_locus_zoom — skipped in python (zoom no longer implemented), interactive toolbar
rlocus_test.py::test_root_locus_legacy — legacy matplotlib keyword handling (print_gain etc.)
rlocus_test.py::test_root_locus_documentation — documentation figure generation
slycot_convert_test.py::TestSlycot.testTF — calls the slycot tb04ad/td04ad wrappers directly and asserts nothing (comparisons commented out)
slycot_convert_test.py::TestSlycot.testFreqResp — tests the slycot wrappers tb04ad/td04ad directly (RLICOT's domain); ss<->tf round-trip frequency responses are checked in tests/convert.rs::test_convert
statefbk_test.py::TestStatefbk.testCtrbNdim1 — 1-D numpy array coercion of B; Rust takes a typed n x m Mat
statefbk_test.py::TestStatefbk.testObsvNdim1 — 1-D numpy array coercion of C; Rust takes a typed p x n Mat
statefbk_test.py::TestStatefbk.test_lqr_slycot_not_installed — slycot availability; Rust always has the native SLICOT port
statefbk_test.py::TestStatefbk.testLQR_warning — pytest.warns on a UserWarning
statefbk_test.py::TestStatefbk.testDLQR_warning — pytest.warns on a UserWarning
statefbk_test.py::test_gainsched_unicycle — gain-scheduled controller needs a NonlinearIOSystem plant; control_rs create_statefbk_iosystem returns NotImplemented for gain scheduling (documented Assumption)
statefbk_test.py::test_gainsched_1d — gain-scheduled simulation; control_rs returns NotImplemented for gain scheduling (documented Assumption)
statefbk_test.py::test_gainsched_default_indices — gain-scheduled simulation; control_rs returns NotImplemented for gain scheduling (documented Assumption)
statefbk_test.py::test_create_statefbk_params — params dict of a nonlinear (unicycle) plant; Rust create_statefbk_iosystem takes a StateSpace plant
statesp_test.py::TestStateSpace.test_constructor_warns — pytest.warns on ambiguous python argument forms (no typed equivalent)
statesp_test.py::TestStateSpace.test_copy_constructor — python array aliasing; Rust value semantics make copies independent
statesp_test.py::TestStateSpace.test_copy_constructor_nodt — marked skip "obsolete test" in python (deletes the dt attribute)
statesp_test.py::TestStateSpace.test_array_access_ss_failure — python single-index __getitem__ IOError; Rust subsystem() always takes output and input lists
statesp_test.py::TestStateSpace.test_matrix_to_state_space — numpy.matrix input (deprecated numpy type)
statesp_test.py::TestLTIConverter.test_returnScipySignalLTI — returns scipy.signal.lti objects
statesp_test.py::TestLTIConverter.test_returnScipySignalLTI_error — scipy.signal.lti conversion errors
statesp_test.py::test_xferfcn_ndarray_precedence — numpy __array_priority__ operator dispatch
statesp_test.py::test_params_warning — pytest.warns "params keyword ignored" (Rust dynamics/output take no params)
statesp_test.py::test_convenience_aliases — python method aliases returning plot/response objects and TypeError on unknown kwargs
stochsys_test.py::test_mhe — NOT PORTED: moving-horizon estimator simulation (create_mhe_iosystem over a noisy random response) has no Rust test yet
timeplot_test.py::test_axes_setup — matplotlib axes reuse (ax keyword, existing figures)
timeplot_test.py::test_relabel — relabels matplotlib legend artists after plotting
timeplot_test.py::test_legend_customization — matplotlib legend kwargs (fontsize/loc)
timeresp_test.py::TestTimeresp.test_impulse_response_mimo — list-of-indices NotImplementedError and MIMO impulse shapes have no typed equivalent beyond test_step_response_mimo (single usize index types)
timeresp_test.py::TestTimeresp.test_impulse_response_warnD — checks pytest.warns UserWarning only
timeresp_test.py::TestTimeresp.test_step_robustness — marked @pytest.mark.slycot (MIMO tf→ss needs slycot)
timeresp_test.py::TestTimeresp.test_squeeze_exception — squeeze is a typed Option<bool>; invalid values cannot be expressed
timeresp_test.py::test_no_pandas — pandas import availability
timeresp_test.py::test_timeresp_aliases — keyword alias plumbing (T/U/X0 vs timepts/inputs/initial_state) has no typed equivalent
trdata_test.py::test_trdata_multitrace — ambiguous-shape ndarray inference across many multi_trace inputs; shape errors covered by tests/trdata.rs::test_trdata_exceptions
type_conversion_test.py::test_interconnect — checks python's run-time choice of result class (StateSpace vs NonlinearIOSystem); Rust interconnect has a fixed return type
xferfcn_input_test.py::test_clean_part — normalizes python scalars/lists/tuples/numpy dtypes; Rust takes typed Vec<Vec<Vec<f64>>>
xferfcn_input_test.py::test_clean_part_bad_input — TypeError for strings/4-D arrays; rejected at compile time in Rust
xferfcn_test.py::TestXferFcn.test_constructor_bad_input_type — Rust types reject non-numeric input at compile time
xferfcn_test.py::TestXferFcn.test_constructor_nodt — deletes the dt attribute from a python object; no typed equivalent
xferfcn_test.py::TestXferFcn.test_constructor_double_dt — positional vs keyword dt with pytest.warns; no kwargs in Rust
xferfcn_test.py::TestXferFcn.test_pow — fractional exponent ValueError; Rust pow takes i32, so it cannot be expressed
xferfcn_test.py::TestXferFcn.test_freqresp_deprecated — python deprecation warning
xferfcn_test.py::TestXferFcn.test_printing_zpk_format — python format-spec strings for zpk printing (str.format based); default zpk format covered by test_printing_zpk
xferfcn_test.py::TestXferFcn.test_printing_zpk_mimo — MIMO zpk layout with python's verbatim block headers; SISO zpk covered by test_printing_zpk
xferfcn_test.py::TestXferFcn.test_html_repr — Jupyter HTML layout; LaTeX body checked in test_loadable_repr_and_html
xferfcn_test.py::TestLTIConverter.test_returnScipySignalLTI — scipy.signal.lti objects
xferfcn_test.py::TestLTIConverter.test_returnScipySignalLTI_error — scipy.signal.lti objects
xferfcn_test.py::test_xferfcn_ndarray_precedence — numpy __array_priority__ dispatch; Rust operator types are static
