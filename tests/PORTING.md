# python-control test port map (SSS-TEST-001)

One row per `def test*` in python-control/control/tests/*.py (838 tests, 50 files with tests): the Rust test that covers it, or OMITTED with the reason. Omissions are also listed in tests/OMITTED.md.

| python test | Rust counterpart |
|---|---|
| bdalg_test.py::TestFeedback.testScalarScalar | tests/bdalg.rs::test_scalar_scalar |
| bdalg_test.py::TestFeedback.testScalarSS | tests/bdalg.rs::test_scalar_ss |
| bdalg_test.py::TestFeedback.testScalarTF | tests/bdalg.rs::test_scalar_tf |
| bdalg_test.py::TestFeedback.testSSScalar | tests/bdalg.rs::test_ss_scalar |
| bdalg_test.py::TestFeedback.testSSSS1 | tests/bdalg.rs::test_ss_ss1 |
| bdalg_test.py::TestFeedback.testSSSS2 | tests/bdalg.rs::test_ss_ss2 |
| bdalg_test.py::TestFeedback.test_mimo_ss_scalar_feedback | tests/bdalg.rs::test_mimo_ss_scalar_feedback |
| bdalg_test.py::TestFeedback.testSSTF | OMITTED — python test body is `pass` (not implemented upstream) |
| bdalg_test.py::TestFeedback.testTFScalar | tests/bdalg.rs::test_tf_scalar_and_tftf |
| bdalg_test.py::TestFeedback.testTFSS | OMITTED — python test body is `pass` (not implemented upstream) |
| bdalg_test.py::TestFeedback.testTFTF | tests/bdalg.rs::test_tf_scalar_and_tftf |
| bdalg_test.py::TestFeedback.testLists | tests/bdalg.rs::test_lists |
| bdalg_test.py::TestFeedback.testMimoSeries | tests/bdalg.rs::test_mimo_series |
| bdalg_test.py::TestFeedback.test_feedback_args | tests/bdalg.rs::test_feedback_args |
| bdalg_test.py::TestFeedback.testConnect | tests/bdalg.rs::test_connect |
| bdalg_test.py::test_bdalg_update_names | tests/bdalg.rs::test_bdalg_update_names |
| bdalg_test.py::test_bdalg_udpate_names_errors | tests/bdalg.rs::test_bdalg_update_names_errors |
| bdalg_test.py::TestEnsureTf.test_ensure | tests/bdalg.rs::test_ensure_tf |
| bdalg_test.py::TestEnsureTf.test_error_ensure | tests/bdalg.rs::test_ensure_tf |
| bdalg_test.py::TestTfCombineSplit.test_combine_tf | tests/bdalg.rs::test_combine_tf_mixed |
| bdalg_test.py::TestTfCombineSplit.test_split_tf | tests/bdalg.rs::fixture_cases |
| bdalg_test.py::TestTfCombineSplit.test_error_combine_tf | tests/bdalg.rs::test_error_combine_tf |
| bspline_test.py::test_bspline_basis | tests/flatsys.rs::fixture_basis_bspline |
| bspline_test.py::test_double_integrator | tests/flatsys.rs::test_bspline_double_integrator |
| bspline_test.py::test_kinematic_car | tests/flatsys.rs::test_bspline_kinematic_car |
| bspline_test.py::test_kinematic_car_multivar | tests/flatsys.rs::test_bspline_kinematic_car |
| bspline_test.py::test_bspline_errors | tests/flatsys.rs::test_bspline_errors_and_multivar |
| canonical_test.py::TestCanonical.test_reachable_form | tests/canonical.rs::test_reachable_form |
| canonical_test.py::TestCanonical.test_unreachable_system | tests/canonical.rs::test_unreachable_unobservable |
| canonical_test.py::TestCanonical.test_observable_form | tests/canonical.rs::test_observable_form |
| canonical_test.py::TestCanonical.test_observable_form_MIMO | tests/canonical.rs::test_observable_form_mimo |
| canonical_test.py::TestCanonical.test_unobservable_system | tests/canonical.rs::test_unreachable_unobservable |
| canonical_test.py::TestCanonical.test_arguments | tests/canonical.rs::test_arguments |
| canonical_test.py::TestCanonical.test_similarity | tests/canonical.rs::test_similarity |
| canonical_test.py::test_bdschur_ref | tests/canonical.rs::test_bdschur_ref |
| canonical_test.py::test_bdschur_sort | tests/canonical.rs::test_bdschur_sort |
| canonical_test.py::test_bdschur_defective | tests/canonical.rs::test_bdschur_defective_empty_errors |
| canonical_test.py::test_bdschur_empty | tests/canonical.rs::test_bdschur_defective_empty_errors |
| canonical_test.py::test_bdschur_condmax_lt_1 | tests/canonical.rs::test_bdschur_defective_empty_errors |
| canonical_test.py::test_bdschur_invalid_sort | tests/canonical.rs::test_bdschur_defective_empty_errors |
| canonical_test.py::test_modal_form | tests/canonical.rs::test_modal_form |
| canonical_test.py::test_modal_form_condmax | tests/canonical.rs::test_modal_form_condmax |
| canonical_test.py::test_modal_form_sort | tests/canonical.rs::test_modal_form_sort |
| canonical_test.py::test_modal_form_empty | tests/canonical.rs::test_modal_form_empty |
| config_test.py::TestConfig.test_set_defaults | tests/config.rs::test_set_defaults |
| config_test.py::TestConfig.test_get_param | OMITTED — tests private _get_param kwargs helper |
| config_test.py::TestConfig.test_default_deprecation | OMITTED — FutureWarning on deprecated keys (python warnings) |
| config_test.py::TestConfig.test_fbs_bode | OMITTED — reads matplotlib line data |
| config_test.py::TestConfig.test_matlab_bode | OMITTED — reads matplotlib line data |
| config_test.py::TestConfig.test_custom_bode_default | OMITTED — reads matplotlib line data |
| config_test.py::TestConfig.test_bode_number_of_samples | OMITTED — reads matplotlib line data |
| config_test.py::TestConfig.test_bode_feature_periphery_decade | OMITTED — reads matplotlib line data |
| config_test.py::TestConfig.test_reset_defaults | tests/config.rs::test_reset_defaults |
| config_test.py::TestConfig.test_legacy_defaults | tests/config.rs::test_legacy_defaults_versions |
| config_test.py::TestConfig.test_change_default_dt | tests/config.rs::test_change_default_dt |
| config_test.py::TestConfig.test_change_default_dt_static | tests/config.rs::test_change_default_dt_static |
| config_test.py::TestConfig.test_get_param_last | OMITTED — tests private _get_param kwargs helper |
| config_test.py::TestConfig.test_system_indexing | tests/config.rs::test_system_indexing |
| config_test.py::TestConfig.test_repr_format | OMITTED — eval() of repr string is python-only |
| config_test.py::test_config_context_manager | OMITTED — python context manager on defaults dict |
| convert_test.py::TestConvert.testConvert | tests/convert.rs::test_convert |
| convert_test.py::TestConvert.testConvertMIMO | tests/convert.rs::test_convert_mimo |
| convert_test.py::TestConvert.testTf2ssStaticSiso | tests/convert.rs::test_tf2ss_static_siso_mimo |
| convert_test.py::TestConvert.testTf2ssStaticMimo | tests/convert.rs::test_tf2ss_static_siso_mimo |
| convert_test.py::TestConvert.testSs2tfStaticSiso | tests/convert.rs::test_ss2tf_static_siso_mimo |
| convert_test.py::TestConvert.testSs2tfStaticMimo | tests/convert.rs::test_ss2tf_static_siso_mimo |
| convert_test.py::TestConvert.testTf2SsDuplicatePoles | tests/convert.rs::test_tf2ss_duplicate_poles |
| convert_test.py::TestConvert.test_tf2ss_robustness | tests/convert.rs::test_tf2ss_robustness |
| convert_test.py::TestConvert.test_tf2ss_nonproper | tests/convert.rs::test_tf2ss_nonproper |
| ctrlplot_test.py::test_find_respplot_functions | OMITTED — introspects python module namespace for *_plot functions |
| ctrlplot_test.py::test_plot_ax_processing | OMITTED — matplotlib ax keyword reuse |
| ctrlplot_test.py::test_plot_label_processing | tests/ctrlplot.rs::test_process_legend_keywords_and_labels |
| ctrlplot_test.py::test_plot_linestyle_processing | tests/ctrlplot.rs::test_line_labels_colors_arrows |
| ctrlplot_test.py::test_siso_plot_legend_processing | tests/ctrlplot.rs::test_make_legend_labels |
| ctrlplot_test.py::test_mimo_plot_legend_processing | tests/ctrlplot.rs::test_process_legend_keywords_and_labels |
| ctrlplot_test.py::test_plot_title_processing | tests/ctrlplot.rs::test_update_plot_title_merge |
| ctrlplot_test.py::test_tickmark_label_processing | OMITTED — matplotlib tick label visibility |
| ctrlplot_test.py::test_rcParams | tests/ctrlplot.rs::test_rcParams |
| ctrlplot_test.py::test_deprecation_warnings | OMITTED — checks pytest.warns FutureWarning only |
| ctrlplot_test.py::test_ControlPlot_init | tests/ctrlplot.rs::test_ControlPlot_init_and_title |
| ctrlplot_test.py::test_pole_zero_subplots | tests/ctrlplot.rs::test_pole_zero_subplots |
| ctrlutil_test.py::TestUtils.test_unwrap_increasing | tests/ctrlutil.rs::test_unwrap_increasing |
| ctrlutil_test.py::TestUtils.test_unwrap_decreasing | tests/ctrlutil.rs::test_unwrap_decreasing |
| ctrlutil_test.py::TestUtils.test_unwrap_inc_degrees | tests/ctrlutil.rs::test_unwrap_inc_degrees |
| ctrlutil_test.py::TestUtils.test_unwrap_dec_degrees | tests/ctrlutil.rs::test_unwrap_dec_degrees |
| ctrlutil_test.py::TestUtils.test_unwrap_large_skips | tests/ctrlutil.rs::test_unwrap_large_skips |
| ctrlutil_test.py::TestUtils.test_unwrap_list | tests/ctrlutil.rs::test_unwrap_list |
| ctrlutil_test.py::TestUtils.test_db2mag | tests/ctrlutil.rs::test_db_mag |
| ctrlutil_test.py::TestUtils.test_db2mag_array | tests/ctrlutil.rs::test_db_mag |
| ctrlutil_test.py::TestUtils.test_mag2db | tests/ctrlutil.rs::test_db_mag |
| ctrlutil_test.py::TestUtils.test_mag2db_array | tests/ctrlutil.rs::test_db_mag |
| ctrlutil_test.py::TestUtils.test_issys | tests/ctrlutil.rs::test_issys |
| delay_test.py::TestPade.testRefs | tests/delay.rs::test_refs |
| delay_test.py::TestPade.testTvalues | tests/delay.rs::test_t_values |
| delay_test.py::TestPade.testErrors | tests/delay.rs::test_errors |
| delay_test.py::TestPade.testNumdeg | tests/delay.rs::test_numdeg |
| delay_test.py::TestPade.testT0 | tests/delay.rs::test_t0 |
| descfcn_test.py::test_static_nonlinear_call | tests/descfcn.rs::test_saturation_call_and_static |
| descfcn_test.py::test_saturation_describing_function | tests/descfcn.rs::fixture_analytic |
| descfcn_test.py::test_describing_function | tests/descfcn.rs::test_describing_function_methods |
| descfcn_test.py::test_describing_function_response | tests/descfcn.rs::fixture_describing_function_response |
| descfcn_test.py::test_describing_function_plot | OMITTED — matplotlib artists |
| descfcn_test.py::test_describing_function_exceptions | tests/descfcn.rs::test_describing_function_exceptions |
| discrete_test.py::TestDiscrete.testCompatibleTimebases | tests/discrete.rs::test_CompatibleTimebases |
| discrete_test.py::TestDiscrete.testSystemInitialization | tests/discrete.rs::test_SystemInitialization_and_CopyConstructor |
| discrete_test.py::TestDiscrete.testCopyConstructor | tests/discrete.rs::test_SystemInitialization_and_CopyConstructor |
| discrete_test.py::TestDiscrete.test_timebase | tests/discrete.rs::test_timebase |
| discrete_test.py::TestDiscrete.test_timebase_conversions | tests/discrete.rs::test_timebase_conversions |
| discrete_test.py::TestDiscrete.testisdtime | tests/discrete.rs::test_isdtime_isctime |
| discrete_test.py::TestDiscrete.testisctime | tests/discrete.rs::test_isdtime_isctime |
| discrete_test.py::TestDiscrete.testAddition | tests/discrete.rs::test_Addition_Multiplication_Feedback |
| discrete_test.py::TestDiscrete.testMultiplication | tests/discrete.rs::test_Addition_Multiplication_Feedback |
| discrete_test.py::TestDiscrete.testFeedback | tests/discrete.rs::test_Addition_Multiplication_Feedback |
| discrete_test.py::TestDiscrete.testSimulation | tests/discrete.rs::test_Simulation |
| discrete_test.py::TestDiscrete.test_sample_system | tests/dtime.rs::test_sample_system |
| discrete_test.py::TestDiscrete.test_sample_system_prewarp | tests/dtime.rs::test_sample_system_prewarp |
| discrete_test.py::TestDiscrete.test_sample_system_prewarp_warning | OMITTED — checks pytest.warns UserWarning only |
| discrete_test.py::TestDiscrete.test_sample_system_errors | tests/dtime.rs::test_sample_system_errors |
| discrete_test.py::TestDiscrete.test_sample_ss | tests/dtime.rs::test_sample_ss |
| discrete_test.py::TestDiscrete.test_sample_tf | tests/dtime.rs::test_sample_tf |
| discrete_test.py::TestDiscrete.test_discrete_bode | OMITTED — compares bode() of a discrete tf via matplotlib wrapper; discrete frequency response is covered in tests/freqplot.rs |
| discrete_test.py::TestDiscrete.test_signal_names | tests/statesp.rs::test_sample_named_signals |
| discrete_test.py::test_c2d_matched | tests/discrete.rs::test_c2d_matched |
| discrete_test.py::test_c2d_matched_origin | tests/discrete.rs::test_c2d_matched_origin |
| discrete_test.py::test_c2d_matched_integrator | tests/discrete.rs::test_c2d_matched_integrator |
| docstrings_test.py::test_parameter_docs | OMITTED — python docstring checks |
| docstrings_test.py::test_deprecated_functions | OMITTED — python docstring checks |
| docstrings_test.py::test_iosys_primary_classes | OMITTED — python docstring checks |
| docstrings_test.py::test_iosys_attribute_lists | OMITTED — python docstring checks |
| docstrings_test.py::test_iosys_container_classes | OMITTED — python docstring checks |
| docstrings_test.py::test_iosys_intermediate_classes | OMITTED — python docstring checks |
| docstrings_test.py::test_iosys_factory_functions | OMITTED — python docstring checks |
| docstrings_test.py::test_check_parameter_docs | OMITTED — python docstring checks |
| flatsys_test.py::TestFlatSys.test_double_integrator | tests/flatsys.rs::test_double_integrator |
| flatsys_test.py::TestFlatSys.test_kinematic_car | tests/flatsys.rs::test_kinematic_car |
| flatsys_test.py::TestFlatSys.test_kinematic_car_ocp | OMITTED — NOT PORTED: constrained kinematic-car OCP over several solver methods/initial guesses (slow, solver-specific) |
| flatsys_test.py::TestFlatSys.test_flat_default_output | tests/flatsys.rs::test_flat_default_output |
| flatsys_test.py::TestFlatSys.test_flat_cost_constr | tests/flatsys.rs::test_point_to_point_with_cost_and_constraints |
| flatsys_test.py::TestFlatSys.test_flat_solve_ocp | tests/flatsys.rs::test_solve_flat_optimal |
| flatsys_test.py::TestFlatSys.test_solve_flat_ocp_scalar_timepts | tests/flatsys.rs::test_solve_flat_ocp_scalar_timepts |
| flatsys_test.py::TestFlatSys.test_bezier_basis | tests/flatsys.rs::fixture_basis_bezier4 |
| flatsys_test.py::TestFlatSys.test_basis_derivs | tests/flatsys.rs::fixture_basis_poly4 |
| flatsys_test.py::TestFlatSys.test_point_to_point_errors | tests/flatsys.rs::test_point_to_point_errors |
| flatsys_test.py::TestFlatSys.test_solve_flat_ocp_errors | tests/flatsys.rs::test_solve_flat_ocp_errors |
| flatsys_test.py::TestFlatSys.test_response | tests/flatsys.rs::test_response |
| flatsys_test.py::TestFlatSys.test_basis_class | tests/flatsys.rs::test_basis_class |
| flatsys_test.py::TestFlatSys.test_flatsys_factory_function | OMITTED — checks python function-object identity and positional/keyword argument forms of fs.flatsys; the Rust factory has one typed signature (used in tests/flatsys.rs::test_nonlinear_flat_system) |
| frd_test.py::TestFRD.testBadInputType | OMITTED — frd() with missing or non-numeric arguments is rejected by the Rust type system at compile time |
| frd_test.py::TestFRD.testInconsistentDimension | tests/frdata.rs::test_inconsistent_dimension |
| frd_test.py::TestFRD.testSISOtf | tests/frdata.rs::test_siso_tf |
| frd_test.py::TestFRD.testOperators | tests/frdata.rs::test_operators |
| frd_test.py::TestFRD.testOperatorsTf | tests/frdata.rs::test_operators |
| frd_test.py::TestFRD.testbdalg | tests/frdata.rs::test_bdalg |
| frd_test.py::TestFRD.testFeedback | tests/frdata.rs::test_feedback |
| frd_test.py::TestFRD.testAppendSiso | tests/frdata.rs::test_append_siso |
| frd_test.py::TestFRD.testAppendMimo | tests/frdata.rs::test_append_mimo |
| frd_test.py::TestFRD.testAuto | tests/frdata.rs::test_auto |
| frd_test.py::TestFRD.testNyquist | tests/nyquist.rs::test_nyquist_frd |
| frd_test.py::TestFRD.testMIMO | tests/frdata.rs::test_mimo |
| frd_test.py::TestFRD.testMIMOfb | tests/frdata.rs::test_mimo |
| frd_test.py::TestFRD.testMIMOfb2 | tests/frdata.rs::test_mimo_fb2 |
| frd_test.py::TestFRD.testMIMOMult | tests/frdata.rs::test_mimo |
| frd_test.py::TestFRD.testMIMOSmooth | tests/frdata.rs::test_mimo_smooth |
| frd_test.py::TestFRD.testAgainstOctave | tests/frdata.rs::test_against_octave |
| frd_test.py::TestFRD.test_string_representation | OMITTED — only prints the object (capsys), no assertion |
| frd_test.py::TestFRD.test_frequency_mismatch | tests/frdata.rs::test_frequency_mismatch |
| frd_test.py::TestFRD.test_size_mismatch | tests/frdata.rs::test_size_mismatch |
| frd_test.py::TestFRD.test_operator_conversion | tests/frdata.rs::test_operator_conversion |
| frd_test.py::TestFRD.test_add_sub_mimo_siso | tests/frdata.rs::test_add_sub_mimo_siso |
| frd_test.py::TestFRD.test_mul_mimo_siso | tests/frdata.rs::test_mul_mimo_siso |
| frd_test.py::TestFRD.test_truediv_mimo_siso | tests/frdata.rs::test_mul_mimo_siso |
| frd_test.py::TestFRD.test_rtruediv_mimo_siso | tests/frdata.rs::test_mul_mimo_siso |
| frd_test.py::TestFRD.test_rmul_mimo_siso | tests/frdata.rs::test_mul_mimo_siso |
| frd_test.py::TestFRD.test_eval | tests/frdata.rs::test_eval |
| frd_test.py::TestFRD.test_freqresp_deprecated | OMITTED — python deprecation warning |
| frd_test.py::TestFRD.test_repr_str | OMITTED — python repr()/eval round-trip text formatting |
| frd_test.py::TestFRD.test_unrecognized_keyword | OMITTED — python **kwargs TypeError; Rust options are typed |
| frd_test.py::test_named_signals | tests/frdata.rs::test_named_signals |
| frd_test.py::test_to_pandas | OMITTED — pandas DataFrame output |
| frd_test.py::test_frequency_response | tests/frdata.rs::test_frequency_response |
| frd_test.py::test_signal_labels | OMITTED — numpy string-key indexing of response arrays (python __getitem__ plumbing); Rust indexes by position |
| freqplot_test.py::test_response_plots | tests/freqplot.rs::test_bode_plot_layout |
| freqplot_test.py::test_manual_response_limits | OMITTED — matplotlib autoscaled ylim sharing between subplot rows |
| freqplot_test.py::test_line_styles | OMITTED — matplotlib linestyle/color kwargs of Line2D objects |
| freqplot_test.py::test_basic_freq_plots | tests/freqplot.rs::test_bode_plot_layout |
| freqplot_test.py::test_gangof4_plots | tests/freqplot.rs::test_gangof4_and_sv_plots |
| freqplot_test.py::test_first_arg_listable | OMITTED — python single-object vs list return-type polymorphism; Rust APIs always take and return lists |
| freqplot_test.py::test_bode_share_options | OMITTED — matplotlib sharex/sharey axis linking |
| freqplot_test.py::test_freqplot_plot_type | tests/freqplot.rs::test_frequency_response_list_plot |
| freqplot_test.py::test_freqplot_omega_limits | OMITTED — visible matplotlib tick positions |
| freqplot_test.py::test_gangof4_trace_labels | OMITTED — matplotlib legend label text of plotted lines |
| freqplot_test.py::test_freqplot_line_labels | OMITTED — matplotlib legend label text of plotted lines |
| freqplot_test.py::test_line_labels_bode | OMITTED — matplotlib legend label text of plotted lines |
| freqplot_test.py::test_freqplot_ax_keyword | OMITTED — matplotlib ax= keyword reuse of existing Axes |
| freqplot_test.py::test_mixed_systypes | tests/freqplot.rs::test_mixed_systypes |
| freqplot_test.py::test_suptitle | OMITTED — matplotlib suptitle x position and set_plot_title frame/kwargs |
| freqplot_test.py::test_freqplot_errors | tests/freqplot.rs::test_freqplot_errors |
| freqplot_test.py::test_freqresplist_unknown_kw | OMITTED — python unknown **kwargs error; Rust options are typed |
| freqplot_test.py::test_display_margins | tests/freqplot.rs::test_display_margins |
| freqplot_test.py::test_singular_values_plot_colors | OMITTED — matplotlib colour cycle of plotted lines |
| freqresp_test.py::test_freqresp_siso_legacy | tests/freqresp.rs::test_freqresp_siso |
| freqresp_test.py::test_freqresp_siso | tests/freqresp.rs::test_freqresp_siso |
| freqresp_test.py::test_freqresp_mimo_legacy | tests/freqresp.rs::test_freqresp_mimo |
| freqresp_test.py::test_freqresp_mimo | tests/freqresp.rs::test_freqresp_mimo |
| freqresp_test.py::test_bode_basic | OMITTED — control.matlab bode() wrapper drawing matplotlib lines; bode data covered by tests/freqplot.rs::fixture_frequency_response |
| freqresp_test.py::test_nyquist_basic | tests/freqplot.rs::test_nyquist_basic |
| freqresp_test.py::test_superimpose | OMITTED — counts matplotlib Line2D objects of superimposed legacy bode() calls |
| freqresp_test.py::test_doubleint | tests/freqresp.rs::test_doubleint |
| freqresp_test.py::test_bode_margin | OMITTED — reads coordinates of matplotlib margin marker lines; margins in the plot title are covered by tests/freqplot.rs::test_bode_plot_layout |
| freqresp_test.py::test_discrete | tests/freqresp.rs::test_discrete |
| freqresp_test.py::test_options | OMITTED — config.defaults effect on matplotlib line counts and kwarg plumbing |
| freqresp_test.py::test_initial_phase | tests/freqresp.rs::test_initial_phase |
| freqresp_test.py::test_phase_wrap | tests/freqresp.rs::test_phase_wrap |
| freqresp_test.py::test_phase_wrap_multiple_systems | tests/freqresp.rs::test_phase_wrap_multiple_systems |
| freqresp_test.py::test_freqresp_warn_infinite | tests/freqresp.rs::test_freqresp_warn_infinite |
| freqresp_test.py::test_dcgain_consistency | tests/freqresp.rs::test_dcgain_consistency |
| freqresp_test.py::test_singular_values_plot | tests/freqresp.rs::test_singular_values_plot |
| freqresp_test.py::test_singular_values_plot_mpl_base | tests/freqplot.rs::test_gangof4_and_sv_plots |
| freqresp_test.py::test_singular_values_plot_mpl_superimpose_nyq | OMITTED — inspects the matplotlib Nyquist-frequency marker line of superimposed plt figures |
| freqresp_test.py::test_freqresp_omega_limits | tests/freqresp.rs::test_freqresp_omega_limits |
| input_element_int_test.py::TestTfInputIntElement.test_tf_den_with_numpy_int_element | tests/xferfcn.rs::test_tf_ss_input_with_int_element |
| input_element_int_test.py::TestTfInputIntElement.test_tf_num_with_numpy_int_element | tests/xferfcn.rs::test_tf_ss_input_with_int_element |
| input_element_int_test.py::TestTfInputIntElement.test_tf_input_with_int_element | tests/xferfcn.rs::test_tf_ss_input_with_int_element |
| input_element_int_test.py::TestTfInputIntElement.test_ss_input_with_int_element | tests/xferfcn.rs::test_tf_ss_input_with_int_element |
| input_element_int_test.py::TestTfInputIntElement.test_ss_input_with_0int_dcgain | tests/xferfcn.rs::test_tf_ss_input_with_int_element |
| interconnect_test.py::test_summing_junction | tests/interconnect.rs::test_summing_junction |
| interconnect_test.py::test_summation_exceptions | OMITTED — non-string/int arguments (np.pi, dimension=False) cannot be expressed with typed SignalSpec/Option<usize> |
| interconnect_test.py::test_interconnect_implicit | tests/nlsys.rs::test_interconnect_implicit_feedback |
| interconnect_test.py::test_interconnect_docstring | OMITTED — docstring example |
| interconnect_test.py::test_connection_table | tests/nlsys.rs::test_connection_table |
| interconnect_test.py::test_interconnect_exceptions | tests/interconnect.rs::test_interconnect_exceptions |
| interconnect_test.py::test_string_inputoutput | tests/interconnect.rs::test_string_inputoutput |
| interconnect_test.py::test_linear_interconnect | tests/interconnect.rs::test_interconnect_series |
| interconnect_test.py::test_interconnect_zero_input_one_output | tests/interconnect.rs::test_interconnect_zero_input_one_output |
| interconnect_test.py::test_interconnect_series | tests/interconnect.rs::test_interconnect_series |
| interconnect_test.py::test_interconnect_feedback | tests/interconnect.rs::test_interconnect_feedback |
| interconnect_test.py::test_interconnect_partial_feedback | tests/interconnect.rs::test_interconnect_partial_feedback |
| interconnect_test.py::test_interconnect_doctest | OMITTED — doctest example |
| interconnect_test.py::test_interconnect_rewrite | tests/interconnect.rs::test_interconnect_rewrite |
| interconnect_test.py::test_interconnect_params | tests/nlsys.rs::test_interconnect_params |
| interconnect_test.py::test_parallel_interconnect | tests/interconnect.rs::test_parallel_interconnect |
| iosys_test.py::TestIOSys.test_linear_iosys | tests/iosys.rs::test_linear_iosys |
| iosys_test.py::TestIOSys.test_tf2io | tests/iosys.rs::test_tf2io |
| iosys_test.py::TestIOSys.test_ss2io | tests/nlsys.rs::test_ss2io_conversion |
| iosys_test.py::TestIOSys.test_sstf_rename | tests/iosys.rs::test_sstf_rename |
| iosys_test.py::TestIOSys.test_iosys_unspecified | OMITTED — needs an nlsys with no sizes; control_rs nlsys requires sizes (no deferred size inference) |
| iosys_test.py::TestIOSys.test_iosys_print | tests/statesp.rs::test_str_and_repr |
| iosys_test.py::TestIOSys.test_nonlinear_iosys | tests/iosys.rs::test_nonlinear_iosys |
| iosys_test.py::TestIOSys.test_linearize | tests/iosys.rs::test_linearize |
| iosys_test.py::TestIOSys.test_linearize_named_signals | OMITTED — sets python defaults for linearized-system naming via editsdefaults/copy_names kwargs plumbing; linearized names covered by tests/iosys.rs::test_extended_names |
| iosys_test.py::TestIOSys.test_connect | tests/iosys.rs::test_connect |
| iosys_test.py::TestIOSys.test_connect_spec_variants | tests/iosys.rs::test_connect_spec_variants |
| iosys_test.py::TestIOSys.test_connect_spec_warnings | OMITTED — checks pytest.warns text for deprecated connection forms |
| iosys_test.py::TestIOSys.test_static_nonlinearity | tests/iosys.rs::test_static_nonlinearity |
| iosys_test.py::TestIOSys.test_algebraic_loop | tests/nlsys.rs::test_algebraic_loop |
| iosys_test.py::TestIOSys.test_summer | tests/iosys.rs::test_summer |
| iosys_test.py::TestIOSys.test_rmul | tests/iosys.rs::test_rmul |
| iosys_test.py::TestIOSys.test_neg | tests/nlsys.rs::test_parallel_and_series_ops |
| iosys_test.py::TestIOSys.test_feedback | tests/nlsys.rs::test_parallel_and_series_ops |
| iosys_test.py::TestIOSys.test_bdalg_functions | tests/iosys.rs::test_bdalg_functions |
| iosys_test.py::TestIOSys.test_algebraic_functions | tests/iosys.rs::test_algebraic_functions |
| iosys_test.py::TestIOSys.test_nonsquare_bdalg | tests/iosys.rs::test_nonsquare_bdalg |
| iosys_test.py::TestIOSys.test_discrete | tests/iosys.rs::test_discrete |
| iosys_test.py::TestIOSys.test_discrete_iosys | tests/iosys.rs::test_discrete_iosys |
| iosys_test.py::TestIOSys.test_find_eqpts_dfan | tests/nlsys.rs::fixture_find_eqpt_pendulum |
| iosys_test.py::TestIOSys.test_params | tests/nlsys.rs::test_interconnect_params |
| iosys_test.py::TestIOSys.test_named_signals | tests/iosys.rs::test_named_signals |
| iosys_test.py::TestIOSys.test_sys_naming_convention | OMITTED — resets the global InputOutputSystem._idCounter and uses legacy 0.8.4 naming; generic sys[i] naming covered by tests/iosys.rs::test_labels_and_lookup |
| iosys_test.py::TestIOSys.test_signals_naming_convention_0_8_4 | OMITTED — legacy 0.8.4 naming defaults (python-only config path) |
| iosys_test.py::TestIOSys.test_named_signals_linearize_inconsistent | tests/iosys.rs::test_named_signals_linearize_inconsistent |
| iosys_test.py::TestIOSys.test_linearize_concatenation | OMITTED — ragged nested x0 list ([0, array([0,0])]) has no typed equivalent; linearize takes a flat &[f64] |
| iosys_test.py::TestIOSys.test_lineariosys_statespace | tests/iosys.rs::test_lineariosys_statespace |
| iosys_test.py::TestIOSys.test_operand_conversion | tests/iosys.rs::test_operand_conversion |
| iosys_test.py::TestIOSys.test_operand_incompatible | tests/iosys.rs::test_operand_incompatible |
| iosys_test.py::TestIOSys.test_operand_badtype | OMITTED — TypeError for non-system operands is enforced by the Rust type system |
| iosys_test.py::TestIOSys.test_neg_badsize | OMITTED — needs an nlsys with no sizes; control_rs nlsys requires sizes (no deferred size inference) |
| iosys_test.py::TestIOSys.test_bad_signal_list | OMITTED — TypeError for integer signal names; SignalSpec only holds a count or strings |
| iosys_test.py::TestIOSys.test_docstring_example | OMITTED — docstring example |
| iosys_test.py::TestIOSys.test_duplicates | tests/iosys.rs::test_duplicates |
| iosys_test.py::test_linear_interconnection | tests/interconnect.rs::test_linear_interconnection |
| iosys_test.py::test_interconnect_name | tests/interconnect.rs::test_interconnect_name |
| iosys_test.py::test_interconnect_unused_input | tests/interconnect.rs::test_interconnect_unused_input |
| iosys_test.py::test_interconnect_unused_output | tests/interconnect.rs::test_interconnect_unused_output |
| iosys_test.py::test_interconnect_add_unused | tests/interconnect.rs::test_interconnect_add_unused |
| iosys_test.py::test_input_output_broadcasting | OMITTED — ragged list broadcasting of U and X0 (python list-of-arrays); input_output_response takes one row per input and a flat X0 |
| iosys_test.py::test_nonuniform_timepts | tests/iosys.rs::test_nonuniform_timepts |
| iosys_test.py::test_ss_nonlinear | OMITTED — deprecated ss(updfcn, outfcn) overload (FutureWarning); nlsys is the API, covered by tests/nlsys.rs::test_nlsys_basic |
| iosys_test.py::test_rss | tests/iosys.rs::test_rss |
| iosys_test.py::test_find_eqpt | tests/iosys.rs::test_find_eqpt |
| iosys_test.py::test_find_operating_point | tests/iosys.rs::test_find_operating_point |
| iosys_test.py::test_operating_point | tests/iosys.rs::test_operating_point |
| iosys_test.py::test_iosys_sample | tests/iosys.rs::test_iosys_sample |
| iosys_test.py::test_find_size | tests/iosys.rs::test_find_size |
| iosys_test.py::test_update_names | tests/iosys.rs::test_update_names |
| iosys_test.py::test_signal_indexing | tests/iosys.rs::test_signal_indexing |
| iosys_test.py::test_iosys_repr | tests/iosys.rs::test_repr_and_named_signal |
| iosys_test.py::test_relabeling | tests/iosys.rs::test_relabeling |
| iosys_test.py::test_signal_prefixing | tests/iosys.rs::test_signal_prefixing |
| kwargs_test.py::test_kwarg_search | OMITTED — inspects python function signatures for **kwargs |
| kwargs_test.py::test_unrecognized_kwargs | tests/kwargs.rs::test_interconnect_defaults |
| kwargs_test.py::test_matplotlib_kwargs | OMITTED — matplotlib keyword plumbing |
| kwargs_test.py::test_response_plot_kwargs | OMITTED — matplotlib keyword plumbing |
| kwargs_test.py::test_mutable_defaults | tests/kwargs.rs::test_fresh_defaults |
| lti_test.py::TestLTI.test_poles | tests/lti.rs::test_poles |
| lti_test.py::TestLTI.test_zeros | tests/lti.rs::test_zeros |
| lti_test.py::TestLTI.test_issiso | tests/lti.rs::test_issiso |
| lti_test.py::TestLTI.test_issiso_mimo | tests/lti.rs::test_issiso_mimo |
| lti_test.py::TestLTI.test_damp | tests/lti.rs::test_damp |
| lti_test.py::TestLTI.test_dcgain | tests/lti.rs::test_dcgain |
| lti_test.py::TestLTI.test_bandwidth | tests/lti.rs::test_bandwidth |
| lti_test.py::TestLTI.test_common_timebase | tests/lti.rs::test_common_timebase |
| lti_test.py::TestLTI.test_common_timebase_errors | tests/lti.rs::test_common_timebase_errors |
| lti_test.py::TestLTI.test_isdtime | tests/lti.rs::test_isdtime |
| lti_test.py::TestLTI.test_squeeze | tests/lti.rs::test_squeeze |
| lti_test.py::TestLTI.test_squeeze_exceptions | OMITTED — squeeze keyword and non-1D omega arrays have no typed equivalent (Rust takes &[f64]/&[c64], no squeeze option) |
| lti_test.py::test_subsys_indexing | tests/lti.rs::test_subsys_indexing |
| lti_test.py::test_scalar_algebra | tests/lti.rs::test_scalar_algebra |
| lti_test.py::test_printoptions | tests/lti.rs::test_printoptions |
| margin_test.py::test_stability_margins | tests/margins.rs::test_stability_margins |
| margin_test.py::test_stability_margins_omega | tests/margins.rs::test_stability_margins_omega |
| margin_test.py::test_stability_margins_3input | tests/margins.rs::test_stability_margins_3input |
| margin_test.py::test_margin_sys | tests/margins.rs::test_margin_sys |
| margin_test.py::test_margin_3input | tests/margins.rs::test_margin_3input |
| margin_test.py::test_phase_crossover_frequencies | tests/margins.rs::test_phase_crossover_frequencies |
| margin_test.py::test_phase_crossover_frequencies_mimo | tests/margins.rs::test_phase_crossover_frequencies_mimo |
| margin_test.py::test_mag_phase_omega | tests/margins.rs::test_mag_phase_omega |
| margin_test.py::test_frd | tests/margins.rs::test_frd |
| margin_test.py::test_frd_indexing | tests/margins.rs::test_frd_indexing |
| margin_test.py::test_zmore_margin | tests/margins.rs::test_zmore_margin |
| margin_test.py::test_zmore_stability_margins | tests/margins.rs::test_zmore_stability_margins |
| margin_test.py::test_stability_margins_discrete | tests/margins.rs::test_stability_margins_discrete |
| margin_test.py::test_siso_disk_margin | tests/margins.rs::test_siso_disk_margin |
| margin_test.py::test_mimo_disk_margin | tests/margins.rs::test_mimo_disk_margin |
| margin_test.py::test_mimo_disk_margin_exception | OMITTED — checks the error raised when slycot is missing; SLICOT (rlicot) is always available |
| margin_test.py::test_siso_disk_margin_return_all | tests/margins.rs::test_siso_disk_margin_return_all |
| margin_test.py::test_mimo_disk_margin_return_all | tests/margins.rs::test_mimo_disk_margin_return_all |
| mateqn_test.py::TestMatrixEquations.test_lyap | tests/mateqn.rs::test_lyap |
| mateqn_test.py::TestMatrixEquations.test_lyap_sylvester | tests/mateqn.rs::test_lyap_sylvester |
| mateqn_test.py::TestMatrixEquations.test_lyap_g | tests/mateqn.rs::test_lyap_g |
| mateqn_test.py::TestMatrixEquations.test_dlyap | tests/mateqn.rs::test_dlyap |
| mateqn_test.py::TestMatrixEquations.test_dlyap_g | tests/mateqn.rs::test_dlyap_g |
| mateqn_test.py::TestMatrixEquations.test_dlyap_sylvester | tests/mateqn.rs::test_dlyap_sylvester |
| mateqn_test.py::TestMatrixEquations.test_lyap_g_singular_E_scipy | tests/mateqn.rs::test_lyap_g_singular_e_scipy |
| mateqn_test.py::TestMatrixEquations.test_lyap_g_ill_conditioned_E_scipy | OMITTED — pytest.warns on a UserWarning |
| mateqn_test.py::TestMatrixEquations.test_dlyap_sylvester_singular_scipy | tests/mateqn.rs::test_dlyap_sylvester_singular_scipy |
| mateqn_test.py::TestMatrixEquations.test_care | tests/mateqn.rs::test_care |
| mateqn_test.py::TestMatrixEquations.test_care_g | tests/mateqn.rs::test_care_g |
| mateqn_test.py::TestMatrixEquations.test_care_g2 | tests/mateqn.rs::test_care_g2 |
| mateqn_test.py::TestMatrixEquations.test_dare | tests/mateqn.rs::test_dare |
| mateqn_test.py::TestMatrixEquations.test_dare_compare | tests/mateqn.rs::test_dare_compare |
| mateqn_test.py::TestMatrixEquations.test_dare_g | tests/mateqn.rs::test_dare_g |
| mateqn_test.py::TestMatrixEquations.test_dare_g2 | tests/mateqn.rs::test_dare_g2 |
| mateqn_test.py::TestMatrixEquations.test_raise | tests/mateqn.rs::test_raise |
| mateqn_test.py::TestMatrixEquations.test_is_symmetric_scale_aware | tests/mateqn.rs::test_is_symmetric_scale_aware |
| mateqn_test.py::TestMatrixEquations.test_is_symmetric_rejects_asymmetric | tests/mateqn.rs::test_is_symmetric_rejects_asymmetric |
| mateqn_test.py::TestMatrixEquations.test_is_symmetric_complex_hermitian | OMITTED — complex Hermitian input to private _is_symmetric; the Rust solvers take real matrices only |
| matlab2_test.py::TestControlMatlab.test_dcgain_mimo | OMITTED — control.matlab wrapper is outside the SRS |
| matlab2_test.py::TestControlMatlab.test_dcgain_siso | OMITTED — control.matlab wrapper is outside the SRS |
| matlab2_test.py::TestControlMatlab.test_dcgain_2 | OMITTED — control.matlab wrapper is outside the SRS |
| matlab2_test.py::TestControlMatlab.test_step | OMITTED — control.matlab wrapper is outside the SRS |
| matlab2_test.py::TestControlMatlab.test_impulse | OMITTED — control.matlab wrapper is outside the SRS |
| matlab2_test.py::TestControlMatlab.test_impulse_mimo | OMITTED — control.matlab wrapper is outside the SRS |
| matlab2_test.py::TestControlMatlab.test_initial | OMITTED — control.matlab wrapper is outside the SRS |
| matlab2_test.py::TestControlMatlab.test_check_convert_shape | OMITTED — control.matlab wrapper is outside the SRS |
| matlab2_test.py::TestControlMatlab.test_lsim | OMITTED — control.matlab wrapper is outside the SRS |
| matlab2_test.py::TestControlMatlab.test_convert_MIMO_to_SISO | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testParallel | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testSeries | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testFeedback | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testPoleZero | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testPZmap | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testStep | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testStep_mimo | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testStepinfo | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testImpulse | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testImpulse_mimo | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testInitial | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testInitial_mimo | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testLsim | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testLsim_mimo | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.test_lsim_mimo_dtime | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testMargin | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testDcgain | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testDcgain_mimo | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testBode | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testRlocus | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testRlocus_list | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testNyquist | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testNichols | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testNichols_logspace | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testNichols_ngrid | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testFreqresp | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testEvalfr | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testEvalfr_mimo | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testHsvd | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testBalred | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testModred | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testPlace_varga | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testPlace | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testAcker | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testLQR | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testRss | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testDrss | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testCtrb | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testObsv | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testGram | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testPade | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testOpers | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testUnwrap | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testSISOssdata | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testMIMOssdata | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testSISOtfdata | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testDamp | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testConnect | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testConnect2 | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testFRD | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testMinreal | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testSS2cont | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.testCombi01 | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.test_tf_string_args | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.test_matlab_wrapper_exceptions | OMITTED — control.matlab wrapper is outside the SRS |
| matlab_test.py::TestMatlab.test_matlab_freqplot_passthru | OMITTED — control.matlab wrapper is outside the SRS |
| minreal_test.py::TestMinreal.testMinrealBrute | tests/minreal.rs::test_minreal_brute |
| minreal_test.py::TestMinreal.testMinrealSS | tests/minreal.rs::test_minreal_ss |
| minreal_test.py::TestMinreal.testMinrealtf | tests/minreal.rs::test_minreal_tf |
| modelsimp_test.py::TestModelsimp.testHSVD | tests/modelsimp.rs::test_hsvd |
| modelsimp_test.py::TestModelsimp.testMarkovSignature | tests/modelsimp.rs::test_markov_signature |
| modelsimp_test.py::TestModelsimp.testMarkovResults | tests/modelsimp.rs::test_markov_results |
| modelsimp_test.py::TestModelsimp.testERASignature | tests/modelsimp.rs::test_era_signature |
| modelsimp_test.py::TestModelsimp.testModredMatchDC | tests/modelsimp.rs::test_modred_matchdc |
| modelsimp_test.py::TestModelsimp.testModredUnstable | tests/modelsimp.rs::test_modred_unstable |
| modelsimp_test.py::TestModelsimp.testModredTruncate | tests/modelsimp.rs::test_modred_truncate |
| modelsimp_test.py::TestModelsimp.testBalredTruncate | tests/modelsimp.rs::test_balred_truncate |
| modelsimp_test.py::TestModelsimp.testBalredMatchDC | tests/modelsimp.rs::test_balred_matchdc |
| modelsimp_test.py::test_model_reduction | tests/modelsimp.rs::test_model_reduction_keep_elim |
| namedio_test.py::test_named_ss | tests/namedio.rs::test_named_ss |
| namedio_test.py::test_io_naming | tests/namedio.rs::test_io_naming |
| namedio_test.py::test_init_namedif | tests/namedio.rs::test_init_namedif |
| namedio_test.py::test_convert_to_statespace | tests/namedio.rs::test_convert_to_statespace |
| namedio_test.py::test_duplicate_sysname | OMITTED — only checks pytest.warns "duplicate object found" |
| namedio_test.py::test_find_signals | tests/namedio.rs::test_find_signals |
| namedio_test.py::test_invalid_signal_names | tests/namedio.rs::test_invalid_signal_names |
| namedio_test.py::test_negative_system_spec | tests/namedio.rs::test_negative_system_spec |
| namedio_test.py::test_named_signal_repr | OMITTED — eval(repr(NamedSignal)) round trip of numpy array reprs |
| nichols_test.py::test_nichols | tests/nichols.rs::test_nichols_plot_and_grid |
| nichols_test.py::test_nichols_alias | tests/nichols.rs::test_nichols_plot_and_grid |
| nichols_test.py::TestNicholsGrid.test_ax | OMITTED — matplotlib current-axes (plt.gca/sca) handling |
| nichols_test.py::TestNicholsGrid.test_cl_phase_label_control | tests/nichols.rs::test_nichols_plot_and_grid |
| nichols_test.py::TestNicholsGrid.test_labels_clipped | OMITTED — matplotlib Text clip_on property |
| nichols_test.py::TestNicholsGrid.test_minimal_phase | tests/nichols.rs::test_minimal_phase |
| nichols_test.py::TestNicholsGrid.test_fixed_view | tests/nichols.rs::test_fixed_view |
| nlsys_test.py::test_nlsys_basic | tests/nlsys.rs::test_nlsys_basic |
| nlsys_test.py::test_lti_nlsys_response | OMITTED — initial/step/forced_response accept only the LTI System enum in control_rs; nonlinear-vs-linear simulation agreement covered by tests/iosys.rs::test_nonlinear_iosys |
| nlsys_test.py::test_nlsys_impulse | OMITTED — impulse_response takes the LTI System enum, so passing a nonlinear system is a compile error |
| nlsys_test.py::test_nlsys_empty_io | tests/nlsys.rs::test_nlsys_empty_io |
| nlsys_test.py::test_ss2io | tests/nlsys.rs::test_ss2io_conversion |
| nlsys_test.py::test_ICsystem_str | OMITTED — InterconnectedSystem has no str()/Display port; printed-form check is python-only |
| nlsys_test.py::test_nlsys_params_str | tests/nlsys.rs::test_nlsys_params_str |
| nyquist_test.py::test_nyquist_basic | tests/freqplot.rs::test_nyquist_basic |
| nyquist_test.py::test_nyquist_fbs_examples | tests/nyquist.rs::test_nyquist_fbs_examples |
| nyquist_test.py::test_nyquist_arrows | tests/nyquist.rs::test_nyquist_arrows |
| nyquist_test.py::test_sensitivity_circles | tests/nyquist.rs::test_sensitivity_circles |
| nyquist_test.py::test_nyquist_encirclements | tests/freqplot.rs::test_nyquist_encirclements |
| nyquist_test.py::test_nyquist_indent_default | tests/freqplot.rs::test_nyquist_indent |
| nyquist_test.py::test_nyquist_indent_dont | tests/freqplot.rs::test_nyquist_indent |
| nyquist_test.py::test_nyquist_indent_do | tests/freqplot.rs::test_nyquist_indent |
| nyquist_test.py::test_nyquist_indent_left | tests/freqplot.rs::test_nyquist_indent |
| nyquist_test.py::test_nyquist_indent_im | tests/nyquist.rs::test_nyquist_indent_im |
| nyquist_test.py::test_nyquist_indent_near_imaginary_axis | tests/nyquist.rs::test_nyquist_indent_near_imaginary_axis |
| nyquist_test.py::test_nyquist_exceptions | tests/freqplot.rs::test_nyquist_exceptions |
| nyquist_test.py::test_linestyle_checks | OMITTED — matplotlib primary/mirror linestyle argument validation |
| nyquist_test.py::test_nyquist_legacy | OMITTED — legacy (count, contour) tuple return and python warnings |
| nyquist_test.py::test_discrete_nyquist | tests/freqplot.rs::test_discrete_nyquist |
| nyquist_test.py::test_freqresp_omega_limits | tests/nyquist.rs::test_freqresp_omega_limits |
| nyquist_test.py::test_nyquist_frd | tests/nyquist.rs::test_nyquist_frd |
| nyquist_test.py::test_no_indent_pole | tests/nyquist.rs::test_no_indent_pole |
| nyquist_test.py::test_nyquist_rescale | tests/nyquist.rs::test_nyquist_rescale |
| optimal_test.py::test_continuous_lqr | tests/optimal.rs::test_continuous_lqr_collocation |
| optimal_test.py::test_finite_horizon_simple | tests/optimal.rs::test_finite_horizon_simple |
| optimal_test.py::test_discrete_lqr | tests/optimal.rs::test_discrete_lqr |
| optimal_test.py::test_mpc_iosystem_aircraft | OMITTED — NOT PORTED: closed-loop MPC simulation of the aircraft model (slow test); MPC construction and saturation are covered by tests/optimal.rs::test_mpc_iosystem |
| optimal_test.py::test_mpc_iosystem_rename | tests/optimal.rs::test_mpc_iosystem_rename |
| optimal_test.py::test_mpc_iosystem_continuous | tests/optimal.rs::test_mpc_iosystem |
| optimal_test.py::test_constraint_specification | tests/optimal.rs::test_constraint_specification |
| optimal_test.py::test_terminal_constraints | tests/optimal.rs::test_terminal_constraints_discrete |
| optimal_test.py::test_optimal_logging | OMITTED — checks printed log output (capsys) |
| optimal_test.py::test_constraint_constructor_errors | tests/optimal.rs::test_constraint_constructor_errors |
| optimal_test.py::test_ocp_argument_errors | OMITTED — TypeError/unrecognized-keyword and constraint-tuple type plumbing with no typed equivalent |
| optimal_test.py::test_optimal_basis_simple | tests/optimal.rs::test_optimal_basis_simple |
| optimal_test.py::test_equality_constraints | tests/optimal.rs::test_equality_constraints_continuous |
| optimal_test.py::test_optimal_doc | OMITTED — NOT PORTED: documentation example (kinematic car OCP with several methods), slow |
| optimal_test.py::test_oep_argument_errors | OMITTED — unrecognized-keyword TypeErrors; the continuous-time MPC NotImplemented check is in tests/optimal.rs::test_mpc_iosystem |
| passivity_test.py::test_ispassive_ctime | tests/passivity.rs::ispassive_ctime |
| passivity_test.py::test_ispassive_dtime | tests/passivity.rs::ispassive_dtime |
| passivity_test.py::test_passivity_indices_ctime | tests/passivity.rs::passivity_indices_ctime |
| passivity_test.py::test_passivity_indices_dtime | tests/passivity.rs::passivity_indices_dtime |
| passivity_test.py::test_system_dimension | tests/passivity.rs::system_dimension |
| passivity_test.py::test_ispassive_edge_cases | tests/passivity.rs::ispassive_edge_cases |
| passivity_test.py::test_rho_and_nu_are_none | tests/passivity.rs::rho_and_nu_are_none |
| passivity_test.py::test_transfer_function | tests/passivity.rs::transfer_function |
| passivity_test.py::test_oo_style | OMITTED — python method alias sys.ispassive(); the Rust free function is tested in tests/passivity.rs::ispassive_ctime |
| phaseplot_test.py::TestPhasePlot.testInvPendSims | tests/phaseplot.rs::test_legacy_phase_plot |
| phaseplot_test.py::TestPhasePlot.testInvPendNoSims | tests/phaseplot.rs::test_box_grid_legacy |
| phaseplot_test.py::TestPhasePlot.testInvPendTimePoints | tests/phaseplot.rs::test_legacy_phase_plot |
| phaseplot_test.py::TestPhasePlot.testInvPendLogtime | OMITTED — legacy logtime/timepts arrow placement on matplotlib quiver artists |
| phaseplot_test.py::TestPhasePlot.testInvPendAuto | tests/phaseplot.rs::equilibria_and_separatrices |
| phaseplot_test.py::TestPhasePlot.testInvPendFBS | tests/phaseplot.rs::test_legacy_phase_plot |
| phaseplot_test.py::TestPhasePlot.testOscillatorParams | tests/phaseplot.rs::streamlines_match_python |
| phaseplot_test.py::TestPhasePlot.testNoArrows | OMITTED — legacy arrows=False only changes matplotlib artists |
| phaseplot_test.py::test_helper_functions | tests/phaseplot.rs::fixture_grids |
| phaseplot_test.py::test_system_types | tests/phaseplot.rs::test_system_types_statespace |
| phaseplot_test.py::test_phaseplane_errors | tests/phaseplot.rs::test_phaseplane_errors |
| phaseplot_test.py::test_phase_plot_zorder | OMITTED — matplotlib zorder of artists |
| phaseplot_test.py::test_stream_plot_magnitude | OMITTED — matplotlib streamplot colormap/linewidth by magnitude |
| phaseplot_test.py::test_basic_phase_plots | OMITTED — documentation figure generation |
| pzmap_test.py::test_pzmap | OMITTED — checks matplotlib marker artists, axis titles and grid kwargs; pole/zero data covered by tests/pzmap.rs::fixture_pole_zero_map |
| pzmap_test.py::test_polezerodata | tests/pzmap.rs::test_polezerodata |
| pzmap_test.py::test_pzmap_raises | tests/pzmap.rs::test_pzmap_raises_and_limits |
| pzmap_test.py::test_pzmap_limits | tests/pzmap.rs::test_pzmap_raises_and_limits |
| response_test.py::test_response_plot | OMITTED — compares matplotlib figures from response.plot() against plot functions; the data paths are covered by tests/timeplot.rs, tests/freqplot.rs and tests/rlocus.rs |
| rlocus_test.py::TestRootLocus.testRootLocus | tests/rlocus.rs::test_root_locus_basic |
| rlocus_test.py::TestRootLocus.test_without_gains | tests/rlocus.rs::test_root_locus_basic |
| rlocus_test.py::TestRootLocus.test_root_locus_plot_grid | OMITTED — counts matplotlib grid line artists and AxisArtist spines |
| rlocus_test.py::TestRootLocus.test_root_locus_neg_false_gain_nonproper | tests/rlocus.rs::test_root_locus_neg_false_gain_nonproper |
| rlocus_test.py::TestRootLocus.test_root_locus_zoom | OMITTED — skipped in python (zoom no longer implemented), interactive toolbar |
| rlocus_test.py::TestRootLocus.test_rlocus_default_wn | tests/rlocus.rs::test_rlocus_default_wn |
| rlocus_test.py::test_root_locus_plots | tests/rlocus.rs::test_root_locus_basic |
| rlocus_test.py::test_root_locus_legacy | OMITTED — legacy matplotlib keyword handling (print_gain etc.) |
| rlocus_test.py::test_root_locus_documentation | OMITTED — documentation figure generation |
| rlocus_test.py::test_rlocus_singleton | tests/rlocus.rs::test_rlocus_singleton_and_aliases |
| robust_test.py::TestHinf.testHinfsyn | tests/robust.rs::test_hinfsyn |
| robust_test.py::TestH2.testH2syn | tests/robust.rs::test_h2syn |
| robust_test.py::TestAugw.testSisoW1 | tests/robust.rs::test_siso_w1 |
| robust_test.py::TestAugw.testSisoW2 | tests/robust.rs::test_siso_w2 |
| robust_test.py::TestAugw.testSisoW3 | tests/robust.rs::test_siso_w3 |
| robust_test.py::TestAugw.testSisoW123 | tests/robust.rs::test_siso_w123 |
| robust_test.py::TestAugw.testMimoW1 | tests/robust.rs::test_mimo_w1 |
| robust_test.py::TestAugw.testMimoW2 | tests/robust.rs::test_mimo_w2 |
| robust_test.py::TestAugw.testMimoW3 | tests/robust.rs::test_mimo_w3 |
| robust_test.py::TestAugw.testMimoW123 | tests/robust.rs::test_mimo_w123 |
| robust_test.py::TestAugw.testErrors | tests/robust.rs::augw_errors |
| robust_test.py::TestMixsyn.testSiso | tests/robust.rs::mixsyn_siso |
| sisotool_test.py::TestSisotool.test_sisotool | tests/sisotool.rs::test_sisotool |
| sisotool_test.py::TestSisotool.test_sisotool_tvect | tests/sisotool.rs::test_sisotool_tvect_and_gain |
| sisotool_test.py::TestSisotool.test_sisotool_initial_gain | tests/sisotool.rs::test_sisotool_tvect_and_gain |
| sisotool_test.py::TestSisotool.test_sisotool_mimo | tests/sisotool.rs::test_sisotool_mimo |
| sisotool_test.py::TestPidDesigner.test_pid_designer_1 | tests/sisotool.rs::test_pid_designer_reference_values |
| sisotool_test.py::TestPidDesigner.test_pid_designer_2 | tests/sisotool.rs::test_pid_designer_2 |
| slycot_convert_test.py::TestSlycot.testTF | OMITTED — calls the slycot tb04ad/td04ad wrappers directly and asserts nothing (comparisons commented out) |
| slycot_convert_test.py::TestSlycot.testFreqResp | OMITTED — tests the slycot wrappers tb04ad/td04ad directly (RLICOT's domain); ss<->tf round-trip frequency responses are checked in tests/convert.rs::test_convert |
| statefbk_test.py::TestStatefbk.testCtrbSISO | tests/statefbk.rs::ctrb_obsv_fixtures |
| statefbk_test.py::TestStatefbk.testCtrbMIMO | tests/statefbk.rs::ctrb_obsv_fixtures |
| statefbk_test.py::TestStatefbk.testCtrbT | tests/statefbk.rs::ctrb_obsv_fixtures |
| statefbk_test.py::TestStatefbk.testCtrbNdim1 | OMITTED — 1-D numpy array coercion of B; Rust takes a typed n x m Mat |
| statefbk_test.py::TestStatefbk.testCtrbRejectMismatch | tests/statefbk.rs::ctrb_obsv_reject_mismatch |
| statefbk_test.py::TestStatefbk.testObsvSISO | tests/statefbk.rs::ctrb_obsv_fixtures |
| statefbk_test.py::TestStatefbk.testObsvMIMO | tests/statefbk.rs::ctrb_obsv_fixtures |
| statefbk_test.py::TestStatefbk.testObsvT | tests/statefbk.rs::ctrb_obsv_fixtures |
| statefbk_test.py::TestStatefbk.testObsvNdim1 | OMITTED — 1-D numpy array coercion of C; Rust takes a typed p x n Mat |
| statefbk_test.py::TestStatefbk.testObsvRejectMismatch | tests/statefbk.rs::ctrb_obsv_reject_mismatch |
| statefbk_test.py::TestStatefbk.testCtrbObsvDuality | tests/statefbk.rs::ctrb_obsv_duality |
| statefbk_test.py::TestStatefbk.testGramWc | tests/statefbk.rs::gram_fixtures |
| statefbk_test.py::TestStatefbk.testGramWc2 | tests/statefbk.rs::test_gram_wc2 |
| statefbk_test.py::TestStatefbk.testGramRc | tests/statefbk.rs::test_gram_rc |
| statefbk_test.py::TestStatefbk.testGramWo | tests/statefbk.rs::test_gram_wo |
| statefbk_test.py::TestStatefbk.testGramWo2 | tests/statefbk.rs::gram_fixtures |
| statefbk_test.py::TestStatefbk.testGramRo | tests/statefbk.rs::gram_fixtures |
| statefbk_test.py::TestStatefbk.testGramsys | tests/statefbk.rs::gram_errors |
| statefbk_test.py::TestStatefbk.testAcker | tests/statefbk.rs::place_fixtures |
| statefbk_test.py::TestStatefbk.testPlace | tests/statefbk.rs::place_errors |
| statefbk_test.py::TestStatefbk.testPlace_varga_continuous | tests/statefbk.rs::place_varga_cases |
| statefbk_test.py::TestStatefbk.testPlace_varga_continuous_partial_eigs | tests/statefbk.rs::place_varga_cases |
| statefbk_test.py::TestStatefbk.testPlace_varga_discrete | tests/statefbk.rs::place_varga_cases |
| statefbk_test.py::TestStatefbk.testPlace_varga_discrete_partial_eigs | tests/statefbk.rs::place_varga_cases |
| statefbk_test.py::TestStatefbk.test_LQR_integrator | tests/statefbk.rs::test_lqr_integrator |
| statefbk_test.py::TestStatefbk.test_LQR_3args | tests/statefbk.rs::test_lqr_3args |
| statefbk_test.py::TestStatefbk.test_DLQR_3args | tests/statefbk.rs::test_dlqr_3args |
| statefbk_test.py::TestStatefbk.test_DLQR_4args | tests/statefbk.rs::test_dlqr_4args |
| statefbk_test.py::TestStatefbk.test_lqr_badmethod | tests/statefbk.rs::test_lqr_badmethod |
| statefbk_test.py::TestStatefbk.test_lqr_slycot_not_installed | OMITTED — slycot availability; Rust always has the native SLICOT port |
| statefbk_test.py::TestStatefbk.testLQR_warning | OMITTED — pytest.warns on a UserWarning |
| statefbk_test.py::TestStatefbk.test_lqr_call_format | tests/statefbk.rs::lqr_errors |
| statefbk_test.py::TestStatefbk.testDLQR_warning | OMITTED — pytest.warns on a UserWarning |
| statefbk_test.py::TestStatefbk.test_care | tests/statefbk.rs::test_care |
| statefbk_test.py::TestStatefbk.test_dare | tests/statefbk.rs::test_dare |
| statefbk_test.py::TestStatefbk.test_lqr_discrete | tests/statefbk.rs::lqr_fixtures |
| statefbk_test.py::TestStatefbk.test_statefbk_iosys | tests/statefbk.rs::statefbk_iosys_integral_and_estimator |
| statefbk_test.py::TestStatefbk.test_statefbk_iosys_unused | tests/statefbk.rs::statefbk_unused_inputs |
| statefbk_test.py::TestStatefbk.test_lqr_integral_continuous | tests/statefbk.rs::lqr_integral_continuous_and_discrete |
| statefbk_test.py::TestStatefbk.test_lqr_integral_discrete | tests/statefbk.rs::lqr_integral_continuous_and_discrete |
| statefbk_test.py::TestStatefbk.test_lqr_errors | tests/statefbk.rs::lqr_errors |
| statefbk_test.py::TestStatefbk.test_statefbk_errors | tests/statefbk.rs::statefbk_errors |
| statefbk_test.py::test_gainsched_unicycle | OMITTED — gain-scheduled controller needs a NonlinearIOSystem plant; control_rs create_statefbk_iosystem returns NotImplemented for gain scheduling (documented Assumption) |
| statefbk_test.py::test_gainsched_1d | OMITTED — gain-scheduled simulation; control_rs returns NotImplemented for gain scheduling (documented Assumption) |
| statefbk_test.py::test_gainsched_default_indices | OMITTED — gain-scheduled simulation; control_rs returns NotImplemented for gain scheduling (documented Assumption) |
| statefbk_test.py::test_gainsched_errors | tests/statefbk.rs::statefbk_errors |
| statefbk_test.py::test_refgain_pattern | tests/statefbk.rs::refgain_pattern |
| statefbk_test.py::test_refgain_pattern_integral_action | tests/statefbk.rs::refgain_pattern |
| statefbk_test.py::test_create_statefbk_errors | tests/statefbk.rs::statefbk_errors |
| statefbk_test.py::test_create_statefbk_params | OMITTED — params dict of a nonlinear (unicycle) plant; Rust create_statefbk_iosystem takes a StateSpace plant |
| statefbk_test.py::test_place_variants | tests/statefbk.rs::place_variants |
| statesp_test.py::TestStateSpace.test_constructor | tests/statesp.rs::test_constructor |
| statesp_test.py::TestStateSpace.test_constructor_invalid | tests/statesp.rs::test_constructor_invalid |
| statesp_test.py::TestStateSpace.test_constructor_warns | OMITTED — pytest.warns on ambiguous python argument forms (no typed equivalent) |
| statesp_test.py::TestStateSpace.test_copy_constructor | OMITTED — python array aliasing; Rust value semantics make copies independent |
| statesp_test.py::TestStateSpace.test_copy_constructor_nodt | OMITTED — marked skip "obsolete test" in python (deletes the dt attribute) |
| statesp_test.py::TestStateSpace.test_D_broadcast | tests/statesp.rs::test_d_broadcast |
| statesp_test.py::TestStateSpace.test_pole | tests/statesp.rs::test_pole |
| statesp_test.py::TestStateSpace.test_zero_empty | tests/statesp.rs::test_zero_empty |
| statesp_test.py::TestStateSpace.test_zero_siso | tests/statesp.rs::test_zero_siso |
| statesp_test.py::TestStateSpace.test_zero_mimo_sys322_square | tests/statesp.rs::test_zero_mimo_sys322_square |
| statesp_test.py::TestStateSpace.test_zero_mimo_sys222_square | tests/statesp.rs::test_zero_mimo_sys222_square |
| statesp_test.py::TestStateSpace.test_zero_mimo_sys623_non_square | tests/statesp.rs::test_zero_mimo_sys623_non_square |
| statesp_test.py::TestStateSpace.test_add_ss | tests/statesp.rs::fixture_binary_ops |
| statesp_test.py::TestStateSpace.test_subtract_ss | tests/statesp.rs::fixture_binary_ops |
| statesp_test.py::TestStateSpace.test_multiply_ss | tests/statesp.rs::fixture_binary_ops |
| statesp_test.py::TestStateSpace.test_add_sub_mimo_siso | tests/statesp.rs::test_add_sub_mimo_siso |
| statesp_test.py::TestStateSpace.test_mul_mimo_siso | tests/statesp.rs::test_mul_mimo_siso |
| statesp_test.py::TestStateSpace.test_rmul_mimo_siso | tests/statesp.rs::test_rmul_mimo_siso |
| statesp_test.py::TestStateSpace.test_pow | tests/statesp.rs::test_pow |
| statesp_test.py::TestStateSpace.test_pow_inv | tests/statesp.rs::test_pow_inv |
| statesp_test.py::TestStateSpace.test_truediv | tests/statesp.rs::test_truediv |
| statesp_test.py::TestStateSpace.test_rtruediv | tests/statesp.rs::test_rtruediv |
| statesp_test.py::TestStateSpace.test_truediv_ss_scalar | tests/statesp.rs::test_truediv_ss_scalar |
| statesp_test.py::TestStateSpace.test_call | tests/statesp.rs::test_call |
| statesp_test.py::TestStateSpace.test_freq_resp | tests/statesp.rs::test_freq_resp |
| statesp_test.py::TestStateSpace.test_minreal | tests/statesp.rs::test_minreal |
| statesp_test.py::TestStateSpace.test_append_ss | tests/statesp.rs::test_append_ss |
| statesp_test.py::TestStateSpace.test_append_tf | tests/statesp.rs::test_append_tf |
| statesp_test.py::TestStateSpace.test_array_access_ss_failure | OMITTED — python single-index __getitem__ IOError; Rust subsystem() always takes output and input lists |
| statesp_test.py::TestStateSpace.test_array_access_ss | tests/statesp.rs::test_array_access_ss |
| statesp_test.py::TestStateSpace.test_dc_gain_cont | tests/statesp.rs::test_dc_gain_cont |
| statesp_test.py::TestStateSpace.test_dc_gain_discr | tests/statesp.rs::test_dc_gain_discr |
| statesp_test.py::TestStateSpace.test_dc_gain_integrator | tests/statesp.rs::test_dc_gain_integrator |
| statesp_test.py::TestStateSpace.test_scalar_static_gain | tests/statesp.rs::test_scalar_static_gain |
| statesp_test.py::TestStateSpace.test_matrix_static_gain | tests/statesp.rs::test_matrix_static_gain |
| statesp_test.py::TestStateSpace.test_remove_useless_states | tests/statesp.rs::test_remove_useless_states_zero |
| statesp_test.py::TestStateSpace.test_bad_empty_matrices | tests/statesp.rs::test_bad_empty_matrices |
| statesp_test.py::TestStateSpace.test_minreal_static_gain | tests/statesp.rs::test_minreal |
| statesp_test.py::TestStateSpace.test_empty | tests/statesp.rs::test_constructor_errors_and_d_broadcast |
| statesp_test.py::TestStateSpace.test_matrix_to_state_space | OMITTED — numpy.matrix input (deprecated numpy type) |
| statesp_test.py::TestStateSpace.test_lft | tests/statesp.rs::test_lft |
| statesp_test.py::TestStateSpace.test_repr | tests/statesp.rs::test_str_and_repr |
| statesp_test.py::TestStateSpace.test_str | tests/statesp.rs::test_str_and_repr |
| statesp_test.py::TestStateSpace.test_pole_static | tests/statesp.rs::test_pole_static |
| statesp_test.py::TestStateSpace.test_horner | tests/statesp.rs::test_horner |
| statesp_test.py::TestStateSpace.test_dynamics_and_output_siso | tests/statesp.rs::test_dynamics_and_output_siso |
| statesp_test.py::TestStateSpace.test_error_x_dynamics_and_output_siso | tests/statesp.rs::test_dynamics_and_output_siso |
| statesp_test.py::TestStateSpace.test_error_u_dynamics_output_siso | tests/statesp.rs::test_dynamics_and_output_siso |
| statesp_test.py::TestStateSpace.test_dynamics_and_output_mimo | tests/statesp.rs::test_dynamics_and_output |
| statesp_test.py::TestStateSpace.test_error_x_dynamics_mimo | tests/statesp.rs::test_dynamics_and_output |
| statesp_test.py::TestStateSpace.test_error_u_dynamics_mimo | tests/statesp.rs::test_dynamics_and_output |
| statesp_test.py::TestStateSpace.test_sample_named_signals | tests/statesp.rs::test_sample_named_signals |
| statesp_test.py::TestRss.test_shape | tests/statesp.rs::test_rss_drss |
| statesp_test.py::TestRss.test_pole | tests/statesp.rs::test_rss_drss |
| statesp_test.py::TestRss.test_strictly_proper | tests/statesp.rs::test_rss_drss |
| statesp_test.py::TestRss.test_rss_invalid | tests/statesp.rs::test_rss_drss |
| statesp_test.py::TestDrss.test_shape | tests/statesp.rs::test_rss_drss |
| statesp_test.py::TestDrss.test_pole | tests/statesp.rs::test_rss_drss |
| statesp_test.py::TestDrss.test_strictly_proper | tests/statesp.rs::test_rss_drss |
| statesp_test.py::TestLTIConverter.test_returnScipySignalLTI | OMITTED — returns scipy.signal.lti objects |
| statesp_test.py::TestLTIConverter.test_returnScipySignalLTI_error | OMITTED — scipy.signal.lti conversion errors |
| statesp_test.py::TestStateSpaceConfig.test_statespace_defaults | tests/statesp.rs::test_statespace_defaults |
| statesp_test.py::test_html_repr | tests/statesp.rs::test_html_repr |
| statesp_test.py::test_xferfcn_ndarray_precedence | OMITTED — numpy __array_priority__ operator dispatch |
| statesp_test.py::test_html_repr_testsize | tests/statesp.rs::test_html_repr_testsize |
| statesp_test.py::TestLinfnorm.test_linfnorm_ct_siso | tests/statesp.rs::test_linfnorm_ct_siso |
| statesp_test.py::TestLinfnorm.test_linfnorm_dt_siso | tests/statesp.rs::test_linfnorm_dt_siso |
| statesp_test.py::TestLinfnorm.test_linfnorm_ct_mimo | tests/statesp.rs::test_linfnorm_ct_mimo |
| statesp_test.py::test_isstatic | tests/statesp.rs::test_isstatic |
| statesp_test.py::test_params_warning | OMITTED — pytest.warns "params keyword ignored" (Rust dynamics/output take no params) |
| statesp_test.py::test_tf2ss_unstable | tests/statesp.rs::test_tf2ss_unstable |
| statesp_test.py::test_tf2ss_mimo | tests/statesp.rs::test_tf2ss_mimo |
| statesp_test.py::test_convenience_aliases | OMITTED — python method aliases returning plot/response objects and TypeError on unknown kwargs |
| statesp_test.py::test_linearic_call | tests/statesp.rs::test_linear_ic_system |
| stochsys_test.py::test_LQE | tests/stochsys.rs::lqe_dlqe_fixtures |
| stochsys_test.py::test_lqe_symmetric_kwargs | tests/stochsys.rs::test_lqe_symmetric_kwargs |
| stochsys_test.py::test_dlqe_symmetric_kwargs | tests/stochsys.rs::test_dlqe_symmetric_kwargs |
| stochsys_test.py::test_lqe_call_format | tests/stochsys.rs::lqe_dlqe_fixtures |
| stochsys_test.py::test_DLQE | tests/stochsys.rs::lqe_dlqe_fixtures |
| stochsys_test.py::test_lqe_discrete | tests/stochsys.rs::lqe_dlqe_fixtures |
| stochsys_test.py::test_estimator_iosys | tests/stochsys.rs::estimator_iosys_discrete_structure |
| stochsys_test.py::test_estimator_iosys_ctime | tests/stochsys.rs::estimator_iosys_ctime_converges |
| stochsys_test.py::test_estimator_errors | tests/stochsys.rs::estimator_errors |
| stochsys_test.py::test_white_noise | tests/stochsys.rs::white_noise_shape_and_stats |
| stochsys_test.py::test_correlation | tests/stochsys.rs::correlation_fixture |
| stochsys_test.py::test_oep | tests/optimal.rs::test_optimal_estimation_discrete |
| stochsys_test.py::test_mhe | OMITTED — NOT PORTED: moving-horizon estimator simulation (create_mhe_iosystem over a noisy random response) has no Rust test yet |
| stochsys_test.py::test_indices | tests/stochsys.rs::test_indices |
| sysnorm_test.py::test_norm_1st_order_stable_system | tests/sysnorm.rs::norms_slycot |
| sysnorm_test.py::test_norm_1st_order_unstable_system | tests/sysnorm.rs::norms_slycot |
| sysnorm_test.py::test_norm_2nd_order_system_imag_poles | tests/sysnorm.rs::norms_slycot |
| sysnorm_test.py::test_norm_3rd_order_mimo_system | tests/sysnorm.rs::norms_slycot |
| timebase_test.py::test_composition | tests/timebase.rs::test_composition |
| timebase_test.py::test_composition_override | tests/timebase.rs::test_composition_override |
| timebase_test.py::test_default | tests/timebase.rs::test_default |
| timeplot_test.py::test_response_plots | tests/timeplot.rs::test_response_plot_layouts |
| timeplot_test.py::test_axes_setup | OMITTED — matplotlib axes reuse (ax keyword, existing figures) |
| timeplot_test.py::test_legend_map | tests/timeplot.rs::test_legend_suppression_and_custom_title |
| timeplot_test.py::test_combine_time_responses | tests/timeplot.rs::test_combine_time_responses |
| timeplot_test.py::test_list_responses | tests/timeplot.rs::test_list_responses_and_title_merge |
| timeplot_test.py::test_linestyles | tests/timeplot.rs::test_forced_response_plot_colors_and_overlay |
| timeplot_test.py::test_timeplot_trace_labels | tests/timeplot.rs::test_legend_suppression_and_custom_title |
| timeplot_test.py::test_full_label_override | tests/timeplot.rs::test_errors |
| timeplot_test.py::test_relabel | OMITTED — relabels matplotlib legend artists after plotting |
| timeplot_test.py::test_errors | tests/timeplot.rs::test_errors |
| timeplot_test.py::test_legend_customization | OMITTED — matplotlib legend kwargs (fontsize/loc) |
| timeresp_test.py::TestTimeresp.test_step_response_siso | tests/timeresp.rs::fixture_step_impulse_initial |
| timeresp_test.py::TestTimeresp.test_step_response_mimo | tests/timeresp.rs::test_step_response_mimo |
| timeresp_test.py::TestTimeresp.test_step_response_return | tests/timeresp.rs::test_step_response_mimo |
| timeresp_test.py::TestTimeresp.test_step_nostates | tests/timeresp.rs::test_step_nostates |
| timeresp_test.py::TestTimeresp.test_step_info | tests/timeresp.rs::fixture_step_info |
| timeresp_test.py::TestTimeresp.test_step_info_mimo | tests/timeresp.rs::test_step_info_mimo |
| timeresp_test.py::TestTimeresp.test_step_info_invalid | tests/timeresp.rs::test_step_info_invalid |
| timeresp_test.py::TestTimeresp.test_step_pole_cancellation | tests/timeresp.rs::test_step_pole_cancellation |
| timeresp_test.py::TestTimeresp.test_impulse_response_siso | tests/timeresp.rs::fixture_step_impulse_initial |
| timeresp_test.py::TestTimeresp.test_impulse_response_mimo | OMITTED — list-of-indices NotImplementedError and MIMO impulse shapes have no typed equivalent beyond test_step_response_mimo (single usize index types) |
| timeresp_test.py::TestTimeresp.test_discrete_time_impulse | tests/timeresp.rs::test_discrete_time_impulse |
| timeresp_test.py::TestTimeresp.test_discrete_time_impulse_input | tests/timeresp.rs::test_discrete_time_impulse_input |
| timeresp_test.py::TestTimeresp.test_impulse_response_warnD | OMITTED — checks pytest.warns UserWarning only |
| timeresp_test.py::TestTimeresp.test_initial_response | tests/timeresp.rs::fixture_step_impulse_initial |
| timeresp_test.py::TestTimeresp.test_initial_response_mimo | tests/timeresp.rs::test_squeeze_and_transpose |
| timeresp_test.py::TestTimeresp.test_forced_response_step | tests/timeresp.rs::fixture_forced_response |
| timeresp_test.py::TestTimeresp.test_forced_response_initial | tests/timeresp.rs::fixture_forced_response |
| timeresp_test.py::TestTimeresp.test_forced_response_mimo | tests/timeresp.rs::test_squeeze_and_transpose |
| timeresp_test.py::TestTimeresp.test_forced_response_legacy | tests/timeresp.rs::test_forced_response_return_x_and_legacy_tuple |
| timeresp_test.py::TestTimeresp.test_forced_response_T_U | tests/timeresp.rs::test_forced_response_discrete_no_t_and_interpolate |
| timeresp_test.py::TestTimeresp.test_forced_response_invalid_c | tests/timeresp.rs::test_forced_response_invalid |
| timeresp_test.py::TestTimeresp.test_forced_response_invalid_d | tests/timeresp.rs::test_forced_response_invalid |
| timeresp_test.py::TestTimeresp.test_lsim_double_integrator | tests/timeresp.rs::test_lsim_double_integrator |
| timeresp_test.py::TestTimeresp.test_step_robustness | OMITTED — marked @pytest.mark.slycot (MIMO tf→ss needs slycot) |
| timeresp_test.py::TestTimeresp.test_auto_generated_time_vector_tfinal | tests/timeresp.rs::test_auto_generated_time_vector_tfinal |
| timeresp_test.py::TestTimeresp.test_discrete_time_negative_one_settling | tests/timeresp.rs::test_discrete_time_negative_one_settling |
| timeresp_test.py::TestTimeresp.test_auto_generated_time_vector_dt_cont1 | tests/timeresp.rs::test_auto_generated_time_vector_dt_cont1 |
| timeresp_test.py::TestTimeresp.test_auto_generated_time_vector_dt_cont2 | tests/timeresp.rs::test_ideal_tfinal_and_dt |
| timeresp_test.py::TestTimeresp.test_default_timevector_long | tests/timeresp.rs::test_ideal_tfinal_and_dt_complex_modes |
| timeresp_test.py::TestTimeresp.test_default_timevector_functions_c | tests/timeresp.rs::test_default_timevector_double_pole |
| timeresp_test.py::TestTimeresp.test_default_timevector_functions_d | tests/timeresp.rs::fixture_step_impulse_initial |
| timeresp_test.py::TestTimeresp.test_time_vector | tests/timeresp.rs::test_forced_response_discrete_no_t_and_interpolate |
| timeresp_test.py::TestTimeresp.test_time_vector_interpolation | tests/timeresp.rs::test_forced_response_discrete_no_t_and_interpolate |
| timeresp_test.py::TestTimeresp.test_discrete_time_steps | tests/timeresp.rs::test_forced_response_invalid |
| timeresp_test.py::TestTimeresp.test_time_series_data_convention_2D | tests/timeresp.rs::test_squeeze_and_transpose |
| timeresp_test.py::TestTimeresp.test_squeeze | tests/timeresp.rs::test_squeeze_and_transpose |
| timeresp_test.py::TestTimeresp.test_squeeze_exception | OMITTED — squeeze is a typed Option<bool>; invalid values cannot be expressed |
| timeresp_test.py::TestTimeresp.test_squeeze_0_8_4 | tests/timeresp.rs::test_squeeze_and_transpose |
| timeresp_test.py::TestTimeresp.test_response_transpose | tests/timeresp.rs::test_squeeze_and_transpose |
| timeresp_test.py::test_to_pandas | tests/timeresp.rs::test_signal_labels_and_pandas |
| timeresp_test.py::test_no_pandas | OMITTED — pandas import availability |
| timeresp_test.py::test_step_info_nonstep | tests/timeresp.rs::fixture_step_info |
| timeresp_test.py::test_signal_labels | tests/timeresp.rs::test_signal_labels_and_pandas |
| timeresp_test.py::test_timeresp_aliases | OMITTED — keyword alias plumbing (T/U/X0 vs timepts/inputs/initial_state) has no typed equivalent |
| trdata_test.py::test_trdata_shapes | tests/trdata.rs::test_trdata_shapes |
| trdata_test.py::test_response_copy | tests/trdata.rs::test_response_copy |
| trdata_test.py::test_trdata_labels | tests/trdata.rs::test_trdata_labels |
| trdata_test.py::test_trdata_multitrace | OMITTED — ambiguous-shape ndarray inference across many multi_trace inputs; shape errors covered by tests/trdata.rs::test_trdata_exceptions |
| trdata_test.py::test_trdata_params | tests/trdata.rs::test_trdata_params |
| trdata_test.py::test_trdata_exceptions | tests/trdata.rs::test_trdata_exceptions |
| type_conversion_test.py::test_operator_type_conversion | tests/type_conversion.rs::test_operator_type_conversion |
| type_conversion_test.py::test_binary_op_type_conversions | tests/type_conversion.rs::test_binary_op_type_conversions |
| type_conversion_test.py::test_bdalg_type_conversions | tests/type_conversion.rs::test_bdalg_type_conversions |
| type_conversion_test.py::test_interconnect | OMITTED — checks python's run-time choice of result class (StateSpace vs NonlinearIOSystem); Rust interconnect has a fixed return type |
| xferfcn_input_test.py::test_clean_part | OMITTED — normalizes python scalars/lists/tuples/numpy dtypes; Rust takes typed Vec<Vec<Vec<f64>>> |
| xferfcn_input_test.py::test_clean_part_bad_input | OMITTED — TypeError for strings/4-D arrays; rejected at compile time in Rust |
| xferfcn_test.py::TestXferFcn.test_constructor_bad_input_type | OMITTED — Rust types reject non-numeric input at compile time |
| xferfcn_test.py::TestXferFcn.test_constructor_inconsistent_dimension | tests/xferfcn.rs::test_constructor_errors |
| xferfcn_test.py::TestXferFcn.test_constructor_inconsistent_columns | tests/xferfcn.rs::test_constructor_errors |
| xferfcn_test.py::TestXferFcn.test_constructor_zero_denominator | tests/xferfcn.rs::test_constructor_errors |
| xferfcn_test.py::TestXferFcn.test_constructor_nodt | OMITTED — deletes the dt attribute from a python object; no typed equivalent |
| xferfcn_test.py::TestXferFcn.test_constructor_double_dt | OMITTED — positional vs keyword dt with pytest.warns; no kwargs in Rust |
| xferfcn_test.py::TestXferFcn.test_add_inconsistent_dimension | tests/xferfcn.rs::test_add_inconsistent_dimension |
| xferfcn_test.py::TestXferFcn.test_mul_inconsistent_dimension | tests/xferfcn.rs::test_add_inconsistent_dimension |
| xferfcn_test.py::TestXferFcn.test_truncate_coefficients_non_null_numerator | tests/xferfcn.rs::test_truncate_coefficients |
| xferfcn_test.py::TestXferFcn.test_truncate_coefficients_null_numerator | tests/xferfcn.rs::test_truncate_coefficients |
| xferfcn_test.py::TestXferFcn.test_reverse_sign_scalar | tests/xferfcn.rs::test_reverse_sign |
| xferfcn_test.py::TestXferFcn.test_reverse_sign_siso | tests/xferfcn.rs::test_reverse_sign |
| xferfcn_test.py::TestXferFcn.test_reverse_sign_mimo | tests/xferfcn.rs::test_reverse_sign |
| xferfcn_test.py::TestXferFcn.test_add_scalar | tests/xferfcn.rs::test_add_sub_scalar_siso_mimo |
| xferfcn_test.py::TestXferFcn.test_add_siso | tests/xferfcn.rs::test_add_sub_scalar_siso_mimo |
| xferfcn_test.py::TestXferFcn.test_add_mimo | tests/xferfcn.rs::test_add_sub_scalar_siso_mimo |
| xferfcn_test.py::TestXferFcn.test_subtract_scalar | tests/xferfcn.rs::test_add_sub_scalar_siso_mimo |
| xferfcn_test.py::TestXferFcn.test_subtract_siso | tests/xferfcn.rs::test_add_sub_scalar_siso_mimo |
| xferfcn_test.py::TestXferFcn.test_subtract_mimo | tests/xferfcn.rs::test_add_sub_scalar_siso_mimo |
| xferfcn_test.py::TestXferFcn.test_multiply_scalar | tests/xferfcn.rs::test_multiply_divide |
| xferfcn_test.py::TestXferFcn.test_multiply_siso | tests/xferfcn.rs::test_multiply_divide |
| xferfcn_test.py::TestXferFcn.test_multiply_mimo | tests/xferfcn.rs::test_multiply_divide |
| xferfcn_test.py::TestXferFcn.test_divide_scalar | tests/xferfcn.rs::test_multiply_divide |
| xferfcn_test.py::TestXferFcn.test_divide_siso | tests/xferfcn.rs::test_multiply_divide |
| xferfcn_test.py::TestXferFcn.test_div | tests/xferfcn.rs::test_div |
| xferfcn_test.py::TestXferFcn.test_pow | OMITTED — fractional exponent ValueError; Rust pow takes i32, so it cannot be expressed |
| xferfcn_test.py::TestXferFcn.test_add_sub_mimo_siso | tests/xferfcn.rs::test_add_sub_mimo_siso |
| xferfcn_test.py::TestXferFcn.test_mul_mimo_siso | tests/xferfcn.rs::test_mul_rmul_mimo_siso |
| xferfcn_test.py::TestXferFcn.test_rmul_mimo_siso | tests/xferfcn.rs::test_mul_rmul_mimo_siso |
| xferfcn_test.py::TestXferFcn.test_truediv_mimo_siso | tests/xferfcn.rs::test_truediv_rtruediv_mimo_siso |
| xferfcn_test.py::TestXferFcn.test_rtruediv_mimo_siso | tests/xferfcn.rs::test_truediv_rtruediv_mimo_siso |
| xferfcn_test.py::TestXferFcn.test_slice | tests/xferfcn.rs::test_slice |
| xferfcn_test.py::TestXferFcn.test__isstatic | tests/xferfcn.rs::test_isstatic |
| xferfcn_test.py::TestXferFcn.test_call_siso | tests/xferfcn.rs::test_call_siso |
| xferfcn_test.py::TestXferFcn.test_call_dtime | tests/xferfcn.rs::test_call_dtime |
| xferfcn_test.py::TestXferFcn.test_call_mimo | tests/xferfcn.rs::test_call_mimo |
| xferfcn_test.py::TestXferFcn.test_freqresp_deprecated | OMITTED — python deprecation warning |
| xferfcn_test.py::TestXferFcn.test_frequency_response_siso | tests/xferfcn.rs::test_frequency_response_siso_mimo |
| xferfcn_test.py::TestXferFcn.test_freqresp_mimo | tests/xferfcn.rs::test_frequency_response_siso_mimo |
| xferfcn_test.py::TestXferFcn.test_common_den | tests/xferfcn.rs::test_common_den |
| xferfcn_test.py::TestXferFcn.test_common_den_nonproper | tests/xferfcn.rs::test_common_den_nonproper_and_poles |
| xferfcn_test.py::TestXferFcn.test_pole_mimo | tests/xferfcn.rs::test_pole_mimo_nonproper_and_double_cancelling |
| xferfcn_test.py::TestXferFcn.test_double_cancelling_poles_siso | tests/xferfcn.rs::test_pole_mimo_nonproper_and_double_cancelling |
| xferfcn_test.py::TestXferFcn.test_feedback_siso | tests/xferfcn.rs::test_feedback_siso |
| xferfcn_test.py::TestXferFcn.test_append | tests/xferfcn.rs::test_append |
| xferfcn_test.py::TestXferFcn.test_convert_to_transfer_function | tests/xferfcn.rs::test_convert_to_transfer_function |
| xferfcn_test.py::TestXferFcn.test_minreal | tests/xferfcn.rs::test_minreal_1_2_3_4 |
| xferfcn_test.py::TestXferFcn.test_minreal_2 | tests/xferfcn.rs::test_minreal_1_2_3_4 |
| xferfcn_test.py::TestXferFcn.test_minreal_3 | tests/xferfcn.rs::test_minreal_1_2_3_4 |
| xferfcn_test.py::TestXferFcn.test_minreal_4 | tests/xferfcn.rs::test_minreal_1_2_3_4 |
| xferfcn_test.py::TestXferFcn.test_state_space_conversion_mimo | tests/xferfcn.rs::test_state_space_conversion_mimo |
| xferfcn_test.py::TestXferFcn.test_indexing | tests/xferfcn.rs::test_indexing |
| xferfcn_test.py::TestXferFcn.test_matrix_array_multiply | tests/xferfcn.rs::test_matrix_array_multiply |
| xferfcn_test.py::TestXferFcn.test_dcgain_cont | tests/xferfcn.rs::test_dcgain_cont_discr |
| xferfcn_test.py::TestXferFcn.test_dcgain_discr | tests/xferfcn.rs::test_dcgain_cont_discr |
| xferfcn_test.py::TestXferFcn.test_ss2tf | tests/xferfcn.rs::test_ss2tf |
| xferfcn_test.py::TestXferFcn.test_class_constants_s | tests/xferfcn.rs::test_class_constants_s_z |
| xferfcn_test.py::TestXferFcn.test_class_constants_z | tests/xferfcn.rs::test_class_constants_s_z |
| xferfcn_test.py::TestXferFcn.test_printing | tests/xferfcn.rs::test_printing_mimo_and_const |
| xferfcn_test.py::TestXferFcn.test_printing_polynomial_const | tests/xferfcn.rs::test_printing_mimo_and_const |
| xferfcn_test.py::TestXferFcn.test_printing_polynomial | tests/xferfcn.rs::test_printing_polynomial |
| xferfcn_test.py::TestXferFcn.test_printing_mimo | tests/xferfcn.rs::test_printing_mimo_and_const |
| xferfcn_test.py::TestXferFcn.test_printing_zpk | tests/xferfcn.rs::test_printing_zpk |
| xferfcn_test.py::TestXferFcn.test_printing_zpk_format | OMITTED — python format-spec strings for zpk printing (str.format based); default zpk format covered by test_printing_zpk |
| xferfcn_test.py::TestXferFcn.test_printing_zpk_mimo | OMITTED — MIMO zpk layout with python's verbatim block headers; SISO zpk covered by test_printing_zpk |
| xferfcn_test.py::TestXferFcn.test_size_mismatch | tests/xferfcn.rs::test_size_mismatch |
| xferfcn_test.py::TestXferFcn.test_html_repr | OMITTED — Jupyter HTML layout; LaTeX body checked in test_loadable_repr_and_html |
| xferfcn_test.py::TestXferFcn.test_loadable_repr | tests/xferfcn.rs::test_loadable_repr_and_html |
| xferfcn_test.py::TestXferFcn.test_sample_named_signals | tests/xferfcn.rs::test_sample_named_signals |
| xferfcn_test.py::TestLTIConverter.test_returnScipySignalLTI | OMITTED — scipy.signal.lti objects |
| xferfcn_test.py::TestLTIConverter.test_returnScipySignalLTI_error | OMITTED — scipy.signal.lti objects |
| xferfcn_test.py::test_xferfcn_ndarray_precedence | OMITTED — numpy __array_priority__ dispatch; Rust operator types are static |
| xferfcn_test.py::test_zpk | tests/xferfcn.rs::test_zpk |
| xferfcn_test.py::test_copy_names | tests/xferfcn.rs::test_copy_names |
| xferfcn_test.py::test_tf_args | tests/xferfcn.rs::test_tf_args |
