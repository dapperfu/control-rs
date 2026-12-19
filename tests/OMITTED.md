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
