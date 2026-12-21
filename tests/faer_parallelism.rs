//! faer's global parallelism is single-threaded once control-rs is loaded.
//! Reference: Req: SRS-STATESP-012, plans/20261220_193608_faer-lu-for-solve-inv.md

#[test]
fn faer_default_is_sequential_after_load() {
    // Use the library so its object code, and the load-time reset in it, is linked.
    let x = control_rs::linalg::solve(control_rs::Mat::<f64>::identity(2, 2).as_ref(), control_rs::Mat::<f64>::ones(2, 1).as_ref()).unwrap();
    assert_eq!(x[(1, 0)], 1.0);
    assert!(matches!(faer::get_global_parallelism(), faer::Par::Seq));
}
