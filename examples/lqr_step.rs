use control_rs::iosys::IoOptions;
use control_rs::linalg::{diag, mat};
use control_rs::lti::System;
use control_rs::statefbk::{LqrOptions, lqr};
use control_rs::statesp::ss;
use control_rs::timeresp::{StepResponseOptions, step_response};

fn main() -> control_rs::error::Result<()> {
    let a = mat(&[&[0.0, 1.0], &[-2.0, -3.0]])?;
    let b = mat(&[&[0.0], &[1.0]])?;
    let c = mat(&[&[1.0, 0.0]])?;
    let d = mat(&[&[0.0]])?;
    let q = diag(&[10.0, 1.0]);
    let r = mat(&[&[1.0]])?;

    let (k, _s, _e) = lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref(), None, &LqrOptions::default())?;
    let acl = &a - &b * &k;
    let sys: System = ss(acl, b, c, d, &IoOptions::default())?.into();
    let resp = step_response(&sys, None, &StepResponseOptions::default())?;

    println!("K = {:?}", k);
    println!("final t = {}", resp.t.last().unwrap());
    Ok(())
}
