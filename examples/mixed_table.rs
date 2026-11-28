//! Usage: cargo run --release --example mixed_table -- 6 0,2,4 1000 256 random
use poker::{monte_carlo::MonteCarloConfig,simulation::{Boundary,PlayerPolicy,Simulation},Config};
use std::{error::Error,time::Instant};

fn main()->Result<(),Box<dyn Error>> {
    let args:Vec<_>=std::env::args().skip(1).collect();
    let n:usize=args.first().map_or(Ok(6),|s|s.parse())?;
    let seats=args.get(1).map_or("0,2,4",String::as_str);
    let hands:u64=args.get(2).map_or(Ok(1000),|s|s.parse())?;
    let trials:u32=args.get(3).map_or(Ok(256),|s|s.parse())?;
    let other=match args.get(4).map_or("random",String::as_str) {
        "random"=>PlayerPolicy::RandomLegal,
        "checkcall"=>PlayerPolicy::CheckCall,
        _=>return Err("other must be random or checkcall".into()),
    };
    if !(2..=6).contains(&n) || hands==0 {return Err("players must be 2..6 and hands must be positive".into());}
    let mut policies=vec![other;n];
    let mc=PlayerPolicy::MonteCarlo(MonteCarloConfig{trials,..MonteCarloConfig::default()});
    for s in seats.split(',').filter(|s|!s.is_empty()) {
        let i:usize=s.parse()?;
        let p=policies.get_mut(i).ok_or("MC seat out of range (zero-based)")?;
        *p=mc;
    }
    let cfg=Config::new(1,2);
    let stacks=vec![200;n];
    let mut sim=Simulation::new(cfg,&stacks,0,&policies,42,777)?;
    let mut profit=[0i128;6];
    let start=Instant::now();
    for h in 0..hands {
        assert_eq!(sim.run_until_boundary()?,Boundary::Complete);
        let o=sim.outcome().unwrap();
        for (i,p) in profit.iter_mut().enumerate().take(n) {
            *p+=i128::from(o.final_stacks[i])-200;
        }
        if h+1<hands {sim.next_hand_with_stacks(&stacks)?;}
    }
    let sec=start.elapsed().as_secs_f64();
    println!("{n} seats, {hands} hands, {trials} trials, {sec:.3} s, {:.0} hands/s",hands as f64/sec);
    for (i,p) in profit.iter().enumerate().take(n) {
        println!("seat {i} {:?}: {:.3} BB/100",policies[i],*p as f64*100.0/(cfg.big_blind as f64*hands as f64));
    }
    Ok(())
}
