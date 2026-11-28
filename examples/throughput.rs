use poker::{Action, Config, Hand, SimRng};
use std::{hint::black_box, time::Instant};

fn main() {
    let count: u64=std::env::args().nth(1).map(|s|s.parse().expect("positive hand count")).unwrap_or(1_000_000);
    assert!(count>0);
    let mut rng=SimRng::new(42);
    for n in 2..=6 {
        let start=Instant::now();
        let mut actions=0u64;
        for i in 0..count {
            let mut h=Hand::new(Config::new(1,2),&[200;6][..n],i as usize%n,&mut rng).unwrap();
            while let Some(s)=h.actor() {
                let l=h.legal_actions().unwrap();
                h.act(s,if l.check {Action::Check} else {Action::Call}).unwrap();
                actions+=1;
            }
            black_box(h.outcome().unwrap());
        }
        let sec=start.elapsed().as_secs_f64();
        println!("{n} seats: {count} hands, {actions} actions, {sec:.3} s, {:.0} hands/s, {:.0} actions/s",count as f64/sec,actions as f64/sec);
    }
}
