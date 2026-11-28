//! Train: cargo run --release --example neural_arena -- train 6 20000 64 5000 model.pknn
//! Eval:  cargo run --release --example neural_arena -- eval 6 10000 128 0 model.pknn
use poker::{arena::{self,Arena,ArenaConfig,Stats},monte_carlo::MonteCarloConfig,
    neural::{Network,TrainConfig,Trainer,PARAMETERS},Config,Rake};
use std::{error::Error,time::Instant};

fn show(label:&str,s:Stats) {
    let (lo,hi)=s.confidence95().unwrap_or((f64::NAN,f64::NAN));
    println!("{label}: {} hands, {} decisions, {:.2} BB net, {:.3} BB/100, 95% CI [{lo:.3}, {hi:.3}], SD {:.3} BB/100",
        s.hands,s.decisions,s.net_bb,s.bb100(),s.sd_bb100().unwrap_or(0.0));
}
fn main()->Result<(),Box<dyn Error>> {
    let a:Vec<_>=std::env::args().skip(1).collect();
    let mode=a.first().map_or("train",String::as_str);
    let players:usize=a.get(1).map_or(Ok(6),|s|s.parse())?;
    let hands:u64=a.get(2).map_or(Ok(20_000),|s|s.parse())?;
    let trials:u32=a.get(3).map_or(Ok(64),|s|s.parse())?;
    let evaluation:u64=a.get(4).map_or(Ok(5_000),|s|s.parse())?;
    let path=a.get(5).map_or("model.pknn",String::as_str);
    let rake_bps:u16=a.get(6).map_or(Ok(0),|s|s.parse())?;
    let seed:u64=a.get(7).map_or(Ok(123),|s|s.parse())?;
    let hero:usize=a.get(8).map_or(Ok(0),|s|s.parse())?;
    let mut game=Config::new(1,2);
    game.rake=Rake{basis_points:rake_bps,cap:10,no_flop_no_drop:true};
    let cfg=ArenaConfig{players,hero,game,opponent:MonteCarloConfig{trials,..MonteCarloConfig::default()},..ArenaConfig::default()};
    let start=Instant::now();
    println!("{players} seats, neural seat {hero}, MC trials {trials}, {PARAMETERS} parameters, rake {rake_bps} bps");
    match mode {
        "train"=>{
            let initial=Network::new(seed);
            let mut trainer=Trainer::new(initial.clone(),TrainConfig::default())?;
            let mut env=Arena::new(cfg,seed^0x123456789abcdef0)?;
            let stats=arena::train(&mut env,&mut trainer,hands,32)?;
            show("training (sampled, changing policy)",stats);
            std::fs::write(path,trainer.network().to_bytes())?;
            println!("saved {path}; optimizer state not included");
            if evaluation>0 {
                let (before,after,delta)=arena::compare(cfg,&initial,trainer.network(),seed^0xfedcba9876543210,evaluation,true)?;
                show("held-out initial greedy",before);
                show("held-out trained greedy",after);
                show("paired difference",delta);
            }
        }
        "eval"=>{
            let model=Network::from_bytes(&std::fs::read(path)?)?;
            let mut env=Arena::new(cfg,seed^0x70ac1359bd2468ef)?;
            show("frozen greedy",arena::evaluate(&mut env,&model,hands,true)?);
        }
        _=>return Err("mode must be train or eval".into()),
    }
    println!("elapsed {:.3}s",start.elapsed().as_secs_f64());
    Ok(())
}
