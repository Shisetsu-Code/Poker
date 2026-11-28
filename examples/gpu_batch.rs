//! Emit complete trajectories from independent local arenas for a frozen policy.
#[path = "gpu_batch/waves.rs"]
mod waves;
use poker::arena::{Arena, ArenaConfig};
use poker::monte_carlo::MonteCarloConfig;
use poker::neural::{Network, TrainConfig, Trainer, INPUTS};
use poker::SimRng;
use std::{
    env, fs,
    io::{self, Write},
    thread,
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let mut output = io::BufWriter::new(io::stdout().lock());
    if args.first().map(String::as_str) == Some("init") && args.len() == 2 {
        output.write_all(&Network::new(args[1].parse()?).to_bytes())?;
        return Ok(());
    }
    if args.len() != 8 && !(args.len() == 9 && matches!(args[8].as_str(), "gpu" | "wave-cpu")) {
        return Err("expected phase model hands trials workers seed players verify".into());
    }
    let imitation = match args[0].as_str() {
        "teacher" => true,
        "rl" => false,
        _ => return Err("invalid phase".into()),
    };
    let net = Network::from_bytes(&fs::read(&args[1])?)?;
    let hands: usize = args[2].parse()?;
    let trials = args[3].parse()?;
    let workers: usize = args[4].parse()?;
    let mut rng = SimRng::new(args[5].parse()?);
    let players = args[6].parse()?;
    let verify: bool = args[7].parse()?;
    if hands == 0 || workers == 0 {
        return Err("positive hands and workers required".into());
    }
    let workers = workers.min(hands);
    let cfg = ArenaConfig {
        players,
        opponent: MonteCarloConfig {
            trials,
            ..Default::default()
        },
        ..Default::default()
    };
    let groups = if args.len() == 9 {
        vec![waves::play(&args, &net, imitation, &mut output)?]
    } else {
        thread::scope(|scope| {
            let mut jobs = Vec::new();
            for i in 0..workers {
                let seed = rng.next_u64();
                let count = hands / workers + usize::from(i < hands % workers);
                let net = &net;
                jobs.push(scope.spawn(move || {
                    let mut arena = Arena::new(
                        ArenaConfig {
                            hero: (seed % players.max(1) as u64) as usize,
                            ..cfg
                        },
                        seed,
                    )?;
                    (0..count)
                        .map(|_| {
                            if imitation {
                                arena.play_teacher()
                            } else {
                                arena.play(net, false, true)
                            }
                        })
                        .collect::<Result<Vec<_>, poker::arena::ArenaError>>()
                }));
            }
            jobs.into_iter()
                .map(|j| j.join().expect("arena worker"))
                .collect::<Result<Vec<_>, _>>()
        })?
    };
    let rows = groups
        .iter()
        .flatten()
        .map(|ep| ep.decisions)
        .sum::<usize>();
    output.write_all(&u32::try_from(rows)?.to_le_bytes())?;
    output.write_all(&(INPUTS as u32).to_le_bytes())?;
    for ep in groups.iter().flatten() {
        for (frame, action) in &ep.trajectory {
            for &x in frame.features() {
                output.write_all(&x.to_le_bytes())?;
            }
            output.write_all(&(*action as f32).to_le_bytes())?;
            output.write_all(&ep.reward.to_le_bytes())?;
        }
    }
    if verify {
        let mut reference = Trainer::new(
            net,
            TrainConfig {
                entropy: if imitation { 0.0 } else { 0.01 },
                ..Default::default()
            },
        )?;
        let timer = Instant::now();
        for ep in groups.iter().flatten() {
            if imitation {
                reference.add_imitation_episode(&ep.trajectory, ep.reward)?;
            } else {
                reference.add_episode(&ep.trajectory, ep.reward)?;
            }
        }
        for &g in reference.gradient_sum() {
            output.write_all(&g.to_le_bytes())?;
        }
        eprintln!(
            "Rust reference gradients {:.3} ms",
            timer.elapsed().as_secs_f64() * 1000.0
        );
    }
    output.flush()?;
    Ok(())
}
