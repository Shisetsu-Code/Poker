use poker::{
    arena::Episode,
    monte_carlo::{decide_parallel, MonteCarloConfig},
    neural::{Frame, Network, ACTIONS},
    Action, Config, Hand, SimRng,
};
use std::{
    error::Error,
    io::{Read, Write},
};

struct Table {
    hand: Hand,
    hero: usize,
    rng: SimRng,
    trajectory: Vec<(Frame, usize)>,
}
fn encode(action: Action) -> Result<i32, Box<dyn Error>> {
    Ok(match action {
        Action::Fold => -2,
        Action::Check | Action::Call => -1,
        Action::RaiseTo(t) => i32::try_from(t)?,
        Action::AllIn => return Err("unnormalized all-in".into()),
    })
}
fn get_f64() -> Result<f64, Box<dyn Error>> {
    let mut bytes = [0; 8];
    std::io::stdin().read_exact(&mut bytes)?;
    Ok(f64::from_le_bytes(bytes))
}
pub fn play(
    args: &[String],
    net: &Network,
    imitation: bool,
    output: &mut impl Write,
) -> Result<Vec<Episode>, Box<dyn Error>> {
    let count = args[2].parse::<usize>()?;
    let cfg = Config::new(1, 2);
    let mc = MonteCarloConfig {
        trials: args[3].parse()?,
        ..Default::default()
    };
    mc.validate()?;
    let mut root = SimRng::new(args[5].parse()?);
    let n: usize = args[6].parse()?;
    let verify = args[7] == "true";
    let gpu = args[8] == "gpu";
    if !(2..=6).contains(&n) || count == 0 {
        return Err("invalid table dimensions".into());
    }
    let mut tables = Vec::with_capacity(count);
    for j in 0..count {
        let mut deck = SimRng::new(root.next_u64());
        tables.push(Table {
            hand: Hand::new(cfg, &[200; 6][..n], j % n, &mut deck)?,
            hero: 0,
            rng: SimRng::new(root.next_u64()),
            trajectory: Vec::new(),
        });
    }
    loop {
        let mut requests = Vec::new();
        let mut pending = Vec::new();
        for (index, table) in tables.iter_mut().enumerate() {
            while let Some(i) = table.hand.actor() {
                let obs = table.hand.observe(i)?;
                if i == table.hero && !imitation {
                    let frame = Frame::from_observation(cfg, &obs, i)?;
                    let d = net.choose(&frame, &mut table.rng, false);
                    table.hand.act(i, d.action)?;
                    table.trajectory.push((frame, d.index));
                    continue;
                }
                let l = obs.legal.unwrap();
                let call = l.call.unwrap_or(0);
                let raise = l.raise.map(|r| {
                    (obs.public.current_bet
                        + (obs.public.pot + call) * u64::from(mc.raise_pot_bps) / 10000)
                        .clamp(r.min_to, r.max_to)
                });
                let mut data = vec![n as i32, obs.public.button as i32, i as i32];
                data.extend(obs.hole.unwrap().map(|c| i32::from(c.id())));
                data.extend(
                    obs.public
                        .board
                        .map(|c| c.map_or(-1, |x| i32::from(x.id()))),
                );
                data.push(i32::try_from(obs.history.len())?);
                data.push(raise.map_or(-1, |v| v as i32));
                for a in &obs.history {
                    data.push(encode(*a)?);
                }
                let seed = table.rng.next_u64();
                let reference = if !gpu || verify {
                    Some(decide_parallel(mc, cfg, &obs, i, &mut SimRng::new(seed))?)
                } else {
                    None
                };
                requests.push((data, seed));
                pending.push((index, obs, i, raise, reference));
                break;
            }
        }
        if pending.is_empty() {
            break;
        }
        if gpu {
            output.write_all(&(pending.len() as u32).to_le_bytes())?;
            for (data, seed) in requests {
                output.write_all(&(data.len() as u32).to_le_bytes())?;
                output.write_all(&seed.to_le_bytes())?;
                for x in data {
                    output.write_all(&x.to_le_bytes())?;
                }
            }
            output.flush()?;
        }
        for (index, obs, i, raise, reference) in pending {
            let l = obs.legal.unwrap();
            let action = if gpu {
                let base = get_f64()?;
                let raised = get_f64()?;
                if !base.is_finite() || !raised.is_finite() {
                    return Err("nonfinite GPU estimate".into());
                }
                if let Some(d) = reference {
                    if (base - d.check_call_ev).abs() > 1e-7
                        || (raised - d.raise_ev.unwrap_or(0.0)).abs() > 1e-7
                    {
                        return Err(format!("GPU/Rust EV mismatch in {:?}, base {base} vs {}, raise {raised} vs {:?}",obs.public.street,d.check_call_ev,d.raise_ev).into());
                    }
                }
                let passive = if l.check {
                    Action::Check
                } else if base >= 0.0 {
                    Action::Call
                } else {
                    Action::Fold
                };
                if let Some(to) = raise {
                    let extra = to - obs.public.seats[i].street_committed - l.call.unwrap_or(0);
                    if raised
                        > base.max(0.0) + extra as f64 * f64::from(mc.min_raise_gain_bps) / 10000.0
                    {
                        Action::RaiseTo(to)
                    } else {
                        passive
                    }
                } else {
                    passive
                }
            } else {
                reference.unwrap().action
            };
            let t = &mut tables[index];
            if i == t.hero {
                let f = Frame::from_observation(cfg, &obs, i)?;
                let k = f.closest_action(action)?;
                t.hand.act(i, f.actions()[k].unwrap())?;
                t.trajectory.push((f, k));
            } else {
                t.hand.act(i, action)?;
            }
        }
    }
    if gpu {
        output.write_all(&0u32.to_le_bytes())?;
    }
    Ok(tables
        .into_iter()
        .map(|t| {
            let result = t.hand.outcome().unwrap();
            let delta = result.final_stacks[t.hero] as f64 - 200.0;
            let mut actions = [0; ACTIONS];
            for (_, k) in &t.trajectory {
                actions[*k] += 1;
            }
            Episode {
                net_bb: delta / 2.0,
                reward: (delta / 200.0) as f32,
                decisions: t.trajectory.len(),
                total_rake: 0,
                trajectory: t.trajectory,
                actions,
            }
        })
        .collect())
}
