use poker::{
    arena::{Arena, ArenaConfig, Stats},
    monte_carlo::MonteCarloConfig,
    neural::Network,
    Config, Rake, SimRng,
};
use std::{
    env,
    error::Error,
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if !(5..=9).contains(&args.len()) {
        return Err("wallet_session MODEL BALANCES_BB HAND_LIMIT SESSIONS CSV [CAP_BB=100] [TRIALS=24] [SEED=1001] [RAKE_BPS=0]".into());
    }
    let net = Network::from_bytes(&std::fs::read(&args[0])?)?;
    let balances = args[1]
        .split(',')
        .map(|v| {
            v.parse::<u64>()?
                .checked_mul(2)
                .ok_or("capital overflow".into())
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let cap = args.get(5).map_or(Ok(100), |v| v.parse())?;
    let limit: u64 = args[2].parse()?;
    let sessions: u64 = args[3].parse()?;
    if sessions == 0 || limit == 0 {
        return Err("sessions and hand limit must be positive".into());
    }
    let trials = args.get(6).map_or(Ok(24), |v| v.parse())?;
    let mut seeds = SimRng::new(args.get(7).map_or(Ok(1001), |v| v.parse())?);
    let mut game = Config::new(1, 2);
    game.rake = Rake {
        basis_points: args.get(8).map_or(Ok(0), |v| v.parse())?,
        cap: 10,
        no_flop_no_drop: true,
    };
    let cfg = ArenaConfig {
        game,
        players: balances.len(),
        hero: 0,
        stack_bb: cap,
        opponent: MonteCarloConfig {
            trials,
            ..Default::default()
        },
    };
    Arena::with_wallets(cfg, 0, &balances)?;
    let f: File = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args[4])?;
    let mut ledger = BufWriter::new(f);
    write!(
        ledger,
        "session,seed,hand,status,hand_net_bb,rake_chips,hero_drawdown_bb"
    )?;
    for i in 0..balances.len() {
        write!(ledger, ",wallet_{i}_chips")?;
    }
    writeln!(ledger)?;
    let initial = balances.iter().map(|&v| v as u128).sum::<u128>();
    let (mut bankrupt, mut last_player) = (0u64, 0u64);
    let mut stats = Stats::default();
    let mut max_dd = 0;
    for id in 1..=sessions {
        let seed = seeds.next_u64();
        let mut arena = Arena::with_wallets(cfg, seed, &balances)?;
        let mut peak = balances[0];
        let mut rake = 0u128;
        for h in 1..=limit {
            let ep = arena.play(&net, true, false)?;
            stats.add_episode(&ep);
            let b = arena.balances().unwrap();
            rake += ep.total_rake as u128;
            if b.iter().map(|&v| v as u128).sum::<u128>() + rake != initial {
                return Err("wallet conservation failed".into());
            }
            peak = peak.max(b[0]);
            max_dd = max_dd.max(peak - b[0]);
            let status = if b[0] == 0 {
                bankrupt += 1;
                "bust"
            } else if arena.session_complete() {
                last_player += 1;
                "last_player"
            } else if h == limit {
                "limit"
            } else {
                "playing"
            };
            write!(
                ledger,
                "{id},{seed},{h},{status},{},{},{}",
                ep.net_bb,
                ep.total_rake,
                (peak - b[0]) as f64 / 2.0
            )?;
            for v in b {
                write!(ledger, ",{v}")?;
            }
            writeln!(ledger)?;
            if arena.session_complete() {
                break;
            }
        }
        ledger.flush()?;
    }
    println!("sessions={sessions} bust={bankrupt} last_player={last_player} limit={} hands={} net_bb={} bb_per_100={:.3} max_drawdown_bb={}",sessions-bankrupt-last_player,stats.hands,stats.net_bb,stats.bb100(),max_dd as f64/2.0);
    Ok(())
}
