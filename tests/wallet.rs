use poker::{
    arena::{Arena, ArenaConfig, ArenaError},
    monte_carlo::MonteCarloConfig,
    neural::Network,
    Config, Rake,
};
#[test]
fn finite_wallets_conserve_money_and_limit_every_loss() {
    let mut cfg = ArenaConfig {
        players: 4,
        hero: 0,
        stack_bb: 10,
        opponent: MonteCarloConfig {
            trials: 3,
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.game.rake = Rake {
        basis_points: 500,
        cap: 5,
        no_flop_no_drop: false,
    };
    let net = Network::new(12);
    let mut arena = Arena::with_wallets(cfg, 6, &[61, 43, 0, 87]).unwrap();
    let mut rake = 0;
    for _ in 0..2000 {
        let before = arena.balances().unwrap().to_vec();
        let ep = arena.play(&net, false, true).unwrap();
        let after = arena.balances().unwrap();
        assert_eq!(ep.net_bb, (after[0] as f64 - before[0] as f64) / 2.);
        for (&a, b) in after.iter().zip(before) {
            assert!(a >= b.saturating_sub(20));
        }
        rake += ep.total_rake;
        assert_eq!(after.iter().sum::<u64>() + rake, 191);
        if arena.session_complete() {
            assert!(matches!(
                arena.play(&net, true, false),
                Err(ArenaError::SessionComplete)
            ));
            return;
        }
    }
    panic!("expected finite session to terminate");
}
#[test]
fn handles_a_hand_already_all_in_from_blinds() {
    let cfg = ArenaConfig {
        players: 2,
        game: Config::new(1, 2),
        ..Default::default()
    };
    let mut arena = Arena::with_wallets(cfg, 7, &[1, 1]).unwrap();
    let ep = arena.play(&Network::new(2), true, false).unwrap();
    assert_eq!(ep.decisions, 0);
    assert_eq!(arena.balances().unwrap().iter().sum::<u64>(), 2);
    assert_eq!(ep.net_bb, (arena.balances().unwrap()[0] as f64 - 1.) / 2.);
    for funds in [&[0, 2][..], &[1][..], &[u64::MAX, 1][..]] {
        assert!(Arena::with_wallets(cfg, 0, funds).is_err());
    }
}
