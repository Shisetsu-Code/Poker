use poker::{monte_carlo::{decide,decide_checkdown,estimate_equity,MonteCarloConfig,PolicyError},simulation::{Boundary,PlayerPolicy,Simulation,SimulationError,Step},*};

fn c(rank:u8,suit:u8)->Card {Card::new(suit*13+rank-2).unwrap()}
fn deck(prefix:&[Card])->Deck {
    let mut cards=prefix.to_vec();
    for i in 0..52 {
        let card=Card::new(i).unwrap();
        if !cards.contains(&card) {cards.push(card);}
    }
    Deck::from_order(cards.try_into().unwrap()).unwrap()
}
fn settings(trials:u32)->MonteCarloConfig {
    MonteCarloConfig {trials,..MonteCarloConfig::default()}
}
#[test]
fn royal_board_splits_exactly_at_all_table_sizes() {
    let board=[c(10,3),c(11,3),c(12,3),c(13,3),c(14,3)];
    let mut rng=SimRng::new(3);
    for opponents in 1..=5 {
        let e=estimate_equity([c(2,0),c(3,0)],&board,opponents,1000,&mut rng).unwrap();
        assert_eq!(e.ties,1000);
        assert_eq!(e.losses+e.outright_wins,0);
        assert!((e.share-1.0/(opponents+1) as f64).abs()<1e-10);
        assert!(e.standard_error<1e-8);
    }
}
#[test]
fn equity_is_deterministic_and_uses_only_visible_cards() {
    let hole=[c(14,0),c(14,1)];
    let mut a=SimRng::new(123);
    let mut b=SimRng::new(123);
    let x=estimate_equity(hole,&[],1,20_000,&mut a).unwrap();
    let y=estimate_equity(hole,&[],1,20_000,&mut b).unwrap();
    assert_eq!(x,y);
    assert!((0.81..0.89).contains(&x.share));
    assert_eq!(x.outright_wins+x.ties+x.losses,x.trials);
    assert!(x.standard_error>0.0 && x.standard_error<0.01);
}
#[test]
fn rejects_invalid_inputs_without_advancing_rng() {
    let mut a=SimRng::new(42);
    let mut b=a.clone();
    let hole=[c(14,0),c(14,1)];
    assert_eq!(estimate_equity(hole,&[],0,100,&mut a),Err(PolicyError::InvalidOpponents));
    assert_eq!(estimate_equity(hole,&[],1,0,&mut a),Err(PolicyError::InvalidTrials));
    assert_eq!(estimate_equity(hole,&[c(14,0),c(2,0),c(3,0)],1,10,&mut a),Err(PolicyError::InvalidCards));
    assert_eq!(estimate_equity(hole,&[c(2,0)],1,10,&mut a),Err(PolicyError::InvalidCards));
    assert_eq!(a.next_u64(),b.next_u64());
}
#[test]
fn forced_nut_hand_compares_incremental_ev() {
    let d=deck(&[
        c(8,0),c(14,3),c(9,0),c(2,0),
        c(3,0),c(10,3),c(11,3),c(12,3),c(4,0),c(13,3),c(5,0),c(7,1),
    ]);
    let cfg=Config::new(1,2);
    let mut h=Hand::with_deck(cfg,&[100,100],0,d).unwrap();
    h.act(0,Action::Call).unwrap();
    h.act(1,Action::Check).unwrap();
    for _ in 0..2 {
        h.act(1,Action::Check).unwrap();
        h.act(0,Action::Check).unwrap();
    }
    assert_eq!(h.public_state().street,Street::River);
    h.act(1,Action::RaiseTo(10)).unwrap();
    let d=decide_checkdown(settings(50),cfg,&h.observe(0).unwrap(),0,&mut SimRng::new(2)).unwrap();
    assert_eq!(d.equity.share,1.0);
    assert_eq!(d.call_cost,10);
    assert_eq!(d.check_call_ev,14.0);
    assert_eq!(d.raise_to,Some(28));
    assert_eq!(d.raise_ev,Some(32.0));
    assert_eq!(d.action,Action::RaiseTo(28));
    let modeled=decide(settings(500),cfg,&h.observe(0).unwrap(),0,&mut SimRng::new(2)).unwrap();
    assert_eq!(modeled.equity.share,1.0);
    // Some opponents fold and some re-raise: checking down and always calling
    // are not the response model used by the default policy.
    assert_ne!(modeled.raise_ev,d.raise_ev);
    h.act(0,d.action).unwrap();
}
#[test]
fn side_pot_is_not_counted_as_hero_equity_and_rake_is_applied() {
    let d=deck(&[
        c(8,0),c(9,0),c(14,3),c(6,0),c(5,0),c(2,0),
        c(3,0),c(10,3),c(11,3),c(12,3),c(4,0),c(13,3),c(7,0),c(7,1),
    ]);
    let mut cfg=Config::new(1,2);
    cfg.rake=Rake {basis_points:1000,cap:100,no_flop_no_drop:true};
    let mut h=Hand::with_deck(cfg,&[5,50,100],0,d).unwrap();
    h.act(0,Action::Call).unwrap();
    h.act(1,Action::Call).unwrap();
    h.act(2,Action::Check).unwrap();
    for _ in 0..2 {
        for seat in [1,2,0] {h.act(seat,Action::Check).unwrap();}
    }
    h.act(1,Action::RaiseTo(10)).unwrap();
    h.act(2,Action::Call).unwrap();
    let d=decide(settings(10),cfg,&h.observe(0).unwrap(),0,&mut SimRng::new(0)).unwrap();
    assert_eq!(d.equity.share,1.0);
    assert_eq!(d.call_cost,3);
    // Gross 29, of which only 15 belongs to the main pot. Rake 2,
    // allocated main-pot first. Hero nets 13 - 3 = 10.
    assert_eq!(d.check_call_ev,10.0);
    assert_eq!(d.raise_to,None);
    assert_eq!(d.action,Action::Call);
    h.act(0,d.action).unwrap();
    let o=h.outcome().unwrap();
    assert_eq!(o.payouts[0],13);
    assert_eq!(o.total_rake,2);
}
#[test]
fn seat_selection_and_external_turns_are_enforced() {
    let mc=PlayerPolicy::MonteCarlo(settings(16));
    let mut sim=Simulation::new(Config::new(1,2),&[100,100,100],0,&[PlayerPolicy::External,mc,PlayerPolicy::CheckCall],42,7).unwrap();
    assert_eq!(sim.set_policy(1,PlayerPolicy::CheckCall),Err(SimulationError::Engine(Error::HandInProgress)));
    assert_eq!(sim.step().unwrap(),Step::Boundary(Boundary::ExternalTurn{seat:0,hand_id:0,revision:0}));
    assert_eq!(sim.act_external(1,0,0,Action::Call),Err(SimulationError::NotExternal));
    assert_eq!(sim.act_external(0,1,0,Action::Call),Err(SimulationError::StaleHand));
    assert_eq!(sim.act_external(0,0,1,Action::Call),Err(SimulationError::Engine(Error::StaleRevision)));
    sim.act_external(0,0,0,Action::Call).unwrap();
    let Step::Acted{seat,decision,..}=sim.step().unwrap() else {panic!("MC must act");};
    assert_eq!(seat,1);
    assert_eq!(decision.unwrap().equity.trials,16);
    while let Boundary::ExternalTurn {seat,hand_id,revision}=sim.run_until_boundary().unwrap() {
        assert_eq!(seat,0);
        let l=sim.observe(seat).unwrap().legal.unwrap();
        sim.act_external(seat,hand_id,revision,if l.check{Action::Check}else{Action::Call}).unwrap();
    }
    sim.set_policy(0,mc).unwrap();
    sim.set_policy(1,PlayerPolicy::CheckCall).unwrap();
    sim.next_hand_with_stacks(&[100,100,100]).unwrap();
    assert_eq!(sim.hand_id(),1);
    assert_eq!(sim.policy(0),Ok(mc));
    assert_eq!(sim.run_until_boundary().unwrap(),Boundary::Complete);
    assert_eq!(sim.outcome().unwrap().final_stacks.iter().sum::<u64>(),300);
}
#[test]
fn policy_rng_consumption_does_not_change_deals() {
    let cfg=Config::new(1,2);
    let mut a=Simulation::new(cfg,&[100;6],0,&[PlayerPolicy::CheckCall;6],99,1).unwrap();
    let mut b=Simulation::new(cfg,&[100;6],0,&[PlayerPolicy::MonteCarlo(settings(8));6],99,2).unwrap();
    for _ in 0..100 {
        for s in 0..6 {
            assert_eq!(a.observe(s).unwrap().hole,b.observe(s).unwrap().hole);
        }
        assert_eq!(a.run_until_boundary().unwrap(),Boundary::Complete);
        assert_eq!(b.run_until_boundary().unwrap(),Boundary::Complete);
        a.next_hand_with_stacks(&[100;6]).unwrap();
        b.next_hand_with_stacks(&[100;6]).unwrap();
    }
}
#[test]
fn mixed_policies_terminate_and_conserve_chips() {
    let mc=PlayerPolicy::MonteCarlo(settings(24));
    for n in 2..=6 {
        let cfg=Config::new(1,2);
        let policies=[mc,PlayerPolicy::RandomLegal,mc,PlayerPolicy::CheckCall,mc,PlayerPolicy::RandomLegal];
        let mut sim=Simulation::new(cfg,&[40;6][..n],0,&policies[..n],12,34).unwrap();
        for _ in 0..200 {
            let mut actions=0;
            loop {
                match sim.step().unwrap() {
                    Step::Acted{seat,decision,..}=>{
                        assert_eq!(decision.is_some(),matches!(policies[seat],PlayerPolicy::MonteCarlo(_)));
                        actions+=1;
                        assert!(actions<1000);
                    }
                    Step::Boundary(Boundary::Complete)=>break,
                    _=>panic!("no external seats"),
                }
            }
            assert_eq!(sim.outcome().unwrap().final_stacks.iter().sum::<u64>(),40*n as u64);
            sim.next_hand_with_stacks(&[40;6][..n]).unwrap();
        }
    }
}
