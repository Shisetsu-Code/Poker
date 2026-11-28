use poker::{arena::{self,Arena,ArenaConfig},monte_carlo::MonteCarloConfig,neural::{Frame,Network,NeuralError,Trainer,TrainConfig,PARAMETERS},Action,Config,Hand,SimRng};

fn frame()->Frame {
    let cfg=Config::new(1,2);
    let h=Hand::new(cfg,&[200,200],0,&mut SimRng::new(42)).unwrap();
    Frame::from_observation(cfg,&h.observe(0).unwrap(),0).unwrap()
}
#[test]
fn probabilities_mask_and_action_legality() {
    let cfg=Config::new(1,2);
    let net=Network::new(5);
    let mut deck_rng=SimRng::new(12);
    let mut policy_rng=SimRng::new(34);
    for n in 2..=6 {
        for _ in 0..100 {
            let mut h=Hand::new(cfg,&[40;6][..n],0,&mut deck_rng).unwrap();
            while let Some(seat)=h.actor() {
                let f=Frame::from_observation(cfg,&h.observe(seat).unwrap(),seat).unwrap();
                assert!(f.features().iter().all(|x|x.is_finite()));
                let d=net.choose(&f,&mut policy_rng,false);
                assert_eq!(f.actions()[d.index],Some(d.action));
                assert!((d.probabilities.iter().sum::<f32>()-1.0).abs()<1e-5);
                for (i,a) in f.actions().iter().enumerate() {
                    if a.is_none() {assert_eq!(d.probabilities[i],0.0);}
                    for b in &f.actions()[..i] {
                        if a.is_some() {assert_ne!(a,b);}
                    }
                }
                h.act(seat,d.action).unwrap();
            }
            assert_eq!(h.outcome().unwrap().final_stacks.iter().sum::<u64>(),40*n as u64);
        }
    }
}
#[test]
fn checkpoint_roundtrip_and_validation() {
    let f=frame();
    let net=Network::new(99);
    let b=net.to_bytes();
    assert_eq!(b.len(),12+4*PARAMETERS);
    let copy=Network::from_bytes(&b).unwrap();
    assert_eq!(copy.to_bytes(),b);
    assert_eq!(net.choose(&f,&mut SimRng::new(1),false),copy.choose(&f,&mut SimRng::new(1),false));
    assert!(matches!(Network::from_bytes(&b[..b.len()-1]),Err(NeuralError::InvalidCheckpoint)));
    let mut bad=b.clone();
    bad[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(Network::from_bytes(&bad),Err(NeuralError::InvalidCheckpoint)));
}
#[test]
fn optimizer_learns_from_positive_reward() {
    let f=frame();
    let net=Network::new(7);
    let before=net.choose(&f,&mut SimRng::new(0),true).probabilities[1];
    let mut t=Trainer::new(net,TrainConfig{entropy:0.0,critic:0.0,..TrainConfig::default()}).unwrap();
    for _ in 0..32 {
        t.add_episode(&[(f.clone(),1)],1.0).unwrap();
        assert!(t.update().unwrap());
    }
    let after=t.network().choose(&f,&mut SimRng::new(0),true).probabilities[1];
    assert!(after>before+0.1);
    assert!(!t.update().unwrap());
    assert_eq!(t.add_episode(&[(f.clone(),99)],1.0),Err(NeuralError::InvalidAction));
    assert_eq!(t.add_episode(&[(f,1)],f32::NAN),Err(NeuralError::NonFinite));
}
#[test]
fn deterministic_training_and_frozen_evaluation() {
    let cfg=ArenaConfig{players:3,opponent:MonteCarloConfig{trials:8,..MonteCarloConfig::default()},..ArenaConfig::default()};
    let initial=Network::new(77);
    let mut a=Trainer::new(initial.clone(),TrainConfig::default()).unwrap();
    let mut b=Trainer::new(initial.clone(),TrainConfig::default()).unwrap();
    let sa=arena::train(&mut Arena::new(cfg,1).unwrap(),&mut a,128,16).unwrap();
    let sb=arena::train(&mut Arena::new(cfg,1).unwrap(),&mut b,128,16).unwrap();
    assert_eq!(sa.net_bb,sb.net_bb);
    assert_eq!(a.network().to_bytes(),b.network().to_bytes());
    assert_ne!(initial.to_bytes(),a.network().to_bytes());
    let bytes=a.network().to_bytes();
    let (x,y,d)=arena::compare(cfg,a.network(),a.network(),2,64,true).unwrap();
    assert_eq!(x.net_bb,y.net_bb);
    assert_eq!(d.bb100(),0.0);
    assert_eq!(a.network().to_bytes(),bytes);
    let stat=arena::evaluate(&mut Arena::new(cfg,3).unwrap(),a.network(),100,true).unwrap();
    assert_eq!(stat.hands,100);
    assert!(stat.bb100().is_finite());
}
#[test]
fn invalid_observation_and_short_stack() {
    let cfg=Config::new(1,2);
    let mut h=Hand::new(cfg,&[200,4],0,&mut SimRng::new(3)).unwrap();
    assert!(Frame::from_observation(cfg,&h.observe(1).unwrap(),1).is_err());
    h.act(0,Action::Call).unwrap();
    let f=Frame::from_observation(cfg,&h.observe(1).unwrap(),1).unwrap();
    assert_eq!(f.actions().iter().flatten().count(),2);
    let mut obs=h.observe(1).unwrap();
    obs.hole=None;
    assert!(Frame::from_observation(cfg,&obs,1).is_err());
}

#[test]
fn teacher_imitation_learns_even_on_negative_terminal_reward() {
    let f=frame();
    let net=Network::new(77);
    let before=net.choose(&f,&mut SimRng::new(0),true).probabilities[1];
    let mut t=Trainer::new(net,TrainConfig{entropy:0.0,critic:0.0,..TrainConfig::default()}).unwrap();
    for _ in 0..32 {
        t.add_imitation_episode(&[(f.clone(),1)],-1.0).unwrap();
        t.update().unwrap();
    }
    let after=t.network().choose(&f,&mut SimRng::new(0),true).probabilities[1];
    assert!(after>before+0.1);
    let i=f.closest_action(Action::RaiseTo(9)).unwrap();
    assert!(matches!(f.actions()[i],Some(Action::RaiseTo(_))));
}
#[test]
fn teacher_arena_demonstrations_and_action_counts() {
    let cfg=ArenaConfig{players:6,opponent:MonteCarloConfig{trials:8,..MonteCarloConfig::default()},..ArenaConfig::default()};
    let mut t=Trainer::new(Network::new(8),TrainConfig::default()).unwrap();
    let mut a=Arena::new(cfg,100).unwrap();
    let stats=arena::imitate(&mut a,&mut t,200,16).unwrap();
    assert_eq!(stats.hands,200);
    assert_eq!(stats.actions.iter().sum::<u64>(),stats.decisions);
    assert!(stats.actions[1]>0);
    let ep=a.play_teacher().unwrap();
    assert_eq!(ep.trajectory.len(),ep.decisions);
    assert_eq!(ep.actions.iter().sum::<u64>(),ep.decisions as u64);
}
