use poker::*;

#[test]
fn randomized_legal_games_conserve_chips_and_terminate() {
    let mut cards=SimRng::new(123456789);
    let mut choices=SimRng::new(987654321);
    for n in 2..=6 {
        for round in 0..20_000 {
            let mut stacks=[0u64;6];
            for s in &mut stacks[..n] { *s=1+choices.below(400).unwrap(); }
            if n>2 && round%7==0 { stacks[n-1]=0; }
            let button=(0..n).filter(|&i|stacks[i]>0).nth(round%stacks[..n].iter().filter(|&&x|x>0).count()).unwrap();
            let mut cfg=Config::new(1,2);
            cfg.rake=Rake { basis_points: if round%2==0 { 500 } else {0},cap:20,no_flop_no_drop:true };
            let total:u64=stacks.iter().sum();
            let mut h=Hand::new(cfg,&stacks[..n],button,&mut cards).unwrap();
            let mut steps=0;
            while let Some(actor)=h.actor() {
                assert!(h.check_invariants());
                let l=h.legal_actions().unwrap();
                let choice=choices.below(100).unwrap();
                let action=if choice<12 && l.fold { Action::Fold }
                    else if choice<20 && l.all_in { Action::AllIn }
                    else if choice<40 && l.raise.is_some() {
                        let r=l.raise.unwrap();
                        Action::RaiseTo(r.min_to+choices.below(r.max_to-r.min_to+1).unwrap())
                    }
                    else if l.check { Action::Check } else { Action::Call };
                h.act(actor,action).unwrap();
                steps+=1;
                assert!(steps<10_000);
            }
            let o=h.outcome().unwrap();
            assert!(h.check_invariants());
            assert_eq!(o.final_stacks.iter().sum::<u64>()+o.total_rake,total);
            assert_eq!(o.pots.iter().map(|p|p.gross-p.rake).sum::<u64>(),o.payouts.iter().sum::<u64>());
            for p in &o.pots {
                assert_ne!(p.eligible,0);
                assert_ne!(p.winners,0);
                assert_eq!(p.winners & !p.eligible,0);
            }
            let mut mask=0u64;
            for i in 0..n {
                if let Some(hole)=h.observe(i).unwrap().hole {
                    for c in hole {
                        let bit=1u64<<c.id(); assert_eq!(mask&bit,0); mask|=bit;
                    }
                }
            }
            for c in h.public_state().board.into_iter().flatten() {
                let bit=1u64<<c.id(); assert_eq!(mask&bit,0); mask|=bit;
            }
        }
    }
}
