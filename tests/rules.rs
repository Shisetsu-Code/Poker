use poker::*;

fn c(rank: u8, suit: u8) -> Card {
    Card::new(suit*13+rank-2).unwrap()
}
fn deck(prefix: &[Card]) -> Deck {
    let mut cards = Vec::from(prefix);
    for id in 0..52 {
        let x = Card::new(id).unwrap();
        if !cards.contains(&x) { cards.push(x); }
    }
    Deck::from_order(cards.try_into().unwrap()).unwrap()
}
fn new(stacks: &[u64], button: usize) -> Hand {
    Hand::new(Config::new(1,2), stacks, button, &mut SimRng::new(10)).unwrap()
}
fn act(h: &mut Hand, seat: usize, action: Action) {
    assert_eq!(h.actor(),Some(seat));
    h.act(seat,action).unwrap();
    assert!(h.check_invariants());
}
fn finish_checks(h: &mut Hand) {
    while let Some(s)=h.actor() { act(h,s,Action::Check); }
}

#[test]
fn heads_up_order_and_big_blind_option() {
    let mut h = new(&[100,100],0);
    let p=h.public_state();
    assert_eq!((p.small_blind,p.big_blind,p.actor),(0,1,Some(0)));
    assert_eq!(p.pot,3);
    act(&mut h,0,Action::Call);
    assert_eq!(h.legal_actions().unwrap().raise.unwrap().min_to,4);
    act(&mut h,1,Action::Check);
    assert_eq!(h.public_state().street,Street::Flop);
    assert_eq!(h.actor(),Some(1));
    finish_checks(&mut h);
    let out=h.outcome().unwrap();
    assert_eq!(out.final_stacks.iter().sum::<u64>(),200);
    assert_eq!(h.next_button(&out.final_stacks[..2]).unwrap(),1);
    let next=h.next_hand(&mut SimRng::new(11)).unwrap();
    assert_eq!(next.public_state().button,1);
}
#[test]
fn six_max_order_with_empty_seat() {
    let mut h=new(&[100,0,100,100,100,100],0);
    assert_eq!((h.public_state().small_blind,h.public_state().big_blind,h.actor()),(2,3,Some(4)));
    assert_eq!(h.observe(1).unwrap().hole,None);
    for i in [4,5,0,2] { act(&mut h,i,Action::Call); }
    act(&mut h,3,Action::Check);
    assert_eq!(h.actor(),Some(2));
    finish_checks(&mut h);
    assert_eq!(h.outcome().unwrap().final_stacks.iter().sum::<u64>(),500);
}
#[test]
fn invalid_actions_leave_state_unchanged() {
    let mut h=new(&[100,100,100],0);
    let before=h.public_state();
    let obs=h.observe(0).unwrap();
    assert_eq!(h.act(1,Action::Call),Err(Error::NotTurn));
    assert_eq!(h.act(0,Action::Check),Err(Error::IllegalAction));
    assert_eq!(h.act(0,Action::RaiseTo(3)),Err(Error::IllegalAction));
    assert_eq!(h.act(0,Action::RaiseTo(101)),Err(Error::IllegalAction));
    assert_eq!(h.act_at(0,1,Action::Call),Err(Error::StaleRevision));
    assert_eq!(before,h.public_state());
    assert_eq!(obs,h.observe(0).unwrap());
    assert!(h.outcome().is_none());
    act(&mut h,0,Action::Fold);
    act(&mut h,1,Action::Fold);
    assert_eq!(h.act(2,Action::Check),Err(Error::HandComplete));
}
#[test]
fn no_flop_no_drop_and_uncalled_return() {
    let mut cfg=Config::new(1,2);
    cfg.rake=Rake { basis_points:500,cap:100,no_flop_no_drop:true };
    let mut h=Hand::new(cfg,&[100,100],0,&mut SimRng::new(4)).unwrap();
    act(&mut h,0,Action::RaiseTo(10));
    act(&mut h,1,Action::Fold);
    let o=h.outcome().unwrap();
    assert_eq!(o.total_rake,0);
    assert_eq!(o.refunds[0],8);
    assert_eq!(o.payouts[0],4);
    assert_eq!(&o.final_stacks[..2],&[102,98]);
    assert!(o.revealed.iter().all(Option::is_none));
    assert!(h.public_state().board.iter().all(Option::is_none));
}
#[test]
fn short_big_blind_and_dry_side_pot() {
    let h=new(&[100,1],0);
    assert!(h.is_complete());
    assert_eq!(h.outcome().unwrap().pots[0].gross,2);
    let h=new(&[1,100],0);
    assert!(h.is_complete());
    assert_eq!(h.outcome().unwrap().refunds[1],1);
    let mut h=new(&[100,100,1],0);
    assert_eq!(h.legal_actions().unwrap().call,Some(2));
    assert_eq!(h.legal_actions().unwrap().raise.unwrap().min_to,4);
    act(&mut h,0,Action::Call);
    act(&mut h,1,Action::Call);
    assert_eq!(h.public_state().street,Street::Flop);
    finish_checks(&mut h);
    let o=h.outcome().unwrap();
    assert_eq!(o.pots.len(),2);
    assert_eq!((o.pots[0].gross,o.pots[1].gross),(3,2));
}
#[test]
fn short_all_in_does_not_reopen() {
    let mut h=new(&[100,100,100,100,5],0);
    act(&mut h,3,Action::RaiseTo(4));
    act(&mut h,4,Action::AllIn);
    assert_eq!(h.legal_actions().unwrap().raise.unwrap().min_to,7);
    act(&mut h,0,Action::Call);
    act(&mut h,1,Action::Fold);
    act(&mut h,2,Action::Fold);
    let l=h.legal_actions().unwrap();
    assert_eq!(l.call,Some(1));
    assert!(l.raise.is_none());
    assert!(!l.all_in);
    assert_eq!(h.act(3,Action::RaiseTo(7)),Err(Error::IllegalAction));
    act(&mut h,3,Action::Call);
    finish_checks(&mut h);
}
#[test]
fn cumulative_short_all_ins_reopen() {
    let mut h=new(&[100,100,100,100,5,6],0);
    act(&mut h,3,Action::RaiseTo(4));
    act(&mut h,4,Action::AllIn);
    act(&mut h,5,Action::AllIn);
    act(&mut h,0,Action::Call);
    act(&mut h,1,Action::Fold);
    act(&mut h,2,Action::Fold);
    let l=h.legal_actions().unwrap();
    assert_eq!(l.raise.unwrap().min_to,8);
    act(&mut h,3,Action::RaiseTo(8));
    assert_eq!(h.legal_actions().unwrap().raise.unwrap().min_to,10);
    act(&mut h,0,Action::Call);
    finish_checks(&mut h);
}
#[test]
fn main_side_pot_and_uncalled_all_in() {
    let d=deck(&[
        c(13,0),c(12,0),c(14,0),c(13,1),c(12,1),c(14,1),
        c(4,0),c(2,0),c(3,1),c(7,2),c(5,0),c(9,3),c(6,0),c(11,0),
    ]);
    let mut h=Hand::with_deck(Config::new(1,2),&[50,100,200],0,d).unwrap();
    act(&mut h,0,Action::Call);
    act(&mut h,1,Action::Call);
    act(&mut h,2,Action::AllIn);
    act(&mut h,0,Action::AllIn);
    act(&mut h,1,Action::AllIn);
    let o=h.outcome().unwrap();
    assert_eq!(o.pots.len(),2);
    assert_eq!((o.pots[0].gross,o.pots[0].eligible,o.pots[0].winners),(150,0b111,0b001));
    assert_eq!((o.pots[1].gross,o.pots[1].eligible,o.pots[1].winners),(100,0b110,0b010));
    assert_eq!(&o.refunds[..3],&[0,0,100]);
    assert_eq!(&o.final_stacks[..3],&[150,100,100]);
}
#[test]
fn split_pot_odd_chip_and_folded_privacy() {
    let d=deck(&[
        c(2,0),c(3,0),c(4,0),c(5,0),c(6,0),c(7,0),
        c(8,0),c(10,3),c(11,3),c(12,3),c(9,0),c(13,3),c(10,0),c(14,3),
    ]);
    let mut h=Hand::with_deck(Config::new(1,2),&[100,100,100],0,d).unwrap();
    act(&mut h,0,Action::Call);
    act(&mut h,1,Action::Fold);
    act(&mut h,2,Action::Check);
    finish_checks(&mut h);
    let o=h.outcome().unwrap();
    assert_eq!(o.pots.len(),1);
    assert_eq!(o.pots[0].gross,5);
    assert_eq!(o.pots[0].winners,0b101);
    assert_eq!(&o.payouts[..3],&[2,0,3]);
    assert_eq!(o.revealed[1],None);
    assert_eq!(o.ranks[0],o.ranks[2]);
}
#[test]
fn rake_cap_and_conservation() {
    let mut cfg=Config::new(1,2);
    cfg.rake=Rake { basis_points:500,cap:3,no_flop_no_drop:true };
    let mut h=Hand::new(cfg,&[100,100],0,&mut SimRng::new(4)).unwrap();
    act(&mut h,0,Action::AllIn);
    act(&mut h,1,Action::Call);
    let o=h.outcome().unwrap();
    assert_eq!(o.total_rake,3);
    assert_eq!(o.pots[0].rake,3);
    assert_eq!(o.final_stacks.iter().sum::<u64>(),197);
}
#[test]
fn inputs_and_extreme_chip_values() {
    let mut rng=SimRng::new(0);
    let cfg=Config::new(1,2);
    assert!(matches!(Hand::new(cfg,&[1],0,&mut rng),Err(Error::SeatCount)));
    assert!(matches!(Hand::new(cfg,&[1,0],0,&mut rng),Err(Error::TooFewPlayers)));
    assert!(matches!(Hand::new(cfg,&[0,1,1],0,&mut rng),Err(Error::Button)));
    assert!(matches!(Hand::new(cfg,&[u64::MAX,1],0,&mut rng),Err(Error::ChipOverflow)));
    assert!(matches!(Deck::from_order([c(2,0);52]),Err(Error::DuplicateCard)));
    let mut h=new(&[u64::MAX-100,100],0);
    act(&mut h,0,Action::AllIn);
    act(&mut h,1,Action::Call);
    assert_eq!(h.outcome().unwrap().final_stacks.iter().sum::<u64>(),u64::MAX);
}

#[test]
fn reproducible_observations_and_results() {
    let mut a=SimRng::new(123);
    let mut b=SimRng::new(123);
    for _ in 0..100 {
        let mut x=Hand::new(Config::new(1,2),&[100;6],0,&mut a).unwrap();
        let mut y=Hand::new(Config::new(1,2),&[100;6],0,&mut b).unwrap();
        while let Some(s)=x.actor() {
            assert_eq!(x.observe(s).unwrap(),y.observe(s).unwrap());
            let l=x.legal_actions().unwrap();
            let action=if l.check { Action::Check } else { Action::Call };
            act(&mut x,s,action);
            act(&mut y,s,action);
        }
        assert_eq!(x.outcome(),y.outcome());
    }
}

#[test]
fn physical_blind_obligations_follow_the_previous_big_blind() {
    let mut h=new(&[100;4],0);
    while let Some(i)=h.actor() {let l=h.legal_actions().unwrap();h.act(i,if l.check{Action::Check}else{Action::Call}).unwrap();}
    for (stacks,expected) in [
        ([100,0,100,100],(1,2,3)), ([100,100,0,100],(1,2,3)),
        ([100,0,0,100],(0,0,3)), ([0,100,100,0],(2,2,1)),
    ] {
        let next=h.next_hand_with_stacks(&stacks,&mut SimRng::new(8)).unwrap();
        let s=next.public_state();
        assert_eq!((s.button,s.small_blind,s.big_blind),expected);
        assert_eq!(s.seats[s.big_blind].committed,2);
        assert_eq!(s.seats[s.small_blind].committed,u64::from(stacks[s.small_blind]>0));
    }
}
