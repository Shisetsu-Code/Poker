use poker::*;

fn c(r:u8,s:u8)->Card { Card::new(s*13+r-2).unwrap() }

#[test]
fn categories_and_kickers() {
    let wheel=evaluate(&[c(14,0),c(2,1),c(3,2),c(4,3),c(5,0)]).unwrap();
    let six=evaluate(&[c(2,0),c(3,1),c(4,2),c(5,3),c(6,0)]).unwrap();
    assert_eq!(wheel.category(),4);
    assert!(six>wheel);
    let full=evaluate(&[c(14,0),c(14,1),c(14,2),c(13,0),c(13,1),c(13,2),c(2,0)]).unwrap();
    let lower=evaluate(&[c(13,0),c(13,1),c(13,2),c(14,0),c(14,1)]).unwrap();
    assert_eq!(full.category(),6);
    assert!(full>lower);
    assert_eq!(evaluate(&[c(14,0);5]),Err(Error::DuplicateCard));
    assert_eq!(evaluate(&[c(14,0);4]),Err(Error::CardCount));
}
#[test]
fn exhaustive_five_card_category_counts() {
    // Exact combinatorial reference for all C(52,5) = 2,598,960 hands.
    let cards: [Card;52]=std::array::from_fn(|i| Card::new(i as u8).unwrap());
    let mut hist=[0u64;9];
    for a in 0..48 { for b in a+1..49 { for c in b+1..50 {
        for d in c+1..51 { for e in d+1..52 {
            let rank=evaluate(&[cards[a],cards[b],cards[c],cards[d],cards[e]]).unwrap();
            hist[rank.category() as usize]+=1;
        }}
    }}}
    assert_eq!(hist,[1302540,1098240,123552,54912,10200,5108,3744,624,40]);
}
#[test]
fn seven_card_direct_matches_all_twenty_one_subsets() {
    let mut rng=SimRng::new(0xcafe);
    for _ in 0..50_000 {
        let mut pool:[Card;52]=std::array::from_fn(|i| Card::new(i as u8).unwrap());
        for i in 0..7 {
            let j=i+rng.below((52-i) as u64).unwrap() as usize;
            pool.swap(i,j);
        }
        let mut best=None;
        for a in 0..7 { for b in a+1..7 {
            let mut five=[pool[0];5];
            let mut n=0;
            for (i,&card) in pool[..7].iter().enumerate() {
                if i!=a && i!=b { five[n]=card; n+=1; }
            }
            let r=evaluate(&five).unwrap();
            best=Some(best.map_or(r,|p:HandRank|p.max(r)));
        }}
        assert_eq!(evaluate(&pool[..7]).unwrap(),best.unwrap());
    }
}

/* Independent five-card oracle: sort ranks, count runs, and compare
   multiplicity/rank tuples. Deliberately does not use bitmasks or the engine's
   ranking helpers. */
fn oracle(cards: &[Card;5]) -> u32 {
    let mut values = cards.map(Card::rank);
    values.sort_unstable_by(|a,b| b.cmp(a));
    let flush = cards.iter().all(|c| c.suit() == cards[0].suit());
    let straight = if values == [14,5,4,3,2] { Some(5) }
        else if values.windows(2).all(|w| w[0] == w[1]+1) { Some(values[0]) }
        else { None };
    let mut groups: Vec<(u8,u8)> = Vec::with_capacity(5);
    for &r in &values {
        if let Some(last) = groups.last_mut().filter(|g|g.1==r) { last.0+=1; }
        else { groups.push((1,r)); }
    }
    groups.sort_unstable_by(|a,b|b.cmp(a));
    let r: Vec<u8> = groups.iter().map(|g|g.1).collect();
    let (category,kickers) = match (flush,straight,groups[0].0,groups.get(1).map(|g|g.0)) {
        (true,Some(high),_,_) => (8,vec![high]),
        (_,_,4,_) => (7,r),
        (_,_,3,Some(2)) => (6,r),
        (true,_,_,_) => (5,values.to_vec()),
        (_,Some(high),_,_) => (4,vec![high]),
        (_,_,3,_) => (3,r),
        (_,_,2,Some(2)) => (2,r),
        (_,_,2,_) => (1,r),
        _ => (0,r),
    };
    ((category as u32)<<20) |
        kickers.iter().enumerate().map(|(i,&k)| u32::from(k)<<(16-4*i)).sum::<u32>()
}

#[test]
fn independent_five_card_oracle() {
    let mut rng=SimRng::new(0xdeadcafe);
    for _ in 0..100_000 {
        let mut pool:[Card;52]=std::array::from_fn(|i|Card::new(i as u8).unwrap());
        for i in 0..7 {
            let j=i+rng.below((52-i) as u64).unwrap() as usize;
            pool.swap(i,j);
        }
        let mut best=0;
        for a in 0..7 {
            for b in a+1..7 {
                let mut five=[pool[0];5];
                let mut n=0;
                for (i,&card) in pool[..7].iter().enumerate() {
                    if i!=a && i!=b { five[n]=card; n+=1; }
                }
                let expected=oracle(&five);
                assert_eq!(evaluate(&five).unwrap().value(),expected);
                best=best.max(expected);
            }
        }
        assert_eq!(evaluate(&pool[..7]).unwrap().value(),best);
    }
}
