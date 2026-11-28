//! Compact cards, validated decks and a direct 5–7 card evaluator.
use crate::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Card(u8);
impl Card {
    /// IDs 0..52: clubs, diamonds, hearts, spades; ranks 2 through ace.
    pub const fn new(id: u8) -> Option<Self> {
        if id < 52 { Some(Self(id)) } else { None }
    }
    pub const fn id(self) -> u8 { self.0 }
    pub const fn rank(self) -> u8 { self.0 % 13 + 2 }
    pub const fn suit(self) -> u8 { self.0 / 13 }
}
pub(crate) const EMPTY: Card = Card(0);

/// Explicit simulation RNG, not suitable for adversarial/real-money dealing.
#[derive(Clone)]
pub struct SimRng(u64);
impl SimRng {
    pub const fn new(seed: u64) -> Self { Self(seed) }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    /// Rejection sampling avoids modulo bias. Zero has no valid output.
    pub fn below(&mut self, bound: u64) -> Option<u64> {
        if bound == 0 { return None; }
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let x = self.next_u64();
            if x >= threshold { return Some(x % bound); }
        }
    }
}

#[derive(Clone)]
pub struct Deck { cards: [Card; 52], cursor: usize }
impl Deck {
    pub fn shuffled(rng: &mut SimRng) -> Self {
        let mut cards = std::array::from_fn(|i| Card(i as u8));
        for i in (1..52).rev() {
            let j = rng.below((i + 1) as u64).expect("positive bound") as usize;
            cards.swap(i, j);
        }
        Self { cards, cursor: 0 }
    }
    /// Inject a trusted full permutation, with index zero dealt first.
    pub fn from_order(cards: [Card; 52]) -> Result<Self, Error> {
        let mut mask = 0u64;
        for c in cards {
            let bit = 1u64 << c.id();
            if mask & bit != 0 { return Err(Error::DuplicateCard); }
            mask |= bit;
        }
        Ok(Self { cards, cursor: 0 })
    }
    pub(crate) fn is_fresh(&self) -> bool { self.cursor == 0 }
    pub(crate) fn draw(&mut self) -> Card {
        let c = self.cards[self.cursor];
        self.cursor += 1;
        c
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct HandRank(u32);
impl HandRank {
    /// 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight,
    /// 5 flush, 6 full house, 7 quads, 8 straight flush.
    pub const fn category(self) -> u8 { (self.0 >> 20) as u8 }
    pub const fn value(self) -> u32 { self.0 }
}
fn pack(category: u8, ranks: &[u8]) -> HandRank {
    let mut v = u32::from(category) << 20;
    for (i, &r) in ranks.iter().enumerate() { v |= u32::from(r) << (16 - 4*i); }
    HandRank(v)
}
fn straight(mask: u16) -> Option<u8> {
    for high in (6..=14).rev() {
        let seq = 0b11111u16 << (high-4);
        if mask & seq == seq { return Some(high); }
    }
    if mask & 0x403c == 0x403c { Some(5) } else { None }
}
fn top<const N: usize>(mask: u16) -> [u8; N] {
    let mut out = [0; N];
    let mut i = 0;
    for r in (2..=14).rev() {
        if mask & (1 << r) != 0 && i < N {
            out[i] = r;
            i += 1;
        }
    }
    out
}
pub fn evaluate(cards: &[Card]) -> Result<HandRank, Error> {
    if !(5..=7).contains(&cards.len()) { return Err(Error::CardCount); }
    let mut seen = 0u64;
    for c in cards {
        let bit = 1u64 << c.id();
        if seen & bit != 0 { return Err(Error::DuplicateCard); }
        seen |= bit;
    }
    Ok(rank(cards))
}
pub(crate) fn rank(cards: &[Card]) -> HandRank {
    let mut counts = [0u8; 15];
    let mut suits = [0u16; 4];
    let mut mask = 0u16;
    for &c in cards {
        let r = c.rank();
        counts[r as usize] += 1;
        let b = 1u16 << r;
        mask |= b;
        suits[c.suit() as usize] |= b;
    }
    let flush = suits.into_iter().find(|m| m.count_ones() >= 5);
    if let Some(m) = flush {
        if let Some(r) = straight(m) { return pack(8, &[r]); }
    }
    let mut pairs = 0u16;
    let mut trips = 0u16;
    for r in (2..=14).rev() {
        match counts[r as usize] {
            4 => return pack(7, &[r, top::<1>(mask & !(1 << r))[0]]),
            3 => { trips |= 1 << r; pairs |= 1 << r; }
            2 => pairs |= 1 << r,
            _ => {}
        }
    }
    if trips != 0 {
        let r = top::<1>(trips)[0];
        let p = pairs & !(1 << r);
        if p != 0 { return pack(6, &[r, top::<1>(p)[0]]); }
    }
    if let Some(m) = flush { return pack(5, &top::<5>(m)); }
    if let Some(r) = straight(mask) { return pack(4, &[r]); }
    if trips != 0 {
        let r = top::<1>(trips)[0];
        let k = top::<2>(mask & !(1 << r));
        return pack(3, &[r, k[0], k[1]]);
    }
    if pairs.count_ones() >= 2 {
        let p = top::<2>(pairs);
        return pack(2, &[p[0], p[1], top::<1>(mask & !(1 << p[0]) & !(1 << p[1]))[0]]);
    }
    if pairs != 0 {
        let r = top::<1>(pairs)[0];
        let k = top::<3>(mask & !(1 << r));
        return pack(1, &[r,k[0],k[1],k[2]]);
    }
    pack(0, &top::<5>(mask))
}
