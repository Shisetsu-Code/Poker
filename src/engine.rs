use crate::{cards::{rank, EMPTY}, Card, Deck, Error, HandRank, SimRng};

pub type Chips = u64;
pub const MAX_SEATS: usize = 6;
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Rake {
    pub basis_points: u16,
    pub cap: Chips,
    pub no_flop_no_drop: bool,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Config {
    pub small_blind: Chips,
    pub big_blind: Chips,
    pub rake: Rake,
}
impl Config {
    pub fn new(small_blind: Chips, big_blind: Chips) -> Self {
        Self { small_blind, big_blind, rake: Rake::default() }
    }
    fn validate(self) -> Result<(), Error> {
        if self.small_blind == 0 || self.small_blind >= self.big_blind {
            return Err(Error::Blinds);
        }
        if self.rake.basis_points > 10_000 { return Err(Error::Rake); }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Street { Preflop, Flop, Turn, River, Complete }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Action {
    Fold, Check, Call,
    /// Total commitment on this street, not an incremental amount.
    RaiseTo(Chips),
    AllIn,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RaiseRange { pub min_to: Chips, pub max_to: Chips }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegalActions {
    pub fold: bool,
    pub check: bool,
    /// Exact number of chips a Call would transfer, capped by stack.
    pub call: Option<Chips>,
    pub raise: Option<RaiseRange>,
    pub all_in: bool,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SeatState {
    pub stack: Chips,
    pub committed: Chips,
    pub street_committed: Chips,
    pub in_hand: bool,
    pub folded: bool,
    pub all_in: bool,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublicState {
    pub seat_count: usize,
    pub seats: [SeatState; MAX_SEATS],
    pub button: usize,
    pub small_blind: usize,
    pub big_blind: usize,
    pub street: Street,
    pub board: [Option<Card>; 5],
    pub actor: Option<usize>,
    pub current_bet: Chips,
    pub last_full_raise: Chips,
    /// Outstanding committed chips; zero after settlement.
    pub pot: Chips,
    pub revision: u64,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Observation {
    pub public: PublicState,
    pub hole: Option<[Card; 2]>,
    pub legal: Option<LegalActions>,
    /// Accepted public actions in chronological order, excluding forced blinds.
    pub history: Vec<Action>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Pot {
    pub gross: Chips,
    pub rake: Chips,
    pub eligible: u8,
    pub winners: u8,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Outcome {
    pub pots: Vec<Pot>,
    pub payouts: [Chips; MAX_SEATS],
    pub refunds: [Chips; MAX_SEATS],
    pub final_stacks: [Chips; MAX_SEATS],
    pub total_rake: Chips,
    pub revealed: [Option<[Card; 2]>; MAX_SEATS],
    pub ranks: [Option<HandRank>; MAX_SEATS],
}

#[derive(Clone, Copy, Default)]
struct Player {
    stack: Chips,
    total: Chips,
    round: Chips,
    live: bool,
    dealt: bool,
    acted_at: Option<Chips>,
    hole: [Option<Card>; 2],
}
/// One authoritative hand. Not Debug/Serialize/Clone: no accidental deck exposure.
pub struct Hand {
    cfg: Config,
    n: usize,
    p: [Player; MAX_SEATS],
    button: usize,
    sb: usize,
    bb: usize,
    street: Street,
    board: [Option<Card>; 5],
    board_len: usize,
    deck: Deck,
    actor: Option<usize>,
    bet: Chips,
    min_raise: Chips,
    revision: u64,
    history: Vec<Action>,
    initial_total: Chips,
    outcome: Option<Outcome>,
}
impl Hand {
    pub fn new(cfg: Config, stacks: &[Chips], button: usize, rng: &mut SimRng) -> Result<Self, Error> {
        // Validate before consuming caller RNG.
        Self::validate(cfg, stacks, button)?;
        Self::with_deck(cfg, stacks, button, Deck::shuffled(rng))
    }
    fn validate(cfg: Config, stacks: &[Chips], button: usize) -> Result<Chips, Error> {
        cfg.validate()?;
        if !(2..=MAX_SEATS).contains(&stacks.len()) { return Err(Error::SeatCount); }
        if stacks.iter().filter(|&&s| s > 0).count() < 2 { return Err(Error::TooFewPlayers); }
        if stacks.get(button).copied().unwrap_or(0) == 0 { return Err(Error::Button); }
        stacks.iter().try_fold(0u64, |sum, &s| sum.checked_add(s).ok_or(Error::ChipOverflow))
    }
    pub fn with_deck(cfg: Config, stacks: &[Chips], button: usize, deck: Deck) -> Result<Self, Error> {
        Self::validate(cfg, stacks, button)?;
        let next = |i| (1..=stacks.len()).map(|d| (i+d)%stacks.len()).find(|&j| stacks[j]>0).unwrap();
        let sb = if stacks.iter().filter(|&&s| s>0).count()==2 {button} else {next(button)};
        Self::start(cfg, stacks, [button,sb,next(sb)], deck)
    }
    pub(crate) fn start(cfg:Config, stacks:&[Chips], positions:[usize;3], deck:Deck)->Result<Self,Error> {
        let [button,sb,bb]=positions;
        let total = Self::validate(cfg, stacks, bb)?;
        if button>=stacks.len() || sb>=stacks.len() || bb==sb || bb==button {return Err(Error::Button);}
        if !deck.is_fresh() { return Err(Error::DeckUsed); }
        let n = stacks.len();
        let mut h = Self {
            cfg, n, p: std::array::from_fn(|i| {
                let stack = stacks.get(i).copied().unwrap_or(0);
                Player { stack, live: stack > 0, dealt: stack > 0, ..Player::default() }
            }),
            button, sb, bb, street: Street::Preflop,
            board: [None; 5], board_len: 0, deck, actor: None,
            bet: cfg.big_blind, min_raise: cfg.big_blind, revision: 0,
            history:Vec::new(), initial_total: total, outcome: None,
        };
        // Deal clockwise from the button's left, two separate passes.
        for card in 0..2 {
            for offset in 1..=n {
                let i = (button + offset) % n;
                if h.p[i].dealt { h.p[i].hole[card] = Some(h.deck.draw()); }
            }
        }
        h.pay(h.sb, cfg.small_blind.min(h.p[h.sb].stack));
        h.pay(h.bb, cfg.big_blind.min(h.p[h.bb].stack));
        h.advance(h.bb);
        Ok(h)
    }
    fn live_count(&self) -> usize { self.p[..self.n].iter().filter(|p| p.live).count() }
    fn active_count(&self) -> usize { self.p[..self.n].iter().filter(|p| p.live && p.stack > 0).count() }
    fn pay(&mut self, i: usize, amount: Chips) {
        let p = &mut self.p[i];
        p.stack -= amount;
        p.round += amount;
        p.total += amount;
    }
    fn target(&self, i: usize) -> Chips {
        // No dry side-pot betting: when only one player has chips,
        // require only the actual live opponents' commitments.
        if self.active_count() == 1 {
            self.p[..self.n].iter().enumerate()
                .filter(|(j,p)| *j != i && p.live).map(|(_,p)| p.round).max().unwrap_or(0)
        } else { self.bet }
    }
    fn needs_action(&self, i: usize) -> bool {
        let p = &self.p[i];
        if !p.live || p.stack == 0 { return false; }
        if self.active_count() == 1 { return p.round < self.target(i); }
        p.acted_at.is_none() || p.round < self.bet
    }
    pub(crate) fn fork_for_rollout(&self)->Self {
        Self {cfg:self.cfg,n:self.n,p:self.p,button:self.button,sb:self.sb,bb:self.bb,street:self.street,
            board:self.board,board_len:self.board_len,deck:self.deck.clone(),actor:self.actor,bet:self.bet,
            min_raise:self.min_raise,revision:self.revision,initial_total:self.initial_total,
            history:self.history.clone(),outcome:self.outcome.clone()}
    }
    pub fn actor(&self) -> Option<usize> { self.actor }
    pub fn is_complete(&self) -> bool { self.outcome.is_some() }
    pub fn outcome(&self) -> Option<&Outcome> { self.outcome.as_ref() }
    pub fn public_state(&self) -> PublicState {
        PublicState {
            seat_count: self.n, button: self.button, small_blind: self.sb, big_blind: self.bb,
            street: self.street, board: self.board, actor: self.actor, current_bet: self.bet,
            last_full_raise: self.min_raise, revision: self.revision,
            pot: self.p.iter().map(|p| p.total).sum(),
            seats: std::array::from_fn(|i| {
                let p = self.p[i];
                SeatState { stack:p.stack, committed:p.total, street_committed:p.round,
                    in_hand:p.dealt, folded:p.dealt && !p.live,
                    all_in:p.live && p.stack == 0 && !self.is_complete() }
            }),
        }
    }
    pub fn observe(&self, seat: usize) -> Result<Observation, Error> {
        let p = self.p.get(seat).filter(|_| seat < self.n).ok_or(Error::Seat)?;
        Ok(Observation { history:self.history.clone(), public:self.public_state(), hole:p.hole[0].zip(p.hole[1]).map(|(a,b)| [a,b]),
            legal: if self.actor == Some(seat) { self.legal_actions() } else { None } })
    }
    pub fn legal_actions(&self) -> Option<LegalActions> {
        let i = self.actor?;
        let p = &self.p[i];
        let target = self.target(i);
        let due = target.saturating_sub(p.round);
        let max_to = p.round + p.stack;
        let reopened = p.acted_at.is_none_or(|last| self.bet.saturating_sub(last) >= self.min_raise);
        let raise = if self.active_count() >= 2 && reopened && max_to > self.bet {
            // If the full minimum cannot be reached, the only raise is all-in.
            Some(RaiseRange { min_to: self.bet.saturating_add(self.min_raise).min(max_to), max_to })
        } else { None };
        Some(LegalActions { fold: due > 0, check: due == 0,
            call: (due > 0).then_some(due.min(p.stack)), raise,
            all_in: due >= p.stack || raise.is_some() })
    }
    pub fn act_at(&mut self, seat: usize, revision: u64, action: Action) -> Result<(), Error> {
        if revision != self.revision { return Err(Error::StaleRevision); }
        self.act(seat, action)
    }
    pub fn act(&mut self, seat: usize, action: Action) -> Result<(), Error> {
        if self.is_complete() { return Err(Error::HandComplete); }
        if seat >= self.n { return Err(Error::Seat); }
        if self.actor != Some(seat) { return Err(Error::NotTurn); }
        let legal = self.legal_actions().expect("actor exists");
        let p = self.p[seat];
        let target = match action {
            Action::Fold if legal.fold => None,
            Action::Check if legal.check => Some(p.round),
            Action::Call => Some(p.round + legal.call.ok_or(Error::IllegalAction)?),
            Action::RaiseTo(to) if legal.raise.is_some_and(|r| (r.min_to..=r.max_to).contains(&to)) => Some(to),
            Action::AllIn if legal.all_in => Some(p.round + p.stack),
            _ => return Err(Error::IllegalAction),
        };
        // No fallible paths after this point; rejected actions leave state untouched.
        if let Some(to) = target {
            self.pay(seat, to-p.round);
            if to > self.bet {
                let delta = to-self.bet;
                if delta >= self.min_raise { self.min_raise = delta; }
                self.bet = to;
            }
            self.p[seat].acted_at = Some(self.bet);
        } else {
            self.p[seat].live = false;
        }
        self.history.push(action);
        self.revision += 1;
        self.advance(seat);
        debug_assert!(self.check_invariants());
        Ok(())
    }
    fn advance(&mut self, mut after: usize) {
        loop {
            if self.live_count() == 1 {
                self.settle(false);
                return;
            }
            if let Some(i) = (1..=self.n).map(|d| (after+d)%self.n).find(|&i| self.needs_action(i)) {
                self.actor = Some(i);
                return;
            }
            if self.street == Street::River {
                self.settle(true);
                return;
            }
            self.actor = None;
            self.bet = 0;
            self.min_raise = self.cfg.big_blind;
            for p in &mut self.p { p.round = 0; p.acted_at = None; }
            // A burn before each community street, even when running out an all-in.
            self.deck.draw();
            let (street, count) = match self.street {
                Street::Preflop => (Street::Flop,3),
                Street::Flop => (Street::Turn,1),
                Street::Turn => (Street::River,1),
                _ => unreachable!("advance called on active hand"),
            };
            self.street = street;
            for _ in 0..count {
                self.board[self.board_len] = Some(self.deck.draw());
                self.board_len += 1;
            }
            after = self.button;
        }
    }
    fn settle(&mut self, showdown: bool) {
        let mut out = Outcome {
            pots: Vec::with_capacity(self.n), payouts:[0;MAX_SEATS], refunds:[0;MAX_SEATS],
            final_stacks:[0;MAX_SEATS], total_rake:0, revealed:[None;MAX_SEATS], ranks:[None;MAX_SEATS],
        };
        let mut live = 0u8;
        for i in 0..self.n {
            if !self.p[i].live { continue; }
            live |= 1 << i;
            if showdown {
                let a = self.p[i].hole[0].expect("dealt");
                let b = self.p[i].hole[1].expect("dealt");
                let mut seven = [EMPTY;7];
                seven[0]=a; seven[1]=b;
                for j in 0..5 { seven[j+2]=self.board[j].expect("river dealt"); }
                out.revealed[i]=Some([a,b]);
                out.ranks[i]=Some(rank(&seven));
            }
        }
        // Partition contributions by distinct levels. Folded chips remain
        // in the pot but folded seats can never win it.
        let mut levels: [Chips;MAX_SEATS] = std::array::from_fn(|i| self.p[i].total);
        levels.sort_unstable();
        let mut prev = 0;
        for level in levels {
            if level <= prev { continue; }
            let mut contributors = 0u8;
            for (i, player) in self.p[..self.n].iter().enumerate() {
                if player.total >= level { contributors |= 1 << i; }
            }
            let count = contributors.count_ones();
            let amount = (level-prev)*Chips::from(count);
            prev = level;
            if count == 1 {
                out.refunds[contributors.trailing_zeros() as usize] += amount;
                continue;
            }
            let eligible = contributors & live;
            assert_ne!(eligible,0,"pot without eligible players");
            // Compute winners independently for every side pot.
            let best = (0..self.n).filter(|i| eligible & (1<<i) != 0)
                .map(|i| out.ranks[i]).max().expect("eligible player");
            let winners = (0..self.n).filter(|&i| eligible & (1<<i) != 0 && out.ranks[i] == best)
                .fold(0u8, |m,i| m | (1<<i));
            // Dead-money levels do not create independent side pots. Merge equal
            // eligibility so a tied hand receives exactly one odd-chip allocation.
            if let Some(last) = out.pots.last_mut().filter(|p| p.eligible == eligible) {
                last.gross += amount;
            } else {
                out.pots.push(Pot { gross:amount, rake:0, eligible, winners });
            }
        }
        let gross: Chips = out.pots.iter().map(|p| p.gross).sum();
        let mut rake = if self.cfg.rake.no_flop_no_drop && self.board_len == 0 { 0 } else {
            ((u128::from(gross)*u128::from(self.cfg.rake.basis_points)/10_000) as u64).min(self.cfg.rake.cap)
        };
        out.total_rake = rake;
        for pot in &mut out.pots {
            // House policy: collect capped rake from main pot first, then side pots.
            pot.rake = rake.min(pot.gross);
            rake -= pot.rake;
            let net = pot.gross-pot.rake;
            let n = Chips::from(pot.winners.count_ones());
            let share = net/n;
            let mut odd = net%n;
            // Odd chips go clockwise from the first winner left of the button.
            for d in 1..=self.n {
                let i = (self.button+d)%self.n;
                if pot.winners & (1<<i) != 0 {
                    out.payouts[i] += share;
                    if odd > 0 { out.payouts[i] += 1; odd -= 1; }
                }
            }
        }
        for i in 0..self.n {
            self.p[i].stack += out.payouts[i]+out.refunds[i];
            self.p[i].total=0;
            self.p[i].round=0;
            out.final_stacks[i]=self.p[i].stack;
        }
        self.street=Street::Complete;
        self.actor=None;
        self.bet=0;
        self.outcome=Some(out);
        debug_assert!(self.check_invariants());
    }
    /// Fast diagnostic; all normal state transitions preserve chip conservation.
    pub fn check_invariants(&self) -> bool {
        let accounted: u128 = self.p.iter().map(|p| u128::from(p.stack)+u128::from(p.total)).sum::<u128>()
            + self.outcome.as_ref().map_or(0, |o| u128::from(o.total_rake));
        if accounted != u128::from(self.initial_total) { return false; }
        if self.p.iter().any(|p| p.round>p.total || (p.live && !p.dealt)) { return false; }
        if self.is_complete() { return self.actor.is_none() && self.street==Street::Complete; }
        self.actor.is_some_and(|i| i<self.n && self.needs_action(i))
    }
    /// Next physical button marker. It may be empty under the dead-button rule.
    pub fn next_button(&self, stacks:&[Chips])->Result<usize,Error> {
        Ok(self.next_positions(stacks)?[0])
    }
    fn next_positions(&self, stacks:&[Chips])->Result<[usize;3],Error> {
        if !self.is_complete() {return Err(Error::HandInProgress);}
        if stacks.len()!=self.n {return Err(Error::SeatCount);}
        let count=stacks.iter().filter(|&&s|s>0).count();
        if count<2 {return Err(Error::TooFewPlayers);}
        let next=|after| (1..=self.n).map(|d|(after+d)%self.n).find(|&i| stacks[i]>0).unwrap();
        let bb=next(self.bb);
        if count==2 {let button=next(bb); return Ok([button,button,bb]);}
        let sb=self.bb;
        let button=(1..self.n).map(|d|(sb+self.n-d)%self.n)
            .find(|&i| i!=bb && (stacks[i]>0 || i==self.sb)).unwrap();
        Ok([button,sb,bb])
    }
    pub fn next_hand_with_stacks(&self, stacks:&[Chips], rng:&mut SimRng)->Result<Self,Error> {
        let positions=self.next_positions(stacks)?;
        Self::validate(self.cfg,stacks,positions[2])?;
        Self::start(self.cfg,stacks,positions,Deck::shuffled(rng))
    }
    pub fn next_hand(&self, rng:&mut SimRng)->Result<Self,Error> {
        let out=self.outcome().ok_or(Error::HandInProgress)?;
        self.next_hand_with_stacks(&out.final_stacks[..self.n],rng)
    }
}
