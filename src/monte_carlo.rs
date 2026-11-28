//! Independent, information-set Monte Carlo policy for virtual-chip simulation.
//! The default policy samples hidden deals, conditions on public actions and plays continuations.
//! The explicit checkdown policy retains the original all-call benchmark.
pub use crate::rollout::{decide, decide_parallel};
use crate::{cards::{rank, EMPTY}, Action, Card, Chips, Config, HandRank, Observation, SimRng, Street, MAX_SEATS};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolicyError {
    InvalidTrials,
    InvalidSizing,
    InvalidObservation,
    InvalidCards,
    InvalidOpponents,
}
impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for PolicyError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MonteCarloConfig {
    /// Independent runouts per decision, 1..=1,000,000.
    pub trials: u32,
    /// Candidate raise increment as fraction of pot after calling, in basis
    /// points. Zero disables voluntary raises. Clamped to the legal interval.
    pub raise_pot_bps: u16,
    /// Required incremental projected EV gain as a fraction of the extra
    /// chips risked when raising rather than checking/calling.
    pub min_raise_gain_bps: u16,
}
impl Default for MonteCarloConfig {
    fn default() -> Self {
        Self { trials: 256, raise_pot_bps: 7500, min_raise_gain_bps: 500 }
    }
}
impl MonteCarloConfig {
    pub fn validate(self) -> Result<(), PolicyError> {
        validate_trials(self.trials)?;
        if self.raise_pot_bps > 20_000 || self.min_raise_gain_bps > 10_000 {
            return Err(PolicyError::InvalidSizing);
        }
        Ok(())
    }
}
fn validate_trials(trials: u32) -> Result<(), PolicyError> {
    if !(1..=1_000_000).contains(&trials) { return Err(PolicyError::InvalidTrials); }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Equity {
    pub trials: u32,
    pub outright_wins: u32,
    pub ties: u32,
    pub losses: u32,
    /// Expected fractional share of a single pot versus all live opponents.
    pub share: f64,
    /// Estimated standard error; the conservative bound 0.5 is returned for a single trial.
    pub standard_error: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    pub action: Action,
    pub equity: Equity,
    /// Incremental expected chips of check/call vs folding now (sunk chips
    /// excluded), under the selected continuation model.
    pub check_call_ev: f64,
    pub call_cost: Chips,
    pub raise_to: Option<Chips>,
    pub raise_ev: Option<f64>,
}

struct Sampler {
    pool: [Card; 52],
    len: usize,
    hole: [Card;2],
    board: [Card;5],
    board_len: usize,
    hero: usize,
    live: u8,
}
impl Sampler {
    fn new(hole: [Card;2], board: &[Card], hero: usize, live: u8) -> Result<Self,PolicyError> {
        if !matches!(board.len(),0|3|4|5) { return Err(PolicyError::InvalidCards); }
        if hero>=MAX_SEATS || live & (1<<hero)==0 || !(2..=6).contains(&live.count_ones()) || live>>MAX_SEATS!=0 {
            return Err(PolicyError::InvalidOpponents);
        }
        let mut seen=0u64;
        for c in hole.iter().chain(board) {
            let bit=1u64<<c.id();
            if seen&bit!=0 { return Err(PolicyError::InvalidCards); }
            seen|=bit;
        }
        let mut pool=[EMPTY;52];
        let mut len=0;
        for i in 0..52 {
            if seen & (1u64<<i)==0 {
                pool[len]=Card::new(i).expect("valid card id");
                len+=1;
            }
        }
        let mut shared=[EMPTY;5];
        shared[..board.len()].copy_from_slice(board);
        Ok(Self {pool,len,hole,board:shared,board_len:board.len(),hero,live})
    }
    fn sample(&mut self, rng: &mut SimRng) -> [Option<HandRank>;MAX_SEATS] {
        let missing=5-self.board_len;
        let needed=missing+2*(self.live.count_ones() as usize-1);
        // The remaining permutation can be reused: a fresh partial shuffle
        // is uniform conditional on any previous ordering.
        for i in 0..needed {
            let j=i+rng.below((self.len-i) as u64).expect("positive bound") as usize;
            self.pool.swap(i,j);
        }
        let mut seven=[EMPTY;7];
        seven[2..2+self.board_len].copy_from_slice(&self.board[..self.board_len]);
        seven[2+self.board_len..].copy_from_slice(&self.pool[..missing]);
        seven[..2].copy_from_slice(&self.hole);
        let mut ranks=[None;MAX_SEATS];
        ranks[self.hero]=Some(rank(&seven));
        let mut cursor=missing;
        for (i,r) in ranks.iter_mut().enumerate() {
            if i==self.hero || self.live&(1<<i)==0 { continue; }
            seven[..2].copy_from_slice(&self.pool[cursor..cursor+2]);
            cursor+=2;
            *r=Some(rank(&seven));
        }
        ranks
    }
}
fn winner_mask(ranks: &[Option<HandRank>;MAX_SEATS], eligible: u8) -> u8 {
    let mut best=None;
    let mut winners=0;
    for (i,&r) in ranks.iter().enumerate() {
        let bit=1<<i;
        if eligible&bit==0 { continue; }
        if r>best { best=r; winners=bit; }
        else if r==best { winners|=bit; }
    }
    winners
}

#[derive(Default)]
struct Accumulator { wins:u32, ties:u32, losses:u32, sum:f64, squares:f64 }
impl Accumulator {
    fn add(&mut self, winners:u8, hero:usize) {
        let share=if winners&(1<<hero)==0 {
            self.losses+=1;
            0.0
        } else {
            let count=winners.count_ones();
            if count==1 { self.wins+=1; } else { self.ties+=1; }
            1.0/f64::from(count)
        };
        self.sum+=share;
        self.squares+=share*share;
    }
    fn finish(self, trials:u32) -> Equity {
        let n=f64::from(trials);
        let mean=self.sum/n;
        let standard_error=if trials>1 {
            ((self.squares-self.sum*self.sum/n).max(0.0)/(n-1.0)/n).sqrt()
        } else { 0.5 };
        Equity { trials, outright_wins:self.wins,ties:self.ties,losses:self.losses,share:mean,standard_error }
    }
}

/// Standalone equity estimator. Only the hero's cards, public board and number
/// of live opponents are accepted; never pass hidden information.
pub fn estimate_equity(hole:[Card;2], board:&[Card], opponents:usize, trials:u32, rng:&mut SimRng) -> Result<Equity,PolicyError> {
    validate_trials(trials)?;
    if !(1..=5).contains(&opponents) { return Err(PolicyError::InvalidOpponents); }
    let live=(1u8<<(opponents+1))-1;
    let mut sampler=Sampler::new(hole,board,0,live)?;
    let mut stats=Accumulator::default();
    for _ in 0..trials {
        stats.add(winner_mask(&sampler.sample(rng),live),0);
    }
    Ok(stats.finish(trials))
}

#[derive(Clone, Copy, Default)]
struct Layer { amount:Chips, eligible:u8 }
struct Projection {
    layers:[Layer;MAX_SEATS],
    n:usize,
    hero_refund:Chips,
    cost:Chips,
    button:usize,
    seats:usize,
    hero:usize,
}
impl Projection {
    // Compute the same distinct pot levels, rake and odd-chip rules as the
    // authoritative engine. All future betting after this wager is omitted.
    fn new(obs:&Observation, seat:usize, live:u8, cfg:Config, target:Chips, hero_cost:Chips) -> Result<Self,PolicyError> {
        let state=&obs.public;
        let mut totals=[0;MAX_SEATS];
        for (i,slot) in totals.iter_mut().enumerate().take(state.seat_count) {
            let p=state.seats[i];
            let added=if i==seat { hero_cost } else if live&(1<<i)!=0 {
                p.stack.min(target.saturating_sub(p.street_committed))
            } else {0};
            *slot=p.committed.checked_add(added).ok_or(PolicyError::InvalidObservation)?;
        }
        let mut levels=totals;
        levels.sort_unstable();
        let mut out=Self {layers:[Layer::default();MAX_SEATS],n:0,hero_refund:0,cost:hero_cost,button:state.button,seats:state.seat_count,hero:seat};
        let mut prev=0;
        for level in levels {
            if level==prev {continue;}
            let mut contributors=0u8;
            for (i,&total) in totals.iter().enumerate().take(state.seat_count) {
                if total>=level {contributors|=1<<i;}
            }
            let count=contributors.count_ones();
            let amount=(level-prev).checked_mul(u64::from(count)).ok_or(PolicyError::InvalidObservation)?;
            prev=level;
            if count==1 {
                if contributors&(1<<seat)!=0 {out.hero_refund+=amount;}
                continue;
            }
            let eligible=contributors&live;
            if eligible==0 {return Err(PolicyError::InvalidObservation);}
            if out.n>0 && out.layers[out.n-1].eligible==eligible {
                out.layers[out.n-1].amount+=amount;
            } else {
                out.layers[out.n]=Layer {amount,eligible};
                out.n+=1;
            }
        }
        let gross:Chips=out.layers[..out.n].iter().map(|l|l.amount).sum();
        // All projected outcomes are showdowns, therefore a flop is dealt.
        let mut rake=((u128::from(gross)*u128::from(cfg.rake.basis_points)/10_000) as u64).min(cfg.rake.cap);
        for layer in &mut out.layers[..out.n] {
            let fee=rake.min(layer.amount);
            layer.amount-=fee;
            rake-=fee;
        }
        Ok(out)
    }
    fn payout(&self,ranks:&[Option<HandRank>;MAX_SEATS]) -> Chips {
        let mut result=self.hero_refund;
        let hero_bit=1<<self.hero;
        for layer in &self.layers[..self.n] {
            if layer.eligible&hero_bit==0 {continue;}
            let winners=winner_mask(ranks,layer.eligible);
            if winners&hero_bit==0 {continue;}
            let count=u64::from(winners.count_ones());
            result+=layer.amount/count;
            let odd=layer.amount%count;
            if odd==0 {continue;}
            let mut before=0;
            for d in 1..=self.seats {
                let i=(self.button+d)%self.seats;
                if i==self.hero {break;}
                if winners&(1<<i)!=0 {before+=1;}
            }
            if before<odd {result+=1;}
        }
        result
    }
}

/// Pure information-set policy: takes only a seat observation and a separate
/// policy RNG. Reports its model assumptions rather than pretending to be GTO.
pub fn decide_checkdown(settings:MonteCarloConfig, cfg:Config, obs:&Observation, seat:usize, rng:&mut SimRng) -> Result<Decision,PolicyError> {
    settings.validate()?;
    let state=&obs.public;
    if !(2..=MAX_SEATS).contains(&state.seat_count) || seat>=state.seat_count
        || state.button>=state.seat_count || state.actor!=Some(seat)
        || cfg.small_blind==0 || cfg.small_blind>=cfg.big_blind || cfg.rake.basis_points>10_000 {
        return Err(PolicyError::InvalidObservation);
    }
    let l=obs.legal.ok_or(PolicyError::InvalidObservation)?;
    let hero=state.seats[seat];
    let hole=obs.hole.ok_or(PolicyError::InvalidObservation)?;
    let mut live=0u8;
    let mut total=0u128;
    let mut pot=0u128;
    for (i,p) in state.seats[..state.seat_count].iter().enumerate() {
        if p.street_committed>p.committed || (!p.in_hand && (p.folded || p.committed!=0)) {
            return Err(PolicyError::InvalidObservation);
        }
        total+=u128::from(p.stack)+u128::from(p.committed);
        pot+=u128::from(p.committed);
        if p.in_hand && !p.folded {live|=1<<i;}
    }
    let call=l.call.unwrap_or(0);
    if total>u128::from(u64::MAX) || pot!=u128::from(state.pot) || live&(1<<seat)==0
        || hero.stack==0 || call>hero.stack || l.check==l.call.is_some()
        || l.call.is_some_and(|c|c==0) || l.fold!=l.call.is_some() {
        return Err(PolicyError::InvalidObservation);
    }
    let board_len=match state.street {Street::Preflop=>0,Street::Flop=>3,Street::Turn=>4,Street::River=>5,Street::Complete=>return Err(PolicyError::InvalidObservation)};
    let mut board=[EMPTY;5];
    for (i,c) in state.board.iter().enumerate() {
        match (i<board_len,c) {
            (true,Some(card))=>board[i] = *card,
            (false,None)=>{},
            _=>return Err(PolicyError::InvalidObservation),
        }
    }
    let baseline=Projection::new(obs,seat,live,cfg,state.current_bet,call)?;
    let raise=if let Some(r)=l.raise {
        let max=hero.street_committed+hero.stack;
        if r.min_to>r.max_to || r.max_to>max || r.min_to<=state.current_bet
            || r.min_to<=hero.street_committed+call {
            return Err(PolicyError::InvalidObservation);
        }
        if settings.raise_pot_bps==0 {None} else {
            let increment=(u128::from(state.pot.saturating_add(call))*u128::from(settings.raise_pot_bps)/10_000).min(u128::from(u64::MAX)) as u64;
            let target=state.current_bet.saturating_add(increment).clamp(r.min_to,r.max_to);
            Some((target,Projection::new(obs,seat,live,cfg,target,target-hero.street_committed)?))
        }
    } else {None};
    let mut sampler=Sampler::new(hole,&board[..board_len],seat,live)?;
    let mut acc=Accumulator::default();
    let mut base_payout=0u128;
    let mut raise_payout=0u128;
    for _ in 0..settings.trials {
        let ranks=sampler.sample(rng);
        acc.add(winner_mask(&ranks,live),seat);
        base_payout+=u128::from(baseline.payout(&ranks));
        if let Some((_,ref projection))=raise {raise_payout+=u128::from(projection.payout(&ranks));}
    }
    let n=f64::from(settings.trials);
    let base_ev=base_payout as f64/n-baseline.cost as f64;
    let raise_ev=raise.as_ref().map(|(_,p)|raise_payout as f64/n-p.cost as f64);
    let mut action=if l.check {Action::Check} else if base_ev>=0.0 {Action::Call} else {Action::Fold};
    if let (Some((target,ref projection)),Some(ev))=(raise.as_ref(),raise_ev) {
        let extra=(projection.cost-call) as f64;
        let threshold=extra*f64::from(settings.min_raise_gain_bps)/10_000.0;
        if ev>base_ev.max(0.0)+threshold {action=Action::RaiseTo(*target);}
    }
    Ok(Decision {action,equity:acc.finish(settings.trials),check_call_ev:base_ev,call_cost:call,
        raise_to:raise.as_ref().map(|(target,_)|*target),raise_ev})
}
