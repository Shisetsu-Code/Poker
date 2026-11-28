//! Importance-sampled continuations using the same betting and settlement code as live hands.
use crate::{
    cards::rank,
    monte_carlo::{Decision, Equity, MonteCarloConfig, PolicyError},
    Action, Card, Config, Deck, Hand, LegalActions, Observation, SimRng, MAX_SEATS,
};

const INVALID: PolicyError = PolicyError::InvalidObservation;

struct Deal {
    positions: [usize; 3],
    stacks: Vec<u64>,
    fixed: Vec<(usize, Card)>,
    hero: usize,
    hole_slots: [usize; MAX_SEATS],
    board_slots: [usize; 5],
    dealt: usize,
}
impl Deal {
    fn new(obs: &Observation, hero: usize) -> Result<Self, PolicyError> {
        let s = &obs.public;
        let n = s.seat_count;
        if !(2..=MAX_SEATS).contains(&n)
            || hero >= n
            || s.button >= n
            || s.big_blind >= n
            || s.small_blind >= n
            || s.actor != Some(hero)
            || obs.history.len() as u64 != s.revision
        {
            return Err(INVALID);
        }
        let mut stacks = Vec::with_capacity(n);
        for p in &s.seats[..n] {
            stacks.push(p.stack.checked_add(p.committed).ok_or(INVALID)?);
        }
        let mut slots = [0; MAX_SEATS];
        let mut dealt = 0;
        for d in 1..=n {
            let i = (s.button + d) % n;
            if stacks[i] > 0 {
                slots[i] = dealt;
                dealt += 1;
            }
        }
        if dealt < 2 || stacks[hero] == 0 {
            return Err(INVALID);
        }
        let hole = obs.hole.ok_or(INVALID)?;
        let mut fixed = vec![(slots[hero], hole[0]), (slots[hero] + dealt, hole[1])];
        let board_slots = [1, 2, 3, 5, 7].map(|offset| 2 * dealt + offset);
        for (i, &card) in s.board.iter().enumerate() {
            if let Some(c) = card {
                fixed.push((board_slots[i], c));
            }
        }
        let mut seen = 0u64;
        for &(_, c) in &fixed {
            let bit = 1 << c.id();
            if seen & bit != 0 {
                return Err(INVALID);
            }
            seen |= bit;
        }
        Ok(Self {
            positions: [s.button, s.small_blind, s.big_blind],
            stacks,
            fixed,
            hero,
            hole_slots: slots,
            board_slots,
            dealt,
        })
    }
    fn draw(&self, rng: &mut SimRng) -> [Card; 52] {
        let mut deck = Deck::shuffled(rng);
        let mut cards = std::array::from_fn(|_| deck.draw());
        for &(slot, c) in &self.fixed {
            let index = cards.iter().position(|&x| x == c).unwrap();
            cards.swap(slot, index);
        }
        cards
    }
    fn share(&self, cards: &[Card; 52], obs: &Observation) -> (bool, u32) {
        let board = self.board_slots.map(|i| cards[i]);
        let hand_rank = |seat: usize| {
            let i = self.hole_slots[seat];
            rank(&[
                cards[i],
                cards[i + self.dealt],
                board[0],
                board[1],
                board[2],
                board[3],
                board[4],
            ])
        };
        let hero = hand_rank(self.hero);
        let mut ties = 1;
        for (i, s) in obs.public.seats[..self.stacks.len()].iter().enumerate() {
            if i == self.hero || !s.in_hand || s.folded {
                continue;
            }
            match hand_rank(i).cmp(&hero) {
                std::cmp::Ordering::Greater => return (false, 0),
                std::cmp::Ordering::Equal => ties += 1,
                _ => {}
            }
        }
        (true, ties)
    }
}

// Smooth, explicitly heuristic response model. Its only inputs are the acting player's
// cards and public information at this decision. Every legal action class has support.
struct Response {
    actions: [Action; 3],
    weights: [f64; 3],
}
impl Response {
    fn new(obs: &Observation, l: LegalActions) -> Result<Self, PolicyError> {
        let hole = obs.hole.ok_or(INVALID)?;
        let hi = hole[0].rank().max(hole[1].rank());
        let lo = hole[0].rank().min(hole[1].rank());
        let high = (f64::from(hi + lo) - 4.0) / 24.0;
        let mut strength = 0.12
            + 0.52 * high
            + if hi == lo { 0.32 } else { 0.0 }
            + if hole[0].suit() == hole[1].suit() {
                0.06
            } else {
                0.0
            };
        let mut cards = [hole[0]; 7];
        cards[1] = hole[1];
        let mut count = 2;
        for c in obs.public.board.iter().flatten() {
            cards[count] = *c;
            count += 1;
        }
        if count >= 5 {
            let category = rank(&cards[..count]).category();
            let board_pair = obs
                .public
                .board
                .iter()
                .flatten()
                .any(|c| hole.iter().any(|h| h.rank() == c.rank()));
            strength = (0.18
                + 0.2 * high
                + 0.14 * f64::from(category)
                + if board_pair { 0.16 } else { 0.0 })
            .min(0.97);
        }
        let call = l.call.unwrap_or(0);
        let pot = obs.public.pot.saturating_add(call);
        let price = call as f64 / (pot as f64).max(1.0);
        let fold = if l.fold {
            (0.52 + 0.9 * price - 0.74 * strength).clamp(0.025, 0.94)
        } else {
            0.0
        };
        let raise = if l.raise.is_some() {
            (1.0 - fold) * (0.03 + 0.42 * strength.powi(3))
        } else {
            0.0
        };
        let raise_to = l.raise.map(|r| {
            obs.public
                .current_bet
                .saturating_add(pot / 2)
                .clamp(r.min_to, r.max_to)
        });
        Ok(Self {
            actions: [
                Action::Fold,
                if l.check { Action::Check } else { Action::Call },
                Action::RaiseTo(raise_to.unwrap_or(0)),
            ],
            weights: [fold, 1.0 - fold - raise, raise],
        })
    }
    fn likelihood(&self, a: Action, l: LegalActions) -> f64 {
        let class = match a {
            Action::Fold => 0,
            Action::Check | Action::Call => 1,
            Action::RaiseTo(_) => 2,
            Action::AllIn => {
                if l.raise.is_some() {
                    2
                } else {
                    1
                }
            }
        };
        self.weights[class]
    }
    fn sample(&self, rng: &mut SimRng) -> Action {
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        if u < self.weights[0] {
            self.actions[0]
        } else if self.weights[2] > 0.0 && u >= 1.0 - self.weights[2] {
            self.actions[2]
        } else {
            self.actions[1]
        }
    }
}
fn finish(
    mut h: Hand,
    hero: usize,
    action: Action,
    start: u64,
    seed: u64,
) -> Result<f64, PolicyError> {
    h.act(hero, action).map_err(|_| INVALID)?;
    let mut rng = SimRng::new(seed);
    while let Some(i) = h.actor() {
        let obs = h.observe(i).map_err(|_| INVALID)?;
        let a = Response::new(&obs, obs.legal.ok_or(INVALID)?)?.sample(&mut rng);
        h.act(i, a).map_err(|_| INVALID)?;
    }
    Ok((i128::from(h.outcome().ok_or(INVALID)?.final_stacks[hero]) - i128::from(start)) as f64)
}
/// Estimate net chip returns under a public-action-conditioned response model.
/// The separate raw showdown equity field remains a uniform-range diagnostic.
pub fn decide(
    settings: MonteCarloConfig,
    cfg: Config,
    obs: &Observation,
    hero: usize,
    rng: &mut SimRng,
) -> Result<Decision, PolicyError> {
    decide_impl(settings, cfg, obs, hero, rng, false)
}
/// Rust reference for accelerator batches, with an independent RNG stream per trial.
pub fn decide_parallel(
    settings: MonteCarloConfig,
    cfg: Config,
    obs: &Observation,
    hero: usize,
    rng: &mut SimRng,
) -> Result<Decision, PolicyError> {
    decide_impl(settings, cfg, obs, hero, rng, true)
}
fn decide_impl(
    settings: MonteCarloConfig,
    cfg: Config,
    obs: &Observation,
    hero: usize,
    rng: &mut SimRng,
    independent: bool,
) -> Result<Decision, PolicyError> {
    settings.validate()?;
    let deal = Deal::new(obs, hero)?;
    let l = obs.legal.ok_or(INVALID)?;
    let call = l.call.unwrap_or(0);
    let s = &obs.public;
    let raise = l
        .raise
        .filter(|_| settings.raise_pot_bps > 0)
        .map(|r| {
            if r.min_to > r.max_to {
                return Err(INVALID);
            }
            let increment = (u128::from(s.pot.saturating_add(call))
                * u128::from(settings.raise_pot_bps)
                / 10000)
                .min(u128::from(u64::MAX)) as u64;
            Ok(s.current_bet
                .saturating_add(increment)
                .clamp(r.min_to, r.max_to))
        })
        .transpose()?;
    let mut largest = f64::NEG_INFINITY;
    let (mut weight, mut base, mut raised) = (0.0, 0.0, 0.0);
    let (mut wins, mut ties, mut mean, mut m2) = (0, 0, 0.0, 0.0);
    for k in 1..=settings.trials {
        let mut trial_rng;
        let rng = if independent {
            trial_rng = SimRng::new(rng.next_u64());
            &mut trial_rng
        } else {
            &mut *rng
        };
        let cards = deal.draw(rng);
        let mut h = Hand::start(
            cfg,
            &deal.stacks,
            deal.positions,
            Deck::from_order(cards).map_err(|_| INVALID)?,
        )
        .map_err(|_| INVALID)?;
        let mut log_weight = 0.0;
        for &action in &obs.history {
            let seat = h.actor().ok_or(INVALID)?;
            if seat != hero {
                let prior = h.observe(seat).map_err(|_| INVALID)?;
                let legal = prior.legal.ok_or(INVALID)?;
                log_weight += Response::new(&prior, legal)?.likelihood(action, legal).ln();
            }
            h.act(seat, action).map_err(|_| INVALID)?;
        }
        if k == 1 && h.observe(hero).map_err(|_| INVALID)? != *obs {
            return Err(INVALID);
        }
        let (won, split) = deal.share(&cards, obs);
        let share = if won {
            if split == 1 {
                wins += 1;
            } else {
                ties += 1;
            }
            1.0 / f64::from(split)
        } else {
            0.0
        };
        let d = share - mean;
        mean += d / f64::from(k);
        m2 += d * (share - mean);
        if log_weight > largest {
            let scale = (largest - log_weight).exp();
            weight *= scale;
            largest = log_weight;
        }
        let w = (log_weight - largest).exp();
        weight += w;
        let fraction = w / weight;
        let seed = rng.next_u64();
        let start = s.seats[hero].stack;
        if let Some(to) = raise {
            let net = finish(h.fork_for_rollout(), hero, Action::RaiseTo(to), start, seed)?;
            raised += fraction * (net - raised);
        }
        let net = finish(
            h,
            hero,
            if l.check { Action::Check } else { Action::Call },
            start,
            seed,
        )?;
        base += fraction * (net - base);
    }
    let raise_ev = raise.map(|_| raised);
    let mut action = if l.check {
        Action::Check
    } else if base >= 0.0 {
        Action::Call
    } else {
        Action::Fold
    };
    if let (Some(to), Some(ev)) = (raise, raise_ev) {
        let extra = to - s.seats[hero].street_committed - call;
        if ev > base.max(0.0) + extra as f64 * f64::from(settings.min_raise_gain_bps) / 10000.0 {
            action = Action::RaiseTo(to);
        }
    }
    let n = f64::from(settings.trials);
    Ok(Decision {
        action,
        check_call_ev: base,
        call_cost: call,
        raise_to: raise,
        raise_ev,
        equity: Equity {
            trials: settings.trials,
            outright_wins: wins,
            ties,
            losses: settings.trials - wins - ties,
            share: mean,
            standard_error: if n > 1.0 {
                (m2.max(0.0) / (n * (n - 1.0))).sqrt()
            } else {
                0.5
            },
        },
    })
}
