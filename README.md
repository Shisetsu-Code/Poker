# Poker — local No-Limit Texas Hold'em

An embeddable Rust library for a trusted simulation host, using integer virtual chips. No HTTP, database, network, payments, external packages, global state or unsafe code. Supports 2–6 seats; zero-stack seats are inactive.

## Integration

```toml
[dependencies]
poker = { git = "https://github.com/Shisetsu-Code/Poker", branch = "main" }
```

```rust
use poker::{Action, Config, Hand, SimRng};

let mut rng = SimRng::new(42);
let mut hand = Hand::new(Config::new(1, 2), &[200, 200, 200], 0, &mut rng)?;
while let Some(seat) = hand.actor() {
    let observation = hand.observe(seat)?;
    let legal = observation.legal.unwrap();
    // Plug your policy/solver in here, using only this seat's observation.
    let action = if legal.check { Action::Check } else { Action::Call };
    hand.act_at(seat, observation.public.revision, action)?;
}
let outcome = hand.outcome().unwrap();
println!("{:?}", outcome.final_stacks);
# Ok::<(), poker::Error>(())
```

The authoritative hand owns the shuffled deck, betting state and settlement. A trusted host must route observations to the appropriate seat; never give an untrusted agent access to Hand, other seats' observations, the seed, or the injected deck. Revision numbers are scoped to one hand; bind them to an external hand ID if inputs can arrive from different hands.

### Rules and decisions

- Standard 52-card deck, two hole cards, burns before flop, turn and river; clockwise dealing.
- Small/big blinds, heads-up button as small blind, preflop big-blind option and postflop position. Short blind is all-in; nominal big blind remains the bring-in while two players with chips can act.
- No-limit table stakes; exact integer amounts. RaiseTo is the **total** street contribution, not the raise increment. Full minimum opening bet/raise, short all-in exceptions, cumulative reopening only when the amount faced reaches the last full raise.
- Fold is offered when facing a bet; otherwise check. Calls are capped by available stack. No betting into a dry side pot; when only one player with chips remains, they can only answer an outstanding actual live wager. Remaining cards run out automatically.
- Pot layers account for folded money, uncalled refunds, independent winners, ties and odd chips clockwise from button's left. Showdown evaluates the best five of seven without enumerating 21 subsets; nonfolded showdown hands are exposed, folded cards stay private.
- Optional rake (basis points, integer cap, no-flop-no-drop). Applied only to matched pots, rounded down once, then deducted main-pot first. Default no rake. Example: Rake { basis_points: 500, cap: 20, no_flop_no_drop: true }.
- Invalid actions do not modify state. Checked initial total and chip conservation. Per-hand deterministic replay from configuration, stacks, button, deck/seed and actions.
- Call next_hand to rotate the button and carry forward stacks; or use next_button with a new stack vector and construct a new hand to model rebuys. Moving-button convention; no dead-button tournament management.
- This is a digital cash-game rules kernel, not a complete casino service. No tournament blind schedule, antes, straddles, run-it-twice, dealer-error adjudication, seat clocks, authentication, financial settlement, persistence or real-money RNG. SplitMix64 is a reproducible simulation PRNG, **not cryptographic**; a trusted host may inject an independently generated validated permutation with Deck::from_order.
- Rule references: [Robert's Rules of Poker](https://www.pagat.com/docs/RobsPkrRules11.pdf) (No-Limit) and [Poker TDA](https://www.pokertda.com/view-poker-tda-rules/) (reopening and odd chips); specific house rules above are explicit.

## Verification

```sh
cargo test --locked --release --all-targets
cargo test --locked --test rules
cargo clippy --locked --all-targets -- -D warnings
cargo run --locked --release --example throughput -- 100000
```

CI runs Linux and Windows. Tests cover all 2,598,960 five-card combinations against known category counts, 50,000 seven-card subset comparisons, 100,000 independent seven-card oracle comparisons (2.1 million five-card comparisons), 1,000,000 randomized complete hands (2–6 seats), and deterministic edge cases. The throughput example measures complete check/call-only hands, not solver compute. Benchmarks are machine-dependent.

No claim of bug-free or production certification is made; use test results, further differential testing and independent audits before relying on the engine.

## Built-in Monte Carlo opponents (local simulation)

Choose the policy of each seat independently: External (your solver or a
human/manual controller), MonteCarlo (configurable trials and raise policy),
CheckCall (passive reference), or RandomLegal (random legal action type and
random legal raise sizing).

```rust
use poker::{Config, Action};
use poker::monte_carlo::MonteCarloConfig;
use poker::simulation::{Simulation, PlayerPolicy, Boundary};

let mc = PlayerPolicy::MonteCarlo(MonteCarloConfig {
    trials: 1024,
    ..MonteCarloConfig::default()
});
let policies = [
    PlayerPolicy::External, mc, mc,
    PlayerPolicy::CheckCall, mc, PlayerPolicy::RandomLegal,
];
let mut sim = Simulation::new(Config::new(1, 2), &[200; 6],
                              0, &policies, 42, 777)?;
loop {
    match sim.run_until_boundary()? {
        Boundary::Complete => break,
        Boundary::ExternalTurn { seat, hand_id, revision } => {
            let observation = sim.observe(seat)?;
            let legal = observation.legal.unwrap();
            // Replace with your solver; pass only this seat's observation.
            let action = if legal.check { Action::Check } else { Action::Call };
            sim.act_external(seat, hand_id, revision, action)?;
        }
    }
}
println!("{:?}", sim.outcome().unwrap().final_stacks);
# Ok::<(), poker::simulation::SimulationError>(())
```

Call `step()` rather than `run_until_boundary()` to receive the internal
action and the Monte Carlo decision report on every step. Use `set_policy`
between hands and `next_hand` or `next_hand_with_stacks` to advance.

The Monte Carlo module samples the unseen deck uniformly without replacement,
using only the current player's hole cards and the public board. It reports
win/tie/loss counts, fractional equity and standard error. Each candidate
check/call/raise is evaluated using capped opponent contributions, main and
side pots, configured rake and odd-chip distribution. The policy assumes
all live opponents match the projected wager (up to their stack) and
does not model fold equity, opponent-specific ranges, future betting or
GTO. It is an interpretable reference agent, not a guarantee of profit.
Policy RNGs are independent from the dealing RNG, so changing trial counts
or policy choices cannot change the next shuffled deck.

Standalone test/benchmark, with 6 seats, Monte Carlo at zero-based
seats 0, 2 and 4, 1000 hands, 256 runouts per decision, other seats random:

```sh
cargo run --locked --release --example mixed_table -- 6 0,2,4 1000 256 random
```

The example resets all stacks to 100 BB before each hand and rotates the
button; it uses virtual chips only and reports observed net BB/100 by seat.
Replace `random` with `checkcall` for a passive baseline. The standalone
equity function is `poker::monte_carlo::estimate_equity`.
