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
