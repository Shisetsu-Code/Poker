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
- Call next_hand to rotate the button and carry forward stacks; or use Hand::next_hand_with_stacks for rebuys and seat changes. The big blind advances to the next funded seat. With three or more players the small blind or button may be dead. Heads-up the button posts the small blind.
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
win/tie/loss counts, fractional equity and standard error. The default decision policy replays accepted actions on sampled deals, weights opponent hands by the likelihood of observed action classes, and plays each candidate through settlement using the engine. The continuation policy can fold, call and raise on later streets. It uses heuristic probabilities and a half-pot continuation raise. It models the observed action class; exact historical sizing affects the pot and price but has no separate sizing likelihood. Raw showdown equity is reported separately against uniform unknown hands. The previous all-call benchmark is available as `decide_checkdown`. Finite sampling and opponent-model mismatch affect decision quality.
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

## Neural policy and local training

The CPU-only neural network is a trainable 232 → 64 → 32 multilayer perceptron
with six masked action logits and a scalar value head (17,223 parameters).
It receives only the player's information set (private cards, public cards,
position, street, stacks, pot, legal actions and rake). The action abstraction
is fold, check/call, minimum raise, half-pot raise, pot raise and maximum
raise; duplicates are masked. It does not call Monte Carlo during inference.
No GPU, external library or unsafe code is required.

The actor-critic trainer uses the realized terminal net result of each hand
(normalized by starting stack), a learned value baseline, entropy regularization,
gradient clipping and Adam. A fixed-weight policy generates each minibatch
of complete hands. The arena resets stacks to 100 BB and rotates the button
with one configurable neural seat and the remaining 1–5 seats using
Monte Carlo. Training samples actions, evaluation is frozen and greedy.
Different seed domains are used for training, held-out paired evaluation,
and separate evaluation. This is a research baseline, not GTO; it has no
full action history, opponent-range modeling or arbitrary continuous bet size.

Train and save an inference checkpoint:

```sh
cargo run --locked --release --example neural_arena -- train 6 20000 64 5000 model.pknn
```

Arguments: mode, players, hands, opponent trials/decision, held-out hands
(0 disables), checkpoint file, optional rake basis points (default 0, capped
at 5 BB with no-flop-no-drop), seed (default 123), neural seat (default 0).
The command reports training performance, held-out performance of the initial
and trained networks on the same deals, and the paired improvement with an
approximate 95% confidence interval. Checkpoints store weights only; no
optimizer state. Run independent frozen evaluation:

```sh
cargo run --locked --release --example neural_arena -- eval 6 10000 128 0 model.pknn 500 777 0
```

Use `neural::Frame::from_observation`, `Network::from_bytes` and
`Network::choose` to control a simulation's External seat directly. Use
`arena::Arena` and `arena::train` for custom training runs. An evaluation
against this simplified MC opponent does not establish performance against
humans or other policies, and no positive win rate is guaranteed.

### Warm start and checkpoint selection

Randomly initialized policies can learn a nearly always-fold strategy, because
random raises are strongly punished by these opponents. By default, half
the requested training hands use Monte Carlo teacher demonstrations and
cross-entropy loss, with legal raise quantization. The rest use on-policy
actor-critic fine tuning at a lower learning rate. The optional final CLI
argument after the neural seat sets the number of imitation hands (0 restores
pure RL). The training hand count includes both phases. A separate validation
stream chooses the imitation or fine-tuned checkpoint, followed by an
independent held-out evaluation. Action counts are reported to identify policy
collapse. Teacher demonstration returns are **not** neural network returns.

The neural input includes canonical private and board rank-by-suit planes. Version 2 loads version 1 checkpoints with zero weights for the new inputs. Train further or start fresh to learn blocker effects.

## Local OpenCL training

On Windows with an OpenCL GPU driver, Rust, Python, NumPy and PyOpenCL installed,
run from the repository directory:

```powershell
python gpu/train.py runs/rx6800xt --gpu gfx1030
python gpu/train.py runs/rx6800xt --gpu gfx1030 --resume --target-hands 100000
```

Rust simulates six-seat tables using four independent workers and 24 Monte Carlo
trials per decision by default. OpenCL computes the network forward pass and
actor/critic gradients in batches. The CPU applies gradient clipping and Adam.
The first nonempty batch of each phase is checked against the Rust gradients.
The initial schedule is 3,072 teacher hands followed by 3,072 actor-critic
hands. Extending the cumulative target adds RL hands and keeps Adam state.
The default game uses 100 BB stacks and zero rake.
Each completed batch saves training.npz for resumption and model.pknn for Rust
inference. teacher.pknn holds the imitation checkpoint. Resume with the original
training options and seed. If interrupted, repeat the resume command. The
trainer builds the local Rust executable with Cargo offline. Network access
is unnecessary once the driver and Python dependencies are installed.

### OpenCL Monte Carlo continuations

Add `--mc gpu` to the local trainer to batch independent tables and run one
OpenCL work item per sampled deal. The device replays public betting history,
weights opponent ranges, plays the passive and raise branches to settlement,
and scores seven-card hands and side pots. Rust drives the actual table and
validates every selected action. This backend is specific to the trainer's
2–6 funded seats, 100 BB stacks, 1/2 blinds and zero rake. It requires OpenCL
double precision. The default CPU backend remains available with `--mc cpu`.

```powershell
python gpu/train.py runs/rx6800xt --gpu gfx1030 --mc gpu --resume --target-hands 100000
```

The first batch of each phase checks both candidate EVs against Rust for every
Monte Carlo decision using identical independent trial seeds. Validation time
is included in the first batch log. Resume preserves weights and Adam state;
the backend can be switched, while the trial count stays fixed for an existing
run. The GPU table scheduler uses its own deal order and independent trial
streams, so switching backends can change the training trajectory.

## Finite bankroll sessions

Run a frozen network against Monte Carlo with a separate wallet per seat:

```sh
cargo run --release --offline --example wallet_session -- model.pknn 500,500,500,500,500,500 1000 20 wallets.csv 100 24 1001 0
```

The positional arguments specify the checkpoint, initial capital per seat in BB,
hand limit per session, independent sessions, new CSV path, maximum entry in BB,
MC trials per decision, seed and rake in basis points. Seat 0 is the network.
Each new session is a separately funded replicate. Each hand escrows the lesser
of the seat's remaining capital and its fixed entry cap. Uncommitted reserves
carry forward and all table chips are settled back into the wallets. Zero
balances leave play. The session ends when the hero goes broke, all opponents
go broke or the horizon is reached. The CLI counts all sessions and computes
BB/100 from net chips and actual hands played. The CSV records all six or fewer
balances at each hand boundary, cash-game rake, drawdown and termination reason.
BB equals two integer chips in the CLI. The file must be new.

In Rust, use `Arena::with_wallets(config, seed, initial_chips)` with
`play`, `play_teacher`, `arena::train`, `arena::imitate` or `arena::evaluate`.
Read `balances()` after each hand. Rewards use the fixed nominal buy-in as
their denominator even with a short opening stack. The fixed-stack GPU
trainer uses independent hands and is a separate experimental mode.

### Optional review of expensive calls

For frozen greedy inference, call
`primary.action_with_call_review(&reviewer, game_config, &observation, seat, 20)?`.
The threshold is the incremental call cost in big blinds, capped by the stack.
The primary network makes the decision; a qualifying call becomes a fold only
when the reviewer chooses fold from the same observation. Checks, folds and
raises pass through. Use a separately validated reviewer checkpoint and
measure bankroll risk and pot-size contributions for the intended opponent pool.
