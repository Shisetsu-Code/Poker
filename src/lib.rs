#![forbid(unsafe_code)]
//! Local, deterministic No-Limit Texas Hold'em for 2–6 seats.
//! Trusted callers own the hand, route private observations and supply decks.
mod cards;
mod engine;
mod rollout;
pub mod monte_carlo;
pub mod simulation;
pub mod neural;
pub mod arena;
pub use cards::{evaluate, Card, Deck, HandRank, SimRng};
pub use engine::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    SeatCount, Seat, Button, Blinds, Rake, ChipOverflow,
    TooFewPlayers, DuplicateCard, CardCount, DeckUsed,
    NotTurn, StaleRevision, HandComplete, HandInProgress, IllegalAction,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
