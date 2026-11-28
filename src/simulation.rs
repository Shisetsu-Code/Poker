//! Local mixed-policy table orchestration. Each seat has an independent policy
//! and RNG. External participants are never advanced automatically.
use crate::{monte_carlo::{self, Decision, MonteCarloConfig, PolicyError},Action, Chips, Config, Error, Hand, Observation, Outcome, PublicState, SimRng, MAX_SEATS};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlayerPolicy {
    External,
    CheckCall,
    /// Uniform over legal action types (not uniform over every possible amount).
    RandomLegal,
    MonteCarlo(MonteCarloConfig),
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SimulationError {
    Engine(Error),
    Policy(PolicyError),
    PolicyCount,
    NotExternal,
    StaleHand,
    HandCounterOverflow,
}
impl From<Error> for SimulationError {
    fn from(e:Error)->Self {Self::Engine(e)}
}
impl From<PolicyError> for SimulationError {
    fn from(e:PolicyError)->Self {Self::Policy(e)}
}
impl std::fmt::Display for SimulationError {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {write!(f,"{self:?}")}
}
impl std::error::Error for SimulationError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Boundary {
    ExternalTurn { seat:usize, hand_id:u64, revision:u64 },
    Complete,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    Boundary(Boundary),
    Acted { seat:usize, action:Action, decision:Option<Decision> },
}

/// Trusted local orchestrator; do not give an untrusted policy access to it.
/// The deck RNG and the per-seat policy RNG streams never consume each other.
pub struct Simulation {
    cfg:Config,
    n:usize,
    hand:Hand,
    policies:[PlayerPolicy;MAX_SEATS],
    deck_rng:SimRng,
    policy_rng:[SimRng;MAX_SEATS],
    hand_id:u64,
}
impl Simulation {
    /// Explicit seeds let the same deals be reproduced across different policy
    /// selections. A policy receives only its own observation, never either seed.
    pub fn new(cfg:Config, stacks:&[Chips], button:usize, policies:&[PlayerPolicy], deck_seed:u64, policy_seed:u64) -> Result<Self,SimulationError> {
        if stacks.len()!=policies.len() || policies.len()>MAX_SEATS {return Err(SimulationError::PolicyCount);}
        for p in policies {Self::validate_policy(*p)?;}
        let mut deck_rng=SimRng::new(deck_seed);
        let mut seeder=SimRng::new(policy_seed);
        let hand=Hand::new(cfg,stacks,button,&mut deck_rng)?;
        let mut slots=[PlayerPolicy::External;MAX_SEATS];
        slots[..policies.len()].copy_from_slice(policies);
        Ok(Self {cfg,n:stacks.len(),hand,policies:slots,deck_rng,
            policy_rng:std::array::from_fn(|_|SimRng::new(seeder.next_u64())),hand_id:0})
    }
    fn validate_policy(p:PlayerPolicy)->Result<(),SimulationError> {
        if let PlayerPolicy::MonteCarlo(cfg)=p {cfg.validate()?;}
        Ok(())
    }
    pub fn hand_id(&self)->u64 {self.hand_id}
    pub fn public_state(&self)->PublicState {self.hand.public_state()}
    pub fn outcome(&self)->Option<&Outcome> {self.hand.outcome()}
    pub fn observe(&self,seat:usize)->Result<Observation,SimulationError> {Ok(self.hand.observe(seat)?)}
    pub fn policy(&self,seat:usize)->Result<PlayerPolicy,SimulationError> {
        if seat>=self.n {return Err(Error::Seat.into());}
        Ok(self.policies[seat])
    }
    /// Select or replace individual policies between hands only.
    pub fn set_policy(&mut self,seat:usize,policy:PlayerPolicy)->Result<(),SimulationError> {
        if seat>=self.n {return Err(Error::Seat.into());}
        if !self.hand.is_complete() {return Err(Error::HandInProgress.into());}
        Self::validate_policy(policy)?;
        self.policies[seat]=policy;
        Ok(())
    }
    pub fn step(&mut self)->Result<Step,SimulationError> {
        let Some(seat)=self.hand.actor() else {return Ok(Step::Boundary(Boundary::Complete));};
        let policy=self.policies[seat];
        if policy==PlayerPolicy::External {
            return Ok(Step::Boundary(Boundary::ExternalTurn {seat,hand_id:self.hand_id,revision:self.hand.public_state().revision}));
        }
        let obs=self.hand.observe(seat)?;
        let l=obs.legal.expect("actor has legal actions");
        let fallback=if l.check {Action::Check} else {Action::Call};
        let rng=&mut self.policy_rng[seat];
        let (action,decision)=match policy {
            PlayerPolicy::External=>unreachable!("handled"),
            PlayerPolicy::CheckCall=>(fallback,None),
            PlayerPolicy::RandomLegal=>{
                let mut choices=[fallback;3];
                let mut n=1;
                if l.fold {choices[n]=Action::Fold;n+=1;}
                if let Some(r)=l.raise {
                    let width=r.max_to-r.min_to+1;
                    choices[n]=Action::RaiseTo(r.min_to+rng.below(width).expect("positive range"));
                    n+=1;
                }
                (choices[rng.below(n as u64).expect("positive choices") as usize],None)
            }
            PlayerPolicy::MonteCarlo(settings)=>{
                let d=monte_carlo::decide(settings,self.cfg,&obs,seat,rng)?;
                (d.action,Some(d))
            }
        };
        self.hand.act_at(seat,obs.public.revision,action)?;
        Ok(Step::Acted {seat,action,decision})
    }
    pub fn run_until_boundary(&mut self)->Result<Boundary,SimulationError> {
        loop {
            if let Step::Boundary(b)=self.step()? {return Ok(b);}
        }
    }
    pub fn act_external(&mut self,seat:usize,hand_id:u64,revision:u64,action:Action)->Result<(),SimulationError> {
        if hand_id!=self.hand_id {return Err(SimulationError::StaleHand);}
        if self.policy(seat)?!=PlayerPolicy::External {return Err(SimulationError::NotExternal);}
        Ok(self.hand.act_at(seat,revision,action)?)
    }
    pub fn next_hand(&mut self)->Result<(),SimulationError> {
        let stacks=self.hand.outcome().ok_or(Error::HandInProgress)?.final_stacks;
        self.next_hand_with_stacks(&stacks[..self.n])
    }
    /// Explicit between-hand stacks, for trusted virtual-chip rebuys/resets.
    pub fn next_hand_with_stacks(&mut self,stacks:&[Chips])->Result<(),SimulationError> {
        let id=self.hand_id.checked_add(1).ok_or(SimulationError::HandCounterOverflow)?;
        let button=self.hand.next_button(stacks)?;
        let hand=Hand::new(self.cfg,stacks,button,&mut self.deck_rng)?;
        self.hand=hand;
        self.hand_id=id;
        Ok(())
    }
}
