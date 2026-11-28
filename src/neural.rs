//! CPU-only policy/value network for local virtual-chip experiments.
//! No hidden cards, deck seed, or Monte Carlo calls are used at inference.
//! Training: episodic actor-critic with a Monte Carlo return and Adam.
use crate::{evaluate, Action, Card, Config, Observation, SimRng, Street, MAX_SEATS};

pub const INPUTS: usize = 232;
pub const H1: usize = 64;
pub const H2: usize = 32;
pub const ACTIONS: usize = 6;
const W1: usize = 0;
const B1: usize = W1 + INPUTS * H1;
const W2: usize = B1 + H1;
const B2: usize = W2 + H1 * H2;
const W3: usize = B2 + H2;
const B3: usize = W3 + H2 * (ACTIONS + 1);
pub const PARAMETERS: usize = B3 + ACTIONS + 1;
const MAGIC: &[u8;8] = b"PKNN002\0";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NeuralError {
    InvalidObservation, InvalidConfig, InvalidAction, NonFinite, InvalidCheckpoint,
}
impl std::fmt::Display for NeuralError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for NeuralError {}

/// Fixed action abstraction: fold, check/call, minimum raise, half-pot raise,
/// pot raise, maximum legal raise. Duplicate sizes are masked, not counted twice.
#[derive(Clone)]
pub struct Frame {
    x: [f32; INPUTS],
    actions: [Option<Action>; ACTIONS],
}
fn amount(chips: u64, bb: u64) -> f32 {
    ((chips as f64 / bb as f64).ln_1p() / 201.0f64.ln()).min(3.0) as f32
}
fn flag(b:bool)->f32 {if b {1.0} else {0.0}}
fn card_rank(c: Card) -> usize { usize::from(c.rank()-2) }
impl Frame {
    pub fn from_observation(cfg: Config, obs: &Observation, seat: usize) -> Result<Self,NeuralError> {
        let s=&obs.public;
        if !(2..=MAX_SEATS).contains(&s.seat_count) || seat>=s.seat_count
            || s.button>=s.seat_count || s.actor!=Some(seat)
            || cfg.small_blind==0 || cfg.small_blind>=cfg.big_blind || cfg.rake.basis_points>10_000 {
            return Err(NeuralError::InvalidObservation);
        }
        let l=obs.legal.ok_or(NeuralError::InvalidObservation)?;
        let mut hole=obs.hole.ok_or(NeuralError::InvalidObservation)?;
        hole.sort_unstable_by_key(|c| std::cmp::Reverse(c.rank()));
        let hero=s.seats[seat];
        let call=l.call.unwrap_or(0);
        if !hero.in_hand || hero.folded || hero.stack==0 || call>hero.stack
            || l.check==l.call.is_some() || l.fold!=l.call.is_some()
            || l.call==Some(0) || hero.street_committed>hero.committed {
            return Err(NeuralError::InvalidObservation);
        }
        let street=match s.street {
            Street::Preflop=>0, Street::Flop=>1, Street::Turn=>2, Street::River=>3,
            Street::Complete=>return Err(NeuralError::InvalidObservation),
        };
        let expected=[0,3,4,5][street];
        let mut cards=[hole[0];7];
        cards[..2].copy_from_slice(&hole);
        let mut seen=0u64;
        for card in hole {
            let bit=1u64<<card.id();
            if seen&bit!=0 {return Err(NeuralError::InvalidObservation);}
            seen|=bit;
        }
        for (i,c) in s.board.iter().enumerate() {
            match (i<expected,c) {
                (true,Some(card))=>{
                    let bit=1u64<<card.id();
                    if seen&bit!=0 {return Err(NeuralError::InvalidObservation);}
                    seen|=bit;
                    cards[i+2] = *card;
                }
                (false,None)=>{},
                _=>return Err(NeuralError::InvalidObservation),
            }
        }
        let mut actions=[None;ACTIONS];
        if l.fold {actions[0]=Some(Action::Fold);}
        actions[1]=Some(if l.check {Action::Check} else {Action::Call});
        if let Some(r)=l.raise {
            let max=hero.street_committed.checked_add(hero.stack).ok_or(NeuralError::InvalidObservation)?;
            let called=hero.street_committed.checked_add(call).ok_or(NeuralError::InvalidObservation)?;
            if r.min_to>r.max_to || r.min_to<=s.current_bet || r.min_to<=called || r.max_to>max {
                return Err(NeuralError::InvalidObservation);
            }
            let pot=s.pot.saturating_add(call);
            let candidates=[r.min_to,s.current_bet.saturating_add(pot/2).clamp(r.min_to,r.max_to),
                s.current_bet.saturating_add(pot).clamp(r.min_to,r.max_to),r.max_to];
            for (i,target) in candidates.into_iter().enumerate() {
                let a=Action::RaiseTo(target);
                if !actions.contains(&Some(a)) {actions[i+2]=Some(a);}
            }
        }
        let mut x=[0.0;INPUTS];
        x[card_rank(hole[0])]=1.0;
        x[13+card_rank(hole[1])]=1.0;
        x[26]=flag(hole[0].suit()==hole[1].suit());
        let mut suits=[0u8;4];
        let mut board_ranks=[0u8;13];
        for c in &cards[2..2+expected] {
            board_ranks[card_rank(*c)]+=1;
            suits[c.suit() as usize]+=1;
        }
        for (i,&v) in board_ranks.iter().enumerate() {x[27+i]=f32::from(v)/4.0;}
        // Canonical suit features: suit of higher hole card, second distinct
        // suit if present, then remaining suits sorted by public count.
        let mut order=[0usize,1,2,3];
        let a=hole[0].suit() as usize;
        let b=hole[1].suit() as usize;
        order.sort_unstable_by_key(|&i| {
            if i==a {(0,0)} else if i==b {(1,0)} else {(2,4-suits[i].min(4))}
        });
        for (i,&suit) in order.iter().enumerate() {x[40+i]=f32::from(suits[suit])/5.0;}
        x[44+street]=1.0;
        if expected>=3 {
            let r=evaluate(&cards[..2+expected]).map_err(|_|NeuralError::InvalidObservation)?;
            x[48+r.category() as usize]=1.0;
            x[57]=((r.value()>>16)&15) as f32/14.0;
        }
        x[58]=f32::from(hole[0].rank())/14.0;
        x[59]=f32::from(hole[1].rank())/14.0;
        x[60]=1.0-f32::from(hole[0].rank()-hole[1].rank())/12.0;
        x[61]=flag(hole[0].rank()==hole[1].rank());
        x[62]=flag(board_ranks.iter().any(|&r|r>=2));
        for c in hole {suits[c.suit() as usize]+=1;}
        x[63]=f32::from(*suits.iter().max().unwrap())/7.0;
        let bb=cfg.big_blind;
        x[64]=amount(s.pot,bb); x[65]=amount(s.current_bet,bb);
        x[66]=amount(s.last_full_raise,bb); x[67]=amount(call,bb);
        x[68]=(call as f64/(s.pot as f64+call as f64).max(1.0)) as f32;
        x[69]=((seat+s.seat_count-s.button)%s.seat_count) as f32/s.seat_count as f32;
        x[70]=s.seat_count as f32/6.0;
        x[71]=s.seats[..s.seat_count].iter().filter(|p|p.in_hand&&!p.folded).count() as f32/6.0;
        x[72]=f32::from(cfg.rake.basis_points)/10_000.0;
        x[73]=amount(cfg.rake.cap,bb);
        x[74]=(s.revision as f32).ln_1p()/6.0;
        for offset in 0..s.seat_count {
            let p=s.seats[(seat+offset)%s.seat_count];
            let j=75+offset*6;
            x[j]=amount(p.stack,bb); x[j+1]=amount(p.committed,bb);
            x[j+2]=amount(p.street_committed,bb); x[j+3]=flag(p.in_hand);
            x[j+4]=flag(p.folded); x[j+5]=flag(p.all_in);
        }
        for (i,a) in actions.iter().enumerate() {
            x[111+i]=flag(a.is_some());
            x[117+i]=match a {
                Some(Action::RaiseTo(to))=>amount(to-hero.street_committed,bb),
                Some(Action::Call)=>amount(call,bb),
                _=>0.0,
            };
        }
        x[123]=flag(hole[0].rank()==14 || hole[1].rank()==14);
        x[124]=flag(seat==s.button);
        x[125]=flag(seat==s.small_blind);
        x[126]=flag(seat==s.big_blind);
        x[127]=flag(cfg.rake.no_flop_no_drop);
        // Canonical rank masks distinguish blockers while treating every suit symmetrically.
        let mut private=[0u16;4];
        let mut shared=[0u16;4];
        for c in hole {private[c.suit() as usize] |= 1 << card_rank(c);}
        for &c in &cards[2..2+expected] {shared[c.suit() as usize] |= 1 << card_rank(c);}
        let mut canonical=[0usize,1,2,3];
        canonical.sort_unstable_by_key(|&s| std::cmp::Reverse((private[s],shared[s])));
        for (slot,&suit) in canonical.iter().enumerate() {
            for r in 0..13 {
                x[128+slot*13+r]=flag(private[suit] & (1<<r)!=0);
                x[180+slot*13+r]=flag(shared[suit] & (1<<r)!=0);
            }
        }
        // Pocket pairs are unordered, including when suits are renamed.
        if hole[0].rank()==hole[1].rank() && x[40]<x[41] {x.swap(40,41);}
        Ok(Self{x,actions})
    }
    /// Quantize a teacher action to this frame's legal action abstraction.
    /// Raise sizes use absolute chip distance, with lower index breaking ties.
    pub fn closest_action(&self,action:Action)->Result<usize,NeuralError> {
        if let Some(i)=self.actions.iter().position(|a|*a==Some(action)) {return Ok(i);}
        match action {
            Action::RaiseTo(to)=>self.actions.iter().enumerate().filter_map(|(i,a)|match a {
                Some(Action::RaiseTo(v))=>Some((v.abs_diff(to),i)),
                _=>None,
            }).min().map(|(_,i)|i).ok_or(NeuralError::InvalidAction),
            Action::AllIn=>self.actions.iter().rposition(|a|matches!(a,Some(Action::RaiseTo(_)))).ok_or(NeuralError::InvalidAction),
            _=>Err(NeuralError::InvalidAction),
        }
    }
    pub fn features(&self)->&[f32;INPUTS] {&self.x}
    pub fn actions(&self)->&[Option<Action>;ACTIONS] {&self.actions}
}
fn uniform(rng:&mut SimRng)->f32 {
    // 24 random bits in [0,1), representable in f32.
    ((rng.next_u64()>>40) as f32)/16_777_216.0
}
fn dot(a:&[f32],b:&[f32])->f32 {a.iter().zip(b).map(|(x,y)|x*y).sum()}
struct Forward {
    h1:[f32;H1],h2:[f32;H2],p:[f32;ACTIONS],v:f32,
}
#[derive(Clone)]
pub struct Network { w:Vec<f32> }
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeuralDecision {
    pub action:Action,
    pub index:usize,
    pub probabilities:[f32;ACTIONS],
    /// Learned expected terminal reward, in training normalization units.
    pub value:f32,
}
impl Network {
    pub fn new(seed:u64)->Self {
        let mut w=vec![0.0;PARAMETERS];
        let mut rng=SimRng::new(seed);
        for (start,end,fan_in,fan_out) in [(W1,B1,INPUTS,H1),(W2,B2,H1,H2),(W3,B3,H2,ACTIONS+1)] {
            let limit=(6.0/(fan_in+fan_out) as f32).sqrt();
            for weight in &mut w[start..end] {*weight = (2.0*uniform(&mut rng)-1.0)*limit;}
        }
        Self{w}
    }
    fn forward(&self, f:&Frame)->Forward {
        let h1=std::array::from_fn(|i|(dot(&self.w[W1+i*INPUTS..W1+(i+1)*INPUTS],&f.x)+self.w[B1+i]).tanh());
        let h2=std::array::from_fn(|i|(dot(&self.w[W2+i*H1..W2+(i+1)*H1],&h1)+self.w[B2+i]).tanh());
        let logits:[f32;ACTIONS]=std::array::from_fn(|i|dot(&self.w[W3+i*H2..W3+(i+1)*H2],&h2)+self.w[B3+i]);
        let max=logits.iter().zip(f.actions).filter_map(|(&v,a)|a.map(|_|v)).fold(f32::NEG_INFINITY,f32::max);
        let mut p=std::array::from_fn(|i|if f.actions[i].is_some(){(logits[i]-max).exp()}else{0.0});
        let sum:f32=p.iter().sum();
        for v in &mut p {*v/=sum;}
        let v=dot(&self.w[W3+ACTIONS*H2..B3],&h2)+self.w[B3+ACTIONS];
        Forward{h1,h2,p,v}
    }
    pub fn choose(&self,f:&Frame,rng:&mut SimRng,greedy:bool)->NeuralDecision {
        let out=self.forward(f);
        let mut index=1;
        if greedy {
            for (i,&p) in out.p.iter().enumerate() {
                if f.actions[i].is_some() && p>out.p[index] {index=i;}
            }
        } else {
            let mut u=uniform(rng);
            for (i,&p) in out.p.iter().enumerate() {
                if f.actions[i].is_none() {continue;}
                index=i;
                u-=p;
                if u<0.0 {break;}
            }
        }
        NeuralDecision{action:f.actions[index].expect("masked action"),index,probabilities:out.p,value:out.v}
    }
    /// Greedy policy with an optional second opinion on expensive calls.
    /// Both networks see the same acting seat's private and public information.
    /// The reviewer may veto a call by folding; all other primary actions stand.
    pub fn action_with_call_review(&self, reviewer:&Network, cfg:Config, obs:&Observation,
                                   seat:usize, threshold_bb:u64)->Result<Action,NeuralError>{
        if threshold_bb==0 {return Err(NeuralError::InvalidConfig);}
        let f=Frame::from_observation(cfg,obs,seat)?;
        let mut rng=SimRng::new(0); // Greedy inference consumes no randomness.
        let primary=self.choose(&f,&mut rng,true).action;
        if primary==Action::Call {
            let cost=obs.legal.and_then(|l|l.call).ok_or(NeuralError::InvalidObservation)?;
            let threshold=u128::from(threshold_bb)*u128::from(cfg.big_blind);
            if u128::from(cost)>=threshold && reviewer.choose(&f,&mut rng,true).action==Action::Fold {
                return Ok(Action::Fold);
            }
        }
        Ok(primary)
    }
    /// Stable little-endian inference checkpoint; optimizer state intentionally
    /// not stored. Exact size, magic, dimensions and finite weights checked.
    pub fn to_bytes(&self)->Vec<u8> {
        let mut b=Vec::with_capacity(12+4*PARAMETERS);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&(PARAMETERS as u32).to_le_bytes());
        for w in &self.w {b.extend_from_slice(&w.to_le_bytes());}
        b
    }
    pub fn from_bytes(b:&[u8])->Result<Self,NeuralError> {
        const OLD_INPUTS:usize=128;
        const OLD_PARAMS:usize=PARAMETERS-(INPUTS-OLD_INPUTS)*H1;
        let legacy=b.starts_with(b"PKNN001\0") && b.len()==12+4*OLD_PARAMS
            && b[8..12]==(OLD_PARAMS as u32).to_le_bytes();
        if !legacy && (b.len()!=12+4*PARAMETERS || &b[..8]!=MAGIC || u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize!=PARAMETERS) {
            return Err(NeuralError::InvalidCheckpoint);
        }
        let w:Vec<f32>=b[12..].chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
        if w.iter().any(|v|!v.is_finite() || v.abs()>100.0) {return Err(NeuralError::InvalidCheckpoint);}
        if legacy {
            let mut expanded=vec![0.0;PARAMETERS];
            for i in 0..H1 {expanded[i*INPUTS..i*INPUTS+OLD_INPUTS].copy_from_slice(&w[i*OLD_INPUTS..(i+1)*OLD_INPUTS]);}
            expanded[B1..].copy_from_slice(&w[OLD_INPUTS*H1..]);
            return Ok(Self{w:expanded});
        }
        Ok(Self{w})
    }
    fn gradient(&self,frame:&Frame,index:usize,reward:f32,cfg:TrainConfig,imitation:bool,g:&mut [f32]) {
        let out=self.forward(frame);
        let advantage=if imitation {1.0} else {reward-out.v};
        let h=-out.p.iter().filter(|&&p|p>0.0).map(|&p|p*p.ln()).sum::<f32>();
        let mut d3=[0.0;ACTIONS+1];
        for (i,d) in d3[..ACTIONS].iter_mut().enumerate() {
            let p=out.p[i];
            if p>0.0 {*d=advantage*(p-flag(i==index))+cfg.entropy*p*(p.ln()+h);}
        }
        d3[ACTIONS]=cfg.critic*(out.v-reward);
        let mut d2=[0.0;H2];
        for (i,&d) in d3.iter().enumerate() {
            g[B3+i]+=d;
            for (j,dh) in d2.iter_mut().enumerate() {
                g[W3+i*H2+j]+=d*out.h2[j];
                *dh+=self.w[W3+i*H2+j]*d;
            }
        }
        let mut d1=[0.0;H1];
        for (i,&dh) in d2.iter().enumerate() {
            let d=dh*(1.0-out.h2[i]*out.h2[i]);
            g[B2+i]+=d;
            for (j,dh1) in d1.iter_mut().enumerate() {
                g[W2+i*H1+j]+=d*out.h1[j];
                *dh1+=self.w[W2+i*H1+j]*d;
            }
        }
        for (i,&dh) in d1.iter().enumerate() {
            let d=dh*(1.0-out.h1[i]*out.h1[i]);
            g[B1+i]+=d;
            for (j,&x) in frame.x.iter().enumerate() {g[W1+i*INPUTS+j]+=d*x;}
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TrainConfig {
    pub learning_rate:f32,
    pub entropy:f32,
    pub critic:f32,
    pub gradient_clip:f32,
}
impl Default for TrainConfig {
    fn default()->Self {Self{learning_rate:0.001,entropy:0.01,critic:0.5,gradient_clip:1.0}}
}
/// Accumulate complete episodes under the same frozen weights, then update.
/// Reward should be terminal net chips divided by the starting stack.
pub struct Trainer {
    net:Network,cfg:TrainConfig,m:Vec<f32>,v:Vec<f32>,g:Vec<f32>,count:u64,steps:u32,
}
impl Trainer {
    pub fn new(net:Network,cfg:TrainConfig)->Result<Self,NeuralError> {
        if !cfg.learning_rate.is_finite() || !(0.0..=0.1).contains(&cfg.learning_rate) || cfg.learning_rate==0.0
            || !cfg.entropy.is_finite() || !(0.0..=1.0).contains(&cfg.entropy)
            || !cfg.critic.is_finite() || !(0.0..=10.0).contains(&cfg.critic)
            || !cfg.gradient_clip.is_finite() || cfg.gradient_clip<=0.0 {
            return Err(NeuralError::InvalidConfig);
        }
        Ok(Self{net,cfg,m:vec![0.0;PARAMETERS],v:vec![0.0;PARAMETERS],g:vec![0.0;PARAMETERS],count:0,steps:0})
    }
    pub fn gradient_sum(&self)->&[f32] {&self.g}
    pub fn network(&self)->&Network {&self.net}
    pub fn add_episode(&mut self,trajectory:&[(Frame,usize)],reward:f32)->Result<(),NeuralError> {
        self.accumulate(trajectory,reward,false)
    }
    /// Supervised warm start: minimize cross-entropy to teacher actions,
    /// and train the value head on the actual terminal reward. This is not
    /// on-policy RL; use add_episode for policy-gradient fine tuning.
    pub fn add_imitation_episode(&mut self,trajectory:&[(Frame,usize)],reward:f32)->Result<(),NeuralError> {
        self.accumulate(trajectory,reward,true)
    }
    fn accumulate(&mut self,trajectory:&[(Frame,usize)],reward:f32,imitation:bool)->Result<(),NeuralError> {
        if !reward.is_finite() || reward.abs()>100.0 {return Err(NeuralError::NonFinite);}
        if trajectory.iter().any(|(f,i)|f.actions.get(*i).copied().flatten().is_none()) {return Err(NeuralError::InvalidAction);}
        let count=self.count.checked_add(trajectory.len() as u64).ok_or(NeuralError::InvalidConfig)?;
        for (f,i) in trajectory {self.net.gradient(f,*i,reward,self.cfg,imitation,&mut self.g);}
        self.count=count;
        Ok(())
    }
    pub fn update(&mut self)->Result<bool,NeuralError> {
        if self.count==0 {return Ok(false);}
        let inv=1.0/self.count as f32;
        let norm=self.g.iter().map(|&g|{let v=g*inv;v*v}).sum::<f32>().sqrt();
        if !norm.is_finite() {return Err(NeuralError::NonFinite);}
        let scale=inv*(self.cfg.gradient_clip/norm.max(1e-12)).min(1.0);
        self.steps=self.steps.checked_add(1).ok_or(NeuralError::InvalidConfig)?;
        let b1=1.0-0.9f32.powf(self.steps as f32);
        let b2=1.0-0.999f32.powf(self.steps as f32);
        for i in 0..PARAMETERS {
            let g=self.g[i]*scale;
            self.m[i]=0.9*self.m[i]+0.1*g;
            self.v[i]=0.999*self.v[i]+0.001*g*g;
            self.net.w[i]-=self.cfg.learning_rate*(self.m[i]/b1)/((self.v[i]/b2).sqrt()+1e-8);
            self.g[i]=0.0;
        }
        self.count=0;
        if self.net.w.iter().any(|w|!w.is_finite()||w.abs()>100.0) {return Err(NeuralError::NonFinite);}
        Ok(true)
    }
}
