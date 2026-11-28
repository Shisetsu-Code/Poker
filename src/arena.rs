//! Fixed-stack, rotating-button training arena against independent MC policies.
//! All chips are virtual. Training and evaluation use caller-selected seeds.
use crate::{monte_carlo::{self,MonteCarloConfig}, neural::{Frame, Network, NeuralError, Trainer,ACTIONS},
    simulation::{Boundary, PlayerPolicy, Simulation, SimulationError}, Chips, Config, SimRng, MAX_SEATS};

#[derive(Clone, Copy, Debug)]
pub struct ArenaConfig {
    pub players:usize,
    pub hero:usize,
    pub stack_bb:u64,
    pub game:Config,
    pub opponent:MonteCarloConfig,
}
impl Default for ArenaConfig {
    fn default()->Self {
        Self{players:6,hero:0,stack_bb:100,game:Config::new(1,2),opponent:MonteCarloConfig::default()}
    }
}
#[derive(Clone, Copy, Debug)]
pub enum ArenaError {
    Configuration, Engine(SimulationError), Neural(NeuralError),
}
impl From<SimulationError> for ArenaError {fn from(e:SimulationError)->Self{Self::Engine(e)}}
impl From<NeuralError> for ArenaError {fn from(e:NeuralError)->Self{Self::Neural(e)}}
impl std::fmt::Display for ArenaError {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {write!(f,"{self:?}")}
}
impl std::error::Error for ArenaError {}
pub struct Episode {
    pub net_bb:f64,
    pub reward:f32,
    pub decisions:usize,
    pub total_rake:Chips,
    pub trajectory:Vec<(Frame,usize)>,
    pub actions:[u64;ACTIONS],
}
pub struct Arena {
    cfg:ArenaConfig, sim:Simulation, stack:Chips, rng:SimRng,
}
impl Arena {
    pub fn new(cfg:ArenaConfig, seed:u64)->Result<Self,ArenaError> {
        if !(2..=MAX_SEATS).contains(&cfg.players) || cfg.hero>=cfg.players
            || !(2..=1000).contains(&cfg.stack_bb) || cfg.game.big_blind==0 {
            return Err(ArenaError::Configuration);
        }
        let stack=cfg.game.big_blind.checked_mul(cfg.stack_bb).ok_or(ArenaError::Configuration)?;
        let mut rng=SimRng::new(seed);
        let mut policies=[PlayerPolicy::MonteCarlo(cfg.opponent);MAX_SEATS];
        policies[cfg.hero]=PlayerPolicy::External;
        let sim=Simulation::new(cfg.game,&[stack;MAX_SEATS][..cfg.players],0,&policies[..cfg.players],rng.next_u64(),rng.next_u64())?;
        Ok(Self{cfg,sim,stack,rng:SimRng::new(rng.next_u64())})
    }
    pub fn play(&mut self,net:&Network,greedy:bool,record:bool)->Result<Episode,ArenaError> {
        self.play_inner(Some(net),greedy,record)
    }
    /// Teacher demonstrations are generated from the same visible information
    /// as the learner, with the teacher's action quantized to the legal mask.
    pub fn play_teacher(&mut self)->Result<Episode,ArenaError> {
        self.play_inner(None,false,true)
    }
    fn play_inner(&mut self,net:Option<&Network>,greedy:bool,record:bool)->Result<Episode,ArenaError> {
        if self.sim.outcome().is_some() {
            self.sim.next_hand_with_stacks(&[self.stack;MAX_SEATS][..self.cfg.players])?;
        }
        let mut trajectory=Vec::new();
        let mut decisions=0;
        let mut actions=[0u64;ACTIONS];
        while let Boundary::ExternalTurn{seat,hand_id,revision}=self.sim.run_until_boundary()? {
            if seat!=self.cfg.hero {return Err(ArenaError::Configuration);}
            let obs=self.sim.observe(seat)?;
            let frame=Frame::from_observation(self.cfg.game,&obs,seat)?;
            let index=if let Some(net)=net {net.choose(&frame,&mut self.rng,greedy).index}
                else {
                    let teacher=monte_carlo::decide(self.cfg.opponent,self.cfg.game,&obs,seat,&mut self.rng).map_err(SimulationError::from)?;
                    frame.closest_action(teacher.action)?
                };
            let action=frame.actions()[index].ok_or(NeuralError::InvalidAction)?;
            self.sim.act_external(seat,hand_id,revision,action)?;
            decisions+=1;
            actions[index]+=1;
            if record {trajectory.push((frame,index));}
        }
        let o=self.sim.outcome().ok_or(ArenaError::Configuration)?;
        let delta=(i128::from(o.final_stacks[self.cfg.hero])-i128::from(self.stack)) as f64;
        Ok(Episode{net_bb:delta/self.cfg.game.big_blind as f64,reward:(delta/self.stack as f64) as f32,
            decisions,total_rake:o.total_rake,trajectory,actions})
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub hands:u64,
    pub decisions:u64,
    pub net_bb:f64,
    pub actions:[u64;ACTIONS],
    mean:f64,
    m2:f64,
}
impl Stats {
    pub fn add(&mut self,net_bb:f64,decisions:usize) {
        self.hands+=1;
        self.decisions+=decisions as u64;
        self.net_bb+=net_bb;
        let d=net_bb-self.mean;
        self.mean+=d/self.hands as f64;
        self.m2+=d*(net_bb-self.mean);
    }
    pub fn add_episode(&mut self,ep:&Episode) {
        self.add(ep.net_bb,ep.decisions);
        for (total,count) in self.actions.iter_mut().zip(ep.actions) {*total+=count;}
    }
    pub fn bb100(&self)->f64 {100.0*self.mean}
    pub fn standard_error_bb100(&self)->Option<f64> {
        (self.hands>1).then(||100.0*(self.m2.max(0.0)/(self.hands-1) as f64/self.hands as f64).sqrt())
    }
    pub fn confidence95(&self)->Option<(f64,f64)> {
        self.standard_error_bb100().map(|e|(self.bb100()-1.96*e,self.bb100()+1.96*e))
    }
    pub fn sd_bb100(&self)->Option<f64> {
        (self.hands>1).then(||10.0*(self.m2.max(0.0)/(self.hands-1) as f64).sqrt())
    }
}
pub fn train(arena:&mut Arena,trainer:&mut Trainer,hands:u64,batch:u64)->Result<Stats,ArenaError> {
    if hands==0||batch==0 {return Err(ArenaError::Configuration);}
    let mut stats=Stats::default();
    for i in 0..hands {
        let ep=arena.play(trainer.network(),false,true)?;
        trainer.add_episode(&ep.trajectory,ep.reward)?;
        stats.add_episode(&ep);
        if (i+1)%batch==0 {trainer.update()?;}
    }
    trainer.update()?;
    Ok(stats)
}
pub fn imitate(arena:&mut Arena,trainer:&mut Trainer,hands:u64,batch:u64)->Result<Stats,ArenaError> {
    if hands==0||batch==0 {return Err(ArenaError::Configuration);}
    let mut stats=Stats::default();
    for i in 0..hands {
        let ep=arena.play_teacher()?;
        trainer.add_imitation_episode(&ep.trajectory,ep.reward)?;
        stats.add_episode(&ep);
        if (i+1)%batch==0 {trainer.update()?;}
    }
    trainer.update()?;
    Ok(stats)
}
pub fn evaluate(arena:&mut Arena,net:&Network,hands:u64,greedy:bool)->Result<Stats,ArenaError> {
    if hands==0 {return Err(ArenaError::Configuration);}
    let mut stats=Stats::default();
    for _ in 0..hands {
        let ep=arena.play(net,greedy,false)?;
        stats.add_episode(&ep);
    }
    Ok(stats)
}
/// Same deals and button schedule, independently simulated decisions. Use a
/// seed never seen in training. Paired confidence interval is approximate.
pub fn compare(cfg:ArenaConfig,a:&Network,b:&Network,seed:u64,hands:u64,greedy:bool)->Result<(Stats,Stats,Stats),ArenaError> {
    if hands==0 {return Err(ArenaError::Configuration);}
    let mut x=Arena::new(cfg,seed)?;
    let mut y=Arena::new(cfg,seed)?;
    let (mut sa,mut sb,mut diff)=(Stats::default(),Stats::default(),Stats::default());
    for _ in 0..hands {
        let ea=x.play(a,greedy,false)?;
        let eb=y.play(b,greedy,false)?;
        sa.add_episode(&ea);
        sb.add_episode(&eb);
        diff.add(eb.net_bb-ea.net_bb,0);
    }
    Ok((sa,sb,diff))
}
