// Cash training arena: 2-6 funded seats, 100 BB, blinds 1/2, no rake.
// One work item runs both continuations of one independent Monte Carlo trial.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define GOLD 0x9e3779b97f4a7c15UL
ulong next64(ulong *state) {
    ulong z=(*state+=GOLD);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9UL;
    z=(z^(z>>27))*0x94d049bb133111ebUL;
    return z^(z>>31);
}
int below(ulong *s,ulong bound){
    ulong threshold=(-bound)%bound,x;
    do{x=next64(s);}while(x<threshold);
    return x%bound;
}
int highest(uint mask){return 31-clz(mask);}
int straight(uint m){
    uint t=m&(m<<1)&(m<<2)&(m<<3)&(m<<4);
    return t?highest(t):((m&0x403c)==0x403c?5:0);
}
int topbits(uint mask,int count){
    int v=0;
    for(int i=0;i<count;i++){int r=highest(mask);v=(v<<4)|r;mask^=1u<<r;}
    return v;
}
int rank_cards(int a,int b,const int *board,int count){
    uint one=0,two=0,three=0,four=0,suits[4]={0,0,0,0};
    for(int k=-2;k<count;k++){
        int c=k==-2?a:(k==-1?b:board[k]);uint bit=1u<<(2+c%13);
        four|=three&bit;three|=two&bit;two|=one&bit;one|=bit;suits[c/13]|=bit;
    }
    uint flush=0;
    for(int i=0;i<4;i++)if(popcount(suits[i])>=5)flush=suits[i];
    int sf=straight(flush);
    if(sf)return (8<<20)|(sf<<16);
    if(four){int r=highest(four);return (7<<20)|(r<<16)|(highest(one^(1u<<r))<<12);}
    if(three){int r=highest(three);uint pair=two^(1u<<r);
        if(pair)return (6<<20)|(r<<16)|(highest(pair)<<12);}
    if(flush)return (5<<20)|topbits(flush,5);
    int st=straight(one);if(st)return (4<<20)|(st<<16);
    if(three){int r=highest(three);return (3<<20)|(r<<16)|(topbits(one^(1u<<r),2)<<8);}
    if(popcount(two)>=2){int r=highest(two),q=highest(two^(1u<<r));return (2<<20)|(r<<16)|(q<<12)|(highest(one^(1u<<r)^(1u<<q))<<8);}
    if(two){int r=highest(two);return (1<<20)|(r<<16)|(topbits(one^(1u<<r),3)<<4);}
    return topbits(one,5);
}
typedef struct {int n,btn,hero;int hole[6][2],board[5],rank[6];} Deal;
typedef struct {int st,bet,inc,actor,live,pot;int stack[6],paid[6],round[6],acted[6];} Table;
typedef struct {int call,raise;} Legal;
int active(Table *s,int n){
    int count=0;for(int i=0;i<n;i++)count+=((s->live>>i)&1)&&s->stack[i]>0;return count;
}
int target(Table *s,int n,int a,int playing){
    if(playing!=1)return s->bet;
    int t=0;for(int i=0;i<n;i++)if(i!=a&&(s->live&(1<<i)))t=max(t,s->round[i]);
    return t;
}
Legal legal(Table *s,Deal *d){
    int i=s->actor,k=active(s,d->n),due=max(0,target(s,d->n,i,k)-s->round[i]);
    Legal l={min(s->stack[i],due),k>=2 && (s->acted[i]<0||s->bet-s->acted[i]>=s->inc) && s->round[i]+s->stack[i]>s->bet};return l;
}
void pay(Table *s,int i,int chips){
    s->stack[i]-=chips;s->round[i]+=chips;s->paid[i]+=chips;s->pot+=chips;
}
void advance(Table *s,Deal *d,int after){
    while(popcount((uint)s->live)>1){
        int k=active(s,d->n);
        for(int j=1;j<=d->n;j++){
            int i=(after+j)%d->n;
            if(s->stack[i] && (s->live&(1<<i)) &&
              ((k>1&&s->acted[i]<0)||s->round[i]<target(s,d->n,i,k))){s->actor=i;return;}
        }
        if(s->st==3)break;
        s->st++;s->bet=0;s->inc=2;after=d->btn;
        for(int i=0;i<d->n;i++){s->round[i]=0;s->acted[i]=-1;}
    }
    s->actor=-1;
}
void act(Table *s,Deal *d,int action,Legal l){
    int i=s->actor;
    if(action==-2)s->live&=~(1<<i);
    else {
        int t=action==-1?s->round[i]+l.call:action;
        pay(s,i,t-s->round[i]);
        if(t>s->bet){int inc=t-s->bet;if(inc>=s->inc)s->inc=inc;s->bet=t;}
        s->acted[i]=s->bet;
    }
    advance(s,d,i);
}
double2 response(Table *s,Deal *d,Legal l){
    int i=s->actor,a=d->hole[i][0],b=d->hole[i][1];
    double high=(a%13+b%13)/24.0;
    double strength=0.12+0.52*high+(a%13==b%13?0.32:0)+(a/13==b/13?0.06:0);
    if(s->st){
        int n=s->st+2,paired=0;
        for(int j=0;j<n;j++)paired|=(d->board[j]%13==a%13||d->board[j]%13==b%13);
        int r=s->st==3?d->rank[i]:rank_cards(a,b,d->board,n);
        strength=fmin(0.97,0.18+0.2*high+0.14*(r>>20)+(paired?0.16:0));
    }
    double price=(double)l.call/max(1,s->pot+l.call);
    double f=l.call?clamp(0.52+0.9*price-0.74*strength,0.025,0.94):0;
    return (double2)(f,l.raise?(1-f)*(0.03+0.42*strength*strength*strength):0);
}
int award(Deal *d,int eligible,int amount){
    int best=-1,winners=0;
    for(int i=0;i<d->n;i++)if(eligible&(1<<i)){
        int r=d->rank[i];if(r>best){best=r;winners=0;}if(r==best)winners|=1<<i;
    }
    if(!(winners&(1<<d->hero)))return 0;
    int n=popcount((uint)winners),odd=amount%n;
    for(int j=1;j<=d->n;j++){
        int i=(d->btn+j)%d->n;if(i==d->hero)break;if(winners&(1<<i))odd--;
    }
    return amount/n+(odd>0);
}
int payout(Table *s,Deal *d){
    int prev=0,mask=0,pot=0,result=s->stack[d->hero];
    for(;;){
        int level=2000000000;
        for(int i=0;i<d->n;i++)if(s->paid[i]>prev)level=min(level,s->paid[i]);
        if(level==2000000000)break;
        int contributors=0;for(int i=0;i<d->n;i++)if(s->paid[i]>=level)contributors|=1<<i;
        int count=popcount((uint)contributors),amount=(level-prev)*count;
        prev=level;
        if(count==1){if(contributors&(1<<d->hero))result+=amount;break;}
        int eligible=contributors&s->live;
        if(eligible!=mask){if(mask)result+=award(d,mask,pot);mask=eligible;pot=0;}
        pot+=amount;
    }
    return result+(mask?award(d,mask,pot):0);
}
int finish(Table s,Deal *d,int initial,ulong seed){
    int start=s.stack[d->hero];act(&s,d,initial,legal(&s,d));
    while(s.actor>=0){
        Legal l=legal(&s,d);double2 p=response(&s,d,l);
        double u=(next64(&seed)>>11)*0x1.0p-53;
        int maximum=s.round[s.actor]+s.stack[s.actor];
        int raise=clamp(s.bet+(s.pot+l.call)/2,min(s.bet+s.inc,maximum),maximum);
        act(&s,d,u<p.x?-2:(p.y>0&&u>=1-p.y?raise:-1),l);
    }
    return payout(&s,d)-start;
}
// Variable-sized request: n, button, hero, two hole cards, five public slots,
// number of past actions, legal candidate raise, then encoded public history.
__kernel void rollout(__global const int *requests,__global const int *offsets,
                      __global const ulong *seeds,int trials,__global double4 *values){
    int tid=get_global_id(0),index=tid/trials,trial=tid%trials;
    __global const int *p=requests+offsets[index];
    ulong stream=seeds[index]+GOLD*(ulong)trial;
    ulong rng=next64(&stream);
    Deal d;d.n=p[0];d.btn=p[1];d.hero=p[2];
    int cards[52];for(int i=0;i<52;i++)cards[i]=i;
    for(int i=51;i>0;i--){int j=below(&rng,i+1);int x=cards[i];cards[i]=cards[j];cards[j]=x;}
    int first=(d.hero+d.n-d.btn-1)%d.n;
    int boardpos[5]={1,2,3,5,7};
    for(int k=0;k<7;k++){
        int c=p[k+3];if(c<0)continue;
        int slot=k<2?first+k*d.n:2*d.n+boardpos[k-2];
        int j=0;while(cards[j]!=c)j++;cards[j]=cards[slot];cards[slot]=c;
    }
    for(int k=0;k<5;k++)d.board[k]=cards[2*d.n+boardpos[k]];
    for(int i=0;i<d.n;i++){
        int j=(i+d.n-d.btn-1)%d.n;d.hole[i][0]=cards[j];d.hole[i][1]=cards[j+d.n];
        d.rank[i]=rank_cards(d.hole[i][0],d.hole[i][1],d.board,5);
    }
    Table s={0};s.live=(1<<d.n)-1;s.bet=2;s.inc=2;
    for(int i=0;i<d.n;i++){s.stack[i]=200;s.acted[i]=-1;}
    int sb=d.n==2?d.btn:(d.btn+1)%d.n,bb=(sb+1)%d.n;
    pay(&s,sb,1);pay(&s,bb,2);advance(&s,&d,bb);
    double logw=0;
    for(int k=0;k<p[10];k++){
        int a=p[12+k];Legal l=legal(&s,&d);
        if(s.actor!=d.hero){double2 pr=response(&s,&d,l);logw+=log(a==-2?pr.x:(a==-1?1-pr.x-pr.y:pr.y));}
        act(&s,&d,a,l);
    }
    if(s.actor!=d.hero){values[tid]=(double4)(NAN);return;}
    ulong continuation=next64(&rng);
    int base=finish(s,&d,-1,continuation);
    int raise=p[11]>=0?finish(s,&d,p[11],continuation):0;
    values[tid]=(double4)(logw,base,raise,0);
}
