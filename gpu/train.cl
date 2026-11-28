// One work group per decision. The actor and critic share two hidden layers.
// Layout matches PKNN002 (row-major weights, then biases per layer).
#define I 232
#define H 64
#define J 32
#define O 7
#define B1 (I*H)
#define W2 (B1+H)
#define B2 (W2+H*J)
#define W3 (B2+J)
#define B3 (W3+O*J)
#define P (B3+O)
#define STRIDE (I+2)
#define AUX (2*H+2*J+O)
__kernel void backward(__global const float *weights, __global const float *rows,
                       __global float *cache, int imitation) {
    int lane=get_local_id(0), row=get_group_id(0);
    __global const float *x=rows+row*STRIDE;
    __global float *out=cache+row*AUX;
    __local float a[H], b[J], d[O], db[J];
    float v=weights[B1+lane];
    for(int k=0;k<I;k++) v=fma(weights[lane*I+k],x[k],v);
    a[lane]=tanh(v);
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lane<J) {
        v=weights[B2+lane];
        for(int k=0;k<H;k++) v=fma(weights[W2+lane*H+k],a[k],v);
        b[lane]=tanh(v);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lane<O) {
        v=weights[B3+lane];
        for(int k=0;k<J;k++) v=fma(weights[W3+lane*J+k],b[k],v);
        d[lane]=v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lane==0) {
        float peak=-INFINITY,sum=0,entropy=0;
        for(int k=0;k<6;k++) if(x[111+k]>0) peak=fmax(peak,d[k]);
        for(int k=0;k<6;k++){d[k]=x[111+k]>0?exp(d[k]-peak):0;sum+=d[k];}
        for(int k=0;k<6;k++){d[k]/=sum;if(d[k]>0)entropy-=d[k]*log(d[k]);}
        float reward=x[I+1],adv=imitation?1.0f:reward-d[6];
        for(int k=0;k<6;k++){
            float p=d[k];
            d[k]=p>0?adv*(p-(float)(k==(int)x[I]))+(imitation?0:0.01f*p*(log(p)+entropy)):0;
        }
        d[6]=0.5f*(d[6]-reward);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lane<J) {
        v=0;for(int k=0;k<O;k++) v=fma(weights[W3+k*J+lane],d[k],v);
        db[lane]=v*(1-b[lane]*b[lane]);
        out[2*H+lane]=b[lane];out[2*H+J+lane]=db[lane];
    }
    if(lane<O) out[2*H+2*J+lane]=d[lane];
    barrier(CLK_LOCAL_MEM_FENCE);
    v=0;for(int k=0;k<J;k++) v=fma(weights[W2+k*H+lane],db[k],v);
    out[lane]=a[lane];out[H+lane]=v*(1-a[lane]*a[lane]);
}

__kernel void gradient(__global const float *rows,__global const float *cache,
                       __global float *result,int count) {
    int p=get_global_id(0);
    if(p>=P)return;
    int delta,source=-1,feature=-1;
    if(p<B1){delta=H+p/I;feature=p%I;}
    else if(p<W2){delta=H+p-B1;}
    else if(p<B2){delta=2*H+J+(p-W2)/H;source=(p-W2)%H;}
    else if(p<W3){delta=2*H+J+p-B2;}
    else if(p<B3){delta=2*H+2*J+(p-W3)/J;source=2*H+(p-W3)%J;}
    else {delta=2*H+2*J+p-B3;}
    float g=0;
    for(int i=0;i<count;i++){
        __global const float *a=cache+i*AUX;
        float x=feature>=0?rows[i*STRIDE+feature]:(source>=0?a[source]:1.0f);
        g=fma(a[delta],x,g);
    }
    result[p]=g;
}
