// Write directly to the separate K and V planes of the online BandPool.
#include "wire.cu"

__global__ void read_frames(const U8* wire,U16* keys,U16* values,int P,int first){
    int p=blockIdx.y+first,tile=blockIdx.x,i=threadIdx.x;
    const U8* packet=wire+((const int*)wire)[p];
    Header h=*(const Header*)packet;
    const U8* fixed=packet+16;
    const U32* data=(const U32*)(fixed+h.fixed);
    int w=h.w, limit=(1<<w)-1, planes=h.mode?7:8;
    const U8* escapes=(const U8*)(data+planes*T*w*8);
    const int* index=(const int*)wire+P+p*INDEX;
    U16* dst=(p%2)?values:keys;
    int u=tile*TILE+i,at=base_index<true>(p-p%2,u),rr=0;
    if(h.mode){
        int x=((const U16*)fixed)[u];
        dst[at]=x;
        rr=rank16(x);
    }
    __shared__ int warps[8];
    for(int t=0;t<planes;t++){
        int group=t*T+tile;
        int offset=group*w*8+(i*w>>5),shift=i*w&31;
        U32 x=data[offset]>>shift;
        if(shift+w>32) x|=data[offset+1]<<(32-shift);
        int v=x&limit;
        int pos=index[group]+slot(v==limit,warps);
        if(v==limit) v=h.mode?((const U16*)escapes)[pos]:escapes[pos];
        if(h.mode){
            rr=(rr+((v>>1)^-(v&1)))&65535;
            dst[at+STRIDE*(t+1)]=unrank16(rr);
        }else{
            int sm=fixed[t*S+u];
            dst[at+STRIDE*t]=((sm&128)<<8)|(((v+h.base)&255)<<7)|(sm&127);
        }
    }
}

extern "C" int decode_frames(const U8* wire,U16* keys,U16* values,int first,int count,cudaStream_t s){
    dim3 g(T,count);
    read_frames<<<g,TILE,0,s>>>(wire,keys,values,1024,first);
    return cudaGetLastError();
}
