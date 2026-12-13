// Lossless 8-recurrence packets. Body bytes match the CPU rank_codec format.
// The wire prefix contains packet starts and offsets into the escape lane.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cstdint>

using U8=uint8_t;
using U16=uint16_t;
using U32=uint32_t;

constexpr int S=8*5280, N=8*S, TILE=256, T=S/TILE, INDEX=1328;
constexpr int H=288;
static_assert(S==T*TILE && T==165 && INDEX>=8*T && INDEX%16==0);

struct Header {
    U8 version,mode,w,base;
    int exceptions,fixed,body;
};
static_assert(sizeof(Header)==16);

__device__ int pad(int n){ return (n+63)&~63; }
__device__ int rank16(int x){ return x ^ ((x&32768)?65535:32768); }
__device__ int unrank16(int x){ return x ^ ((x&32768)?32768:65535); }

template<bool KV>
__device__ int base_index(int packet,int u){
    // u maps (8 positions, 5280 coordinates) to the native, head-major
    // KV layout, or to a full contiguous input for one projection.
    int layer=(packet/(KV?2:1))/128;
    int pos=(packet/(KV?2:1))%128*8+u/5280;
    int channel=u%5280;
    if(KV)
        return ((((packet%2*32+layer)*55+channel/96)*1024+pos)*96+channel%96);
    return (layer*1024+pos)*5280+channel;
}

constexpr int STRIDE=4*1024*5280;

__device__ int zig(int a,int b){
    int d=((a-b+32768)&65535)-32768;
    return d>=0?2*d:-2*d-1;
}

template<bool KV>
__global__ void histograms(const U16* src,int* hist){
    __shared__ int local[H];
    int p=blockIdx.y, i=threadIdx.x;
    for(int k=i;k<H;k+=TILE) local[k]=0;
    __syncthreads();
    for(int u=TILE*blockIdx.x+i;u<S;u+=TILE*gridDim.x){
        int at=base_index<KV>(p,u);
        int prev=0;
        #pragma unroll
        for(int t=0;t<8;t++){
            int x=src[at+t*STRIDE];
            atomicAdd(&local[(x>>7)&255],1);
            int rr=rank16(x);
            if(t) atomicAdd(&local[256+32-__clz(zig(rr,prev)+1)],1);
            prev=rr;
        }
    }
    __syncthreads();
    for(int k=i;k<H;k+=TILE)
        if(local[k]) atomicAdd(hist+p*H+k,local[k]);
}

__global__ void choose_headers(int* hist,Header* headers,bool allow_delta){
    int p=blockIdx.x, i=threadIdx.x;
    int* counts=hist+p*H;
    using Scan=cub::BlockScan<int,TILE>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int acc[257];
    __shared__ int best[4];
    int cum;
    Scan(tmp).InclusiveSum(counts[i],cum);
    acc[i+1]=cum;
    if(i==0) acc[0]=0;
    if(i<4) best[i]=0;
    __syncthreads();
    for(int w=2;w<=5;w++){
        int n=(1<<w)-1;
        if(i+n<=256) atomicMax(best+w-2,((acc[i+n]-acc[i])<<8)|(255-i));
    }
    __syncthreads();
    if(i==0){
        int length=1<<30;
        Header h{};
        for(int w=2;w<=5;w++){
            int top=best[w-2], spills=N-(top>>8);
            int body=N+N*w/8+spills;
            int total=pad(16+body);
            if(total<length){
                h={1,0,U8(w),U8(255-(top&255)),spills,N,body};
                length=total;
            }
        }
        if(allow_delta){
            int spills=7*S;
            for(int w=1;w<=16;w++){
                spills-=counts[256+w];
                int body=2*S+7*S*w/8+2*spills;
                int total=pad(16+body);
                if(total<length){
                    h={1,3,U8(w),0,spills,2*S,body};
                    length=total;
                }
            }
        }
        headers[p]=h;
    }
}

__global__ void directory(const Header* headers,U8* wire,int P){
    // At most 1024 packets. Each thread owns at most one packet.
    using Scan=cub::BlockScan<int,1024>;
    __shared__ typename Scan::TempStorage tmp;
    int p=threadIdx.x;
    int bytes=0;
    Header h{};
    if(p<P){
        h=headers[p];
        bytes=pad(16+h.body);
    }
    int offset;
    Scan(tmp).ExclusiveSum(bytes,offset);
    if(p<P){
        int start=4*P*(INDEX+1)+offset;
        ((int*)wire)[p]=start;
        *(Header*)(wire+start)=h;
        for(int k=16+h.body;k<bytes;k++) wire[start+k]=0;
    }
}

__device__ int slot(bool spill,int* scratch){
    unsigned mask=__ballot_sync(0xffffffff,spill);
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    if(!lane) scratch[warp]=__popc(mask);
    __syncthreads();
    int count=__popc(mask & ((1u<<lane)-1));
    #pragma unroll
    for(int a=0;a<8;a++) count+=(a<warp)*scratch[a];
    __syncthreads();
    return count;
}

template<bool KV,bool Scatter>
__global__ void write_codes(const U16* src,U8* wire,int P){
    int p=blockIdx.y,t=blockIdx.x/T,tile=blockIdx.x%T,i=threadIdx.x;
    U8* packet=wire+((int*)wire)[p];
    Header h=*(Header*)packet;
    U8* fixed=packet+16;
    int u=tile*TILE+i, at=base_index<KV>(p,u)+STRIDE*t;
    int raw=src[at],w=h.w;
    if(h.mode && !t){
        if(!Scatter) ((U16*)fixed)[u]=raw;
        return;
    }
    int plane=h.mode?t-1:t;
    int code;
    if(h.mode) code=zig(rank16(raw),rank16(src[at-STRIDE]));
    else{
        code=((raw>>7)-h.base)&255;
        if(!Scatter) fixed[t*S+u]=((raw>>8)&128)|(raw&127);
    }
    int* idx=(int*)wire+P+p*INDEX+plane*T+tile;
    U8* data=fixed+h.fixed;
    int limit=(1<<w)-1;
    bool spill=code>=limit;
    if(Scatter){
        __shared__ int warps[8];
        int local=slot(spill,warps);
        if(spill){
            int pos=(*idx)+local;
            U8* escapes=data+(h.mode?7:8)*S*w/8;
            if(h.mode) ((U16*)escapes)[pos]=code;
            else escapes[pos]=code;
        }
    }else{
        __shared__ U32 bits[128];
        if(i<128) bits[i]=0;
        int number=__syncthreads_count(spill);
        if(i==0) *idx=number;
        U32 value=min(code,limit);
        int offset=(i*w)>>5,shift=(i*w)&31;
        atomicOr(&bits[offset],value<<shift);
        if(shift+w>32) atomicOr(&bits[offset+1],value>>(32-shift));
        __syncthreads();
        if(i<8*w) ((U32*)data)[(plane*T+tile)*8*w+i]=bits[i];
    }
}

__global__ void prefix(U8* wire,int P,int* bad){
    int p=blockIdx.x,i=threadIdx.x;
    using Scan=cub::BlockScan<int,TILE>;
    __shared__ typename Scan::TempStorage storage;
    int* start=(int*)wire+P+INDEX*p;
    Header h=*(Header*)(wire+((int*)wire)[p]);
    int counts[6],offsets[6],total;
    for(int k=0;k<6;k++){
        int j=6*i+k;
        counts[k]=(j<(h.mode?7:8)*T)?start[j]:0;
    }
    Scan(storage).ExclusiveSum(counts,offsets,total);
    if(!i && total!=h.exceptions) atomicAdd(bad,1);
    for(int k=0;k<6;k++){
        int j=6*i+k;
        if(j<INDEX) start[j]=offsets[k];
    }
}

template<bool KV>
__global__ void read_codes(const U8* wire,U16* dst,int P,int first){
    int p=blockIdx.y+first,tile=blockIdx.x,i=threadIdx.x;
    const U8* packet=wire+((const int*)wire)[p];
    Header h=*(const Header*)packet;
    const U8* fixed=packet+16;
    const U32* data=(const U32*)(fixed+h.fixed);
    int w=h.w, limit=(1<<w)-1, planes=h.mode?7:8;
    const U8* escapes=(const U8*)(data+planes*T*w*8);
    const int* index=(const int*)wire+P+p*INDEX;
    int u=tile*TILE+i,at=base_index<KV>(p,u),rr=0;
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

extern "C" int encode_band(const U16* src,U8* wire,int* tmp,int kv,int delta,cudaStream_t s){
    int P=kv?1024:512;
    Header* hdr=(Header*)(tmp+P*H);
    int* bad=tmp+P*(H+4);
    cudaError_t e=cudaMemsetAsync(tmp,0,(P*(H+4)+1)*sizeof(int),s);
    if(e!=cudaSuccess) return e;
    dim3 g(32,P),tiles(T*8,P);
    if(kv) histograms<true><<<g,TILE,0,s>>>(src,tmp);
    else histograms<false><<<g,TILE,0,s>>>(src,tmp);
    choose_headers<<<P,TILE,0,s>>>(tmp,hdr,delta);
    directory<<<1,1024,0,s>>>(hdr,wire,P);
    if(kv) write_codes<true,false><<<tiles,TILE,0,s>>>(src,wire,P);
    else write_codes<false,false><<<tiles,TILE,0,s>>>(src,wire,P);
    prefix<<<P,TILE,0,s>>>(wire,P,bad);
    if(kv) write_codes<true,true><<<tiles,TILE,0,s>>>(src,wire,P);
    else write_codes<false,true><<<tiles,TILE,0,s>>>(src,wire,P);
    return cudaGetLastError();
}

extern "C" int decode_band(const U8* wire,U16* dst,int kv,int first,int count,cudaStream_t s){
    int P=kv?1024:512;
    dim3 g(T,count);
    if(kv) read_codes<true><<<g,TILE,0,s>>>(wire,dst,P,first);
    else read_codes<false><<<g,TILE,0,s>>>(wire,dst,P,first);
    return cudaGetLastError();
}
