// Research reference adaptive binary arithmetic coding of signed coefficients.
// Contexts use only already reconstructed symbols + optional known parent.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#define H 0x80000000u
#define Q 0x40000000u
#define T 0xc0000000u
#define SCALE 4096u
#define NC (8*64*16)
typedef struct {uint8_t *out; const uint8_t *in; size_t cap, pos; uint32_t lo,hi,code,pending; int fail;} AC;
static void put(AC *a,int b){if(a->pos/8>=a->cap){a->fail=1;return;} if(b)a->out[a->pos/8]|=(uint8_t)(128>>(a->pos&7));a->pos++;}
static int get(AC *a){size_t pos=a->pos++;if(pos/8>=a->cap)return 0;return (a->in[pos/8]>>(7-(pos&7)))&1;}
static void emit(AC *a,int b){put(a,b);while(a->pending){put(a,!b);a->pending--;}}
static void enc(AC *a,int b,uint16_t *prob){
 uint64_t r=(uint64_t)a->hi-a->lo+1;
 uint32_t cut=a->lo+(uint32_t)((r*(SCALE-*prob))>>12)-1;
 if(b)a->lo=cut+1;else a->hi=cut;
 for(;;){if(a->hi<H)emit(a,0);else if(a->lo>=H){emit(a,1);a->lo-=H;a->hi-=H;}
 else if(a->lo>=Q&&a->hi<T){a->pending++;a->lo-=Q;a->hi-=Q;}else break;
 a->lo<<=1;a->hi=(a->hi<<1)|1;}
 int p=*prob;p+=b?((4096-p+16)/32):(-((p+16)/32));if(p<16)p=16;if(p>4080)p=4080;*prob=(uint16_t)p;
}
static int dec(AC *a,uint16_t *prob){
 uint64_t r=(uint64_t)a->hi-a->lo+1;
 uint32_t cut=a->lo+(uint32_t)((r*(SCALE-*prob))>>12)-1;
 int b=a->code>cut;if(b)a->lo=cut+1;else a->hi=cut;
 for(;;){if(a->hi<H){}else if(a->lo>=H){a->lo-=H;a->hi-=H;a->code-=H;}
 else if(a->lo>=Q&&a->hi<T){a->lo-=Q;a->hi-=Q;a->code-=Q;}else break;
 a->lo<<=1;a->hi=(a->hi<<1)|1;a->code=(a->code<<1)|get(a);}
 int p=*prob;p+=b?((4096-p+16)/32):(-((p+16)/32));if(p<16)p=16;if(p>4080)p=4080;*prob=(uint16_t)p;
 return b;
}
static unsigned mag(int32_t v){return v<0?(unsigned)(-(int64_t)v):(unsigned)v;}
static unsigned bin(unsigned v){return v==0?0:v==1?1:v<=3?2:v<=7?3:v<=15?4:v<=31?5:v<=63?6:7;}
static int groupctx(int32_t l,int32_t u,int32_t ul,int32_t par){unsigned a=mag(l)+mag(u)+(mag(ul)>>1);return (int)(bin(a)*8+bin(mag(par)));}
static int sctx(int32_t l,int32_t u){int a=(l>0)-(l<0)+(u>0)-(u<0);return a+2;}
static void init(uint16_t *p){for(int g=0;g<8;g++)for(int c=0;c<64;c++)for(int k=0;k<16;k++){
 int v=2048;if(k==0)v=384+180*(c/8)+85*(c%8);else if(k<8)v=1200+(c/8)*140; p[(g*64+c)*16+k]=(uint16_t)v;}}
static void neighbors(const int32_t *x,size_t i,int y,int col,int w,int32_t *l,int32_t *u,int32_t *ul){
 *l=col?x[i-1]:0;*u=y?x[i-w]:0;*ul=y&&col?x[i-w-1]:0;}
int64_t ctx_encode(const int32_t *x,const int32_t *parent,const uint8_t *groups,int np,int h,int w,uint8_t *out,size_t cap){
 if(np<1||h<1||w<1||!cap)return -1;AC a={.out=out,.cap=cap,.hi=0xffffffffu};memset(out,0,cap);uint16_t p[NC];init(p);
 for(int z=0;z<np;z++)for(int y=0;y<h;y++)for(int c=0;c<w;c++){
 size_t i=((size_t)z*h+y)*w+c;int32_t l,u,ul;neighbors(x,i,y,c,w,&l,&u,&ul);int g=groups[z];if(g>7)return -2;
 int co=groupctx(l,u,ul,parent?parent[i]:0);uint16_t *m=p+(g*64+co)*16;unsigned v=mag(x[i]);if(v>0x7fffff)return -3;
 enc(&a,v!=0,m);if(!v)continue;
 unsigned t=1;while(t<8){int b=v>t;enc(&a,b,m+t);if(!b)break;t++;}
 if(t==8){unsigned n=v-7,k=0;for(unsigned a0=n;a0>1;a0>>=1)k++;for(unsigned j=0;j<k;j++)enc(&a,1,m+13);enc(&a,0,m+13);for(int j=(int)k-1;j>=0;j--)enc(&a,(n>>j)&1,m+14);}
 enc(&a,x[i]<0,m+8+sctx(l,u));
 if(a.fail)return -4;
 }
 a.pending++;emit(&a,a.lo<Q?0:1);if(a.fail)return -4;return (int64_t)((a.pos+7)/8);
}
int ctx_decode(const uint8_t *in,size_t nb,const int32_t *parent,const uint8_t *groups,int np,int h,int w,int32_t *x){
 if(np<1||h<1||w<1||nb<1)return -1;AC a={.in=in,.cap=nb,.hi=0xffffffffu};uint16_t p[NC];init(p);
 for(int j=0;j<32;j++)a.code=(a.code<<1)|get(&a);
 for(int z=0;z<np;z++)for(int y=0;y<h;y++)for(int c=0;c<w;c++){
 size_t i=((size_t)z*h+y)*w+c;int32_t l,u,ul;neighbors(x,i,y,c,w,&l,&u,&ul);int g=groups[z];if(g>7)return -2;
 int co=groupctx(l,u,ul,parent?parent[i]:0);uint16_t *m=p+(g*64+co)*16;
 if(!dec(&a,m)){x[i]=0;continue;}unsigned t=1;while(t<8&&dec(&a,m+t))t++;
 unsigned v=t;if(t==8){unsigned k=0;while(dec(&a,m+13)){if(++k>22)return -3;}unsigned n=1;for(unsigned j=0;j<k;j++)n=(n<<1)|dec(&a,m+14);v=n+7;}
 int neg=dec(&a,m+8+sctx(l,u));x[i]=neg?-(int32_t)v:(int32_t)v;
 if(a.pos>nb*8+32)return -4;
 }
 return 0;
}
