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

}
static int dec(AC *a,uint16_t *prob){
 uint64_t r=(uint64_t)a->hi-a->lo+1;
 uint32_t cut=a->lo+(uint32_t)((r*(SCALE-*prob))>>12)-1;
 int b=a->code>cut;if(b)a->lo=cut+1;else a->hi=cut;
 for(;;){if(a->hi<H){}else if(a->lo>=H){a->lo-=H;a->hi-=H;a->code-=H;}
 else if(a->lo>=Q&&a->hi<T){a->lo-=Q;a->hi-=Q;a->code-=Q;}else break;
 a->lo<<=1;a->hi=(a->hi<<1)|1;a->code=(a->code<<1)|get(a);}

 return b;
}
// Multi-resolution probability mixture; 3 experts at different context depths.
typedef struct {uint16_t p,n;} Entry;
typedef struct {Entry fine[8*64*16], coarse[8*8*16], global[8*16];} Model;
static unsigned mag(int32_t v){return v<0?(unsigned)(-(int64_t)v):(unsigned)v;}
static unsigned bin(unsigned v){return v==0?0:v==1?1:v<=3?2:v<=7?3:v<=15?4:v<=31?5:v<=63?6:7;}
static unsigned activity(int32_t l,int32_t u,int32_t ul){return bin(mag(l)+mag(u)+(mag(ul)>>1));}
static void init5(Model *m){
 memset(m,0,sizeof(*m));
 for(int g=0;g<8;g++)for(int a=0;a<8;a++)for(int b=0;b<8;b++)for(int k=0;k<16;k++){
 int pf=2048,pc=2048,pg=2048;
 if(k==0){pf=320+185*a+95*b;pc=420+215*a;pg=850;}
 else if(k<8){pf=960+150*a+30*b;pc=1100+145*a;pg=1450;}
 m->fine[((g*8+a)*8+b)*16+k].p=pf;
 m->coarse[(g*8+a)*16+k].p=pc;m->global[g*16+k].p=pg;
 }}
static void update(Entry *e,int bit,int shift){
 int p=e->p, v=(bit?4096-p:p),d=(v+(1<<(shift-1)))>>shift;
 p+=bit?d:-d;if(p<4)p=4;if(p>4092)p=4092;e->p=p;if(e->n<255)e->n++;
}
static uint16_t mix(Entry *f,Entry *c,Entry *g){
 // Back off when context is rare, and allow learned local estimates to dominate once populated.
 unsigned wf=4+(f->n<64?f->n:64)*2,wc=12+(c->n<32?c->n:32),wg=12;
 return (uint16_t)((wf*f->p+wc*c->p+wg*g->p+(wf+wc+wg)/2)/(wf+wc+wg));
}
static void bit5e(AC *ac,Model*m,int g,int a,int b,int k,int v){
 Entry *f=&m->fine[((g*8+a)*8+b)*16+k],*c=&m->coarse[(g*8+a)*16+k],*p=&m->global[g*16+k];
 uint16_t q=mix(f,c,p);enc(ac,v,&q);update(f,v,4);update(c,v,5);update(p,v,6);
}
static int bit5d(AC *ac,Model*m,int g,int a,int b,int k){
 Entry *f=&m->fine[((g*8+a)*8+b)*16+k],*c=&m->coarse[(g*8+a)*16+k],*p=&m->global[g*16+k];
 uint16_t q=mix(f,c,p);int v=dec(ac,&q);update(f,v,4);update(c,v,5);update(p,v,6);return v;
}
static int signctx(int32_t l,int32_t u,int32_t p){
 int v=(l>0)-(l<0)+(u>0)-(u<0)+(p>0)-(p<0);
 return v< -1?0:v==-1?1:v==0?2:v==1?3:4;
}
static void neigh(const int32_t*x,size_t i,int y,int c,int w,int32_t*l,int32_t*u,int32_t*ul){
 *l=c?x[i-1]:0;*u=y?x[i-w]:0;*ul=y&&c?x[i-w-1]:0;
}
static int32_t pred(int32_t l,int32_t u,int32_t ul,int mode){
 if(mode==0)return 0;if(mode==1)return l;if(mode==2)return u;
 int32_t lo=l<u?l:u,hi=l>u?l:u;
 return ul>=hi?lo:ul<=lo?hi:l+u-ul;
}
int64_t ctx5_encode(const int32_t*x,const int32_t*par,const uint8_t*groups,int np,int h,int w,int mode,uint8_t*out,size_t cap){
 if(np<1||h<1||w<1||mode<0||mode>3||!cap)return -1;
 AC ac={.out=out,.cap=cap,.hi=0xffffffffu};memset(out,0,cap);Model m;init5(&m);
 for(int z=0;z<np;z++)for(int y=0;y<h;y++)for(int c=0;c<w;c++){
 size_t i=((size_t)z*h+y)*w+c;int32_t l,u,ul;neigh(x,i,y,c,w,&l,&u,&ul);
 int g=groups[z],a=activity(l,u,ul),b=bin(mag(par?par[i]:0));if(g>7)return -2;
 int64_t r=(int64_t)x[i]-pred(l,u,ul,mode);if(r>0x7fffff||r< -0x7fffff)return -3;
 unsigned v=mag((int32_t)r);bit5e(&ac,&m,g,a,b,0,v!=0);if(!v)continue;
 unsigned t=1;while(t<8){int bit=v>t;bit5e(&ac,&m,g,a,b,t,bit);if(!bit)break;t++;}
 if(t==8){unsigned n=v-7,k=0;for(unsigned a0=n;a0>1;a0>>=1)k++;for(unsigned j=0;j<k;j++)bit5e(&ac,&m,g,a,b,13,1);bit5e(&ac,&m,g,a,b,13,0);for(int j=(int)k-1;j>=0;j--)bit5e(&ac,&m,g,a,b,14,(n>>j)&1);}
 bit5e(&ac,&m,g,a,b,8+signctx(l,u,par?par[i]:0),r<0);
 if(ac.fail)return -4;
 }
 ac.pending++;emit(&ac,ac.lo<Q?0:1);if(ac.fail)return -4;return (int64_t)((ac.pos+7)/8);
}
int ctx5_decode(const uint8_t*in,size_t nb,const int32_t*par,const uint8_t*groups,int np,int h,int w,int mode,int32_t*x){
 if(np<1||h<1||w<1||mode<0||mode>3||nb<1)return -1;
 AC ac={.in=in,.cap=nb,.hi=0xffffffffu};Model m;init5(&m);for(int j=0;j<32;j++)ac.code=(ac.code<<1)|get(&ac);
 for(int z=0;z<np;z++)for(int y=0;y<h;y++)for(int c=0;c<w;c++){
 size_t i=((size_t)z*h+y)*w+c;int32_t l,u,ul;neigh(x,i,y,c,w,&l,&u,&ul);
 int g=groups[z],a=activity(l,u,ul),b=bin(mag(par?par[i]:0));if(g>7)return -2;
 int32_t p=pred(l,u,ul,mode);
 if(!bit5d(&ac,&m,g,a,b,0)){x[i]=p;continue;}
 unsigned t=1;while(t<8&&bit5d(&ac,&m,g,a,b,t))t++;unsigned v=t;
 if(t==8){unsigned k=0;while(bit5d(&ac,&m,g,a,b,13)){if(++k>22)return -3;}unsigned n=1;for(unsigned j=0;j<k;j++)n=(n<<1)|bit5d(&ac,&m,g,a,b,14);v=n+7;}
 int n=bit5d(&ac,&m,g,a,b,8+signctx(l,u,par?par[i]:0));int64_t r=(int64_t)p+(n?-(int64_t)v:(int64_t)v);if(r<INT32_MIN||r>INT32_MAX)return -5;x[i]=(int32_t)r;
 if(ac.pos>nb*8+32)return -4;
 }
 return 0;
}
