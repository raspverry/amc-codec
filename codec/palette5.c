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
// Causal categorical coding: neighbors as candidates, fallback binary color tree.
typedef struct {uint16_t match[16][4],tree[16][256];} PM;
static void pinit(PM*m){for(int c=0;c<16;c++){for(int i=0;i<4;i++)m->match[c][i]=(i==0?(c&1?3700:3000):1900);for(int j=0;j<256;j++)m->tree[c][j]=2048;}}
static void upd(uint16_t*p,int b,int shift){int d=((b?4096-*p:*p)+(1<<(shift-1)))>>shift;int q=*p+(b?d:-d);*p=q<4?4:q>4092?4092:q;}
static void pe(AC*a,uint16_t*p,int b,int shift){enc(a,b,p);upd(p,b,shift);}
static int pd(AC*a,uint16_t*p,int shift){int b=dec(a,p);upd(p,b,shift);return b;}
static int candidates(const uint8_t*x,size_t i,int y,int col,int w,uint8_t*v,int*ctx){
 uint8_t l=col?x[i-1]:0,u=y?x[i-w]:0,ul=y&&col?x[i-w-1]:0,ur=y&&col+1<w?x[i-w+1]:0;
 uint8_t ns[4]={l,u,ul,ur};int n=0;for(int k=0;k<4;k++){int seen=0;for(int j=0;j<n;j++)if(v[j]==ns[k])seen=1;if(!seen)v[n++]=ns[k];}
 *ctx=(l==u)+2*(u==ul)+4*(l==ul)+8*(l==0||u==0);return n;
}
int64_t pal5_encode(const uint8_t*x,int h,int w,uint8_t*out,size_t cap){
 if(h<1||w<1||!cap)return -1;AC a={.out=out,.cap=cap,.hi=0xffffffffu};memset(out,0,cap);PM m;pinit(&m);
 for(int y=0;y<h;y++)for(int c=0;c<w;c++){
 size_t i=(size_t)y*w+c;uint8_t ns[4];int co,n=candidates(x,i,y,c,w,ns,&co),hit=0;
 for(int j=0;j<n;j++){int bit=x[i]==ns[j];pe(&a,&m.match[co][j],bit,5);if(bit){hit=1;break;}}
 if(!hit){int k=1;for(int j=7;j>=0;j--){int bit=(x[i]>>j)&1;pe(&a,&m.tree[co][k],bit,5);k=(k<<1)|bit;}}
 if(a.fail)return -2;
 }
 a.pending++;emit(&a,a.lo<Q?0:1);if(a.fail)return -2;return (int64_t)((a.pos+7)/8);
}
int pal5_decode(const uint8_t*in,size_t nb,int h,int w,uint8_t*x){
 if(h<1||w<1||!nb)return -1;AC a={.in=in,.cap=nb,.hi=0xffffffffu};PM m;pinit(&m);for(int j=0;j<32;j++)a.code=(a.code<<1)|get(&a);
 for(int y=0;y<h;y++)for(int c=0;c<w;c++){
 size_t i=(size_t)y*w+c;uint8_t ns[4];int co,n=candidates(x,i,y,c,w,ns,&co),hit=0;
 for(int j=0;j<n;j++)if(pd(&a,&m.match[co][j],5)){x[i]=ns[j];hit=1;break;}
 if(!hit){int k=1;for(int j=7;j>=0;j--){int bit=pd(&a,&m.tree[co][k],5);k=(k<<1)|bit;}x[i]=(uint8_t)(k-256);}
 if(a.pos>nb*8+32)return -2;
 }
 return 0;
}
