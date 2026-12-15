// AMC12: causal multi-expert adaptive binary arithmetic coding.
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
// Six specialists: global, spatial, parent, previous channel, spatial-parent,
// spatial-channel. Fixed-share Bayesian weights update after each bit.
// All probabilities/weights integer Q12; no model packet or floating point.
#define E 6
#define EV 18
#define GROUPS 8
#define BINS 8
#define NPROB (GROUPS*EV*153)
#define MAXV 4194303
typedef struct {uint16_t p[NPROB];uint16_t weight[GROUPS][EV][E];} Mix;
typedef struct {unsigned a,b,c;} Ctx;
static unsigned abs32(int32_t x){return x<0?(unsigned)(-(int64_t)x):(unsigned)x;}
static unsigned bucket(unsigned v){return !v?0:v==1?1:v<=3?2:v<=7?3:v<=15?4:v<=31?5:v<=63?6:7;}
static int sign(int32_t v){return (v>0)-(v<0);}
static uint16_t clipprob(unsigned v){return v<1?1:v>4095?4095:(uint16_t)v;}
static unsigned initial(int event){
 if(event==0)return 1024;
 if(event<8)return 1300;
 if(event==8)return 900;
 if(event==17)return 1024;
 return 2048;
}
static Mix *newmix(void){
 Mix *m=malloc(sizeof(*m));if(!m)return NULL;
 for(int g=0;g<GROUPS;g++)for(int k=0;k<EV;k++){
  unsigned p=initial(k);for(int j=0;j<153;j++)m->p[(g*EV+k)*153+j]=(uint16_t)p;
  for(int j=0;j<E;j++)m->weight[g][k][j]=(uint16_t)(4096/E+(j==0?4096%E:0));
 }
 return m;
}
static void refs(Mix*m,int g,int k,Ctx c,uint16_t **p){
 uint16_t *base=m->p+(g*EV+k)*153;
 p[0]=base;p[1]=base+1+c.a;p[2]=base+9+c.b;p[3]=base+17+c.c;
 p[4]=base+25+8*c.a+c.b;p[5]=base+89+8*c.a+c.c;
}
static uint16_t probability(uint16_t **p,uint16_t*w){
 unsigned total=0;for(int j=0;j<E;j++)total+=(unsigned)*p[j]*w[j];
 return clipprob((total+2048)>>12);
}
// Posterior w_i <- w_i P_i(bit)/sum_j w_j P_j(bit), with fixed share.
int ctx12_reweight(const uint16_t *probs,uint16_t*w,int bit){
 unsigned post[E],den=0,sw=0;
 if(bit!=0&&bit!=1)return -1;
 for(int j=0;j<E;j++){
  if(probs[j]<1||probs[j]>4095||!w[j])return -1;
  sw+=w[j];post[j]=(unsigned)w[j]*(bit?probs[j]:4096-probs[j]);den+=post[j];
 }
 if(sw!=4096||!den)return -1;
 unsigned sum=0;for(int j=0;j<E;j++){unsigned v=(unsigned)(((uint64_t)post[j]*4032)/den)+10;w[j]=(uint16_t)v;sum+=v;}
 w[0]=(uint16_t)(w[0]+4096-sum);return 0;
}
static void learn(uint16_t **p,uint16_t*w,int bit){
 uint16_t q[E];for(int j=0;j<E;j++)q[j]=*p[j];
 (void)ctx12_reweight(q,w,bit);
 static const unsigned shifts[E]={7,5,5,5,4,4};
 for(int j=0;j<E;j++){
  unsigned d=bit?4096-*p[j]:*p[j];
  d=(d+(1u<<(shifts[j]-1)))>>shifts[j];if(!d)d=1;
  *p[j]=clipprob(bit?*p[j]+d:(*p[j]>d?*p[j]-d:0));
 }
}
static void be(AC*ac,Mix*m,int g,int k,Ctx c,int bit){
 uint16_t *p[E];refs(m,g,k,c,p);uint16_t *w=m->weight[g][k];
 uint16_t q=probability(p,w);enc(ac,bit,&q);learn(p,w,bit);
}
static int bd(AC*ac,Mix*m,int g,int k,Ctx c){
 uint16_t *p[E];refs(m,g,k,c,p);uint16_t*w=m->weight[g][k];
 uint16_t q=probability(p,w);int bit=dec(ac,&q);learn(p,w,bit);return bit;
}
static int32_t med(int32_t l,int32_t u,int32_t ul){
 int32_t lo=l<u?l:u,hi=l>u?l:u;
 return ul>=hi?lo:ul<=lo?hi:l+u-ul;
}
static int32_t cross(const int32_t*x,size_t i,size_t area,int slope){
 if(!slope||i<area)return 0;
 int64_t v=(int64_t)x[i-area]*slope;
 return (int32_t)(v>=0?(v+128)/256:-((-v+128)/256));
}
static int32_t prediction(const int32_t*x,size_t i,size_t area,int y,int c,int w,int mode,int slope){
 if(mode==0||mode==2)return 0;
 int32_t p=mode>=3?cross(x,i,area,slope):0;
 if(mode==3)return p;
 int32_t l=c?x[i-1]:0,u=y?x[i-w]:0,ul=y&&c?x[i-w-1]:0;
 if(mode==4){
  l-=c?cross(x,i-1,area,slope):0;u-=y?cross(x,i-w,area,slope):0;
  ul-=y&&c?cross(x,i-w-1,area,slope):0;
 }
 return p+med(l,u,ul);
}
static Ctx ctx(const int32_t*r,const int32_t*x,const int32_t*par,size_t i,size_t j,size_t area,int y,int c,int w,int sg){
 int32_t l=c?r[j-1]:0,u=y?r[j-w]:0,ul=y&&c?r[j-w-1]:0,p=par?par[i]:0,ch=i>=area?x[i-area]:0;
 if(sg){Ctx a={(unsigned)(sign(l)+sign(u)+sign(ul)+3),(unsigned)(sign(p)+1),(unsigned)(sign(ch)+1)};return a;}
 Ctx a={bucket(abs32(l)+abs32(u)+(abs32(ul)>>1)),bucket(abs32(p)),bucket(abs32(ch))};return a;
}
static int encval(AC*ac,Mix*m,int g,Ctx co,Ctx sg,int32_t r){
 unsigned v=abs32(r);
 be(ac,m,g,0,co,v!=0);if(!v)return 0;
 unsigned t=1;while(t<8){int bit=v>t;be(ac,m,g,t,co,bit);if(!bit)break;t++;}
 if(t==8){unsigned n=v-7,k=0;for(unsigned a=n;a>1;a>>=1)k++;
  for(unsigned j=0;j<k;j++)be(ac,m,g,8,co,1);be(ac,m,g,8,co,0);
  for(int j=(int)k-1;j>=0;j--)be(ac,m,g,9+(j<6?j:6),co,(n>>j)&1);
 }
 be(ac,m,g,16,sg,r<0);return ac->fail?-1:0;
}
static int decval(AC*ac,Mix*m,int g,Ctx co,Ctx sg,int32_t *r){
 if(!bd(ac,m,g,0,co)){*r=0;return 0;}
 unsigned t=1;while(t<8&&bd(ac,m,g,t,co))t++;unsigned v=t;
 if(t==8){unsigned k=0;while(bd(ac,m,g,8,co)){if(++k>25)return -1;}unsigned n=1;
  for(int j=(int)k-1;j>=0;j--)n=(n<<1)|bd(ac,m,g,9+(j<6?j:6),co);v=n+7;
 }
 if(v>16u*MAXV)return -1;
 *r=bd(ac,m,g,16,sg)?-(int32_t)v:(int32_t)v;return 0;
}
static int32_t *allocres(int h,int w){return calloc((size_t)h*w,sizeof(int32_t));}
// 8x8 block skip is used only without prediction. The block flag depends
// on decoded neighbors at the block origin, plus known parent/channel.
#define TILE 8
int64_t ctx12_encode(const int32_t*x,const int32_t*par,const uint8_t*groups,const int16_t*slopes,int np,int h,int w,int mode,uint8_t*out,size_t cap){
 if(np<1||np>128||h<1||w<1||mode<0||mode>4||!cap)return -1;
 size_t area=(size_t)h*w;Mix*m=newmix();int32_t*r=allocres(h,w);if(!m||!r){free(m);free(r);return -2;}
 AC ac={.out=out,.cap=cap,.hi=0xffffffffu};memset(out,0,cap);
 int err=0,ts=mode==2?TILE:1;
 for(int z=0;z<np&&!err;z++){
  int g=groups[z],s=slopes?slopes[z]:0;if(g>7||s< -1024||s>1024||(z==0&&s)){err=-3;break;}memset(r,0,area*sizeof(*r));
  for(int yy=0;yy<h&&!err;yy+=ts)for(int xx=0;xx<w&&!err;xx+=ts){
   int eh=yy+ts<h?yy+ts:h,ew=xx+ts<w?xx+ts:w;
   if(mode==2){
    int nonzero=0;for(int y=yy;y<eh&&!nonzero;y++)for(int c=xx;c<ew;c++)if(x[(size_t)z*area+(size_t)y*w+c]){nonzero=1;break;}
    size_t j=(size_t)yy*w+xx,i=(size_t)z*area+j;be(&ac,m,g,17,ctx(r,x,par,i,j,area,yy,xx,w,0),nonzero);
    if(!nonzero){if(ac.fail)err=-4;continue;}
   }
   for(int y=yy;y<eh&&!err;y++)for(int c=xx;c<ew;c++){
    size_t j=(size_t)y*w+c,i=(size_t)z*area+j;
    if(abs32(x[i])>MAXV){err=-3;break;}
    int32_t e=x[i]-prediction(x,i,area,y,c,w,mode,s);
    Ctx co=ctx(r,x,par,i,j,area,y,c,w,0),sg=ctx(r,x,par,i,j,area,y,c,w,1);
    if(encval(&ac,m,g,co,sg,e)){err=-4;break;}r[j]=e;
   }
  }
 }
 if(!err){ac.pending++;emit(&ac,ac.lo<Q?0:1);if(ac.fail)err=-4;}
 free(m);free(r);return err?err:(int64_t)((ac.pos+7)/8);
}
int ctx12_decode(const uint8_t*in,size_t nb,const int32_t*par,const uint8_t*groups,const int16_t*slopes,int np,int h,int w,int mode,int32_t*x){
 if(np<1||np>128||h<1||w<1||mode<0||mode>4||!nb)return -1;
 size_t area=(size_t)h*w;Mix*m=newmix();int32_t*r=allocres(h,w);if(!m||!r){free(m);free(r);return -2;}
 memset(x,0,area*np*sizeof(*x));AC ac={.in=in,.cap=nb,.hi=0xffffffffu};for(int i=0;i<32;i++)ac.code=(ac.code<<1)|get(&ac);
 int err=0,ts=mode==2?TILE:1;
 for(int z=0;z<np&&!err;z++){
  int g=groups[z],s=slopes?slopes[z]:0;if(g>7||s< -1024||s>1024||(z==0&&s)){err=-3;break;}memset(r,0,area*sizeof(*r));
  for(int yy=0;yy<h&&!err;yy+=ts)for(int xx=0;xx<w&&!err;xx+=ts){
   int eh=yy+ts<h?yy+ts:h,ew=xx+ts<w?xx+ts:w;
   if(mode==2){
    size_t j=(size_t)yy*w+xx,i=(size_t)z*area+j;
    if(!bd(&ac,m,g,17,ctx(r,x,par,i,j,area,yy,xx,w,0))){if(ac.pos>8*nb+32)err=-4;continue;}
   }
   for(int y=yy;y<eh&&!err;y++)for(int c=xx;c<ew;c++){
    size_t j=(size_t)y*w+c,i=(size_t)z*area+j;
    Ctx co=ctx(r,x,par,i,j,area,y,c,w,0),sg=ctx(r,x,par,i,j,area,y,c,w,1);int32_t e;
    if(decval(&ac,m,g,co,sg,&e)){err=-4;break;}
    int64_t v=(int64_t)prediction(x,i,area,y,c,w,mode,s)+e;
    if(v< -MAXV||v>MAXV||ac.pos>8*nb+32){err=-4;break;}
    r[j]=e;x[i]=(int32_t)v;
   }
  }
 }
 free(m);free(r);return err;
}
