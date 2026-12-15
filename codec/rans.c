/* AMC reference static rANS backend, 12-bit normalized frequencies. */
#include <stdint.h>
#include <stddef.h>
#define RANS_L (1u<<23)
#define SCALE 12
int64_t amc_rans_encode(const uint32_t *idx,size_t n,const uint16_t *freq,const uint16_t *cum,uint8_t*out,size_t capacity){
 uint32_t x=RANS_L; size_t p=capacity;
 for(size_t i=n;i>0;i--){
  uint32_t s=idx[i-1],f=freq[s],c=cum[s];
  if(!f)return -1;
  uint32_t xmax=((RANS_L>>SCALE)<<8)*f;
  while(x>=xmax){if(p==0)return -1;out[--p]=(uint8_t)x;x>>=8;}
  x=((x/f)<<SCALE)+(x%f)+c;
 }
 if(p<4)return -1;
 p-=4;out[p]=(uint8_t)x;out[p+1]=(uint8_t)(x>>8);out[p+2]=(uint8_t)(x>>16);out[p+3]=(uint8_t)(x>>24);
 return (int64_t)p;
}
int amc_rans_decode(const uint8_t *src,size_t len,uint32_t *idx,size_t n,const uint16_t *freq,const uint16_t *cum,const uint16_t *lut){
 if(len<4)return -1;
 uint32_t x=(uint32_t)src[0]|((uint32_t)src[1]<<8)|((uint32_t)src[2]<<16)|((uint32_t)src[3]<<24);
 size_t p=4;if(x<RANS_L)return -1;
 for(size_t i=0;i<n;i++){
  uint32_t slot=x&4095u,s=lut[slot],f=freq[s],c=cum[s];
  idx[i]=s;x=f*(x>>SCALE)+slot-c;
  while(x<RANS_L){if(p>=len)return -2;x=(x<<8)|src[p++];}
 }
 return p==len && x==RANS_L ? 0 : -3;
}

/* Model-conditioned rANS: the model schedule is implicit (i % models).
 * A single state codes all interleaved latent lanes. No per-lane stream header. */
int64_t amc_rans_interleaved_encode(const uint32_t *idx,size_t n,const uint16_t *freq,const uint16_t *cum,
                                    size_t models,size_t alphabet,uint8_t*out,size_t capacity){
 if(!models || !alphabet)return -1;
 uint32_t x=RANS_L;size_t p=capacity;
 for(size_t i=n;i>0;i--){
  size_t lane=(i-1)%models;uint32_t s=idx[i-1];if(s>=alphabet)return -1;
  uint32_t f=freq[lane*alphabet+s],c=cum[lane*alphabet+s];if(!f)return -1;
  uint32_t xmax=((RANS_L>>SCALE)<<8)*f;
  while(x>=xmax){if(!p)return -1;out[--p]=(uint8_t)x;x>>=8;}
  x=((x/f)<<SCALE)+(x%f)+c;
 }
 if(p<4)return -1;
 p-=4;out[p]=(uint8_t)x;out[p+1]=(uint8_t)(x>>8);out[p+2]=(uint8_t)(x>>16);out[p+3]=(uint8_t)(x>>24);
 return (int64_t)p;
}
int amc_rans_interleaved_decode(const uint8_t *src,size_t len,uint32_t *idx,size_t n,const uint16_t *freq,
                                 const uint16_t *cum,const uint16_t *lut,size_t models,size_t alphabet){
 if(len<4 || !models || !alphabet)return -1;
 uint32_t x=(uint32_t)src[0]|((uint32_t)src[1]<<8)|((uint32_t)src[2]<<16)|((uint32_t)src[3]<<24);
 size_t p=4;if(x<RANS_L)return -1;
 for(size_t i=0;i<n;i++){
  size_t lane=i%models;uint32_t slot=x&4095u,s=lut[lane*4096+slot];if(s>=alphabet)return -1;
  uint32_t f=freq[lane*alphabet+s],c=cum[lane*alphabet+s];if(!f)return -1;
  idx[i]=s;x=f*(x>>SCALE)+slot-c;
  while(x<RANS_L){if(p>=len)return -2;x=(x<<8)|src[p++];}
 }
 return p==len && x==RANS_L ? 0 : -3;
}

/* Known per-symbol CDF schedule; context IDs come from previously decoded latents. */
int64_t amc_rans_indexed_encode(const uint32_t *idx,const uint32_t *schedule,size_t n,
 const uint16_t *freq,const uint16_t *cum,size_t models,size_t alphabet,uint8_t*out,size_t capacity){
 if(!models||!alphabet)return -1;
 uint32_t x=RANS_L;size_t p=capacity;
 for(size_t i=n;i>0;i--){
  uint32_t lane=schedule[i-1],s=idx[i-1];if(lane>=models||s>=alphabet)return -1;
  uint32_t f=freq[(size_t)lane*alphabet+s],c=cum[(size_t)lane*alphabet+s];if(!f)return -1;
  uint32_t xmax=((RANS_L>>SCALE)<<8)*f;
  while(x>=xmax){if(!p)return -1;out[--p]=(uint8_t)x;x>>=8;}
  x=((x/f)<<SCALE)+(x%f)+c;
 }
 if(p<4)return -1;
 p-=4;out[p]=(uint8_t)x;out[p+1]=(uint8_t)(x>>8);out[p+2]=(uint8_t)(x>>16);out[p+3]=(uint8_t)(x>>24);
 return (int64_t)p;
}
int amc_rans_indexed_decode(const uint8_t *src,size_t len,uint32_t *idx,const uint32_t *schedule,size_t n,
 const uint16_t *freq,const uint16_t *cum,const uint16_t *lut,size_t models,size_t alphabet){
 if(len<4||!models||!alphabet)return -1;
 uint32_t x=(uint32_t)src[0]|((uint32_t)src[1]<<8)|((uint32_t)src[2]<<16)|((uint32_t)src[3]<<24);
 size_t p=4;if(x<RANS_L)return -1;
 for(size_t i=0;i<n;i++){
  uint32_t lane=schedule[i];if(lane>=models)return -1;
  uint32_t slot=x&4095u,s=lut[(size_t)lane*4096+slot];if(s>=alphabet)return -1;
  uint32_t f=freq[(size_t)lane*alphabet+s],c=cum[(size_t)lane*alphabet+s];if(!f)return -1;
  idx[i]=s;x=f*(x>>SCALE)+slot-c;
  while(x<RANS_L){if(p>=len)return -2;x=(x<<8)|src[p++];}
 }
 return p==len&&x==RANS_L?0:-3;
}
