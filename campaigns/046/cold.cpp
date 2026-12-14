// Each call owns its entire search state. No prediction table input.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <ctime>
#include <sys/resource.h>
using U=uint32_t;
using R=uint64_t (*)(void*);
static inline uint64_t stamp(clockid_t id){
 timespec t; clock_gettime(id,&t);return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
static int predict(const double *p,int x,bool wide){
 double a[96],b[96];for(int i=0;i<16;i++)a[i]=(x>>i)&1;
 int in=16;
 for(int out: {wide?96:32,wide?48:16,wide?24:0,2}){
  if(!out)continue;
  for(int i=0;i<out;i++){
   double z=0;
   for(int j=0;j<in;j++)z+=a[j]*(*p++);
   b[i]=z;
  }
  for(int i=0;i<out;i++){
   double z=b[i]+*p++;
   a[i]=out==2?z:(wide?std::tanh(z):std::max(0.,z));
  }
  in=out;
 }
 return a[1]>a[0];
}
extern "C" int run(const double *p,int x,int wide,int policy,int arm,int limit,int deadline,void *state,R next,U *events){
 const auto w0=stamp(CLOCK_MONOTONIC), c0=stamp(CLOCK_PROCESS_CPUTIME_ID);
 auto uniform=[&](int n){uint64_t v; do v=next(state);while(v<(uint64_t(0)-n)%n);return int(v%n);};
 int clean=predict(p,x,wide);
 int masks[696],len=0;
 for(int i=0;i<16;i++)masks[len++]=1<<i;
 for(int i=0;i<16;i++)for(int j=i+1;j<16;j++)masks[len++]=(1<<i)|(1<<j);
 for(int i=0;i<16;i++)for(int j=i+1;j<16;j++)for(int k=j+1;k<16;k++)masks[len++]=(1<<i)|(1<<j)|(1<<k);
 auto shuffle=[&](int start,int end){for(int i=end-1;i>start;--i)std::swap(masks[i],masks[start+uniform(i-start+1)]);};
 len=std::min(limit,len);
 if(policy==0){shuffle(0,16);shuffle(16,136);shuffle(136,696);}
 else if(policy==1)shuffle(0,16);
 else shuffle(0,len);
 unsigned char flipped[65536]={};
 int n[16]={},h[16]={},cnt=0,checks=0;
 int accepted[696]={},density[696]={};
 int observed[696]={},yes[696]={},best=-1;
 for(int i=0;i<len;i++){
  if(policy==1 && i>=16){
   int selected=i+uniform(len-i);
   if(uniform(5)!=0){
    double score[16];
    for(int j=0;j<16;j++)score[j]=double(h[j]+1)/(2+n[j]);
    double top=-1;
    int ties[696],nt=0;
    for(int j=i;j<len;j++){
     double s=0;
     for(int m=masks[j];m;m&=m-1)s+=score[__builtin_ctz(m)];
     s/=__builtin_popcount(masks[j]);
     if(s>top+1e-14){top=s;nt=0;}
     if(std::abs(s-top)<=1e-14)ties[nt++]=j;
    }
    selected=ties[uniform(nt)];
   }
   std::swap(masks[i],masks[selected]);
  }
  int m=masks[i], hit=predict(p,x^m,wide)!=clean;
  flipped[m]=hit;
  if(policy==1)for(int t=m;t;t&=t-1){int j=__builtin_ctz(t);n[j]++;h[j]+=hit;}
  U *o=events+8*i;
  U sum=0;
  if(arm>=0 && __builtin_popcount(m)<=2){
   bool useS=arm==0||arm==1||arm==3;
   if(useS)for(int j=0;j<i;j++){
    int v=masks[j];checks++;
    if(__builtin_popcount(m^v)==2 && __builtin_popcount(m)==__builtin_popcount(v)){
     observed[i]++;observed[j]++;yes[i]+=flipped[v];yes[j]+=hit;
    }
   }
   if(hit && (arm==0||arm==2||arm==4)){
    for(int t=(m-1)&m;t;t=(t-1)&m){checks++;density[i]+=flipped[t];}
   }
   accepted[i]=hit && ((arm!=0&&arm!=2)||!density[i]);
   best=-1;cnt=0;
   for(int j=0;j<=i;j++)if(accepted[j]){
    int diff=best<0?1:useS?yes[j]*std::max(1,observed[best])-yes[best]*std::max(1,observed[j]):
     arm==4?density[best]-density[j]:0;
    if(diff>0){best=j;cnt=0;sum=0;}
    if(diff>=0){cnt++;sum+=masks[j];}
   }
  }else if(i)sum=events[8*i-2];
  o[0]=m;o[1]=hit+2*clean;o[2]=checks;o[3]=cnt;o[6]=sum;o[7]=accepted[i];
  auto c=stamp(CLOCK_PROCESS_CPUTIME_ID)-c0,w=stamp(CLOCK_MONOTONIC)-w0;
  o[4]=std::min<uint64_t>(c,4294967295ULL);o[5]=std::min<uint64_t>(w,4294967295ULL);
  if(deadline && std::max(c,w)>uint64_t(deadline))return i+1;
 }
 return len;
}
extern "C" void timers(U *p){
 for(int i=0;i<10000;i++){
  auto w=stamp(CLOCK_MONOTONIC), c=stamp(CLOCK_PROCESS_CPUTIME_ID);
  p[2*i]=stamp(CLOCK_PROCESS_CPUTIME_ID)-c;
  p[2*i+1]=stamp(CLOCK_MONOTONIC)-w;
 }
}
